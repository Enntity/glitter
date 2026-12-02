// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 Enntity Labs
#include "qwen.hpp"

#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>

#include "glitter/cuda_ctx.hpp"
#include "glitter/kernels.hpp"

#if GLITTER_HAS_CUDA
#include <cuda_runtime.h>
#endif

namespace glitter {

namespace {

// Minimal zero-dependency JSON field extractors for `.glit` config metadata.
bool find_json_value(std::string_view json, std::string_view key, std::string_view& out_rest) {
  std::string needle = "\"";
  needle.append(key);
  needle.append("\"");
  const std::size_t pos = json.find(needle);
  if (pos == std::string_view::npos) return false;
  std::size_t colon = json.find(':', pos + needle.size());
  if (colon == std::string_view::npos) return false;
  ++colon;
  while (colon < json.size() && (json[colon] == ' ' || json[colon] == '\t' || json[colon] == '\n'))
    ++colon;
  out_rest = json.substr(colon);
  return !out_rest.empty();
}

int json_int(std::string_view json, std::string_view key, int fallback) {
  std::string_view v;
  if (!find_json_value(json, key, v)) return fallback;
  char buf[64]{};
  const std::size_t n = v.size() < 63 ? v.size() : 63;
  std::memcpy(buf, v.data(), n);
  return std::atoi(buf);
}

float json_float(std::string_view json, std::string_view key, float fallback) {
  std::string_view v;
  if (!find_json_value(json, key, v)) return fallback;
  char buf[64]{};
  const std::size_t n = v.size() < 63 ? v.size() : 63;
  std::memcpy(buf, v.data(), n);
  return static_cast<float>(std::atof(buf));
}

bool json_bool(std::string_view json, std::string_view key, bool fallback) {
  std::string_view v;
  if (!find_json_value(json, key, v)) return fallback;
  if (v.starts_with("true")) return true;
  if (v.starts_with("false")) return false;
  return fallback;
}

std::string json_str(std::string_view json, std::string_view key, std::string_view fallback) {
  std::string_view v;
  if (!find_json_value(json, key, v) || v[0] != '"') return std::string(fallback);
  const std::size_t end = v.find('"', 1);
  if (end == std::string_view::npos) return std::string(fallback);
  return std::string(v.substr(1, end - 1));
}

const void* copy_tensor_to_arena(const TensorView* tv, WeightArena& arena,
                                 std::size_t& accum_bytes) {
  if (!tv || tv->byte_size == 0) return nullptr;
  std::byte* dst = arena.alloc(tv->byte_size, kAlignBytes);
  if (!dst) return nullptr;
#if GLITTER_HAS_CUDA
  if (cudaMemcpy(dst, tv->data, tv->byte_size, cudaMemcpyHostToDevice) != cudaSuccess) {
    return nullptr;
  }
#else
  std::memcpy(dst, tv->data, tv->byte_size);
#endif
  accum_bytes += align_up(tv->byte_size, kAlignBytes);
  return dst;
}

bool load_linear(const GlitFile& f, const std::string& prefix, WeightArena& arena,
                 std::size_t& accum_bytes, QwenLinearRef& out, bool optional_bias) {
  const auto* tw = f.find(prefix + ".w");
  const auto* ts = f.find(prefix + ".s");
  if (!tw || !ts) return false;
  out.w_packed = static_cast<const std::uint8_t*>(copy_tensor_to_arena(tw, arena, accum_bytes));
  out.w_scales = static_cast<const std::uint8_t*>(copy_tensor_to_arena(ts, arena, accum_bytes));
  out.tensor_scale = tw->tensor_scale;
  if (!out.w_packed || !out.w_scales) return false;
  if (optional_bias) {
    if (const auto* tb = f.find(prefix + ".b")) {
      out.bias = copy_tensor_to_arena(tb, arena, accum_bytes);
      if (!out.bias) return false;
    }
  }
  return true;
}

}  // namespace

QwenModelSlot::QwenModelSlot(ModelId id, std::string name, ModelKind kind, PriorityClass priority)
    : id_(id), name_(std::move(name)), kind_(kind), priority_(priority) {}

QwenModelSlot::~QwenModelSlot() {
#if GLITTER_HAS_CUDA
  if (dev_block_tables_) cudaFree(dev_block_tables_);
  if (dev_argmax_out_) cudaFree(dev_argmax_out_);
  if (dev_emb_out_) cudaFree(dev_emb_out_);
#endif
}

bool QwenModelSlot::load(const std::string& glit_path, WeightArena& weight_arena,
                         std::string* err_out) {
  GlitFile f;
  if (!f.open(glit_path, err_out)) return false;

  const std::string_view meta = f.metadata_json();
  cfg_.model_type = json_str(meta, "model_type", "qwen2");
  cfg_.hidden_size = json_int(meta, "hidden_size", 0);
  cfg_.intermediate_size = json_int(meta, "intermediate_size", 0);
  cfg_.num_layers = json_int(meta, "num_hidden_layers", 0);
  cfg_.num_heads = json_int(meta, "num_attention_heads", 0);
  cfg_.num_kv_heads = json_int(meta, "num_key_value_heads", 0);
  cfg_.head_dim = json_int(meta, "head_dim",
                           cfg_.num_heads > 0 ? cfg_.hidden_size / cfg_.num_heads : 0);
  cfg_.vocab_size = json_int(meta, "vocab_size", 0);
  cfg_.rms_norm_eps = json_float(meta, "rms_norm_eps", 1e-6f);
  cfg_.rope_theta = json_float(meta, "rope_theta", 1000000.0f);
  cfg_.eos_token_id = static_cast<std::uint32_t>(json_int(meta, "eos_token_id", 151645));
  cfg_.is_embedding = json_bool(meta, "is_embedding", kind_ == ModelKind::Scorer);

  if (cfg_.hidden_size <= 0 || cfg_.num_layers <= 0 || cfg_.num_heads <= 0 ||
      cfg_.num_kv_heads <= 0 || cfg_.head_dim <= 0) {
    if (err_out) *err_out = "invalid Qwen metadata in .glit pack: " + glit_path;
    return false;
  }

  weight_bytes_ = 0;
  embed_tokens_ = copy_tensor_to_arena(f.find("embed_tokens.weight"), weight_arena, weight_bytes_);
  final_norm_ = copy_tensor_to_arena(f.find("norm.weight"), weight_arena, weight_bytes_);
  if (!embed_tokens_ || !final_norm_) {
    if (err_out) *err_out = "missing embed_tokens.weight or norm.weight (or WeightArena full)";
    return false;
  }

  if (const auto* t_lm = f.find("lm_head.weight")) {
    lm_head_ = copy_tensor_to_arena(t_lm, weight_arena, weight_bytes_);
  } else {
    lm_head_ = embed_tokens_;  // Tied embeddings
  }

  layers_.resize(static_cast<std::size_t>(cfg_.num_layers));
  for (int i = 0; i < cfg_.num_layers; ++i) {
    const std::string p = "L" + std::to_string(i);
    auto& lw = layers_[static_cast<std::size_t>(i)];
    lw.in_norm = copy_tensor_to_arena(f.find(p + ".in_norm"), weight_arena, weight_bytes_);
    lw.post_norm = copy_tensor_to_arena(f.find(p + ".post_norm"), weight_arena, weight_bytes_);
    if (!lw.in_norm || !lw.post_norm) {
      if (err_out) *err_out = "missing layer norm for " + p;
      return false;
    }
    if (!load_linear(f, p + ".q", weight_arena, weight_bytes_, lw.q, true) ||
        !load_linear(f, p + ".k", weight_arena, weight_bytes_, lw.k, true) ||
        !load_linear(f, p + ".v", weight_arena, weight_bytes_, lw.v, true) ||
        !load_linear(f, p + ".o", weight_arena, weight_bytes_, lw.o, false) ||
        !load_linear(f, p + ".gate", weight_arena, weight_bytes_, lw.gate, false) ||
        !load_linear(f, p + ".up", weight_arena, weight_bytes_, lw.up, false) ||
        !load_linear(f, p + ".down", weight_arena, weight_bytes_, lw.down, false)) {
      if (err_out) *err_out = "missing NVFP4 linear projection (or WeightArena full) in " + p;
      return false;
    }
    if (const auto* tqn = f.find(p + ".q_norm")) {
      lw.q_norm = copy_tensor_to_arena(tqn, weight_arena, weight_bytes_);
    }
    if (const auto* tkn = f.find(p + ".k_norm")) {
      lw.k_norm = copy_tensor_to_arena(tkn, weight_arena, weight_bytes_);
    }
  }

  kv_pages_.assign(static_cast<std::size_t>(cfg_.num_layers), {});

#if GLITTER_HAS_CUDA
  const std::size_t bt_bytes =
      static_cast<std::size_t>(cfg_.num_layers) * kMaxPagesPerLayer * sizeof(std::uint32_t);
  if (cudaMalloc(&dev_block_tables_, bt_bytes) != cudaSuccess ||
      cudaMalloc(&dev_argmax_out_, sizeof(std::uint32_t)) != cudaSuccess ||
      cudaMalloc(&dev_emb_out_, static_cast<std::size_t>(cfg_.hidden_size) * sizeof(float)) !=
          cudaSuccess) {
    if (err_out) *err_out = "cudaMalloc failed for Qwen control buffers";
    return false;
  }
#endif

  return true;
}

int QwenModelSlot::tokens_per_kv_page(std::size_t page_bytes) const noexcept {
  const std::size_t kv_bytes_one_half =
      static_cast<std::size_t>(cfg_.num_kv_heads) * static_cast<std::size_t>(cfg_.head_dim) * 2;
  if (kv_bytes_one_half == 0) return 0;
  return static_cast<int>((page_bytes / 2) / kv_bytes_one_half);
}

void QwenModelSlot::start_generation(std::vector<std::uint32_t> prompt_tokens, int max_new_tokens,
                                     std::uint32_t burst_quanta) {
  prompt_tokens_ = std::move(prompt_tokens);
  generated_tokens_.clear();
  prompt_cursor_ = 0;
  max_new_tokens_ = max_new_tokens;
  seq_pos_ = 0;
  pending_decode_token_ = 0;
  burst_quanta_ = burst_quanta > 0 ? burst_quanta : 1;
  gen_finished_ = prompt_tokens_.empty();
}

void QwenModelSlot::enqueue_scoring_job(ScoringJob job) {
  scoring_jobs_.push_back(std::move(job));
}

bool QwenModelSlot::done() const noexcept {
  if (cfg_.is_embedding) {
    return scoring_job_idx_ >= scoring_jobs_.size();
  }
  return gen_finished_;
}

QuantumWork QwenModelSlot::peek_work(std::int64_t now_us) const noexcept {
  if (cfg_.is_embedding) {
    if (scoring_job_idx_ >= scoring_jobs_.size()) return {};
    const auto& job = scoring_jobs_[scoring_job_idx_];
    if (now_us < job.release_us) return {};
    const std::size_t rem_tokens =
        job.tokens.size() > scoring_tok_idx_ ? (job.tokens.size() - scoring_tok_idx_) : 0;
    if (rem_tokens == 0) return {};
    // Process scorer tokens in bounded micro-quanta (1 token per quantum ~6 ms) with tight SLA!
    return QuantumWork{
        true,
        priority_,
        6'000,
        job.release_us + job.sla_us,
        static_cast<std::uint32_t>(rem_tokens < 4 ? rem_tokens : 4),
        1,
    };
  }

  if (gen_finished_) return {};
  return QuantumWork{
      true,
      priority_,
      7'000,       // ~5-8 ms per Qwen2.5-0.5B NVFP4 token on GB10
      INT64_MAX,
      burst_quanta_,
      prompt_cursor_ < prompt_tokens_.size() ? 0u : 1u,
  };
}

void QwenModelSlot::release_active_kv(KvPagePool* pool, bool keep_warm) {
  if (!pool) return;
  for (auto& layer_pages : kv_pages_) {
    for (std::uint32_t pid : layer_pages) {
      pool->release_page(pid, keep_warm);
    }
    layer_pages.clear();
  }
}

bool QwenModelSlot::ensure_kv_slot(KvPagePool* pool, int pos) {
  if (!pool) return false;
  const int tpp = tokens_per_kv_page(pool->page_bytes());
  if (tpp <= 0) return false;
  const std::size_t needed_pages = static_cast<std::size_t>(pos / tpp) + 1;
  if (needed_pages > static_cast<std::size_t>(kMaxPagesPerLayer)) return false;

  bool added = false;
  for (int l = 0; l < cfg_.num_layers; ++l) {
    auto& lp = kv_pages_[static_cast<std::size_t>(l)];
    while (lp.size() < needed_pages) {
      const std::uint32_t pid = pool->alloc_page(id_, /*prefix_hash=*/0);
      if (pid == KvPagePool::kInvalidPage) return false;
      lp.push_back(pid);
      ++total_kv_allocs_;
      added = true;
    }
  }

  const std::uint64_t cur_pages =
      static_cast<std::uint64_t>(cfg_.num_layers) * static_cast<std::uint64_t>(needed_pages);
  if (cur_pages > peak_kv_pages_) peak_kv_pages_ = cur_pages;

#if GLITTER_HAS_CUDA
  if (added) {
    // Sync compact block table to GPU ([num_layers, kMaxPagesPerLayer]).
    std::vector<std::uint32_t> host_bt(static_cast<std::size_t>(cfg_.num_layers) *
                                       kMaxPagesPerLayer,
                                       0);
    for (int l = 0; l < cfg_.num_layers; ++l) {
      const auto& lp = kv_pages_[static_cast<std::size_t>(l)];
      for (std::size_t p = 0; p < lp.size(); ++p) {
        host_bt[static_cast<std::size_t>(l) * kMaxPagesPerLayer + p] = lp[p];
      }
    }
    if (cudaMemcpy(dev_block_tables_, host_bt.data(), host_bt.size() * sizeof(std::uint32_t),
                   cudaMemcpyHostToDevice) != cudaSuccess) {
      return false;
    }
  }
#else
  (void)added;
#endif
  return true;
}

bool QwenModelSlot::forward_one_token(ExecContext& ctx, std::uint32_t token_id, int pos,
                                      bool compute_logits, bool compute_embedding,
                                      std::uint32_t* out_next_token,
                                      std::vector<float>* out_embedding, bool sync) {
#if !GLITTER_HAS_CUDA
  (void)ctx;
  (void)pos;
  (void)compute_logits;
  (void)compute_embedding;
  (void)sync;
  if (out_next_token) *out_next_token = cfg_.eos_token_id;
  if (out_embedding) {
    // Deterministic unit-norm host fallback for unit tests on CPU-only macOS builds
    const std::size_t h = static_cast<std::size_t>(cfg_.hidden_size > 0 ? cfg_.hidden_size : 16);
    out_embedding->assign(h, 0.0f);
    double sum2 = 0.0;
    for (std::size_t i = 0; i < h; ++i) {
      const float v = std::sin(static_cast<float>((token_id + 1u) * (i + 1u)) * 0.137f);
      (*out_embedding)[i] = v;
      sum2 += static_cast<double>(v) * v;
    }
    const float inv = (sum2 > 0.0) ? static_cast<float>(1.0 / std::sqrt(sum2)) : 0.0f;
    for (float& v : *out_embedding) v *= inv;
  }
  return true;
#else
  if (!ctx.cuda || !ctx.scratch || !ctx.kv_pool) return false;
  if (!ensure_kv_slot(ctx.kv_pool, pos)) return false;

  cudaStream_t stream = ctx.cuda->stream();
  const int H = cfg_.hidden_size;
  const int I = cfg_.intermediate_size;
  const int Q = cfg_.num_heads * cfg_.head_dim;
  const int KV = cfg_.num_kv_heads * cfg_.head_dim;
  const int tpp = tokens_per_kv_page(ctx.kv_pool->page_bytes());
  const std::size_t page_bytes = ctx.kv_pool->page_bytes();
  const std::size_t v_off = page_bytes / 2;
  const int p_idx = pos / tpp;
  const int slot_in_page = pos % tpp;

  // Borrow ALL transient activations from Glitter's shared Scratchpad!
  void* x = ctx.scratch->alloc(static_cast<std::size_t>(H) * 2);
  void* norm_buf = ctx.scratch->alloc(static_cast<std::size_t>(H) * 2);
  void* q_buf = ctx.scratch->alloc(static_cast<std::size_t>(Q) * 2);
  void* k_buf = ctx.scratch->alloc(static_cast<std::size_t>(KV) * 2);
  void* v_buf = ctx.scratch->alloc(static_cast<std::size_t>(KV) * 2);
  void* attn_buf = ctx.scratch->alloc(static_cast<std::size_t>(Q) * 2);
  void* proj_buf = ctx.scratch->alloc(static_cast<std::size_t>(H) * 2);
  void* gate_buf = ctx.scratch->alloc(static_cast<std::size_t>(I) * 2);
  void* up_buf = ctx.scratch->alloc(static_cast<std::size_t>(I) * 2);
  void* logits_buf =
      compute_logits ? ctx.scratch->alloc(static_cast<std::size_t>(cfg_.vocab_size) * 2) : nullptr;
  if (!x || !norm_buf || !q_buf || !k_buf || !v_buf || !attn_buf || !proj_buf || !gate_buf ||
      !up_buf || (compute_logits && !logits_buf)) {
    return false;
  }

  kernels::launch_embed_lookup_bf16(x, embed_tokens_, token_id, H, stream);

  for (int l = 0; l < cfg_.num_layers; ++l) {
    const auto& lw = layers_[static_cast<std::size_t>(l)];

    // 1. Attention block
    kernels::launch_rmsnorm_bf16(norm_buf, x, lw.in_norm, 1, H, cfg_.rms_norm_eps, stream);
    kernels::launch_nvfp4_gemv_bf16(q_buf, norm_buf, lw.q.w_packed, lw.q.w_scales,
                                    lw.q.tensor_scale, lw.q.bias, Q, H, stream);
    kernels::launch_nvfp4_gemv_bf16(k_buf, norm_buf, lw.k.w_packed, lw.k.w_scales,
                                    lw.k.tensor_scale, lw.k.bias, KV, H, stream);
    kernels::launch_nvfp4_gemv_bf16(v_buf, norm_buf, lw.v.w_packed, lw.v.w_scales,
                                    lw.v.tensor_scale, lw.v.bias, KV, H, stream);

    if (lw.q_norm && lw.k_norm) {
      kernels::launch_rmsnorm_bf16(q_buf, q_buf, lw.q_norm, cfg_.num_heads, cfg_.head_dim,
                                   cfg_.rms_norm_eps, stream);
      kernels::launch_rmsnorm_bf16(k_buf, k_buf, lw.k_norm, cfg_.num_kv_heads, cfg_.head_dim,
                                   cfg_.rms_norm_eps, stream);
    }

    kernels::launch_rope_qk_inplace_bf16(q_buf, k_buf, cfg_.num_heads, cfg_.num_kv_heads,
                                         cfg_.head_dim, pos, cfg_.rope_theta, stream);

    const std::uint32_t pid = kv_pages_[static_cast<std::size_t>(l)][static_cast<std::size_t>(p_idx)];
    kernels::launch_paged_kv_append_bf16(ctx.kv_pool->base_ptr(), page_bytes, pid,
                                         static_cast<std::uint32_t>(slot_in_page), k_buf, v_buf,
                                         cfg_.num_kv_heads, cfg_.head_dim, v_off, stream);

    const std::uint32_t* layer_bt =
        dev_block_tables_ + static_cast<std::size_t>(l) * kMaxPagesPerLayer;
    kernels::launch_paged_gqa_attn_bf16(attn_buf, q_buf, ctx.kv_pool->base_ptr(), page_bytes, v_off,
                                        layer_bt, tpp, pos + 1, cfg_.num_heads, cfg_.num_kv_heads,
                                        cfg_.head_dim, stream);

    kernels::launch_nvfp4_gemv_bf16(proj_buf, attn_buf, lw.o.w_packed, lw.o.w_scales,
                                    lw.o.tensor_scale, nullptr, H, Q, stream);
    kernels::launch_add_inplace_bf16(x, proj_buf, H, stream);

    // 2. SwiGLU MLP block
    kernels::launch_rmsnorm_bf16(norm_buf, x, lw.post_norm, 1, H, cfg_.rms_norm_eps, stream);
    kernels::launch_nvfp4_gemv_bf16(gate_buf, norm_buf, lw.gate.w_packed, lw.gate.w_scales,
                                    lw.gate.tensor_scale, nullptr, I, H, stream);
    kernels::launch_nvfp4_gemv_bf16(up_buf, norm_buf, lw.up.w_packed, lw.up.w_scales,
                                    lw.up.tensor_scale, nullptr, I, H, stream);
    kernels::launch_silu_mul_bf16(gate_buf, gate_buf, up_buf, I, stream);
    kernels::launch_nvfp4_gemv_bf16(proj_buf, gate_buf, lw.down.w_packed, lw.down.w_scales,
                                    lw.down.tensor_scale, nullptr, H, I, stream);
    kernels::launch_add_inplace_bf16(x, proj_buf, H, stream);
  }

  if (compute_logits || compute_embedding) {
    kernels::launch_rmsnorm_bf16(norm_buf, x, final_norm_, 1, H, cfg_.rms_norm_eps, stream);
  }

  if (compute_logits && out_next_token) {
    kernels::launch_bf16_gemv_bf16(logits_buf, norm_buf, lm_head_, nullptr, cfg_.vocab_size, H,
                                   stream);
    kernels::launch_argmax_bf16(dev_argmax_out_, logits_buf, cfg_.vocab_size, stream);
    if (cudaMemcpyAsync(out_next_token, dev_argmax_out_, sizeof(std::uint32_t),
                        cudaMemcpyDeviceToHost, stream) != cudaSuccess) {
      return false;
    }
  }

  if (compute_embedding && out_embedding) {
    kernels::launch_l2_norm_f32_from_bf16(dev_emb_out_, norm_buf, H, stream);
    out_embedding->resize(static_cast<std::size_t>(H));
    if (cudaMemcpyAsync(out_embedding->data(), dev_emb_out_,
                        static_cast<std::size_t>(H) * sizeof(float), cudaMemcpyDeviceToHost,
                        stream) != cudaSuccess) {
      return false;
    }
    if (ctx.bus) {
      ctx.bus->publish(BusTensor{"scorer/embedding",
                                 DType::F32,
                                 1,
                                 {static_cast<std::uint64_t>(H), 0, 0, 0},
                                 dev_emb_out_,
                                 static_cast<std::size_t>(H) * sizeof(float),
                                 0,
                                 true});
    }
  }

  return sync ? ctx.cuda->sync() : true;
#endif
}

bool QwenModelSlot::embed_tokens(const std::vector<std::uint32_t>& tokens,
                                 std::vector<float>& out_embedding, int target_dims,
                                 std::string* err_out) {
  if (tokens.empty()) {
    if (err_out) *err_out = "Qwen embed_tokens: empty token list";
    return false;
  }
  const int max_n = std::max(1, max_embed_tokens_);
  const std::size_t n = std::min<std::size_t>(tokens.size(), static_cast<std::size_t>(max_n));
  ExecContext ctx{rt_.cuda, rt_.scratch, rt_.kv_pool, rt_.bus, 0};

  for (std::size_t i = 0; i < n; ++i) {
    if (rt_.scratch) rt_.scratch->reset();
    const bool is_last = (i + 1 == n);
    if (!forward_one_token(ctx, tokens[i], static_cast<int>(i), /*compute_logits=*/false,
                           /*compute_embedding=*/is_last, nullptr,
                           is_last ? &out_embedding : nullptr, /*sync=*/is_last)) {
      release_active_kv(rt_.kv_pool, /*keep_warm=*/true);
      if (err_out) *err_out = "Qwen embed_tokens forward failed (check KV pool capacity)";
      return false;
    }
    if (!is_last && ((i + 1) % 16u == 0u) && rt_.gpu_yield && rt_.gpu_yield->fn) {
      rt_.gpu_yield->fn(rt_.gpu_yield->user);
    }
  }
  release_active_kv(rt_.kv_pool, /*keep_warm=*/true);

  if (target_dims > 0 && static_cast<std::size_t>(target_dims) < out_embedding.size()) {
    out_embedding.resize(static_cast<std::size_t>(target_dims));
    double norm2 = 0.0;
    for (float v : out_embedding) norm2 += static_cast<double>(v) * v;
    if (norm2 > 1e-12) {
      const float inv = static_cast<float>(1.0 / std::sqrt(norm2));
      for (float& v : out_embedding) v *= inv;
    }
  }
  return true;
}

QuantumOutcome QwenModelSlot::execute_quantum(ExecContext& ctx, const QuantumWork&) {
  const auto t0 = std::chrono::steady_clock::now();

  if (cfg_.is_embedding) {
    auto& job = scoring_jobs_[scoring_job_idx_];
    if (scoring_tok_idx_ == 0) {
      scoring_cur_start_us_ = ctx.now_us;
      scoring_cur_gpu_us_ = 0;
    }
    const std::uint32_t tok = job.tokens[scoring_tok_idx_];
    const int pos = static_cast<int>(scoring_tok_idx_);
    const bool is_last = (scoring_tok_idx_ + 1 == job.tokens.size());

    std::vector<float> emb;
    const bool ok = forward_one_token(ctx, tok, pos, false, is_last, nullptr,
                                      is_last ? &emb : nullptr);
    const auto dt_us = static_cast<std::uint32_t>(
        std::chrono::duration_cast<std::chrono::microseconds>(std::chrono::steady_clock::now() - t0)
            .count());
    scoring_cur_gpu_us_ += dt_us;
    ++scoring_tok_idx_;

    if (is_last) {
      scoring_results_.push_back(ScoringResult{
          job.label,
          scoring_cur_start_us_,
          ctx.now_us + static_cast<std::int64_t>(dt_us),
          scoring_cur_gpu_us_,
          std::move(emb),
      });
      // Release scorer's KV pages warm back into Glitter's global pool so LLM/next job can reuse!
      release_active_kv(ctx.kv_pool, /*keep_warm=*/true);
      ++scoring_job_idx_;
      scoring_tok_idx_ = 0;
    }
    return {dt_us > 0 ? dt_us : 1u, 1, ok};
  }

  // Generative LLM mode: 1 token step (prefill or decode)
  std::uint32_t cur_tok = 0;
  bool need_logits = false;
  if (prompt_cursor_ < prompt_tokens_.size()) {
    cur_tok = prompt_tokens_[prompt_cursor_++];
    need_logits = (prompt_cursor_ == prompt_tokens_.size());
  } else {
    cur_tok = pending_decode_token_;
    need_logits = true;
  }

  std::uint32_t next_tok = 0;
  const bool ok = forward_one_token(ctx, cur_tok, seq_pos_, need_logits, false,
                                    need_logits ? &next_tok : nullptr, nullptr);
  ++seq_pos_;

  if (ok && need_logits) {
    generated_tokens_.push_back(next_tok);
    pending_decode_token_ = next_tok;
    if (next_tok == cfg_.eos_token_id ||
        static_cast<int>(generated_tokens_.size()) >= max_new_tokens_) {
      gen_finished_ = true;
    }
  } else if (!ok) {
    gen_finished_ = true;
  }

  const auto dt_us = static_cast<std::uint32_t>(
      std::chrono::duration_cast<std::chrono::microseconds>(std::chrono::steady_clock::now() - t0)
          .count());
  return {dt_us > 0 ? dt_us : 1u, 1, ok};
}

}  // namespace glitter
