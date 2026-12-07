#include "inkling.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <numeric>
#include <sstream>

#include "glitter/format.hpp"
#include "glitter/prefix_ckpt_plan.hpp"
#include "glitter/sampling_penalties.hpp"
#include "glitter/sparkle.hpp"
#include "kernels_inkling.hpp"

#if GLITTER_HAS_CUDA
#include <cuda_runtime.h>
#endif

namespace glitter::inkling {

namespace {

constexpr std::uint32_t kKvBlockSize = 16;
#if GLITTER_HAS_CUDA
constexpr std::uint32_t kSwaRingBlocks = 128;  // 2048 slots > 1024 window + 512 chunk
constexpr std::uint32_t kSwaRingSlots = kSwaRingBlocks * kKvBlockSize;
constexpr std::uint32_t kDecodeAttnSplits = 32;

inline std::size_t align256(std::size_t v) { return (v + 255u) & ~std::size_t(255u); }
#endif

std::uint64_t xorshift64(std::uint64_t& s) {
  if (s == 0) s = 0x9e3779b97f4a7c15ull;
  s ^= s << 13;
  s ^= s >> 7;
  s ^= s << 17;
  return s;
}

std::string effort_number_str(std::string_view eff) {
  if (eff == "none") return "0";
  if (eff == "minimal") return "0.1";
  if (eff == "low") return "0.2";
  if (eff == "medium") return "0.7";
  if (eff == "high") return "0.9";
  if (eff == "xhigh" || eff == "max") return "0.99";
  return "0.2";
}

}  // namespace

InklingEngine::~InklingEngine() { free_runtime_buffers(); }

int InklingEngine::select_bank(int requested_bank, std::size_t needed_ctx) const noexcept {
  if (requested_bank >= 1 && requested_bank < kMaxKvBanks && has_bank(requested_bank) &&
      (needed_ctx == 0 || needed_ctx <= static_cast<std::size_t>(banks_[requested_bank].max_ctx))) {
    return requested_bank;
  }
  if (requested_bank >= 2 && has_bank(1) &&
      (needed_ctx == 0 || needed_ctx <= static_cast<std::size_t>(banks_[1].max_ctx))) {
    return 1;
  }
  return 0;
}

void InklingEngine::free_kv_bank(KvBank& bank) {
  bank.tok_cache_sys_str.clear();
  bank.tok_cache_sys_ids.clear();
  bank.tok_cache_hist_str.clear();
  bank.tok_cache_hist_ids.clear();
#if GLITTER_HAS_CUDA
  if (bank.decode_graph_exec) {
    cudaGraphExecDestroy(static_cast<cudaGraphExec_t>(bank.decode_graph_exec));
    bank.decode_graph_exec = nullptr;
  }
  for (std::uint32_t k = 0; k <= DFlash2Drafter::kBlockSize; ++k) {
    if (bank.verify_graph_exec[k]) {
      cudaGraphExecDestroy(static_cast<cudaGraphExec_t>(bank.verify_graph_exec[k]));
      bank.verify_graph_exec[k] = nullptr;
    }
  }
  if (bank.kv_slab) {
    cudaFree(bank.kv_slab);
    bank.kv_slab = nullptr;
  }
  bank.d_k_pool.clear();
  bank.d_v_pool.clear();
  bank.d_conv_states.clear();
  bank.d_conv_state_ptrs = nullptr;
  bank.d_swa_conv_region = nullptr;
  bank.swa_conv_region_bytes = 0;
  bank.prefix_ckpts.clear();
  bank.next_ring_ckpt = 2;
  bank.d_global_bt = nullptr;
  bank.d_swa_bt = nullptr;
#endif
  bank.max_ctx = 0;
  bank.kv_bytes = 0;
}

bool InklingEngine::allocate_kv_bank(KvBank& bank, std::uint32_t bank_max_ctx,
                                     std::size_t num_ckpts, std::string* err_out) {
  free_kv_bank(bank);
#if !GLITTER_HAS_CUDA
  (void)num_ckpts;
  (void)err_out;
  bank.max_ctx = bank_max_ctx;
  return true;
#else
  const std::size_t H = cfg_.hidden_size;
  const std::size_t kv_dim = cfg_.num_key_value_heads * cfg_.head_dim;  // 1024
  const std::size_t n_vis = visits_.size();
  const std::size_t max_blocks = bank_max_ctx / kKvBlockSize;

  const std::size_t global_pool_bytes = static_cast<std::size_t>(bank_max_ctx) * kv_dim * 2;
  const std::size_t swa_pool_bytes = static_cast<std::size_t>(kSwaRingSlots) * kv_dim * 2;
  const std::size_t conv_elems_per_visit = (2 * kv_dim + 2 * H) * (cfg_.sconv_kernel_size - 1);
  const std::size_t conv_bytes_per_visit = conv_elems_per_visit * sizeof(float);

  std::size_t koff = 0;
  auto kreserve = [&](std::size_t bytes) -> std::size_t {
    std::size_t cur = koff;
    koff = align256(koff + bytes);
    return cur;
  };

  std::vector<std::size_t> k_offs(n_vis), v_offs(n_vis), c_offs(n_vis);
  // Global full-attention pools first (never overwritten at positions < pos!)
  for (std::size_t v = 0; v < n_vis; ++v) {
    if (!visits_[v].is_full) continue;
    k_offs[v] = kreserve(global_pool_bytes);
    v_offs[v] = kreserve(global_pool_bytes);
  }
  // Contiguous SWA KV ring pools + all 48 conv states (1-memcpy exact prefix checkpoint region!)
  const std::size_t o_swa_conv_start = koff;
  for (std::size_t v = 0; v < n_vis; ++v) {
    if (visits_[v].is_full) continue;
    k_offs[v] = kreserve(swa_pool_bytes);
    v_offs[v] = kreserve(swa_pool_bytes);
  }
  for (std::size_t v = 0; v < n_vis; ++v) {
    c_offs[v] = kreserve(conv_bytes_per_visit);
  }
  bank.swa_conv_region_bytes = koff - o_swa_conv_start;
  std::vector<std::size_t> o_ckpts(num_ckpts);
  for (std::size_t c = 0; c < num_ckpts; ++c) {
    o_ckpts[c] = kreserve(bank.swa_conv_region_bytes);
  }
  const std::size_t o_c_ptrs = kreserve(n_vis * sizeof(float*));
  const std::size_t o_gbt = kreserve(max_blocks * sizeof(int));
  const std::size_t o_sbt = kreserve(max_blocks * sizeof(int));

  cudaError_t ce = cudaMalloc(&bank.kv_slab, koff);
  if (ce != cudaSuccess) {
    bank.kv_slab = nullptr;
    if (err_out) *err_out = std::string("Inkling cudaMalloc KV slab failed: ") + cudaGetErrorString(ce);
    return false;
  }
  bank.max_ctx = bank_max_ctx;
  bank.kv_bytes = koff;
  auto* kbase = static_cast<unsigned char*>(bank.kv_slab);
  bank.d_swa_conv_region = kbase + o_swa_conv_start;
  bank.prefix_ckpts.resize(num_ckpts);
  for (std::size_t c = 0; c < num_ckpts; ++c) {
    bank.prefix_ckpts[c].tokens.clear();
    bank.prefix_ckpts[c].d_snapshot = kbase + o_ckpts[c];
  }
  bank.next_ring_ckpt = (num_ckpts > 2) ? 2 : 0;

  bank.d_k_pool.resize(n_vis);
  bank.d_v_pool.resize(n_vis);
  bank.d_conv_states.resize(n_vis);
  for (std::size_t v = 0; v < n_vis; ++v) {
    bank.d_k_pool[v] = kbase + k_offs[v];
    bank.d_v_pool[v] = kbase + v_offs[v];
    bank.d_conv_states[v] = reinterpret_cast<float*>(kbase + c_offs[v]);
  }
  bank.d_conv_state_ptrs = reinterpret_cast<float**>(kbase + o_c_ptrs);
  cudaMemcpy(bank.d_conv_state_ptrs, bank.d_conv_states.data(), n_vis * sizeof(float*),
             cudaMemcpyHostToDevice);

  // Pre-populate static global linear block table + SWA modulo ring block table
  bank.d_global_bt = reinterpret_cast<int*>(kbase + o_gbt);
  bank.d_swa_bt = reinterpret_cast<int*>(kbase + o_sbt);
  std::vector<int> h_gbt(max_blocks), h_sbt(max_blocks);
  for (std::size_t b = 0; b < max_blocks; ++b) {
    h_gbt[b] = static_cast<int>(b);
    h_sbt[b] = static_cast<int>(b % kSwaRingBlocks);
  }
  cudaMemcpy(bank.d_global_bt, h_gbt.data(), max_blocks * sizeof(int), cudaMemcpyHostToDevice);
  cudaMemcpy(bank.d_swa_bt, h_sbt.data(), max_blocks * sizeof(int), cudaMemcpyHostToDevice);
  return true;
#endif
}

void InklingEngine::free_runtime_buffers() {
  dflash2_.release();
  for (int b = 0; b < kMaxKvBanks; ++b) free_kv_bank(banks_[b]);
  active_bank_ = 0;
#if GLITTER_HAS_CUDA
  if (h_step_pinned_) {
    cudaFreeHost(h_step_pinned_);
    h_step_pinned_ = nullptr;
  }
  if (h_topk_pinned_) {
    cudaFreeHost(h_topk_pinned_);
    h_topk_pinned_ = nullptr;
  }
  if (h_verify_step_pinned_) {
    cudaFreeHost(h_verify_step_pinned_);
    h_verify_step_pinned_ = nullptr;
  }
  if (h_verify_topk_pinned_) {
    cudaFreeHost(h_verify_topk_pinned_);
    h_verify_topk_pinned_ = nullptr;
  }
  if (d_verify_journal_slab_) {
    cudaFree(d_verify_journal_slab_);
    d_verify_journal_slab_ = nullptr;
    d_verify_journal_f32_ptrs_ = nullptr;
    d_verify_journal_u8_ptrs_ = nullptr;
    d_verify_accepted_ = nullptr;
  }
  if (d_mix_segs_) {
    cudaFree(d_mix_segs_);
    d_mix_segs_ = nullptr;
  }
  visit_mix_.clear();
  if (scratch_slab_) {
    cudaFree(scratch_slab_);
    scratch_slab_ = nullptr;
  }
  if (sfb_swz_slab_) {
    cudaFree(sfb_swz_slab_);
    sfb_swz_slab_ = nullptr;
  }
  use_cublaslt_nvfp4_ = false;
#endif
  kv_bytes_ = 0;
  scratch_bytes_ = 0;
}

bool InklingEngine::load(const std::string& glit_path, const std::string& tokenizer_json_path,
                         WeightArena& arena, std::uint32_t max_ctx, std::uint32_t prefill_chunk,
                         std::string default_reasoning_effort, std::string* err_out,
                         const std::string& dflash2_path) {
  GlitFile gf;
  if (!gf.open(glit_path, err_out)) return false;

  const std::string_view meta = gf.metadata_json();
  auto read_u32 = [&](std::string_view k, std::uint32_t def) -> std::uint32_t {
    int v = 0;
    return json::get_int(meta, k, v) ? static_cast<std::uint32_t>(v) : def;
  };
  auto read_f32 = [&](std::string_view k, float def) -> float {
    double v = 0.0;
    return json::get_number(meta, k, v) ? static_cast<float>(v) : def;
  };

  cfg_.num_physical_layers = read_u32("num_physical_layers", 24);
  cfg_.num_visits = read_u32("num_visits", 48);
  cfg_.core_start = read_u32("core_start", 6);
  cfg_.core_end = read_u32("core_end", 18);
  cfg_.num_passes = read_u32("num_passes", 3);
  cfg_.hidden_size = read_u32("hidden_size", 2304);
  cfg_.vocab_size = read_u32("vocab_size", 201024);
  cfg_.unpadded_vocab_size = read_u32("unpadded_vocab_size", 200058);
  cfg_.eos_token_id = read_u32("eos_token_id", 200006);
  cfg_.num_attention_heads = read_u32("num_attention_heads", 24);
  cfg_.num_key_value_heads = read_u32("num_key_value_heads", 8);
  cfg_.head_dim = read_u32("head_dim", 128);
  cfg_.d_rel = read_u32("d_rel", 16);
  cfg_.rel_extent = read_u32("rel_extent", 1024);
  cfg_.sliding_window_size = read_u32("sliding_window_size", 1024);
  cfg_.n_routed_experts = read_u32("n_routed_experts", 128);
  cfg_.num_experts_per_tok = read_u32("num_experts_per_tok", 8);
  cfg_.moe_intermediate_size = read_u32("moe_intermediate_size", 1152);
  cfg_.sconv_kernel_size = read_u32("sconv_kernel_size", 4);
  cfg_.rms_norm_eps = read_f32("rms_norm_eps", 1e-6f);
  cfg_.qk_l2_clip = read_f32("qk_l2_clip_threshold", 22.627417f);
  cfg_.rel_l2_clip = read_f32("rel_l2_clip_threshold", 8.0f);
  cfg_.log_scaling_n_floor = read_f32("log_scaling_n_floor", 8192.0f);
  cfg_.log_scaling_alpha = read_f32("log_scaling_alpha", 0.1f);
  cfg_.final_logit_softcap = read_f32("final_logit_softcapping", 30.0f);
  cfg_.mlp_gate_softcap = read_f32("mlp_gate_softcap", 4.0f);
  cfg_.mlp_up_softcap = read_f32("mlp_up_softcap", 25.0f);
  cfg_.route_scale = read_f32("route_scale", 8.0f);
  cfg_.max_ctx = std::max(2048u, ((max_ctx + kKvBlockSize - 1) / kKvBlockSize) * kKvBlockSize);
  cfg_.prefill_chunk = std::clamp(prefill_chunk, 64u, 1024u);
  if (!default_reasoning_effort.empty()) {
    cfg_.default_reasoning_effort = std::move(default_reasoning_effort);
  }

  if (!tok_.load(tokenizer_json_path, err_out)) return false;

  // Build exact 48-visit unrolled loop schedule (matches atlas-ink-opt schedule.rs)
  const auto is_full_phys = [](std::uint32_t l) { return (l % 6) == 5; };
  visits_.clear();
  visits_.reserve(cfg_.num_visits);
  auto push_visit = [&](std::uint32_t phys, std::uint32_t pass, int loop_layer, bool restart,
                        bool save_prelude, std::uint32_t blocks_before) {
    VisitSpec vs{};
    vs.visit_idx = static_cast<std::uint32_t>(visits_.size());
    vs.phys_layer = phys;
    vs.pass = pass;
    vs.loop_layer = loop_layer;
    vs.is_full = is_full_phys(phys);
    vs.boundary = (phys % 6) == 0;
    vs.save_prelude = save_prelude;
    vs.restart = restart;
    vs.blocks_before = blocks_before;
    vs.message_blocks = (pass > 0) ? 1u : 0u;
    visits_.push_back(vs);
  };

  // Prelude: physical 0..5
  for (std::uint32_t l = 0; l < cfg_.core_start; ++l) {
    push_visit(l, 0, -1, false, (l + 1 == cfg_.core_start), (l == 0) ? 0u : 1u);
  }
  // Core: physical 6..17 x 3 passes
  for (std::uint32_t pass = 0; pass < cfg_.num_passes; ++pass) {
    for (std::uint32_t l = cfg_.core_start; l < cfg_.core_end; ++l) {
      const std::uint32_t ll = l - cfg_.core_start;
      const std::uint32_t bb = (l == 6) ? 1u : ((l <= 12) ? 2u : 3u);
      push_visit(l, pass, static_cast<int>(ll), (pass > 0 && ll == 0), false, bb);
    }
  }
  // Coda: physical 18..23
  for (std::uint32_t l = cfg_.core_end; l < cfg_.num_physical_layers; ++l) {
    const std::uint32_t bb = (l == 18) ? 3u : 4u;
    push_visit(l, 0, -1, false, false, bb);
  }
  if (!visits_.empty()) visits_.back().last = true;

  // Upload all model weights into shared WeightArena
  const std::size_t arena_before = arena.used_bytes();
  auto upload = [&](const std::string& name, float* scale_out = nullptr) -> void* {
    const TensorView* tv = gf.find(name);
    if (!tv) {
      if (err_out) *err_out = "missing tensor in Inkling .glit: " + name;
      return nullptr;
    }
    if (scale_out) *scale_out = tv->tensor_scale;
    std::byte* dst = arena.alloc(tv->byte_size, 256);
    if (!dst) {
      if (err_out) *err_out = "WeightArena OOM allocating " + name;
      return nullptr;
    }
#if GLITTER_HAS_CUDA
    cudaError_t ce = cudaMemcpy(dst, tv->data, tv->byte_size, cudaMemcpyHostToDevice);
    if (ce != cudaSuccess) {
      if (err_out) *err_out = std::string("cudaMemcpy failed for ") + name + ": " + cudaGetErrorString(ce);
      return nullptr;
    }
#else
    std::memcpy(dst, tv->data, tv->byte_size);
#endif
    return dst;
  };

  auto upload_nvfp4 = [&](const std::string& pfx, Nvfp4Linear& out_lin) -> bool {
    out_lin.w = upload(pfx + ".w", &out_lin.s2);
    out_lin.s = upload(pfx + ".s");
    return out_lin.w != nullptr && out_lin.s != nullptr;
  };

  d_embed_ = upload("embed.weight");
  d_final_norm_ = upload("norm.weight");
  d_output_query_ = static_cast<float*>(upload("attn_res.output_query"));
  d_msg_queries_ = static_cast<float*>(upload("loop.msg_queries"));
  if (!d_embed_ || !d_final_norm_ || !d_output_query_ || !d_msg_queries_ ||
      !upload_nvfp4("lm_head", lm_head_)) {
    return false;
  }

  phys_.assign(cfg_.num_physical_layers, PhysLayerWeights{});
  for (std::uint32_t l = 0; l < cfg_.num_physical_layers; ++l) {
    auto& pw = phys_[l];
    pw.is_full = is_full_phys(l);
    const std::string lp = "l" + std::to_string(l);

    if (!pw.is_full) {
      pw.attn_norm = upload(lp + ".attn_norm");
      if (!pw.attn_norm) return false;
    } else {
      pw.q_norm = upload(lp + ".q_norm");
      pw.k_norm = upload(lp + ".k_norm");
      pw.v_norm = upload(lp + ".v_norm");
      if (!pw.q_norm || !pw.k_norm || !pw.v_norm) return false;
    }
    pw.mlp_norm = upload(lp + ".mlp_norm");
    if (!pw.mlp_norm) return false;

    if (!upload_nvfp4(lp + ".attn.q", pw.wq) || !upload_nvfp4(lp + ".attn.k", pw.wk) ||
        !upload_nvfp4(lp + ".attn.v", pw.wv) || !upload_nvfp4(lp + ".attn.r", pw.wr) ||
        !upload_nvfp4(lp + ".attn.gate", pw.wgate) || !upload_nvfp4(lp + ".attn.o", pw.wo)) {
      return false;
    }

    pw.sink_proj = upload(lp + ".attn.sink_proj");
    if (gf.find(lp + ".attn.rel_bf16") != nullptr) {
      pw.rel_bf16 = upload(lp + ".attn.rel_bf16");
    } else if (const TensorView* rf32 = gf.find(lp + ".attn.rel_f32")) {
      // Losslessly transpose [rel_extent, d_rel] F32 -> [d_rel, rel_extent] BF16
      const std::size_t ext = cfg_.rel_extent;
      const std::size_t dr = cfg_.d_rel;
      std::vector<std::uint16_t> tmp(dr * ext, 0);
      const auto* src = static_cast<const std::uint32_t*>(rf32->data);
      for (std::size_t d = 0; d < ext; ++d) {
        for (std::size_t r = 0; r < dr; ++r) {
          tmp[r * ext + d] = static_cast<std::uint16_t>(src[d * dr + r] >> 16);
        }
      }
      std::byte* dst = arena.alloc(tmp.size() * 2, 256);
      if (!dst) {
        if (err_out) *err_out = "WeightArena OOM allocating rel_bf16";
        return false;
      }
#if GLITTER_HAS_CUDA
      cudaMemcpy(dst, tmp.data(), tmp.size() * 2, cudaMemcpyHostToDevice);
#else
      std::memcpy(dst, tmp.data(), tmp.size() * 2);
#endif
      pw.rel_bf16 = dst;
    }
    pw.rel_lanes = upload(lp + ".attn.rel_lanes");
    pw.q_clip = upload(lp + ".attn.q_clip");
    pw.rel_clip = upload(lp + ".attn.rel_clip");
    if (!pw.sink_proj || !pw.rel_bf16 || !pw.rel_lanes || !pw.q_clip || !pw.rel_clip) return false;

    if (!pw.is_full) {
      pw.k_sconv_w = upload(lp + ".k_sconv.w");
      pw.v_sconv_w = upload(lp + ".v_sconv.w");
      if (!pw.k_sconv_w || !pw.v_sconv_w) return false;
    } else {
      pw.k_sconv_w = upload(lp + ".k_sconv.sw");
      pw.v_sconv_w = upload(lp + ".v_sconv.sw");
      pw.k_sconv_wp = upload(lp + ".k_sconv.wp");
      pw.v_sconv_wp = upload(lp + ".v_sconv.wp");
      if (!pw.k_sconv_w || !pw.v_sconv_w || !pw.k_sconv_wp || !pw.v_sconv_wp) return false;
    }
    pw.attn_sconv_w = upload(lp + ".attn_sconv.w");
    pw.mlp_sconv_w = upload(lp + ".mlp_sconv.w");
    if (!pw.attn_sconv_w || !pw.mlp_sconv_w) return false;

    if (l >= cfg_.core_start && l < cfg_.core_end) {
      pw.has_ctrl = true;
      const char* names[4] = {"attn", "k", "v", "mlp"};
      for (int c = 0; c < 4; ++c) {
        pw.ctrl[c].down = upload(lp + ".ctrl." + names[c] + ".down");
        pw.ctrl[c].forget = upload(lp + ".ctrl." + names[c] + ".forget");
        pw.ctrl[c].gain = upload(lp + ".ctrl." + names[c] + ".gain");
        if (!pw.ctrl[c].down || !pw.ctrl[c].forget || !pw.ctrl[c].gain) return false;
      }
    }

    if (l > 0) {
      pw.attn_query = static_cast<float*>(upload("attn_res.attn_queries." + std::to_string(l - 1)));
      if (!pw.attn_query) return false;
    }
    pw.mlp_query = static_cast<float*>(upload("attn_res.mlp_queries." + std::to_string(l)));
    if (!pw.mlp_query) return false;

    pw.router_w = upload(lp + ".moe.gate.w");
    pw.router_b = static_cast<float*>(upload(lp + ".moe.gate.b"));
    pw.w13_w = upload(lp + ".moe.w13.w");
    pw.w13_s = upload(lp + ".moe.w13.s");
    pw.w13_s2 = static_cast<float*>(upload(lp + ".moe.w13.s2"));
    pw.w2_w = upload(lp + ".moe.w2.w");
    pw.w2_s = upload(lp + ".moe.w2.s");
    pw.w2_s2 = static_cast<float*>(upload(lp + ".moe.w2.s2"));
    if (!pw.router_w || !pw.router_b || !pw.w13_w || !pw.w13_s || !pw.w13_s2 || !pw.w2_w ||
        !pw.w2_s || !pw.w2_s2) {
      return false;
    }
  }

  // Optional native Inkling 2 Vision Tower (~636 MB BF16)
  if (gf.find("vis.patch_embed.w") != nullptr) {
    InklingVisionConfig vcfg{};
    vcfg.text_hidden_size = cfg_.hidden_size;
    std::unordered_map<std::string, void*> vptrs;
    auto up_vis = [&](const std::string& name) -> bool {
      void* p = upload(name);
      if (!p) return false;
      vptrs[name] = p;
      return true;
    };
    if (!up_vis("vis.patch_embed.w") || !up_vis("vis.pos_embed.w") || !up_vis("vis.cls_embed") ||
        !up_vis("vis.ln_pre.w") || !up_vis("vis.ln_pre.b") || !up_vis("vis.proj_in.w") ||
        !up_vis("vis.proj_out.w")) {
      return false;
    }
    for (std::uint32_t vl = 0; vl < vcfg.depth; ++vl) {
      const std::string p = "vis.l" + std::to_string(vl) + ".";
      for (const char* suf : {"ln1.w", "ln1.b", "qkv.w", "qkv.b", "out.w", "out.b", "ls1",
                              "ln2.w", "ln2.b", "fc1.w", "fc1.b", "fc2.w", "fc2.b", "ls2"}) {
        if (!up_vis(p + suf)) return false;
      }
    }
    if (!vision_.bind_weights(vcfg, vptrs, err_out)) return false;
    std::fprintf(stderr,
                 "[glitter-inkling] native vision tower loaded (%uL ViT-L/%u + %ux%u merger, image_tok=%u)\n",
                 vcfg.depth, vcfg.patch_size, vcfg.merge_size, vcfg.merge_size,
                 vcfg.image_token_id);
  }
  weight_bytes_ = arena.used_bytes() - arena_before;

#if GLITTER_HAS_CUDA
  int sms = 48;
  if (cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, 0) == cudaSuccess && sms > 0) {
    num_sms_ = sms;
  }
#endif

  if (!allocate_runtime_buffers(err_out)) return false;

  // Optionally load Enntity B=1 DFlash2 block-diffusion drafter (auto-discovers on disk unless disabled).
  const char* env_df = std::getenv("GLITTER_INKLING_DFLASH2");
  const bool df_disabled = (env_df && std::string_view(env_df) == "0");
  if (!df_disabled) {
    std::vector<std::string> candidates;
    if (env_df && env_df[0] != '\0') candidates.emplace_back(env_df);
    if (!dflash2_path.empty()) candidates.push_back(dflash2_path);
    const auto glit_dir = std::filesystem::path(glit_path).parent_path();
    candidates.push_back((glit_dir / "dflash2" / "model.safetensors").string());
    candidates.emplace_back(
        "/host/models/sparkinkling/incoai--Inkling-2-Mini-DFlash2/model.safetensors");
    for (const auto& cand : candidates) {
      std::error_code ec;
      if (std::filesystem::is_regular_file(cand, ec)) {
        std::string df_err;
        if (!dflash2_.load(cand, kv_bank_count(), cfg_.unpadded_vocab_size, &df_err)) {
          std::fprintf(stderr, "[glitter-inkling] DFlash2 optional load failed (%s): %s\n",
                       cand.c_str(), df_err.c_str());
        }
        break;
      }
    }
  }
  return true;
}

bool InklingEngine::allocate_runtime_buffers(std::string* err_out) {
#if !GLITTER_HAS_CUDA
  (void)err_out;
  return true;
#else
  free_runtime_buffers();

  const std::size_t H = cfg_.hidden_size;
  const std::size_t q_dim = cfg_.num_attention_heads * cfg_.head_dim;       // 3072
  const std::size_t kv_dim = cfg_.num_key_value_heads * cfg_.head_dim;      // 1024
  const std::size_t rel_dim = cfg_.num_attention_heads * cfg_.d_rel;        // 384
  const std::size_t dyn_dim = cfg_.num_key_value_heads * cfg_.sconv_kernel_size;  // 32
  const std::size_t inter = cfg_.moe_intermediate_size;                     // 1152
  const std::size_t topk = cfg_.num_experts_per_tok;                        // 8
  const std::size_t ne = cfg_.n_routed_experts;                             // 128

  // ── 1. Tri-bank BF16 KV cache + 48-visit conv states ──
  // Bank 0 (foreground live voice): full cfg_.max_ctx + 6 prefix checkpoints.
  // Bank 1 (background Presence cognition): up to 32K ctx + 4 checkpoints, isolated from both
  //   Bank 0 foreground voice AND Bank 2 background helpers so Presence gets >95% KV hits!
  // Bank 2 (auxiliary background helpers: synthesis, appraisal, observer, foreground integration):
  //   up to 16K ctx + 2 checkpoints so small bookkeeping prompts NEVER wipe Bank 1!
  if (!allocate_kv_bank(banks_[0], cfg_.max_ctx, kFgPrefixCkpts, err_out)) {
    return false;
  }
  if (cfg_.max_ctx >= 4096u) {
    const std::uint32_t bg_ctx = std::min(cfg_.max_ctx, 32768u);
    std::string bg_err;
    if (!allocate_kv_bank(banks_[1], bg_ctx, kBgPrefixCkpts, &bg_err)) {
      std::fprintf(stderr, "[inkling] optional background KV bank 1 skipped (%s); single-bank mode\n",
                   bg_err.c_str());
    }
    const std::uint32_t aux_ctx = std::min(cfg_.max_ctx, 16384u);
    std::string aux_err;
    if (!allocate_kv_bank(banks_[2], aux_ctx, kAuxPrefixCkpts, &aux_err)) {
      std::fprintf(stderr, "[inkling] optional aux KV bank 2 skipped (%s); dual-bank mode\n",
                   aux_err.c_str());
    }
  }
  kv_bytes_ = banks_[0].kv_bytes + banks_[1].kv_bytes + banks_[2].kv_bytes;
  active_bank_ = 0;

  // ── 2. Transient activation & MoE scratch slab (sized for prefill_chunk) ──
  const std::size_t M = cfg_.prefill_chunk;
  const std::size_t te = M * topk;
  const std::size_t m_tiles = (te + 127) / 128 + ne;

  std::size_t soff = 0;
  auto sreserve = [&](std::size_t bytes) -> std::size_t {
    std::size_t cur = soff;
    soff = align256(soff + bytes);
    return cur;
  };

  const std::size_t o_hidden = sreserve(M * H * 2);
  const std::size_t o_prelude = sreserve(M * H * 2);
  const std::size_t o_msg_h = sreserve(M * H * 2);
  const std::size_t o_blocks = sreserve(5 * M * H * 2);
  const std::size_t o_msg_blks = sreserve(2 * M * H * 2);
  const std::size_t o_res3 = sreserve(3 * M * H * sizeof(float));
  const std::size_t o_msg4 = sreserve(4 * M * H * sizeof(float));
  const std::size_t o_normed3 = sreserve(3 * M * H * 2);
  const std::size_t o_resid = sreserve(M * H * sizeof(float));
  const std::size_t o_mlp_in = sreserve(M * H * sizeof(float));
  const std::size_t o_mlp_normed = sreserve(M * H * 2);
  const std::size_t o_final_out = sreserve(M * H * sizeof(float));
  const std::size_t o_res_sums = sreserve(M * ((H + 255) / 256) * 9 * 5 * sizeof(float));
  const std::size_t o_gate_z = sreserve(3 * M * cfg_.gate_rank * sizeof(float));
  const std::size_t o_q = sreserve(M * q_dim * 2);
  const std::size_t o_qn = sreserve(M * q_dim * 2);
  const std::size_t o_k_lin = sreserve(M * kv_dim * 2);
  const std::size_t o_v_lin = sreserve(M * kv_dim * 2);
  const std::size_t o_kc = sreserve(M * kv_dim * 2);
  const std::size_t o_vc = sreserve(M * kv_dim * 2);
  const std::size_t o_kn = sreserve(M * kv_dim * 2);
  const std::size_t o_vn = sreserve(M * kv_dim * 2);
  const std::size_t o_r = sreserve(M * rel_dim * 2);
  const std::size_t o_rn = sreserve(M * rel_dim * 2);
  const std::size_t o_gate = sreserve(M * q_dim * 2);
  const std::size_t o_sink = sreserve(M * cfg_.num_attention_heads * 2);
  const std::size_t o_dyn_k = sreserve(M * dyn_dim * 2);
  const std::size_t o_dyn_v = sreserve(M * dyn_dim * 2);
  const std::size_t o_attn = sreserve(M * q_dim * 2);
  const std::size_t o_gated = sreserve(M * q_dim * 2);
  const std::size_t o_proj = sreserve(M * H * 2);
  const std::size_t o_attn_part =
      sreserve(kVerifyMaxRows * kDecodeAttnSplits * cfg_.num_attention_heads * (cfg_.head_dim + 2) *
               sizeof(float));
  const std::size_t o_rlogits = sreserve(M * ne * sizeof(float));
  const std::size_t o_eids = sreserve(te * sizeof(std::uint32_t));
  const std::size_t o_ew = sreserve(te * sizeof(float));
  const std::size_t o_moe_act = sreserve(std::max(te * inter * 2, te * (inter / 2 + inter / 16 + 4)));
  const std::size_t o_moe_y = sreserve(std::max(te * H * 2, M * (H / 2 + H / 16 + 4)));
  const std::size_t o_moe_out = sreserve(M * H * 2);
  const std::size_t o_moe_gu =
      sreserve(m_tiles * (2 * inter / 128) * 128 * sizeof(float) + (m_tiles + 1) * 4);
  const std::size_t o_moe_sort = sreserve((3 * te + ne + 2 + m_tiles) * 4);
  const std::size_t q_h_plane = align256(M * (H / 2)) +
                                align256(((M + 127u) & ~std::size_t(127u)) *
                                         (((H / 16u) + 3u) & ~std::size_t(3u)));
  const std::size_t q_q_plane = align256(M * (q_dim / 2)) +
                                align256(((M + 127u) & ~std::size_t(127u)) *
                                         (((q_dim / 16u) + 3u) & ~std::size_t(3u)));
  const std::size_t o_quant_tmp = sreserve(std::max({3 * q_h_plane, q_q_plane,
                                                     M * (q_dim / 2 + q_dim / 16 + 8)}));
  const std::size_t o_last_norm = sreserve(M * H * 2);
  const std::size_t o_logits =
      sreserve(kVerifyMaxRows * std::max<std::size_t>(cfg_.vocab_size, DFlash2Drafter::kVocabStride) *
               2);
  const std::size_t o_tok_ids = sreserve(M * sizeof(std::uint32_t));
  const std::size_t o_pos_ids = sreserve(M * sizeof(std::uint32_t));
  const std::size_t o_gslots = sreserve(M * sizeof(std::int64_t));
  const std::size_t o_sslots = sreserve(M * sizeof(std::int64_t));
  const std::size_t o_suppress = sreserve(sizeof(std::uint32_t));
  const std::size_t o_topk_tmp =
      sreserve(kVerifyMaxRows * kGpuTopKBlocks * kGpuTopKMax * sizeof(TopKEntry));
  const std::size_t o_topk_out = sreserve(kVerifyMaxRows * kGpuTopKMax * sizeof(TopKEntry));
  const std::size_t o_dflash_taps = sreserve(M * 4u * H * 2u);

  cudaError_t ce = cudaMalloc(&scratch_slab_, soff);
  if (ce != cudaSuccess) {
    scratch_slab_ = nullptr;
    free_runtime_buffers();
    if (err_out) *err_out = std::string("Inkling cudaMalloc scratch failed: ") + cudaGetErrorString(ce);
    return false;
  }
  scratch_bytes_ = soff;

  auto* sb = static_cast<unsigned char*>(scratch_slab_);
  d_hidden_ = sb + o_hidden;
  d_prelude_h_ = sb + o_prelude;
  d_msg_h_ = sb + o_msg_h;
  d_blocks_ = sb + o_blocks;
  d_msg_blocks_ = sb + o_msg_blks;
  d_res3_ = reinterpret_cast<float*>(sb + o_res3);
  d_msg4_ = reinterpret_cast<float*>(sb + o_msg4);
  d_normed3_ = sb + o_normed3;
  d_resid_ = reinterpret_cast<float*>(sb + o_resid);
  d_mlp_in_ = reinterpret_cast<float*>(sb + o_mlp_in);
  d_mlp_normed_ = sb + o_mlp_normed;
  d_final_out_ = reinterpret_cast<float*>(sb + o_final_out);
  d_res_sums_ = reinterpret_cast<float*>(sb + o_res_sums);
  d_gate_z_ = reinterpret_cast<float*>(sb + o_gate_z);
  d_q_ = sb + o_q;
  d_qn_ = sb + o_qn;
  d_k_lin_ = sb + o_k_lin;
  d_v_lin_ = sb + o_v_lin;
  d_kc_ = sb + o_kc;
  d_vc_ = sb + o_vc;
  d_kn_ = sb + o_kn;
  d_vn_ = sb + o_vn;
  d_r_ = sb + o_r;
  d_rn_ = sb + o_rn;
  d_gate_ = sb + o_gate;
  d_sink_ = sb + o_sink;
  d_dyn_k_ = sb + o_dyn_k;
  d_dyn_v_ = sb + o_dyn_v;
  d_attn_ = sb + o_attn;
  d_gated_ = sb + o_gated;
  d_proj_ = sb + o_proj;
  d_attn_partials_ = reinterpret_cast<float*>(sb + o_attn_part);
  d_router_logits_ = reinterpret_cast<float*>(sb + o_rlogits);
  d_expert_ids_ = reinterpret_cast<std::uint32_t*>(sb + o_eids);
  d_expert_weights_ = reinterpret_cast<float*>(sb + o_ew);
  d_moe_act_ = sb + o_moe_act;
  d_moe_y_ = sb + o_moe_y;
  d_moe_out_ = sb + o_moe_out;
  d_moe_gu_ = sb + o_moe_gu;
  d_moe_sort_ = sb + o_moe_sort;
  d_quant_tmp_ = sb + o_quant_tmp;
  d_last_normed_ = sb + o_last_norm;
  d_logits_bf16_ = sb + o_logits;
  d_tok_ids_ = reinterpret_cast<std::uint32_t*>(sb + o_tok_ids);
  d_pos_ids_ = reinterpret_cast<std::uint32_t*>(sb + o_pos_ids);
  d_global_slots_ = reinterpret_cast<std::int64_t*>(sb + o_gslots);
  d_swa_slots_ = reinterpret_cast<std::int64_t*>(sb + o_sslots);
  d_suppress_tok_ = reinterpret_cast<std::uint32_t*>(sb + o_suppress);
  d_topk_tmp_ = sb + o_topk_tmp;
  d_topk_out_ = sb + o_topk_out;
  d_dflash_taps_ = sb + o_dflash_taps;
  (void)cudaMallocHost(&h_step_pinned_, 64);
  (void)cudaMallocHost(&h_topk_pinned_, kGpuTopKMax * sizeof(TopKEntry));
  (void)cudaMallocHost(&h_verify_step_pinned_, 512);
  (void)cudaMallocHost(&h_verify_topk_pinned_, kVerifyMaxRows * kGpuTopKMax * sizeof(TopKEntry));

  // Allocate exact 48-visit verify conv journal slab (~9 MB) for lossless M=8 rollback
  {
    const std::size_t n_vis = visits_.size();
    const std::size_t conv_bytes =
        (2 * kv_dim + 2 * H) * (cfg_.sconv_kernel_size - 1) * sizeof(float);
    verify_conv_state_bytes_ = static_cast<std::uint32_t>(conv_bytes);
    const std::size_t inputs_bytes = kVerifyMaxRows * (2 * kv_dim + 2 * H) * 2u;
    const std::size_t per_vis = align256(conv_bytes + inputs_bytes);
    const std::size_t slab_bytes =
        n_vis * per_vis + align256(n_vis * sizeof(float*)) + align256(n_vis * sizeof(unsigned char*)) + 256u;
    if (cudaMalloc(&d_verify_journal_slab_, slab_bytes) == cudaSuccess) {
      auto* jb = static_cast<unsigned char*>(d_verify_journal_slab_);
      std::vector<float*> h_f32(n_vis);
      std::vector<unsigned char*> h_u8(n_vis);
      for (std::size_t vi = 0; vi < n_vis; ++vi) {
        h_f32[vi] = reinterpret_cast<float*>(jb + vi * per_vis);
        h_u8[vi] = jb + vi * per_vis;
      }
      const std::size_t off_f32 = n_vis * per_vis;
      const std::size_t off_u8 = off_f32 + align256(n_vis * sizeof(float*));
      const std::size_t off_acc = off_u8 + align256(n_vis * sizeof(unsigned char*));
      d_verify_journal_f32_ptrs_ = reinterpret_cast<float**>(jb + off_f32);
      d_verify_journal_u8_ptrs_ = reinterpret_cast<unsigned char**>(jb + off_u8);
      d_verify_accepted_ = reinterpret_cast<std::uint32_t*>(jb + off_acc);
      cudaMemcpy(d_verify_journal_f32_ptrs_, h_f32.data(), n_vis * sizeof(float*),
                 cudaMemcpyHostToDevice);
      cudaMemcpy(d_verify_journal_u8_ptrs_, h_u8.data(), n_vis * sizeof(unsigned char*),
                 cudaMemcpyHostToDevice);
    }
  }

  // Build load-time single-launch MixProjSeg table for all 48 visits (M=1 fused Q/K/V/R/Gate/Sink/DynKV!)
  {
    std::vector<MixProjSeg> all_segs;
    all_segs.reserve(visits_.size() * 8);
    visit_mix_.resize(visits_.size());
    auto* nb = static_cast<unsigned char*>(d_normed3_);
    const std::size_t rb1 = static_cast<std::size_t>(H) * 2u;
    for (std::size_t vi = 0; vi < visits_.size(); ++vi) {
      const auto& vs = visits_[vi];
      const auto& pw = phys_[vs.phys_layer];
      const bool split = vs.is_full || (vs.pass > 0);
      const void* aq = nb;
      const void* ak = split ? (nb + rb1) : nb;
      const void* av = split ? (nb + 2 * rb1) : nb;
      const std::uint32_t off = static_cast<std::uint32_t>(all_segs.size());
      std::uint32_t blk = 0;
      auto add_nvfp4 = [&](const void* a, const Nvfp4Linear& lin, void* c, std::uint32_t n) {
        all_segs.push_back(MixProjSeg{a, lin.w, lin.s, c, n, blk, lin.s2, 0u});
        blk += (n + 3u) / 4u;
      };
      auto add_bf16 = [&](const void* a, const void* w, void* c, std::uint32_t n) {
        all_segs.push_back(MixProjSeg{a, w, nullptr, c, n, blk, 1.0f, 0u});
        blk += (n + 3u) / 4u;
      };
      add_nvfp4(aq, pw.wq, d_q_, static_cast<std::uint32_t>(q_dim));
      add_nvfp4(ak, pw.wk, d_k_lin_, static_cast<std::uint32_t>(kv_dim));
      add_nvfp4(av, pw.wv, d_v_lin_, static_cast<std::uint32_t>(kv_dim));
      add_nvfp4(aq, pw.wr, d_r_, static_cast<std::uint32_t>(rel_dim));
      add_nvfp4(aq, pw.wgate, d_gate_, static_cast<std::uint32_t>(q_dim));
      add_bf16(aq, pw.sink_proj, d_sink_, cfg_.num_attention_heads);
      if (vs.is_full && pw.k_sconv_wp && pw.v_sconv_wp) {
        add_bf16(ak, pw.k_sconv_wp, d_dyn_k_, static_cast<std::uint32_t>(dyn_dim));
        add_bf16(av, pw.v_sconv_wp, d_dyn_v_, static_cast<std::uint32_t>(dyn_dim));
      }
      visit_mix_[vi] = VisitMixDesc{off, static_cast<std::uint32_t>(all_segs.size()) - off, blk};
    }
    if (cudaMalloc(&d_mix_segs_, all_segs.size() * sizeof(MixProjSeg)) == cudaSuccess) {
      cudaMemcpy(d_mix_segs_, all_segs.data(), all_segs.size() * sizeof(MixProjSeg),
                 cudaMemcpyHostToDevice);
    }
  }

  // ── 3. One-time load-time 128x4 swizzled weight SFB + cuBLASLt NVFP4 prewarm ──
  use_cublaslt_nvfp4_ = false;
  if (cublaslt_nvfp4_available() && (H % 128u == 0u) && (q_dim % 128u == 0u) &&
      (kv_dim % 128u == 0u) && (rel_dim % 128u == 0u)) {
    auto swz_bytes = [](std::size_t r, std::size_t k) -> std::size_t {
      const std::size_t rp = (r + 127u) & ~std::size_t(127u);
      const std::size_t kp = ((k / 16u) + 3u) & ~std::size_t(3u);
      return align256(rp * kp);
    };
    const std::size_t per_layer_swz = swz_bytes(q_dim, H) + swz_bytes(kv_dim, H) +
                                      swz_bytes(kv_dim, H) + swz_bytes(rel_dim, H) +
                                      swz_bytes(q_dim, H) + swz_bytes(H, q_dim);
    const std::size_t total_swz = per_layer_swz * cfg_.num_physical_layers;
    if (cudaMalloc(&sfb_swz_slab_, total_swz) == cudaSuccess) {
      auto* swp = static_cast<unsigned char*>(sfb_swz_slab_);
      std::size_t sw_off = 0;
      auto swizzle_one = [&](Nvfp4Linear& lin, std::size_t r, std::size_t k) {
        lin.s_swz = swp + sw_off;
        sw_off += swz_bytes(r, k);
        launch_swizzle_sf_nvfp4(lin.s, lin.s_swz, static_cast<std::uint32_t>(r),
                                static_cast<std::uint32_t>(k / 16u), nullptr);
      };
      for (auto& pw : phys_) {
        swizzle_one(pw.wq, q_dim, H);
        swizzle_one(pw.wk, kv_dim, H);
        swizzle_one(pw.wv, kv_dim, H);
        swizzle_one(pw.wr, rel_dim, H);
        swizzle_one(pw.wgate, q_dim, H);
        swizzle_one(pw.wo, H, q_dim);
      }
      const std::pair<std::uint32_t, std::uint32_t> shapes[4] = {
          {static_cast<std::uint32_t>(q_dim), static_cast<std::uint32_t>(H)},
          {static_cast<std::uint32_t>(kv_dim), static_cast<std::uint32_t>(H)},
          {static_cast<std::uint32_t>(rel_dim), static_cast<std::uint32_t>(H)},
          {static_cast<std::uint32_t>(H), static_cast<std::uint32_t>(q_dim)},
      };
      cublaslt_nvfp4_prewarm(shapes, 4, cfg_.prefill_chunk, nullptr);
      use_cublaslt_nvfp4_ = true;
    }
  }

  reset_cache(nullptr);
  return true;
#endif
}

void InklingEngine::reset_cache(void* stream) {
  cached_tokens_.clear();
#if GLITTER_HAS_CUDA
  auto s = static_cast<cudaStream_t>(stream);
  const std::size_t kv_dim = cfg_.num_key_value_heads * cfg_.head_dim;
  const std::size_t conv_bytes =
      (2 * kv_dim + 2 * cfg_.hidden_size) * (cfg_.sconv_kernel_size - 1) * sizeof(float);
  for (int b = 0; b < kMaxKvBanks; ++b) {
    dflash2_.reset_bank(b);
    auto& bank = banks_[b];
    for (auto& ck : bank.prefix_ckpts) {
      ck.tokens.clear();
      ck.image_spans.clear();
    }
    if (!bank.kv_slab || bank.d_conv_states.empty()) continue;
    for (float* cs : bank.d_conv_states) {
      cudaMemsetAsync(cs, 0, conv_bytes, s);
    }
  }
#else
  (void)stream;
#endif
}

bool InklingEngine::forward_chunk(const std::uint32_t* token_ids, std::uint32_t rows,
                                  std::uint32_t pos0,
                                  std::vector<std::pair<float, std::uint32_t>>& out_topk,
                                  std::uint32_t suppress_tok, void* stream, std::string* err_out,
                                  bool need_logits, bool capture_taps, bool verify_mode,
                                  const VisualOverlay* vis) {
#if !GLITTER_HAS_CUDA
  (void)token_ids;
  (void)rows;
  (void)pos0;
  (void)out_topk;
  (void)suppress_tok;
  (void)stream;
  (void)need_logits;
  (void)capture_taps;
  (void)verify_mode;
  (void)vis;
  if (err_out) *err_out = "Inkling requires CUDA build";
  return false;
#else
  auto& bank = banks_[active_bank_];
  if (rows == 0 || rows > cfg_.prefill_chunk) {
    if (err_out) *err_out = "Inkling forward_chunk invalid rows";
    return false;
  }
  if (!token_ids && !verify_mode && rows != 1u) {
    if (err_out) *err_out = "Inkling graph capture invalid rows";
    return false;
  }
  if (token_ids && pos0 + rows > bank.max_ctx) {
    if (err_out) *err_out = "Inkling context exceeds bank max_ctx";
    return false;
  }

  auto s = static_cast<cudaStream_t>(stream);
  const bool graph_capture_mode = (token_ids == nullptr);
  const bool do_journal = verify_mode && d_verify_journal_f32_ptrs_ != nullptr && rows <= kVerifyMaxRows;
  const std::uint32_t H = cfg_.hidden_size;
  const std::uint32_t nq = cfg_.num_attention_heads;
  const std::uint32_t nkv = cfg_.num_key_value_heads;
  const std::uint32_t hd = cfg_.head_dim;
  const std::uint32_t q_dim = nq * hd;
  const std::uint32_t kv_dim = nkv * hd;
  const std::uint32_t rel_dim = nq * cfg_.d_rel;
  const std::uint32_t dyn_dim = nkv * cfg_.sconv_kernel_size;
  const std::uint32_t inter = cfg_.moe_intermediate_size;
  const std::uint32_t topk = cfg_.num_experts_per_tok;
  const std::uint32_t ne = cfg_.n_routed_experts;
  const std::uint32_t max_blocks = bank.max_ctx / kKvBlockSize;
  const std::uint64_t bstride_elems = static_cast<std::uint64_t>(cfg_.prefill_chunk) * H;
  const std::size_t bstride_bytes = bstride_elems * 2;
  const std::size_t rb = static_cast<std::size_t>(rows) * H * 2;
  const std::uint64_t row_elems = static_cast<std::uint64_t>(rows) * H;
  const std::uint32_t kvs = kv_dim * (cfg_.sconv_kernel_size - 1);
  const std::uint32_t hs = H * (cfg_.sconv_kernel_size - 1);
  const std::uint32_t conv_f32s = 2u * kvs + 2u * hs;
  const std::uint32_t kv_j_bytes = kVerifyMaxRows * kv_dim * 2u;
  const std::uint32_t h_j_bytes = kVerifyMaxRows * H * 2u;
  const bool can_fused_kv =
      (rows <= 32u) && (cfg_.sconv_kernel_size == 4u) && (nkv == 8u) && (hd == 128u);

  if (!graph_capture_mode) {
    std::vector<std::uint32_t> h_pos(rows);
    std::vector<std::int64_t> h_gslots(rows), h_sslots(rows);
    for (std::uint32_t i = 0; i < rows; ++i) {
      const std::uint32_t p = pos0 + i;
      h_pos[i] = p;
      h_gslots[i] = static_cast<std::int64_t>(p);
      h_sslots[i] = static_cast<std::int64_t>(p % kSwaRingSlots);
    }
    cudaMemcpyAsync(d_tok_ids_, token_ids, rows * sizeof(std::uint32_t), cudaMemcpyHostToDevice, s);
    cudaMemcpyAsync(d_pos_ids_, h_pos.data(), rows * sizeof(std::uint32_t), cudaMemcpyHostToDevice, s);
    cudaMemcpyAsync(d_global_slots_, h_gslots.data(), rows * sizeof(std::int64_t),
                    cudaMemcpyHostToDevice, s);
    cudaMemcpyAsync(d_swa_slots_, h_sslots.data(), rows * sizeof(std::int64_t),
                    cudaMemcpyHostToDevice, s);
    if (need_logits) {
      cudaMemcpyAsync(d_suppress_tok_, &suppress_tok, sizeof(std::uint32_t),
                      cudaMemcpyHostToDevice, s);
    }
  }

  // Pre-normed embedding lookup
  launch_embed_gather(d_embed_, d_tok_ids_, d_hidden_, rows, H, s);

  // Scatter encoded vision embeddings into `<|unused_200054|>` placeholder positions (0 ms on text chunks!)
  if (vis && vis->d_vis_bf16 && vis->spans && !graph_capture_mode) {
    for (const auto& sp : *vis->spans) {
      const std::uint32_t sp_end = sp.start_pos + sp.length;
      if (sp_end <= pos0 || sp.start_pos >= pos0 + rows) continue;
      const std::uint32_t ov_lo = std::max(sp.start_pos, pos0);
      const std::uint32_t ov_hi = std::min(sp_end, pos0 + rows);
      const std::uint32_t count = ov_hi - ov_lo;
      const std::uint32_t dst_row = ov_lo - pos0;
      const std::uint32_t src_row = sp.feat_offset + (ov_lo - sp.start_pos);
      const void* src_p = static_cast<const unsigned char*>(vis->d_vis_bf16) +
                          static_cast<std::size_t>(src_row) * H * 2u;
      void* dst_p = static_cast<unsigned char*>(d_hidden_) +
                    static_cast<std::size_t>(dst_row) * H * 2u;
      cudaMemcpyAsync(dst_p, src_p, static_cast<std::size_t>(count) * H * 2u,
                      cudaMemcpyDeviceToDevice, s);
    }
  }

  auto* blk_base = static_cast<unsigned char*>(d_blocks_);
  auto* mblk_base = static_cast<unsigned char*>(d_msg_blocks_);
  auto* norm_base = static_cast<unsigned char*>(d_normed3_);

  // 48-visit looped forward pass
  for (const auto& vs : visits_) {
    const auto& pw = phys_[vs.phys_layer];
    const bool gated_inputs = (vs.pass > 0);
    const bool inputs_split = vs.is_full || gated_inputs;

    if (do_journal) {
      launch_journal_save(bank.d_conv_state_ptrs + vs.visit_idx,
                          d_verify_journal_f32_ptrs_ + vs.visit_idx, conv_f32s, s);
    }

    // Restart at loop pass 1 & 2: stash previous pass's layer-12 block + final hidden, restore prelude
    if (vs.restart) {
      cudaMemcpyAsync(mblk_base, blk_base + (vs.blocks_before + 1) * bstride_bytes, rb,
                      cudaMemcpyDeviceToDevice, s);
      cudaMemcpyAsync(d_msg_h_, d_hidden_, rb, cudaMemcpyDeviceToDevice, s);
      cudaMemcpyAsync(d_hidden_, d_prelude_h_, rb, cudaMemcpyDeviceToDevice, s);
    }

    // 1. Pre-attention AttnRes (skipped only on physical layer 0)
    const bool has_res = (pw.attn_query != nullptr);
    const std::uint32_t n_in = vs.is_full ? 3u : 1u;
    if (has_res) {
      launch_block_res(d_blocks_, nullptr, d_hidden_, pw.attn_query, d_res3_, d_res_sums_, rows, H,
                       vs.blocks_before, bstride_elems, n_in, cfg_.rms_norm_eps, s);
    }

    // 2. Cross-pass loop message + 3 attention message gates (pass 1 & 2)
    if (gated_inputs) {
      const float* mq = d_msg_queries_ + static_cast<std::size_t>(vs.loop_layer) * 4 * H;
      launch_block_res(d_msg_blocks_, nullptr, d_msg_h_, mq, d_msg4_, d_res_sums_, rows, H,
                       vs.message_blocks, bstride_elems, 4u, cfg_.rms_norm_eps, s);
      launch_msg_gates(d_res3_, d_msg4_, pw.ctrl[0].down, pw.ctrl[1].down, pw.ctrl[2].down,
                       pw.ctrl[0].forget, pw.ctrl[1].forget, pw.ctrl[2].forget, pw.ctrl[0].gain,
                       pw.ctrl[1].gain, pw.ctrl[2].gain, d_gate_z_, d_res3_, rows, H,
                       cfg_.gate_rank, 3u, vs.is_full ? row_elems : 0ull, row_elems, row_elems,
                       cfg_.rms_norm_eps, s);
    }

    // 3. Input RMSNorm -> d_normed3_ (1 stream for pass-0 SWA; 3 streams for full or pass>0)
    const std::uint32_t n_norm_streams = inputs_split ? 3u : 1u;
    const void* w0 = vs.is_full ? pw.q_norm : pw.attn_norm;
    const void* w1 = vs.is_full ? pw.k_norm : pw.attn_norm;
    const void* w2 = vs.is_full ? pw.v_norm : pw.attn_norm;
    launch_rmsnorms(has_res ? d_res3_ : nullptr, has_res ? nullptr : d_hidden_, w0, w1, w2,
                    d_normed3_, rows, H, n_norm_streams, has_res ? row_elems : 0ull,
                    cfg_.rms_norm_eps, s);

    const void* aq = norm_base;
    const void* ak = inputs_split ? (norm_base + rb) : norm_base;
    const void* av = inputs_split ? (norm_base + 2 * rb) : norm_base;

    // 4. Attention projections (M=1 fused MixProjSeg; M=2..8 dual skinny W4A16; rows>=128 cuBLASLt!)
    constexpr float kInInvGA = 32.0f;
    constexpr float kInGA = 1.0f / kInInvGA;
    constexpr float kWoInvGA = 128.0f;
    constexpr float kWoGA = 1.0f / kWoInvGA;
    const bool use_lt = use_cublaslt_nvfp4_ && rows >= 128u && pw.wq.s_swz != nullptr;
    if (rows == 1u && d_mix_segs_ != nullptr && vs.visit_idx < visit_mix_.size()) {
      const auto& vm = visit_mix_[vs.visit_idx];
      launch_proj_gemv_mixed(static_cast<const MixProjSeg*>(d_mix_segs_) + vm.offset, vm.count,
                             vm.blocks, H, s);
    } else if (rows <= 16u && (H % 64u == 0u)) {
      // Fused dual skinny_mma W4A16 for M=2..16 verify (half the activation traffic!)
      launch_skinny_w4a16(aq, rows, H, q_dim, pw.wq.w, pw.wq.s, pw.wq.s2, d_q_, q_dim, pw.wgate.w,
                          pw.wgate.s, pw.wgate.s2, d_gate_, q_dim, s);
      if (!inputs_split) {
        launch_skinny_w4a16(ak, rows, H, kv_dim, pw.wk.w, pw.wk.s, pw.wk.s2, d_k_lin_, kv_dim,
                            pw.wv.w, pw.wv.s, pw.wv.s2, d_v_lin_, kv_dim, s);
      } else {
        launch_skinny_w4a16(ak, rows, H, kv_dim, pw.wk.w, pw.wk.s, pw.wk.s2, d_k_lin_, kv_dim,
                            nullptr, nullptr, 1.0f, nullptr, 0u, s);
        launch_skinny_w4a16(av, rows, H, kv_dim, pw.wv.w, pw.wv.s, pw.wv.s2, d_v_lin_, kv_dim,
                            nullptr, nullptr, 1.0f, nullptr, 0u, s);
      }
      launch_skinny_w4a16(aq, rows, H, rel_dim, pw.wr.w, pw.wr.s, pw.wr.s2, d_r_, rel_dim, nullptr,
                          nullptr, 1.0f, nullptr, 0u, s);
      launch_small_bf16_projs(aq, pw.sink_proj, d_sink_, nq,
                              vs.is_full ? ak : nullptr, vs.is_full ? pw.k_sconv_wp : nullptr,
                              vs.is_full ? d_dyn_k_ : nullptr, vs.is_full ? dyn_dim : 0u,
                              vs.is_full ? av : nullptr, vs.is_full ? pw.v_sconv_wp : nullptr,
                              vs.is_full ? d_dyn_v_ : nullptr, vs.is_full ? dyn_dim : 0u, rows, H, s);
    } else if (use_lt) {
      const std::uint32_t n_planes = inputs_split ? 3u : 1u;
      const std::size_t q_bytes = align256(static_cast<std::size_t>(rows) * (H / 2u));
      const std::size_t sf_bytes =
          align256(static_cast<std::size_t>((rows + 127u) & ~127u) * (((H / 16u) + 3u) & ~3u));
      const std::size_t p_stride = q_bytes + sf_bytes;
      auto* qbase = static_cast<unsigned char*>(d_quant_tmp_);
      for (std::uint32_t pi = 0; pi < n_planes; ++pi) {
        const void* xp = norm_base + static_cast<std::size_t>(pi) * rb;
        void* qp = qbase + static_cast<std::size_t>(pi) * p_stride;
        void* sfp = static_cast<unsigned char*>(qp) + q_bytes;
        launch_quant_fp4_swizzled(xp, qp, sfp, rows, H, kInInvGA, s);
      }
      auto run_lt_or_fb = [&](std::uint32_t pi, const void* x_bf16, const Nvfp4Linear& lin,
                              void* out_y, std::uint32_t N_out) {
        const void* qp = qbase + static_cast<std::size_t>(pi) * p_stride;
        const void* sfp = static_cast<const unsigned char*>(qp) + q_bytes;
        if (!cublaslt_nvfp4_gemm(qp, sfp, lin.w, lin.s_swz, kInGA * lin.s2, out_y, rows, N_out, H,
                                 s)) {
          launch_nvfp4_linear(x_bf16, lin.w, lin.s, lin.s2, out_y, nullptr, rows, N_out, H, s);
        }
      };
      const std::uint32_t pk = inputs_split ? 1u : 0u;
      const std::uint32_t pv = inputs_split ? 2u : 0u;
      run_lt_or_fb(0u, aq, pw.wq, d_q_, q_dim);
      run_lt_or_fb(pk, ak, pw.wk, d_k_lin_, kv_dim);
      run_lt_or_fb(pv, av, pw.wv, d_v_lin_, kv_dim);
      run_lt_or_fb(0u, aq, pw.wr, d_r_, rel_dim);
      run_lt_or_fb(0u, aq, pw.wgate, d_gate_, q_dim);
      launch_small_bf16_projs(aq, pw.sink_proj, d_sink_, nq,
                              vs.is_full ? ak : nullptr, vs.is_full ? pw.k_sconv_wp : nullptr,
                              vs.is_full ? d_dyn_k_ : nullptr, vs.is_full ? dyn_dim : 0u,
                              vs.is_full ? av : nullptr, vs.is_full ? pw.v_sconv_wp : nullptr,
                              vs.is_full ? d_dyn_v_ : nullptr, vs.is_full ? dyn_dim : 0u, rows, H, s);
    } else {
      launch_nvfp4_linear(aq, pw.wq.w, pw.wq.s, pw.wq.s2, d_q_, d_quant_tmp_, rows, q_dim, H, s);
      launch_nvfp4_linear(ak, pw.wk.w, pw.wk.s, pw.wk.s2, d_k_lin_, d_quant_tmp_, rows, kv_dim, H,
                          s);
      launch_nvfp4_linear(av, pw.wv.w, pw.wv.s, pw.wv.s2, d_v_lin_, d_quant_tmp_, rows, kv_dim, H,
                          s);
      launch_nvfp4_linear(aq, pw.wr.w, pw.wr.s, pw.wr.s2, d_r_, d_quant_tmp_, rows, rel_dim, H, s);
      launch_nvfp4_linear(aq, pw.wgate.w, pw.wgate.s, pw.wgate.s2, d_gate_, d_quant_tmp_, rows,
                          q_dim, H, s);
      launch_small_bf16_projs(aq, pw.sink_proj, d_sink_, nq,
                              vs.is_full ? ak : nullptr, vs.is_full ? pw.k_sconv_wp : nullptr,
                              vs.is_full ? d_dyn_k_ : nullptr, vs.is_full ? dyn_dim : 0u,
                              vs.is_full ? av : nullptr, vs.is_full ? pw.v_sconv_wp : nullptr,
                              vs.is_full ? d_dyn_v_ : nullptr, vs.is_full ? dyn_dim : 0u, rows, H, s);
    }

    // 5. Head epilogues (Q & R L2-clip + log-length scaling on global layers)
    const std::uint32_t* log_pos = vs.is_full ? d_pos_ids_ : nullptr;
    launch_head_norm(d_q_, d_qn_, pw.q_clip, log_pos, rows, nq, hd, 0u, cfg_.qk_l2_clip,
                     cfg_.log_scaling_n_floor, cfg_.log_scaling_alpha, s);
    launch_head_norm(d_r_, d_rn_, pw.rel_clip, log_pos, rows, nq, cfg_.d_rel, 0u, cfg_.rel_l2_clip,
                     cfg_.log_scaling_n_floor, cfg_.log_scaling_alpha, s);

    // 6. K & V short causal convs -> K L2-clip, V gamma-free RMSNorm -> BF16 KV cache write
    float* const* v_state_ptr = bank.d_conv_state_ptrs + vs.visit_idx;
    if (do_journal) {
      launch_journal_inputs(d_k_lin_, d_verify_journal_u8_ptrs_ + vs.visit_idx,
                            verify_conv_state_bytes_, rows * kv_dim, s);
      launch_journal_inputs(d_v_lin_, d_verify_journal_u8_ptrs_ + vs.visit_idx,
                            verify_conv_state_bytes_ + kv_j_bytes, rows * kv_dim, s);
    }
    const std::int64_t* kv_slots = vs.is_full ? d_global_slots_ : d_swa_slots_;
    const int* kv_bt = vs.is_full ? bank.d_global_bt : bank.d_swa_bt;
    if (can_fused_kv) {
      launch_kv_conv_norm_cache(d_k_lin_, d_v_lin_, v_state_ptr, 0u, kvs, pw.k_sconv_w,
                                pw.v_sconv_w, vs.is_full ? d_dyn_k_ : nullptr,
                                vs.is_full ? d_dyn_v_ : nullptr, bank.d_k_pool[vs.visit_idx],
                                bank.d_v_pool[vs.visit_idx], kv_slots, rows, dyn_dim, kKvBlockSize,
                                cfg_.qk_l2_clip, cfg_.rms_norm_eps, s);
    } else {
      launch_short_conv(d_k_lin_, d_kc_, nullptr, nullptr, nullptr, nullptr, false, ConvMode::Plain,
                        v_state_ptr, 0u, pw.k_sconv_w, vs.is_full ? d_dyn_k_ : nullptr, rows, kv_dim,
                        cfg_.sconv_kernel_size, dyn_dim, hd, s);
      launch_short_conv(d_v_lin_, d_vc_, nullptr, nullptr, nullptr, nullptr, false, ConvMode::Plain,
                        v_state_ptr, kvs, pw.v_sconv_w, vs.is_full ? d_dyn_v_ : nullptr, rows, kv_dim,
                        cfg_.sconv_kernel_size, dyn_dim, hd, s);
      launch_head_norm(d_kc_, d_kn_, nullptr, nullptr, rows, nkv, hd, 0u, cfg_.qk_l2_clip,
                       cfg_.log_scaling_n_floor, cfg_.log_scaling_alpha, s);
      launch_head_norm(d_vc_, d_vn_, nullptr, nullptr, rows, nkv, hd, 1u, cfg_.rms_norm_eps,
                       cfg_.log_scaling_n_floor, cfg_.log_scaling_alpha, s);
      launch_kv_write(d_kn_, d_vn_, bank.d_k_pool[vs.visit_idx], bank.d_v_pool[vs.visit_idx], kv_slots,
                      rows, nkv, hd, kKvBlockSize, s);
    }

    // 7. Attention + 8. Output projection wo (MR2..8 shared-KV decode attn for verify!)
    const std::uint32_t win = vs.is_full ? 0u : cfg_.sliding_window_size;
    const bool wo_lt = use_lt && pw.wo.s_swz != nullptr;
    const bool wo_fused_epilogue = wo_lt && ((rows % 128u) == 0u);
    const std::size_t wo_q_bytes = align256(static_cast<std::size_t>(rows) * (q_dim / 2u));
    void* wo_q_ptr = d_quant_tmp_;
    void* wo_sf_ptr = static_cast<unsigned char*>(d_quant_tmp_) + wo_q_bytes;
    if (rows == 1u) {
      launch_decode_attn(d_qn_, bank.d_k_pool[vs.visit_idx], bank.d_v_pool[vs.visit_idx], d_attn_partials_,
                         d_attn_, kv_bt, d_pos_ids_, d_rn_, pw.rel_bf16, d_sink_, max_blocks,
                         kDecodeAttnSplits, nq, nkv, hd, kKvBlockSize, win, cfg_.d_rel,
                         cfg_.rel_extent, s);
      launch_gate_mul(d_attn_, d_gate_, d_gated_, rows * q_dim, s);
    } else if (rows <= kVerifyMaxRows) {
      launch_decode_attn_mr(d_qn_, bank.d_k_pool[vs.visit_idx], bank.d_v_pool[vs.visit_idx],
                            d_attn_partials_, d_attn_, kv_bt, d_pos_ids_, d_rn_, pw.rel_bf16,
                            d_sink_, rows, max_blocks, kDecodeAttnSplits, nq, nkv, hd, kKvBlockSize,
                            win, cfg_.d_rel, cfg_.rel_extent, s);
      launch_gate_mul(d_attn_, d_gate_, d_gated_, rows * q_dim, s);
    } else if (wo_fused_epilogue) {
      launch_flash_prefill_attn(d_qn_, bank.d_k_pool[vs.visit_idx], bank.d_v_pool[vs.visit_idx], d_gated_,
                                d_gate_, kv_bt, d_rn_, pw.rel_lanes, d_sink_, rows, pos0, nq, nkv,
                                hd, kKvBlockSize, win, cfg_.rel_extent, s, wo_q_ptr, wo_sf_ptr,
                                kWoInvGA);
    } else {
      launch_flash_prefill_attn(d_qn_, bank.d_k_pool[vs.visit_idx], bank.d_v_pool[vs.visit_idx], d_gated_,
                                d_gate_, kv_bt, d_rn_, pw.rel_lanes, d_sink_, rows, pos0, nq, nkv,
                                hd, kKvBlockSize, win, cfg_.rel_extent, s);
    }

    if (wo_lt) {
      if (!wo_fused_epilogue) {
        launch_quant_fp4_swizzled(d_gated_, wo_q_ptr, wo_sf_ptr, rows, q_dim, kWoInvGA, s);
      }
      if (!cublaslt_nvfp4_gemm(wo_q_ptr, wo_sf_ptr, pw.wo.w, pw.wo.s_swz, kWoGA * pw.wo.s2,
                               d_proj_, rows, H, q_dim, s)) {
        launch_nvfp4_linear(d_gated_, pw.wo.w, pw.wo.s, pw.wo.s2, d_proj_, nullptr, rows, H, q_dim,
                            s);
      }
    } else {
      launch_nvfp4_linear(d_gated_, pw.wo.w, pw.wo.s, pw.wo.s2, d_proj_, d_quant_tmp_, rows, H,
                          q_dim, s);
    }
    if (do_journal) {
      launch_journal_inputs(d_proj_, d_verify_journal_u8_ptrs_ + vs.visit_idx,
                            verify_conv_state_bytes_ + 2u * kv_j_bytes, rows * H, s);
    }
    launch_short_conv(d_proj_, nullptr, d_hidden_, nullptr, d_resid_, nullptr, vs.boundary,
                      ConvMode::AddTo, v_state_ptr, 2 * kvs, pw.attn_sconv_w, nullptr, rows, H,
                      cfg_.sconv_kernel_size, dyn_dim, H, s);

    // 9. Boundary push + Pre-MLP AttnRes + 4th loop message gate + MLP RMSNorm
    if (vs.boundary) {
      cudaMemcpyAsync(blk_base + vs.blocks_before * bstride_bytes, d_hidden_, rb,
                      cudaMemcpyDeviceToDevice, s);
    }
    const std::uint32_t nb_mlp = vs.blocks_before + (vs.boundary ? 1u : 0u);
    launch_block_res(d_blocks_, d_resid_, nullptr, pw.mlp_query, d_mlp_in_, d_res_sums_, rows, H,
                     nb_mlp, bstride_elems, 1u, cfg_.rms_norm_eps, s);
    if (gated_inputs) {
      const float* mlp_msg = d_msg4_ + 3 * row_elems;
      launch_msg_gates(d_mlp_in_, mlp_msg, pw.ctrl[3].down, nullptr, nullptr, pw.ctrl[3].forget,
                       nullptr, nullptr, pw.ctrl[3].gain, nullptr, nullptr, d_gate_z_, d_mlp_in_,
                       rows, H, cfg_.gate_rank, 1u, 0ull, 0ull, 0ull, cfg_.rms_norm_eps, s);
    }
    launch_rmsnorms(d_mlp_in_, nullptr, pw.mlp_norm, nullptr, nullptr, d_mlp_normed_, rows, H, 1u,
                    0ull, cfg_.rms_norm_eps, s);

    // 10. Router + 128E top-8 NVFP4 MoE + post-MLP short conv -> hidden
    launch_router_logits(d_mlp_normed_, pw.router_w, d_router_logits_, rows, ne, H, s);
    launch_moe_route(d_router_logits_, pw.router_b, d_expert_ids_, d_expert_weights_, rows, ne,
                     topk, cfg_.route_scale, s);
    launch_moe_nvfp4(d_mlp_normed_, pw.w13_w, pw.w13_s, pw.w13_s2, pw.w2_w, pw.w2_s, pw.w2_s2,
                     d_expert_ids_, d_expert_weights_, d_moe_out_, d_moe_act_, d_moe_y_, d_moe_gu_,
                     d_moe_sort_, rows, topk, H, inter, ne, cfg_.mlp_gate_softcap,
                     cfg_.mlp_up_softcap, num_sms_, s);
    if (do_journal) {
      launch_journal_inputs(d_moe_out_, d_verify_journal_u8_ptrs_ + vs.visit_idx,
                            verify_conv_state_bytes_ + 2u * kv_j_bytes + h_j_bytes, rows * H, s);
    }
    launch_short_conv(d_moe_out_, nullptr, nullptr, d_resid_, nullptr, d_hidden_, false,
                      ConvMode::Finish, v_state_ptr, 2 * kvs + hs, pw.mlp_sconv_w, nullptr, rows, H,
                      cfg_.sconv_kernel_size, dyn_dim, H, s);

    if (vs.save_prelude) {
      cudaMemcpyAsync(d_prelude_h_, d_hidden_, rb, cudaMemcpyDeviceToDevice, s);
    }

    // Final AttnRes on visit 47
    if (vs.last) {
      launch_block_res(d_blocks_, nullptr, d_hidden_, d_output_query_, d_final_out_, d_res_sums_,
                       rows, H, nb_mlp, bstride_elems, 1u, cfg_.rms_norm_eps, s);
      launch_f32_to_bf16(d_final_out_, d_hidden_, rows * H, s);
    }

    // DFlash2 target hidden taps: visits 4, 22, 40 (inputs to visits 5, 23, 41)
    if (capture_taps && d_dflash_taps_ != nullptr) {
      if (vs.visit_idx == 4u) {
        launch_pack_tap_bf16(d_hidden_, d_dflash_taps_, rows, H, 0u, s);
      } else if (vs.visit_idx == 22u) {
        launch_pack_tap_bf16(d_hidden_, d_dflash_taps_, rows, H, 1u, s);
      } else if (vs.visit_idx == 40u) {
        launch_pack_tap_bf16(d_hidden_, d_dflash_taps_, rows, H, 2u, s);
      }
    }
  }

  // Final RMSNorm for all rows when capturing DFlash2 tap 3 or verifying all rows!
  const bool need_all_final_norm = capture_taps || verify_mode;
  if (need_all_final_norm) {
    launch_rmsnorms(nullptr, d_hidden_, d_final_norm_, nullptr, nullptr, d_last_normed_, rows, H, 1u,
                    0ull, cfg_.rms_norm_eps, s);
    if (capture_taps && d_dflash_taps_ != nullptr) {
      launch_pack_tap_bf16(d_last_normed_, d_dflash_taps_, rows, H, 3u, s);
    }
  }

  if (!need_logits) {
    return true;
  }

  if (verify_mode) {
    // All `rows` verify rows -> skinny W4A16 lm_head -> softcap -> batched GPU Top-64!
    constexpr std::uint32_t kVStride = DFlash2Drafter::kVocabStride;
    launch_skinny_w4a16(d_last_normed_, rows, H, kVStride, lm_head_.w, lm_head_.s, lm_head_.s2,
                        d_logits_bf16_, cfg_.unpadded_vocab_size, nullptr, nullptr, 1.0f, nullptr,
                        0u, s);
    launch_logit_softcap(d_logits_bf16_, rows * kVStride, cfg_.final_logit_softcap, s);
    launch_topk_bf16_batch(d_logits_bf16_, rows, cfg_.unpadded_vocab_size, kVStride,
                           d_suppress_tok_, static_cast<TopKEntry*>(d_topk_tmp_),
                           static_cast<TopKEntry*>(d_topk_out_), kGpuTopKMax, s);
    return true;
  }

  // Standard M=1 or prefill last-row logits
  const void* last_norm_ptr = nullptr;
  if (need_all_final_norm) {
    last_norm_ptr =
        static_cast<const unsigned char*>(d_last_normed_) + static_cast<std::size_t>(rows - 1) * H * 2;
  } else {
    const void* last_h =
        static_cast<const unsigned char*>(d_hidden_) + static_cast<std::size_t>(rows - 1) * H * 2;
    launch_rmsnorms(nullptr, last_h, d_final_norm_, nullptr, nullptr, d_last_normed_, 1u, H, 1u,
                    0ull, cfg_.rms_norm_eps, s);
    last_norm_ptr = d_last_normed_;
  }
  launch_nvfp4_linear(last_norm_ptr, lm_head_.w, lm_head_.s, lm_head_.s2, d_logits_bf16_, nullptr,
                      1u, cfg_.unpadded_vocab_size, H, s);
  launch_logit_softcap(d_logits_bf16_, cfg_.unpadded_vocab_size, cfg_.final_logit_softcap, s);
  launch_topk_bf16(d_logits_bf16_, cfg_.unpadded_vocab_size, d_suppress_tok_,
                   static_cast<TopKEntry*>(d_topk_tmp_), static_cast<TopKEntry*>(d_topk_out_),
                   kGpuTopKMax, s);

  if (graph_capture_mode) {
    return true;
  }

  auto* h_top = static_cast<TopKEntry*>(h_topk_pinned_);
  TopKEntry stack_top[kGpuTopKMax];
  TopKEntry* dst = h_top ? h_top : stack_top;
  cudaMemcpyAsync(dst, d_topk_out_, kGpuTopKMax * sizeof(TopKEntry), cudaMemcpyDeviceToHost, s);
  cudaError_t ce = cudaStreamSynchronize(s);
  if (ce != cudaSuccess) {
    if (err_out) *err_out = std::string("Inkling CUDA execution error: ") + cudaGetErrorString(ce);
    return false;
  }

  out_topk.resize(kGpuTopKMax);
  for (std::uint32_t i = 0; i < kGpuTopKMax; ++i) {
    out_topk[i] = {dst[i].val, dst[i].id};
  }
  return true;
#endif
}

bool InklingEngine::decode_step_fast(std::uint32_t tok_id, std::uint32_t pos,
                                     std::uint32_t suppress_tok,
                                     std::vector<std::pair<float, std::uint32_t>>& out_topk,
                                     void* stream, std::string* err_out) {
#if !GLITTER_HAS_CUDA
  (void)tok_id;
  (void)pos;
  (void)suppress_tok;
  (void)out_topk;
  (void)stream;
  if (err_out) *err_out = "Inkling requires CUDA build";
  return false;
#else
  auto& bank = banks_[active_bank_];
  if (pos >= bank.max_ctx) {
    if (err_out) *err_out = "Inkling context exceeds bank max_ctx";
    return false;
  }
  auto s = static_cast<cudaStream_t>(stream);
  if (s == nullptr) {
    return forward_chunk(&tok_id, 1u, pos, out_topk, suppress_tok, stream, err_out, true);
  }

  struct StepScalars {
    std::uint32_t tok;
    std::uint32_t pos;
    std::uint32_t suppress;
    std::uint32_t pad;
    std::int64_t gslot;
    std::int64_t sslot;
  };
  StepScalars stack_sc{};
  auto* sc = h_step_pinned_ ? static_cast<StepScalars*>(h_step_pinned_) : &stack_sc;
  sc->tok = tok_id;
  sc->pos = pos;
  sc->suppress = suppress_tok;
  sc->pad = 0;
  sc->gslot = static_cast<std::int64_t>(pos);
  sc->sslot = static_cast<std::int64_t>(pos % kSwaRingSlots);

  cudaMemcpyAsync(d_tok_ids_, &sc->tok, sizeof(std::uint32_t), cudaMemcpyHostToDevice, s);
  cudaMemcpyAsync(d_pos_ids_, &sc->pos, sizeof(std::uint32_t), cudaMemcpyHostToDevice, s);
  cudaMemcpyAsync(d_suppress_tok_, &sc->suppress, sizeof(std::uint32_t), cudaMemcpyHostToDevice, s);
  cudaMemcpyAsync(d_global_slots_, &sc->gslot, sizeof(std::int64_t), cudaMemcpyHostToDevice, s);
  cudaMemcpyAsync(d_swa_slots_, &sc->sslot, sizeof(std::int64_t), cudaMemcpyHostToDevice, s);

  if (!bank.decode_graph_exec) {
    cudaError_t cap_err = cudaStreamBeginCapture(s, cudaStreamCaptureModeRelaxed);
    if (cap_err == cudaSuccess) {
      std::vector<std::pair<float, std::uint32_t>> dummy;
      const bool ok = forward_chunk(nullptr, 1u, 0u, dummy, 0xFFFFFFFFu, stream, err_out, true);
      cudaGraph_t graph = nullptr;
      cudaError_t end_err = cudaStreamEndCapture(s, &graph);
      if (ok && end_err == cudaSuccess && graph != nullptr) {
        cudaGraphExec_t exec = nullptr;
        cudaError_t inst_err = cudaGraphInstantiate(&exec, graph, nullptr, nullptr, 0);
        cudaGraphDestroy(graph);
        if (inst_err == cudaSuccess && exec != nullptr) {
          bank.decode_graph_exec = exec;
        }
      } else if (graph != nullptr) {
        cudaGraphDestroy(graph);
      }
    }
  }

  if (bank.decode_graph_exec) {
    cudaError_t le = cudaGraphLaunch(static_cast<cudaGraphExec_t>(bank.decode_graph_exec), s);
    if (le != cudaSuccess) {
      if (err_out) *err_out = std::string("Inkling CUDA graph launch error: ") + cudaGetErrorString(le);
      return false;
    }
  } else {
    std::vector<std::pair<float, std::uint32_t>> dummy;
    if (!forward_chunk(nullptr, 1u, 0u, dummy, suppress_tok, stream, err_out, true)) return false;
  }

  auto* h_top = static_cast<TopKEntry*>(h_topk_pinned_);
  TopKEntry stack_top[kGpuTopKMax];
  TopKEntry* dst = h_top ? h_top : stack_top;
  cudaMemcpyAsync(dst, d_topk_out_, kGpuTopKMax * sizeof(TopKEntry), cudaMemcpyDeviceToHost, s);
  cudaError_t ce = cudaStreamSynchronize(s);
  if (ce != cudaSuccess) {
    if (err_out) *err_out = std::string("Inkling CUDA decode sync error: ") + cudaGetErrorString(ce);
    return false;
  }

  out_topk.resize(kGpuTopKMax);
  for (std::uint32_t i = 0; i < kGpuTopKMax; ++i) {
    out_topk[i] = {dst[i].val, dst[i].id};
  }
  return true;
#endif
}

bool InklingEngine::verify_step_fast(
    const std::uint32_t* block_ids, std::uint32_t k_rows, std::uint32_t pos0,
    std::uint32_t suppress_tok,
    std::vector<std::pair<float, std::uint32_t>> out_topks[DFlash2Drafter::kBlockSize],
    void* stream, std::string* err_out) {
#if !GLITTER_HAS_CUDA
  (void)block_ids;
  (void)k_rows;
  (void)pos0;
  (void)suppress_tok;
  (void)out_topks;
  (void)stream;
  if (err_out) *err_out = "Inkling requires CUDA build";
  return false;
#else
  constexpr std::uint32_t kMaxK = DFlash2Drafter::kBlockSize;
  const std::uint32_t K = std::clamp(k_rows, 2u, kMaxK);
  auto& bank = banks_[active_bank_];
  if (pos0 + K > bank.max_ctx) {
    if (err_out) *err_out = "Inkling verify context exceeds bank max_ctx";
    return false;
  }
  auto s = static_cast<cudaStream_t>(stream);

  struct VerifyStepScalars {
    std::uint32_t toks[kMaxK];
    std::uint32_t pos[kMaxK];
    std::uint32_t suppress;
    std::uint32_t pad;
    std::int64_t gslots[kMaxK];
    std::int64_t sslots[kMaxK];
  };
  VerifyStepScalars stack_sc{};
  auto* sc = h_verify_step_pinned_ ? static_cast<VerifyStepScalars*>(h_verify_step_pinned_)
                                   : &stack_sc;
  for (std::uint32_t i = 0; i < K; ++i) {
    const std::uint32_t p = pos0 + i;
    sc->toks[i] = block_ids[i];
    sc->pos[i] = p;
    sc->gslots[i] = static_cast<std::int64_t>(p);
    sc->sslots[i] = static_cast<std::int64_t>(p % kSwaRingSlots);
  }
  sc->suppress = suppress_tok;
  sc->pad = 0u;

  cudaMemcpyAsync(d_tok_ids_, sc->toks, K * sizeof(std::uint32_t), cudaMemcpyHostToDevice, s);
  cudaMemcpyAsync(d_pos_ids_, sc->pos, K * sizeof(std::uint32_t), cudaMemcpyHostToDevice, s);
  cudaMemcpyAsync(d_suppress_tok_, &sc->suppress, sizeof(std::uint32_t), cudaMemcpyHostToDevice, s);
  cudaMemcpyAsync(d_global_slots_, sc->gslots, K * sizeof(std::int64_t), cudaMemcpyHostToDevice, s);
  cudaMemcpyAsync(d_swa_slots_, sc->sslots, K * sizeof(std::int64_t), cudaMemcpyHostToDevice, s);

  if (s != nullptr && !bank.verify_graph_exec[K]) {
    cudaError_t cap_err = cudaStreamBeginCapture(s, cudaStreamCaptureModeRelaxed);
    if (cap_err == cudaSuccess) {
      std::vector<std::pair<float, std::uint32_t>> dummy;
      const bool ok = forward_chunk(nullptr, K, 0u, dummy, 0xFFFFFFFFu, stream, err_out, true, true,
                                    true);
      cudaGraph_t graph = nullptr;
      cudaError_t end_err = cudaStreamEndCapture(s, &graph);
      if (ok && end_err == cudaSuccess && graph != nullptr) {
        cudaGraphExec_t exec = nullptr;
        cudaError_t inst_err = cudaGraphInstantiate(&exec, graph, nullptr, nullptr, 0);
        cudaGraphDestroy(graph);
        if (inst_err == cudaSuccess && exec != nullptr) {
          bank.verify_graph_exec[K] = exec;
        }
      } else if (graph != nullptr) {
        cudaGraphDestroy(graph);
      }
    }
  }

  if (s != nullptr && bank.verify_graph_exec[K]) {
    cudaError_t le = cudaGraphLaunch(static_cast<cudaGraphExec_t>(bank.verify_graph_exec[K]), s);
    if (le != cudaSuccess) {
      if (err_out) *err_out = std::string("Inkling verify graph launch error: ") + cudaGetErrorString(le);
      return false;
    }
  } else {
    std::vector<std::pair<float, std::uint32_t>> dummy;
    if (!forward_chunk(nullptr, K, 0u, dummy, suppress_tok, stream, err_out, true, true, true)) {
      return false;
    }
  }

  auto* h_top = static_cast<TopKEntry*>(h_verify_topk_pinned_);
  TopKEntry stack_top[kMaxK * kGpuTopKMax];
  TopKEntry* dst = h_top ? h_top : stack_top;
  cudaMemcpyAsync(dst, d_topk_out_, K * kGpuTopKMax * sizeof(TopKEntry), cudaMemcpyDeviceToHost, s);
  cudaError_t ce = cudaStreamSynchronize(s);
  if (ce != cudaSuccess) {
    if (err_out) *err_out = std::string("Inkling verify sync error: ") + cudaGetErrorString(ce);
    return false;
  }

  for (std::uint32_t r = 0; r < K; ++r) {
    out_topks[r].resize(kGpuTopKMax);
    for (std::uint32_t i = 0; i < kGpuTopKMax; ++i) {
      const auto& e = dst[r * kGpuTopKMax + i];
      out_topks[r][i] = {e.val, e.id};
    }
  }
  return true;
#endif
}

void InklingEngine::rollback_verify_conv(std::uint32_t accepted_rows, std::uint32_t k_verify,
                                         void* stream) {
#if !GLITTER_HAS_CUDA
  (void)accepted_rows;
  (void)k_verify;
  (void)stream;
#else
  if (accepted_rows >= k_verify || d_verify_journal_u8_ptrs_ == nullptr ||
      d_verify_accepted_ == nullptr) {
    return;
  }
  auto& bank = banks_[active_bank_];
  auto s = static_cast<cudaStream_t>(stream);
  std::uint32_t* h_acc =
      h_verify_step_pinned_
          ? reinterpret_cast<std::uint32_t*>(static_cast<unsigned char*>(h_verify_step_pinned_) + 256)
          : &accepted_rows;
  *h_acc = accepted_rows;
  cudaMemcpyAsync(d_verify_accepted_, h_acc, sizeof(std::uint32_t), cudaMemcpyHostToDevice, s);
  const std::uint32_t kv_dim = cfg_.num_key_value_heads * cfg_.head_dim;
  for (std::size_t vi = 0; vi < visits_.size(); ++vi) {
    launch_journal_rollback(bank.d_conv_state_ptrs + vi, d_verify_journal_u8_ptrs_ + vi,
                            d_verify_accepted_, k_verify, verify_conv_state_bytes_, kv_dim,
                            cfg_.hidden_size, cfg_.sconv_kernel_size, kVerifyMaxRows, stream);
  }
#endif
}

namespace {

// Build exact normalized target probabilities over topk[0..cut-1] after top_k, temperature, top_p.
std::size_t build_target_probs(const std::vector<std::pair<float, std::uint32_t>>& topk,
                               const GenerateParams& params, double probs_out[64]) {
  if (topk.empty()) return 0;
  const std::uint32_t k = std::min<std::uint32_t>(
      params.top_k > 0 ? params.top_k : 40u, static_cast<std::uint32_t>(topk.size()));
  const std::uint32_t kc = std::min<std::uint32_t>(k, 64u);
  const float inv_t = 1.0f / params.temperature;
  const float mx = topk[0].first * inv_t;
  double sum = 0.0;
  for (std::uint32_t i = 0; i < kc; ++i) {
    probs_out[i] = std::exp(static_cast<double>(topk[i].first * inv_t - mx));
    sum += probs_out[i];
  }
  if (sum <= 0.0) {
    probs_out[0] = 1.0;
    return 1;
  }
  for (std::uint32_t i = 0; i < kc; ++i) probs_out[i] /= sum;

  std::size_t cut = kc;
  if (params.top_p > 0.0f && params.top_p < 1.0f) {
    double cum = 0.0;
    for (std::size_t i = 0; i < kc; ++i) {
      cum += probs_out[i];
      if (cum >= params.top_p) {
        cut = i + 1;
        break;
      }
    }
  }
  double csum = 0.0;
  for (std::size_t i = 0; i < cut; ++i) csum += probs_out[i];
  if (csum > 0.0) {
    for (std::size_t i = 0; i < cut; ++i) probs_out[i] /= csum;
  } else {
    probs_out[0] = 1.0;
    return 1;
  }
  return cut;
}

double uniform01(std::uint64_t& rng_state) {
  return static_cast<double>(xorshift64(rng_state) >> 11) * (1.0 / 9007199254740992.0);
}

bool has_thought_boundary(std::string_view piece) {
  for (char c : piece) {
    if (c == '.' || c == '?' || c == '!' || c == '\n' || c == ';') return true;
  }
  return piece.find("\xE2\x80\x94") != std::string_view::npos;
}

std::uint32_t conf_bin(float c) {
  static constexpr float kEdges[10] = {
      -1.5f, -1.0f, -0.7f, -0.5f, -0.35f, -0.22f, -0.12f, -0.06f, -0.03f, -0.01f};
  if (std::isnan(c)) return 0u;
  std::uint32_t b = 0u;
  for (float e : kEdges) {
    if (c >= e) ++b;
  }
  return b;
}

}  // namespace

std::uint32_t InklingEngine::DFlashConfPolicy::choose_verify_k(
    const float conf[DFlash2Drafter::kBlockSize], std::uint32_t max_k, std::uint32_t pos) {
  static constexpr float kPrior[kBins] = {
      0.12f, 0.16f, 0.25f, 0.35f, 0.42f, 0.48f, 0.55f, 0.62f, 0.68f, 0.76f, 0.95f};
  static constexpr float kPriorW = 8.0f;
  static constexpr float kPoolW = 8.0f;
  // Measured GB10 step time (propose ~4.1ms + target verify(K) + ctx KV scaling at 12K)
  static constexpr float kBaseMs[9] = {0.0f, 19.2f, 28.6f, 33.9f, 39.2f, 42.9f, 46.5f, 49.9f, 53.3f};
  static constexpr float kCtx12kMs[9] = {0.0f, 3.4f, 3.2f, 4.4f, 5.5f, 7.5f, 8.7f, 9.9f, 11.0f};

  const std::uint32_t hi = std::clamp(max_k, 2u, DFlash2Drafter::kBlockSize);
  ++steps;
  if ((steps & 63ull) == 0ull) return hi;  // Periodic full-width probe keeps deep bins calibrated

  const float ctx_scale = static_cast<float>(pos) * (1.0f / 12000.0f);
  float survival = 1.0f;
  float exp_toks = 1.0f;  // Anchor token is always committed
  std::uint32_t best_k = 2u;
  float best_rate = -1.0f;

  for (std::uint32_t k = 2u; k <= hi; ++k) {
    const std::uint32_t d = k - 2u;  // draft depth 0..6 (corresponds to conf[d + 1])
    const std::uint32_t b = conf_bin(conf[d + 1u]);
    float col_acc = 0.0f;
    float col_ver = 0.0f;
    for (std::uint32_t r = 0u; r < kMaxDrafts; ++r) {
      col_acc += accepted[r][b];
      col_ver += verified[r][b];
    }
    const float pooled = (col_acc + kPriorW * kPrior[b]) / (col_ver + kPriorW);
    const float rate = (accepted[d][b] + kPoolW * pooled) / (verified[d][b] + kPoolW);
    survival *= rate;
    exp_toks += survival;
    const float cost = kBaseMs[k] + kCtx12kMs[k] * ctx_scale;
    const float tok_per_ms = exp_toks / cost;
    if (tok_per_ms > best_rate) {
      best_rate = tok_per_ms;
      best_k = k;
    }
  }
  return best_k;
}

void InklingEngine::DFlashConfPolicy::record(const float conf[DFlash2Drafter::kBlockSize],
                                             std::uint32_t drafted, std::uint32_t accepted_drafts) {
  static constexpr float kDecay = 0.995f;
  for (std::uint32_t r = 0u; r < kMaxDrafts; ++r) {
    for (std::uint32_t b = 0u; b < kBins; ++b) {
      verified[r][b] *= kDecay;
      accepted[r][b] *= kDecay;
    }
  }
  const std::uint32_t obs = std::min(drafted, std::min(kMaxDrafts, accepted_drafts + 1u));
  for (std::uint32_t d = 0u; d < obs; ++d) {
    const std::uint32_t b = conf_bin(conf[d + 1u]);
    verified[d][b] += 1.0f;
    if (d < accepted_drafts) accepted[d][b] += 1.0f;
  }
}

std::uint32_t InklingEngine::sample_topk(const std::vector<std::pair<float, std::uint32_t>>& topk,
                                         const GenerateParams& params,
                                         std::uint64_t& rng_state) const {
  if (topk.empty()) return cfg_.eos_token_id;
  if (params.temperature <= 1e-4f) {
    return topk[0].second;
  }
  double probs[64];
  const std::size_t cut = build_target_probs(topk, params, probs);
  if (cut == 0) return cfg_.eos_token_id;
  const double u = uniform01(rng_state);
  double acc = 0.0;
  for (std::size_t i = 0; i < cut; ++i) {
    acc += probs[i];
    if (u <= acc) return topk[i].second;
  }
  return topk[cut - 1].second;
}

std::string InklingEngine::format_chat_prompt(
    const std::vector<ChatMessage>& messages, std::string_view reasoning_effort,
    std::string_view tools_json, std::vector<std::size_t>* ckpt_char_offsets,
    const std::vector<std::uint32_t>* image_token_counts) const {
  if (ckpt_char_offsets) ckpt_char_offsets->clear();
  std::ostringstream oss;
  if (!tools_json.empty()) {
    oss << "<|message_system|>tool_declare<|content_xml|>" << tools_json << "<|end_message|>";
  }

  const std::string_view eff =
      reasoning_effort.empty() ? std::string_view(cfg_.default_reasoning_effort) : reasoning_effort;
  auto emit_effort = [&]() {
    oss << "<|message_system|><|content_text|>Thinking effort level: " << effort_number_str(eff)
        << "<|end_message|>";
  };

  auto msg_contains = [](const ChatMessage& m, const char* needle) -> bool {
    if (m.content.find(needle) != std::string::npos) return true;
    for (const auto& p : m.parts) {
      if (!p.is_image && p.text.find(needle) != std::string::npos) return true;
    }
    return false;
  };
  auto msg_has_image = [](const ChatMessage& m) -> bool {
    for (const auto& p : m.parts) {
      if (p.is_image) return true;
    }
    return false;
  };

  // Identify the end of stable conversation history BEFORE any volatile orientation/continuity
  // message (e.g. [CURRENT CONTINUITY], [CURRENT COMMUNICATION], [BODY STATE UPDATE]) or trailing
  // user turn — even during multi-round tool calls where tool/assistant messages follow it!
  std::size_t stable_hist_idx = 0;
  {
    std::size_t first_non_sys = 0;
    while (first_non_sys < messages.size() && messages[first_non_sys].role == "system") {
      ++first_non_sys;
    }
    std::size_t k = messages.size();
    bool seen_assistant = false;
    for (std::size_t i = first_non_sys; i < messages.size(); ++i) {
      if (messages[i].role == "assistant") {
        seen_assistant = true;
        continue;
      }
      if (messages[i].role == "user" || msg_has_image(messages[i])) {
        const bool is_live_volatile =
            msg_has_image(messages[i]) ||
            msg_contains(messages[i], "[CONVERSATION RESUMPTION") ||
            msg_contains(messages[i], "[CURRENT COMMUNICATION") ||
            msg_contains(messages[i], "[LIVE ROOM PRESENCE") ||
            msg_contains(messages[i], "[BODY STATE UPDATE");
        const bool is_tail_continuity =
            seen_assistant &&
            (msg_contains(messages[i], "[CURRENT CONTINUITY") ||
             msg_contains(messages[i], "This is my present orientation."));
        if (is_live_volatile || is_tail_continuity) {
          k = i;
          break;
        }
      }
    }
    if (k == messages.size()) {
      while (k > first_non_sys && messages[k - 1].role == "user") --k;
    }
    if (k > first_non_sys && k < messages.size()) {
      stable_hist_idx = k;
    } else if (messages.size() > first_non_sys + 1) {
      stable_hist_idx = messages.size() - 1;
    }
  }

  bool effort_emitted = false;
  std::size_t sys_end_off = 0;
  std::size_t pre_last_off = 0;
  std::size_t img_cursor = 0;
  for (std::size_t mi = 0; mi < messages.size(); ++mi) {
    const auto& m = messages[mi];
    if (!effort_emitted && m.role != "system") {
      emit_effort();
      effort_emitted = true;
      sys_end_off = static_cast<std::size_t>(oss.tellp());
    }
    if (stable_hist_idx > 0 && mi == stable_hist_idx) {
      pre_last_off = static_cast<std::size_t>(oss.tellp());
    }

    std::string rtok = "<|message_user|>";
    if (m.role == "system") {
      rtok = "<|message_system|>";
    } else if (m.role == "assistant") {
      rtok = "<|message_model|>" + m.name;
    } else if (m.role == "tool") {
      std::string tname = m.name;
      if (tname.empty() && !m.tool_call_id.empty()) {
        for (std::size_t pi = mi; pi > 0; --pi) {
          const auto& prev = messages[pi - 1];
          if (prev.role == "assistant") {
            for (const auto& tc : prev.tool_calls) {
              if (tc.id == m.tool_call_id && !tc.name.empty()) {
                tname = tc.name;
                break;
              }
            }
            if (!tname.empty()) break;
          }
        }
      }
      rtok = "<|message_tool|>" + tname;
    }

    if (m.role == "assistant" && !m.reasoning_content.empty()) {
      oss << rtok << "<|content_thinking|>" << m.reasoning_content << "<|end_message|>";
    }
    if (!m.parts.empty()) {
      for (const auto& part : m.parts) {
        if (part.is_image) {
          const std::uint32_t n_tok =
              (image_token_counts && img_cursor < image_token_counts->size())
                  ? (*image_token_counts)[img_cursor]
                  : 1u;
          ++img_cursor;
          oss << rtok << "<|content_image|>";
          for (std::uint32_t ti = 0; ti < n_tok; ++ti) {
            oss << "<|unused_200054|>";
          }
          oss << "<|end_message|>";
        } else {
          oss << rtok << "<|content_text|>" << part.text << "<|end_message|>";
        }
      }
    } else if (!m.content.empty() ||
               !(m.role == "assistant" && (!m.tool_calls.empty() || !m.reasoning_content.empty()))) {
      oss << rtok << "<|content_text|>" << m.content << "<|end_message|>";
    }
    if (m.role == "assistant" && !m.tool_calls.empty()) {
      for (const auto& tc : m.tool_calls) {
        const std::string& args = tc.arguments_json.empty() ? std::string("{}") : tc.arguments_json;
        oss << "<|message_model|>" << tc.name << "<|content_invoke_tool_json|>"
            << "{\"name\":\"" << json::escape(tc.name) << "\",\"args\":" << args
            << "}<|end_message|>";
      }
    }
    if (m.role == "assistant") {
      oss << "<|content_model_end_sampling|>";
    }
  }
  if (!effort_emitted) emit_effort();
  if (ckpt_char_offsets) {
    if (sys_end_off > 0) ckpt_char_offsets->push_back(sys_end_off);
    if (pre_last_off > sys_end_off) ckpt_char_offsets->push_back(pre_last_off);
  }
  return oss.str();
}

void InklingEngine::parse_inkling_turn(std::string_view raw, std::string& thinking_out,
                                       std::string& content_out,
                                       std::vector<ToolCall>& tool_calls_out) {
  thinking_out.clear();
  content_out.clear();
  tool_calls_out.clear();

  constexpr std::string_view kThink = "<|content_thinking|>";
  constexpr std::string_view kText = "<|content_text|>";
  constexpr std::string_view kToolJson = "<|content_invoke_tool_json|>";
  constexpr std::string_view kEnd = "<|end_message|>";
  constexpr std::string_view kModel = "<|message_model|>";
  constexpr std::string_view kStop = "<|content_model_end_sampling|>";

  std::size_t pos = 0;
  int call_seq = 0;
  while (pos < raw.size()) {
    if (raw.substr(pos).starts_with(kStop)) break;
    if (raw.substr(pos).starts_with(kModel)) {
      pos += kModel.size();
      continue;
    }

    const std::size_t next_think = raw.find(kThink, pos);
    const std::size_t next_text = raw.find(kText, pos);
    const std::size_t next_tool = raw.find(kToolJson, pos);

    const std::size_t first = std::min({next_think, next_text, next_tool});
    if (first == std::string_view::npos) {
      std::string_view tail = raw.substr(pos);
      if (auto sp = tail.find(kStop); sp != std::string_view::npos) tail = tail.substr(0, sp);
      if (auto ep = tail.find(kEnd); ep != std::string_view::npos) tail = tail.substr(0, ep);
      content_out.append(tail);
      break;
    }

    if (first == next_think) {
      const std::size_t start = first + kThink.size();
      const std::size_t end = raw.find(kEnd, start);
      const std::size_t stop = (end == std::string_view::npos) ? raw.size() : end;
      if (!thinking_out.empty()) thinking_out.push_back('\n');
      thinking_out.append(raw.substr(start, stop - start));
      pos = (end == std::string_view::npos) ? raw.size() : (end + kEnd.size());
    } else if (first == next_text) {
      const std::size_t start = first + kText.size();
      const std::size_t end = raw.find(kEnd, start);
      const std::size_t stop = (end == std::string_view::npos) ? raw.size() : end;
      // Handle effort-0 quirk: `<|content_text|>NAME<|content_invoke_tool_json|>{...}<|end_message|>`
      if (next_tool != std::string_view::npos && next_tool < stop) {
        pos = start;
        continue;
      }
      content_out.append(raw.substr(start, stop - start));
      pos = (end == std::string_view::npos) ? raw.size() : (end + kEnd.size());
    } else {
      const std::string fallback_name(raw.substr(pos, first - pos));
      const std::size_t start = first + kToolJson.size();
      const std::size_t end = raw.find(kEnd, start);
      const std::size_t stop = (end == std::string_view::npos) ? raw.size() : end;
      const std::string_view payload = raw.substr(start, stop - start);
      ToolCall tc;
      tc.id = "call_" + std::to_string(++call_seq);
      if (!json::get_string(payload, "name", tc.name)) tc.name = fallback_name;
      std::string_view args_obj;
      if (json::get_object(payload, "args", args_obj)) {
        tc.arguments_json = std::string(args_obj);
      } else {
        tc.arguments_json = "{}";
      }
      tool_calls_out.push_back(std::move(tc));
      pos = (end == std::string_view::npos) ? raw.size() : (end + kEnd.size());
    }
  }
}

bool InklingEngine::generate_prompt(std::string_view prompt_text, const GenerateParams& params,
                                    GenerateResult& out, void* stream, std::string* err_out,
                                    const std::vector<std::uint32_t>* save_ckpt_lens) {
  const auto prompt_ids = tok_.encode(prompt_text, true);
  return generate_tokens(prompt_ids, params, out, stream, err_out, save_ckpt_lens);
}

bool InklingEngine::generate_tokens(const std::vector<std::uint32_t>& prompt_ids,
                                    const GenerateParams& params, GenerateResult& out, void* stream,
                                    std::string* err_out,
                                    const std::vector<std::uint32_t>* save_ckpt_lens) {
  return generate_tokens_impl(prompt_ids, params, out, stream, err_out, save_ckpt_lens, nullptr);
}

bool InklingEngine::generate_tokens_impl(const std::vector<std::uint32_t>& prompt_ids,
                                         const GenerateParams& params, GenerateResult& out,
                                         void* stream, std::string* err_out,
                                         const std::vector<std::uint32_t>* save_ckpt_lens,
                                         const VisualOverlay* vis) {
  out = GenerateResult{};
  if (prompt_ids.empty()) {
    if (err_out) *err_out = "Inkling empty prompt";
    return false;
  }
  std::uint32_t eff_max_tokens = params.max_tokens;
  int clamp_bank = params.kv_bank;
  if (clamp_bank >= 2 && has_bank(clamp_bank) && has_bank(1)) {
    const std::size_t aux_max = static_cast<std::size_t>(banks_[clamp_bank].max_ctx);
    const std::size_t bg_max = static_cast<std::size_t>(banks_[1].max_ctx);
    const std::size_t min_aux_headroom = std::min<std::size_t>(eff_max_tokens, 2048u);
    // Spill oversized aux synthesis prompts (<2048 output headroom in Bank 2) onto Bank 1 (32k)
    // instead of truncating output to ~150 tokens, while never spilling onto foreground Bank 0!
    if (prompt_ids.size() + min_aux_headroom > aux_max &&
        prompt_ids.size() + min_aux_headroom <= bg_max) {
      clamp_bank = 1;
    }
  }
  if (clamp_bank >= 1 && clamp_bank < kMaxKvBanks && has_bank(clamp_bank) &&
      prompt_ids.size() < static_cast<std::size_t>(banks_[clamp_bank].max_ctx) &&
      prompt_ids.size() + static_cast<std::size_t>(eff_max_tokens) >
          static_cast<std::size_t>(banks_[clamp_bank].max_ctx)) {
    // Keep background/aux prompts inside their assigned bank rather than spilling onto Bank 0!
    eff_max_tokens = static_cast<std::uint32_t>(
        static_cast<std::size_t>(banks_[clamp_bank].max_ctx) - prompt_ids.size());
  }
  const int bank_idx = select_bank(clamp_bank, prompt_ids.size() + eff_max_tokens);
  active_bank_ = bank_idx;
  auto& bank = banks_[active_bank_];
  out.kv_bank = bank_idx;
  const std::uint32_t eff_max_ctx = bank.max_ctx > 0 ? bank.max_ctx : cfg_.max_ctx;
  if (prompt_ids.size() + eff_max_tokens > eff_max_ctx) {
    if (err_out) *err_out = "Inkling prompt + max_tokens exceeds max_ctx";
    return false;
  }
  const std::uint32_t total_p = static_cast<std::uint32_t>(prompt_ids.size());
  out.prompt_tokens = total_p;

  // Fast pre-prefill cancel check (0 ms abort when preempted before starting!)
  if (params.should_cancel && params.should_cancel()) {
    out.finish_reason = "interrupted";
    return true;
  }

  // Check bank-local exact prefix checkpoints (1-memcpy ~1.2 ms SWA + conv restore; Global KV untouched!)
  const auto t_pf0 = std::chrono::steady_clock::now();
  std::uint32_t pos = 0;
#if GLITTER_HAS_CUDA
  auto cu = static_cast<cudaStream_t>(stream);
  auto ckpt_images_match = [&](const PrefixCkpt& ck) -> bool {
    const std::size_t ck_len = ck.tokens.size();
    std::vector<ImageSpan> req_prefix_spans;
    if (vis && vis->spans) {
      for (const auto& sp : *vis->spans) {
        if (sp.start_pos >= ck_len) continue;
        // Never match a checkpoint that cuts through the middle of an image span
        if (sp.start_pos + sp.length > ck_len) return false;
        req_prefix_spans.push_back(sp);
      }
    }
    if (ck.image_spans.size() != req_prefix_spans.size()) return false;
    for (std::size_t i = 0; i < ck.image_spans.size(); ++i) {
      if (ck.image_spans[i].start_pos != req_prefix_spans[i].start_pos ||
          ck.image_spans[i].length != req_prefix_spans[i].length ||
          ck.image_spans[i].hash64 != req_prefix_spans[i].hash64) {
        return false;
      }
    }
    return true;
  };
  auto save_ckpt_image_spans = [&](PrefixCkpt& ck, std::uint32_t up_to) {
    ck.image_spans.clear();
    if (vis && vis->spans) {
      for (const auto& sp : *vis->spans) {
        if (sp.start_pos + sp.length <= up_to) ck.image_spans.push_back(sp);
      }
    }
  };
  const std::size_t num_ckpts = bank.prefix_ckpts.size();
  int best_ck = -1;
  std::size_t best_len = 0;
  for (int c = 0; c < static_cast<int>(num_ckpts); ++c) {
    const auto& ck = bank.prefix_ckpts[c];
    const bool len_ok = (eff_max_tokens == 0) ? (ck.tokens.size() <= total_p)
                                              : (ck.tokens.size() < total_p);
    if (ck.d_snapshot && !ck.tokens.empty() && len_ok && ck.tokens.size() > best_len &&
        std::equal(ck.tokens.begin(), ck.tokens.end(), prompt_ids.begin()) &&
        ckpt_images_match(ck)) {
      best_ck = c;
      best_len = ck.tokens.size();
    }
  }
  if (best_ck >= 0) {
    cudaMemcpyAsync(bank.d_swa_conv_region, bank.prefix_ckpts[best_ck].d_snapshot,
                    bank.swa_conv_region_bytes, cudaMemcpyDeviceToDevice, cu);
    pos = static_cast<std::uint32_t>(best_len);
    out.cached_tokens = pos;
    if (dflash2_.loaded()) dflash2_.rewind_bank(active_bank_, pos);
  } else {
    // Zero conv states for fresh prompt from position 0
    const std::size_t kv_dim = cfg_.num_key_value_heads * cfg_.head_dim;
    const std::size_t conv_bytes =
        (2 * kv_dim + 2 * cfg_.hidden_size) * (cfg_.sconv_kernel_size - 1) * sizeof(float);
    for (float* cs : bank.d_conv_states) cudaMemsetAsync(cs, 0, conv_bytes, cu);
    if (dflash2_.loaded()) dflash2_.reset_bank(active_bank_);
  }
  // Invariant: any checkpoint beyond `pos` in THIS bank is invalidated because Global KV [pos..) will be overwritten.
  for (std::size_t c = 0; c < num_ckpts; ++c) {
    if (bank.prefix_ckpts[c].tokens.size() > pos) {
      bank.prefix_ckpts[c].tokens.clear();
      bank.prefix_ckpts[c].image_spans.clear();
    }
  }

  // Target checkpoint positions (> pos) to snapshot during prefill:
  // Slot 0 = sys_end, Slot 1 = stable_hist, Slots 2..N-1 = rotating ring.
  auto ckpt_targets = plan_prefix_checkpoints(pos, total_p, eff_max_tokens, num_ckpts,
                                              bank.next_ring_ckpt, save_ckpt_lens);
  std::size_t next_ck_idx = 0;
#else
  (void)save_ckpt_lens;
  reset_cache(stream);
#endif

  std::uint32_t eot_id = 199999;
  std::uint32_t think_open_id = 200008;
  std::uint32_t end_msg_id = 200010;
  (void)tok_.id_for_token("<|endoftext|>", eot_id);
  (void)tok_.id_for_token("<|content_thinking|>", think_open_id);
  (void)tok_.id_for_token("<|end_message|>", end_msg_id);
  ToolChoiceTokens tc_toks;
  tc_toks.eot_id = eot_id;
  tc_toks.think_open_id = think_open_id;
  tc_toks.end_msg_id = end_msg_id;
  tc_toks.eos_id = cfg_.eos_token_id;
  (void)tok_.id_for_token("<|message_model|>", tc_toks.msg_model_id);
  (void)tok_.id_for_token("<|content_text|>", tc_toks.text_open_id);
  (void)tok_.id_for_token("<|content_invoke_tool_json|>", tc_toks.tool_json_id);
  (void)tok_.id_for_token("<|content_model_end_sampling|>", tc_toks.stop_id);
  // For skip_thinking (`thinking_token_budget: 0`), keep `<|content_thinking|>` unmasked so
  // Inkling stays 100% on-distribution and close it immediately with `<|end_message|>` on the
  // next step (0 thinking tokens, ~13 ms, zero risk of off-distribution raw-text derail).
  const std::uint32_t init_suppress = 0xFFFFFFFFu;
  const std::uint32_t eff_prefill_chunk =
      (params.prefill_chunk_override > 0)
          ? std::clamp(params.prefill_chunk_override, 64u, cfg_.prefill_chunk)
          : cfg_.prefill_chunk;
  const std::uint32_t df_want_start =
      (total_p > DFlash2Drafter::kSlidingWindow) ? (total_p - DFlash2Drafter::kSlidingWindow) : 0u;

  // Micro-quantum chunked prefill (yields for Hard-RT Drama 3 AND checks cancellation every chunk!)
  std::vector<std::pair<float, std::uint32_t>> topk;
  while (pos < total_p) {
    if (params.should_cancel && params.should_cancel()) {
#if GLITTER_HAS_CUDA
      // Preserve partial Bank-0 speculative pre-prefill progress into a ring slot so the
      // incoming foreground turn immediately reuses every chunk already prefilled!
      if (eff_max_tokens == 0 && pos > out.cached_tokens && pos >= 64 && num_ckpts > 2 &&
          bank.d_swa_conv_region) {
        const std::size_t ring_slot = bank.next_ring_ckpt;
        bank.next_ring_ckpt = (bank.next_ring_ckpt + 1 < num_ckpts) ? (bank.next_ring_ckpt + 1) : 2;
        if (bank.prefix_ckpts[ring_slot].d_snapshot) {
          cudaMemcpyAsync(bank.prefix_ckpts[ring_slot].d_snapshot, bank.d_swa_conv_region,
                          bank.swa_conv_region_bytes, cudaMemcpyDeviceToDevice, cu);
          bank.prefix_ckpts[ring_slot].tokens.assign(prompt_ids.begin(), prompt_ids.begin() + pos);
          save_ckpt_image_spans(bank.prefix_ckpts[ring_slot], pos);
        }
      }
      (void)cudaStreamSynchronize(cu);
#endif
      const auto t_cancel = std::chrono::steady_clock::now();
      out.prefill_ms = std::chrono::duration<double, std::milli>(t_cancel - t_pf0).count();
      out.finish_reason = "interrupted";
      return true;
    }
    std::uint32_t chunk = std::min(eff_prefill_chunk, total_p - pos);
#if GLITTER_HAS_CUDA
    while (next_ck_idx < ckpt_targets.size() && ckpt_targets[next_ck_idx].first <= pos) {
      ++next_ck_idx;
    }
    if (next_ck_idx < ckpt_targets.size()) {
      const std::uint32_t dist = ckpt_targets[next_ck_idx].first - pos;
      if (dist < chunk) chunk = dist;
    }
#endif
    const bool is_last_chunk = (pos + chunk >= total_p);
    const bool need_logits = is_last_chunk && (eff_max_tokens > 0);
    const bool capture_df_taps = dflash2_.loaded() && (pos + chunk > df_want_start);
    if (!forward_chunk(prompt_ids.data() + pos, chunk, pos, topk, init_suppress, stream, err_out,
                       need_logits, capture_df_taps, false, vis)) {
      return false;
    }
#if GLITTER_HAS_CUDA
    if (capture_df_taps && d_dflash_taps_ != nullptr) {
      const std::uint32_t skip = (pos < df_want_start) ? (df_want_start - pos) : 0u;
      const void* taps_ptr = static_cast<const unsigned char*>(d_dflash_taps_) +
                             static_cast<std::size_t>(skip) * (4u * cfg_.hidden_size) * 2u;
      (void)dflash2_.append_context(active_bank_, taps_ptr, chunk - skip, pos + skip, stream);
    }
#endif
    pos += chunk;
#if GLITTER_HAS_CUDA
    while (next_ck_idx < ckpt_targets.size() && pos == ckpt_targets[next_ck_idx].first) {
      const std::size_t slot = ckpt_targets[next_ck_idx].second;
      if (slot < bank.prefix_ckpts.size() && bank.prefix_ckpts[slot].d_snapshot &&
          bank.d_swa_conv_region) {
        cudaMemcpyAsync(bank.prefix_ckpts[slot].d_snapshot, bank.d_swa_conv_region,
                        bank.swa_conv_region_bytes, cudaMemcpyDeviceToDevice, cu);
        bank.prefix_ckpts[slot].tokens.assign(prompt_ids.begin(), prompt_ids.begin() + pos);
        save_ckpt_image_spans(bank.prefix_ckpts[slot], pos);
      }
      ++next_ck_idx;
    }
#endif
    if (pos < total_p && params.on_quantum_yield) params.on_quantum_yield();
  }
#if GLITTER_HAS_CUDA
  if (eff_max_tokens == 0) {
    cudaError_t ce = cudaStreamSynchronize(cu);
    if (ce != cudaSuccess) {
      if (err_out) *err_out = std::string("Inkling CUDA warm sync error: ") + cudaGetErrorString(ce);
      return false;
    }
  }
#endif
  const auto t_pf1 = std::chrono::steady_clock::now();
  out.prefill_ms = std::chrono::duration<double, std::milli>(t_pf1 - t_pf0).count();

  if (eff_max_tokens == 0) {
    out.finish_reason = "warm";
    return true;
  }

  // Autoregressive / DFlash2 speculative CUDA-graphed decode loop
  std::uint64_t rng = params.seed ? params.seed
                                  : static_cast<std::uint64_t>(
                                        std::chrono::steady_clock::now().time_since_epoch().count());

  bool in_thinking = false;
  bool thinking_closed = false;
  std::uint32_t think_tokens = 0;
  std::string last_think_piece;

  ToolChoiceState tool_choice(
      params.tool_choice_mode, params.forced_tool_name, tc_toks, params.skip_thinking,
      [this](std::string_view s) { return tok_.encode(s, false); });

  std::unordered_map<std::uint32_t, std::uint32_t> gen_counts;
  DecodeOpenerState opener_state;
  const OpenerPenaltyTable opener_penalties =
      (params.opener_repetition_penalty > 0.0f && !params.recent_reply_texts.empty())
          ? build_opener_penalties(
                params.recent_reply_texts, params.opener_repetition_penalty,
                [this](const std::string& s) { return tok_.encode(s, false); },
                [this](std::uint32_t id) { return tok_.decode_token(id, false); })
          : OpenerPenaltyTable{};

  const bool suppress_rethink = (params.skip_thinking || params.thinking_token_budget > 0);
  auto cur_suppress_tok = [&]() -> std::uint32_t {
    return tool_choice.step_suppress_token(in_thinking, thinking_closed, suppress_rethink);
  };
  auto should_force_close_thinking = [&]() -> bool {
    if (!in_thinking) return false;
    if (params.skip_thinking) return true;
    if (params.thinking_token_budget == 0) return false;
    if (think_tokens < params.thinking_token_budget) return false;
    // Soft sentence-boundary grace (+24 tokens max) so thinking never chops mid-word!
    if (think_tokens >= params.thinking_token_budget + 24u) return true;
    return has_thought_boundary(last_think_piece);
  };
  auto apply_suppress = [](std::vector<std::pair<float, std::uint32_t>>& tk,
                           std::uint32_t suppress_tok) {
    if (suppress_tok == 0xFFFFFFFFu) return;
    tk.erase(std::remove_if(tk.begin(), tk.end(),
                            [suppress_tok](const auto& p) { return p.second == suppress_tok; }),
             tk.end());
  };
  auto update_thinking_state = [&](std::uint32_t tok_id) {
    if (tok_id == think_open_id) {
      in_thinking = true;
      think_tokens = 0;
      last_think_piece.clear();
    } else if (in_thinking) {
      if (tok_id == end_msg_id) {
        in_thinking = false;
        thinking_closed = true;
        last_think_piece.clear();
      } else {
        ++think_tokens;
      }
    }
  };
  auto pick_from_topk = [&](std::vector<std::pair<float, std::uint32_t>>& tk,
                            std::uint32_t suppress_tok, bool& out_forced) -> std::uint32_t {
    std::uint32_t next_id = 0;
    out_forced = false;
    if (should_force_close_thinking()) {
      next_id = end_msg_id;
      in_thinking = false;
      thinking_closed = true;
      last_think_piece.clear();
      tool_choice.on_thinking_closed();
      return next_id;
    }
    if (tool_choice.next_forced_token(next_id)) {
      out_forced = true;
      return next_id;
    }
    apply_suppress(tk, suppress_tok);
    apply_sampling_penalties(
        tk, gen_counts, params.presence_penalty, params.frequency_penalty,
        params.repetition_penalty, params.logit_bias, opener_penalties, opener_state,
        [this](std::uint32_t id) { return tok_.decode_token(id, false); });
    tool_choice.filter_candidates(tk, in_thinking, thinking_closed);
    const std::uint32_t sampled_id = sample_topk(tk, params, rng);
    const bool was_in_thinking = in_thinking;
    next_id = tool_choice.intercept_sampled_token(sampled_id, was_in_thinking);
    out_forced = (next_id != sampled_id);
    update_thinking_state(next_id);
    return next_id;
  };
  // Exact lossless rejection sampling for deterministic drafter q(x) = 1_{x == draft_tok}.
  auto verify_from_topk = [&](std::vector<std::pair<float, std::uint32_t>>& tk,
                              std::uint32_t suppress_tok, std::uint32_t draft_tok,
                              std::uint32_t& out_tok, bool& out_forced) -> bool {
    out_forced = false;
    if (should_force_close_thinking()) {
      out_tok = end_msg_id;
      in_thinking = false;
      thinking_closed = true;
      last_think_piece.clear();
      tool_choice.on_thinking_closed();
      return out_tok == draft_tok;
    }
    if (tool_choice.next_forced_token(out_tok)) {
      out_forced = true;
      return out_tok == draft_tok;
    }
    apply_suppress(tk, suppress_tok);
    apply_sampling_penalties(
        tk, gen_counts, params.presence_penalty, params.frequency_penalty,
        params.repetition_penalty, params.logit_bias, opener_penalties, opener_state,
        [this](std::uint32_t id) { return tok_.decode_token(id, false); });
    tool_choice.filter_candidates(tk, in_thinking, thinking_closed);

    std::uint32_t sampled_id = cfg_.eos_token_id;
    if (!tk.empty()) {
      if (params.temperature <= 1e-4f) {
        sampled_id = tk[0].second;
      } else {
        double probs[64];
        const std::size_t cut = build_target_probs(tk, params, probs);
        if (cut == 0) {
          sampled_id = cfg_.eos_token_id;
        } else {
          int idx_d = -1;
          for (std::size_t i = 0; i < cut; ++i) {
            if (tk[i].second == draft_tok) {
              idx_d = static_cast<int>(i);
              break;
            }
          }
          const double p_d = (idx_d >= 0) ? probs[idx_d] : 0.0;
          const double u = uniform01(rng);
          if (p_d > 0.0 && u < p_d) {
            sampled_id = draft_tok;
          } else {
            const double rem = 1.0 - p_d;
            if (rem <= 1e-12) {
              sampled_id = tk[0].second;
            } else {
              const double r = uniform01(rng) * rem;
              double acc = 0.0;
              std::size_t last_valid = 0;
              bool picked = false;
              for (std::size_t i = 0; i < cut; ++i) {
                if (static_cast<int>(i) == idx_d) continue;
                last_valid = i;
                acc += probs[i];
                if (r <= acc) {
                  sampled_id = tk[i].second;
                  picked = true;
                  break;
                }
              }
              if (!picked) sampled_id = tk[last_valid].second;
            }
          }
        }
      }
    }
    const bool was_in_thinking = in_thinking;
    out_tok = tool_choice.intercept_sampled_token(sampled_id, was_in_thinking);
    out_forced = (out_tok != sampled_id);
    update_thinking_state(out_tok);
    return out_tok == draft_tok;
  };

  bool interrupted = false;
  auto commit_token = [&](std::uint32_t tok_id, bool forced_step) -> bool {
    out.generated_ids.push_back(tok_id);
    if (!forced_step && !in_thinking && tok_id != think_open_id && tok_id != end_msg_id) {
      ++gen_counts[tok_id];
    }
    const std::string piece = tok_.decode_token(tok_id, false);
    if (in_thinking && tok_id != think_open_id) last_think_piece = piece;
    out.raw_text.append(piece);
    opener_state.observe_piece(piece);

    if (tok_id == cfg_.eos_token_id || tok_id == eot_id) {
      out.finish_reason = "stop";
      return false;
    }
    if (params.on_token) {
      if (!params.on_token(tok_id, piece)) {
        out.finish_reason = "interrupted";
        interrupted = true;
        return false;
      }
    }
    return out.generated_ids.size() < eff_max_tokens;
  };

  const auto t_dec0 = std::chrono::steady_clock::now();
  out.finish_reason = "length";

#if GLITTER_HAS_CUDA
  const bool use_dflash2 = dflash2_.loaded() && !params.disable_dflash2 &&
                           (d_verify_journal_f32_ptrs_ != nullptr);
#else
  const bool use_dflash2 = false;
#endif
  const std::uint32_t fixed_verify_k =
      (params.dflash2_verify_rows > 0u)
          ? std::clamp(params.dflash2_verify_rows, 2u, DFlash2Drafter::kBlockSize)
          : 0u;
  std::uint64_t total_verify_k = 0u;

  // Step 0: emit first generated token from prefill's topk (belongs at position `pos`)
  if (params.should_cancel && params.should_cancel()) {
    out.finish_reason = "interrupted";
    interrupted = true;
  } else {
    bool forced0 = false;
    std::uint32_t anchor = pick_from_topk(topk, init_suppress, forced0);
    bool keep_going = commit_token(anchor, forced0);

    std::uint32_t draft_block[DFlash2Drafter::kBlockSize];
    float draft_conf[DFlash2Drafter::kBlockSize]{};
    std::vector<std::pair<float, std::uint32_t>> verify_topks[DFlash2Drafter::kBlockSize];

    while (keep_going) {
      if (params.on_quantum_yield) params.on_quantum_yield();
      if (params.should_cancel && params.should_cancel()) {
        out.finish_reason = "interrupted";
        interrupted = true;
        break;
      }

      const std::uint32_t rem_tokens =
          eff_max_tokens - static_cast<std::uint32_t>(out.generated_ids.size());
      const std::uint32_t max_k_fit =
          (pos < eff_max_ctx)
              ? std::min<std::uint32_t>(DFlash2Drafter::kBlockSize, eff_max_ctx - pos)
              : 0u;
      const bool can_spec = use_dflash2 && (rem_tokens >= 2u) &&
                            (fixed_verify_k > 0u ? (max_k_fit >= fixed_verify_k) : (max_k_fit >= 2u));

      if (can_spec) {
#if GLITTER_HAS_CUDA
        const auto t_p0 = std::chrono::steady_clock::now();
        if (!dflash2_.propose(active_bank_, anchor, pos, d_embed_, lm_head_.w, lm_head_.s,
                              lm_head_.s2, d_logits_bf16_, draft_block, draft_conf, stream,
                              err_out)) {
          return false;
        }
        const std::uint32_t max_k_step =
            std::min<std::uint32_t>(max_k_fit, std::min<std::uint32_t>(DFlash2Drafter::kBlockSize,
                                                                       rem_tokens));
        const std::uint32_t verify_k =
            (fixed_verify_k > 0u) ? fixed_verify_k
                                  : conf_policy_.choose_verify_k(draft_conf, max_k_step, pos);
        const auto t_p1 = std::chrono::steady_clock::now();
        if (!verify_step_fast(draft_block, verify_k, pos, 0xFFFFFFFFu, verify_topks, stream,
                              err_out)) {
          return false;
        }
        const auto t_v1 = std::chrono::steady_clock::now();

        std::uint32_t accepted_rows = 1u;  // draft_block[0] == anchor already committed
        std::uint32_t next_anchor = 0u;
        bool all_accepted = true;
        for (std::uint32_t j = 0; j + 1u < verify_k; ++j) {
          if (params.should_cancel && params.should_cancel()) {
            out.finish_reason = "interrupted";
            interrupted = true;
            keep_going = false;
            all_accepted = false;
            break;
          }
          std::uint32_t tok_id = 0u;
          bool forced = false;
          const bool ok = verify_from_topk(verify_topks[j], cur_suppress_tok(), draft_block[j + 1u],
                                           tok_id, forced);
          keep_going = commit_token(tok_id, forced);
          if (ok) {
            ++accepted_rows;
            if (!keep_going) {
              all_accepted = false;
              break;
            }
          } else {
            next_anchor = tok_id;
            all_accepted = false;
            break;
          }
        }
        if (all_accepted && keep_going) {
          // All (verify_k - 1) drafts accepted: harvest free bonus token from verify_topks[verify_k - 1]!
          bool forced_b = false;
          next_anchor = pick_from_topk(verify_topks[verify_k - 1u], cur_suppress_tok(), forced_b);
          keep_going = commit_token(next_anchor, forced_b);
        }

        if (accepted_rows < verify_k) {
          rollback_verify_conv(accepted_rows, verify_k, stream);
        }
        if (keep_going && d_dflash_taps_ != nullptr) {
          (void)dflash2_.append_context(active_bank_, d_dflash_taps_, accepted_rows, pos, stream);
        }
        const auto t_o1 = std::chrono::steady_clock::now();
        out.dflash2_propose_ms += std::chrono::duration<double, std::milli>(t_p1 - t_p0).count();
        out.dflash2_verify_ms += std::chrono::duration<double, std::milli>(t_v1 - t_p1).count();
        out.dflash2_overhead_ms += std::chrono::duration<double, std::milli>(t_o1 - t_v1).count();

        if (!interrupted) {
          conf_policy_.record(draft_conf, verify_k - 1u, accepted_rows - 1u);
        }
        pos += accepted_rows;
        anchor = next_anchor;
        out.dflash2_steps += 1u;
        out.dflash2_accepted_tokens += accepted_rows;
        total_verify_k += verify_k;
#else
        keep_going = false;
#endif
      } else {
        const std::uint32_t step_suppress = cur_suppress_tok();
        if (!decode_step_fast(anchor, pos, step_suppress, topk, stream, err_out)) return false;
        ++pos;
        bool forced = false;
        anchor = pick_from_topk(topk, step_suppress, forced);
        keep_going = commit_token(anchor, forced);
      }
    }
  }
  const auto t_dec1 = std::chrono::steady_clock::now();
  out.decode_ms = std::chrono::duration<double, std::milli>(t_dec1 - t_dec0).count();
  out.completion_tokens = static_cast<std::uint32_t>(out.generated_ids.size());
  if (out.decode_ms > 0.0 && out.completion_tokens > 0) {
    out.tok_per_sec = static_cast<double>(out.completion_tokens) / (out.decode_ms * 1e-3);
  }
  if (out.dflash2_steps > 0) {
    out.dflash2_avg_accept =
        static_cast<double>(out.dflash2_accepted_tokens) / static_cast<double>(out.dflash2_steps);
    out.dflash2_avg_verify_k =
        static_cast<double>(total_verify_k) / static_cast<double>(out.dflash2_steps);
  }

  parse_inkling_turn(out.raw_text, out.thinking, out.content, out.tool_calls);
  if (!interrupted && !out.tool_calls.empty()) out.finish_reason = "tool_calls";
  return true;
}

bool InklingEngine::chat(const std::vector<ChatMessage>& messages, const GenerateParams& params,
                         GenerateResult& out, void* stream, std::string* err_out) {
  GenerateParams eff_params = params;
  if (eff_params.opener_repetition_penalty > 0.0f && eff_params.recent_reply_texts.empty()) {
    for (const auto& m : messages) {
      if (m.role != "assistant") continue;
      if (!m.tool_calls.empty()) {
        for (const auto& tc : m.tool_calls) {
          std::string txt;
          if (json::get_string(tc.arguments_json, "text", txt) && !txt.empty()) {
            eff_params.recent_reply_texts.push_back(std::move(txt));
          }
        }
      } else if (!m.content.empty()) {
        eff_params.recent_reply_texts.push_back(m.content);
      }
    }
  }

  // Optional native multimodal vision encoding (0.0 ms overhead on text-only turns!)
  std::vector<DecodedInklingImage> decoded_imgs;
  std::vector<std::uint32_t> img_tok_counts;
  for (const auto& m : messages) {
    for (const auto& p : m.parts) {
      if (!p.is_image) continue;
      if (!vision_.loaded()) {
        if (err_out) *err_out = "Inkling pack does not include native vision tower weights";
        return false;
      }
      DecodedInklingImage img;
      if (!decode_inkling_image_data_url(p.image_url, vision_.config(), img, err_out)) {
        return false;
      }
      img_tok_counts.push_back(img.image_tokens);
      decoded_imgs.push_back(std::move(img));
    }
  }

  double vision_ms = 0.0;
  void* d_vis_bf16 = nullptr;
  std::uint32_t total_vis_rows = 0;
  if (!decoded_imgs.empty()) {
    const auto t_v0 = std::chrono::steady_clock::now();
    if (!vision_.encode_batched(decoded_imgs, &d_vis_bf16, total_vis_rows, stream, err_out)) {
      return false;
    }
    const auto t_v1 = std::chrono::steady_clock::now();
    vision_ms = std::chrono::duration<double, std::milli>(t_v1 - t_v0).count();
  }

  std::vector<std::size_t> char_offs;
  const std::string prompt = format_chat_prompt(
      messages, eff_params.reasoning_effort, eff_params.tools_json, &char_offs,
      img_tok_counts.empty() ? nullptr : &img_tok_counts);

  // Every offset in `char_offs` sits on an exact special-token boundary (`<|end_message|>` or
  // `<|content_model_end_sampling|>` followed by `<|message_*|>`), so BPE merges never cross it.
  // Tokenize each segment once per KV bank and incrementally reuse cached system + history vectors!
  std::vector<std::uint32_t> prompt_ids;
  std::vector<std::uint32_t> ckpt_tok_lens;

  auto run_with_vision = [&](const std::vector<std::uint32_t>* ckpts) -> bool {
    if (decoded_imgs.empty()) {
      return generate_tokens_impl(prompt_ids, eff_params, out, stream, err_out, ckpts, nullptr);
    }
    const std::uint32_t img_tok_id = vision_.config().image_token_id;
    std::vector<ImageSpan> spans;
    spans.reserve(decoded_imgs.size());
    std::size_t img_idx = 0;
    std::uint32_t feat_off = 0;
    for (std::uint32_t i = 0; i < prompt_ids.size() && img_idx < decoded_imgs.size();) {
      if (prompt_ids[i] != img_tok_id) {
        ++i;
        continue;
      }
      const std::uint32_t need = decoded_imgs[img_idx].image_tokens;
      std::uint32_t run = 0;
      while (i + run < prompt_ids.size() && prompt_ids[i + run] == img_tok_id && run < need) {
        ++run;
      }
      if (run != need) {
        if (err_out) *err_out = "Inkling vision placeholder token span mismatch";
        return false;
      }
      spans.push_back(ImageSpan{i, need, feat_off, decoded_imgs[img_idx].hash64});
      feat_off += need;
      i += need;
      ++img_idx;
    }
    if (img_idx != decoded_imgs.size() || feat_off != total_vis_rows) {
      if (err_out) *err_out = "Inkling vision placeholder token count mismatch";
      return false;
    }
    VisualOverlay overlay{d_vis_bf16, &spans};
    const bool ok =
        generate_tokens_impl(prompt_ids, eff_params, out, stream, err_out, ckpts, &overlay);
    out.vision_ms = vision_ms;
    return ok;
  };

  if (char_offs.empty() || char_offs[0] == 0 || char_offs[0] >= prompt.size()) {
    prompt_ids = tok_.encode(prompt, true);
    return run_with_vision(nullptr);
  }

  const int tok_bank_idx = select_bank(eff_params.kv_bank, 0);
  auto& tbank = banks_[tok_bank_idx];

  const std::size_t off0 = char_offs[0];
  const std::string_view sv0(prompt.data(), off0);
  if (sv0 != tbank.tok_cache_sys_str) {
    tbank.tok_cache_sys_str.assign(sv0);
    tbank.tok_cache_sys_ids = tok_.encode(sv0, true);
  }
  prompt_ids.reserve(tbank.tok_cache_sys_ids.size() + (prompt.size() - off0) / 3 + 64);
  prompt_ids.insert(prompt_ids.end(), tbank.tok_cache_sys_ids.begin(), tbank.tok_cache_sys_ids.end());
  if (!prompt_ids.empty()) ckpt_tok_lens.push_back(static_cast<std::uint32_t>(prompt_ids.size()));

  std::size_t tail_off = off0;
  if (char_offs.size() >= 2 && char_offs[1] > off0 && char_offs[1] < prompt.size()) {
    const std::size_t off1 = char_offs[1];
    const std::string_view sv1(prompt.data() + off0, off1 - off0);
    if (sv1 == tbank.tok_cache_hist_str) {
      // Exact history match (0 chars tokenized!)
    } else if (!tbank.tok_cache_hist_str.empty() && sv1.size() > tbank.tok_cache_hist_str.size() &&
               sv1.compare(0, tbank.tok_cache_hist_str.size(), tbank.tok_cache_hist_str) == 0) {
      // Append-only history extension on exact message boundary: tokenize only the new suffix!
      const auto delta = tok_.encode(sv1.substr(tbank.tok_cache_hist_str.size()), true);
      tbank.tok_cache_hist_str.assign(sv1);
      tbank.tok_cache_hist_ids.insert(tbank.tok_cache_hist_ids.end(), delta.begin(), delta.end());
    } else {
      tbank.tok_cache_hist_str.assign(sv1);
      tbank.tok_cache_hist_ids = tok_.encode(sv1, true);
    }
    prompt_ids.insert(prompt_ids.end(), tbank.tok_cache_hist_ids.begin(), tbank.tok_cache_hist_ids.end());
    if (!prompt_ids.empty()) ckpt_tok_lens.push_back(static_cast<std::uint32_t>(prompt_ids.size()));
    tail_off = off1;
  }

  const auto tail_ids = tok_.encode(std::string_view(prompt.data() + tail_off, prompt.size() - tail_off), true);
  prompt_ids.insert(prompt_ids.end(), tail_ids.begin(), tail_ids.end());

  return run_with_vision(&ckpt_tok_lens);
}

}  // namespace glitter::inkling
