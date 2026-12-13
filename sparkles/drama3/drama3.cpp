#include "drama3.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <numeric>

#include "glitter/kernels.hpp"
#include "kernels_drama3.hpp"

namespace glitter {

namespace {

bool extract_json_num(std::string_view json, std::string_view key, double& out) {
  const std::string pat = "\"" + std::string(key) + "\":";
  const std::size_t pos = json.find(pat);
  if (pos == std::string_view::npos) return false;
  const char* p = json.data() + pos + pat.size();
  while (p < json.data() + json.size() && (*p == ' ' || *p == '\t')) ++p;
  char* end = nullptr;
  out = std::strtod(p, &end);
  return end != p;
}

#if GLITTER_HAS_CUDA
float next_u01(std::uint64_t& state) {
  std::uint64_t x = state ? state : 1ULL;
  x ^= x >> 12;
  x ^= x << 25;
  x ^= x >> 27;
  state = x;
  const std::uint64_t v = x * 0x2545F4914F6CDD1DULL;
  return static_cast<float>(v >> 40) / static_cast<float>(1u << 24);
}

int sample_top_k_top_p(const std::vector<float>& logits, float temperature, int top_k, float top_p,
                       float u) {
  const float inv_t = 1.0f / std::max(temperature, 1e-5f);
  // Full-vocab softmax denominator across ALL logits, matching official Drama 3 `sampling.py`
  // (`keep_top_p_crossing_token=True` and unlimited semantic `top_k` when `top_k <= 0`).
  float max_v = -1e30f;
  for (float x : logits) {
    const float s = x * inv_t;
    if (s > max_v) max_v = s;
  }
  float full_sum = 0.0f;
  std::vector<std::pair<int, float>> pairs;
  pairs.reserve(top_k > 0 ? static_cast<std::size_t>(logits.size()) : 256u);
  const float cutoff = max_v - 20.0f;  // exp(-20) = 2e-9; lossless pruning for fast full-vocab sort
  for (std::size_t i = 0; i < logits.size(); ++i) {
    const float s = logits[i] * inv_t;
    full_sum += std::exp(s - max_v);
    if (top_k > 0 || s >= cutoff) {
      pairs.emplace_back(static_cast<int>(i), s);
    }
  }
  if (pairs.empty()) {
    pairs.emplace_back(0, max_v);
  }
  const float inv_full = 1.0f / std::max(full_sum, 1e-12f);

  if (top_k > 0 && static_cast<std::size_t>(top_k) < pairs.size()) {
    std::nth_element(pairs.begin(), pairs.begin() + top_k, pairs.end(),
                     [](const auto& a, const auto& b) { return a.second > b.second; });
    pairs.resize(static_cast<std::size_t>(top_k));
  }
  std::sort(pairs.begin(), pairs.end(),
            [](const auto& a, const auto& b) { return a.second > b.second; });

  float cum = 0.0f;
  std::size_t keep = pairs.size();
  for (std::size_t i = 0; i < pairs.size(); ++i) {
    pairs[i].second = std::exp(pairs[i].second - max_v) * inv_full;
    cum += pairs[i].second;
    if (cum > top_p) {
      keep = i + 1;  // match official Drama 3 `keep_top_p_crossing_token=True`
      break;
    }
  }
  pairs.resize(keep);
  float renorm = 0.0f;
  for (const auto& kv : pairs) renorm += kv.second;
  const float target = std::clamp(u, 0.0f, 0.999999f) * renorm;
  float acc = 0.0f;
  for (const auto& kv : pairs) {
    acc += kv.second;
    if (acc >= target) return kv.first;
  }
  return pairs[0].first;
}

int sample_semantic_ras(const std::vector<float>& logits, std::deque<int>& win,
                        const Drama3SamplingParams& sp, std::uint64_t& rng) {
  const float u1 = next_u01(rng);
  const float u2 = next_u01(rng);
  int chosen = sample_top_k_top_p(logits, sp.temperature, sp.top_k, sp.top_p, u1);
  // Redraw only repeated semantic tokens (never redraw EOS = 0), matching official Drama 3 RAS.
  if (sp.ras_window > 0) {
    if (chosen > 0 && std::count(win.begin(), win.end(), chosen) >= 1) {
      chosen = sample_top_k_top_p(logits, sp.ras_temperature, sp.ras_top_k, sp.ras_top_p, u2);
    }
    while (static_cast<int>(win.size()) >= sp.ras_window) win.pop_front();
    win.push_back(chosen);
  }
  return chosen;
}
#endif

inline std::size_t align256(std::size_t x) { return (x + 255u) & ~std::size_t{255u}; }

struct BumpAlloc {
  std::byte* cur{nullptr};
  std::byte* end{nullptr};
  template <typename T>
  T* take(std::size_t count) {
    const std::size_t bytes = align256(count * sizeof(T));
    if (cur + bytes > end) {
      std::fprintf(stderr, "[glitter-drama3] BumpAlloc overflow: need %zu B, avail %td B\n", bytes,
                   end - cur);
      return nullptr;
    }
    auto* p = reinterpret_cast<T*>(cur);
    cur += bytes;
    return p;
  }
};

}  // namespace

Drama3ModelSlot::Drama3ModelSlot(ModelId id, std::string name)
    : id_(id), name_(std::move(name)) {}

Drama3ModelSlot::~Drama3ModelSlot() {
  if (kv_pool_) reset_utterance(*kv_pool_);
#if GLITTER_HAS_CUDA
  if (pinned_sem_logits_) cudaFreeHost(pinned_sem_logits_);
  if (pinned_res_codes_) cudaFreeHost(pinned_res_codes_);
  if (pinned_tower_args_) cudaFreeHost(pinned_tower_args_);
#endif
}

bool Drama3ModelSlot::load(const std::string& glit_path, const std::string& dac_plan_path,
                           WeightArena& arena, KvPagePool& kv_pool, const CudaContext& cuda,
                           int max_seq_len, std::string* err_out) {
  GlitFile gf;
  if (!gf.open(glit_path, err_out)) return false;

  const std::string_view mj = gf.metadata_json();
  auto rd_int = [&](const char* k, int& dst) {
    double v = 0;
    if (extract_json_num(mj, k, v)) dst = static_cast<int>(std::llround(v));
  };
  auto rd_u32 = [&](const char* k, std::uint32_t& dst) {
    double v = 0;
    if (extract_json_num(mj, k, v)) dst = static_cast<std::uint32_t>(std::llround(v));
  };
  auto rd_f32 = [&](const char* k, float& dst) {
    double v = 0;
    if (extract_json_num(mj, k, v)) dst = static_cast<float>(v);
  };
  rd_int("hidden_size", cfg_.hidden);
  rd_int("num_layers", cfg_.num_layers);
  rd_int("full_attn_interval", cfg_.full_attn_interval);
  rd_int("num_q_heads", cfg_.num_q_heads);
  rd_int("num_kv_heads", cfg_.num_kv_heads);
  rd_int("head_dim", cfg_.head_dim);
  rd_int("rotary_dim", cfg_.rotary_dim);
  rd_f32("rope_theta", cfg_.rope_theta);
  rd_f32("rms_eps", cfg_.rms_eps);
  rd_int("num_experts", cfg_.num_experts);
  rd_int("top_k", cfg_.top_k);
  rd_int("moe_inter", cfg_.moe_inter);
  rd_int("shared_inter", cfg_.shared_inter);
  rd_u32("eos_token_id", cfg_.eos_token_id);
  rd_u32("semantic_start_token_id", cfg_.sem_start);
  rd_u32("semantic_end_token_id", cfg_.sem_end);
  rd_int("tower_shared_layers", cfg_.tower_shared);
  rd_int("tower_residual_layers", cfg_.tower_residual);
  rd_int("tower_num_codebooks", cfg_.tower_num_cb);
  rd_int("tower_vocab_size", cfg_.tower_vocab);
  rd_int("tower_inter", cfg_.tower_inter);
  rd_int("tower_n_head", cfg_.tower_nq);
  rd_int("tower_n_kv_head", cfg_.tower_nkv);
  rd_int("tower_head_dim", cfg_.tower_hd);
  rd_int("tower_rotary_dim", cfg_.tower_rotary_dim);
  rd_f32("tower_rope_base", cfg_.tower_rope_base);
  rd_int("tower_vq_backbone_codebooks", cfg_.tower_vq_bb_cb);

  max_seq_len_ = max_seq_len;
  kv_pool_ = &kv_pool;
  kv_pool_base_ = kv_pool.base_ptr();
  kv_page_bytes_ = kv_pool.page_bytes();
  const std::size_t kv_tok_bytes = static_cast<std::size_t>(cfg_.num_kv_heads * cfg_.head_dim) * 2;
  tokens_per_page_ = static_cast<int>((kv_page_bytes_ / 2) / kv_tok_bytes);
  v_off_in_page_ = static_cast<std::size_t>(tokens_per_page_) * kv_tok_bytes;
  if (tokens_per_page_ <= 0) {
    if (err_out) *err_out = "KvPagePool page_bytes too small for Drama3 FullAttn KV";
    return false;
  }

  // Bulk-stream the entire 256B-aligned .glit payload into ONE contiguous WeightArena slab!
  const std::size_t arena_start = arena.used_bytes();
  std::byte* slab_base = arena.alloc(gf.payload_bytes());
  if (!slab_base) {
    if (err_out) *err_out = "WeightArena exhausted allocating Drama3 payload slab";
    return false;
  }
  if (!gf.load_payload_into(slab_base, cuda.ready(), err_out)) return false;

  auto upload = [&](const std::string& name, float* scale_out = nullptr) -> const void* {
    const TensorView* tv = gf.find(name);
    if (!tv) {
      if (err_out) *err_out = "Drama3 .glit missing tensor: " + name;
      return nullptr;
    }
    if (scale_out) *scale_out = tv->tensor_scale;
    return slab_base + tv->rel_offset;
  };
  auto load_lin = [&](const std::string& pref, DramaLinW& out) -> bool {
    const TensorView* tv = gf.find(pref + ".w");
    if (!tv) {
      if (err_out) *err_out = "Drama3 .glit missing tensor: " + pref + ".w";
      return false;
    }
    if (tv->dtype == DType::BF16) {
      out.is_nvfp4 = false;
      out.is_fp8 = false;
      out.rows = tv->rank >= 1 ? static_cast<int>(tv->shape[0]) : 0;
      out.cols = tv->rank >= 2 ? static_cast<int>(tv->shape[1]) : 0;
      out.bf16 = slab_base + tv->rel_offset;
      out.w = nullptr;
      out.s = nullptr;
      out.fp8_row_scale = nullptr;
      out.s2 = 1.0f;
      return true;
    }
    if (tv->dtype == DType::NVFP4_E2M1) {
      out.is_nvfp4 = true;
      out.is_fp8 = false;
      out.rows = tv->rank >= 1 ? static_cast<int>(tv->shape[0]) : 0;
      out.cols = tv->rank >= 2 ? static_cast<int>(tv->shape[1] * 2) : 0;
      out.bf16 = nullptr;
      out.w = reinterpret_cast<const std::uint8_t*>(slab_base + tv->rel_offset);
      out.s2 = tv->tensor_scale;
      out.s = static_cast<const std::uint8_t*>(upload(pref + ".s"));
      out.fp8_row_scale = nullptr;
      return out.w && out.s;
    }
    if (err_out) *err_out = "Drama3 unsupported linear dtype for " + pref + ".w";
    return false;
  };

  embed_tokens_ = upload("embed_tokens");
  final_norm_ = upload("norm");
  cb_embed_ = upload("cb_embed");
  if (!embed_tokens_ || !final_norm_ || !cb_embed_ || !load_lin("sem_head", sem_head_)) return false;
  if (const TensorView* tv = gf.find("sem_head.w")) {
    sem_head_padded_rows_ = static_cast<int>(tv->shape[0]);
  }

  bb_layers_.assign(static_cast<std::size_t>(cfg_.num_layers), BackboneLayerW{});
  int n_full_layers = 0;
  int n_gdn_layers = 0;
  std::size_t total_stored_experts = 0;
  for (int i = 0; i < cfg_.num_layers; ++i) {
    auto& l = bb_layers_[static_cast<std::size_t>(i)];
    const std::string p = "l" + std::to_string(i);
    l.is_full = ((i + 1) % cfg_.full_attn_interval) == 0;
    l.in_ln = upload(p + ".in_ln");
    l.post_ln = upload(p + ".post_ln");
    l.router = upload(p + ".router");
    l.sh_gate = upload(p + ".sh_gate");
    if (!l.in_ln || !l.post_ln || !l.router || !l.sh_gate) return false;
    if (!load_lin(p + ".sh.gate", l.sh_g) || !load_lin(p + ".sh.up", l.sh_u) ||
        !load_lin(p + ".sh.down", l.sh_d))
      return false;

    auto load_moe = [&](const char* proj, MoeSlabW& m) -> bool {
      m.w = static_cast<const std::uint8_t*>(upload(p + ".moe." + proj + ".w"));
      m.s = static_cast<const std::uint8_t*>(upload(p + ".moe." + proj + ".s"));
      m.s2 = static_cast<const float*>(upload(p + ".moe." + proj + ".s2"));
      return m.w && m.s && m.s2;
    };
    if (!load_moe("gate", l.moe_g) || !load_moe("up", l.moe_u) || !load_moe("down", l.moe_d))
      return false;
    if (const TensorView* rv = gf.find(p + ".moe.remap")) {
      l.moe_remap = reinterpret_cast<const std::int32_t*>(slab_base + rv->rel_offset);
    }
    if (const TensorView* gw = gf.find(p + ".moe.gate.w")) {
      total_stored_experts += gw->shape[0];
    }

    if (!l.is_full) {
      ++n_gdn_layers;
      if (!load_lin(p + ".gdn.qkv", l.gdn_qkv) || !load_lin(p + ".gdn.z", l.gdn_z) ||
          !load_lin(p + ".gdn.out", l.gdn_out))
        return false;
      l.gdn_a = upload(p + ".gdn.a");
      l.gdn_b = upload(p + ".gdn.b");
      l.gdn_conv = upload(p + ".gdn.conv");
      l.gdn_a_log = static_cast<const float*>(upload(p + ".gdn.a_log"));
      l.gdn_dt_bias = static_cast<const float*>(upload(p + ".gdn.dt_bias"));
      l.gdn_norm = upload(p + ".gdn.norm");
      if (!l.gdn_a || !l.gdn_b || !l.gdn_conv || !l.gdn_a_log || !l.gdn_dt_bias || !l.gdn_norm)
        return false;
    } else {
      ++n_full_layers;
      if (!load_lin(p + ".attn.q", l.attn_q) || !load_lin(p + ".attn.k", l.attn_k) ||
          !load_lin(p + ".attn.v", l.attn_v) || !load_lin(p + ".attn.o", l.attn_o))
        return false;
      l.attn_qn = upload(p + ".attn.qn");
      l.attn_kn = upload(p + ".attn.kn");
      if (!l.attn_qn || !l.attn_kn) return false;
    }
  }

  auto load_tower = [&](const std::string& p, TowerLayerW& tl) -> bool {
    tl.tok_emb = upload(p + ".tok_emb");
    tl.enorm = upload(p + ".enorm");
    tl.hnorm = upload(p + ".hnorm");
    tl.in_ln = upload(p + ".in_ln");
    tl.qn = upload(p + ".qn");
    tl.kn = upload(p + ".kn");
    tl.post_ln = upload(p + ".post_ln");
    tl.fin_ln = upload(p + ".fin_ln");
    return tl.tok_emb && tl.enorm && tl.hnorm && tl.in_ln && tl.qn && tl.kn && tl.post_ln &&
           tl.fin_ln && load_lin(p + ".eh", tl.eh) && load_lin(p + ".qkv", tl.qkv) &&
           load_lin(p + ".o", tl.o) && load_lin(p + ".w1", tl.w1) && load_lin(p + ".w3", tl.w3) &&
           load_lin(p + ".w2", tl.w2);
  };
  tower_shared_.resize(static_cast<std::size_t>(cfg_.tower_shared));
  for (int i = 0; i < cfg_.tower_shared; ++i) {
    if (!load_tower("ts" + std::to_string(i), tower_shared_[static_cast<std::size_t>(i)]))
      return false;
  }
  tower_res_.resize(static_cast<std::size_t>(cfg_.tower_residual));
  cb_heads_.resize(static_cast<std::size_t>(cfg_.tower_residual));
  for (int i = 0; i < cfg_.tower_residual; ++i) {
    const std::string p = "tr" + std::to_string(i);
    if (!load_tower(p, tower_res_[static_cast<std::size_t>(i)]) ||
        !load_lin(p + ".head", cb_heads_[static_cast<std::size_t>(i)]))
      return false;
  }

  weight_bytes_ = arena.used_bytes() - arena_start;
  std::fprintf(stderr,
               "[glitter-drama3] loaded %.2f GiB (dense=%s, sem_head=%s, tower=%s, cb_heads=%s, "
               "experts=%zu/%d)\n",
               static_cast<double>(weight_bytes_) / (1024.0 * 1024.0 * 1024.0),
               (!bb_layers_.empty() && !bb_layers_[0].gdn_qkv.is_nvfp4) ? "bf16" : "nvfp4",
               !sem_head_.is_nvfp4 ? "bf16" : "nvfp4",
               (!tower_shared_.empty() && !tower_shared_[0].qkv.is_nvfp4) ? "bf16" : "nvfp4",
               (!cb_heads_.empty() && !cb_heads_[0].is_nvfp4) ? "bf16" : "nvfp4",
               total_stored_experts, cfg_.num_layers * cfg_.num_experts);

  // Allocate single contiguous persistent GPU state + scratch slab for Drama 3 (conditioned + CFG unconditioned)!
  max_pages_per_layer_ = (max_seq_len_ + tokens_per_page_ - 1) / tokens_per_page_ + 1;
  fa_pages_.assign(static_cast<std::size_t>(n_full_layers), {});
  unc_fa_pages_.assign(static_cast<std::size_t>(n_full_layers), {});

  const std::size_t gdn_h_elems =
      static_cast<std::size_t>(n_gdn_layers) * cfg_.lin_nv * cfg_.lin_kd * cfg_.lin_vd;
  const std::size_t gdn_c_elems = static_cast<std::size_t>(n_gdn_layers) * 8192 * 4;
  const int n_tower_layers = cfg_.tower_shared + cfg_.tower_residual;
  const std::size_t tw_kv_elems =
      static_cast<std::size_t>(n_tower_layers) * max_seq_len_ * cfg_.tower_nkv * cfg_.tower_hd;
  const std::size_t dec_bb_bytes = 2 * 1024 * 1024;  // 2 MiB fixed M=1/M=2 backbone graph scratch
  const std::size_t dec_tw_bytes = 1024 * 1024;      // 1 MiB fixed M=1 tower graph scratch (incl Split-KV)
  const std::size_t logits_elems = static_cast<std::size_t>(
      std::max(sem_head_padded_rows_, cfg_.tower_vocab));
  // Header (20 KiB/row) + backbone/tower scratch (144 KiB/row) = 164 KiB/row
  prefill_scratch_bytes_ = static_cast<std::size_t>(max_seq_len_) * 168 * 1024;
  prefill_dequant_bytes_ = 40 * 1024 * 1024;  // 40 MiB reusable dequant scratch (max 9216*2048*2 = 36 MiB)

  const std::size_t state_bytes =
      2 * align256(gdn_h_elems * sizeof(float)) + 2 * align256(gdn_c_elems * sizeof(float)) +
      2 * align256(static_cast<std::size_t>(n_full_layers * max_pages_per_layer_) * 4) +
      2 * align256(tw_kv_elems * 2) + align256(2 * 11 * 4) + align256(2 * 4) +
      2 * align256(2 * cfg_.hidden * 2) + 3 * align256(cfg_.hidden * 2) +
      align256(2 * logits_elems * 2) + align256(sizeof(TowerStepArgs)) + align256(16 * 4) +
      dec_bb_bytes + dec_tw_bytes + prefill_scratch_bytes_ + prefill_dequant_bytes_ +
      align256(10 * kDacWindowFrames * 4) + align256(kDacWindowFrames * kDacHopSamples * 4) + 4096;

  const MemKind mkind = cuda.ready() ? MemKind::Device : MemKind::HostAligned;
  if (!state_slab_.allocate(state_bytes, mkind)) {
    if (err_out) *err_out = "failed to allocate Drama3 state slab";
    return false;
  }

  BumpAlloc ba{state_slab_.data(), state_slab_.data() + state_slab_.size_bytes()};
  gdn_h_state_ = ba.take<float>(gdn_h_elems);
  unc_gdn_h_state_ = ba.take<float>(gdn_h_elems);
  gdn_conv_state_ = ba.take<float>(gdn_c_elems);
  unc_gdn_conv_state_ = ba.take<float>(gdn_c_elems);
  fa_block_tables_dev_ = ba.take<std::uint32_t>(
      static_cast<std::size_t>(n_full_layers * max_pages_per_layer_));
  unc_fa_block_tables_dev_ = ba.take<std::uint32_t>(
      static_cast<std::size_t>(n_full_layers * max_pages_per_layer_));
  tower_k_cache_ = ba.take<std::uint16_t>(tw_kv_elems);
  tower_v_cache_ = ba.take<std::uint16_t>(tw_kv_elems);
  dec_frame_dev_ = ba.take<std::uint32_t>(2 * 11);
  dec_pos_dev_ = ba.take<int>(2);
  dec_x_dev_ = ba.take<std::uint16_t>(2 * cfg_.hidden);
  dec_hidden_out_ = ba.take<std::uint16_t>(2 * cfg_.hidden);
  dec_sem_logits_dev_ = ba.take<std::uint16_t>(2 * logits_elems);
  dec_tw_shared_in_ = ba.take<std::uint16_t>(cfg_.hidden);
  dec_tw_ha_ = ba.take<std::uint16_t>(cfg_.hidden);
  dec_tw_hb_ = ba.take<std::uint16_t>(cfg_.hidden);
  dec_tower_args_dev_ = ba.take<TowerStepArgs>(1);
  dec_res_codes_dev_ = ba.take<std::uint32_t>(16);
  dec_bb_scratch_ = ba.take<std::byte>(dec_bb_bytes);
  dec_tw_scratch_ = ba.take<std::byte>(dec_tw_bytes);
  prefill_scratch_ = ba.take<std::byte>(prefill_scratch_bytes_);
  prefill_dequant_buf_ = ba.take<std::byte>(prefill_dequant_bytes_);
  dac_codes_dev_ = ba.take<std::int32_t>(10 * kDacWindowFrames);
  dac_pcm_dev_ = ba.take<float>(kDacWindowFrames * kDacHopSamples);

#if GLITTER_HAS_CUDA
  // Keep 13L residual tower + 9 codebook heads in lossless BF16 by default: codebooks 1..9 carry
  // breath noise, vocal fry, sibilance, and laugh micro-acoustics, and BF16 tower runs at ~18.6 ms/f
  // (2.5x faster than real-time) with zero extra Arena VRAM. Set GLITTER_DRAMA3_FP8_TOWER=1 (or
  // GLITTER_DRAMA3_BF16_TOWER=0) to quantize tower + cb_heads in-place to FP8 E4M3 (~14.1 ms/f).
  const char* env_fp8_tw = std::getenv("GLITTER_DRAMA3_FP8_TOWER");
  const char* env_bf16_tw = std::getenv("GLITTER_DRAMA3_BF16_TOWER");
  const bool want_fp8_tower =
      (env_fp8_tw && env_fp8_tw[0] == '1') || (env_bf16_tw && env_bf16_tw[0] == '0');
  if (cuda.ready() && want_fp8_tower && prefill_dequant_buf_) {
    auto quant_lin_inplace = [&](DramaLinW& lin) -> bool {
      if (lin.is_nvfp4 || lin.is_fp8 || !lin.bf16 || lin.rows <= 0 || lin.cols <= 0 ||
          (lin.cols & 15) != 0)
        return true;
      const std::size_t fp8_bytes = static_cast<std::size_t>(lin.rows) * lin.cols;
      if (fp8_bytes > prefill_dequant_bytes_) return true;
      std::byte* scale_mem = arena.alloc(static_cast<std::size_t>(lin.rows) * sizeof(float));
      if (!scale_mem) return false;
      auto* row_scales = reinterpret_cast<float*>(scale_mem);
      auto* tmp_fp8 = static_cast<std::uint8_t*>(prefill_dequant_buf_);
      kernels::drama3::launch_quant_bf16_to_fp8_rowscale(lin.bf16, tmp_fp8, row_scales, lin.rows,
                                                         lin.cols, cuda.stream());
      // Overwrite first half of the resident BF16 weight buffer in-place (zero extra VRAM!)
      cudaMemcpyAsync(const_cast<void*>(lin.bf16), tmp_fp8, fp8_bytes, cudaMemcpyDeviceToDevice,
                      cuda.stream());
      lin.is_fp8 = true;
      lin.w = reinterpret_cast<const std::uint8_t*>(lin.bf16);
      lin.fp8_row_scale = row_scales;
      lin.bf16 = nullptr;
      return true;
    };
    auto quant_tower_layer = [&](TowerLayerW& tl) -> bool {
      return quant_lin_inplace(tl.eh) && quant_lin_inplace(tl.qkv) && quant_lin_inplace(tl.o) &&
             quant_lin_inplace(tl.w1) && quant_lin_inplace(tl.w3) && quant_lin_inplace(tl.w2);
    };
    bool q_ok = true;
    for (auto& tl : tower_shared_) q_ok = q_ok && quant_tower_layer(tl);
    for (auto& tl : tower_res_) q_ok = q_ok && quant_tower_layer(tl);
    for (auto& ch : cb_heads_) q_ok = q_ok && quant_lin_inplace(ch);
    cudaStreamSynchronize(cuda.stream());
    if (q_ok) {
      weight_bytes_ = arena.used_bytes() - arena_start;
      std::fprintf(stderr, "[glitter-drama3] tower + cb_heads quantized in-place to FP8 E4M3 (2x faster tower decode)\n");
    }
  }
#endif

#if GLITTER_HAS_CUDA
  if (cuda.ready()) {
    if (cudaMallocHost(&pinned_sem_logits_, 2 * logits_elems * sizeof(std::uint16_t)) != cudaSuccess ||
        cudaMallocHost(&pinned_res_codes_, 16 * sizeof(std::uint32_t)) != cudaSuccess ||
        cudaMallocHost(&pinned_tower_args_, sizeof(TowerStepArgs)) != cudaSuccess) {
      if (err_out) *err_out = "failed to allocate pinned Drama3 host staging buffers";
      return false;
    }
  }
#endif

  if (!dac_plan_path.empty() && cuda.ready()) {
    if (!dac_trt_.load(dac_plan_path, err_out)) return false;
    if (!dac_trt_.set_tensor("codes", dac_codes_dev_, err_out)) return false;
    if (!dac_trt_.set_tensor("pcm_44k", dac_pcm_dev_, err_out)) return false;
  }
  return true;
}

bool Drama3ModelSlot::ensure_pages_for(std::vector<std::vector<std::uint32_t>>& pages,
                                       std::uint32_t* bt_dev, int seq_len, KvPagePool& kv_pool,
                                       const CudaContext& cuda) {
  const int needed = (seq_len + tokens_per_page_ - 1) / tokens_per_page_;
  if (needed > max_pages_per_layer_) return false;
  bool changed = false;
  for (std::size_t fi = 0; fi < pages.size(); ++fi) {
    while (static_cast<int>(pages[fi].size()) < needed) {
      const std::uint32_t pid = kv_pool.alloc_page(id_, 0);
      if (pid == KvPagePool::kInvalidPage) return false;
      pages[fi].push_back(pid);
      changed = true;
    }
  }
#if GLITTER_HAS_CUDA
  if (changed && cuda.ready()) {
    for (std::size_t fi = 0; fi < pages.size(); ++fi) {
      cudaMemcpyAsync(bt_dev + fi * max_pages_per_layer_, pages[fi].data(),
                      pages[fi].size() * sizeof(std::uint32_t), cudaMemcpyHostToDevice,
                      cuda.stream());
    }
  }
#else
  (void)changed;
  (void)bt_dev;
  (void)cuda;
#endif
  return true;
}

bool Drama3ModelSlot::ensure_fullattn_pages(int seq_len, KvPagePool& kv_pool,
                                            const CudaContext& cuda) {
  return ensure_pages_for(fa_pages_, fa_block_tables_dev_, seq_len, kv_pool, cuda);
}

void Drama3ModelSlot::reset_utterance(KvPagePool& kv_pool) {
  for (auto& pages : fa_pages_) {
    for (std::uint32_t pid : pages) kv_pool.release_page(pid, /*keep_warm=*/false);
    pages.clear();
  }
  for (auto& pages : unc_fa_pages_) {
    for (std::uint32_t pid : pages) kv_pool.release_page(pid, /*keep_warm=*/false);
    pages.clear();
  }
  active_ = false;
  has_pending_frame_ = false;
  next_pos_ = 0;
  unc_next_pos_ = 0;
  cfg_active_ = false;
  cfg_gamma_ = 1.0f;
  ras_window_.clear();
  emitted_frames_.clear();
  dac_history_.clear();
  dac_pending_.clear();
  pcm_44k_stream_.clear();
  sum_bb_ms_ = sum_tw_ms_ = sum_dac_ms_ = 0.0;
  timed_frames_ = 0;
  buffered_audio_ms_ = 0.0;
}

#if GLITTER_HAS_CUDA
void Drama3ModelSlot::launch_lin_rows(void* out_bf16, const void* x_bf16, const DramaLinW& lin,
                                      int rows, int M, int K, cudaStream_t stream) {
  const std::size_t bf16_w_bytes = static_cast<std::size_t>(M) * K * 2;
  if (lin.is_fp8) {
    if (rows >= 16 && prefill_dequant_buf_ != nullptr && bf16_w_bytes <= prefill_dequant_bytes_) {
      kernels::drama3::launch_dequant_fp8_to_bf16(lin.w, lin.fp8_row_scale, prefill_dequant_buf_, M,
                                                  K, stream);
      if (kernels::drama3::gemm_bf16_tn(x_bf16, prefill_dequant_buf_, out_bf16, rows, M, K, stream))
        return;
    }
    kernels::drama3::launch_fp8_gemv_rows_bf16(out_bf16, x_bf16, lin.w, lin.fp8_row_scale, rows, M,
                                               K, stream);
  } else if (lin.is_nvfp4) {
    if (rows >= 16 && prefill_dequant_buf_ != nullptr && bf16_w_bytes <= prefill_dequant_bytes_) {
      kernels::drama3::launch_dequant_nvfp4_to_bf16(lin.w, lin.s, lin.s2, prefill_dequant_buf_, M,
                                                    K, stream);
      if (kernels::drama3::gemm_bf16_tn(x_bf16, prefill_dequant_buf_, out_bf16, rows, M, K, stream))
        return;
    }
    kernels::launch_nvfp4_gemv_rows_bf16(out_bf16, x_bf16, lin.w, lin.s, lin.s2, nullptr, rows, M,
                                         K, stream);
  } else {
    if (rows >= 8 && kernels::drama3::gemm_bf16_tn(x_bf16, lin.bf16, out_bf16, rows, M, K, stream))
      return;
    kernels::launch_bf16_gemv_rows_bf16(out_bf16, x_bf16, lin.bf16, nullptr, rows, M, K, stream);
  }
}

void Drama3ModelSlot::launch_lin_swiglu(void* out_bf16, const void* x_bf16, const DramaLinW& gate,
                                        const DramaLinW& up, void* scratch_up_bf16, int rows, int M,
                                        int K, cudaStream_t stream) {
  if (rows == 1 && gate.is_fp8 && up.is_fp8) {
    kernels::drama3::launch_fp8_gemv_swiglu_bf16(out_bf16, x_bf16, gate.w, gate.fp8_row_scale, up.w,
                                                 up.fp8_row_scale, M, K, stream);
  } else if (rows == 1 && gate.is_nvfp4 && up.is_nvfp4) {
    kernels::launch_nvfp4_gemv_swiglu_bf16(out_bf16, x_bf16, gate.w, gate.s, gate.s2, up.w, up.s,
                                           up.s2, M, K, stream);
  } else if (rows < 8 && !gate.is_nvfp4 && !gate.is_fp8 && !up.is_nvfp4 && !up.is_fp8) {
    kernels::launch_bf16_gemv_swiglu_rows_bf16(out_bf16, x_bf16, gate.bf16, up.bf16, rows, M, K,
                                               stream);
  } else {
    launch_lin_rows(out_bf16, x_bf16, gate, rows, M, K, stream);
    launch_lin_rows(scratch_up_bf16, x_bf16, up, rows, M, K, stream);
    kernels::launch_silu_mul_bf16(out_bf16, out_bf16, scratch_up_bf16, rows * M, stream);
  }
}

void Drama3ModelSlot::run_backbone_layers(int rows, int pos_start, const int* pos_dev,
                                          void* x_in_out, void* act_buf, float* gdn_h,
                                          float* gdn_conv, const std::uint32_t* fa_bt,
                                          cudaStream_t stream) {
  const std::size_t r = static_cast<std::size_t>(rows);
  const std::size_t base_off = align256(static_cast<std::size_t>(max_seq_len_) * 20 * 1024);
  const std::size_t cap = (rows == 1) ? (2 * 1024 * 1024) : (prefill_scratch_bytes_ - base_off);
  BumpAlloc ba{static_cast<std::byte*>(act_buf), static_cast<std::byte*>(act_buf) + cap};

  auto* x_norm = ba.take<std::uint16_t>(r * cfg_.hidden);
  auto* resid = ba.take<std::uint16_t>(r * cfg_.hidden);
  auto* attn_delta = ba.take<std::uint16_t>(r * cfg_.hidden);
  // GDN + FullAttn shared region
  auto* qkv = ba.take<std::uint16_t>(r * 8192);
  auto* qkv_sm = ba.take<std::uint16_t>(r * 8192);
  auto* z_or_q = ba.take<std::uint16_t>(r * 4096);
  auto* y_or_gate = ba.take<std::uint16_t>(r * 4096);
  auto* y_norm_or_ao = ba.take<std::uint16_t>(r * 4096);
  auto* gdn_gate = ba.take<float>(r * 32);
  auto* gdn_beta = ba.take<float>(r * 32);
  auto* fa_k = ba.take<std::uint16_t>(r * 512);
  auto* fa_v = ba.take<std::uint16_t>(r * 512);
  // MoE buffers
  auto* router_logits = ba.take<float>(r * cfg_.num_experts);
  auto* exp_ids = ba.take<std::uint32_t>(r * cfg_.top_k);
  auto* exp_w = ba.take<float>(r * cfg_.top_k);
  auto* sh_scale = ba.take<float>(r);
  auto* moe_act = ba.take<std::uint16_t>(r * cfg_.top_k * cfg_.moe_inter);
  auto* sh_act = ba.take<std::uint16_t>(r * cfg_.shared_inter);
  auto* routed_down = ba.take<std::uint16_t>(r * cfg_.top_k * cfg_.hidden);
  auto* sh_down = ba.take<std::uint16_t>(r * cfg_.hidden);
  auto* split_kv_buf =
      (rows == 1) ? ba.take<float>(static_cast<std::size_t>(cfg_.num_q_heads) * 24 * (cfg_.head_dim + 2))
                  : nullptr;
  auto* moe_grp_offsets =
      (rows >= 4 && cfg_.num_experts <= 256) ? ba.take<std::uint32_t>(cfg_.num_experts + 1) : nullptr;
  auto* moe_grp_idx =
      (rows >= 4 && cfg_.num_experts <= 256) ? ba.take<std::uint32_t>(r * cfg_.top_k) : nullptr;

  int gdn_idx = 0;
  int fa_idx = 0;
  for (int i = 0; i < cfg_.num_layers; ++i) {
    const auto& l = bb_layers_[static_cast<std::size_t>(i)];
    kernels::drama3::launch_zero_rmsnorm_bf16(x_in_out, nullptr, l.in_ln, x_norm, nullptr, rows,
                                              cfg_.hidden, cfg_.rms_eps, stream);

    if (!l.is_full) {
      launch_lin_rows(qkv, x_norm, l.gdn_qkv, rows, 8192, cfg_.hidden, stream);
      launch_lin_rows(z_or_q, x_norm, l.gdn_z, rows, 4096, cfg_.hidden, stream);
      kernels::drama3::launch_gdn_ab_gate_beta_bf16(x_norm, l.gdn_a, l.gdn_b, l.gdn_a_log,
                                                    l.gdn_dt_bias, gdn_gate, gdn_beta, rows,
                                                    cfg_.lin_nv, cfg_.hidden, stream);

      float* conv_st = gdn_conv + static_cast<std::size_t>(gdn_idx) * 8192 * 4;
      float* h_st =
          gdn_h + static_cast<std::size_t>(gdn_idx) * cfg_.lin_nv * cfg_.lin_kd * cfg_.lin_vd;
      ++gdn_idx;

      kernels::drama3::launch_gdn_conv1d_silu_l2norm_bf16(
          conv_st, qkv, l.gdn_conv, qkv_sm, rows, cfg_.lin_nk, cfg_.lin_nv, cfg_.lin_kd, stream);
      kernels::drama3::launch_gdn_recurrence_bf16(h_st, qkv_sm, gdn_gate, gdn_beta, y_or_gate, rows,
                                                  cfg_.lin_nk, cfg_.lin_nv, cfg_.lin_kd, stream);
      kernels::drama3::launch_gdn_gated_rmsnorm_bf16(y_or_gate, z_or_q, l.gdn_norm, y_norm_or_ao,
                                                     rows, cfg_.lin_nv, cfg_.lin_vd, cfg_.rms_eps,
                                                     stream);
      launch_lin_rows(attn_delta, y_norm_or_ao, l.gdn_out, rows, cfg_.hidden, 4096, stream);
    } else {
      const std::uint32_t* bt =
          fa_bt + static_cast<std::size_t>(fa_idx) * max_pages_per_layer_;
      ++fa_idx;
      launch_lin_rows(qkv, x_norm, l.attn_q, rows, 8192, cfg_.hidden, stream);
      launch_lin_rows(fa_k, x_norm, l.attn_k, rows, 512, cfg_.hidden, stream);
      launch_lin_rows(fa_v, x_norm, l.attn_v, rows, 512, cfg_.hidden, stream);
      kernels::drama3::launch_fullattn_qkv_rope_paged_bf16(
          qkv, fa_k, fa_v, l.attn_qn, l.attn_kn, z_or_q, y_or_gate, kv_pool_base_, kv_page_bytes_,
          v_off_in_page_, bt, tokens_per_page_, rows, pos_start, pos_dev, cfg_.num_q_heads,
          cfg_.num_kv_heads, cfg_.head_dim, cfg_.rotary_dim, cfg_.rope_theta, cfg_.rms_eps, stream);
      kernels::drama3::launch_fullattn_paged_gqa_gated_bf16(
          z_or_q, y_or_gate, kv_pool_base_, kv_page_bytes_, v_off_in_page_, bt, tokens_per_page_,
          y_norm_or_ao, split_kv_buf, rows, pos_start, pos_dev, cfg_.num_q_heads, cfg_.num_kv_heads,
          cfg_.head_dim, stream);
      launch_lin_rows(attn_delta, y_norm_or_ao, l.attn_o, rows, cfg_.hidden, 4096, stream);
    }

    // Fused attention residual + post_attention_layernorm
    kernels::drama3::launch_zero_rmsnorm_bf16(attn_delta, x_in_out, l.post_ln, x_norm, resid, rows,
                                              cfg_.hidden, cfg_.rms_eps, stream);

    // MoE: Parallel 48-SM Router -> Fused Gate+Up+SwiGLU -> 4x-tiled Down -> uint4 Blend+Resid
    kernels::drama3::launch_moe_router_topk_bf16(x_norm, l.router, l.sh_gate, router_logits,
                                                 exp_ids, exp_w, sh_scale, rows, cfg_.num_experts,
                                                 cfg_.hidden, cfg_.top_k, stream, l.moe_remap);
    const bool sh_nv4 = l.sh_g.is_nvfp4 && l.sh_u.is_nvfp4 && l.sh_d.is_nvfp4;
    if (rows >= 4 && moe_grp_offsets != nullptr && moe_grp_idx != nullptr) {
      kernels::drama3::launch_moe_group_prefill(exp_ids, moe_grp_offsets, moe_grp_idx, rows,
                                                cfg_.top_k, cfg_.num_experts, stream);
      kernels::drama3::launch_moe_gate_up_grouped_nvfp4(
          x_norm, l.moe_g.w, l.moe_g.s, l.moe_g.s2, l.moe_u.w, l.moe_u.s, l.moe_u.s2, moe_act,
          moe_grp_offsets, moe_grp_idx, cfg_.num_experts, cfg_.moe_inter, cfg_.hidden, cfg_.top_k,
          stream, l.moe_remap);
      kernels::drama3::launch_moe_down_grouped_nvfp4(
          moe_act, l.moe_d.w, l.moe_d.s, l.moe_d.s2, routed_down, moe_grp_offsets, moe_grp_idx,
          cfg_.num_experts, cfg_.hidden, cfg_.moe_inter, stream, l.moe_remap);
      launch_lin_swiglu(sh_act, x_norm, l.sh_g, l.sh_u, qkv, rows, cfg_.shared_inter, cfg_.hidden,
                        stream);
      launch_lin_rows(sh_down, sh_act, l.sh_d, rows, cfg_.hidden, cfg_.shared_inter, stream);
    } else {
      kernels::drama3::launch_moe_gate_up_swiglu_shared_nvfp4(
          x_norm, l.moe_g.w, l.moe_g.s, l.moe_g.s2, l.moe_u.w, l.moe_u.s, l.moe_u.s2, moe_act,
          exp_ids, sh_nv4 ? l.sh_g.w : nullptr, l.sh_g.s, l.sh_g.s2, l.sh_u.w, l.sh_u.s, l.sh_u.s2,
          sh_act, rows, cfg_.moe_inter, cfg_.hidden, cfg_.top_k, stream, l.moe_remap);
      kernels::drama3::launch_moe_down_shared_nvfp4(
          moe_act, l.moe_d.w, l.moe_d.s, l.moe_d.s2, routed_down, exp_ids, sh_act,
          sh_nv4 ? l.sh_d.w : nullptr, l.sh_d.s, l.sh_d.s2, sh_down, rows, cfg_.hidden,
          cfg_.moe_inter, cfg_.top_k, stream, l.moe_remap);
      if (!sh_nv4) {
        launch_lin_swiglu(sh_act, x_norm, l.sh_g, l.sh_u, qkv, rows, cfg_.shared_inter, cfg_.hidden,
                          stream);
        launch_lin_rows(sh_down, sh_act, l.sh_d, rows, cfg_.hidden, cfg_.shared_inter, stream);
      }
    }
    kernels::drama3::launch_moe_blend_resid_bf16(resid, routed_down, exp_w, sh_down, sh_scale,
                                                 x_in_out, rows, cfg_.hidden, cfg_.top_k, stream);
  }
}

void Drama3ModelSlot::run_backbone_cfg_pair(void* x_in_out, void* act_buf, cudaStream_t stream) {
  constexpr int kRows = 2;
  constexpr std::size_t r = 2;
  constexpr std::size_t cap = 2 * 1024 * 1024;
  BumpAlloc ba{static_cast<std::byte*>(act_buf), static_cast<std::byte*>(act_buf) + cap};

  auto* x_norm = ba.take<std::uint16_t>(r * cfg_.hidden);
  auto* resid = ba.take<std::uint16_t>(r * cfg_.hidden);
  auto* attn_delta = ba.take<std::uint16_t>(r * cfg_.hidden);
  auto* qkv = ba.take<std::uint16_t>(r * 8192);
  auto* qkv_sm = ba.take<std::uint16_t>(r * 8192);
  auto* z_or_q = ba.take<std::uint16_t>(r * 4096);
  auto* y_or_gate = ba.take<std::uint16_t>(r * 4096);
  auto* y_norm_or_ao = ba.take<std::uint16_t>(r * 4096);
  auto* gdn_gate = ba.take<float>(r * 32);
  auto* gdn_beta = ba.take<float>(r * 32);
  auto* fa_k = ba.take<std::uint16_t>(r * 512);
  auto* fa_v = ba.take<std::uint16_t>(r * 512);
  auto* router_logits = ba.take<float>(r * cfg_.num_experts);
  auto* exp_ids = ba.take<std::uint32_t>(r * cfg_.top_k);
  auto* exp_w = ba.take<float>(r * cfg_.top_k);
  auto* sh_scale = ba.take<float>(r);
  auto* moe_act = ba.take<std::uint16_t>(r * cfg_.top_k * cfg_.moe_inter);
  auto* sh_act = ba.take<std::uint16_t>(r * cfg_.shared_inter);
  auto* routed_down = ba.take<std::uint16_t>(r * cfg_.top_k * cfg_.hidden);
  auto* sh_down = ba.take<std::uint16_t>(r * cfg_.hidden);
  auto* split_kv_buf =
      ba.take<float>(static_cast<std::size_t>(cfg_.num_q_heads) * 24 * (cfg_.head_dim + 2));
  auto* cfg2_entries = ba.take<kernels::drama3::Cfg2MoeEntry>(2 * cfg_.top_k);

  int gdn_idx = 0;
  int fa_idx = 0;
  for (int i = 0; i < cfg_.num_layers; ++i) {
    const auto& l = bb_layers_[static_cast<std::size_t>(i)];
    kernels::drama3::launch_zero_rmsnorm_bf16(x_in_out, nullptr, l.in_ln, x_norm, nullptr, kRows,
                                              cfg_.hidden, cfg_.rms_eps, stream);

    if (!l.is_full) {
      // Weight-sharing B=2 GEMV reads dense projections ONCE across cond & uncond rows!
      launch_lin_rows(qkv, x_norm, l.gdn_qkv, kRows, 8192, cfg_.hidden, stream);
      launch_lin_rows(z_or_q, x_norm, l.gdn_z, kRows, 4096, cfg_.hidden, stream);
      kernels::drama3::launch_gdn_ab_gate_beta_bf16(x_norm, l.gdn_a, l.gdn_b, l.gdn_a_log,
                                                    l.gdn_dt_bias, gdn_gate, gdn_beta, kRows,
                                                    cfg_.lin_nv, cfg_.hidden, stream);

      const std::size_t c_off = static_cast<std::size_t>(gdn_idx) * 8192 * 4;
      const std::size_t h_off =
          static_cast<std::size_t>(gdn_idx) * cfg_.lin_nv * cfg_.lin_kd * cfg_.lin_vd;
      ++gdn_idx;

      // Seq 0 (conditioned)
      kernels::drama3::launch_gdn_conv1d_silu_l2norm_bf16(
          gdn_conv_state_ + c_off, qkv, l.gdn_conv, qkv_sm, 1, cfg_.lin_nk, cfg_.lin_nv,
          cfg_.lin_kd, stream);
      kernels::drama3::launch_gdn_recurrence_bf16(gdn_h_state_ + h_off, qkv_sm, gdn_gate, gdn_beta,
                                                  y_or_gate, 1, cfg_.lin_nk, cfg_.lin_nv,
                                                  cfg_.lin_kd, stream);
      // Seq 1 (unconditioned CFG)
      kernels::drama3::launch_gdn_conv1d_silu_l2norm_bf16(
          unc_gdn_conv_state_ + c_off, qkv + 8192, l.gdn_conv, qkv_sm + 8192, 1, cfg_.lin_nk,
          cfg_.lin_nv, cfg_.lin_kd, stream);
      kernels::drama3::launch_gdn_recurrence_bf16(unc_gdn_h_state_ + h_off, qkv_sm + 8192,
                                                  gdn_gate + 32, gdn_beta + 32, y_or_gate + 4096,
                                                  1, cfg_.lin_nk, cfg_.lin_nv, cfg_.lin_kd, stream);

      kernels::drama3::launch_gdn_gated_rmsnorm_bf16(y_or_gate, z_or_q, l.gdn_norm, y_norm_or_ao,
                                                     kRows, cfg_.lin_nv, cfg_.lin_vd, cfg_.rms_eps,
                                                     stream);
      launch_lin_rows(attn_delta, y_norm_or_ao, l.gdn_out, kRows, cfg_.hidden, 4096, stream);
    } else {
      const std::size_t bt_off = static_cast<std::size_t>(fa_idx) * max_pages_per_layer_;
      const std::uint32_t* bt0 = fa_block_tables_dev_ + bt_off;
      const std::uint32_t* bt1 = unc_fa_block_tables_dev_ + bt_off;
      ++fa_idx;

      launch_lin_rows(qkv, x_norm, l.attn_q, kRows, 8192, cfg_.hidden, stream);
      launch_lin_rows(fa_k, x_norm, l.attn_k, kRows, 512, cfg_.hidden, stream);
      launch_lin_rows(fa_v, x_norm, l.attn_v, kRows, 512, cfg_.hidden, stream);

      // Seq 0 (conditioned)
      kernels::drama3::launch_fullattn_qkv_rope_paged_bf16(
          qkv, fa_k, fa_v, l.attn_qn, l.attn_kn, z_or_q, y_or_gate, kv_pool_base_, kv_page_bytes_,
          v_off_in_page_, bt0, tokens_per_page_, 1, 0, dec_pos_dev_, cfg_.num_q_heads,
          cfg_.num_kv_heads, cfg_.head_dim, cfg_.rotary_dim, cfg_.rope_theta, cfg_.rms_eps, stream);
      kernels::drama3::launch_fullattn_paged_gqa_gated_bf16(
          z_or_q, y_or_gate, kv_pool_base_, kv_page_bytes_, v_off_in_page_, bt0, tokens_per_page_,
          y_norm_or_ao, split_kv_buf, 1, 0, dec_pos_dev_, cfg_.num_q_heads, cfg_.num_kv_heads,
          cfg_.head_dim, stream);

      // Seq 1 (unconditioned CFG)
      kernels::drama3::launch_fullattn_qkv_rope_paged_bf16(
          qkv + 8192, fa_k + 512, fa_v + 512, l.attn_qn, l.attn_kn, z_or_q + 4096,
          y_or_gate + 4096, kv_pool_base_, kv_page_bytes_, v_off_in_page_, bt1, tokens_per_page_,
          1, 0, dec_pos_dev_ + 1, cfg_.num_q_heads, cfg_.num_kv_heads, cfg_.head_dim,
          cfg_.rotary_dim, cfg_.rope_theta, cfg_.rms_eps, stream);
      kernels::drama3::launch_fullattn_paged_gqa_gated_bf16(
          z_or_q + 4096, y_or_gate + 4096, kv_pool_base_, kv_page_bytes_, v_off_in_page_, bt1,
          tokens_per_page_, y_norm_or_ao + 4096, split_kv_buf, 1, 0, dec_pos_dev_ + 1,
          cfg_.num_q_heads, cfg_.num_kv_heads, cfg_.head_dim, stream);

      launch_lin_rows(attn_delta, y_norm_or_ao, l.attn_o, kRows, cfg_.hidden, 4096, stream);
    }

    kernels::drama3::launch_zero_rmsnorm_bf16(attn_delta, x_in_out, l.post_ln, x_norm, resid, kRows,
                                              cfg_.hidden, cfg_.rms_eps, stream);

    kernels::drama3::launch_moe_router_topk_bf16(x_norm, l.router, l.sh_gate, router_logits,
                                                 exp_ids, exp_w, sh_scale, kRows, cfg_.num_experts,
                                                 cfg_.hidden, cfg_.top_k, stream, l.moe_remap);
    const bool sh_nv4 = l.sh_g.is_nvfp4 && l.sh_u.is_nvfp4 && l.sh_d.is_nvfp4;
    kernels::drama3::launch_moe_dedup_cfg2(exp_ids, l.moe_remap, cfg2_entries, cfg_.top_k, stream);
    kernels::drama3::launch_moe_gate_up_cfg2_nvfp4(
        x_norm, l.moe_g.w, l.moe_g.s, l.moe_g.s2, l.moe_u.w, l.moe_u.s, l.moe_u.s2, moe_act,
        cfg2_entries, sh_nv4 ? l.sh_g.w : nullptr, l.sh_g.s, l.sh_g.s2, l.sh_u.w, l.sh_u.s,
        l.sh_u.s2, sh_act, cfg_.moe_inter, cfg_.hidden, cfg_.top_k, stream);
    kernels::drama3::launch_moe_down_cfg2_nvfp4(
        moe_act, l.moe_d.w, l.moe_d.s, l.moe_d.s2, routed_down, cfg2_entries, sh_act,
        sh_nv4 ? l.sh_d.w : nullptr, l.sh_d.s, l.sh_d.s2, sh_down, cfg_.hidden, cfg_.moe_inter,
        cfg_.top_k, stream);
    if (!sh_nv4) {
      launch_lin_swiglu(sh_act, x_norm, l.sh_g, l.sh_u, qkv, kRows, cfg_.shared_inter, cfg_.hidden,
                        stream);
      launch_lin_rows(sh_down, sh_act, l.sh_d, kRows, cfg_.hidden, cfg_.shared_inter, stream);
    }
    kernels::drama3::launch_moe_blend_resid_bf16(resid, routed_down, exp_w, sh_down, sh_scale,
                                                 x_in_out, kRows, cfg_.hidden, cfg_.top_k, stream);
  }
}

void Drama3ModelSlot::run_tower_layer(const TowerLayerW& l, int layer_idx, const void* h_in,
                                      void* h_out, int rows, int pos_start, const int* pos_dev,
                                      bool has_shared, const std::uint32_t* code_ids_dev,
                                      const std::uint32_t* is_sem_dev, const void* shared_in_dev,
                                      void* act_buf, std::size_t act_cap, cudaStream_t stream) {
  const std::size_t r = static_cast<std::size_t>(rows);
  BumpAlloc ba{static_cast<std::byte*>(act_buf), static_cast<std::byte*>(act_buf) + act_cap};

  const int d = cfg_.hidden;
  const int q_w = cfg_.tower_nq * cfg_.tower_hd;
  const int kv_w = cfg_.tower_nkv * cfg_.tower_hd;
  const int qkv_w = 2 * q_w + 2 * kv_w;

  auto* eh_buf = ba.take<std::uint16_t>(r * 2 * d);
  auto* mixed = ba.take<std::uint16_t>(r * d);
  auto* norm_buf = ba.take<std::uint16_t>(r * d);
  auto* qkv_buf = ba.take<std::uint16_t>(r * qkv_w);
  auto* q_buf = ba.take<std::uint16_t>(r * q_w);
  auto* gate_buf = ba.take<std::uint16_t>(r * q_w);
  auto* attn_out = ba.take<std::uint16_t>(r * q_w);
  auto* ffn_a = ba.take<std::uint16_t>(r * cfg_.tower_inter);
  auto* ffn_u = (rows == 1) ? nullptr : ba.take<std::uint16_t>(r * cfg_.tower_inter);
  auto* split_kv_buf =
      (rows == 1) ? ba.take<float>(static_cast<std::size_t>(cfg_.tower_nq) * 24 * (cfg_.tower_hd + 2))
                  : nullptr;

  const std::size_t layer_kv_stride = static_cast<std::size_t>(max_seq_len_) * kv_w;
  auto* k_cache = static_cast<std::uint16_t*>(tower_k_cache_) +
                  static_cast<std::size_t>(layer_idx) * layer_kv_stride;
  auto* v_cache = static_cast<std::uint16_t*>(tower_v_cache_) +
                  static_cast<std::size_t>(layer_idx) * layer_kv_stride;

  kernels::drama3::launch_eh_prep_bf16(h_in, l.tok_emb, code_ids_dev, is_sem_dev, shared_in_dev,
                                       l.enorm, l.hnorm, eh_buf, rows, d, cfg_.tower_vocab,
                                       has_shared ? 1 : 0, cfg_.rms_eps, stream);
  launch_lin_rows(mixed, eh_buf, l.eh, rows, d, 2 * d, stream);
  kernels::drama3::launch_zero_rmsnorm_bf16(mixed, nullptr, l.in_ln, norm_buf, nullptr, rows, d,
                                            cfg_.rms_eps, stream);
  launch_lin_rows(qkv_buf, norm_buf, l.qkv, rows, qkv_w, d, stream);
  kernels::drama3::launch_tower_qkv_rope_cache_bf16(
      qkv_buf, l.qn, l.kn, q_buf, gate_buf, k_cache, v_cache, rows, pos_start, pos_dev,
      cfg_.tower_nq, cfg_.tower_nkv, cfg_.tower_hd, cfg_.tower_rotary_dim, cfg_.tower_rope_base,
      cfg_.rms_eps, stream);
  kernels::drama3::launch_tower_gqa_gated_bf16(q_buf, gate_buf, k_cache, v_cache, attn_out,
                                               split_kv_buf, rows, pos_start, pos_dev, cfg_.tower_nq,
                                               cfg_.tower_nkv, cfg_.tower_hd, stream);
  launch_lin_rows(norm_buf, attn_out, l.o, rows, d, q_w, stream);
  kernels::drama3::launch_zero_rmsnorm_bf16(norm_buf, mixed, l.post_ln, norm_buf, mixed, rows, d,
                                            cfg_.rms_eps, stream);
  launch_lin_swiglu(ffn_a, norm_buf, l.w1, l.w3, ffn_u, rows, cfg_.tower_inter, d, stream);
  launch_lin_rows(norm_buf, ffn_a, l.w2, rows, d, cfg_.tower_inter, stream);
  kernels::drama3::launch_zero_rmsnorm_bf16(norm_buf, mixed, l.fin_ln, h_out, nullptr, rows, d,
                                            cfg_.rms_eps, stream);
}

void Drama3ModelSlot::run_tower_decode_body(cudaStream_t stream) {
  constexpr std::size_t kDecTwCap = 1024 * 1024;
  // 1. Shared enrichment input from previous frame's residual codebooks (b=2..9)
  kernels::drama3::launch_shared_input_bf16(
      dec_frame_dev_, cb_embed_, dec_tw_shared_in_, 1, cfg_.hidden, 11, cfg_.tower_vocab,
      cfg_.sem_start, cfg_.sem_end, 1 + cfg_.tower_vq_bb_cb, cfg_.tower_num_cb, stream);

  const void* cur_in = dec_hidden_out_;
  void* cur_out = dec_tw_ha_;
  for (int li = 0; li < cfg_.tower_shared; ++li) {
    run_tower_layer(tower_shared_[static_cast<std::size_t>(li)], li, cur_in, cur_out, 1, 0,
                    dec_pos_dev_, li == 0, &dec_tower_args_dev_->cb0, &dec_tower_args_dev_->is_sem,
                    dec_tw_shared_in_, dec_tw_scratch_, kDecTwCap, stream);
    cur_in = cur_out;
    cur_out = (cur_out == dec_tw_ha_) ? dec_tw_hb_ : dec_tw_ha_;
  }

  for (int ri = 0; ri < cfg_.tower_residual; ++ri) {
    run_tower_layer(tower_res_[static_cast<std::size_t>(ri)], cfg_.tower_shared + ri, cur_in,
                    cur_out, 1, 0, dec_pos_dev_, false, &dec_tower_args_dev_->cb0,
                    &dec_tower_args_dev_->is_sem, dec_tw_shared_in_, dec_tw_scratch_, kDecTwCap,
                    stream);
    cur_in = cur_out;
    cur_out = (cur_out == dec_tw_ha_) ? dec_tw_hb_ : dec_tw_ha_;
    const auto& head = cb_heads_[static_cast<std::size_t>(ri)];
    launch_lin_rows(dec_sem_logits_dev_, cur_in, head, 1, cfg_.tower_vocab, cfg_.hidden, stream);
    kernels::drama3::launch_tower_sample_topk_topp_bf16(
        dec_sem_logits_dev_, &dec_tower_args_dev_->inv_temp, &dec_tower_args_dev_->top_p,
        &dec_tower_args_dev_->rand_u[ri], &dec_tower_args_dev_->cb0, dec_res_codes_dev_ + ri,
        cfg_.tower_vocab, 30, stream);
  }
}

bool Drama3ModelSlot::sample_sem_and_run_tower(bool can_capture_graph,
                                               std::array<std::uint32_t, 11>& out_frame,
                                               cudaStream_t stream) {
  const int sem_rows = static_cast<int>(cfg_.sem_end - cfg_.sem_start + 2);
  std::vector<float> logits(static_cast<std::size_t>(sem_rows));
  if (cfg_active_ && cfg_gamma_ > 1.0f) {
    const float w = cfg_gamma_ - 1.0f;
    const std::uint16_t* unc_row = pinned_sem_logits_ + sem_head_padded_rows_;
    for (int i = 0; i < sem_rows; ++i) {
      const std::uint32_t c_bits = static_cast<std::uint32_t>(pinned_sem_logits_[i]) << 16;
      const std::uint32_t u_bits = static_cast<std::uint32_t>(unc_row[i]) << 16;
      float lc = 0.0f, lu = 0.0f;
      std::memcpy(&lc, &c_bits, 4);
      std::memcpy(&lu, &u_bits, 4);
      logits[static_cast<std::size_t>(i)] = lc + w * (lc - lu);
    }
  } else {
    for (int i = 0; i < sem_rows; ++i) {
      const std::uint32_t bits = static_cast<std::uint32_t>(pinned_sem_logits_[i]) << 16;
      std::memcpy(&logits[static_cast<std::size_t>(i)], &bits, 4);
    }
  }

  const int picked = sample_semantic_ras(logits, ras_window_, sampling_, rng_);
  std::uint32_t main_tok = cfg_.eos_token_id, cb0 = 0, is_sem_v = 0;
  if (picked > 0) {
    cb0 = static_cast<std::uint32_t>(picked - 1);
    main_tok = cfg_.sem_start + cb0;
    is_sem_v = 1;
  }

  const float eff_tw_temp =
      (sampling_.tower_temperature > 1e-4f) ? sampling_.tower_temperature : sampling_.temperature;
  const float eff_tw_top_p =
      (sampling_.tower_top_p > 1e-4f) ? sampling_.tower_top_p : sampling_.top_p;
  pinned_tower_args_->cb0 = cb0;
  pinned_tower_args_->is_sem = is_sem_v;
  pinned_tower_args_->inv_temp = (eff_tw_temp <= 1e-5f) ? 0.0f : (1.0f / eff_tw_temp);
  pinned_tower_args_->top_p = eff_tw_top_p;
  for (int ri = 0; ri < cfg_.tower_residual; ++ri) {
    pinned_tower_args_->rand_u[ri] = next_u01(rng_);
  }
  if (cudaMemcpyAsync(dec_tower_args_dev_, pinned_tower_args_, sizeof(TowerStepArgs),
                      cudaMemcpyHostToDevice, stream) != cudaSuccess)
    return false;

  if (tower_decode_graph_.captured()) {
    (void)tower_decode_graph_.launch(stream);
  } else if (can_capture_graph) {
    if (tower_decode_graph_.begin_capture(stream)) {
      run_tower_decode_body(stream);
      tower_graph_captured_ = tower_decode_graph_.end_capture(stream);
      if (tower_graph_captured_) {
        (void)tower_decode_graph_.launch(stream);
      } else {
        run_tower_decode_body(stream);
      }
    } else {
      run_tower_decode_body(stream);
    }
  } else {
    run_tower_decode_body(stream);
  }

  if (cudaMemcpyAsync(pinned_res_codes_, dec_res_codes_dev_,
                      static_cast<std::size_t>(cfg_.tower_residual) * sizeof(std::uint32_t),
                      cudaMemcpyDeviceToHost, stream) != cudaSuccess)
    return false;
  if (cudaStreamSynchronize(stream) != cudaSuccess) return false;

  out_frame = {};
  out_frame[0] = main_tok;
  out_frame[1] = cb0;
  for (int ri = 0; ri < cfg_.tower_residual; ++ri) {
    out_frame[2 + ri] = pinned_res_codes_[ri];
  }
  return true;
}
#endif

void Drama3ModelSlot::commit_current_turn_to_history() {
  if (!record_active_turn_) return;
  record_active_turn_ = false;
  if (active_utterance_text_.empty() || emitted_frames_.empty()) return;
  if (max_history_frames_ <= 0 || max_history_turns_ <= 0) return;
  if (static_cast<int>(emitted_frames_.size()) > max_history_frames_) {
    // Keep only turns that fit within the rolling acoustic history budget.
    active_utterance_text_.clear();
    return;
  }
  conv_history_.push_back(Drama3ConvTurn{active_utterance_text_, emitted_frames_});
  active_utterance_text_.clear();
  while (static_cast<int>(conv_history_.size()) > max_history_turns_) {
    conv_history_.pop_front();
  }
  while (conv_history_.size() > 1 &&
         static_cast<int>(conversation_history_frames()) > max_history_frames_) {
    conv_history_.pop_front();
  }
}

bool Drama3ModelSlot::begin_utterance(
    const std::vector<std::array<std::uint32_t, 11>>& prompt_frames, const CudaContext& cuda,
    float temperature, float top_p, std::uint64_t seed, std::string* err_out,
    int cache_prefix_len, const std::vector<std::array<std::uint32_t, 11>>* uncond_frames,
    float cfg_gamma, const Drama3SamplingParams* sampling_override) {
#if !GLITTER_HAS_CUDA
  (void)prompt_frames; (void)cuda; (void)temperature; (void)top_p; (void)seed;
  (void)cache_prefix_len; (void)uncond_frames; (void)cfg_gamma; (void)sampling_override;
  if (err_out) *err_out = "Drama3 requires CUDA";
  return false;
#else
  if (!cuda.ready() || !kv_pool_) {
    if (err_out) *err_out = "Drama3 not initialized with CUDA/KvPagePool";
    return false;
  }
  const int m = static_cast<int>(prompt_frames.size());
  if (m <= 0 || m >= max_seq_len_) {
    if (err_out) *err_out = "Drama3 prompt length out of bounds";
    return false;
  }

  const bool want_cfg =
      (uncond_frames != nullptr && !uncond_frames->empty() &&
       static_cast<int>(uncond_frames->size()) < max_seq_len_ && cfg_gamma > 1.0f);

  reset_utterance(*kv_pool_);
  if (!ensure_fullattn_pages(max_seq_len_, *kv_pool_, cuda)) {
    if (err_out) *err_out = "KvPagePool exhausted allocating Drama3 FullAttn pages";
    return false;
  }
  if (want_cfg && !ensure_pages_for(unc_fa_pages_, unc_fa_block_tables_dev_, max_seq_len_,
                                    *kv_pool_, cuda)) {
    if (err_out) *err_out = "KvPagePool exhausted allocating Drama3 CFG FullAttn pages";
    return false;
  }

  cudaStream_t stream = cuda.stream();
  const int n_full = static_cast<int>(fa_pages_.size());
  const int n_gdn = cfg_.num_layers - n_full;
  const int n_tower_layers = cfg_.tower_shared + cfg_.tower_residual;
  const int tw_kv_w = cfg_.tower_nkv * cfg_.tower_hd;
  const std::size_t gdn_h_bytes =
      static_cast<std::size_t>(n_gdn) * cfg_.lin_nv * cfg_.lin_kd * cfg_.lin_vd * sizeof(float);
  const std::size_t gdn_c_bytes = static_cast<std::size_t>(n_gdn) * 8192 * 4 * sizeof(float);
  const std::size_t layer_tw_stride = static_cast<std::size_t>(max_seq_len_) * tw_kv_w;

  const auto t0 = std::chrono::steady_clock::now();

  const std::size_t base_off = align256(static_cast<std::size_t>(max_seq_len_) * 20 * 1024);
  BumpAlloc hdr{static_cast<std::byte*>(prefill_scratch_),
                static_cast<std::byte*>(prefill_scratch_) + base_off};
  auto* frames_dev = hdr.take<std::uint32_t>(static_cast<std::size_t>(max_seq_len_) * 11);
  auto* code_ids_dev = hdr.take<std::uint32_t>(max_seq_len_);
  auto* is_sem_dev = hdr.take<std::uint32_t>(max_seq_len_);
  auto* shared_in_dev = hdr.take<std::uint16_t>(static_cast<std::size_t>(max_seq_len_) * cfg_.hidden);
  auto* hidden_a = hdr.take<std::uint16_t>(static_cast<std::size_t>(max_seq_len_) * cfg_.hidden);
  auto* hidden_b = hdr.take<std::uint16_t>(static_cast<std::size_t>(max_seq_len_) * cfg_.hidden);
  auto* bb_hiddens = hdr.take<std::uint16_t>(static_cast<std::size_t>(max_seq_len_) * cfg_.hidden);
  void* prefill_act_buf = static_cast<std::byte*>(prefill_scratch_) + base_off;
  const std::size_t prefill_act_cap = prefill_scratch_bytes_ - base_off;

  // 0. If Classifier-Free Guidance is enabled, prefill the short text-only unconditioned sequence
  //    FIRST (no voice reference, no tower!) and cache its last-row semantic logits into row 1.
  int unc_m = 0;
  if (want_cfg) {
    unc_m = static_cast<int>(uncond_frames->size());
    cudaMemsetAsync(unc_gdn_h_state_, 0, gdn_h_bytes, stream);
    cudaMemsetAsync(unc_gdn_conv_state_, 0, gdn_c_bytes, stream);
    cudaMemcpyAsync(frames_dev, uncond_frames->data(), static_cast<std::size_t>(unc_m) * 11 * 4,
                    cudaMemcpyHostToDevice, stream);
    kernels::drama3::launch_embed_backbone_bf16(
        frames_dev, embed_tokens_, cb_embed_, bb_hiddens, unc_m, cfg_.hidden, 11, cfg_.tower_vocab,
        cfg_.sem_start, cfg_.sem_end, cfg_.tower_vq_bb_cb, stream);
    run_backbone_layers(unc_m, 0, nullptr, bb_hiddens, prefill_act_buf, unc_gdn_h_state_,
                        unc_gdn_conv_state_, unc_fa_block_tables_dev_, stream);
    kernels::drama3::launch_zero_rmsnorm_bf16(bb_hiddens, nullptr, final_norm_, bb_hiddens, nullptr,
                                              unc_m, cfg_.hidden, cfg_.rms_eps, stream);
    const void* unc_last_h = bb_hiddens + static_cast<std::size_t>(unc_m - 1) * cfg_.hidden;
    auto* unc_logits_dst = static_cast<std::uint16_t*>(dec_sem_logits_dev_) + sem_head_padded_rows_;
    launch_lin_rows(unc_logits_dst, unc_last_h, sem_head_, 1, sem_head_padded_rows_, cfg_.hidden,
                    stream);
  }

  auto prefill_slice = [&](int start_pos, int count) {
    // 1. Backbone slice (embed -> 40 layers -> final norm)
    cudaMemcpyAsync(frames_dev, prompt_frames.data() + start_pos,
                    static_cast<std::size_t>(count) * 11 * 4, cudaMemcpyHostToDevice, stream);
    kernels::drama3::launch_embed_backbone_bf16(
        frames_dev, embed_tokens_, cb_embed_, bb_hiddens, count, cfg_.hidden, 11, cfg_.tower_vocab,
        cfg_.sem_start, cfg_.sem_end, cfg_.tower_vq_bb_cb, stream);
    run_backbone_layers(count, start_pos, nullptr, bb_hiddens, prefill_act_buf, gdn_h_state_,
                        gdn_conv_state_, fa_block_tables_dev_, stream);
    kernels::drama3::launch_zero_rmsnorm_bf16(bb_hiddens, nullptr, final_norm_, bb_hiddens, nullptr,
                                              count, cfg_.hidden, cfg_.rms_eps, stream);

    // 2. Tower 13-layer KV prefill across global rows [start_pos, start_pos + count)
    kernels::drama3::launch_shared_input_bf16(
        frames_dev, cb_embed_, shared_in_dev, count, cfg_.hidden, 11, cfg_.tower_vocab,
        cfg_.sem_start, cfg_.sem_end, 1 + cfg_.tower_vq_bb_cb, cfg_.tower_num_cb, stream);

    std::vector<std::array<std::uint32_t, 11>> next_f(static_cast<std::size_t>(count));
    for (int i = 0; i < count; ++i) {
      const int gi = start_pos + i;
      if (gi + 1 < m) {
        next_f[static_cast<std::size_t>(i)] = prompt_frames[static_cast<std::size_t>(gi + 1)];
      } else {
        next_f[static_cast<std::size_t>(i)] = {};
        next_f[static_cast<std::size_t>(i)][0] = cfg_.eos_token_id;
      }
    }
    std::vector<std::uint32_t> is_sem_h(static_cast<std::size_t>(count)),
        cb0_h(static_cast<std::size_t>(count));
    for (int i = 0; i < count; ++i) {
      is_sem_h[static_cast<std::size_t>(i)] =
          (next_f[static_cast<std::size_t>(i)][0] >= cfg_.sem_start &&
           next_f[static_cast<std::size_t>(i)][0] <= cfg_.sem_end)
              ? 1u
              : 0u;
      cb0_h[static_cast<std::size_t>(i)] = next_f[static_cast<std::size_t>(i)][1];
    }
    cudaMemcpyAsync(is_sem_dev, is_sem_h.data(), static_cast<std::size_t>(count) * 4,
                    cudaMemcpyHostToDevice, stream);
    cudaMemcpyAsync(code_ids_dev, cb0_h.data(), static_cast<std::size_t>(count) * 4,
                    cudaMemcpyHostToDevice, stream);

    const void* cur_in = bb_hiddens;
    void* cur_out = hidden_a;
    for (int li = 0; li < cfg_.tower_shared; ++li) {
      run_tower_layer(tower_shared_[static_cast<std::size_t>(li)], li, cur_in, cur_out, count,
                      start_pos, nullptr, li == 0, code_ids_dev, is_sem_dev, shared_in_dev,
                      prefill_act_buf, prefill_act_cap, stream);
      cur_in = cur_out;
      cur_out = (cur_out == hidden_a) ? static_cast<void*>(hidden_b) : static_cast<void*>(hidden_a);
    }
    for (int ri = 0; ri < cfg_.tower_residual; ++ri) {
      for (int i = 0; i < count; ++i) {
        cb0_h[static_cast<std::size_t>(i)] = next_f[static_cast<std::size_t>(i)][1 + ri];
      }
      cudaMemcpyAsync(code_ids_dev, cb0_h.data(), static_cast<std::size_t>(count) * 4,
                      cudaMemcpyHostToDevice, stream);
      run_tower_layer(tower_res_[static_cast<std::size_t>(ri)], cfg_.tower_shared + ri, cur_in,
                      cur_out, count, start_pos, nullptr, false, code_ids_dev, is_sem_dev,
                      shared_in_dev, prefill_act_buf, prefill_act_cap, stream);
      cur_in = cur_out;
      cur_out = (cur_out == hidden_a) ? static_cast<void*>(hidden_b) : static_cast<void*>(hidden_a);
    }
  };

  // Ensure both prefix (>=2) and suffix (>=2) take the identical multi-row prefill path!
  const bool use_prefix = (cache_prefix_len >= 2 && cache_prefix_len + 2 <= m);
  int last_slice_rows = m;
  last_prefix_cache_hit_ = false;

  if (!use_prefix) {
    cudaMemsetAsync(gdn_h_state_, 0, gdn_h_bytes, stream);
    cudaMemsetAsync(gdn_conv_state_, 0, gdn_c_bytes, stream);
    prefill_slice(0, m);
    last_slice_rows = m;
  } else {
    const int p = cache_prefix_len;
    const int n_pref_pages = (p + tokens_per_page_ - 1) / tokens_per_page_;
    PrefixCacheSlot* hit_slot = nullptr;
    for (auto& slot : prefix_cache_) {
      if (slot.valid && slot.len == p &&
          slot.frames.size() == static_cast<std::size_t>(p + 1) &&
          std::equal(slot.frames.begin(), slot.frames.end(), prompt_frames.begin())) {
        hit_slot = &slot;
        break;
      }
    }

    if (hit_slot) {
      // Restore bit-exact prefix snapshot (GDN H/conv + FullAttn pages + Tower K/V rows 0..p-1)
      hit_slot->last_use = ++prefix_cache_clock_;
      cudaMemcpyAsync(gdn_h_state_, hit_slot->gdn_h, gdn_h_bytes, cudaMemcpyDeviceToDevice, stream);
      cudaMemcpyAsync(gdn_conv_state_, hit_slot->gdn_conv, gdn_c_bytes, cudaMemcpyDeviceToDevice,
                      stream);
      for (int fi = 0; fi < n_full; ++fi) {
        for (int pi = 0; pi < n_pref_pages; ++pi) {
          std::byte* dst_p =
              kv_pool_base_ + static_cast<std::size_t>(fa_pages_[fi][pi]) * kv_page_bytes_;
          const std::byte* src_p =
              hit_slot->fa_kv +
              (static_cast<std::size_t>(fi) * hit_slot->cap_pages + pi) * kv_page_bytes_;
          cudaMemcpyAsync(dst_p, src_p, kv_page_bytes_, cudaMemcpyDeviceToDevice, stream);
        }
      }
      const std::size_t tw_copy_bytes = static_cast<std::size_t>(p) * tw_kv_w * sizeof(std::uint16_t);
      const std::size_t snap_tw_stride = static_cast<std::size_t>(hit_slot->cap_len) * tw_kv_w;
      for (int li = 0; li < n_tower_layers; ++li) {
        auto* dst_k = static_cast<std::uint16_t*>(tower_k_cache_) +
                      static_cast<std::size_t>(li) * layer_tw_stride;
        auto* dst_v = static_cast<std::uint16_t*>(tower_v_cache_) +
                      static_cast<std::size_t>(li) * layer_tw_stride;
        const auto* src_k = hit_slot->tw_k + static_cast<std::size_t>(li) * snap_tw_stride;
        const auto* src_v = hit_slot->tw_v + static_cast<std::size_t>(li) * snap_tw_stride;
        cudaMemcpyAsync(dst_k, src_k, tw_copy_bytes, cudaMemcpyDeviceToDevice, stream);
        cudaMemcpyAsync(dst_v, src_v, tw_copy_bytes, cudaMemcpyDeviceToDevice, stream);
      }
      prefill_slice(p, m - p);
      last_slice_rows = m - p;
      last_prefix_cache_hit_ = true;
    } else {
      // Cold prefix populate: pick first empty slot or LRU victim, run [0..p-1], snapshot, then [p..m-1]
      PrefixCacheSlot* dst_slot = &prefix_cache_[0];
      for (auto& slot : prefix_cache_) {
        if (!slot.valid) {
          dst_slot = &slot;
          break;
        }
        if (slot.last_use < dst_slot->last_use) dst_slot = &slot;
      }

      cudaMemsetAsync(gdn_h_state_, 0, gdn_h_bytes, stream);
      cudaMemsetAsync(gdn_conv_state_, 0, gdn_c_bytes, stream);
      prefill_slice(0, p);

      if (p > dst_slot->cap_len || n_pref_pages > dst_slot->cap_pages ||
          dst_slot->slab.size_bytes() == 0) {
        const int new_cap_len = std::max(p, 512);
        const int new_cap_pages =
            std::max(n_pref_pages, (new_cap_len + tokens_per_page_ - 1) / tokens_per_page_);
        const std::size_t fa_bytes =
            static_cast<std::size_t>(n_full) * new_cap_pages * kv_page_bytes_;
        const std::size_t tw_elems =
            static_cast<std::size_t>(n_tower_layers) * new_cap_len * tw_kv_w;
        const std::size_t snap_bytes =
            align256(gdn_h_bytes) + align256(gdn_c_bytes) + align256(fa_bytes) +
            2 * align256(tw_elems * sizeof(std::uint16_t)) + 4096;
        dst_slot->valid = false;
        if (dst_slot->slab.allocate(snap_bytes, MemKind::Device)) {
          BumpAlloc sa{dst_slot->slab.data(),
                       dst_slot->slab.data() + dst_slot->slab.size_bytes()};
          dst_slot->gdn_h = sa.take<float>(gdn_h_bytes / sizeof(float));
          dst_slot->gdn_conv = sa.take<float>(gdn_c_bytes / sizeof(float));
          dst_slot->fa_kv = sa.take<std::byte>(fa_bytes);
          dst_slot->tw_k = sa.take<std::uint16_t>(tw_elems);
          dst_slot->tw_v = sa.take<std::uint16_t>(tw_elems);
          dst_slot->cap_len = new_cap_len;
          dst_slot->cap_pages = new_cap_pages;
        }
      }

      if (dst_slot->gdn_h && p <= dst_slot->cap_len && n_pref_pages <= dst_slot->cap_pages) {
        cudaMemcpyAsync(dst_slot->gdn_h, gdn_h_state_, gdn_h_bytes, cudaMemcpyDeviceToDevice, stream);
        cudaMemcpyAsync(dst_slot->gdn_conv, gdn_conv_state_, gdn_c_bytes, cudaMemcpyDeviceToDevice,
                        stream);
        for (int fi = 0; fi < n_full; ++fi) {
          for (int pi = 0; pi < n_pref_pages; ++pi) {
            const std::byte* src_p =
                kv_pool_base_ + static_cast<std::size_t>(fa_pages_[fi][pi]) * kv_page_bytes_;
            std::byte* dst_p =
                dst_slot->fa_kv +
                (static_cast<std::size_t>(fi) * dst_slot->cap_pages + pi) * kv_page_bytes_;
            cudaMemcpyAsync(dst_p, src_p, kv_page_bytes_, cudaMemcpyDeviceToDevice, stream);
          }
        }
        const std::size_t tw_copy_bytes =
            static_cast<std::size_t>(p) * tw_kv_w * sizeof(std::uint16_t);
        const std::size_t snap_tw_stride = static_cast<std::size_t>(dst_slot->cap_len) * tw_kv_w;
        for (int li = 0; li < n_tower_layers; ++li) {
          const auto* src_k = static_cast<const std::uint16_t*>(tower_k_cache_) +
                              static_cast<std::size_t>(li) * layer_tw_stride;
          const auto* src_v = static_cast<const std::uint16_t*>(tower_v_cache_) +
                              static_cast<std::size_t>(li) * layer_tw_stride;
          auto* dst_k = dst_slot->tw_k + static_cast<std::size_t>(li) * snap_tw_stride;
          auto* dst_v = dst_slot->tw_v + static_cast<std::size_t>(li) * snap_tw_stride;
          cudaMemcpyAsync(dst_k, src_k, tw_copy_bytes, cudaMemcpyDeviceToDevice, stream);
          cudaMemcpyAsync(dst_v, src_v, tw_copy_bytes, cudaMemcpyDeviceToDevice, stream);
        }
        dst_slot->frames.assign(prompt_frames.begin(), prompt_frames.begin() + p + 1);
        dst_slot->len = p;
        dst_slot->valid = true;
        dst_slot->last_use = ++prefix_cache_clock_;
      }

      prefill_slice(p, m - p);
      last_slice_rows = m - p;
    }
  }
  cudaStreamSynchronize(stream);
  last_prefill_ms_ =
      std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();

  // Start with a fresh RAS history per utterance (matching official Drama 3).
  ras_window_.clear();
  if (sampling_override != nullptr) {
    sampling_ = *sampling_override;
  } else {
    sampling_ = Drama3SamplingParams{};
    sampling_.temperature = temperature;
    sampling_.top_p = top_p;
  }
  temperature_ = sampling_.temperature;
  top_p_ = sampling_.top_p;
  rng_ = seed ? seed : 1ULL;
  next_pos_ = m;
  unc_next_pos_ = unc_m;
  cfg_active_ = want_cfg;
  cfg_gamma_ = want_cfg ? cfg_gamma : 1.0f;

  // Sample frame 0 from last prefill hidden row using the fixed decode staging buffers.
  // CRITICAL: `tail_row` indexes into `bb_hiddens` (local to the last slice), while `tail_pos` is
  // the GLOBAL sequence position `m - 1` passed to `dec_pos_dev_` for tower KV RoPE & attention!
  const int tail_row = last_slice_rows - 1;
  const int tail_pos = m - 1;
  const int sem_rows = static_cast<int>(cfg_.sem_end - cfg_.sem_start + 2);
  const void* last_h = bb_hiddens + static_cast<std::size_t>(tail_row) * cfg_.hidden;
  cudaMemcpyAsync(dec_hidden_out_, last_h, static_cast<std::size_t>(cfg_.hidden) * 2,
                  cudaMemcpyDeviceToDevice, stream);
  cudaMemcpyAsync(dec_frame_dev_, prompt_frames.back().data(), 11 * 4, cudaMemcpyHostToDevice,
                  stream);
  cudaMemcpyAsync(dec_pos_dev_, &tail_pos, sizeof(int), cudaMemcpyHostToDevice, stream);
  launch_lin_rows(dec_sem_logits_dev_, dec_hidden_out_, sem_head_, 1, sem_head_padded_rows_,
                  cfg_.hidden, stream);
  const std::size_t logits_copy_elems =
      cfg_active_ ? static_cast<std::size_t>(sem_head_padded_rows_ + sem_rows)
                  : static_cast<std::size_t>(sem_rows);
  cudaMemcpyAsync(pinned_sem_logits_, dec_sem_logits_dev_, logits_copy_elems * 2,
                  cudaMemcpyDeviceToHost, stream);
  cudaStreamSynchronize(stream);
  if (!sample_sem_and_run_tower(/*can_capture_graph=*/false, pending_frame_, stream)) {
    if (err_out) *err_out = "tower decode_frame failed on prompt tail";
    return false;
  }
  has_pending_frame_ = true;
  active_ = true;
  return true;
#endif
}

bool Drama3ModelSlot::step_frame(const CudaContext& cuda, bool stop_on_eos,
                                 std::array<std::uint32_t, 11>& frame_out, double* bb_ms_out,
                                 double* tw_ms_out, bool* eof_out, std::string* err_out) {
#if !GLITTER_HAS_CUDA
  (void)cuda; (void)stop_on_eos; (void)frame_out; (void)bb_ms_out; (void)tw_ms_out; (void)eof_out;
  if (err_out) *err_out = "Drama3 requires CUDA";
  return false;
#else
  if (eof_out) *eof_out = false;
  if (!active_ || !has_pending_frame_) {
    active_ = false;
    if (eof_out) *eof_out = true;
    return true;
  }
  const auto cur = pending_frame_;
  has_pending_frame_ = false;
  if (stop_on_eos && cur[0] == cfg_.eos_token_id) {
    active_ = false;
    commit_current_turn_to_history();
    if (eof_out) *eof_out = true;
    return true;
  }
  frame_out = cur;
  emitted_frames_.push_back(cur);
  if (next_pos_ >= max_seq_len_ || (cfg_active_ && unc_next_pos_ >= max_seq_len_) ||
      static_cast<int>(emitted_frames_.size()) >= max_gen_frames_) {
    active_ = false;
    commit_current_turn_to_history();
    if (bb_ms_out) *bb_ms_out = 0.0;
    if (tw_ms_out) *tw_ms_out = 0.0;
    return true;
  }

  cudaStream_t stream = cuda.stream();
  const int sem_rows = static_cast<int>(cfg_.sem_end - cfg_.sem_start + 2);
  const auto tb0 = std::chrono::steady_clock::now();
  const bool can_capture = (emitted_frames_.size() >= 2);

  if (cfg_active_) {
    std::array<std::uint32_t, 22> pair_frames{};
    std::memcpy(pair_frames.data(), cur.data(), 11 * sizeof(std::uint32_t));
    std::memcpy(pair_frames.data() + 11, cur.data(), 11 * sizeof(std::uint32_t));
    const int pair_pos[2] = {next_pos_, unc_next_pos_};
    cudaMemcpyAsync(dec_frame_dev_, pair_frames.data(), 22 * sizeof(std::uint32_t),
                    cudaMemcpyHostToDevice, stream);
    cudaMemcpyAsync(dec_pos_dev_, pair_pos, 2 * sizeof(int), cudaMemcpyHostToDevice, stream);

    auto run_cfg_body = [&]() {
      kernels::drama3::launch_embed_backbone_bf16(
          dec_frame_dev_, embed_tokens_, cb_embed_, dec_x_dev_, 2, cfg_.hidden, 11,
          cfg_.tower_vocab, cfg_.sem_start, cfg_.sem_end, cfg_.tower_vq_bb_cb, stream);
      run_backbone_cfg_pair(dec_x_dev_, dec_bb_scratch_, stream);
      kernels::drama3::launch_zero_rmsnorm_bf16(dec_x_dev_, nullptr, final_norm_, dec_hidden_out_,
                                                nullptr, 2, cfg_.hidden, cfg_.rms_eps, stream);
      launch_lin_rows(dec_sem_logits_dev_, dec_hidden_out_, sem_head_, 2, sem_head_padded_rows_,
                      cfg_.hidden, stream);
    };

    if (bb_cfg_decode_graph_.captured()) {
      (void)bb_cfg_decode_graph_.launch(stream);
    } else if (can_capture) {
      if (bb_cfg_decode_graph_.begin_capture(stream)) {
        run_cfg_body();
        cfg_graph_captured_ = bb_cfg_decode_graph_.end_capture(stream);
        if (cfg_graph_captured_) {
          (void)bb_cfg_decode_graph_.launch(stream);
        } else {
          run_cfg_body();
        }
      } else {
        run_cfg_body();
      }
    } else {
      run_cfg_body();
    }
    cudaMemcpyAsync(pinned_sem_logits_, dec_sem_logits_dev_,
                    static_cast<std::size_t>(sem_head_padded_rows_ + sem_rows) * 2,
                    cudaMemcpyDeviceToHost, stream);
  } else {
    cudaMemcpyAsync(dec_frame_dev_, cur.data(), 11 * 4, cudaMemcpyHostToDevice, stream);
    cudaMemcpyAsync(dec_pos_dev_, &next_pos_, sizeof(int), cudaMemcpyHostToDevice, stream);

    auto run_bb_body = [&]() {
      kernels::drama3::launch_embed_backbone_bf16(
          dec_frame_dev_, embed_tokens_, cb_embed_, dec_x_dev_, 1, cfg_.hidden, 11,
          cfg_.tower_vocab, cfg_.sem_start, cfg_.sem_end, cfg_.tower_vq_bb_cb, stream);
      run_backbone_layers(1, 0, dec_pos_dev_, dec_x_dev_, dec_bb_scratch_, gdn_h_state_,
                          gdn_conv_state_, fa_block_tables_dev_, stream);
      kernels::drama3::launch_zero_rmsnorm_bf16(dec_x_dev_, nullptr, final_norm_, dec_hidden_out_,
                                                nullptr, 1, cfg_.hidden, cfg_.rms_eps, stream);
      launch_lin_rows(dec_sem_logits_dev_, dec_hidden_out_, sem_head_, 1, sem_head_padded_rows_,
                      cfg_.hidden, stream);
    };

    if (bb_decode_graph_.captured()) {
      (void)bb_decode_graph_.launch(stream);
    } else if (can_capture) {
      if (bb_decode_graph_.begin_capture(stream)) {
        run_bb_body();
        graph_captured_ = bb_decode_graph_.end_capture(stream);
        if (graph_captured_) {
          (void)bb_decode_graph_.launch(stream);
        } else {
          run_bb_body();
        }
      } else {
        run_bb_body();
      }
    } else {
      run_bb_body();
    }
    cudaMemcpyAsync(pinned_sem_logits_, dec_sem_logits_dev_, static_cast<std::size_t>(sem_rows) * 2,
                    cudaMemcpyDeviceToHost, stream);
  }
  cudaStreamSynchronize(stream);
  const double bb_ms =
      std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - tb0).count();

  const auto tt0 = std::chrono::steady_clock::now();
  if (!sample_sem_and_run_tower(can_capture, pending_frame_, stream)) {
    if (err_out) *err_out = "tower decode_frame failed";
    return false;
  }
  const double tw_ms =
      std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - tt0).count();

  ++next_pos_;
  if (cfg_active_) ++unc_next_pos_;
  has_pending_frame_ = true;
  if (emitted_frames_.size() > 2) {
    sum_bb_ms_ += bb_ms;
    sum_tw_ms_ += tw_ms;
    ++timed_frames_;
  }
  if (bb_ms_out) *bb_ms_out = bb_ms;
  if (tw_ms_out) *tw_ms_out = tw_ms;
  return true;
#endif
}

bool Drama3ModelSlot::decode_dac_chunk(const std::vector<std::array<std::uint32_t, 10>>& new_frames,
                                       const CudaContext& cuda, std::vector<float>& pcm_44k_out,
                                       double* dac_ms_out, std::string* err_out) {
#if !GLITTER_HAS_CUDA
  (void)new_frames; (void)cuda; (void)pcm_44k_out; (void)dac_ms_out;
  if (err_out) *err_out = "Fish DAC requires CUDA+TRT";
  return false;
#else
  if (!dac_trt_.valid()) {
    if (err_out) *err_out = "Fish DAC TRT plan not loaded";
    return false;
  }
  const int ctx_len = std::min<int>(static_cast<int>(dac_history_.size()), kDacContextFrames);
  if (new_frames.empty() || static_cast<int>(ctx_len + new_frames.size()) > kDacWindowFrames) {
    if (err_out) *err_out = "DAC chunk exceeds 32-frame window";
    return false;
  }
  const auto t0 = std::chrono::steady_clock::now();
  const std::size_t ctx_start = dac_history_.size() - static_cast<std::size_t>(ctx_len);

  std::vector<std::int32_t> packed(10 * kDacWindowFrames, 0);
  for (int i = 0; i < ctx_len; ++i) {
    for (int cb = 0; cb < 10; ++cb) {
      packed[cb * kDacWindowFrames + i] =
          static_cast<std::int32_t>(dac_history_[ctx_start + i][cb]);
    }
  }
  for (std::size_t i = 0; i < new_frames.size(); ++i) {
    const int col = ctx_len + static_cast<int>(i);
    for (int cb = 0; cb < 10; ++cb) {
      packed[cb * kDacWindowFrames + col] = static_cast<std::int32_t>(new_frames[i][cb]);
    }
  }
  cudaStream_t stream = cuda.stream();
  cudaMemcpyAsync(dac_codes_dev_, packed.data(), packed.size() * 4, cudaMemcpyHostToDevice, stream);
  if (!dac_trt_.enqueue(stream, err_out)) return false;

  std::vector<float> win_pcm(kDacWindowFrames * kDacHopSamples);
  cudaMemcpyAsync(win_pcm.data(), dac_pcm_dev_, win_pcm.size() * 4, cudaMemcpyDeviceToHost, stream);
  cudaStreamSynchronize(stream);

  const std::size_t start_s = static_cast<std::size_t>(ctx_len) * kDacHopSamples;
  const std::size_t take_s = new_frames.size() * kDacHopSamples;
  pcm_44k_out.assign(win_pcm.begin() + static_cast<std::ptrdiff_t>(start_s),
                     win_pcm.begin() + static_cast<std::ptrdiff_t>(start_s + take_s));

  dac_history_.insert(dac_history_.end(), new_frames.begin(), new_frames.end());
  if (static_cast<int>(dac_history_.size()) > kDacContextFrames) {
    dac_history_.erase(dac_history_.begin(),
                       dac_history_.begin() +
                           static_cast<std::ptrdiff_t>(dac_history_.size() - kDacContextFrames));
  }
  const double dt =
      std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
  sum_dac_ms_ += dt;
  if (dac_ms_out) *dac_ms_out = dt;
  return true;
#endif
}

bool Drama3ModelSlot::encode_dac(const float* pcm_44k, std::size_t samples, const CudaContext& cuda,
                                 std::array<std::vector<std::uint32_t>, 10>& codes_out,
                                 double* enc_ms_out, std::string* err_out) {
  if (!can_encode_audio()) {
    if (err_out) *err_out = "no audio encoder: the voice pack carries no dac_enc_plan";
    return false;
  }
  const int frames = dac_encode_frames(samples);
  if (!pcm_44k || frames == 0) {
    if (err_out) {
      *err_out = samples == 0 ? "no audio to encode"
                              : "recording too long: the audio encoder takes at most " +
                                    std::to_string(static_cast<int>(kDacEncWindowSeconds)) + " seconds";
    }
    return false;
  }
#if !GLITTER_HAS_CUDA
  (void)cuda; (void)codes_out; (void)enc_ms_out;
  if (err_out) *err_out = "Fish DAC requires CUDA+TRT";
  return false;
#else
  const auto t0 = std::chrono::steady_clock::now();
  constexpr std::size_t kPcmBytes =
      static_cast<std::size_t>(kDacEncWindowFrames) * kDacHopSamples * sizeof(float);
  constexpr std::size_t kCodeBytes =
      static_cast<std::size_t>(10) * kDacEncWindowFrames * sizeof(std::int32_t);
  TrtPlanRunner enc;
  MemorySlab pcm_dev, codes_dev;
  {
    // Reading the plan takes a second or more: the stage keeps the GPU meanwhile.
    ScopedGpuIoSuspend io_guard(gpu_yield_);
    if (!enc.load(dac_enc_plan_path_, err_out)) return false;
  }
  std::vector<std::int64_t> dims;
  if (!enc.get_tensor_shape("codes", dims, err_out)) return false;
  if (dims != std::vector<std::int64_t>{1, 10, kDacEncWindowFrames}) {
    if (err_out) *err_out = "audio encoder plan is not the [1, 10, 640] window this engine expects";
    return false;
  }
  if (!pcm_dev.allocate(kPcmBytes, MemKind::Device) ||
      !codes_dev.allocate(kCodeBytes, MemKind::Device)) {
    if (err_out) *err_out = "failed to allocate Fish DAC encoder buffers";
    return false;
  }
  if (!enc.set_tensor("pcm_44k", pcm_dev.data(), err_out)) return false;
  if (!enc.set_tensor("codes", codes_dev.data(), err_out)) return false;

  cudaStream_t stream = cuda.stream();
  cudaMemsetAsync(pcm_dev.data(), 0, kPcmBytes, stream);  // silence to the right of the recording
  cudaMemcpyAsync(pcm_dev.data(), pcm_44k, samples * sizeof(float), cudaMemcpyHostToDevice,
                  stream);
  const bool ran = enc.enqueue(stream, err_out);
  std::vector<std::int32_t> win(static_cast<std::size_t>(10) * kDacEncWindowFrames);
  if (ran) cudaMemcpyAsync(win.data(), codes_dev.data(), kCodeBytes, cudaMemcpyDeviceToHost, stream);
  // The buffers are let go on return: nothing queued on the stream may still be using them.
  const bool settled = cudaStreamSynchronize(stream) == cudaSuccess;
  if (!ran) return false;
  if (!settled) {
    if (err_out) *err_out = "Fish DAC encoder run failed";
    return false;
  }
  for (int cb = 0; cb < 10; ++cb) {
    const auto* row = win.data() + static_cast<std::size_t>(cb) * kDacEncWindowFrames;
    codes_out[cb].assign(row, row + frames);
  }
  if (enc_ms_out) {
    *enc_ms_out =
        std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
  }
  return true;
#endif
}

bool Drama3ModelSlot::decode_all_dac(const std::vector<std::array<std::uint32_t, 11>>& frames,
                                     const CudaContext& cuda, std::vector<float>& pcm_44k_out,
                                     double* dac_ms_out, std::string* err_out) {
  dac_history_.clear();
  pcm_44k_out.clear();
  pcm_44k_out.reserve(frames.size() * kDacHopSamples);
  double tot = 0.0;
  for (std::size_t i = 0; i < frames.size(); i += kDacNewStride) {
    const std::size_t cnt = std::min<std::size_t>(kDacNewStride, frames.size() - i);
    std::vector<std::array<std::uint32_t, 10>> chunk(cnt);
    for (std::size_t j = 0; j < cnt; ++j) {
      for (int cb = 0; cb < 10; ++cb) chunk[j][cb] = frames[i + j][1 + cb];
    }
    std::vector<float> sub;
    double dt = 0.0;
    if (!decode_dac_chunk(chunk, cuda, sub, &dt, err_out)) return false;
    pcm_44k_out.insert(pcm_44k_out.end(), sub.begin(), sub.end());
    tot += dt;
  }
  if (dac_ms_out) *dac_ms_out = tot;
  return true;
}

QuantumWork Drama3ModelSlot::peek_work(std::int64_t now_us) const noexcept {
  QuantumWork w{};
  if (!active_ || buffered_audio_ms_ >= 340.0) return w;
  w.ready = true;
  w.priority = PriorityClass::HardRt;
  w.est_duration_us = 12'000;
  // Deadline = when our buffered audio runs dry (with 25 ms playback margin)
  w.deadline_us = now_us + static_cast<std::int64_t>(std::max(0.0, buffered_audio_ms_ - 25.0) * 1000.0);
  w.max_burst_quanta = (buffered_audio_ms_ < 180.0) ? 4 : 2;
  w.work_tag = 1;
  return w;
}

QuantumOutcome Drama3ModelSlot::execute_quantum(ExecContext& ctx, const QuantumWork& /*work*/) {
  QuantumOutcome out{};
  if (!ctx.cuda || !active_) {
    out.ok = false;
    return out;
  }
  const auto t0 = std::chrono::steady_clock::now();
  std::array<std::uint32_t, 11> frame{};
  double bb_ms = 0.0, tw_ms = 0.0;
  bool eof = false;
  std::string err;
  if (!step_frame(*ctx.cuda, stop_on_eos_, frame, &bb_ms, &tw_ms, &eof, &err)) {
    std::fprintf(stderr, "[glitter-drama3] step_frame error: %s\n", err.c_str());
    out.ok = false;
    return out;
  }
  if (!eof) {
    buffered_audio_ms_ += kDrama3FrameMs;
    std::array<std::uint32_t, 10> ac{};
    for (int cb = 0; cb < 10; ++cb) ac[cb] = frame[1 + cb];
    dac_pending_.push_back(ac);
    out.units_produced = 1;
  }
  // Decode causal Fish DAC chunk on the SAME CUDA stream: flush at 21 frames
  // (21*2048 = 43,008 >= 42,336 FlashHead chunk even on Segment 2+ with 0 lead-in!)
  // using 11 frames (511 ms) of causal left context (11 + 21 = 32 TRT window).
  const int target_stride = dac_history_.empty() ? kDacFirstStride : kDacNewStride;
  if (dac_trt_.valid() &&
      (static_cast<int>(dac_pending_.size()) >= target_stride || (!active_ && !dac_pending_.empty()))) {
    std::vector<float> pcm;
    if (decode_dac_chunk(dac_pending_, *ctx.cuda, pcm, nullptr, &err)) {
      pcm_44k_stream_.insert(pcm_44k_stream_.end(), pcm.begin(), pcm.end());
    }
    dac_pending_.clear();
  }
  const auto dt_us = std::chrono::duration_cast<std::chrono::microseconds>(
                         std::chrono::steady_clock::now() - t0)
                         .count();
  out.actual_duration_us = static_cast<std::uint32_t>(std::max<std::int64_t>(1, dt_us));
  out.ok = true;
  return out;
}

}  // namespace glitter
