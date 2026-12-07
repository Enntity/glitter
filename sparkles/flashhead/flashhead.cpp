#include "flashhead.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>

#include "kernels_flashhead.hpp"

namespace glitter {

namespace {

bool extract_num(std::string_view json, std::string_view key, double& out) {
  const std::string pat = "\"" + std::string(key) + "\":";
  const std::size_t pos = json.find(pat);
  if (pos == std::string_view::npos) return false;
  const char* p = json.data() + pos + pat.size();
  while (p < json.data() + json.size() && (*p == ' ' || *p == '\t')) ++p;
  char* end = nullptr;
  out = std::strtod(p, &end);
  return end != p;
}

inline std::size_t align256(std::size_t x) { return (x + 255u) & ~std::size_t{255u}; }

struct Bump {
  std::byte* cur{nullptr};
  std::byte* end{nullptr};
  template <typename T>
  T* take(std::size_t n) {
    const std::size_t bytes = align256(n * sizeof(T));
    if (cur + bytes > end) return nullptr;
    auto* p = reinterpret_cast<T*>(cur);
    cur += bytes;
    return p;
  }
};

#if GLITTER_HAS_CUDA
std::vector<std::uint16_t> sinusoidal_embedding_bf16(int dim, float pos_f) {
  const int half = dim / 2;
  const double pos = static_cast<double>(pos_f);
  std::vector<std::uint16_t> out(static_cast<std::size_t>(dim));
  for (int i = 0; i < half; ++i) {
    const double freq = std::pow(10000.0, -static_cast<double>(i) / static_cast<double>(half));
    const double ang = pos * freq;
    const float cv = static_cast<float>(std::cos(ang));
    const float sv = static_cast<float>(std::sin(ang));
    std::uint32_t cb = 0, sb = 0;
    std::memcpy(&cb, &cv, 4);
    std::memcpy(&sb, &sv, 4);
    out[i] = static_cast<std::uint16_t>((cb + 0x7FFFu + ((cb >> 16) & 1u)) >> 16);
    out[half + i] = static_cast<std::uint16_t>((sb + 0x7FFFu + ((sb >> 16) & 1u)) >> 16);
  }
  return out;
}
#endif

std::vector<std::uint16_t> extract_trailing_2_latents(const std::vector<std::uint16_t>& lat5) {
  std::vector<std::uint16_t> out(kMotionElems);
  for (int c = 0; c < kLtxLatentC; ++c) {
    std::memcpy(out.data() + static_cast<std::size_t>(c) * 2 * kLtxSpatial,
                lat5.data() + (static_cast<std::size_t>(c) * kLatentF + 3) * kLtxSpatial,
                static_cast<std::size_t>(2 * kLtxSpatial) * 2);
  }
  return out;
}

}  // namespace

FlashHeadModelSlot::FlashHeadModelSlot(ModelId id, std::string name)
    : id_(id), name_(std::move(name)) {}

bool FlashHeadModelSlot::load(const std::string& glit_path, const std::string& wav2vec_plan,
                              const std::string& vae_dec_plan, const std::string& vae_enc9_plan,
                              WeightArena& arena, const CudaContext& cuda, std::string* err_out) {
  GlitFile gf;
  if (!gf.open(glit_path, err_out)) return false;

  const std::string_view mj = gf.metadata_json();
  auto rd_i = [&](const char* k, int& dst) {
    double v = 0;
    if (extract_num(mj, k, v)) dst = static_cast<int>(std::llround(v));
  };
  double eps_d = 1e-6;
  if (extract_num(mj, "eps", eps_d)) cfg_.eps = static_cast<float>(eps_d);
  rd_i("dim", cfg_.dim);
  rd_i("ffn_dim", cfg_.ffn_dim);
  rd_i("freq_dim", cfg_.freq_dim);
  rd_i("in_dim", cfg_.in_dim);
  rd_i("out_dim", cfg_.out_dim);
  rd_i("num_heads", cfg_.num_heads);
  rd_i("num_layers", cfg_.num_layers);
  cfg_.is_nvfp4 = (mj.find("\"nvfp4\"") != std::string_view::npos);

#if GLITTER_HAS_CUDA
  if (cuda.ready() && !kernels::flashhead::init_blas()) {
    if (err_out) *err_out = "cuBLAS init failed for FlashHead";
    return false;
  }
#endif

  // Bulk-stream the entire 256B-aligned .glit payload into ONE contiguous WeightArena slab!
  const std::size_t arena_start = arena.used_bytes();
  std::byte* slab_base = arena.alloc(gf.payload_bytes());
  if (!slab_base) {
    if (err_out) *err_out = "WeightArena exhausted allocating FlashHead payload slab";
    return false;
  }
  if (!gf.load_payload_into(slab_base, cuda.ready(), err_out)) return false;

  auto upload = [&](const std::string& name, const TensorView** tv_out = nullptr) -> const void* {
    const TensorView* tv = gf.find(name);
    if (!tv) {
      if (err_out) *err_out = "FlashHead .glit missing tensor: " + name;
      return nullptr;
    }
    if (tv_out) *tv_out = tv;
    return slab_base + tv->rel_offset;
  };

  auto load_bf16_lin = [&](const std::string& pref, Bf16Lin& l) -> bool {
    const TensorView* tw = nullptr;
    l.w = upload(pref + ".w", &tw);
    l.b = upload(pref + ".b");
    if (!l.w || !l.b || !tw || tw->rank < 2) return false;
    l.n = static_cast<int>(tw->shape[0]);
    l.k = static_cast<int>(tw->shape[1]);
    return true;
  };

  auto load_dit_lin = [&](const std::string& pref, DitLin& l) -> bool {
    const TensorView* tw = nullptr;
    l.w = upload(pref + ".w", &tw);
    l.b = upload(pref + ".b");
    if (!l.w || !l.b || !tw || tw->rank < 2) return false;
    l.is_nvfp4 = (tw->dtype == DType::NVFP4_E2M1);
    l.s2 = tw->tensor_scale;
    l.n = static_cast<int>(tw->shape[0]);
    l.k = l.is_nvfp4 ? static_cast<int>(tw->shape[1] * 2) : static_cast<int>(tw->shape[1]);
    if (l.is_nvfp4) {
      const TensorView* ts = gf.find(pref + ".s");
      if (!ts) {
        if (err_out) *err_out = "FlashHead NVFP4 missing scales: " + pref + ".s";
        return false;
      }
#if GLITTER_HAS_CUDA
      if (cuda.ready()) {
        // Pre-swizzle static NVFP4 weight scales ONCE at load into SM121 128x4 LayoutSFB!
        // Compatible with both cuBLASLt (`VEC16_UE4M3`) and CUTLASS `Sm1xxBlkScaledConfig`.
        const std::size_t sfb_bytes = kernels::flashhead::nvfp4_swizzled_sf_bytes(l.n, l.k);
        std::byte* sfb_dst = arena.alloc(sfb_bytes);
        if (!sfb_dst) {
          if (err_out) *err_out = "WeightArena exhausted allocating NVFP4 SFB";
          return false;
        }
        const auto* src_scales_dev =
            reinterpret_cast<const std::uint8_t*>(slab_base + ts->rel_offset);
        kernels::flashhead::launch_swizzle_sf_nvfp4(
            src_scales_dev, reinterpret_cast<std::uint8_t*>(sfb_dst), l.n, l.k, cuda.stream());
        l.sfb = reinterpret_cast<const std::uint8_t*>(sfb_dst);
      }
#else
      l.sfb = reinterpret_cast<const std::uint8_t*>(slab_base + ts->rel_offset);
#endif
    }
    return true;
  };

  if (!load_bf16_lin("patch", patch_) || !load_bf16_lin("t0", t0_) || !load_bf16_lin("t2", t2_) ||
      !load_bf16_lin("tp", tp_) || !load_bf16_lin("ap1", ap1_) || !load_bf16_lin("ap1vf", ap1vf_) ||
      !load_bf16_lin("ap2", ap2_) || !load_bf16_lin("ap3", ap3_) ||
      !load_bf16_lin("head", head_proj_))
    return false;
  ap_norm_w_ = upload("ap_norm.w");
  ap_norm_b_ = upload("ap_norm.b");
  head_mod_ = upload("head.mod");
  if (!ap_norm_w_ || !ap_norm_b_ || !head_mod_) return false;

  blocks_.resize(static_cast<std::size_t>(cfg_.num_layers));
  for (int i = 0; i < cfg_.num_layers; ++i) {
    auto& b = blocks_[static_cast<std::size_t>(i)];
    const std::string p = "b" + std::to_string(i);
    b.mod = upload(p + ".mod");
    b.sqn = upload(p + ".sqn");
    b.skn = upload(p + ".skn");
    b.n3w = upload(p + ".n3w");
    b.n3b = upload(p + ".n3b");
    b.cqn = upload(p + ".cqn");
    b.ckn = upload(p + ".ckn");
    if (!b.mod || !b.sqn || !b.skn || !b.n3w || !b.n3b || !b.cqn || !b.ckn) return false;
    if (!load_dit_lin(p + ".sqkv", b.sqkv) || !load_dit_lin(p + ".so", b.so) ||
        !load_dit_lin(p + ".cq", b.cq) || !load_dit_lin(p + ".ck", b.ck) ||
        !load_dit_lin(p + ".cv", b.cv) || !load_dit_lin(p + ".co", b.co) ||
        !load_dit_lin(p + ".f0", b.f0) || !load_dit_lin(p + ".f2", b.f2))
      return false;
  }

  weight_bytes_ = arena.used_bytes() - arena_start;
#if GLITTER_HAS_CUDA
  if (cuda.ready()) cudaStreamSynchronize(cuda.stream());
#endif

  // Allocate single contiguous GPU workspace + TRT I/O slab (~180 MiB total)
  const std::size_t s = kDitSeqLen;
  const std::size_t d = static_cast<std::size_t>(cfg_.dim);
  const std::size_t ffn = static_cast<std::size_t>(cfg_.ffn_dim);
  const std::size_t cross_cache_elems = static_cast<std::size_t>(cfg_.num_layers) * kDitAudioCtxTotal * d;
  cutlass_ws_bytes_ = 32 * 1024 * 1024;  // 32 MiB CUTLASS activation + GEMM workspace

  const std::size_t total_work =
      align256(s * cfg_.in_dim * 2) + align256(s * d * 2) * 8 +
      align256(s * std::max(ffn, 3 * d) * 2) + align256(s * ffn * 2) +
      align256(s * cfg_.out_dim * 2) + align256(cfg_.freq_dim * 2) + align256(d * 2) * 2 +
      align256(6 * d * 2) + align256(kDitGridF * 512 * 2) * 2 +
      align256(kDitAudioCtxTotal * d * 2) + align256(s * cfg_.num_heads * s * 2) +
      align256(cross_cache_elems * 2) * 2 +
      align256(s * static_cast<std::size_t>(cfg_.dim / cfg_.num_heads) * 4) + cutlass_ws_bytes_ +
      // Pipeline & TRT I/O buffers
      align256(kWav2VecSamples * 4) + align256(50 * 12 * 768 * 2) +
      align256(5 * 12 * 768 * 2) + align256(4 * 12 * 12 * 768 * 2) +
      align256(kLatentElems * 2) * 5 + align256(kMotionElems * 2) * 2 +
      align256(3 * kChunkFrames * kVideoH * kVideoW * 2) + align256(kChunkFrames * 6 * 4) +
      align256(3 * 9 * kVideoH * kVideoW * 2) + align256(kRgbChunkBytes) + 16384;

  const MemKind mkind = cuda.ready() ? MemKind::Device : MemKind::HostAligned;
  if (!work_slab_.allocate(total_work, mkind)) {
    if (err_out) *err_out = "failed to allocate FlashHead GPU workspace";
    return false;
  }

  Bump ba{work_slab_.data(), work_slab_.data() + work_slab_.size_bytes()};
  patch_in_ = ba.take<std::uint16_t>(s * cfg_.in_dim);
  x_ = ba.take<std::uint16_t>(s * d);
  norm_x_ = ba.take<std::uint16_t>(s * d);
  gemm_tmp_ = ba.take<std::uint16_t>(s * std::max(ffn, 3 * d));
  q_buf_ = ba.take<std::uint16_t>(s * d);
  k_buf_ = ba.take<std::uint16_t>(s * d);
  v_buf_ = ba.take<std::uint16_t>(s * d);
  attn_out_ = ba.take<std::uint16_t>(s * d);
  ffn_mid_ = ba.take<std::uint16_t>(s * ffn);
  head_out_ = ba.take<std::uint16_t>(s * cfg_.out_dim);
  sin_t_ = ba.take<std::uint16_t>(cfg_.freq_dim);
  t_mid_ = ba.take<std::uint16_t>(d);
  t_emb_ = ba.take<std::uint16_t>(d);
  t_mod_ = ba.take<std::uint16_t>(6 * d);
  aud_h1_ = ba.take<std::uint16_t>(kDitGridF * 512);
  aud_h2_ = ba.take<std::uint16_t>(kDitGridF * 512);
  aud_ctx_ = ba.take<std::uint16_t>(kDitAudioCtxTotal * d);
  k_hsd_ = ba.take<std::uint16_t>(s * d);
  v_hds_ = ba.take<std::uint16_t>(s * d);
  attn_scores_ = ba.take<std::uint16_t>(s * cfg_.num_heads * s);
  cross_k_cache_ = ba.take<std::uint16_t>(cross_cache_elems);
  cross_v_cache_ = ba.take<std::uint16_t>(cross_cache_elems);
  rope_cs_ = ba.take<float>(s * static_cast<std::size_t>(cfg_.dim / cfg_.num_heads));
  cutlass_ws_ = ba.take<std::byte>(cutlass_ws_bytes_);

  w2v_in_f32_ = ba.take<float>(kWav2VecSamples);
  w2v_out_fp16_ = ba.take<std::uint16_t>(50 * 12 * 768);
  aud_first_bf16_ = ba.take<std::uint16_t>(5 * 12 * 768);
  aud_latter_bf16_ = ba.take<std::uint16_t>(4 * 12 * 12 * 768);
  noise_bf16_ = ba.take<std::uint16_t>(kLatentElems);
  next_eps_bf16_ = ba.take<std::uint16_t>(kLatentElems);
  ref_y_bf16_ = ba.take<std::uint16_t>(kLatentElems);
  motion_prefix_bf16_ = ba.take<std::uint16_t>(kMotionElems);
  flow_bf16_ = ba.take<std::uint16_t>(kLatentElems);
  vae_in_fp16_ = ba.take<std::uint16_t>(kLatentElems);
  vae_out_fp16_ = ba.take<std::uint16_t>(3 * kChunkFrames * kVideoH * kVideoW);
  lab_stats_f32_ = ba.take<float>(kChunkFrames * 6);
  vae_enc_in_fp16_ = ba.take<std::uint16_t>(3 * 9 * kVideoH * kVideoW);
  vae_enc_out_fp16_ = ba.take<std::uint16_t>(kMotionElems);
  rgb_u8_dev_ = ba.take<std::uint8_t>(kRgbChunkBytes);

  if (cuda.ready()) {
    if (!wav2vec_plan.empty()) {
      if (!wav2vec_trt_.load(wav2vec_plan, err_out)) return false;
      if (!wav2vec_trt_.set_tensor("audio_16k", w2v_in_f32_, err_out) ||
          !wav2vec_trt_.set_tensor("audio_emb", w2v_out_fp16_, err_out))
        return false;
    }
    if (!vae_dec_plan.empty()) {
      if (!vae_dec_trt_.load(vae_dec_plan, err_out)) return false;
      if (!vae_dec_trt_.set_tensor("latents", vae_in_fp16_, err_out) ||
          !vae_dec_trt_.set_tensor("rgb_24f", vae_out_fp16_, err_out))
        return false;
    }
    if (!vae_enc9_plan.empty()) {
      if (vae_enc9_trt_.load(vae_enc9_plan, nullptr)) {
        (void)vae_enc9_trt_.set_tensor("rgb_9f", vae_enc_in_fp16_);
        (void)vae_enc9_trt_.set_tensor("motion_latents", vae_enc_out_fp16_);
      }
    }
#if GLITTER_HAS_CUDA
    const int hd = cfg_.dim / cfg_.num_heads;
    kernels::flashhead::launch_precompute_rope3d_cs(rope_cs_, kDitGridF, kDitGridH, kDitGridW, hd,
                                                    cuda.stream());
    const char* env_cutlass = std::getenv("GLITTER_FH_USE_CUTLASS");
    const bool force_cutlass = (env_cutlass && env_cutlass[0] == '1');
    const char* env_ref_attn = std::getenv("GLITTER_FH_REF_ATTN");
    use_flash_attn_ = !(env_ref_attn && env_ref_attn[0] == '1');
    use_cublaslt_nvfp4_ = !force_cutlass && cfg_.is_nvfp4 &&
                          kernels::flashhead::nvfp4_cublaslt_available();
    if (use_cublaslt_nvfp4_) {
      const int shapes[5][3] = {
          {kDitSeqLen, 3 * cfg_.dim, cfg_.dim},
          {kDitSeqLen, cfg_.dim, cfg_.dim},
          {kDitSeqLen, cfg_.ffn_dim, cfg_.dim},
          {kDitSeqLen, cfg_.dim, cfg_.ffn_dim},
          {kDitAudioCtxTotal, cfg_.dim, cfg_.dim},
      };
      kernels::flashhead::nvfp4_cublaslt_prewarm(shapes, 5, cuda.stream());
    }
    cudaStreamSynchronize(cuda.stream());
#endif
  }
  return true;
}

#if GLITTER_HAS_CUDA
bool FlashHeadModelSlot::run_bf16_linear(const void* in, const Bf16Lin& l, void* dst, int m,
                                         int act_mode, cudaStream_t stream) {
  if (!kernels::flashhead::gemm_bf16_tn(in, l.w, gemm_tmp_, m, l.n, l.k, stream)) return false;
  kernels::flashhead::launch_epilogue_bf16(gemm_tmp_, l.b, nullptr, nullptr, dst, m, l.n, act_mode,
                                           0, 0, stream);
  return true;
}

bool FlashHeadModelSlot::run_dit_linear(const void* in, const DitLin& l, void* dst, int m,
                                        int act_mode, int resid_mode, const void* block_mod,
                                        int gate_slot, cudaStream_t stream) {
  bool ok = false;
  if (l.is_nvfp4) {
    if (use_cublaslt_nvfp4_) {
      ok = kernels::flashhead::nvfp4_cublaslt_gemm_tn(
          in, static_cast<const std::uint8_t*>(l.w), l.sfb, l.s2, gemm_tmp_, m, l.n, l.k,
          cutlass_ws_, cutlass_ws_bytes_, stream);
    }
    if (!ok) {
      ok = kernels::flashhead::nvfp4_cutlass_gemm_tn(
          in, static_cast<const std::uint8_t*>(l.w), l.sfb, l.s2, gemm_tmp_, m, l.n, l.k,
          cutlass_ws_, cutlass_ws_bytes_, stream);
    }
  } else {
    ok = kernels::flashhead::gemm_bf16_tn(in, l.w, gemm_tmp_, m, l.n, l.k, stream);
  }
  if (!ok) return false;
  kernels::flashhead::launch_epilogue_bf16(gemm_tmp_, l.b, block_mod, t_mod_, dst, m, l.n, act_mode,
                                           resid_mode, gate_slot, stream);
  return true;
}

bool FlashHeadModelSlot::precompute_cross_kv(cudaStream_t stream) {
  const std::size_t slot_bytes = static_cast<std::size_t>(kDitAudioCtxTotal) * cfg_.dim * 2;
  for (int bi = 0; bi < cfg_.num_layers; ++bi) {
    const auto& blk = blocks_[static_cast<std::size_t>(bi)];
    auto* k_dst = static_cast<std::byte*>(cross_k_cache_) + static_cast<std::size_t>(bi) * slot_bytes;
    auto* v_dst = static_cast<std::byte*>(cross_v_cache_) + static_cast<std::size_t>(bi) * slot_bytes;
    if (!run_dit_linear(aud_ctx_, blk.ck, k_dst, kDitAudioCtxTotal, 0, 0, nullptr, 0, stream) ||
        !run_dit_linear(aud_ctx_, blk.cv, v_dst, kDitAudioCtxTotal, 0, 0, nullptr, 0, stream))
      return false;
    kernels::flashhead::launch_rmsnorm_bf16(k_dst, blk.ckn, k_dst, kDitAudioCtxTotal, cfg_.dim,
                                            cfg_.eps, stream);
  }
  return true;
}

bool FlashHeadModelSlot::run_dit_step_body(cudaStream_t stream) {
  const int d = cfg_.dim;
  const int nh = cfg_.num_heads;
  const int hd = d / nh;
  const float eps = cfg_.eps;
  const float sm_scale = 1.0f / std::sqrt(static_cast<float>(hd));

  // 1. Timestep MLP -> t_emb [1, 1536], t_mod [6, 1536]
  if (!run_bf16_linear(sin_t_, t0_, t_mid_, 1, 3, stream)) return false;
  if (!run_bf16_linear(t_mid_, t2_, t_emb_, 1, 0, stream)) return false;
  kernels::flashhead::launch_epilogue_bf16(t_emb_, nullptr, nullptr, nullptr, t_mid_, 1, d, 3, 0, 0,
                                           stream);
  if (!run_bf16_linear(t_mid_, tp_, t_mod_, 1, 0, stream)) return false;

  // 2. Patchify concat([noise, ref_y]) -> [1280, 256] -> x [1280, 1536]
  kernels::flashhead::launch_patchify_cat_bf16(noise_bf16_, ref_y_bf16_, patch_in_, cfg_.out_dim,
                                               kDitSeqLen, stream);
  if (!run_bf16_linear(patch_in_, patch_, x_, kDitSeqLen, 0, stream)) return false;

  // Scratch pointers inside cutlass_ws_ for fused pre-quantized NVFP4 activations
  auto* act_fp4_ws = static_cast<std::uint8_t*>(cutlass_ws_);
  const std::size_t act_d_bytes = align256(static_cast<std::size_t>(kDitSeqLen) * (d >> 1));
  auto* act_sf_d_ws = act_fp4_ws + act_d_bytes;
  const std::size_t act_ffn_bytes = align256(static_cast<std::size_t>(kDitSeqLen) * (cfg_.ffn_dim >> 1));
  auto* act_sf_ffn_ws = act_fp4_ws + act_ffn_bytes;

  // 3. 30 DiTAudioBlocks (Fused Norms->NVFP4 + cuBLASLt NVFP4 + Tensor-Core FlashAttn-2!)
  const std::size_t slot_bytes = static_cast<std::size_t>(kDitAudioCtxTotal) * d * 2;
  for (int bi = 0; bi < cfg_.num_layers; ++bi) {
    const auto& blk = blocks_[static_cast<std::size_t>(bi)];
    // Self-Attn adaLN + Fused QKV
    bool qkv_ok = false;
    if (use_cublaslt_nvfp4_ && blk.sqkv.is_nvfp4) {
      kernels::flashhead::launch_layernorm_adaln_quant_fp4_bf16(
          x_, blk.mod, t_mod_, act_fp4_ws, act_sf_d_ws, kDitSeqLen, d, 0, 1, 0, eps, stream);
      qkv_ok = kernels::flashhead::nvfp4_cublaslt_gemm_prequant_tn(
          act_fp4_ws, act_sf_d_ws, static_cast<const std::uint8_t*>(blk.sqkv.w), blk.sqkv.sfb,
          blk.sqkv.s2, gemm_tmp_, kDitSeqLen, blk.sqkv.n, blk.sqkv.k, stream);
    } else {
      kernels::flashhead::launch_layernorm_adaln_bf16(x_, blk.mod, t_mod_, norm_x_, kDitSeqLen, d,
                                                      0, 1, 0, eps, stream);
      qkv_ok = blk.sqkv.is_nvfp4
                   ? kernels::flashhead::nvfp4_cutlass_gemm_tn(
                         norm_x_, static_cast<const std::uint8_t*>(blk.sqkv.w), blk.sqkv.sfb,
                         blk.sqkv.s2, gemm_tmp_, kDitSeqLen, blk.sqkv.n, blk.sqkv.k, cutlass_ws_,
                         cutlass_ws_bytes_, stream)
                   : kernels::flashhead::gemm_bf16_tn(norm_x_, blk.sqkv.w, gemm_tmp_, kDitSeqLen,
                                                      blk.sqkv.n, blk.sqkv.k, stream);
    }
    if (!qkv_ok) return false;

    if (use_flash_attn_ && hd == 128 && (d & 7) == 0) {
      kernels::flashhead::launch_qkv_split_rmsnorm_rope3d_bf16(
          gemm_tmp_, blk.sqkv.b, blk.sqn, blk.skn, rope_cs_, q_buf_, k_buf_, v_buf_, kDitSeqLen, d,
          nh, hd, eps, stream);
      kernels::flashhead::launch_flash_attn_d128_bf16(q_buf_, k_buf_, v_buf_, attn_out_, 1,
                                                      kDitSeqLen, kDitSeqLen, nh, stream);
    } else {
      kernels::flashhead::launch_split_qkv_bias_bf16(gemm_tmp_, blk.sqkv.b, q_buf_, k_buf_, v_buf_,
                                                     kDitSeqLen, d, stream);
      kernels::flashhead::launch_rmsnorm_bf16(q_buf_, blk.sqn, q_buf_, kDitSeqLen, d, eps, stream);
      kernels::flashhead::launch_rmsnorm_bf16(k_buf_, blk.skn, k_buf_, kDitSeqLen, d, eps, stream);
      kernels::flashhead::launch_rope3d_apply_bf16(q_buf_, kDitGridF, kDitGridH, kDitGridW, nh, hd,
                                                   stream);
      kernels::flashhead::launch_rope3d_apply_bf16(k_buf_, kDitGridF, kDitGridH, kDitGridW, nh, hd,
                                                   stream);
      kernels::flashhead::launch_transpose_kv_bf16(k_buf_, v_buf_, k_hsd_, v_hds_, kDitSeqLen, nh,
                                                   hd, stream);
      if (!kernels::flashhead::grouped_gemm_bf16_tn(q_buf_, k_hsd_, attn_scores_, kDitSeqLen, nh,
                                                    kDitSeqLen, hd, nh * hd, nh * kDitSeqLen,
                                                    stream))
        return false;
      kernels::flashhead::launch_softmax_scale_bf16(attn_scores_, kDitSeqLen * nh, kDitSeqLen,
                                                    sm_scale, stream);
      if (!kernels::flashhead::grouped_gemm_bf16_tn(attn_scores_, v_hds_, attn_out_, kDitSeqLen, nh,
                                                    hd, kDitSeqLen, nh * kDitSeqLen, nh * hd,
                                                    stream))
        return false;
    }
    if (!run_dit_linear(attn_out_, blk.so, x_, kDitSeqLen, 0, 2, blk.mod, 2, stream)) return false;

    // Cross-Attn (per-frame B=5, Sq=256, Skv=32, cached K/V)
    if (use_cublaslt_nvfp4_ && blk.cq.is_nvfp4 && (d & 7) == 0) {
      kernels::flashhead::launch_layernorm_affine_quant_fp4_bf16(
          x_, blk.n3w, blk.n3b, act_fp4_ws, act_sf_d_ws, kDitSeqLen, d, eps, stream);
      if (!kernels::flashhead::nvfp4_cublaslt_gemm_prequant_tn(
              act_fp4_ws, act_sf_d_ws, static_cast<const std::uint8_t*>(blk.cq.w), blk.cq.sfb,
              blk.cq.s2, gemm_tmp_, kDitSeqLen, blk.cq.n, blk.cq.k, stream))
        return false;
      kernels::flashhead::launch_bias_rmsnorm_bf16(gemm_tmp_, blk.cq.b, blk.cqn, q_buf_, kDitSeqLen,
                                                   d, eps, stream);
    } else {
      kernels::flashhead::launch_layernorm_affine_bf16(x_, blk.n3w, blk.n3b, norm_x_, kDitSeqLen, d,
                                                       eps, stream);
      if (!run_dit_linear(norm_x_, blk.cq, q_buf_, kDitSeqLen, 0, 0, nullptr, 0, stream))
        return false;
      kernels::flashhead::launch_rmsnorm_bf16(q_buf_, blk.cqn, q_buf_, kDitSeqLen, d, eps, stream);
    }
    const void* ck = static_cast<const std::byte*>(cross_k_cache_) + static_cast<std::size_t>(bi) * slot_bytes;
    const void* cv = static_cast<const std::byte*>(cross_v_cache_) + static_cast<std::size_t>(bi) * slot_bytes;
    if (use_flash_attn_ && hd == 128) {
      kernels::flashhead::launch_flash_attn_d128_bf16(q_buf_, ck, cv, attn_out_, kDitGridF,
                                                      kDitGridH * kDitGridW, kDitAudioCtxPerFrame,
                                                      nh, stream);
    } else {
      kernels::flashhead::launch_sdpa_d128_bf16(q_buf_, ck, cv, attn_out_, kDitGridF,
                                                kDitGridH * kDitGridW, kDitAudioCtxPerFrame, nh,
                                                stream);
    }
    if (!run_dit_linear(attn_out_, blk.co, x_, kDitSeqLen, 0, 1, nullptr, 0, stream)) return false;

    // FFN adaLN -> GELU(tanh) -> gated residual (zero ffn_mid_ DRAM on NVFP4 path!)
    if (use_cublaslt_nvfp4_ && blk.f0.is_nvfp4 && blk.f2.is_nvfp4) {
      kernels::flashhead::launch_layernorm_adaln_quant_fp4_bf16(
          x_, blk.mod, t_mod_, act_fp4_ws, act_sf_d_ws, kDitSeqLen, d, 3, 4, 0, eps, stream);
      if (!kernels::flashhead::nvfp4_cublaslt_gemm_prequant_tn(
              act_fp4_ws, act_sf_d_ws, static_cast<const std::uint8_t*>(blk.f0.w), blk.f0.sfb,
              blk.f0.s2, gemm_tmp_, kDitSeqLen, blk.f0.n, blk.f0.k, stream))
        return false;
      kernels::flashhead::launch_bias_gelu_quant_fp4_bf16(
          gemm_tmp_, blk.f0.b, act_fp4_ws, act_sf_ffn_ws, kDitSeqLen, blk.f0.n, stream);
      if (!kernels::flashhead::nvfp4_cublaslt_gemm_prequant_tn(
              act_fp4_ws, act_sf_ffn_ws, static_cast<const std::uint8_t*>(blk.f2.w), blk.f2.sfb,
              blk.f2.s2, gemm_tmp_, kDitSeqLen, blk.f2.n, blk.f2.k, stream))
        return false;
      kernels::flashhead::launch_epilogue_bf16(gemm_tmp_, blk.f2.b, blk.mod, t_mod_, x_, kDitSeqLen,
                                               blk.f2.n, 0, 2, 5, stream);
    } else {
      kernels::flashhead::launch_layernorm_adaln_bf16(x_, blk.mod, t_mod_, norm_x_, kDitSeqLen, d,
                                                      3, 4, 0, eps, stream);
      if (!run_dit_linear(norm_x_, blk.f0, ffn_mid_, kDitSeqLen, 1, 0, nullptr, 0, stream))
        return false;
      if (!run_dit_linear(ffn_mid_, blk.f2, x_, kDitSeqLen, 0, 2, blk.mod, 5, stream)) return false;
    }
  }

  // 4. Head adaLN -> head_proj -> unpatchify
  kernels::flashhead::launch_layernorm_adaln_bf16(x_, head_mod_, t_emb_, norm_x_, kDitSeqLen, d, 0,
                                                  1, 1, eps, stream);
  if (!run_bf16_linear(norm_x_, head_proj_, head_out_, kDitSeqLen, 0, stream)) return false;
  kernels::flashhead::launch_unpatchify_bf16(head_out_, flow_bf16_, cfg_.out_dim, kDitSeqLen,
                                             stream);
  return true;
}

bool FlashHeadModelSlot::decode_gpu_latent_rgb(const void* lat_bf16, const float* color_lab_opt,
                                               std::vector<std::uint8_t>& rgb_out,
                                               cudaStream_t stream, void* tail9_fp16_opt) {
  if (!vae_dec_trt_.valid()) return false;
  kernels::flashhead::launch_bf16_to_fp16(lat_bf16, vae_in_fp16_, kLatentElems, stream);
  if (!vae_dec_trt_.enqueue(stream)) return false;
  const int hw = kVideoH * kVideoW;
  if (color_lab_opt != nullptr) {
    kernels::flashhead::launch_lab_stats_fp16(vae_out_fp16_, lab_stats_f32_, kChunkFrames, hw,
                                              stream);
    kernels::flashhead::launch_lab_match_to_rgb_and_tail9_fp16(
        vae_out_fp16_, lab_stats_f32_, color_lab_opt, 1.0f, rgb_u8_dev_, tail9_fp16_opt,
        kChunkFrames, hw, stream);
  } else {
    kernels::flashhead::launch_fp16_nchw_to_rgb_u8(vae_out_fp16_, rgb_u8_dev_, kChunkFrames, hw,
                                                   stream);
    if (tail9_fp16_opt != nullptr) {
      kernels::flashhead::launch_slice_tail9_fp16(vae_out_fp16_, tail9_fp16_opt, kChunkFrames, hw,
                                                  stream);
    }
  }
  rgb_out.resize(kRgbChunkBytes);
  cudaMemcpyAsync(rgb_out.data(), rgb_u8_dev_, kRgbChunkBytes, cudaMemcpyDeviceToHost, stream);
  cudaStreamSynchronize(stream);
  return true;
}
#endif

bool FlashHeadModelSlot::decode_wander_chunk_rgb(const std::vector<std::uint16_t>& latents_bf16,
                                                 const CudaContext& cuda,
                                                 std::vector<std::uint8_t>& rgb_out,
                                                 double* vae_ms_out, std::string* err_out) {
#if !GLITTER_HAS_CUDA
  (void)latents_bf16; (void)cuda; (void)rgb_out; (void)vae_ms_out;
  if (err_out) *err_out = "FlashHead requires CUDA";
  return false;
#else
  if (static_cast<int>(latents_bf16.size()) != kLatentElems) {
    if (err_out) *err_out = "invalid wander latent length";
    return false;
  }
  const auto t0 = std::chrono::steady_clock::now();
  cudaStream_t stream = cuda.stream();
  cudaMemcpyAsync(noise_bf16_, latents_bf16.data(), kLatentElems * 2, cudaMemcpyHostToDevice,
                  stream);
  if (!decode_gpu_latent_rgb(noise_bf16_, nullptr, rgb_out, stream)) {
    if (err_out) *err_out = "LTX-VAE decode failed on wander chunk";
    return false;
  }
  if (vae_ms_out) {
    *vae_ms_out =
        std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
  }
  return true;
#endif
}

bool FlashHeadModelSlot::sync_motion_prefix_from_rgb9(const std::uint8_t* rgb_9f,
                                                      const CudaContext& cuda,
                                                      std::string* err_out) {
#if !GLITTER_HAS_CUDA
  (void)rgb_9f; (void)cuda;
  if (err_out) *err_out = "FlashHead requires CUDA";
  return false;
#else
  if (!rgb_9f || !vae_enc9_trt_.valid()) return false;
  cudaStream_t stream = cuda.stream();
  constexpr int kHw = kVideoH * kVideoW;
  constexpr std::size_t kBytes9 = static_cast<std::size_t>(9) * kHw * 3;
  cudaMemcpyAsync(rgb_u8_dev_, rgb_9f, kBytes9, cudaMemcpyHostToDevice, stream);
  kernels::flashhead::launch_rgb_u8_thwc_to_fp16_cthw(rgb_u8_dev_, vae_enc_in_fp16_, 9, kHw,
                                                      stream);
  if (!vae_enc9_trt_.enqueue(stream, err_out)) return false;
  kernels::flashhead::launch_fp16_to_bf16(vae_enc_out_fp16_, motion_prefix_bf16_, kMotionElems,
                                          stream);
  cur_motion_prefix_.resize(kMotionElems);
  cudaMemcpyAsync(cur_motion_prefix_.data(), motion_prefix_bf16_, kMotionElems * 2,
                  cudaMemcpyDeviceToHost, stream);
  cudaStreamSynchronize(stream);
  deferred_enc9_pending_ = false;
  return true;
#endif
}

bool FlashHeadModelSlot::encode_still_anchor_rgb512(const std::uint8_t* rgb_512,
                                                    const CudaContext& cuda,
                                                    std::vector<std::uint16_t>& anchor_bf16_out,
                                                    double* ms_out,
                                                    std::string* err_out) {
#if !GLITTER_HAS_CUDA
  (void)rgb_512; (void)cuda; (void)anchor_bf16_out; (void)ms_out;
  if (err_out) *err_out = "FlashHead encode_still_anchor requires CUDA";
  return false;
#else
  if (!rgb_512 || !vae_enc9_trt_.valid()) {
    if (err_out) *err_out = "FlashHead ltx_vae_enc9 TRT engine not loaded";
    return false;
  }
  const auto t0 = std::chrono::steady_clock::now();
  constexpr std::size_t kHw = static_cast<std::size_t>(kVideoH) * kVideoW;
  constexpr std::size_t kFrameBytes = kHw * 3;
  std::vector<std::uint8_t> rgb_9f(9 * kFrameBytes);
  for (int i = 0; i < 9; ++i) {
    std::memcpy(rgb_9f.data() + static_cast<std::size_t>(i) * kFrameBytes, rgb_512, kFrameBytes);
  }
  cudaStream_t stream = cuda.stream();
  cudaMemcpyAsync(rgb_u8_dev_, rgb_9f.data(), rgb_9f.size(), cudaMemcpyHostToDevice, stream);
  kernels::flashhead::launch_rgb_u8_thwc_to_fp16_cthw(rgb_u8_dev_, vae_enc_in_fp16_, 9,
                                                      static_cast<int>(kHw), stream);
  if (!vae_enc9_trt_.enqueue(stream, err_out)) return false;
  kernels::flashhead::launch_fp16_to_bf16(vae_enc_out_fp16_, motion_prefix_bf16_, kMotionElems,
                                          stream);
  std::vector<std::uint16_t> lat2(kMotionElems);
  cudaMemcpyAsync(lat2.data(), motion_prefix_bf16_, kMotionElems * 2, cudaMemcpyDeviceToHost,
                  stream);
  cudaStreamSynchronize(stream);

  // Expand causal `[16, 2, 64, 64]` (t0=frame0, t1=frames1..8) -> `[16, 5, 64, 64]` (`[t0, t1, t1, t1, t1]`).
  anchor_bf16_out.resize(kLatentElems);
  for (int c = 0; c < kLtxLatentC; ++c) {
    const std::uint16_t* src0 = lat2.data() + (static_cast<std::size_t>(c) * 2 + 0) * kLtxSpatial;
    const std::uint16_t* src1 = lat2.data() + (static_cast<std::size_t>(c) * 2 + 1) * kLtxSpatial;
    std::uint16_t* dst = anchor_bf16_out.data() + static_cast<std::size_t>(c) * 5 * kLtxSpatial;
    std::memcpy(dst + 0 * kLtxSpatial, src0, kLtxSpatial * 2);
    for (int t = 1; t < 5; ++t) {
      std::memcpy(dst + static_cast<std::size_t>(t) * kLtxSpatial, src1, kLtxSpatial * 2);
    }
  }
  if (ms_out) {
    *ms_out =
        std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
  }
  return true;
#endif
}

std::string FlashHeadModelSlot::desired_next_idle_anchor() const {
  if (!bank_ || !bank_->loaded()) return "neutral";
  if (!pending_gestures_.empty()) {
    const std::string cid = bank_->resolve_gesture_clip(pending_gestures_.front());
    if (!cid.empty()) return bank_->clip_anchor_mood(cid);
  }
  return bank_->base_idle_anchor_for_mood(mood_);
}

bool FlashHeadModelSlot::wants_base_idle_bridge() const noexcept {
  if (!bank_ || !bank_->loaded()) return false;
  // Never interrupt an active one-shot action gesture mid-flight!
  if (!active_idle_clip_id_.empty() && active_idle_is_oneshot_) return false;

  const std::string target_anchor = desired_next_idle_anchor();
  // Cross-anchor mood transition (e.g. warm/neutral -> angry, angry -> warm, or angry -> home for wave):
  // Always run ONE smooth FlashHead DiT transition chunk onto the new keyframe!
  if (target_anchor != current_surface_anchor_) {
    if (active_idle_clip_id_.empty()) return true;
    const auto* cm = bank_->clip_meta(active_idle_clip_id_);
    const bool is_base =
        cm && (cm->is_base_idle || cm->playback_style == "presence-tape" ||
               cm->id.find("presence") != std::string::npos);
    return is_base;
  }

  // Same-anchor early bridge (e.g. calm warm_presence -> pending gesture on neutral home):
  if (pending_gestures_.empty() && !mood_preempt_requested_) return false;
  if (active_idle_clip_id_.empty()) return false;
  const auto* cm = bank_->clip_meta(active_idle_clip_id_);
  const bool is_base =
      cm && (cm->is_base_idle || cm->playback_style == "presence-tape" ||
             cm->id.find("presence") != std::string::npos);
  if (!is_base) return false;
  const LatentClip* clip = bank_->clip(active_idle_clip_id_);
  const int nchunks = clip ? std::max(1, clip->chunk_count(bank_->chunked_bookends())) : 1;
  // If already on the final chunk (<=0.96s left), let it complete naturally onto exact home!
  // Only bridge via FlashHead DiT when >1 chunk remains.
  return idle_chunk_idx_ > 0 && idle_chunk_idx_ < (nchunks - 1);
}

bool FlashHeadModelSlot::begin_speech_chunk(const float* audio_2s_16k,
                                            const std::vector<std::uint16_t>& ref_anchor_bf16,
                                            const std::vector<std::uint16_t>& motion_prefix_bf16,
                                            const CudaContext& cuda, double* w2v_ms_out,
                                            double* proj_ms_out, std::string* err_out) {
#if !GLITTER_HAS_CUDA
  (void)audio_2s_16k; (void)ref_anchor_bf16; (void)motion_prefix_bf16; (void)cuda;
  (void)w2v_ms_out; (void)proj_ms_out;
  if (err_out) *err_out = "FlashHead requires CUDA";
  return false;
#else
  if (!wav2vec_trt_.valid()) {
    if (err_out) *err_out = "Wav2Vec2 TRT plan not loaded";
    return false;
  }
  cudaStream_t stream = cuda.stream();
  const auto tw0 = std::chrono::steady_clock::now();
  cudaMemcpyAsync(w2v_in_f32_, audio_2s_16k, kWav2VecSamples * 4, cudaMemcpyHostToDevice, stream);
  if (!wav2vec_trt_.enqueue(stream, err_out)) return false;
  // GPU-native window pack: ZERO D2H/CPU/H2D round-trip!
  kernels::flashhead::launch_pack_wav2vec_windows_bf16(w2v_out_fp16_, aud_first_bf16_,
                                                       aud_latter_bf16_, stream);
  cudaStreamSynchronize(stream);
  const double w2v_ms =
      std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - tw0).count();

  const auto tp0 = std::chrono::steady_clock::now();
  // AudioProj MLP + affine LayerNorm + 30-block cross K/V precompute
  if (!run_bf16_linear(aud_first_bf16_, ap1_, aud_h1_, 1, 2, stream) ||
      !run_bf16_linear(aud_latter_bf16_, ap1vf_, static_cast<std::uint16_t*>(aud_h1_) + 512,
                       kDitGridF - 1, 2, stream) ||
      !run_bf16_linear(aud_h1_, ap2_, aud_h2_, kDitGridF, 2, stream) ||
      !run_bf16_linear(aud_h2_, ap3_, aud_ctx_, kDitGridF, 0, stream)) {
    if (err_out) *err_out = "AudioProj BF16 GEMM failed";
    return false;
  }
  kernels::flashhead::launch_layernorm_affine_bf16(aud_ctx_, ap_norm_w_, ap_norm_b_, aud_ctx_,
                                                   kDitAudioCtxTotal, cfg_.dim, 1e-5f, stream);
  if (!precompute_cross_kv(stream)) {
    if (err_out) *err_out = "FlashHead cross K/V precompute failed";
    return false;
  }

  cudaMemcpyAsync(ref_y_bf16_, ref_anchor_bf16.data(), kLatentElems * 2, cudaMemcpyHostToDevice,
                  stream);
  if (deferred_enc9_pending_ && vae_enc9_trt_.valid()) {
    if (!vae_enc9_trt_.enqueue(stream, err_out)) return false;
    kernels::flashhead::launch_fp16_to_bf16(vae_enc_out_fp16_, motion_prefix_bf16_, kMotionElems,
                                            stream);
    deferred_enc9_pending_ = false;
  } else {
    cudaMemcpyAsync(motion_prefix_bf16_, motion_prefix_bf16.data(), kMotionElems * 2,
                    cudaMemcpyHostToDevice, stream);
  }
  // GPU-native Gaussian noise with pinned 2-frame motion prefix!
  rng_ += 0x9e3779b97f4a7c15ULL;
  kernels::flashhead::launch_gaussian_noise_bf16(noise_bf16_, motion_prefix_bf16_, rng_, kDitGridF,
                                                 kLtxSpatial, 2, kLatentElems, stream);
  cudaStreamSynchronize(stream);
  const double proj_ms =
      std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - tp0).count();
  if (w2v_ms_out) *w2v_ms_out = w2v_ms;
  if (proj_ms_out) *proj_ms_out = proj_ms;
  return true;
#endif
}

bool FlashHeadModelSlot::run_dit_step(int step_idx, const CudaContext& cuda, double* step_ms_out,
                                      std::string* err_out) {
#if !GLITTER_HAS_CUDA
  (void)step_idx; (void)cuda; (void)step_ms_out;
  if (err_out) *err_out = "FlashHead requires CUDA";
  return false;
#else
  if (step_idx < 0 || step_idx >= 4) {
    if (err_out) *err_out = "FlashHead step_idx out of range 0..3";
    return false;
  }
  cudaStream_t stream = cuda.stream();
  const auto t0 = std::chrono::steady_clock::now();
  const float t_cur = kModelLiteTimesteps[step_idx];
  const float t_next = kModelLiteTimesteps[step_idx + 1];

  const auto sin_v = sinusoidal_embedding_bf16(cfg_.freq_dim, t_cur);
  cudaMemcpyAsync(sin_t_, sin_v.data(), sin_v.size() * 2, cudaMemcpyHostToDevice, stream);

  if (dit_step_graph_.captured()) {
    if (!dit_step_graph_.launch(stream)) {
      if (err_out) *err_out = "FlashHead DiT CUDA graph launch failed";
      return false;
    }
  } else if (!graph_warmed_) {
    graph_warmed_ = true;
    if (!run_dit_step_body(stream)) {
      if (err_out) *err_out = "FlashHead DiT warmup step failed";
      return false;
    }
  } else {
    if (dit_step_graph_.begin_capture(stream)) {
      const bool ok = run_dit_step_body(stream);
      graph_captured_ = ok && dit_step_graph_.end_capture(stream);
      if (graph_captured_) {
        (void)dit_step_graph_.launch(stream);
      } else if (!ok) {
        if (err_out) *err_out = "FlashHead DiT step failed during graph capture";
        return false;
      } else {
        if (!run_dit_step_body(stream)) return false;
      }
    } else if (!run_dit_step_body(stream)) {
      return false;
    }
  }

  // GPU-native Gaussian noise + Euler step (zero CPU stalls!)
  if (t_next > 0.0f) {
    rng_ += 0xbf58476d1ce4e5b9ULL;
    kernels::flashhead::launch_gaussian_noise_bf16(next_eps_bf16_, nullptr, rng_, kDitGridF,
                                                   kLtxSpatial, 0, kLatentElems, stream);
  }
  kernels::flashhead::launch_euler_step_bf16(noise_bf16_, flow_bf16_, next_eps_bf16_,
                                             motion_prefix_bf16_, t_cur / 1000.0f, t_next / 1000.0f,
                                             kDitGridF, kLtxSpatial, 2, kLatentElems, stream);
  cudaStreamSynchronize(stream);
  if (step_ms_out) {
    *step_ms_out =
        std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
  }
  return true;
#endif
}

bool FlashHeadModelSlot::finish_speech_chunk_rgb(const float* color_lab_opt,
                                                 const CudaContext& cuda,
                                                 std::vector<std::uint8_t>& rgb_out,
                                                 std::vector<std::uint16_t>& next_motion_out,
                                                 double* vae_ms_out, std::string* err_out,
                                                 bool defer_enc9) {
#if !GLITTER_HAS_CUDA
  (void)color_lab_opt; (void)cuda; (void)rgb_out; (void)next_motion_out; (void)vae_ms_out;
  (void)defer_enc9;
  if (err_out) *err_out = "FlashHead requires CUDA";
  return false;
#else
  cudaStream_t stream = cuda.stream();
  const auto t0 = std::chrono::steady_clock::now();
  void* tail9_dst = vae_enc9_trt_.valid() ? vae_enc_in_fp16_ : nullptr;
  if (!decode_gpu_latent_rgb(noise_bf16_, color_lab_opt, rgb_out, stream, tail9_dst)) {
    if (err_out) *err_out = "LTX-VAE 24f decode failed";
    return false;
  }
  if (vae_enc9_trt_.valid()) {
    if (defer_enc9) {
      // Defer 9f TRT motion encode until the start of the NEXT speech/settle chunk so Chunk 0 RGB
      // hits WebRTC immediately (~25 ms lower TTFB!) with zero D2H/H2D round-trip!
      deferred_enc9_pending_ = true;
    } else {
      deferred_enc9_pending_ = false;
      next_motion_out.resize(kMotionElems);
      if (!vae_enc9_trt_.enqueue(stream, err_out)) return false;
      kernels::flashhead::launch_fp16_to_bf16(vae_enc_out_fp16_, motion_prefix_bf16_, kMotionElems,
                                              stream);
      cudaMemcpyAsync(next_motion_out.data(), motion_prefix_bf16_, kMotionElems * 2,
                      cudaMemcpyDeviceToHost, stream);
      cudaStreamSynchronize(stream);
    }
  } else {
    deferred_enc9_pending_ = false;
    next_motion_out.resize(kMotionElems);
    std::vector<std::uint16_t> lat5(kLatentElems);
    cudaMemcpyAsync(lat5.data(), noise_bf16_, kLatentElems * 2, cudaMemcpyDeviceToHost, stream);
    cudaStreamSynchronize(stream);
    next_motion_out = extract_trailing_2_latents(lat5);
  }
  if (vae_ms_out) {
    *vae_ms_out =
        std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
  }
  return true;
#endif
}

bool FlashHeadModelSlot::render_speech_chunk(const float* audio_2s_16k,
                                             const std::vector<std::uint16_t>& ref_anchor_bf16,
                                             const std::vector<std::uint16_t>& motion_prefix_bf16,
                                             const float* color_lab_opt, const CudaContext& cuda,
                                             std::vector<std::uint8_t>& rgb_out,
                                             std::vector<std::uint16_t>& next_motion_out,
                                             VideoChunkTimings* timings_out,
                                             std::string* err_out) {
  const auto t_all = std::chrono::steady_clock::now();
  VideoChunkTimings tm{};
  if (!begin_speech_chunk(audio_2s_16k, ref_anchor_bf16, motion_prefix_bf16, cuda, &tm.wav2vec_ms,
                          &tm.audio_proj_ms, err_out))
    return false;
  for (int s = 0; s < 4; ++s) {
    double dt = 0.0;
    if (!run_dit_step(s, cuda, &dt, err_out)) return false;
    tm.dit_4step_ms += dt;
  }
  if (!finish_speech_chunk_rgb(color_lab_opt, cuda, rgb_out, next_motion_out, &tm.vae_decode_ms,
                               err_out))
    return false;
  tm.total_ms =
      std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t_all).count();
  if (timings_out) *timings_out = tm;
  return true;
}

void FlashHeadModelSlot::attach_wander_bank(const WanderBank* bank, std::string mood) {
  bank_ = bank;
  mood_ = std::move(mood);
  active_idle_clip_id_.clear();
  active_idle_is_oneshot_ = false;
  mood_preempt_requested_ = false;
  current_surface_anchor_ = "neutral";
  settle_target_anchor_ = "neutral";
  last_gesture_clip_id_.clear();
  idle_chunk_idx_ = 0;
  cur_chunk_is_settle_ = false;
  pending_settle_chunks_ = 0;
  handoff_blend_frame_.clear();
  last_idle_frame_.clear();
  last_speech_frame_.clear();
  speech_blend_frame_.clear();
  cur_chunk_blend_from_prev_ = false;
  speech_active_ = false;
  speech_mood_changed_ = false;
#if GLITTER_HAS_CUDA
  deferred_enc9_pending_ = false;
#endif
  last_speech_mood_.clear();
  last_mood_family_.clear();
  base_cycles_remaining_ = 0;
  last_idle_was_accent_ = false;
  if (bank_ && bank_->loaded()) {
    current_surface_anchor_ = bank_->base_idle_anchor_for_mood(mood_);
    settle_target_anchor_ = current_surface_anchor_;
    cur_ref_anchor_ = bank_->pure_anchor(mood_);
    cur_motion_prefix_ = extract_trailing_2_latents(cur_ref_anchor_);
    has_color_lab_ = bank_->color_lab(mood_, cur_color_lab_);
  }
}

void FlashHeadModelSlot::queue_speech_chunk(std::vector<float> audio_2s_16k) {
  pending_speech_audio_.push_back(std::move(audio_2s_16k));
}

void FlashHeadModelSlot::request_settle_chunk() { ++pending_settle_chunks_; }

void FlashHeadModelSlot::request_idle_chunk() { ++pending_idle_chunks_; }

void FlashHeadModelSlot::enqueue_gesture(std::string gesture) {
  std::string g;
  g.reserve(gesture.size());
  for (unsigned char c : gesture) {
    if (std::isspace(c) || c == '_') {
      if (!g.empty() && g.back() != '-') g.push_back('-');
    } else {
      g.push_back(static_cast<char>(std::tolower(c)));
    }
  }
  while (!g.empty() && g.back() == '-') g.pop_back();
  if (g.empty() || g == "none") return;

  const std::string cid = (bank_ && bank_->loaded()) ? bank_->resolve_gesture_clip(g) : g;
  if (cid.empty()) return;
  // Never double-queue a gesture that is already playing, already pending, or played within 8s!
  if (!active_idle_clip_id_.empty() && active_idle_clip_id_ == cid) return;
  for (const auto& pg : pending_gestures_) {
    const std::string pcid = (bank_ && bank_->loaded()) ? bank_->resolve_gesture_clip(pg) : pg;
    if (pg == g || (!pcid.empty() && pcid == cid)) return;
  }
  const auto now = std::chrono::steady_clock::now();
  if (!last_gesture_clip_id_.empty() && last_gesture_clip_id_ == cid) {
    const double secs = std::chrono::duration<double>(now - last_gesture_at_).count();
    if (secs < 8.0) return;
  }
  last_gesture_clip_id_ = cid;
  last_gesture_at_ = now;
  if (pending_gestures_.size() >= 6) pending_gestures_.pop_front();
  pending_gestures_.push_back(std::move(g));
}

void FlashHeadModelSlot::refill_base_run(const std::vector<const WanderClipMeta*>& bases) {
  double rep = 8.0;
  bool found = false;
  for (const auto* b : bases) {
    double d = b->duration_secs > 0.5
                   ? b->duration_secs
                   : (b->num_frames_25fps > 0 ? std::max(b->num_frames_25fps / 25.0, 6.0) : 8.0);
    if (!found || d < rep) {
      rep = d;
      found = true;
    }
  }
  std::uint64_t x = pace_rng_ ? pace_rng_ : 0x9E3779B97F4A7C15ULL;
  x ^= x >> 12;
  x ^= x << 25;
  x ^= x >> 27;
  pace_rng_ = x;
  const double target_secs = 45.0 + static_cast<double>(x % 31);
  base_cycles_remaining_ = std::max(3, static_cast<int>(std::ceil(target_secs / std::max(1.0, rep))));
}

std::string FlashHeadModelSlot::select_next_idle_clip_id(bool& is_oneshot_out) {
  is_oneshot_out = false;
  if (!bank_ || !bank_->loaded()) return {};

  // 1. Honor explicit pending gestures first
  while (!pending_gestures_.empty()) {
    const std::string req = pending_gestures_.front();
    pending_gestures_.pop_front();
    const std::string cid = bank_->resolve_gesture_clip(req);
    if (!cid.empty() && bank_->clip(cid)) {
      const auto* cm = bank_->clip_meta(cid);
      is_oneshot_out = cm ? cm->one_shot : true;
      last_idle_was_accent_ = true;
      return cid;
    }
  }

  const auto allowed = bank_->allowed_idle_moods(mood_);
  std::string fam_key;
  for (const auto& m : allowed) {
    if (!fam_key.empty()) fam_key += ",";
    fam_key += m;
  }
  if (fam_key != last_mood_family_) {
    last_mood_family_ = fam_key;
    base_cycles_remaining_ = 0;
    last_idle_was_accent_ = false;
  }

  auto in_allowed = [&](const std::string& m) {
    return std::find(allowed.begin(), allowed.end(), m) != allowed.end();
  };

  const std::string primary = allowed.empty() ? mood_ : allowed[0];
  const std::string target_anchor = bank_->base_idle_anchor_for_mood(mood_);
  // Base idle clips hold the active mood keyframe (`warm_presence_*` on neutral home, or
  // `angry_a`/`frown_a`/`surprised_a`/`smile_a` on their own expression keyframes). Never mix
  // clips with different `anchor_mood`s without a FlashHead DiT transition chunk in between!
  std::vector<const WanderClipMeta*> primary_bases;
  std::vector<const WanderClipMeta*> bases;
  std::vector<const WanderClipMeta*> all_bases;
  std::vector<const WanderClipMeta*> accents;
  for (const auto& m : bank_->clip_metas()) {
    if (m.one_shot || !m.bookended || !bank_->clip(m.id)) continue;
    const std::string clip_anc = m.anchor_mood.empty() ? "neutral" : m.anchor_mood;
    const bool is_base = m.is_base_idle || m.playback_style == "presence-tape" ||
                         m.id.find("presence") != std::string::npos;
    if (is_base && clip_anc == "neutral") all_bases.push_back(&m);
    if (!in_allowed(m.mood)) continue;
    if (is_base) {
      if (m.mood == primary && clip_anc == target_anchor) primary_bases.push_back(&m);
      if (clip_anc == target_anchor) bases.push_back(&m);
    } else if (clip_anc == target_anchor) {
      accents.push_back(&m);
    }
  }
  if (!primary_bases.empty()) bases = std::move(primary_bases);
  if (bases.empty()) bases = all_bases;
  if (bases.empty() && accents.empty()) {
    std::string fallback_id;
    if (bank_->pick_idle_clip(mood_, idle_clip_cursor_++, &fallback_id)) return fallback_id;
    return {};
  }
  if (bases.empty()) bases = accents;
  if (base_cycles_remaining_ <= 0 && !bases.empty()) refill_base_run(bases);

  // Play an accent ONLY after the 45-75s base-presence run completes (never back-to-back)
  if (!accents.empty() && !last_idle_was_accent_ && base_cycles_remaining_ <= 0) {
    const WanderClipMeta* pick = accents[0];
    for (const auto* a : accents) {
      if (a->id != last_accent_id_) {
        pick = a;
        break;
      }
    }
    last_accent_id_ = pick->id;
    last_idle_was_accent_ = true;
    refill_base_run(bases);
    return pick->id;
  }

  // Calm base-presence selection (prefer primary mood -> presence-tape -> non-repeating)
  const WanderClipMeta* best = nullptr;
  int best_score = -1;
  for (const auto* b : bases) {
    int sc = 0;
    if (b->mood == primary) sc += 4;
    if (b->playback_style == "presence-tape" || b->id.find("presence") != std::string::npos) sc += 2;
    if (b->id != last_base_id_) sc += 1;
    if (sc > best_score) {
      best_score = sc;
      best = b;
    }
  }
  if (!best) best = bases[0];
  last_base_id_ = best->id;
  last_idle_was_accent_ = false;
  if (base_cycles_remaining_ > 0) --base_cycles_remaining_;
  return best->id;
}

QuantumWork FlashHeadModelSlot::peek_work(std::int64_t now_us) const noexcept {
  QuantumWork w{};
  if (!has_pending_work()) return w;
  w.ready = true;
  w.priority = PriorityClass::Interactive;
  w.max_burst_quanta = 1;  // Always re-check Drama 3 voice deadlines after every single step!
  const std::int64_t frame_slack_us =
      static_cast<std::int64_t>(buffered_video_frames_) * 40'000;  // 40 ms/frame @ 25 fps
  w.deadline_us = now_us + frame_slack_us;

  if (stage_ == Stage::SpeechDit) {
    w.est_duration_us = cfg_.is_nvfp4 ? 32'000 : 95'000;
    w.work_tag = 2;  // 1 of 4 DiT steps
  } else if (stage_ == Stage::SpeechVae) {
    w.est_duration_us = 115'000;  // LTX-VAE 24f dec + fused CIE Lab (enc9 deferred off Chunk 0)
    w.work_tag = 3;
  } else if (!pending_speech_audio_.empty() || pending_settle_chunks_ > 0) {
    w.est_duration_us = 16'000;   // Wav2Vec2 + AudioProj + cross K/V
    w.work_tag = 1;
  } else {
    w.est_duration_us = 115'000;  // Idle Kling Wander Bank VAE decode
    w.work_tag = 4;
  }
  return w;
}

QuantumOutcome FlashHeadModelSlot::execute_quantum(ExecContext& ctx, const QuantumWork& work) {
  QuantumOutcome out{};
  if (!ctx.cuda) {
    out.ok = false;
    return out;
  }
  const auto t0 = std::chrono::steady_clock::now();
  std::string err;
  bool ok = true;

  if (work.work_tag == 1 && (!pending_speech_audio_.empty() || pending_settle_chunks_ > 0)) {
    std::vector<float> audio;
    cur_chunk_is_settle_ = false;
    cur_chunk_blend_from_prev_ = false;
    speech_blend_frame_.clear();
    cur_speech_clip_label_ = "speech_live";
    std::vector<std::uint16_t> anchor = cur_ref_anchor_;
    float lab_override[6]{};
    bool use_lab_override = false;

    if (!pending_speech_audio_.empty()) {
      audio = std::move(pending_speech_audio_.front());
      pending_speech_audio_.pop_front();

      // Always feed the canonical facial-expression mood keyframe (`anchor = cur_ref_anchor_`)
      // into FlashHead DiT while preserving the TRUE causal `[1f, 8f]` `cur_motion_prefix_`
      // from the exact last 9 displayed frames — 100% pure diffusion transition with ZERO
      // teleport, ZERO 2D pixel alpha-blend ghosting, and ZERO face-cutout gesture compositing!
      // All action gestures stay queued in `pending_gestures_` and play cleanly as pure,
      // full-frame Wan-3.0 diffusion clips outside speech.
      speech_mood_changed_ = false;
      last_speech_mood_ = mood_;
    } else {
      // Live settle / mood-keyframe transition chunk:
      // Smoothly diffuse via FlashHead DiT onto `desired_next_idle_anchor()`:
      // - If an action gesture is queued, converge to `"neutral"` (`home_512`) so the full-frame
      //   gesture clip begins pixel-exact on `home_512` with zero jump!
      // - Otherwise converge to the active mood's keyframe (`"angry"`, `"frown"`, `"surprised"`,
      //   `"smile"`, or `"neutral"`) so expressive moods hold cleanly with zero smile-flash!
      --pending_settle_chunks_;
      cur_chunk_is_settle_ = true;
      settle_target_anchor_ = desired_next_idle_anchor();
      cur_speech_clip_label_ = "live_settle_" + settle_target_anchor_;
      audio.assign(kWav2VecSamples, 0.0f);
      if (bank_ && bank_->loaded()) {
        anchor = bank_->pure_anchor(settle_target_anchor_);
        use_lab_override = bank_->color_lab(settle_target_anchor_, lab_override);
      }
    }

    if (use_lab_override) {
      std::memcpy(cur_color_lab_, lab_override, sizeof(cur_color_lab_));
      has_color_lab_ = true;
    } else if (bank_ && bank_->loaded()) {
      has_color_lab_ = bank_->color_lab(mood_, cur_color_lab_);
    }

    cur_timings_ = VideoChunkTimings{};
    ok = begin_speech_chunk(audio.data(), anchor, cur_motion_prefix_, *ctx.cuda,
                            &cur_timings_.wav2vec_ms, &cur_timings_.audio_proj_ms, &err);
    if (ok) {
      stage_ = Stage::SpeechDit;
      dit_step_idx_ = 0;
    }
  } else if (work.work_tag == 2 && stage_ == Stage::SpeechDit) {
    double dt = 0.0;
    ok = run_dit_step(dit_step_idx_, *ctx.cuda, &dt, &err);
    if (ok) {
      cur_timings_.dit_4step_ms += dt;
      ++dit_step_idx_;
      if (dit_step_idx_ >= 4) stage_ = Stage::SpeechVae;
    }
  } else if (work.work_tag == 3 && stage_ == Stage::SpeechVae) {
    std::vector<std::uint8_t> rgb;
    std::vector<std::uint16_t> next_m;
    ok = finish_speech_chunk_rgb(has_color_lab_ ? cur_color_lab_ : nullptr, *ctx.cuda, rgb, next_m,
                                 &cur_timings_.vae_decode_ms, &err, /*defer_enc9=*/true);
    if (ok) {
      // Smooth 6-frame cosine blend into a newly switched facial expression on speech chunk 0
      if (cur_chunk_blend_from_prev_ && !speech_blend_frame_.empty()) {
        blend_home_seam(speech_blend_frame_.data(), rgb, 6);
        speech_blend_frame_.clear();
        cur_chunk_blend_from_prev_ = false;
      }

      constexpr std::size_t kFrameBytes = static_cast<std::size_t>(kVideoW) * kVideoH * 3;
      if (rgb.size() >= kFrameBytes) {
        last_speech_frame_.assign(rgb.end() - static_cast<std::ptrdiff_t>(kFrameBytes), rgb.end());
      }
      if (!next_m.empty()) cur_motion_prefix_ = std::move(next_m);
      cur_timings_.total_ms = cur_timings_.wav2vec_ms + cur_timings_.audio_proj_ms +
                              cur_timings_.dit_4step_ms + cur_timings_.vae_decode_ms;
      last_speech_timings_ = cur_timings_;
      if (!cur_chunk_is_settle_) {
        speech_active_ = true;
        current_surface_anchor_ =
            (bank_ && bank_->loaded()) ? bank_->base_idle_anchor_for_mood(mood_) : "neutral";
        sum_sp_w2v_ += cur_timings_.wav2vec_ms;
        sum_sp_proj_ += cur_timings_.audio_proj_ms;
        sum_sp_dit_ += cur_timings_.dit_4step_ms;
        sum_sp_vae_ += cur_timings_.vae_decode_ms;
        sum_sp_tot_ += cur_timings_.total_ms;
        ++count_sp_chunks_;
      } else {
        speech_active_ = false;
        current_surface_anchor_ = settle_target_anchor_;
        // Save final frame of live_settle_* for tiny 4-frame micro-feather into next idle chunk
        if (rgb.size() >= kFrameBytes) {
          handoff_blend_frame_.assign(rgb.end() - static_cast<std::ptrdiff_t>(kFrameBytes),
                                      rgb.end());
        }
        active_idle_clip_id_.clear();
        active_idle_is_oneshot_ = false;
        idle_chunk_idx_ = 0;
        if (bank_ && bank_->loaded()) {
          cur_ref_anchor_ = bank_->pure_anchor(mood_);
          has_color_lab_ = bank_->color_lab(mood_, cur_color_lab_);
        }
      }
      active_clip_name_ = cur_speech_clip_label_;
      chunk_timings_.push_back(cur_timings_);
      rendered_chunks_.push_back(std::move(rgb));
      buffered_video_frames_ += kChunkFrames;
      out.units_produced = kChunkFrames;
      stage_ = Stage::Idle;
    }
  } else if (work.work_tag == 4 && pending_idle_chunks_ > 0 && bank_ && bank_->loaded()) {
    --pending_idle_chunks_;
    mood_preempt_requested_ = false;

    // NEVER preempt an active clip mid-flight! Every bookended clip completes cleanly onto the
    // common home frame (frame 119 == next clip frame 0). Base-idle early transitions are handled
    // explicitly via a smooth FlashHead DiT bridge (`begin_base_idle_bridge`) — zero hard restarts!
    if (active_idle_clip_id_.empty()) {
      active_idle_clip_id_ = select_next_idle_clip_id(active_idle_is_oneshot_);
      idle_chunk_idx_ = 0;
    }

    std::vector<std::uint16_t> lat5;
    std::string chosen_id = active_idle_clip_id_;
    const LatentClip* clip = chosen_id.empty() ? nullptr : bank_->clip(chosen_id);
    int nchunks = 1;
    if (clip) {
      nchunks = std::max(1, clip->chunk_count(bank_->chunked_bookends()));
      lat5 = clip->chunk_5(idle_chunk_idx_ % nchunks, bank_->chunked_bookends());
    } else {
      // Minimal 0-clip pack fallback: decode pure mood anchor cleanly
      lat5 = bank_->pure_anchor(mood_);
      chosen_id = "anchor_" + mood_;
    }

    std::vector<std::uint8_t> rgb;
    VideoChunkTimings tm{};
    tm.is_idle_wander = true;
    ok = decode_wander_chunk_rgb(lat5, *ctx.cuda, rgb, &tm.vae_decode_ms, &err);
    if (ok) {
      constexpr std::size_t kFrameBytes = static_cast<std::size_t>(kVideoW) * kVideoH * 3;
      if (!handoff_blend_frame_.empty()) {
        // Tiny 4-frame sub-pixel micro-feather ONLY right after live_settle_home -> common home
        blend_home_seam(handoff_blend_frame_.data(), rgb, 4);
        handoff_blend_frame_.clear();
      }
      if (rgb.size() >= kFrameBytes) {
        last_idle_frame_.assign(rgb.end() - static_cast<std::ptrdiff_t>(kFrameBytes), rgb.end());
      }
      // Keep `cur_motion_prefix_` exact causal `[1f, 8f]` via TRT 9-frame encoder (~3.5 ms)
      // instead of slicing `[t3(8f), t4(8f)]` from lat5!
      if (rgb.size() >= 9 * kFrameBytes && vae_enc9_trt_.valid()) {
        (void)sync_motion_prefix_from_rgb9(
            rgb.data() + rgb.size() - 9 * kFrameBytes, *ctx.cuda, nullptr);
      } else {
        cur_motion_prefix_ = extract_trailing_2_latents(lat5);
      }
      tm.total_ms = tm.vae_decode_ms;
      last_idle_timings_ = tm;
      active_clip_name_ = chosen_id.empty() ? "wander" : chosen_id;
      current_surface_anchor_ =
          (!chosen_id.empty() && bank_) ? bank_->clip_anchor_mood(chosen_id) : "neutral";
      chunk_timings_.push_back(tm);
      rendered_chunks_.push_back(std::move(rgb));
      buffered_video_frames_ += kChunkFrames;
      out.units_produced = kChunkFrames;
      ++idle_chunk_idx_;
      if (idle_chunk_idx_ >= nchunks) {
        active_idle_clip_id_.clear();
        active_idle_is_oneshot_ = false;
        idle_chunk_idx_ = 0;
      }
    }
  }

  if (!ok) {
    std::fprintf(stderr, "[glitter-flashhead] quantum tag=%u failed: %s\n", work.work_tag,
                 err.c_str());
    stage_ = Stage::Idle;
  }
  const auto dt_us = std::chrono::duration_cast<std::chrono::microseconds>(
                         std::chrono::steady_clock::now() - t0)
                         .count();
  out.actual_duration_us = static_cast<std::uint32_t>(std::max<std::int64_t>(1, dt_us));
  out.ok = ok;
  return out;
}

}  // namespace glitter
