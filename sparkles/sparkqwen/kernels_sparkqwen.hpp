// SPDX-License-Identifier: Apache-2.0
#pragma once

#include <cstddef>
#include <cstdint>
#include <utility>

namespace glitter::sparkqwen {

struct TopKEntry {
  float val;
  std::uint32_t idx;
};

struct Qwen4MoeRoutedLayerPtrs {
  const std::uint64_t* gate_q_ptrs{nullptr};   // [E] device pointers
  const std::uint64_t* gate_sc_ptrs{nullptr};  // [E]
  const float* gate_s2{nullptr};               // [E] raw weight_scale_2 (for TC3)
  const float* gate_alpha{nullptr};            // [E] weight_scale_2 / g1 (for W4A4)
  const std::uint64_t* up_q_ptrs{nullptr};
  const std::uint64_t* up_sc_ptrs{nullptr};
  const float* up_s2{nullptr};
  const float* up_alpha{nullptr};
  const std::uint64_t* down_q_ptrs{nullptr};
  const std::uint64_t* down_sc_ptrs{nullptr};
  const float* down_s2{nullptr};
  const float* down_alpha{nullptr};
  const float* act_gscale{nullptr};            // [E] 1 / down_input_scale[e]
  float input_g1{0.0f};                        // 1 / max_e(gate/up input_scale), 0 => use TC3 fallback
  bool has_w4a4_scales{false};
};

struct GdnCommitLayerDesc {
  void* h{nullptr};                    // [nv, 128, 128] FP32 or BF16
  float* conv{nullptr};                // [conv_dim, 4] FP32
  const void* stage_qkv{nullptr};      // [kmax, conv_dim] BF16
  const float* stage_gb{nullptr};      // [kmax, 2 * nv] FP32
  const void* conv_w{nullptr};         // [conv_dim, 4] BF16
};

// ── Embedding, mHC, PLE, Top-K (`kernels_hc_ple.cu`) ──────────────────────────

void launch_embed_gather(const std::uint32_t* d_tok_ids, const void* embed_w_bf16,
                         void* out_bf16, std::uint32_t num_tokens, std::uint32_t hidden_size,
                         std::uint32_t vocab_size, void* stream);

/// Gather token embeddings with optional multimodal visual feature overlay:
/// where `d_vis_map[t] >= 0`, copies row `d_vis_map[t]` of `vis_feats_bf16`; else `embed_w[tok]`.
void launch_embed_gather_with_vision(const std::uint32_t* d_tok_ids, const void* embed_w_bf16,
                                     const void* vis_feats_bf16, const std::int32_t* d_vis_map,
                                     void* out_bf16, std::uint32_t num_tokens,
                                     std::uint32_t hidden_size, std::uint32_t vocab_size,
                                     void* stream);

void launch_hc_expand(const void* hidden_bf16, float* streams_f32, std::uint32_t num_tokens,
                      std::uint32_t hidden_size, std::uint32_t hc_mult, void* stream);

/// Low-rank mHC collapse:
///   streams [T, hc*H] F32 -> y_out [T, H] BF16, inj_out [T, hc] F32 (if inject_w != nullptr).
/// Optional `y_mx_q` + `y_mx_sf`: when non-null in prefill (T > 32), also writes MXFP8 E4M3 +
/// cuBLASLt tiled UE8M0 scales of `y_out` in the same fused `hc_up_mix_bf16_nt_mx` pass!
/// If `already_staged == true`, skips `hc_pre_stage_bf16` and `inject_w` GEMM (already populated
/// by `launch_hc_post_stage_inject_bf16` from the preceding sublayer seam!).
/// Load-time quantized FP8 / MXFP8 mHC views for a single mHC site (`attn_hc`, `mlp_hc`, `hc_head`).
struct HcFp8Views {
  // Decode/verify block-scaled FP8 (`qwen4exp_hc_fp8_mma.cu`)
  const std::uint8_t* down_fp8{nullptr};     // [rank, 4*H] swizzled E4M3
  const std::uint16_t* down_s{nullptr};      // [rank, 4*H/32] swizzled FP16 (x16)
  const std::uint8_t* up_fp8{nullptr};       // [rank, 4*H] warp-coalesced E4M3
  const float* up_s{nullptr};                // [H/32, rank] FP32 (x256)
  // Prefill Wave 2E MXFP8/FP8 (`hc_post_stage_inject.cu` + `hc_up_mix_fp8_nt[_mx]`)
  const std::uint8_t* down_mx_w{nullptr};    // [rank, 4*H] E4M3
  const std::uint8_t* down_mx_sf{nullptr};   // cuBLASLt tiled UE8M0
  const std::uint8_t* up_wt_fp8{nullptr};    // [4*H, rank] E4M3
  const float* up_wt_scale{nullptr};         // [4*H] FP32
};

/// One-time load-time transpose of `[rank, hc*H]` BF16 -> `[hc*H, rank]` BF16 (`up_wt`).
void launch_hc_transpose_bf16(const void* up_w_transposed_bf16, void* up_wt_bf16,
                              std::uint32_t rank, std::uint32_t hc_dim, void* stream);

/// One-time load-time block-scaled FP8 quantization for mHC decode/verify (`qwen4exp_hc_fp8_mma.cu`).
void launch_hc_quant_decode_fp8(const void* down_w_bf16, const void* up_w_transposed_bf16,
                                std::uint8_t* down_fp8, std::uint16_t* down_s,
                                std::uint8_t* up_fp8, float* up_s, std::uint32_t hidden_size,
                                std::uint32_t hc_mult, std::uint32_t rank, void* stream);

/// One-time load-time MXFP8/FP8 quantization for Wave 2E mHC prefill (`down_mx` + `up_wt_fp8`).
void launch_hc_quant_prefill_mx8(const void* down_w_bf16, const void* up_w_transposed_bf16,
                                 void* tmp_up_wt_bf16, std::uint8_t* down_mx_w,
                                 std::uint8_t* down_mx_sf, std::uint8_t* up_wt_fp8,
                                 float* up_wt_scale, std::uint32_t hidden_size,
                                 std::uint32_t hc_mult, std::uint32_t rank, void* stream);

void launch_hc_f32_to_bf16(const float* src_f32, void* dst_bf16, std::uint32_t num_elems,
                           void* stream);

void launch_hc_bf16_to_f32(const void* src_bf16, float* dst_f32, std::uint32_t num_elems,
                           void* stream);

void launch_hc_post_bf16_hw(const void* block_out_bf16, void* streams_bf16, const float* inj_f32,
                            std::uint32_t num_tokens, std::uint32_t hidden_size,
                            std::uint32_t hc_mult, void* stream);

/// Fused Wave 2E prefill mHC seam (`hc_post` + `hc_pre_stage` + exact BF16 `hc_inject` -> MXFP8 normed).
/// Supports either FP32 or BF16 highway (`streams_is_bf16`) for `H == 2048, hc == 4`.
void launch_hc_post_stage_inject_mx8(const void* block_out_bf16, void* streams_ptr,
                                     bool streams_is_bf16, const float* inj_in_f32,
                                     const float* next_hc_norm_w_f32,
                                     const void* next_inject_w_bf16, std::uint8_t* normed_q,
                                     std::uint8_t* normed_sf, float* next_inj_out_f32,
                                     std::uint32_t num_tokens, std::uint32_t hidden_size,
                                     std::uint32_t hc_mult, float eps, void* stream);

void launch_hc_pre_collapse(const void* streams_ptr, const float* hc_norm_w_f32,
                            const void* down_w_bf16, const void* up_w_transposed_bf16,
                            const void* inject_w_bf16, void* y_out_bf16, float* inj_out_f32,
                            float* hc_normed_f32, float* hc_low_f32, void* hc_up_wt_bf16,
                            void* hc_inj_pre_bf16, std::uint32_t num_tokens,
                            std::uint32_t hidden_size, std::uint32_t hc_mult, std::uint32_t rank,
                            float eps, void* stream, bool already_staged = false,
                            std::uint8_t* y_mx_q = nullptr, std::uint8_t* y_mx_sf = nullptr,
                            const void* pretransposed_up_wt_bf16 = nullptr,
                            const HcFp8Views* fp8 = nullptr, bool streams_is_bf16 = false,
                            std::uint8_t* normed_q = nullptr, std::uint8_t* normed_sf = nullptr);

void launch_hc_post(const void* block_out_bf16, float* streams_f32, const float* inj_f32,
                    std::uint32_t num_tokens, std::uint32_t hidden_size, std::uint32_t hc_mult,
                    void* stream);

/// Fused decode/verify mHC seam (`hc_post_vec` + `hc_pre_stage_vec` in 1 cluster launch, T <= 8).
void launch_hc_post_stage_vec(const void* block_out_bf16, float* streams_f32,
                              const float* inj_in_f32, const float* next_hc_norm_w_f32,
                              float* next_normed_f32, std::uint32_t num_tokens,
                              std::uint32_t hidden_size, std::uint32_t hc_mult, float eps,
                              void* stream);

/// Fused prefill mHC seam (`hc_post` + `hc_pre_stage_bf16` + `hc_inject`, in-place `inj` safe).
void launch_hc_post_stage_inject_bf16(const void* block_out_bf16, float* streams_f32,
                                      const float* inj_in_f32, const float* next_hc_norm_w_f32,
                                      const void* next_inject_w_bf16, void* next_normed_bf16,
                                      float* next_inj_out_f32, std::uint32_t num_tokens,
                                      std::uint32_t hidden_size, std::uint32_t hc_mult, float eps,
                                      void* stream);

/// Convert host-gathered `[T, embed_dim]` FP8 E4M3 PLE slice to BF16 using `weight_scale`.
void launch_ple_dequant_fp8_to_bf16(const std::uint8_t* d_fp8, void* d_bf16, float weight_scale,
                                    std::uint32_t num_elems, void* stream);

/// Gather `[T, num_heads]` row IDs directly from a resident GPU FP8 E4M3 PLE table
/// `[total_rows, head_dim]` into `[T, num_heads * head_dim]` BF16.
void launch_ple_gather_resident_bf16(const std::uint32_t* d_row_ids, const std::uint8_t* d_table,
                                     void* d_bf16, float weight_scale, std::uint32_t num_tokens,
                                     std::uint32_t num_heads, std::uint32_t head_dim,
                                     std::uint64_t total_rows, void* stream);

/// Full PLE gate + dilated causal conv1d + highway residual addition (FP32 throughout).
void launch_ple_gate_conv_add(float* hidden_f32, const void* key_bf16, const void* value_bf16,
                              const float* norm_query_w_f32, const float* norm_key_w_f32,
                              const float* norm_conv_w_f32, const void* conv_w_bf16,
                              float* conv_state_f32, float* scratch_gated_f32,
                              float* scratch_normed_f32, float* scratch_out_f32,
                              std::uint32_t num_tokens, std::uint32_t hidden_size,
                              std::uint32_t hc_mult, std::uint32_t conv_k, std::uint32_t dilation,
                              float eps, void* stream);

/// Multi-branch read-only PLE gate + dilated causal conv1d + highway add for packed `/v1/systemone`
/// branches `[cu_seqlens[b], cu_seqlens[b+1])`. Every branch reads `conv_state_f32` (at `prefix_len`)
/// without mutating it.
void launch_ple_gate_conv_add_varlen_readonly(
    float* hidden_f32, const void* key_bf16, const void* value_bf16,
    const float* norm_query_w_f32, const float* norm_key_w_f32, const float* norm_conv_w_f32,
    const void* conv_w_bf16, const float* conv_state_f32, float* scratch_gated_f32,
    float* scratch_normed_f32, float* scratch_out_f32, const int* d_cu_seqlens,
    std::uint32_t num_branches, std::uint32_t total_tokens, std::uint32_t hidden_size,
    std::uint32_t hc_mult, std::uint32_t conv_k, std::uint32_t dilation, float eps, void* stream);

/// Gather `num_rows` arbitrary rows (`d_row_indices[0..num_rows)`) from `[*, row_elems]` into
/// contiguous `[num_rows, row_elems]` FP32 (used for layer-39 multi-branch crop).
void launch_gather_rows_f32(const float* src_f32, float* dst_f32,
                            const std::uint32_t* d_row_indices, std::uint32_t num_rows,
                            std::uint32_t row_elems, void* stream);

/// Gather `num_rows` arbitrary rows (`d_row_indices[0..num_rows)`) from `[*, row_elems]` BF16 into
/// contiguous `[num_rows, row_elems]` FP32.
void launch_gather_rows_bf16_to_f32(const void* src_bf16, float* dst_f32,
                                    const std::uint32_t* d_row_indices, std::uint32_t num_rows,
                                    std::uint32_t row_elems, void* stream);

/// Replay `accepted_tokens` rows of `scratch_normed_f32` into `conv_state_f32` after restoring
/// pre-verify PLE conv state backup (for exact partial-accept DFlash2 rollback).
void launch_ple_conv_state_advance(float* conv_state_f32, const float* saved_normed_f32,
                                   std::uint32_t accepted_tokens, std::uint32_t channels,
                                   std::uint32_t conv_k, std::uint32_t dilation, void* stream);

/// 2-pass GPU Top-K selection over `[vocab]` BF16 logits (no logit softcap in Qwen4).
void launch_gpu_topk(const void* logits_bf16, TopKEntry* block_scratch, TopKEntry* topk_out,
                     std::uint32_t vocab_size, std::uint32_t k, std::uint32_t suppress_tok,
                     void* stream);

/// Multi-row CUDA-graph-safe Top-K over `[num_rows, vocab_size]` BF16 logits.
/// Row 0 suppresses `*d_suppress_tok` (if != 0xFFFFFFFFu); rows 1..num_rows-1 suppress nothing.
/// `block_scratch` needs `num_rows * 64 * k` entries; `topk_out` receives `num_rows * k` entries.
void launch_gpu_topk_multi_devsuppress(const void* logits_bf16, TopKEntry* block_scratch,
                                       TopKEntry* topk_out, std::uint32_t num_rows,
                                       std::uint32_t vocab_size, std::uint32_t k,
                                       const std::uint32_t* d_suppress_tok, void* stream);

// ── Projections & LM Head (`kernels_proj.cu`) ─────────────────────────────────

/// BF16 matrix multiply: C[M, N] = A[M, K] @ W[N, K]^T (all BF16).
void launch_bf16_linear(const void* a_bf16, const void* w_bf16, void* c_bf16, std::uint32_t M,
                        std::uint32_t N, std::uint32_t K, void* stream);

/// BF16 -> FP32 matrix multiply (used for router logits [M, 256]).
void launch_bf16_linear_f32(const void* a_bf16, const void* w_bf16, float* c_f32, std::uint32_t M,
                            std::uint32_t N, std::uint32_t K, void* stream);

/// Compute required tiled UE8M0 scale buffer size (bytes) for cuBLASLt MXFP8 W8A8 (`rows x K`).
inline std::size_t mxfp8_lt_scale_bytes(std::uint32_t rows, std::uint32_t K) noexcept {
  const std::size_t rpad = (static_cast<std::size_t>(rows) + 127u) & ~std::size_t(127u);
  const std::size_t inner = (static_cast<std::size_t>(K) / 32u + 3u) & ~std::size_t(3u);
  return rpad * inner;
}

/// One-time load-time relayout of row-major `[rows, K/32]` UE8M0 scales into cuBLASLt 128x4 tiles.
void launch_mxfp8_lt_scale_tile(const std::uint8_t* src_e8m0, std::uint8_t* dst_lt_e8m0,
                                std::uint32_t rows, std::uint32_t K, void* stream);

/// Quantize BF16 `[M, K]` -> MXFP8 E4M3 `[M, K]` + cuBLASLt tiled UE8M0 scales.
void launch_mxfp8_quant_act_bf16(const void* a_bf16, std::uint8_t* q_e4m3,
                                 std::uint8_t* sf_lt_e8m0, std::uint32_t M, std::uint32_t K,
                                 void* stream);

/// Fused SiLU(gate)*up -> MXFP8 E4M3 `[M, I]` + tiled UE8M0 scales (separate gate/up buffers).
void launch_mxfp8_silu_mul_quant_act(const void* gate_bf16, const void* up_bf16,
                                     std::uint8_t* q_e4m3, std::uint8_t* sf_lt_e8m0,
                                     std::uint32_t M, std::uint32_t I, void* stream);

/// Probe whether this GPU + cuBLASLt supports native SM120/SM121 MXFP8 W8A8 VEC32_UE8M0 GEMMs.
[[nodiscard]] bool probe_cublaslt_mxfp8_w8a8();

/// Load-time timed in-order cuBLASLt MXFP8 algorithm pre-tuning for the model's `(N, K)` shapes.
/// Eliminates cold heuristic stalls and picks the fastest SM121 in-order kernel per bucket.
void prepare_cublaslt_mxfp8_shapes(const std::pair<std::uint32_t, std::uint32_t>* nk_shapes,
                                   std::size_t num_shapes, std::uint32_t ref_m, void* stream);

/// Load-time timed cuBLASLt BF16 and BF16->F32 pre-tuning for mHC `down_w`/`inject_w`, MoE router,
/// and GDN BA prefill GEMMs (eliminates cold first-request cuBLASLt heuristic/JIT latency).
void prepare_cublaslt_bf16_shapes(const std::pair<std::uint32_t, std::uint32_t>* bf16_nk,
                                  std::size_t num_bf16,
                                  const std::pair<std::uint32_t, std::uint32_t>* f32_nk,
                                  std::size_t num_f32, std::uint32_t ref_m, void* stream);

/// Native SM120/SM121 cuBLASLt W8A8 MXFP8 GEMM (`out[M,N] = act[M,K] @ w[N,K]^T`).
/// Returns false if cuBLASLt heuristic declines (caller falls back to BF16 dequant+GEMM).
[[nodiscard]] bool launch_mxfp8_w8a8_gemm(const std::uint8_t* act_e4m3,
                                          const std::uint8_t* act_sf_lt,
                                          const std::uint8_t* w_e4m3, const std::uint8_t* w_sf_lt,
                                          void* out_bf16, std::uint32_t M, std::uint32_t N,
                                          std::uint32_t K, void* stream);

/// Tensor-Core per-row FP8 E4M3 linear (`fp8_gemv_m32/m64/m128`, requires `K % 512 == 0`).
void launch_fp8_linear_bf16(const void* a_bf16, const void* w_fp8, const float* row_scale_f32,
                            void* c_bf16, std::uint32_t M, std::uint32_t N, std::uint32_t K,
                            void* stream);

/// Native MXFP8 linear projection:
///   - `M <= 32`: Tensor-Core BF16-MMA `mxfp8_gemv_tc{8,16,32}` directly on row-major E4M3+UE8M0.
///   - `M > 32`: uses `w_sf_lt` + pre-quantized `(act_e4m3, act_sf_lt)` via native W8A8 cuBLASLt
///     when available, else dequantizes W into `w_bf16_scratch` + cuBLASLt BF16 GEMM.
void launch_mxfp8_linear(const void* a_bf16, const std::uint8_t* w_e4m3,
                         const std::uint8_t* s_e8m0, void* c_bf16, void* w_bf16_scratch,
                         std::uint32_t M, std::uint32_t N, std::uint32_t K, void* stream,
                         const std::uint8_t* w_sf_lt = nullptr,
                         const std::uint8_t* act_e4m3 = nullptr,
                         const std::uint8_t* act_sf_lt = nullptr);

/// Fused 2- or 3-projection Tensor-Core MXFP8 GEMV (`M <= 32`) sharing input `A[M, K]` in 1 launch!
void launch_mxfp8_linear_multi(const void* a_bf16, const std::uint8_t* w0, const std::uint8_t* s0,
                               void* c0, std::uint32_t N0, const std::uint8_t* w1,
                               const std::uint8_t* s1, void* c1, std::uint32_t N1,
                               const std::uint8_t* w2, const std::uint8_t* s2, void* c2,
                               std::uint32_t N2, std::uint32_t M, std::uint32_t K, void* stream);

/// Fused 4-projection Tensor-Core MXFP8 GEMV (`M <= 32`) sharing input `A[M, K]` in 1 launch
/// (used on all 10 QSA layers to fuse `qsa_q`, `qsa_k`, `qsa_v`, and `qsa_idx_qk`).
void launch_mxfp8_linear_quad(const void* a_bf16, const std::uint8_t* w0, const std::uint8_t* s0,
                              void* c0, std::uint32_t N0, const std::uint8_t* w1,
                              const std::uint8_t* s1, void* c1, std::uint32_t N1,
                              const std::uint8_t* w2, const std::uint8_t* s2, void* c2,
                              std::uint32_t N2, const std::uint8_t* w3, const std::uint8_t* s3,
                              void* c3, std::uint32_t N3, std::uint32_t M, std::uint32_t K,
                              void* stream);

/// Fused MXFP8 gate + up + SwiGLU (`SiLU(A @ W_gate^T) * (A @ W_up^T)`) in ONE launch (`M <= 32`)
/// for separate `W_gate` / `W_up` MXFP8 weights (eliminates 40 `silu_mul_bf16` launches/step!).
void launch_mxfp8_swiglu_sep(const void* a_bf16, const std::uint8_t* w_gate,
                             const std::uint8_t* s_gate, const std::uint8_t* w_up,
                             const std::uint8_t* s_up, void* out_bf16, std::uint32_t M,
                             std::uint32_t N, std::uint32_t K, void* stream);

/// Fused 2-projection Tensor-Core MXFP8 GEMV (`M <= 32`) writing `c0` and `c1` with shared row
/// stride `out_stride` (e.g. GDN `qkv` at offset 0 and `z` at offset `conv_dim` in `[M, conv+val]`,
/// eliminating all 30 `gdn_pack_qkvz_kernel` launches & copies during DFlash2 verify!).
void launch_mxfp8_linear_pair_strided(const void* a_bf16, const std::uint8_t* w0,
                                      const std::uint8_t* s0, void* c0, std::uint32_t N0,
                                      const std::uint8_t* w1, const std::uint8_t* s1, void* c1,
                                      std::uint32_t N1, std::uint32_t M, std::uint32_t K,
                                      std::uint32_t out_stride, void* stream);

/// LM head projection (`vocab_size x hidden_size`), supporting BF16 or per-row FP8 E4M3.
void launch_lm_head(const void* a_bf16, const void* w_ptr, const float* row_scale_f32, bool is_fp8,
                    void* logits_bf16, std::uint32_t M, std::uint32_t vocab_size,
                    std::uint32_t hidden_size, void* stream);

/// Q2-screened + exact target LM head (`lm_head_q2_exact.cu`, `M <= 16`, `K % 512 == 0`, `K <= 2560`).
inline constexpr std::uint32_t kLmHeadQ2CandStride = 2048u;

inline std::size_t lm_head_q2_codes_bytes(std::uint32_t vocab_size,
                                          std::uint32_t hidden_size) noexcept {
  const std::size_t ntiles = (static_cast<std::size_t>(vocab_size) + 15u) >> 4;
  const std::size_t G = static_cast<std::size_t>(hidden_size) >> 5;
  return ntiles * G * 32u * sizeof(std::uint32_t);
}

inline std::size_t lm_head_q2_scales_bytes(std::uint32_t vocab_size,
                                           std::uint32_t hidden_size) noexcept {
  const std::size_t ntiles = (static_cast<std::size_t>(vocab_size) + 15u) >> 4;
  const std::size_t G = static_cast<std::size_t>(hidden_size) >> 5;
  return ntiles * G * 16u * sizeof(std::uint32_t);  // half2 = 4 bytes
}

void launch_lm_head_q2_quantize(const void* w_ptr, const float* row_scale_f32, bool is_fp8,
                                std::uint32_t* codes_u32, void* scales_h2, std::uint32_t vocab_size,
                                std::uint32_t hidden_size, void* stream);

void launch_lm_head_q2_exact(const void* a_bf16, const void* w_ptr, const float* row_scale_f32,
                             bool is_fp8, const std::uint32_t* q2_codes, const void* q2_scales_h2,
                             int* row_max_i32, std::uint32_t* cand_count_u32,
                             std::uint32_t* cand_ids_u32, void* logits_bf16, std::uint32_t M,
                             std::uint32_t vocab_size, std::uint32_t hidden_size, void* stream);

// ── Gated DeltaNet (`kernels_gdn.cu`) ─────────────────────────────────────────

void launch_gdn_decode_fused(void* h_state, bool h_is_bf16, float* conv_state, const void* qkv_bf16,
                             const void* conv_w_bf16, const void* ba_in_bf16,
                             const void* ba_w_bf16, const float* a_log_f32,
                             const float* dt_bias_f32, float* gate_scratch, float* beta_scratch,
                             const void* z_gate_bf16, const void* norm_w_bf16, void* out_bf16,
                             std::uint32_t num_k_heads, std::uint32_t num_v_heads,
                             std::uint32_t hidden_size, std::uint32_t head_dim, float l2_eps,
                             float norm_eps, void* stream);

/// Deferred multi-row GDN verify (`K = 1..8`) without mutating live `h_state` / `conv_state`.
/// Stages `stage_qkv` and `stage_gb` so `launch_gdn_commit_layers` replays exact accepted prefix.
void launch_gdn_verify_defer(void* h_state, bool h_is_bf16, float* conv_state, void* stage_qkv_bf16,
                             float* stage_gb_f32, void* scratch_qkvz_bf16, const void* qkv_bf16,
                             const void* z_gate_bf16, const void* conv_w_bf16,
                             const void* ba_in_bf16, const void* ba_w_bf16, const float* a_log_f32,
                             const float* dt_bias_f32, float* ba_raw_f32, float* gates_f32,
                             const void* norm_w_bf16, void* out_bf16, std::uint32_t num_rows,
                             std::uint32_t num_k_heads, std::uint32_t num_v_heads,
                             std::uint32_t hidden_size, std::uint32_t head_dim, float l2_eps,
                             float norm_eps, void* stream,
                             const std::uint32_t* d_fuse_commit_n = nullptr);

/// Single-launch commit across all 30 GDN layers for `accepted_tokens` (`1..8`) from verify stage.
void launch_gdn_commit_layers(const GdnCommitLayerDesc* layers, bool h_is_bf16,
                              std::uint32_t num_layers, std::uint32_t accepted_tokens,
                              std::uint32_t num_k_heads, std::uint32_t num_v_heads,
                              std::uint32_t head_dim, float l2_eps, void* stream);

/// Multi-token GDN prefill (`T >= 1`). When `out_mx_q != nullptr`, fuses sigmoid-gated RMSNorm
/// directly into cuBLASLt MXFP8 `(out_mx_q, out_mx_sf)` (skipping BF16 round-trip for `gdn_out`).
/// When `h_is_bf16 == true`, widens `h_state` into `h_f32_tmp` for exact FP32 chunked TC prefill
/// and narrows back to BF16 after the chunk.
void launch_gdn_prefill(void* h_state, bool h_is_bf16, float* h_f32_tmp, float* conv_state,
                        const void* qkv_in_bf16, void* qkv_conv_bf16, const void* conv_w_bf16,
                        const void* ba_in_bf16, const void* ba_w_bf16, float* ba_raw_f32,
                        const float* a_log_f32, const float* dt_bias_f32, float* gate_f32,
                        float* beta_f32, const void* z_gate_bf16, const void* norm_w_bf16,
                        void* gdn_raw_out_bf16, void* out_bf16, std::uint32_t num_tokens,
                        std::uint32_t num_k_heads, std::uint32_t num_v_heads,
                        std::uint32_t hidden_size, std::uint32_t head_dim, std::uint32_t conv_k,
                        float norm_eps, void* stream, std::uint8_t* out_mx_q = nullptr,
                        std::uint8_t* out_mx_sf = nullptr);

/// Multi-branch read-only GDN prefill for packed `/v1/systemone` branches `[cu[b], cu[b+1])`.
/// Every branch starts from the frozen prefix `(h_state, conv_state)` without mutating either!
void launch_gdn_prefill_varlen_readonly(
    const void* h_state, bool h_is_bf16, float* h_f32_tmp, const float* conv_state,
    const float** d_h_init_ptrs, const float** d_conv_init_ptrs, const int* d_cu_seqlens,
    std::uint32_t num_branches, std::uint32_t max_branch_len, const void* qkv_in_bf16,
    void* qkv_conv_bf16, const void* conv_w_bf16, const void* ba_in_bf16, const void* ba_w_bf16,
    float* ba_raw_f32, const float* a_log_f32, const float* dt_bias_f32, float* gate_f32,
    float* beta_f32, const void* z_gate_bf16, const void* norm_w_bf16, void* gdn_raw_out_bf16,
    void* out_bf16, std::uint32_t total_tokens, std::uint32_t num_k_heads,
    std::uint32_t num_v_heads, std::uint32_t hidden_size, std::uint32_t head_dim,
    std::uint32_t conv_k, float norm_eps, void* stream, std::uint8_t* out_mx_q = nullptr,
    std::uint8_t* out_mx_sf = nullptr);

// ── QSA Full Attention (`kernels_qsa.cu`) ─────────────────────────────────────

/// Split interleaved `qg_in`, offset-from-1 RMSNorm `(1 + w)`, partial RoPE (or 3D interleaved
/// MRoPE `[11, 11, 10]` when `d_pos_t != nullptr`), and write K/V into contiguous KV cache at
/// `[first_kv_pos, first_kv_pos + num_tokens)`.
void launch_qsa_qkv_prep(const void* qg_in_bf16, const void* k_in_bf16, const void* v_in_bf16,
                         const void* q_norm_w_bf16, const void* k_norm_w_bf16, void* q_out_bf16,
                         void* gate_out_bf16, void* k_cache_bf16, void* v_cache_bf16,
                         std::uint32_t num_tokens, std::uint32_t first_kv_pos,
                         std::uint32_t first_rope_pos, std::uint32_t num_q_heads,
                         std::uint32_t num_kv_heads, std::uint32_t head_dim,
                         std::uint32_t rotary_dim, float rope_theta, float rms_eps, void* stream,
                         const std::uint32_t* d_pos_t = nullptr,
                         const std::uint32_t* d_pos_h = nullptr,
                         const std::uint32_t* d_pos_w = nullptr);

/// CUDA-graph-safe QSA QKV prep reading `kv_pos = d_step_pos[0]` and `rope_pos = d_step_pos[1]`.
void launch_qsa_qkv_prep_devpos(const void* qg_in_bf16, const void* k_in_bf16,
                                const void* v_in_bf16, const void* q_norm_w_bf16,
                                const void* k_norm_w_bf16, void* q_out_bf16, void* gate_out_bf16,
                                void* k_cache_bf16, void* v_cache_bf16, std::uint32_t num_tokens,
                                const std::uint32_t* d_step_pos, std::uint32_t num_q_heads,
                                std::uint32_t num_kv_heads, std::uint32_t head_dim,
                                std::uint32_t rotary_dim, float rope_theta, float rms_eps,
                                void* stream);

void launch_qsa_indexer_ingest(const void* idx_qk_bf16, const void* idx_k_norm_w_bf16,
                               void* raw_k_cache_bf16, void* block_keys_cache_bf16,
                               std::uint32_t num_tokens, std::uint32_t first_pos,
                               std::uint32_t idx_heads, std::uint32_t idx_hd,
                               std::uint32_t idx_rot, std::uint32_t ratio, float rope_theta,
                               float rms_eps, void* stream);

/// CUDA-graph-safe QSA indexer ingest reading `kv_pos = d_step_pos[0]`.
/// When `pool_if_complete == true` (K==1 serial decode), also pools block `kv_pos / ratio` on
/// device whenever `(kv_pos + 1) % ratio == 0`. For K>1 verify, set `pool_if_complete = false`
/// and call `launch_qsa_indexer_pool_range` after accepted count is known.
void launch_qsa_indexer_ingest_devpos(const void* idx_qk_bf16, const void* idx_k_norm_w_bf16,
                                      void* raw_k_cache_bf16, void* block_keys_cache_bf16,
                                      std::uint32_t num_tokens, const std::uint32_t* d_step_pos,
                                      std::uint32_t idx_heads, std::uint32_t idx_hd,
                                      std::uint32_t idx_rot, std::uint32_t ratio, float rope_theta,
                                      float rms_eps, bool pool_if_complete, void* stream);

/// Pool newly completed 4-token blocks in `[first_pos, first_pos + accepted_tokens)`.
void launch_qsa_indexer_pool_range(const void* idx_k_norm_w_bf16, const void* raw_k_cache_bf16,
                                   void* block_keys_cache_bf16, std::uint32_t first_pos,
                                   std::uint32_t accepted_tokens, std::uint32_t idx_hd,
                                   std::uint32_t idx_rot, std::uint32_t ratio, float rope_theta,
                                   float rms_eps, void* stream);

struct QsaPoolLayerDesc {
  const void* k_norm_w{nullptr};
  const void* raw_k_cache{nullptr};
  void* block_keys_cache{nullptr};
};

/// Batched single-launch pooling of newly completed 4-token blocks across all QSA layers.
void launch_qsa_indexer_pool_layers(const QsaPoolLayerDesc* layers, std::uint32_t num_layers,
                                    std::uint32_t first_pos, std::uint32_t accepted_tokens,
                                    std::uint32_t idx_hd, std::uint32_t idx_rot,
                                    std::uint32_t ratio, float rope_theta, float rms_eps,
                                    void* stream);

/// Required scratch bytes for the shared prefill-only FP8 QSA KV shadow buffer.
inline std::size_t qsa_fp8_shadow_bytes(std::uint32_t max_ctx, std::uint32_t num_kv_heads) noexcept {
  const std::size_t n_blocks = (static_cast<std::size_t>(max_ctx) + 3u) / 4u;
  const std::size_t total_pad = n_blocks * 4u;
  const std::size_t k_bytes = (static_cast<std::size_t>(num_kv_heads) * total_pad * 256u + 255u) &
                              ~std::size_t(255u);
  const std::size_t v_bytes =
      (static_cast<std::size_t>(num_kv_heads) * n_blocks * 256u * sizeof(std::uint32_t) + 255u) &
      ~std::size_t(255u);
  const std::size_t sc_bytes =
      (static_cast<std::size_t>(num_kv_heads) * total_pad * sizeof(float) + 255u) &
      ~std::size_t(255u);
  return k_bytes + v_bytes + 2u * sc_bytes;
}

/// Run QSA full attention for `[first_pos, first_pos + num_tokens)`.
/// When `out_mx_q != nullptr` (W8A8 prefill), fuses `attn_out * sigmoid(gate)` directly into
/// MXFP8 `(out_mx_q, out_mx_sf)` instead of writing BF16 `attn_out`.
/// When `fp8_shadow_scratch != nullptr`, uses prefill-only FP8 E4M3 QSA attention (`nkv=2`) for
/// sparse rows while keeping the decode KV cache 100% pure BF16.
void launch_qsa_attention_and_gate(
    const void* q_bf16, const void* gate_bf16, const void* k_cache_bf16, const void* v_cache_bf16,
    const int* identity_block_table, const void* idx_qk_bf16, const void* idx_q_norm_w_bf16,
    const void* block_keys_cache_bf16, float* scratch_idx_q_f32, float* scratch_scores_f32,
    int* scratch_sel_i32, void* attn_out_bf16, std::uint32_t num_tokens, std::uint32_t first_pos,
    std::uint32_t num_q_heads, std::uint32_t num_kv_heads, std::uint32_t head_dim,
    std::uint32_t idx_heads, std::uint32_t idx_hd, std::uint32_t idx_rot, std::uint32_t ratio,
    std::uint32_t block_topk, std::uint32_t kv_block_size, float rope_theta, float rms_eps,
    void* stream, std::uint8_t* out_mx_q = nullptr, std::uint8_t* out_mx_sf = nullptr,
    void* fp8_shadow_scratch = nullptr);

/// Branch-isolated dense causal QSA attention + output sigmoid gate for packed `/v1/systemone`
/// branches (requires `prefix_len + max_branch_len < 2051`). Query row `r` attends ONLY to
/// `[0..prefix_len)` and `[prefix_len + row_branch_off[r] .. prefix_len + row_branch_off[r] +
/// row_local_t[r]]`. When `d_query_rows != nullptr`, computes only `num_queries` selected rows
/// (e.g. the `B` branch-end rows on layer 39) into contiguous output `[0..num_queries)`.
void launch_qsa_dense_branch_attention_and_gate(
    const void* q_bf16, const void* gate_bf16, const void* k_cache_bf16, const void* v_cache_bf16,
    void* attn_out_bf16, std::uint32_t prefix_len, const std::uint32_t* d_row_branch_off,
    const std::uint32_t* d_row_local_t, const std::uint32_t* d_query_rows,
    std::uint32_t num_queries, std::uint32_t num_q_heads, std::uint32_t num_kv_heads,
    std::uint32_t head_dim, void* stream, std::uint8_t* out_mx_q = nullptr,
    std::uint8_t* out_mx_sf = nullptr);

/// CUDA-graph-safe QSA decode/verify attention (`num_tokens = 1..8`) reading `kv_pos = d_step_pos[0]`
/// and `rope_pos = d_step_pos[1]`, supporting BOTH inert (`!active_qsa`) and active (`active_qsa`).
void launch_qsa_attention_and_gate_devpos(
    const void* q_bf16, const void* gate_bf16, const void* k_cache_bf16, const void* v_cache_bf16,
    const int* identity_block_table, const void* idx_qk_bf16, const void* idx_q_norm_w_bf16,
    const void* block_keys_cache_bf16, float* scratch_idx_q_f32, float* scratch_scores_f32,
    int* scratch_sel_i32, void* attn_out_bf16, std::uint32_t num_tokens,
    const std::uint32_t* d_step_pos, bool active_qsa, std::uint32_t max_blocks_cap,
    std::uint32_t num_q_heads, std::uint32_t num_kv_heads, std::uint32_t head_dim,
    std::uint32_t idx_heads, std::uint32_t idx_hd, std::uint32_t idx_rot, std::uint32_t ratio,
    std::uint32_t block_topk, std::uint32_t kv_block_size, float rope_theta, float rms_eps,
    void* stream);

// ── MoE (`kernels_moe.cu`) ────────────────────────────────────────────────────

void launch_qwen4_router_softmax_topk(const float* router_logits_f32, std::uint32_t* topk_ids_u32,
                                      float* topk_weights_f32, std::uint32_t num_tokens,
                                      std::uint32_t num_experts, std::uint32_t top_k, void* stream);

void launch_silu_mul_bf16(const void* gate_bf16, const void* up_bf16, void* out_bf16,
                          std::uint32_t num_elems, void* stream);

/// Routed NVFP4 MoE + gated shared-expert blend (+ optional fused `hc_post` into `streams_f32`
/// and optional fused next-layer `hc_pre_stage` into `next_hc_normed_f32` on the `T <= 128` TC3 path!).
void launch_qwen4_moe_routed_and_blend(
    const void* x_bf16, const Qwen4MoeRoutedLayerPtrs& ptrs, const std::uint32_t* topk_ids_u32,
    const float* topk_weights_f32, const void* shared_out_bf16, const void* shared_gate_w_bf16,
    void* out_bf16, std::uint32_t* scratch_ws_u32, void* scratch_act_buf,
    void* scratch_routed_bf16, void* scratch_a_nvfp4, int* scratch_offsets_i32,
    int* scratch_sorted_tok_i32, int* scratch_tok_to_perm_i32, std::uint32_t num_tokens,
    std::uint32_t hidden_size, std::uint32_t moe_inter, std::uint32_t num_experts,
    std::uint32_t top_k, void* stream, float* hc_streams_f32 = nullptr,
    const float* hc_inj_f32 = nullptr, std::uint32_t hc_mult = 4u,
    const float* next_hc_norm_w_f32 = nullptr, float* next_hc_normed_f32 = nullptr,
    float rms_eps = 1e-6f);

}  // namespace glitter::sparkqwen
