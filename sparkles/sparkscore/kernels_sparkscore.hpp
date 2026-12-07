// SPDX-License-Identifier: Apache-2.0
#pragma once

#include <cstddef>
#include <cstdint>

namespace glitter::sparkscore {

#if GLITTER_HAS_CUDA

enum class PrecisionMode : std::uint8_t {
  W4A4 = 0,
  W4A8 = 1,
};

// ── Dense GEMM & Quantization (kernels_dense.cu) ─────────────────────────────

/// Pre-warm cuBLASLt NVFP4 & FP8 heuristics for d3-ultra projection shapes (takes ~150 ms).
void cublaslt_prewarm_sparkscore(std::uint32_t hidden, std::uint32_t inter,
                                 std::uint32_t qkvz_dim, std::uint32_t attn_qkv_dim,
                                 std::uint32_t out_k, void* stream);

/// Coalesced 128x4-tiled BF16 [M, K] -> packed NVFP4 [M, K/2] + 128x4 swizzled UE4M3 scales
/// for cuBLASLt NVFP4 (`VEC16_UE4M3`), with constant `inv_g_a` (row-independent!).
void launch_quant_fp4_swz_tiled(const void* x_bf16, void* q_out, void* s_swz_out,
                                std::uint32_t M, std::uint32_t K, float inv_g_a, void* stream);

/// Coalesced 128x4-tiled fused `silu(gu[:, 0:I]) * (gu[:, I:2*I] * up_ratio)` -> packed NVFP4 +
/// 128x4 swizzled UE4M3 scales for cuBLASLt NVFP4 `down_proj`.
void launch_silu_mul_quant_fp4_swz_tiled(const void* gu_bf16, void* q_out, void* s_swz_out,
                                         std::uint32_t M, std::uint32_t I, float up_ratio,
                                         float inv_g_a, void* stream);

/// Static-scale BF16 [M, K] -> E4M3 FP8 [M, K] (`q = e4m3(x * inv_scale)`, row-independent!).
void launch_quant_fp8_static(const void* x_bf16, void* q_out, std::uint32_t M, std::uint32_t K,
                             float inv_scale, void* stream);

/// Row-invariant deterministic (`splitK=1`, fixed algo per `(N, K, bucket)`) cuBLASLt NVFP4 GEMM:
/// `out[M, N] = alpha * (act_fp4 @ w_fp4^T)` with `128x4` swizzled `VEC16_UE4M3` scales.
bool launch_cublaslt_nvfp4_gemm(const void* act_fp4, const void* act_sf, const void* w_fp4,
                                const void* w_sf, float alpha, void* out_bf16, std::uint32_t M,
                                std::uint32_t N, std::uint32_t K, void* stream);

/// Row-invariant deterministic (`splitK=1`, fixed algo per `(N, K, bucket)`) cuBLASLt FP8 GEMM:
/// `out[M, N] = alpha * (act_fp8 @ w_fp8^T)` with scalar FP32 scales (`SCALAR_32F`).
bool launch_cublaslt_fp8_gemm(const void* act_fp8, const void* w_fp8, const float* d_w_scale,
                              const float* d_a_scale, float alpha, void* out_bf16, std::uint32_t M,
                              std::uint32_t N, std::uint32_t K, void* stream);

/// Custom W4A4 / W4A8 MLP fused gate+up+SiLU on transposed `[K/2, N]` weights.
void launch_w4a4_gate_up_silu(const void* x_bf16, const void* gate_w, const void* gate_s,
                              float gate_s2, const void* up_w, const void* up_s, float up_s2,
                              void* out_bf16, void* scratch_codes, void* scratch_scales,
                              std::uint32_t M, std::uint32_t N, std::uint32_t K, int num_sms,
                              PrecisionMode prec, void* stream);

/// Custom W4A4 / W4A8 projection on transposed `[K/2, N]` weights.
void launch_w4a4_nvfp4(const void* x_bf16, const void* w, const void* s, float s2, void* out_bf16,
                       void* scratch_codes, void* scratch_scales, std::uint32_t M, std::uint32_t N,
                       std::uint32_t K, int num_sms, PrecisionMode prec, void* stream);

/// Custom W8A8 projection on transposed `[K, N]` FP8 weights + `[N/128]` FP32 scales.
void launch_w8a8_fp8t(const void* x_bf16, const void* w_t, const void* scale_t, void* out_bf16,
                      void* scratch_codes, void* scratch_scales, std::uint32_t M, std::uint32_t N,
                      std::uint32_t K, int num_sms, void* stream);

/// Same as `launch_w8a8_fp8t` when `scratch_codes` (E4M3 `[M, K]`) and `scratch_scales` (FP32 `[M]`)
/// were already quantized by a fused preceding norm kernel (skips `dl_quant_fp8`!).
void launch_w8a8_fp8t_prequant(const void* aq_fp8, const float* ag_f32, const void* w_t,
                               const void* scale_t, void* out_bf16, std::uint32_t M,
                               std::uint32_t N, std::uint32_t K, int num_sms, void* stream);

// ── GDN (Gated DeltaNet) Kernels (kernels_gdn.cu) ────────────────────────────

/// Fused GDN `in_proj_ba` + `beta = sigmoid(b)`, `gate = exp(-exp(A_log) * softplus(a + dt_bias))`.
void launch_gdn_ba_gates(const void* x_bf16, const void* ba_w_bf16, const float* a_log,
                         const float* dt_bias, float* gate_beta_out, std::uint32_t M,
                         std::uint32_t K, std::uint32_t nv, std::uint32_t vheads_per_group,
                         void* stream);

/// Multi-stream varlen causal conv1d + SiLU (`d_conv=4`). Null entries in `init_ptrs` zero-init;
/// null entries in `state_ptrs` skip final state writeback.
void launch_gdn_conv1d_varlen(float* const* state_ptrs, const float* const* init_ptrs,
                              const void* input_bf16, const void* weight_bf16, void* output_bf16,
                              const int* cu_seqlens, std::uint32_t dim, std::uint32_t d_conv,
                              std::uint32_t input_stride, std::uint32_t output_stride,
                              std::uint32_t batch_size, std::uint32_t max_len, void* stream);

/// Variant reading 3-tap BF16 conv history directly from compressed FP8 packs.
void launch_gdn_conv1d_varlen_bf16_init(float* const* state_ptrs,
                                        const void* const* init_bf16_3tap_ptrs,
                                        const void* input_bf16, const void* weight_bf16,
                                        void* output_bf16, const int* cu_seqlens, std::uint32_t dim,
                                        std::uint32_t d_conv, std::uint32_t input_stride,
                                        std::uint32_t output_stride, std::uint32_t batch_size,
                                        std::uint32_t max_len, void* stream);

/// Fused chunked tensor-core GDN recurrence. Null entries in `h_init_ptrs` zero-init in registers;
/// null entries in `h_state_ptrs` skip final-chunk S update and 3 MiB H writeback!
void launch_gdn_chunk_tc(float* const* h_state_ptrs, const float* const* h_init_ptrs,
                         const void* qkv_bf16, const float* gate_beta_f32, void* output_bf16,
                         const int* cu_seqlens, std::uint32_t batch_size, std::uint32_t nk,
                         std::uint32_t nv, std::uint32_t kd, std::uint32_t vd, void* stream);

/// Variant reading per-head FP8 E4M3 `h_init` directly from compressed packs (zero unpack copy!).
void launch_gdn_chunk_tc_fp8_init(float* const* h_state_ptrs,
                                  const unsigned char* const* h_init_fp8_ptrs,
                                  const float* const* h_init_scale_ptrs, const void* qkv_bf16,
                                  const float* gate_beta_f32, void* output_bf16,
                                  const int* cu_seqlens, std::uint32_t batch_size, std::uint32_t nk,
                                  std::uint32_t nv, std::uint32_t kd, std::uint32_t vd,
                                  void* stream);

// ── Full-Attention Kernels (kernels_attn.cu) ─────────────────────────────────

/// Fused QKV-gate split + offset-from-1 Q/K RMSNorm + 1D/3D interleaved MRoPE + paged KV scatter.
/// Replaces 5 separate launches and 4 full DRAM round-trips per full-attention layer!
void launch_fused_attn_qkv_norm_mrope_cache(
    const void* qkv_bf16, const void* q_norm_w, const void* k_norm_w,
    const std::uint32_t* pos_t, const std::uint32_t* pos_h, const std::uint32_t* pos_w,
    const std::int64_t* slot_mapping, void* q_out, void* gate_out, void* k_cache, void* v_cache,
    std::uint32_t num_tokens, std::uint32_t nq, std::uint32_t nkv, std::uint32_t hd,
    std::uint32_t rotary_dim, float theta, float eps, std::uint32_t block_size, void* stream);

/// Batched copy of `num_rows` (`r = S % 16`) prefix tokens from `src_blocks[i]` to `dst_blocks[i]`
/// in both `k_cache` and `v_cache` (enables tail-replay elimination!).
void launch_copy_kv_partial_blocks(void* k_cache, void* v_cache, const int* src_blocks,
                                   const int* dst_blocks, const int* row_counts,
                                   std::uint32_t num_copies, std::uint32_t nkv, std::uint32_t hd,
                                   std::uint32_t block_size, void* stream);

/// GQA-packed 128-row FlashAttention-2 with `prefix_bidir` (`state_end`). Automatically uses
/// cached TMA `CUtensorMap` descriptors on `k_cache`/`v_cache` when `block_size == 16`.
void launch_prefill_paged_rows128_gqa(const void* q_bf16, const void* k_cache, const void* v_cache,
                                      std::uint32_t total_kv_blocks, void* out_bf16,
                                      const int* const* block_table_ptrs, std::uint32_t batch_size,
                                      const int* cu_seqlens, const int* kv_lens,
                                      const int* state_end, const int* pack_streams,
                                      std::uint32_t max_q_len, std::uint32_t nq, std::uint32_t nkv,
                                      std::uint32_t hd, std::uint32_t block_size, float inv_sqrt_d,
                                      void* stream);

// ── Elementwise, Norm & Readout Kernels (kernels_elem.cu) ────────────────────

/// Offset-from-1 RMSNorm `(1 + w)` across `rows` contiguous rows of width `dim`.
void launch_rms_norm_offset(const void* input_bf16, const void* weight_bf16, void* output_bf16,
                            std::uint32_t rows, std::uint32_t dim, float eps, void* stream);

/// Register-resident `hidden += src; output = rms_norm_offset(hidden, w)` (zero dead residual write!).
void launch_residual_add_rms_norm(void* hidden_bf16, const void* src_bf16, const void* weight_bf16,
                                  void* output_bf16, std::uint32_t rows, std::uint32_t dim,
                                  float eps, void* stream);

/// Register-resident `hidden += src; normed -> NVFP4 codes + 128x4 swizzled scales` (zero BF16
/// `d_normed_` write when `opt_normed_bf16 == nullptr`!). Requires `dim == 5120`.
void launch_residual_add_rms_norm_quant_fp4_swz(void* hidden_bf16, const void* src_bf16,
                                                const void* weight_bf16, void* opt_normed_bf16,
                                                void* q_out, void* s_swz_out, std::uint32_t rows,
                                                std::uint32_t dim, float eps, float inv_g_a,
                                                void* stream);

/// Register-resident `hidden += src; output = rms_norm_offset(hidden, w)` + per-token dynamic FP8 quant.
void launch_residual_add_rms_norm_quant_fp8_dyn(void* hidden_bf16, const void* src_bf16,
                                                const void* weight_bf16, void* opt_normed_bf16,
                                                void* q_fp8_out, float* ag_out, std::uint32_t rows,
                                                std::uint32_t dim, float eps, void* stream);

/// Fused GDN gated RMSNorm (`w * silu(z)`) + per-token dynamic FP8 quant (skips BF16 write + `dl_quant_fp8`!).
void launch_gated_rms_norm_quant_fp8_dyn(const void* input_bf16, const void* gate_bf16,
                                         const void* weight_bf16, void* q_fp8_out, float* ag_out,
                                         std::uint32_t head_dim, float eps,
                                         std::uint32_t input_stride, std::uint32_t gate_stride,
                                         std::uint32_t heads, std::uint32_t tokens, void* stream);

/// Fused GDN gated RMSNorm (`w * silu(z)`) directly into NVFP4 + 128x4 swizzled UE4M3 scales!
void launch_gated_rms_norm_quant_fp4_swz(const void* input_bf16, const void* gate_bf16,
                                         const void* weight_bf16, void* q_out, void* s_swz_out,
                                         std::uint32_t head_dim, float eps,
                                         std::uint32_t input_stride, std::uint32_t gate_stride,
                                         std::uint32_t heads, std::uint32_t tokens, float inv_g_a,
                                         void* stream);

/// Plain `hidden += src` in BF16 (vectorized `uint4`).
void launch_bf16_residual_add(void* residual_bf16, const void* src_bf16, std::uint32_t total_elems,
                              void* stream);

/// GDN gated RMSNorm (`w * silu(z)`).
void launch_gated_rms_norm_prefill(const void* input_bf16, const void* gate_bf16,
                                   const void* weight_bf16, void* output_bf16,
                                   std::uint32_t head_dim, float eps, std::uint32_t input_stride,
                                   std::uint32_t gate_stride, std::uint32_t heads,
                                   std::uint32_t tokens, void* stream);

/// Vectorized `uint4` attention output sigmoid gate multiply `out = attn_out * sigmoid(gate)`.
void launch_sigmoid_gate_mul(const void* attn_bf16, const void* gate_bf16, void* out_bf16,
                             std::uint32_t total_elems, void* stream);

/// Fused `attn_out * sigmoid(gate)` directly into NVFP4 + 128x4 swizzled scales!
void launch_sigmoid_gate_mul_quant_fp4_swz(const void* attn_bf16, const void* gate_bf16,
                                           void* q_out, void* s_swz_out, std::uint32_t rows,
                                           std::uint32_t K, float inv_g_a, void* stream);

/// Gather embeddings `out[t, :] = embed_table[token_ids[t], :]`.
void launch_embed_gather(const void* embed_bf16, const std::uint32_t* token_ids, void* out_bf16,
                         std::uint32_t num_tokens, std::uint32_t hidden_size, void* stream);

/// Splice merged vision rows `out_hidden[dst_rows[i], :] = vision_rows[i, :]`.
void launch_splice_vision_rows(void* hidden_bf16, const void* vision_bf16,
                               const std::uint32_t* dst_rows, std::uint32_t num_rows,
                               std::uint32_t hidden_size, void* stream);

/// Gather selected rows `out[i, :] = src[row_indices[i], :]`.
void launch_gather_rows(const void* src_bf16, const std::uint32_t* row_indices, void* out_bf16,
                        std::uint32_t num_rows, std::uint32_t hidden_size, void* stream);

/// Exact FP32 GPU readout dot product: for each `(branch, opt)` pair, computes
/// `logits_out[i] = dot(normed_bf16[branch_of[i], :], readout_f32[code_idx[i], :])`.
void launch_gpu_readout_logits(const void* normed_bf16, const float* readout_f32,
                               const std::uint32_t* branch_of, const std::uint32_t* code_idx,
                               float* logits_out, std::uint32_t total_pairs,
                               std::uint32_t hidden_size, void* stream);

// ── FP8 Pack Store Kernels (kernels_pack.cu) ─────────────────────────────────

/// Compress one GDN layer's head state `h` (FP32 -> FP8 E4M3 + per-head F32 scale)
/// and 4-tap conv state (FP32 -> 3-tap BF16) directly into a UMA PackEntry slab.
void launch_save_pack_gdn_fp8(const float* h_f32, const float* conv_f32, unsigned char* h_fp8,
                              float* h_scale, void* conv_bf16, std::uint32_t nv, std::uint32_t vd,
                              std::uint32_t kd, std::uint32_t conv_dim, void* stream);

/// Save one full-attention layer's paged BF16 K/V for `num_tokens` prefix tokens into flat FP8 E4M3.
void launch_save_pack_kv_fp8(const void* k_cache, const void* v_cache, const int* block_table,
                             unsigned char* k_fp8, unsigned char* v_fp8, float* k_scale,
                             float* v_scale, std::uint32_t num_tokens, std::uint32_t nkv,
                             std::uint32_t block_size, void* stream);

/// Unpack flat FP8 K/V from a UMA PackEntry into paged BF16 `k_cache`/`v_cache` starting at `base_block`.
void launch_unpack_pack_kv_fp8(const unsigned char* k_fp8, const unsigned char* v_fp8,
                               const float* k_scale, const float* v_scale, void* k_cache,
                               void* v_cache, int base_block, std::uint32_t num_tokens,
                               std::uint32_t nkv, std::uint32_t block_size, void* stream);

#endif  // GLITTER_HAS_CUDA

}  // namespace glitter::sparkscore
