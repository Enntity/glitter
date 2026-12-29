// SPDX-License-Identifier: Apache-2.0
#pragma once

#include <cstddef>
#include <cstdint>

#if GLITTER_HAS_CUDA
#include <cuda_runtime.h>

namespace glitter::kernels::atd {

/// Register a persistent device workspace for ATD's cuBLAS handle so GEMMs remain 100%
/// allocation-free and CUDA-Graph capture-safe.
void set_atd_cublas_workspace(void* ws, std::size_t bytes);
/// Clear ATD's cuBLAS workspace binding if it matches `ws` (called before freeing scratch slab).
void clear_atd_cublas_workspace(void* ws) noexcept;

/// In-graph GPU 32-frame 400-pt STFT + Slaney 128-mel log10 + 300-frame causal ring pack to
/// `[3, 128, 100]` BF16 (`mel_meta_dev[0] = ring_write_start`, `mel_meta_dev[1] = n_valid_frames`).
void launch_atd_stft_mel_pack_bf16(const float* pcm_5360, const float* hann_win_400,
                                   const float* cos_201x400, const float* sin_201x400,
                                   const float* fb_128x201, const int* fb_lo_128,
                                   const int* fb_hi_128, float* mel_ring_300x128,
                                   const int* mel_meta_dev, float floor_val, float norm_offset,
                                   float inv_norm_scale, void* mel_bf16_out, cudaStream_t stream);

/// One-time load-time Conv1 weight padding: `[C_out, 9]` -> `[C_out, 16]` (zero-padded for 16B TC alignment).
void launch_pad_conv1_w_k9_to_k16_bf16(const void* w_k9, void* w_k16, int C_out,
                                       cudaStream_t stream);

/// One-time load-time Conv2d weight layout transform: `[C_out, C_in, 3, 3]` -> `[C_out, 3, 3, C_in]`.
void launch_transpose_conv_w_oihw_to_ohwi_bf16(const void* w_oihw, void* w_ohwi, int C_out,
                                               int C_in, cudaStream_t stream);

/// Stride-2, pad-1, 3x3 NHWC im2col: `[B, H_in, W_in, C_in]` -> `[B * H_out * W_out, K_out]`
/// (`K_out = 16` zero-padded when `C_in == 1`, else `9 * C_in`).
void launch_im2col_nhwc_s2_bf16(const void* x_nhwc, void* col_bf16, int B, int H_in, int W_in,
                                int C_in, cudaStream_t stream);

/// Fused in-place bias + exact GELU: `y[r, m] = gelu(y[r, m] + bias[m])`.
void launch_add_bias_gelu_rows_bf16(void* y_bf16, const void* bias_bf16, int rows, int M,
                                    cudaStream_t stream);

/// Fused residual add (+ optional bias): `dst[r, m] += x[r, m] [+ bias[m]]`.
void launch_add_bias_residual_rows_bf16(void* dst_res_bf16, const void* x_bf16,
                                        const void* bias_bf16, int rows, int M,
                                        cudaStream_t stream);

/// Permute NHWC `[B, F, T, C]` -> `[B * T, C * F]` BF16 for `conv_out` linear projection.
void launch_permute_nhwc_to_bt_cf_bf16(const void* x_nhwc, void* out, int B, int F, int T, int C,
                                       cudaStream_t stream);

/// Vectorized LayerNorm (mean + variance) with bias: `[rows, hidden]` BF16.
void launch_layernorm_bf16(const void* x, const void* w, const void* b, void* out, int rows,
                           int hidden, float eps, cudaStream_t stream);

/// Exact GELU activation in-place: `x[i] = 0.5 * x * (1 + erf(x / sqrt(2)))`.
void launch_gelu_inplace_bf16(void* x, int n, cudaStream_t stream);

/// Interleaved complex RoPE (precomputed `[seq_len, head_dim/2]` cos/sin tables) +
/// causal sliding-window `[win_left, win_right]` MHA over `[seq_len, num_heads, head_dim]` BF16.
/// Uses a zero-smem, zero-barrier 1-warp-per-head register kernel when `head_dim == 64`.
void launch_audio_rope_mha_bf16(const void* q_in, const void* k_in, const void* v_in,
                                const float* rope_cos, const float* rope_sin, void* out,
                                int seq_len, int num_heads, int head_dim, int win_left,
                                int win_right, cudaStream_t stream);

/// Assemble 8-token chunk embeddings `[8, hidden]` BF16:
///   rows `[0, 1, 6, 7]` gathered from `embed_special[token_rows[i], :]`,
///   rows `[2, 3, 4, 5]` copied from `audio_emb[0..3, :]`.
void launch_assemble_chunk_embeds_bf16(const std::int32_t* token_rows, const void* embed_special,
                                       const void* audio_emb, void* out, int hidden,
                                       cudaStream_t stream);

/// Vectorized zero-centered RMSNorm: `norm_out = (x + res_in) * rsqrt(mean(v^2) + eps) * (1 + w)`.
void launch_zero_rmsnorm_bf16(const void* x, const void* res_in, const void* weight, void* norm_out,
                              void* res_out, int rows, int hidden, float eps, cudaStream_t stream);

/// Fused GDN causal conv1d (d_conv=4) + SiLU + per-head L2-norm on Q & K.
void launch_gdn_conv1d_silu_l2norm_bf16(float* conv_state, const void* qkv_in, const void* conv_w,
                                        void* qkv_out, int seq_len, int num_k_heads,
                                        int num_v_heads, int head_dim, cudaStream_t stream);

/// Fused single-weight-read GDN `in_proj_a` + `in_proj_b` BF16 GEMV + gate & beta (rows <= 8).
void launch_gdn_ab_gate_beta_bf16(const void* x_bf16, const void* w_a_bf16, const void* w_b_bf16,
                                  const float* a_log_f32, const float* dt_bias_f32, float* gate_out,
                                  float* beta_out, int rows, int num_v_heads, int hidden,
                                  cudaStream_t stream);

/// Register-resident coalesced GDN recurrence (`k_dim = v_dim = 128`).
void launch_gdn_recurrence_bf16(float* h_state, const void* qkv_smooth, const float* gate_f32,
                                const float* beta_f32, void* y_out, int seq_len, int num_k_heads,
                                int num_v_heads, int head_dim, cudaStream_t stream);

/// Plain-weight per-head RMSNorm * SiLU(z).
void launch_gdn_gated_rmsnorm_bf16(const void* y_bf16, const void* z_bf16, const void* norm_w_bf16,
                                   void* out_bf16, int seq_len, int num_v_heads, int head_dim,
                                   float eps, cudaStream_t stream);

/// FullAttn Q/Gate split + zero-centered Q/K norm + partial rotate-half RoPE (precomputed
/// `rope_inv_freq` + device `pos_start_dev` for CUDA Graph compatibility) + Paged KV append.
void launch_fullattn_qkv_rope_paged_bf16(const void* q_gate_interleaved, const void* k_in,
                                         const void* v_in, const void* q_norm_w,
                                         const void* k_norm_w, const float* rope_inv_freq,
                                         void* q_out, void* gate_out, std::byte* kv_pool_base,
                                         std::size_t page_bytes, std::size_t v_offset_in_page,
                                         const std::uint32_t* block_table_dev, int tokens_per_page,
                                         int rows, const int* pos_start_dev, int num_q_heads,
                                         int num_kv_heads, int head_dim, int rotary_dim, float eps,
                                         cudaStream_t stream);

/// FullAttn Split-K + 32-Query-Shared-KV Paged Causal GQA (`kSplits = 16`, cooperative SMEM
/// single-read KV tile across all 8 rows x 4 Q-heads + dynamic `*pos_start_dev` for CUDA Graph)
/// with fused `sigmoid(gate)` multiply.
/// - `split_o_f32`:  `[16, 8, num_q_heads, head_dim]` FP32 workspace (2.0 MiB for 16x256)
/// - `split_ml_f32`: `[16, 8, num_q_heads, 2]` FP32 workspace (16 KiB)
inline constexpr int kAtdAttnSplits = 16;

void launch_fullattn_paged_gqa_gated_bf16(const void* q_in, const void* gate_in,
                                          const std::byte* kv_pool_base, std::size_t page_bytes,
                                          std::size_t v_offset_in_page,
                                          const std::uint32_t* block_table_dev, int tokens_per_page,
                                          float* split_o_f32, float* split_ml_f32,
                                          void* attn_out, int rows, const int* pos_start_dev,
                                          int num_q_heads, int num_kv_heads, int head_dim,
                                          cudaStream_t stream);

/// cuBLAS BF16 Tensor Core GEMM (`Y[rows, M] = X[rows, K] * W[M, K]^T [+ bias]`).
void launch_bf16_linear_cublas(const void* x_bf16, const void* w_bf16, const void* bias_bf16,
                               void* y_bf16, int rows, int M, int K, cudaStream_t stream);

/// Single-weight-read 8-row vectorized BF16 GEMV (`Y[8, M] = X[8, K] * W[M, K]^T [+ bias]`).
void launch_bf16_gemv_8rows_bf16(void* out_bf16, const void* x_bf16, const void* w_bf16,
                                 const void* bias_bf16, int M, int K, cudaStream_t stream);

/// Fused single-weight-read 8-row BF16 SwiGLU (`Y[8, M] = silu(X*Wg^T) * (X*Wu^T)`).
void launch_bf16_gemv_swiglu_8rows_bf16(void* out_bf16, const void* x_bf16,
                                        const void* gate_w_bf16, const void* up_w_bf16, int M,
                                        int K, cudaStream_t stream);

/// Multi-row SM121 NVFP4 GEMV specialized for ATD shapes (`rows=4, 8, 13, 39` -> single-pass 8/13).
void launch_nvfp4_gemv_atd_bf16(void* out_bf16, const void* x_bf16, const std::uint8_t* w_packed,
                                const std::uint8_t* w_scales, float tensor_scale,
                                const void* bias_bf16, int rows, int M, int K,
                                cudaStream_t stream);

/// Fused single-weight-read 8-row SM121 NVFP4 SwiGLU (`Y[8, M] = silu(X*Wg^T) * (X*Wu^T)`).
void launch_nvfp4_gemv_swiglu_8rows_bf16(void* out_bf16, const void* x_bf16,
                                         const std::uint8_t* gw, const std::uint8_t* gs, float gs2,
                                         const std::uint8_t* uw, const std::uint8_t* us, float us2,
                                         int M, int K, cudaStream_t stream);

/// Compute 8-way turn logits in FP32 from final hidden vector `[hidden]` BF16 and tied
/// `embed_special[0..7, hidden]` BF16.
void launch_turn_logits_f32(const void* h_last_bf16, const void* turn_head_bf16,
                            float* logits_f32_out, int num_classes, int hidden,
                            cudaStream_t stream);

}  // namespace glitter::kernels::atd

#endif  // GLITTER_HAS_CUDA
