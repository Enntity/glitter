#pragma once

#include <cstddef>
#include <cstdint>

#include "glitter/tiles.hpp"

#if GLITTER_HAS_CUDA
#include <cuda_runtime.h>
#endif

namespace glitter::kernels::qwen_image {

#if GLITTER_HAS_CUDA

// ---------------------------------------------------------------------------
// SM121 cuBLASLt BF16 + NVFP4 (CUDA_R_4F_E2M1 + VEC16_UE4M3) GEMM engine
// ---------------------------------------------------------------------------
bool nvfp4_cublaslt_available();
void release_cublas_workspace() noexcept;

// BF16 TN GEMM: out[M, N] = in[M, K] @ w[N, K]^T (+ optional bias[N]).
bool gemm_bf16_tn(const void* in_bf16, const void* w_bf16, void* out_bf16, int m, int n, int k,
                  cudaStream_t stream, const void* bias_bf16 = nullptr);

// Dynamic per-block-16 BF16 -> NVFP4 E2M1 + swizzled 128x4 UE4M3 scales (hardware SM121 cvt).
void launch_quantize_bf16_to_nvfp4_swizzled(const void* in_bf16, std::uint8_t* out_fp4,
                                            std::uint8_t* out_sf_swz, int m, int k,
                                            cudaStream_t stream);

// NVFP4 TN GEMM with pre-quantized activations & pre-swizzled 128x4 weight scales:
// out_bf16[M, N] = alpha * (act_fp4[M, K] @ w_fp4[N, K]^T) (+ optional bias_bf16[N]).
bool gemm_nvfp4_tn_prequant(const std::uint8_t* act_fp4, const std::uint8_t* act_sf_swz,
                            const void* w_fp4, const std::uint8_t* w_sf_swz, float w_scale2,
                            void* out_bf16, int m, int n, int k, cudaStream_t stream,
                            const void* bias_bf16 = nullptr);

// ---------------------------------------------------------------------------
// Norms, AdaLN, Activations, Residuals
// ---------------------------------------------------------------------------
void launch_rmsnorm_bf16(const void* x, const void* w, void* out, int rows, int dim, float eps,
                         bool zero_centered, cudaStream_t stream);

void launch_layernorm_bf16(const void* x, const void* w, const void* b, void* out, int rows,
                           int dim, float eps, cudaStream_t stream);

// DiT block modulated LayerNorm: LN(x) * (1 + scale), with separate scale_prefix (row < prefix_len)
// and scale_target (row >= prefix_len).
void launch_dit_adaln_scale_bf16(const void* x, const void* scale_prefix, const void* scale_target,
                                 void* out, int rows, int prefix_len, int dim, float eps,
                                 cudaStream_t stream);

// DiT gated residual: out = x + y * gate, with separate gate_prefix / gate_target.
void launch_dit_gated_residual_bf16(const void* x, const void* y, const void* gate_prefix,
                                    const void* gate_target, void* out, int rows, int prefix_len,
                                    int dim, cudaStream_t stream);

// Apply tanh in-place to gate modulation rows [rows, dim].
void launch_tanh_inplace_bf16(void* x, int n, cudaStream_t stream);

void launch_silu_bf16(const void* x, void* out, int n, cudaStream_t stream);
void launch_gelu_tanh_bf16(const void* x, void* out, int n, cudaStream_t stream);
void launch_gelu_exact_bf16(const void* x, void* out, int n, cudaStream_t stream);

// Fused SwiGLU on [rows, 2*hidden] -> [rows, hidden]: silu(x[:, :hidden]) * x[:, hidden:]
void launch_swiglu_fused_bf16(const void* gate_up, void* out, int rows, int hidden,
                              cudaStream_t stream);

// Split SwiGLU: out = silu(gate) * up
void launch_swiglu_split_bf16(const void* gate, const void* up, void* out, int n,
                              cudaStream_t stream);

void launch_add_inplace_bf16(void* dst, const void* addend, int n, cudaStream_t stream);

// Add DeepStack features into hidden_states at specified token indices.
void launch_add_indexed_bf16(void* hidden, const void* ds_feats, const std::int32_t* tok_indices,
                             int n_vis_toks, int dim, cudaStream_t stream);

// Gather token embeddings: out[i, :] = table[ids[i], :]
void launch_embed_gather_bf16(const void* table_bf16, const std::int32_t* ids, void* out_bf16,
                              int n_toks, int dim, cudaStream_t stream);

// ---------------------------------------------------------------------------
// RoPE + QK-Norm
// ---------------------------------------------------------------------------
// Qwen3-VL ViT: split [N, 3*H*D] QKV -> Q, K, V [N, H, D] + split-half 2D RoPE (cos/sin [N, D/2]).
void launch_vit_split_qkv_rope_bf16(const void* qkv, const float* cos_half, const float* sin_half,
                                    void* q_out, void* k_out, void* v_out, int n_toks,
                                    int num_heads, int head_dim, cudaStream_t stream);

// Qwen3-VL-8B LLM: per-head RMSNorm + split-half MRoPE in-place on Q [N, Hq, D] and K [N, Hkv, D].
void launch_qwen3_qk_norm_mrope_bf16(void* q, void* k, const void* q_norm_w, const void* k_norm_w,
                                     const float* cos_half, const float* sin_half, int n_toks,
                                     int h_q, int h_kv, int head_dim, float eps,
                                     cudaStream_t stream);

// Qwen-Image-2.1 DiT: per-head RMSNorm + INTERLEAVED pair RoPE (EmbedND) in-place on Q and K.
// `cos_half` and `sin_half` have shape [n_toks, head_dim / 2].
void launch_dit_qk_norm_rope_interleaved_bf16(void* q, void* k, const void* q_norm_w,
                                              const void* k_norm_w, const float* cos_half,
                                              const float* sin_half, int n_toks, int num_heads,
                                              int head_dim, float eps, cudaStream_t stream);

// ---------------------------------------------------------------------------
// FlashAttention (Online Softmax, FP32 Accum)
// ---------------------------------------------------------------------------
// General FlashAttention supporting:
//  - GQA (`h_q` >= `h_kv`, e.g., 32/8 for Qwen3-VL, 32/32 for DiT, 16/16 for ViT)
//  - Bidirectional (`causal=false, seg_end=nullptr`) — ViT & DiT cached steps 1..7!
//  - Causal (`causal=true, seg_end=nullptr`) — Qwen3-VL LLM!
//  - Block-causal (`seg_end != nullptr, seg_is_causal != nullptr`) — DiT Step 0!
//    For query row `i`, if `seg_is_causal[i] != 0`, attends to `0 <= j <= i`;
//    otherwise attends to `0 <= j < seg_end[i]`.
void launch_flash_attn_bf16(const void* q, const void* k, const void* v, void* out, int sq, int sk,
                            int h_q, int h_kv, int head_dim, bool causal,
                            const std::int32_t* seg_end, const std::uint8_t* seg_is_causal,
                            cudaStream_t stream);

// ---------------------------------------------------------------------------
// Diffusion Euler Step & VAE Latent/Image Conversions
// ---------------------------------------------------------------------------
// x = x + dt * vel (in-place BF16 or F32-master latent x_f32!)
void launch_euler_step_f32_vel_bf16(float* x_f32, const void* vel_bf16, void* x_bf16_out, int n,
                                    float dt, cudaStream_t stream);

// Take one piece out of a [channels, height, width] picture, and add a finished one to it.
void launch_cut_tile_f32(const float* whole, float* tile, int channels, const Tile& y, const Tile& x, int width,
                         int height, cudaStream_t stream);
void launch_lay_tile_f32(const float* tile, float* whole, int channels, const Tile& y, const Tile& x, int width,
                         int height, int fade, cudaStream_t stream);

// Convert VAE raw latent [1, 64, H_lat, W_lat] F32 -> normalized tokens [H_lat*W_lat, 64] BF16:
//   tok[y*W + x, c] = (z[c, y, x] - mean[c]) / std[c]
void launch_vae_latent_in_f32_to_tokens_bf16(const float* z_chw, const float* mean_64,
                                             const float* std_64, void* tok_bf16, int h_lat,
                                             int w_lat, cudaStream_t stream);

// Convert denoised latent [H_lat*W_lat, 64] F32 -> unnormalized VAE input [1, 64, H_lat, W_lat] F32:
//   z[c, y, x] = tok[y*W + x, c] * std[c] + mean[c]
void launch_vae_latent_out_f32_to_chw_f32(const float* tok_f32, const float* mean_64,
                                          const float* std_64, float* z_chw, int h_lat, int w_lat,
                                          cudaStream_t stream);

// Convert RGBA u8 [H, W, 4] -> NCHW F32 [1, 4, H, W] in [-1, 1]
void launch_rgba_u8_to_nchw_f32(const std::uint8_t* rgba_u8, float* nchw_f32, int h, int w,
                                cudaStream_t stream);

// Convert NCHW F32 [1, 4, H, W] in [-1, 1] -> RGBA u8 [H, W, 4] in [0, 255]
void launch_nchw_f32_to_rgba_u8(const float* nchw_f32, std::uint8_t* rgba_u8, int h, int w,
                                cudaStream_t stream);

#endif  // GLITTER_HAS_CUDA

}  // namespace glitter::kernels::qwen_image
