#pragma once

#include <cstddef>
#include <cstdint>

#if GLITTER_HAS_CUDA
#include <cuda_runtime.h>
#endif

namespace glitter::kernels::ltx25_enc {

#if GLITTER_HAS_CUDA

bool nvfp4_cublaslt_available();
void release_cublas_workspace() noexcept;

bool gemm_bf16_tn(const void* in_bf16, const void* w_bf16, void* out_bf16, int m, int n, int k,
                  cudaStream_t stream, const void* bias_bf16 = nullptr);

void launch_quantize_bf16_to_nvfp4_swizzled(const void* in_bf16, std::uint8_t* out_fp4,
                                            std::uint8_t* out_sf_swz, int m, int k,
                                            cudaStream_t stream);

bool gemm_nvfp4_tn_prequant(const std::uint8_t* act_fp4, const std::uint8_t* act_sf_swz,
                            const void* w_fp4, const std::uint8_t* w_sf_swz, float alpha_scale,
                            void* out_bf16, int m, int n, int k, cudaStream_t stream,
                            const void* bias_bf16 = nullptr);

// RMSNorm: out[r, c] = x[r, c] * rsqrt(mean(x[r, :]^2) + eps) * (w_opt ? w_opt[c] : 1.0f)
void launch_rmsnorm_bf16(const void* x, const void* w_opt, void* out, int rows, int dim, float eps,
                         cudaStream_t stream);

// Gemma-4 split-half RoPE in-place on [seq, num_heads, head_dim] BF16.
// cos_half/sin_half: [seq, head_dim / 2] float32.
void launch_gemma4_rope_bf16(void* x, const float* cos_half, const float* sin_half, int seq,
                             int num_heads, int head_dim, cudaStream_t stream);

// Gemma-4 causal GQA attention (supports head_dim=256 16q/8kv and head_dim=512 16q/1kv, scale=1.0).
void launch_gemma4_causal_attn_bf16(const void* q, const void* k, const void* v, void* out, int seq,
                                    int h_q, int h_kv, int head_dim, float scale,
                                    cudaStream_t stream);

// Gemma-4 GeGLU: out[i] = gelu_tanh(gate[i]) * up[i]
void launch_gemma4_geglu_bf16(const void* gate, const void* up, void* out, int n,
                              cudaStream_t stream);

// dst[i] = (dst[i] + add_opt[i]) * (scalar_opt ? scalar_opt[0] : 1.0f)
void launch_resid_scale_bf16(void* dst, const void* add_opt, const void* scalar_opt, int n,
                             cudaStream_t stream);

// FeatureExtractorV2: per-token RMSNorm of h_bf16[seq, dim] written into
// dst_concat[t, layer_idx * dim .. (layer_idx + 1) * dim - 1]
void launch_pack_normed_layer_bf16(const void* h_bf16, void* dst_concat, int seq, int dim,
                                   int layer_idx, int num_layers, float eps, cudaStream_t stream);

// LTX-2.5 1D Connector: full-dim RMSNorm + Split-RoPE in-place on [seq, dim] BF16.
// rope_cs: [seq, dim / 2] float2 (cos, sin).
void launch_conn_rmsnorm_splitrope_bf16(void* x, const void* norm_w, const float* rope_cs, int seq,
                                        int dim, int num_heads, int head_dim, float eps,
                                        cudaStream_t stream);

// LTX-2.5 1D Connector: bidirectional multi-head attention (seq=1024, d=128 or d=64, scale=1/sqrt(d)).
void launch_conn_bidir_attn_bf16(const void* q, const void* k, const void* v, void* out, int seq,
                                 int num_heads, int head_dim, cudaStream_t stream);

// LTX-2.5 1D Connector: out[t, h, d] = attn_out[t, h, d] * (2.0 * sigmoid(gate_logits[t, h]))
void launch_conn_head_gate_bf16(const void* attn_out, const void* gate_logits, void* out, int seq,
                                int num_heads, int head_dim, cudaStream_t stream);

// Connector FFN GELU(tanh-approx): out[i] = gelu_tanh(x[i])
void launch_gelu_tanh_bf16(const void* x, void* out, int n, cudaStream_t stream);

#endif  // GLITTER_HAS_CUDA

}  // namespace glitter::kernels::ltx25_enc
