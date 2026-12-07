#pragma once

#include <cstddef>
#include <cstdint>

#if GLITTER_HAS_CUDA
#include <cuda_runtime.h>

namespace glitter::kernels {

/// Copy embedding row `embed_bf16[token_id, :]` into `out_bf16[hidden]`.
void launch_embed_lookup_bf16(void* out_bf16, const void* embed_bf16, std::uint32_t token_id,
                              int hidden, cudaStream_t stream);

/// Vectorized BF16 RMSNorm (128-bit loads, warp-shuffle reduction).
/// Works for both full-hidden RMSNorm (`rows=1, hidden=H`) and per-head QK-RMSNorm
/// (`rows=num_heads, hidden=head_dim`).
void launch_rmsnorm_bf16(void* out_bf16, const void* x_bf16, const void* weight_bf16, int rows,
                         int hidden, float eps, cudaStream_t stream);

/// SM121 bandwidth-roofline single-token decode GEMV:
///   y = (W_nvfp4 * x_bf16) * tensor_scale [+ bias_bf16].
/// - `out_bf16`:     [M] BF16
/// - `x_bf16`:       [K] BF16 (K must be a multiple of 16)
/// - `w_packed_u8`:  [M, K / 2] packed NVFP4_E2M1 (2 nibbles/byte, low nibble first)
/// - `w_scales_fp8`: [M, K / 16] FP8_E4M3 per-block-16 microscales
/// - `bias_bf16`:    optional [M] BF16 bias (nullptr if none)
void launch_nvfp4_gemv_bf16(void* out_bf16, const void* x_bf16, const std::uint8_t* w_packed_u8,
                            const std::uint8_t* w_scales_fp8, float tensor_scale,
                            const void* bias_bf16, int M, int K, cudaStream_t stream);

/// Multi-row NVFP4 GEMV (`rows >= 1`): batches up to 4 rows per weight read for fast prefill.
/// - `out_bf16`: [rows, M] BF16
/// - `x_bf16`:   [rows, K] BF16
void launch_nvfp4_gemv_rows_bf16(void* out_bf16, const void* x_bf16,
                                 const std::uint8_t* w_packed_u8,
                                 const std::uint8_t* w_scales_fp8, float tensor_scale,
                                 const void* bias_bf16, int rows, int M, int K,
                                 cudaStream_t stream);

/// Fused single-token NVFP4 SwiGLU MLP up-projection:
///   `out[m] = silu((W_gate[m,:] * x) * s_gate) * ((W_up[m,:] * x) * s_up)`.
void launch_nvfp4_gemv_swiglu_bf16(void* out_bf16, const void* x_bf16,
                                   const std::uint8_t* gate_w, const std::uint8_t* gate_s,
                                   float gate_s2, const std::uint8_t* up_w,
                                   const std::uint8_t* up_s, float up_s2, int M, int K,
                                   cudaStream_t stream);

/// Vectorized BF16 GEMV: y = W_bf16[M, K] * x_bf16[K] [+ bias_bf16].
/// Used for lossless tied `lm_head` and small precision-sensitive projections.
void launch_bf16_gemv_bf16(void* out_bf16, const void* x_bf16, const void* w_bf16,
                           const void* bias_bf16, int M, int K, cudaStream_t stream);

/// Multi-row BF16 GEMV: out[r, M] = W_bf16[M, K] * x[r, K] [+ bias_bf16].
/// Batches up to 4 rows per weight read so B=2 CFG and prefill stay bandwidth-bound.
void launch_bf16_gemv_rows_bf16(void* out_bf16, const void* x_bf16, const void* w_bf16,
                                const void* bias_bf16, int rows, int M, int K,
                                cudaStream_t stream);

/// Fused multi-row BF16 SwiGLU MLP up-projection (`rows >= 1`):
///   `out[r, m] = silu(W_gate[m,:] * x[r,:]) * (W_up[m,:] * x[r,:])`.
void launch_bf16_gemv_swiglu_rows_bf16(void* out_bf16, const void* x_bf16, const void* gate_w_bf16,
                                       const void* up_w_bf16, int rows, int M, int K,
                                       cudaStream_t stream);

/// NeoX half-split RoPE applied in-place to Q [num_q_heads, head_dim] and K [num_kv_heads, head_dim].
void launch_rope_qk_inplace_bf16(void* q_bf16, void* k_bf16, int num_q_heads, int num_kv_heads,
                                 int head_dim, int pos, float rope_theta, cudaStream_t stream);

/// Write one token's K and V vectors into Glitter's global shared KvPagePool.
/// Page layout: first half holds K [tokens_per_page, kv_elems], second half holds V.
void launch_paged_kv_append_bf16(std::byte* kv_pool_base, std::size_t page_bytes,
                                 std::uint32_t page_id, std::uint32_t token_slot_in_page,
                                 const void* k_bf16, const void* v_bf16, int num_kv_heads,
                                 int head_dim, std::size_t v_offset_in_page_bytes,
                                 cudaStream_t stream);

/// Single-token Paged GQA Attention reading directly from Glitter's global shared KvPagePool.
/// Supports arbitrary heterogeneous KV head counts & head dims via uniform physical pages.
void launch_paged_gqa_attn_bf16(void* out_bf16, const void* q_bf16, const std::byte* kv_pool_base,
                                std::size_t page_bytes, std::size_t v_offset_in_page_bytes,
                                const std::uint32_t* block_table_dev, int tokens_per_page,
                                int seq_len, int num_q_heads, int num_kv_heads, int head_dim,
                                cudaStream_t stream);

/// Fused SwiGLU activation: out[i] = silu(gate[i]) * up[i].
void launch_silu_mul_bf16(void* out_bf16, const void* gate_bf16, const void* up_bf16, int n,
                          cudaStream_t stream);

/// In-place BF16 residual add: dst[i] += src[i].
void launch_add_inplace_bf16(void* dst_bf16, const void* src_bf16, int n, cudaStream_t stream);

/// Argmax over BF16 logits[vocab], writing winning token ID to `out_token_id_dev`.
void launch_argmax_bf16(std::uint32_t* out_token_id_dev, const void* logits_bf16, int vocab_size,
                        cudaStream_t stream);

/// Convert BF16 hidden state [n] into an L2-normalized FP32 embedding vector [n].
void launch_l2_norm_f32_from_bf16(float* out_f32, const void* x_bf16, int n, cudaStream_t stream);

/// Streaming 128-bit copy probe returning achieved GB/s (read + write) on GB10 LPDDR5X.
double benchmark_bandwidth_gbps(void* dst, const void* src, std::size_t bytes, int iters,
                                cudaStream_t stream);

/// Benchmark NVFP4 block-16 GEMV throughput returning (elapsed_us_per_call, effective_gbps).
struct GemvBenchResult {
  double latency_us{0.0};
  double effective_gbps{0.0};
};

GemvBenchResult benchmark_nvfp4_gemv(int M, int K, int iters, cudaStream_t stream);

}  // namespace glitter::kernels

#endif  // GLITTER_HAS_CUDA
