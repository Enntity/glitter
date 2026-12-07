#include "kernels_inkling.hpp"

#include <cuda_runtime.h>

#include "kernels/dense_gemv_bf16.cu"
#undef BLOCK_SIZE
#undef N_PER_BLOCK
#undef WARP_SIZE
#include "kernels/moe_topk_sigmoid.cu"
#undef BLOCK_SIZE
#undef WARP_SIZE
#include "kernels/moe_permute.cu"
#include "kernels/inkling2_moe_decode.cu"

namespace glitter::inkling {

void detail_launch_quant_fp4(const void* x_bf16, void* xq, void* xs, float* xo, std::uint32_t rows,
                             std::uint32_t K, void* stream);
void detail_launch_moe_fused_gate_up_fp4(const void* xq, const void* xs, const float* xo,
                                         const void* w13, const void* w13_s, const float* w13_s2,
                                         void* aq, void* as_, float* ao, float* partial,
                                         std::uint32_t* done, const int* offsets,
                                         const std::uint32_t* tiles, const int* sorted_rows,
                                         std::uint32_t two_inter, std::uint32_t hidden,
                                         float gate_softcap, float up_softcap, int num_sms,
                                         void* stream);
void detail_launch_moe_tiles(const int* offsets, std::uint32_t* tiles, std::uint32_t num_experts,
                             std::uint32_t* done, std::uint32_t done_len, void* stream);
void detail_launch_moe_gemm_w4a4(const void* aq, const void* as_, const float* ao, const void* w,
                                 const void* ws, const float* ws2, void* y_bf16, const int* offsets,
                                 const std::uint32_t* tiles, std::uint32_t N, std::uint32_t K,
                                 std::uint32_t m_tiles, void* stream);
void detail_launch_moe_bm256(const void* xq, const void* xs, const float* xo, const void* w13,
                             const void* w13_s, const float* w13_s2, const void* w2,
                             const void* w2_s, const float* w2_s2, void* aq, void* as_,
                             void* y_bf16, const int* offsets, const std::uint32_t* tiles,
                             const int* sorted_rows, std::uint32_t hidden, std::uint32_t inter,
                             std::uint32_t m_tiles, float gate_softcap, float up_softcap,
                             void* stream);

void detail_launch_dense_gemv_bf16(const void* x_bf16, const void* w_bf16, void* y_bf16,
                                   std::uint32_t N, std::uint32_t K, void* stream) {
  auto s = static_cast<cudaStream_t>(stream);
  dense_gemv_bf16<<<(N + 3) / 4, 256, 0, s>>>(
      static_cast<const __nv_bfloat16*>(x_bf16), static_cast<const __nv_bfloat16*>(w_bf16),
      static_cast<__nv_bfloat16*>(y_bf16), N, K);
}

void detail_launch_dense_gemv_bf16_f32(const void* x_bf16, const void* w_bf16, float* y_f32,
                                       std::uint32_t N, std::uint32_t K, void* stream) {
  auto s = static_cast<cudaStream_t>(stream);
  dense_gemv_bf16_fp32out<<<(N + 3) / 4, 256, 0, s>>>(
      static_cast<const __nv_bfloat16*>(x_bf16), static_cast<const __nv_bfloat16*>(w_bf16), y_f32,
      N, K);
}

void launch_moe_route(const float* logits_f32, const float* bias_f32, std::uint32_t* ids_out,
                      float* weights_out, std::uint32_t rows, std::uint32_t num_experts,
                      std::uint32_t top_k, float route_scale, void* stream) {
  if (rows == 0) return;
  auto s = static_cast<cudaStream_t>(stream);
  moe_topk_sigmoid_batched_f32<<<rows, 256, 0, s>>>(logits_f32, bias_f32, ids_out, weights_out,
                                                    num_experts, top_k, 1u, route_scale);
}

void launch_moe_nvfp4(const void* x_bf16, const void* w13_u8, const void* w13_s,
                      const float* w13_s2, const void* w2_u8, const void* w2_s, const float* w2_s2,
                      const std::uint32_t* expert_ids, const float* weights, void* out_bf16,
                      void* act_scratch, void* y_scratch, void* gu_scratch, void* sort_scratch,
                      std::uint32_t rows, std::uint32_t top_k, std::uint32_t hidden,
                      std::uint32_t inter, std::uint32_t num_experts, float gate_softcap,
                      float up_softcap, int num_sms, void* stream) {
  if (rows == 0) return;
  auto s = static_cast<cudaStream_t>(stream);
  if (rows == 1) {
    dim3 gu_grid((inter + 7) / 8, top_k, 1);
    inkling2_moe_gate_up_nvfp4<<<gu_grid, 256, 0, s>>>(
        static_cast<const __nv_bfloat16*>(x_bf16), static_cast<const unsigned char*>(w13_u8),
        static_cast<const unsigned char*>(w13_s), w13_s2, reinterpret_cast<const int*>(expert_ids),
        static_cast<__nv_bfloat16*>(act_scratch), inter, hidden, top_k, gate_softcap, up_softcap);
    dim3 dn_grid((hidden + 31) / 32, top_k, 1);
    inkling2_moe_down_nvfp4<<<dn_grid, 256, 0, s>>>(
        static_cast<const __nv_bfloat16*>(act_scratch), static_cast<const unsigned char*>(w2_u8),
        static_cast<const unsigned char*>(w2_s), w2_s2, reinterpret_cast<const int*>(expert_ids),
        static_cast<__nv_bfloat16*>(y_scratch), hidden, inter, top_k);
    dim3 cb_grid((hidden + 255) / 256, 1, 1);
    inkling2_moe_combine<<<cb_grid, 256, 0, s>>>(
        static_cast<const __nv_bfloat16*>(y_scratch), weights,
        static_cast<__nv_bfloat16*>(out_bf16), hidden, top_k, hidden);
    return;
  }
  if (rows < 16) {
    // Grouped verify MoE (rows=2..15): sort expert slots so each unique active expert's weights
    // are read ONCE across all verify rows instead of up to 8x!
    const std::uint32_t te = rows * top_k;
    auto* sb = static_cast<unsigned char*>(sort_scratch);
    int* sorted_rows = reinterpret_cast<int*>(sb);
    int* sorted_experts = sorted_rows + te;
    int* offsets = sorted_experts + te;
    int* to_perm = offsets + (num_experts + 1);

    moe_sort_by_expert<<<1, 256, 0, s>>>(expert_ids, sorted_rows, sorted_experts, offsets, to_perm,
                                         te, num_experts, top_k);
    dim3 ggu_grid((inter + (INK_GU_WARPS * INK_GR_TILES) - 1u) / (INK_GU_WARPS * INK_GR_TILES),
                  num_experts, 1u);
    inkling2_moe_grouped_gate_up_nvfp4<<<ggu_grid, 256, 0, s>>>(
        static_cast<const __nv_bfloat16*>(x_bf16), static_cast<const unsigned char*>(w13_u8),
        static_cast<const unsigned char*>(w13_s), w13_s2, sorted_rows, offsets,
        static_cast<__nv_bfloat16*>(act_scratch), inter, hidden, gate_softcap, up_softcap);
    dim3 gdn_grid((hidden + (INK_DN_ROWS * INK_GR_TILES) - 1u) / (INK_DN_ROWS * INK_GR_TILES),
                  num_experts, 1u);
    inkling2_moe_grouped_down_nvfp4<<<gdn_grid, 256, 0, s>>>(
        static_cast<const __nv_bfloat16*>(act_scratch), static_cast<const unsigned char*>(w2_u8),
        static_cast<const unsigned char*>(w2_s), w2_s2, offsets,
        static_cast<__nv_bfloat16*>(y_scratch), hidden, inter);
    moe_unpermute_reduce_indexed<<<rows, 256, 0, s>>>(
        static_cast<const __nv_bfloat16*>(y_scratch), static_cast<__nv_bfloat16*>(out_bf16),
        to_perm, weights, hidden, rows, top_k);
    return;
  }

  // Prefill grouped W4A4 NVFP4 path (rows >= 16)
  const std::uint32_t te = rows * top_k;
  auto* sb = static_cast<unsigned char*>(sort_scratch);
  int* sorted_rows = reinterpret_cast<int*>(sb);
  int* sorted_experts = sorted_rows + te;
  int* offsets = sorted_experts + te;
  int* to_perm = offsets + (num_experts + 1);
  auto* tiles = reinterpret_cast<std::uint32_t*>(to_perm + te);

  moe_sort_by_expert<<<1, 256, 0, s>>>(expert_ids, sorted_rows, sorted_experts, offsets, to_perm,
                                       te, num_experts, top_k);

  const std::uint32_t m_tiles = (te + 127) / 128 + num_experts;
  const bool use_bm256 = (rows >= 256u) && ((inter % 128u) == 0u) && ((hidden % 256u) == 0u);

  // Quantize x [rows, hidden] into NVFP4 (staged in y_scratch, overwritten later by down GEMM)
  auto* yb = static_cast<unsigned char*>(y_scratch);
  void* xq = yb;
  void* xs = yb + static_cast<std::size_t>(rows) * (hidden / 2);
  auto* xo = reinterpret_cast<float*>(static_cast<unsigned char*>(xs) +
                                      static_cast<std::size_t>(rows) * (hidden / 16));
  detail_launch_quant_fp4(x_bf16, xq, xs, xo, rows, hidden, stream);

  // Quantized SwiGLU output staged in act_scratch
  auto* ab = static_cast<unsigned char*>(act_scratch);
  void* aq = ab;
  void* as_ = ab + static_cast<std::size_t>(te) * (inter / 2);

  if (use_bm256) {
    // High-throughput barrier-free BM=128 x BN=256 STAGES=2 MoE prefill (zero spills, 120 regs)
    detail_launch_moe_tiles(offsets, tiles, num_experts, nullptr, 0u, stream);
    detail_launch_moe_bm256(xq, xs, xo, w13_u8, w13_s, w13_s2, w2_u8, w2_s, w2_s2, aq, as_,
                            y_scratch, offsets, tiles, sorted_rows, hidden, inter, m_tiles,
                            gate_softcap, up_softcap, stream);
  } else {
    auto* gub = static_cast<unsigned char*>(gu_scratch);
    float* partial = reinterpret_cast<float*>(gub);
    auto* done = reinterpret_cast<std::uint32_t*>(
        gub + static_cast<std::size_t>(m_tiles) * (2 * inter / 128) * 128 * sizeof(float));
    auto* ao = reinterpret_cast<float*>(static_cast<unsigned char*>(as_) +
                                        static_cast<std::size_t>(te) * (inter / 16));

    detail_launch_moe_tiles(offsets, tiles, num_experts, done, m_tiles + 1, stream);
    detail_launch_moe_fused_gate_up_fp4(xq, xs, xo, w13_u8, w13_s, w13_s2, aq, as_, ao, partial,
                                        done, offsets, tiles, sorted_rows, 2 * inter, hidden,
                                        gate_softcap, up_softcap, num_sms, stream);
    detail_launch_moe_gemm_w4a4(aq, as_, ao, w2_u8, w2_s, w2_s2, y_scratch, offsets, tiles, hidden,
                                inter, m_tiles, stream);
  }

  moe_unpermute_reduce_indexed<<<rows, 256, 0, s>>>(
      static_cast<const __nv_bfloat16*>(y_scratch), static_cast<__nv_bfloat16*>(out_bf16), to_perm,
      weights, hidden, rows, top_k);
}

}  // namespace glitter::inkling
