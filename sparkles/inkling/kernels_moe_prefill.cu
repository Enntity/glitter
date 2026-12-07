#include <algorithm>
#include <cstdint>
#include <cuda_runtime.h>

#include "kernels/inkling2_moe_prefill.cu"

namespace glitter::inkling {

void detail_launch_quant_fp4(const void* x_bf16, void* xq, void* xs, float* xo, std::uint32_t rows,
                             std::uint32_t K, void* stream) {
  auto s = static_cast<cudaStream_t>(stream);
  inkling2_quant_fp4<<<(rows + 3) / 4, 128, 0, s>>>(
      static_cast<const __nv_bfloat16*>(x_bf16), static_cast<unsigned char*>(xq),
      static_cast<unsigned char*>(xs), xo, rows, K);
}

void detail_launch_moe_fused_gate_up_fp4(const void* xq, const void* xs, const float* xo,
                                         const void* w13, const void* w13_s, const float* w13_s2,
                                         void* aq, void* as_, float* ao, float* partial,
                                         std::uint32_t* done, const int* offsets,
                                         const std::uint32_t* tiles, const int* sorted_rows,
                                         std::uint32_t two_inter, std::uint32_t hidden,
                                         float gate_softcap, float up_softcap, int num_sms,
                                         void* stream) {
  auto s = static_cast<cudaStream_t>(stream);
  const std::uint32_t ctas = static_cast<std::uint32_t>(std::max(18, 2 * num_sms));
  inkling2_moe_fused_gate_up_fp4<<<ctas, 256, 0, s>>>(
      static_cast<const unsigned char*>(xq), static_cast<const unsigned char*>(xs), xo,
      static_cast<const unsigned char*>(w13), static_cast<const unsigned char*>(w13_s), w13_s2,
      static_cast<unsigned char*>(aq), static_cast<unsigned char*>(as_), ao, partial,
      reinterpret_cast<int*>(done), offsets, reinterpret_cast<const int*>(tiles), sorted_rows,
      two_inter, hidden, gate_softcap, up_softcap);
}

}  // namespace glitter::inkling
