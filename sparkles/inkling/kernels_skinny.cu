#include "kernels_inkling.hpp"

#include <cuda_runtime.h>

#include "kernels/skinny_mma.cu"

namespace glitter::inkling {

void launch_skinny_w4a16(const void* x_bf16, std::uint32_t rows, std::uint32_t K,
                         std::uint32_t c_stride, const void* w0, const void* s0, float s2_0,
                         void* out0, std::uint32_t n0, const void* w1, const void* s1, float s2_1,
                         void* out1, std::uint32_t n1, void* stream) {
  if (rows == 0 || n0 == 0) return;
  auto s = static_cast<cudaStream_t>(stream);
  const auto* A = static_cast<const __nv_bfloat16*>(x_bf16);
  const auto* P0 = static_cast<const unsigned char*>(w0);
  const auto* S0 = static_cast<const unsigned char*>(s0);
  auto* C0 = static_cast<__nv_bfloat16*>(out0);
  const auto* P1 = static_cast<const unsigned char*>(w1);
  const auto* S1 = static_cast<const unsigned char*>(s1);
  auto* C1 = static_cast<__nv_bfloat16*>(out1);

  const std::uint32_t tiles = (n0 + 15u) / 16u + (n1 > 0u ? (n1 + 15u) / 16u : 0u);
  for (std::uint32_t first = 0; first < rows; first += 16u) {
    const std::uint32_t chunk = (rows - first < 16u) ? (rows - first) : 16u;
    const auto* A_off = A + static_cast<std::size_t>(first) * K;
    auto* C0_off = C0 + static_cast<std::size_t>(first) * c_stride;
    auto* C1_off = (C1 && n1 > 0u) ? (C1 + static_cast<std::size_t>(first) * c_stride) : nullptr;
    if (chunk <= 8u) {
      if (K == 2304u) {
        skinny_w4a16_t1_k2304<<<tiles, 9 * 32, 0, s>>>(
            A_off, chunk, K, c_stride, P0, S0, s2_0, C0_off, n0, P1, S1, s2_1, C1_off, n1);
      } else if (K == 3072u) {
        skinny_w4a16_t1_k3072<<<tiles, 6 * 32, 0, s>>>(
            A_off, chunk, K, c_stride, P0, S0, s2_0, C0_off, n0, P1, S1, s2_1, C1_off, n1);
      } else {
        skinny_w4a16_t1<<<tiles, SK_WARPS * 32, 0, s>>>(
            A_off, chunk, K, c_stride, P0, S0, s2_0, C0_off, n0, P1, S1, s2_1, C1_off, n1);
      }
    } else {
      skinny_w4a16_t2<<<tiles, SK_WARPS * 32, 0, s>>>(
          A_off, chunk, K, c_stride, P0, S0, s2_0, C0_off, n0, P1, S1, s2_1, C1_off, n1);
    }
  }
}

}  // namespace glitter::inkling
