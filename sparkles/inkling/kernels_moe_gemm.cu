#include <cstdint>
#include <cuda_runtime.h>

#include "kernels/inkling2_moe_gemm.cu"

namespace glitter::inkling {

void detail_launch_dense_w4a16(const void* x_bf16, const void* w_u8, const void* s_u8, float scale2,
                               void* out_bf16, std::uint32_t rows, std::uint32_t N, std::uint32_t K,
                               void* stream) {
  auto s = static_cast<cudaStream_t>(stream);
  dim3 grid(N / 64, (rows + 63) / 64, 1);
  inkling2_dense_gemm_w4a16<<<grid, 128, 0, s>>>(
      static_cast<const __nv_bfloat16*>(x_bf16), static_cast<const unsigned char*>(w_u8),
      static_cast<const unsigned char*>(s_u8), scale2, static_cast<__nv_bfloat16*>(out_bf16), rows,
      N, K);
}

void detail_launch_dense_w4a4(const void* xq, const void* xs, const float* xo, const void* w_u8,
                              const void* s_u8, float scale2, void* out_bf16, std::uint32_t rows,
                              std::uint32_t N, std::uint32_t K, void* stream) {
  auto s = static_cast<cudaStream_t>(stream);
  const std::uint32_t m_tiles = (rows + 127) / 128;
  const std::uint32_t n_tiles = N / 128;
  inkling2_dense_gemm_w4a4<<<m_tiles * n_tiles, 256, 0, s>>>(
      static_cast<const unsigned char*>(xq), static_cast<const unsigned char*>(xs), xo,
      static_cast<const unsigned char*>(w_u8), static_cast<const unsigned char*>(s_u8), scale2,
      static_cast<__nv_bfloat16*>(out_bf16), rows, N, K);
}

void detail_launch_moe_tiles(const int* offsets, std::uint32_t* tiles, std::uint32_t num_experts,
                             std::uint32_t* done, std::uint32_t done_len, void* stream) {
  auto s = static_cast<cudaStream_t>(stream);
  const std::uint32_t threads = ((num_experts + 31) / 32) * 32;
  inkling2_moe_tiles<<<1, threads, 0, s>>>(offsets, reinterpret_cast<int*>(tiles), num_experts,
                                           reinterpret_cast<int*>(done), done_len);
}

void detail_launch_moe_gemm_w4a4(const void* aq, const void* as_, const float* ao, const void* w,
                                 const void* ws, const float* ws2, void* y_bf16, const int* offsets,
                                 const std::uint32_t* tiles, std::uint32_t N, std::uint32_t K,
                                 std::uint32_t m_tiles, void* stream) {
  auto s = static_cast<cudaStream_t>(stream);
  dim3 grid((N + 127) / 128, m_tiles, 1);
  inkling2_moe_gemm_w4a4<<<grid, 256, 0, s>>>(
      static_cast<const unsigned char*>(aq), static_cast<const unsigned char*>(as_), ao,
      static_cast<const unsigned char*>(w), static_cast<const unsigned char*>(ws), ws2,
      static_cast<__nv_bfloat16*>(y_bf16), offsets, reinterpret_cast<const int*>(tiles), nullptr, N,
      K);
}

}  // namespace glitter::inkling
