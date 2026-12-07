// SPDX-License-Identifier: Apache-2.0
#include "kernels_sparkscore.hpp"

#include <cuda_runtime.h>
#include <mutex>

#include "kernels/pdl_launch.cuh"
#include "kernels/gdn_chunk_tc.cu"
#include "kernels/gdn_ba_gates_prefill.cu"

namespace glitter::sparkscore {

namespace {

constexpr std::uint32_t kGdnChunkSmem = 99328;

void ensure_gdn_smem_attrs() {
  static std::once_flag once;
  std::call_once(once, []() {
    cudaFuncSetAttribute(gdn_chunk_tc_prefill, cudaFuncAttributeMaxDynamicSharedMemorySize,
                         static_cast<int>(kGdnChunkSmem));
    cudaFuncSetAttribute(gdn_chunk_tc_prefill_fp8_init, cudaFuncAttributeMaxDynamicSharedMemorySize,
                         static_cast<int>(kGdnChunkSmem));
  });
}

}  // namespace

void launch_gdn_ba_gates(const void* x_bf16, const void* ba_w_bf16, const float* a_log,
                         const float* dt_bias, float* gate_beta_out, std::uint32_t M,
                         std::uint32_t K, std::uint32_t nv, std::uint32_t vheads_per_group,
                         void* stream) {
  if (M == 0) return;
  auto s = static_cast<cudaStream_t>(stream);
  const std::uint32_t N = 2 * nv;
  if (M >= 640 && (N % 48 == 0)) {
    dim3 grid(N / 48, (M + 31) / 32, 1);
    pdl_launch(gdn_ba_gates_prefill, grid, dim3(128), 0, s,
               static_cast<const __nv_bfloat16*>(x_bf16),
               static_cast<const __nv_bfloat16*>(ba_w_bf16), a_log, dt_bias, gate_beta_out, M, N,
               K, K, N, nv, vheads_per_group);
  } else {
    dim3 grid(N / 32, (M + 15) / 16, 1);
    pdl_launch(gdn_ba_gates_prefill_small, grid, dim3(128), 0, s,
               static_cast<const __nv_bfloat16*>(x_bf16),
               static_cast<const __nv_bfloat16*>(ba_w_bf16), a_log, dt_bias, gate_beta_out, M, N,
               K, K, N, nv, vheads_per_group);
  }
}

void launch_gdn_conv1d_varlen(float* const* state_ptrs, const float* const* init_ptrs,
                              const void* input_bf16, const void* weight_bf16, void* output_bf16,
                              const int* cu_seqlens, std::uint32_t dim, std::uint32_t d_conv,
                              std::uint32_t input_stride, std::uint32_t output_stride,
                              std::uint32_t batch_size, std::uint32_t max_len, void* stream) {
  if (batch_size == 0 || max_len == 0) return;
  auto s = static_cast<cudaStream_t>(stream);
  dim3 grid((dim + 31) / 32, (max_len + 63) / 64, batch_size);
  dim3 block(32, 8, 1);
  pdl_launch(gdn_chunk_tc_conv1d_varlen, grid, block, 0, s, state_ptrs, init_ptrs,
             static_cast<const __nv_bfloat16*>(input_bf16),
             static_cast<const __nv_bfloat16*>(weight_bf16), static_cast<const float*>(nullptr),
             static_cast<__nv_bfloat16*>(output_bf16), cu_seqlens, dim, d_conv, input_stride,
             output_stride, batch_size);
}

void launch_gdn_conv1d_varlen_bf16_init(float* const* state_ptrs,
                                        const void* const* init_bf16_3tap_ptrs,
                                        const void* input_bf16, const void* weight_bf16,
                                        void* output_bf16, const int* cu_seqlens, std::uint32_t dim,
                                        std::uint32_t d_conv, std::uint32_t input_stride,
                                        std::uint32_t output_stride, std::uint32_t batch_size,
                                        std::uint32_t max_len, void* stream) {
  if (batch_size == 0 || max_len == 0) return;
  auto s = static_cast<cudaStream_t>(stream);
  dim3 grid((dim + 31) / 32, (max_len + 63) / 64, batch_size);
  dim3 block(32, 8, 1);
  pdl_launch(gdn_chunk_tc_conv1d_varlen_bf16_init, grid, block, 0, s, state_ptrs,
             reinterpret_cast<const __nv_bfloat16* const*>(init_bf16_3tap_ptrs),
             static_cast<const __nv_bfloat16*>(input_bf16),
             static_cast<const __nv_bfloat16*>(weight_bf16), static_cast<const float*>(nullptr),
             static_cast<__nv_bfloat16*>(output_bf16), cu_seqlens, dim, d_conv, input_stride,
             output_stride, batch_size);
}

void launch_gdn_chunk_tc(float* const* h_state_ptrs, const float* const* h_init_ptrs,
                         const void* qkv_bf16, const float* gate_beta_f32, void* output_bf16,
                         const int* cu_seqlens, std::uint32_t batch_size, std::uint32_t nk,
                         std::uint32_t nv, std::uint32_t kd, std::uint32_t vd, void* stream) {
  if (batch_size == 0) return;
  ensure_gdn_smem_attrs();
  auto s = static_cast<cudaStream_t>(stream);
  const std::uint32_t key_dim = nk * kd;
  const std::uint32_t conv_dim = key_dim * 2 + nv * vd;
  const auto* qkv = static_cast<const __nv_bfloat16*>(qkv_bf16);
  dim3 grid(vd / 64, nv, batch_size);
  pdl_launch(gdn_chunk_tc_prefill, grid, dim3(256), kGdnChunkSmem, s,
             reinterpret_cast<float*>(const_cast<float**>(h_state_ptrs)), qkv, qkv + key_dim,
             qkv + key_dim * 2, gate_beta_f32, gate_beta_f32 + nv,
             static_cast<__nv_bfloat16*>(output_bf16), batch_size, 0u, nk, nv, conv_dim, conv_dim,
             nv * 2, 1u, cu_seqlens, 1u, h_init_ptrs);
}

void launch_gdn_chunk_tc_fp8_init(float* const* h_state_ptrs,
                                  const unsigned char* const* h_init_fp8_ptrs,
                                  const float* const* h_init_scale_ptrs, const void* qkv_bf16,
                                  const float* gate_beta_f32, void* output_bf16,
                                  const int* cu_seqlens, std::uint32_t batch_size, std::uint32_t nk,
                                  std::uint32_t nv, std::uint32_t kd, std::uint32_t vd,
                                  void* stream) {
  if (batch_size == 0) return;
  ensure_gdn_smem_attrs();
  auto s = static_cast<cudaStream_t>(stream);
  const std::uint32_t key_dim = nk * kd;
  const std::uint32_t conv_dim = key_dim * 2 + nv * vd;
  const auto* qkv = static_cast<const __nv_bfloat16*>(qkv_bf16);
  dim3 grid(vd / 64, nv, batch_size);
  pdl_launch(gdn_chunk_tc_prefill_fp8_init, grid, dim3(256), kGdnChunkSmem, s,
             reinterpret_cast<float*>(const_cast<float**>(h_state_ptrs)), qkv, qkv + key_dim,
             qkv + key_dim * 2, gate_beta_f32, gate_beta_f32 + nv,
             static_cast<__nv_bfloat16*>(output_bf16), batch_size, 0u, nk, nv, conv_dim, conv_dim,
             nv * 2, 1u, cu_seqlens, 1u, h_init_fp8_ptrs, h_init_scale_ptrs);
}

}  // namespace glitter::sparkscore
