// SPDX-License-Identifier: Apache-2.0
#include "dflash2_qwen4.hpp"
#include "kernels_sparkqwen.hpp"
#include "pdl_launch.cuh"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <cuda_bf16.h>
#include <cuda_fp8.h>
#include <cuda_runtime.h>

// Scope Atlas DFlash2 kernels to unique symbol names so libsparkle_sparkqwen and
// libsparkle_inkling never collide when loaded simultaneously.
#define dflash2_grouped_dynamic_causal_conv q4_dflash2_grouped_dynamic_causal_conv
#include "kernels/dflash2_conv.cu"
#undef dflash2_grouped_dynamic_causal_conv

#define DF2_SEL_CONF 1
#define dflash2_candidate_selector q4_dflash2_candidate_selector
#define dflash2_selector_topk q4_dflash2_selector_topk
#define dflash2_selector_walk q4_dflash2_selector_walk
#define dflash2_selector_walk_ranks q4_dflash2_selector_walk_ranks
#define dflash2_candidate_selector_batched q4_dflash2_candidate_selector_batched
#define dflash2_candidate_selector_batched_conf q4_dflash2_candidate_selector_batched_conf
#include "kernels/dflash2_candidate_selector.cu"
#undef dflash2_candidate_selector
#undef dflash2_selector_topk
#undef dflash2_selector_walk
#undef dflash2_selector_walk_ranks
#undef dflash2_candidate_selector_batched
#undef dflash2_candidate_selector_batched_conf

// NVFP4 block quantizer + row-invariant tensor-core skinny W4A16 MMA kernels
// (symbol-scoped so libsparkle_sparkqwen and libsparkle_inkling never collide).
#include "kernels/nvfp4_block_quant.cuh"
#define skinny_w4a16_t1 q4_df2_skinny_w4a16_t1
#define skinny_w4a16_t1_k2304 q4_df2_skinny_w4a16_t1_k2304
#define skinny_w4a16_t1_k3072 q4_df2_skinny_w4a16_t1_k3072
#define skinny_w4a16_t2 q4_df2_skinny_w4a16_t2
#define skinny_w4a16_w4 q4_df2_skinny_w4a16_w4
#define skinny_w4a16_w8 q4_df2_skinny_w4a16_w8
#define skinny_w4a16_w16 q4_df2_skinny_w4a16_w16
#define skinny_w4a16_x8 q4_df2_skinny_w4a16_x8
#define skinny_qg_t1 q4_df2_skinny_qg_t1
#define skinny_qg_t2 q4_df2_skinny_qg_t2
#define skinny_qg_w4 q4_df2_skinny_qg_w4
#define skinny_qg_w8 q4_df2_skinny_qg_w8
#define skinny_qg_w16 q4_df2_skinny_qg_w16
#define skinny_qg_x8 q4_df2_skinny_qg_x8
#define skinny_w8a16_t1 q4_df2_skinny_w8a16_t1
#define skinny_w8a16_t2 q4_df2_skinny_w8a16_t2
#define skinny_w8a16_w4 q4_df2_skinny_w8a16_w4
#define skinny_w8a16_w8 q4_df2_skinny_w8a16_w8
#define skinny_w8a16_w16 q4_df2_skinny_w8a16_w16
#define skinny_w4a16_fast_t1 q4_df2_skinny_w4a16_fast_t1
#define skinny_w4a16_fast_t2 q4_df2_skinny_w4a16_fast_t2
#define skinny_w4a16_fast_w4 q4_df2_skinny_w4a16_fast_w4
#define skinny_w4a16_fast_w8 q4_df2_skinny_w4a16_fast_w8
#define skinny_w4a16_fast_k1_t1 q4_df2_skinny_w4a16_fast_k1_t1
#define skinny_w4a16_fast_k1_t2 q4_df2_skinny_w4a16_fast_k1_t2
#define skinny_w4a16_fast_k1_w4 q4_df2_skinny_w4a16_fast_k1_w4
#define skinny_w4a16_fast_k1_w8 q4_df2_skinny_w4a16_fast_k1_w8
#define skinny_w4a16_swiglu_fast_t1 q4_df2_skinny_w4a16_swiglu_fast_t1
#define skinny_w4a16_swiglu_fast_t2 q4_df2_skinny_w4a16_swiglu_fast_t2
#define skinny_w4a16_swiglu_fast_w4 q4_df2_skinny_w4a16_swiglu_fast_w4
#define skinny_w4a16_swiglu_fast_w8 q4_df2_skinny_w4a16_swiglu_fast_w8
#include "kernels/skinny_mma.cu"
#undef skinny_w4a16_fast_t1
#undef skinny_w4a16_fast_t2
#undef skinny_w4a16_fast_w4
#undef skinny_w4a16_fast_w8
#undef skinny_w4a16_fast_k1_t1
#undef skinny_w4a16_fast_k1_t2
#undef skinny_w4a16_fast_k1_w4
#undef skinny_w4a16_fast_k1_w8
#undef skinny_w4a16_swiglu_fast_t1
#undef skinny_w4a16_swiglu_fast_t2
#undef skinny_w4a16_swiglu_fast_w4
#undef skinny_w4a16_swiglu_fast_w8
#undef skinny_w4a16_t1
#undef skinny_w4a16_t1_k2304
#undef skinny_w4a16_t1_k3072
#undef skinny_w4a16_t2
#undef skinny_w4a16_w4
#undef skinny_w4a16_w8
#undef skinny_w4a16_w16
#undef skinny_w4a16_x8
#undef skinny_qg_t1
#undef skinny_qg_t2
#undef skinny_qg_w4
#undef skinny_qg_w8
#undef skinny_qg_w16
#undef skinny_qg_x8
#undef skinny_w8a16_t1
#undef skinny_w8a16_t2
#undef skinny_w8a16_w4
#undef skinny_w8a16_w8
#undef skinny_w8a16_w16

namespace glitter::sparkqwen {

namespace {

__global__ void q4_df2_fp8_quantize_rows_kernel(const __nv_bfloat16* __restrict__ w,
                                                unsigned char* __restrict__ w_fp8,
                                                float* __restrict__ row_scales, std::uint32_t N,
                                                std::uint32_t K) {
  const std::uint32_t n = blockIdx.x;
  if (n >= N) return;
  const auto* row = w + static_cast<std::size_t>(n) * K;
  auto* dst = w_fp8 + static_cast<std::size_t>(n) * K;

  float amax = 0.0f;
  for (std::uint32_t k = threadIdx.x; k < K; k += blockDim.x) {
    amax = fmaxf(amax, fabsf(__bfloat162float(row[k])));
  }
  __shared__ float s_max[8];
  const int lane = threadIdx.x & 31;
  const int warp = threadIdx.x >> 5;
#pragma unroll
  for (int off = 16; off > 0; off >>= 1) {
    amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, off));
  }
  if (lane == 0) s_max[warp] = amax;
  __syncthreads();
  if (warp == 0) {
    amax = (lane < 8) ? s_max[lane] : 0.0f;
#pragma unroll
    for (int off = 4; off > 0; off >>= 1) {
      amax = fmaxf(amax, __shfl_xor_sync(0xFFu, amax, off));
    }
    if (lane == 0) s_max[0] = amax;
  }
  __syncthreads();
  amax = s_max[0];
  const float scale = (amax > 1e-8f) ? (amax / 448.0f) : 1.0f;
  const float inv_scale = (amax > 1e-8f) ? (448.0f / amax) : 0.0f;
  if (threadIdx.x == 0) row_scales[n] = scale;

  for (std::uint32_t k = threadIdx.x; k < K; k += blockDim.x) {
    const float v = __bfloat162float(row[k]) * inv_scale;
    const __nv_fp8_e4m3 q(v);
    dst[k] = *reinterpret_cast<const unsigned char*>(&q);
  }
}

__device__ __forceinline__ void q4_df2_atomic_max_pos_f32(unsigned int* d_bits, float v) {
  if (!(v > 0.0f)) return;
  atomicMax(d_bits, __float_as_uint(v));
}

__global__ void q4_df2_amax_bf16_kernel(const __nv_bfloat16* __restrict__ w, std::size_t n_elems,
                                        unsigned int* __restrict__ d_amax_bits) {
  float local_max = 0.0f;
  const std::size_t n_vec = n_elems >> 3;
  const auto* wv = reinterpret_cast<const uint4*>(w);
  const std::size_t stride = static_cast<std::size_t>(gridDim.x) * blockDim.x;
  for (std::size_t i = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
       i < n_vec; i += stride) {
    const uint4 raw = wv[i];
    const auto* p = reinterpret_cast<const __nv_bfloat162*>(&raw);
#pragma unroll
    for (int g = 0; g < 4; ++g) {
      const float2 f = __bfloat1622float2(p[g]);
      local_max = fmaxf(local_max, fmaxf(fabsf(f.x), fabsf(f.y)));
    }
  }
  const int lane = threadIdx.x & 31;
  const int warp = threadIdx.x >> 5;
#pragma unroll
  for (int off = 16; off > 0; off >>= 1) {
    local_max = fmaxf(local_max, __shfl_xor_sync(0xFFFFFFFFu, local_max, off));
  }
  __shared__ float s_max[8];
  if (lane == 0) s_max[warp] = local_max;
  __syncthreads();
  if (warp == 0) {
    float v = (lane < 8) ? s_max[lane] : 0.0f;
#pragma unroll
    for (int off = 4; off > 0; off >>= 1) {
      v = fmaxf(v, __shfl_xor_sync(0xFFu, v, off));
    }
    if (lane == 0) q4_df2_atomic_max_pos_f32(d_amax_bits, v);
  }
}

__global__ void q4_df2_nvfp4_quantize_bf16_kernel(const __nv_bfloat16* __restrict__ w,
                                                  unsigned char* __restrict__ w_packed,
                                                  unsigned char* __restrict__ w_scales,
                                                  std::uint32_t N, std::uint32_t K,
                                                  float inv_scale2) {
  const std::size_t total_groups = static_cast<std::size_t>(N) * (K >> 4);
  const std::size_t gidx = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (gidx >= total_groups) return;

  const auto* src = reinterpret_cast<const uint4*>(w + gidx * 16u);
  const uint4 r0 = src[0];
  const uint4 r1 = src[1];
  const auto* p0 = reinterpret_cast<const __nv_bfloat162*>(&r0);
  const auto* p1 = reinterpret_cast<const __nv_bfloat162*>(&r1);

  float vals[16];
  float amax = 0.0f;
#pragma unroll
  for (int i = 0; i < 4; ++i) {
    const float2 f = __bfloat1622float2(p0[i]);
    vals[2 * i + 0] = f.x;
    vals[2 * i + 1] = f.y;
    amax = fmaxf(amax, fmaxf(fabsf(f.x), fabsf(f.y)));
  }
#pragma unroll
  for (int i = 0; i < 4; ++i) {
    const float2 f = __bfloat1622float2(p1[i]);
    vals[8 + 2 * i + 0] = f.x;
    vals[8 + 2 * i + 1] = f.y;
    amax = fmaxf(amax, fmaxf(fabsf(f.x), fabsf(f.y)));
  }

  Nvfp4qGrid grid{};
  const unsigned int sbyte = nvfp4q_block_scale(amax, inv_scale2, &grid);
  w_scales[gidx] = static_cast<unsigned char>(sbyte);

  unsigned int w0 = 0u, w1 = 0u;
#pragma unroll
  for (int b = 0; b < 4; ++b) {
    w0 |= (nvfp4q_pack2(vals[2 * b], vals[2 * b + 1], grid) & 0xFFu) << (8 * b);
    w1 |= (nvfp4q_pack2(vals[8 + 2 * b], vals[8 + 2 * b + 1], grid) & 0xFFu) << (8 * b);
  }
  reinterpret_cast<uint2*>(w_packed)[gidx] = make_uint2(w0, w1);
}

__global__ void q4_df2_lm_head_gather_fp8_kernel(const unsigned char* __restrict__ target_w,
                                                 const float* __restrict__ target_row_scales,
                                                 const std::uint32_t* __restrict__ hot_ids,
                                                 std::uint32_t hot_n, std::uint32_t K,
                                                 unsigned char* __restrict__ out_w,
                                                 float* __restrict__ out_scales) {
  const std::uint32_t row = blockIdx.x;
  if (row >= hot_n) return;
  const std::uint32_t gid = hot_ids[row];
  if (threadIdx.x == 0) {
    out_scales[row] = target_row_scales ? target_row_scales[gid] : 1.0f;
  }
  const std::uint32_t n16 = K >> 4;
  const auto* src = reinterpret_cast<const uint4*>(target_w + static_cast<std::size_t>(gid) * K);
  auto* dst = reinterpret_cast<uint4*>(out_w + static_cast<std::size_t>(row) * K);
  for (std::uint32_t i = threadIdx.x; i < n16; i += blockDim.x) {
    dst[i] = src[i];
  }
}

__global__ void q4_df2_lm_head_gather_amax_kernel(const void* __restrict__ target_w,
                                                  const float* __restrict__ target_row_scales,
                                                  bool target_is_fp8,
                                                  const std::uint32_t* __restrict__ hot_ids,
                                                  std::uint32_t hot_n, std::uint32_t K,
                                                  unsigned int* __restrict__ d_amax_bits) {
  const std::uint32_t row = blockIdx.x;
  if (row >= hot_n) return;
  const std::uint32_t gid = hot_ids[row];

  float local_max = 0.0f;
  if (target_is_fp8) {
    const float sc = target_row_scales ? fabsf(target_row_scales[gid]) : 1.0f;
    const auto* w_row =
        static_cast<const unsigned char*>(target_w) + static_cast<std::size_t>(gid) * K;
    const std::uint32_t n16 = K >> 4;
    const auto* wv = reinterpret_cast<const uint4*>(w_row);
    for (std::uint32_t i = threadIdx.x; i < n16; i += blockDim.x) {
      const uint4 raw = wv[i];
      const unsigned int ws[4] = {raw.x, raw.y, raw.z, raw.w};
#pragma unroll
      for (int g = 0; g < 4; ++g) {
        const unsigned int wd = ws[g];
#pragma unroll
        for (int b = 0; b < 4; ++b) {
          const float v = nvfp4q_e4m3_value((wd >> (8 * b)) & 0xFFu);
          local_max = fmaxf(local_max, fabsf(v));
        }
      }
    }
    local_max *= sc;
  } else {
    const auto* w_row =
        static_cast<const __nv_bfloat16*>(target_w) + static_cast<std::size_t>(gid) * K;
    const std::uint32_t n8 = K >> 3;
    const auto* wv = reinterpret_cast<const uint4*>(w_row);
    for (std::uint32_t i = threadIdx.x; i < n8; i += blockDim.x) {
      const uint4 raw = wv[i];
      const auto* p = reinterpret_cast<const __nv_bfloat162*>(&raw);
#pragma unroll
      for (int g = 0; g < 4; ++g) {
        const float2 f = __bfloat1622float2(p[g]);
        local_max = fmaxf(local_max, fmaxf(fabsf(f.x), fabsf(f.y)));
      }
    }
  }

  const int lane = threadIdx.x & 31;
  const int warp = threadIdx.x >> 5;
#pragma unroll
  for (int off = 16; off > 0; off >>= 1) {
    local_max = fmaxf(local_max, __shfl_xor_sync(0xFFFFFFFFu, local_max, off));
  }
  __shared__ float s_max[8];
  if (lane == 0) s_max[warp] = local_max;
  __syncthreads();
  if (warp == 0) {
    float v = (lane < 8) ? s_max[lane] : 0.0f;
#pragma unroll
    for (int off = 4; off > 0; off >>= 1) {
      v = fmaxf(v, __shfl_xor_sync(0xFFu, v, off));
    }
    if (lane == 0) q4_df2_atomic_max_pos_f32(d_amax_bits, v);
  }
}

__global__ void q4_df2_lm_head_gather_nvfp4_kernel(const void* __restrict__ target_w,
                                                   const float* __restrict__ target_row_scales,
                                                   bool target_is_fp8,
                                                   const std::uint32_t* __restrict__ hot_ids,
                                                   std::uint32_t hot_n, std::uint32_t K,
                                                   float inv_scale2,
                                                   unsigned char* __restrict__ w_packed,
                                                   unsigned char* __restrict__ w_scales) {
  const std::uint32_t groups_per_row = K >> 4;
  const std::size_t total_groups = static_cast<std::size_t>(hot_n) * groups_per_row;
  const std::size_t gidx = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (gidx >= total_groups) return;

  const std::uint32_t row = static_cast<std::uint32_t>(gidx / groups_per_row);
  const std::uint32_t grp = static_cast<std::uint32_t>(gidx % groups_per_row);
  const std::uint32_t gid = hot_ids[row];

  float vals[16];
  float amax = 0.0f;
  if (target_is_fp8) {
    const float sc = target_row_scales ? target_row_scales[gid] : 1.0f;
    const auto* w_row =
        static_cast<const unsigned char*>(target_w) + static_cast<std::size_t>(gid) * K;
    const uint4 raw = reinterpret_cast<const uint4*>(w_row)[grp];
    const unsigned int ws[4] = {raw.x, raw.y, raw.z, raw.w};
#pragma unroll
    for (int g = 0; g < 4; ++g) {
      const unsigned int wd = ws[g];
#pragma unroll
      for (int b = 0; b < 4; ++b) {
        const float v = nvfp4q_e4m3_value((wd >> (8 * b)) & 0xFFu) * sc;
        vals[4 * g + b] = v;
        amax = fmaxf(amax, fabsf(v));
      }
    }
  } else {
    const auto* w_row =
        static_cast<const __nv_bfloat16*>(target_w) + static_cast<std::size_t>(gid) * K;
    const auto* src = reinterpret_cast<const uint4*>(w_row + grp * 16u);
    const uint4 r0 = src[0];
    const uint4 r1 = src[1];
    const auto* p0 = reinterpret_cast<const __nv_bfloat162*>(&r0);
    const auto* p1 = reinterpret_cast<const __nv_bfloat162*>(&r1);
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      const float2 f = __bfloat1622float2(p0[i]);
      vals[2 * i + 0] = f.x;
      vals[2 * i + 1] = f.y;
      amax = fmaxf(amax, fmaxf(fabsf(f.x), fabsf(f.y)));
    }
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      const float2 f = __bfloat1622float2(p1[i]);
      vals[8 + 2 * i + 0] = f.x;
      vals[8 + 2 * i + 1] = f.y;
      amax = fmaxf(amax, fmaxf(fabsf(f.x), fabsf(f.y)));
    }
  }

  Nvfp4qGrid grid{};
  const unsigned int sbyte = nvfp4q_block_scale(amax, inv_scale2, &grid);
  w_scales[gidx] = static_cast<unsigned char>(sbyte);

  unsigned int w0 = 0u, w1 = 0u;
#pragma unroll
  for (int b = 0; b < 4; ++b) {
    w0 |= (nvfp4q_pack2(vals[2 * b], vals[2 * b + 1], grid) & 0xFFu) << (8 * b);
    w1 |= (nvfp4q_pack2(vals[8 + 2 * b], vals[8 + 2 * b + 1], grid) & 0xFFu) << (8 * b);
  }
  reinterpret_cast<uint2*>(w_packed)[gidx] = make_uint2(w0, w1);
}

constexpr std::uint32_t kFp8RowTile = 8u;
constexpr std::uint32_t kFp8KTile = 512u;

__global__ void q4_df2_fp8_linear_bf16_kernel(const __nv_bfloat16* __restrict__ A,
                                              const unsigned char* __restrict__ W,
                                              const float* __restrict__ row_scales,
                                              __nv_bfloat16* __restrict__ C, std::uint32_t M,
                                              std::uint32_t N, std::uint32_t K) {
  const std::uint32_t m0 = blockIdx.y * kFp8RowTile;
  const std::uint32_t mr = (M - m0 < kFp8RowTile) ? (M - m0) : kFp8RowTile;
  const int warp = threadIdx.x >> 5;
  const int lane = threadIdx.x & 31;
  const std::uint32_t n = blockIdx.x * 8u + warp;

  __shared__ __align__(16) __nv_bfloat16 s_A[kFp8RowTile][kFp8KTile];

  float acc[kFp8RowTile];
#pragma unroll
  for (std::uint32_t r = 0; r < kFp8RowTile; ++r) acc[r] = 0.0f;

  const unsigned char* wrow = (n < N) ? (W + static_cast<std::size_t>(n) * K) : nullptr;

  for (std::uint32_t k0 = 0; k0 < K; k0 += kFp8KTile) {
    const std::uint32_t kt = (K - k0 < kFp8KTile) ? (K - k0) : kFp8KTile;
    const std::uint32_t vecs_per_row = kt / 8u;
    const std::uint32_t total_vecs = mr * vecs_per_row;
    for (std::uint32_t vi = threadIdx.x; vi < total_vecs; vi += blockDim.x) {
      const std::uint32_t r = vi / vecs_per_row;
      const std::uint32_t c8 = (vi % vecs_per_row) * 8u;
      *reinterpret_cast<uint4*>(&s_A[r][c8]) =
          *reinterpret_cast<const uint4*>(A + static_cast<std::size_t>(m0 + r) * K + k0 + c8);
    }
    __syncthreads();

    if (n < N) {
      const std::uint32_t kc = static_cast<std::uint32_t>(lane) * 16u;
      if (kc + 16u <= kt) {
        const uint4 wq = *reinterpret_cast<const uint4*>(wrow + k0 + kc);
        const unsigned int words[4] = {wq.x, wq.y, wq.z, wq.w};
        float wf[16];
#pragma unroll
        for (int g = 0; g < 4; ++g) {
          const unsigned int wd = words[g];
          __nv_fp8_e4m3 f0, f1, f2, f3;
          *reinterpret_cast<unsigned char*>(&f0) = static_cast<unsigned char>(wd & 0xFFu);
          *reinterpret_cast<unsigned char*>(&f1) = static_cast<unsigned char>((wd >> 8) & 0xFFu);
          *reinterpret_cast<unsigned char*>(&f2) = static_cast<unsigned char>((wd >> 16) & 0xFFu);
          *reinterpret_cast<unsigned char*>(&f3) = static_cast<unsigned char>((wd >> 24) & 0xFFu);
          wf[4 * g + 0] = static_cast<float>(f0);
          wf[4 * g + 1] = static_cast<float>(f1);
          wf[4 * g + 2] = static_cast<float>(f2);
          wf[4 * g + 3] = static_cast<float>(f3);
        }
#pragma unroll
        for (std::uint32_t r = 0; r < kFp8RowTile; ++r) {
          if (r >= mr) break;
          const uint4 a0 = *reinterpret_cast<const uint4*>(&s_A[r][kc]);
          const uint4 a1 = *reinterpret_cast<const uint4*>(&s_A[r][kc + 8u]);
          const __nv_bfloat162* p0 = reinterpret_cast<const __nv_bfloat162*>(&a0);
          const __nv_bfloat162* p1 = reinterpret_cast<const __nv_bfloat162*>(&a1);
          float sum = acc[r];
#pragma unroll
          for (int g = 0; g < 4; ++g) {
            const float2 f = __bfloat1622float2(p0[g]);
            sum = fmaf(f.x, wf[2 * g + 0], sum);
            sum = fmaf(f.y, wf[2 * g + 1], sum);
          }
#pragma unroll
          for (int g = 0; g < 4; ++g) {
            const float2 f = __bfloat1622float2(p1[g]);
            sum = fmaf(f.x, wf[8 + 2 * g + 0], sum);
            sum = fmaf(f.y, wf[8 + 2 * g + 1], sum);
          }
          acc[r] = sum;
        }
      }
    }
    __syncthreads();
  }

  if (n < N) {
    const float sc = row_scales[n];
#pragma unroll
    for (std::uint32_t r = 0; r < kFp8RowTile; ++r) {
      if (r >= mr) break;
      float v = acc[r];
#pragma unroll
      for (int off = 16; off > 0; off >>= 1) {
        v += __shfl_down_sync(0xFFFFFFFFu, v, off);
      }
      if (lane == 0) {
        C[static_cast<std::size_t>(m0 + r) * N + n] = __float2bfloat16(v * sc);
      }
    }
  }
}

__global__ void q4_df2_bf16_linear_small_m_kernel(const __nv_bfloat16* __restrict__ A,
                                                  const __nv_bfloat16* __restrict__ W,
                                                  __nv_bfloat16* __restrict__ C, std::uint32_t M,
                                                  std::uint32_t N, std::uint32_t K) {
  const std::uint32_t m0 = blockIdx.y * kFp8RowTile;
  const std::uint32_t mr = (M - m0 < kFp8RowTile) ? (M - m0) : kFp8RowTile;
  const int warp = threadIdx.x >> 5;
  const int lane = threadIdx.x & 31;
  const std::uint32_t n = blockIdx.x * 8u + warp;

  __shared__ __align__(16) __nv_bfloat16 s_A[kFp8RowTile][256];
  float acc[kFp8RowTile];
#pragma unroll
  for (std::uint32_t r = 0; r < kFp8RowTile; ++r) acc[r] = 0.0f;

  const __nv_bfloat16* wrow = (n < N) ? (W + static_cast<std::size_t>(n) * K) : nullptr;
  for (std::uint32_t k0 = 0; k0 < K; k0 += 256u) {
    const std::uint32_t kt = (K - k0 < 256u) ? (K - k0) : 256u;
    const std::uint32_t vpr = kt / 8u;
    const std::uint32_t tot = mr * vpr;
    for (std::uint32_t vi = threadIdx.x; vi < tot; vi += blockDim.x) {
      const std::uint32_t r = vi / vpr;
      const std::uint32_t c8 = (vi % vpr) * 8u;
      *reinterpret_cast<uint4*>(&s_A[r][c8]) =
          *reinterpret_cast<const uint4*>(A + static_cast<std::size_t>(m0 + r) * K + k0 + c8);
    }
    __syncthreads();
    if (n < N) {
      const std::uint32_t kc = static_cast<std::uint32_t>(lane) * 8u;
      if (kc + 8u <= kt) {
        const uint4 wv = *reinterpret_cast<const uint4*>(wrow + k0 + kc);
        const __nv_bfloat162* wp = reinterpret_cast<const __nv_bfloat162*>(&wv);
        float2 wf[4];
#pragma unroll
        for (int g = 0; g < 4; ++g) wf[g] = __bfloat1622float2(wp[g]);
#pragma unroll
        for (std::uint32_t r = 0; r < kFp8RowTile; ++r) {
          if (r >= mr) break;
          const uint4 av = *reinterpret_cast<const uint4*>(&s_A[r][kc]);
          const __nv_bfloat162* ap = reinterpret_cast<const __nv_bfloat162*>(&av);
          float sum = acc[r];
#pragma unroll
          for (int g = 0; g < 4; ++g) {
            const float2 af = __bfloat1622float2(ap[g]);
            sum = fmaf(af.x, wf[g].x, sum);
            sum = fmaf(af.y, wf[g].y, sum);
          }
          acc[r] = sum;
        }
      }
    }
    __syncthreads();
  }
  if (n < N) {
#pragma unroll
    for (std::uint32_t r = 0; r < kFp8RowTile; ++r) {
      if (r >= mr) break;
      float v = acc[r];
#pragma unroll
      for (int off = 16; off > 0; off >>= 1) {
        v += __shfl_down_sync(0xFFFFFFFFu, v, off);
      }
      if (lane == 0) {
        C[static_cast<std::size_t>(m0 + r) * N + n] = __float2bfloat16(v);
      }
    }
  }
}

__global__ void q4_df2_rms_norm_kernel(const __nv_bfloat16* __restrict__ x,
                                       const __nv_bfloat16* __restrict__ w,
                                       __nv_bfloat16* __restrict__ y, std::uint32_t rows,
                                       std::uint32_t dim, float eps) {
  atlas_pdl_enter();
  const std::uint32_t r = blockIdx.x;
  if (r >= rows) return;
  const auto* xr = x + static_cast<std::size_t>(r) * dim;
  auto* yr = y + static_cast<std::size_t>(r) * dim;
  float ss = 0.0f;
  if ((dim & 7u) == 0u) {
    const std::uint32_t nvec = dim >> 3;
    const auto* xv = reinterpret_cast<const uint4*>(xr);
    for (std::uint32_t i = threadIdx.x; i < nvec; i += blockDim.x) {
      const uint4 raw = xv[i];
      const auto* p = reinterpret_cast<const __nv_bfloat162*>(&raw);
#pragma unroll
      for (int g = 0; g < 4; ++g) {
        const float2 f = __bfloat1622float2(p[g]);
        ss = fmaf(f.x, f.x, ss);
        ss = fmaf(f.y, f.y, ss);
      }
    }
  } else {
    for (std::uint32_t c = threadIdx.x; c < dim; c += blockDim.x) {
      const float v = __bfloat162float(xr[c]);
      ss = fmaf(v, v, ss);
    }
  }
  __shared__ float s_sum[8];
  const int lane = threadIdx.x & 31;
  const int warp = threadIdx.x >> 5;
#pragma unroll
  for (int off = 16; off > 0; off >>= 1) ss += __shfl_xor_sync(0xFFFFFFFFu, ss, off);
  if (lane == 0) s_sum[warp] = ss;
  __syncthreads();
  const int nwarps = blockDim.x >> 5;
  if (warp == 0) {
    ss = (lane < nwarps) ? s_sum[lane] : 0.0f;
#pragma unroll
    for (int off = 4; off > 0; off >>= 1) ss += __shfl_xor_sync(0xFFu, ss, off);
    if (lane == 0) s_sum[0] = rsqrtf(ss / static_cast<float>(dim) + eps);
  }
  __syncthreads();
  const float inv = s_sum[0];
  if ((dim & 7u) == 0u) {
    const std::uint32_t nvec = dim >> 3;
    const auto* xv = reinterpret_cast<const uint4*>(xr);
    const auto* wv = reinterpret_cast<const uint4*>(w);
    auto* yv = reinterpret_cast<uint4*>(yr);
    for (std::uint32_t i = threadIdx.x; i < nvec; i += blockDim.x) {
      const uint4 xraw = xv[i];
      const uint4 wraw = wv[i];
      const auto* xp = reinterpret_cast<const __nv_bfloat162*>(&xraw);
      const auto* wp = reinterpret_cast<const __nv_bfloat162*>(&wraw);
      uint4 out_v;
      auto* op = reinterpret_cast<__nv_bfloat162*>(&out_v);
#pragma unroll
      for (int g = 0; g < 4; ++g) {
        const float2 xf = __bfloat1622float2(xp[g]);
        const float2 wf = __bfloat1622float2(wp[g]);
        op[g] = __halves2bfloat162(__float2bfloat16(xf.x * inv * wf.x),
                                   __float2bfloat16(xf.y * inv * wf.y));
      }
      yv[i] = out_v;
    }
  } else {
    for (std::uint32_t c = threadIdx.x; c < dim; c += blockDim.x) {
      yr[c] = __float2bfloat16(__bfloat162float(xr[c]) * inv * __bfloat162float(w[c]));
    }
  }
}

// Fused QKV split + per-head RMSNorm (Q, K) + NeoX RoPE (Q, K) + V copy in 1 launch!
// Block = 64 threads (`head_dim / 2`), Grid = `(nq + 2*nkv, rows)`.
__global__ void q4_df2_qkv_prep_kernel(const __nv_bfloat16* __restrict__ qkv_in,
                                       const __nv_bfloat16* __restrict__ q_norm_w,
                                       const __nv_bfloat16* __restrict__ k_norm_w,
                                       __nv_bfloat16* __restrict__ q_out,
                                       __nv_bfloat16* __restrict__ k_out,
                                       __nv_bfloat16* __restrict__ v_out,
                                       const std::uint32_t* __restrict__ d_pos, std::uint32_t rows,
                                       std::uint32_t nq, std::uint32_t nkv, std::uint32_t head_dim,
                                       float theta, float eps) {
  atlas_pdl_enter();
  const std::uint32_t r = blockIdx.y;
  const std::uint32_t blk = blockIdx.x;
  const std::uint32_t j = threadIdx.x;
  const std::uint32_t half = head_dim >> 1;
  if (r >= rows || j >= half) return;

  const std::uint32_t q_dim = nq * head_dim;
  const std::uint32_t kv_dim = nkv * head_dim;
  const __nv_bfloat16* row_in = qkv_in + static_cast<std::size_t>(r) * (q_dim + 2u * kv_dim);

  if (blk >= nq + nkv) {
    const std::uint32_t h = blk - (nq + nkv);
    const __nv_bfloat16* src = row_in + q_dim + kv_dim + static_cast<std::size_t>(h) * head_dim;
    __nv_bfloat16* dst = v_out + (static_cast<std::size_t>(r) * nkv + h) * head_dim;
    dst[j] = src[j];
    dst[j + half] = src[j + half];
    return;
  }

  const bool is_q = (blk < nq);
  const std::uint32_t h = is_q ? blk : (blk - nq);
  const __nv_bfloat16* src =
      is_q ? (row_in + static_cast<std::size_t>(h) * head_dim)
           : (row_in + q_dim + static_cast<std::size_t>(h) * head_dim);
  const __nv_bfloat16* nw = is_q ? q_norm_w : k_norm_w;
  __nv_bfloat16* dst = is_q ? (q_out + (static_cast<std::size_t>(r) * nq + h) * head_dim)
                            : (k_out + (static_cast<std::size_t>(r) * nkv + h) * head_dim);

  const float x0 = __bfloat162float(src[j]);
  const float x1 = __bfloat162float(src[j + half]);
  float ss = x0 * x0 + x1 * x1;
  const int lane = static_cast<int>(j) & 31;
  const int warp = static_cast<int>(j) >> 5;
#pragma unroll
  for (int off = 16; off > 0; off >>= 1) ss += __shfl_xor_sync(0xFFFFFFFFu, ss, off);
  __shared__ float s_w[4];
  if (lane == 0) s_w[warp] = ss;
  __syncthreads();
  const int nwarps = (half + 31u) >> 5;
  float tot = 0.0f;
  for (int w = 0; w < nwarps; ++w) tot += s_w[w];
  const float inv = rsqrtf(tot / static_cast<float>(head_dim) + eps);

  const float y0 = x0 * inv * __bfloat162float(nw[j]);
  const float y1 = x1 * inv * __bfloat162float(nw[j + half]);

  const float pos = static_cast<float>(d_pos[r]);
  const float freq =
      static_cast<float>(1.0 / pow(static_cast<double>(theta),
                                   2.0 * static_cast<double>(j) / static_cast<double>(head_dim)));
  float s_val, c_val;
  __sincosf(pos * freq, &s_val, &c_val);
  dst[j] = __float2bfloat16(y0 * c_val - y1 * s_val);
  dst[j + half] = __float2bfloat16(y1 * c_val + y0 * s_val);
}

// Single-launch 5-layer context K-norm + NeoX RoPE + ring KV write directly from fused_ctx_kv!
// Block = 64 threads (`head_dim / 2`), Grid = `(5 * 2 * nkv, rows)`.
__global__ void q4_df2_ctx_kv_scatter_kernel(const __nv_bfloat16* __restrict__ ctx_kv_in,
                                             Df2CtxLayerPtrs ptrs, std::uint32_t rows,
                                             std::uint32_t pos0, std::uint32_t ring_cap,
                                             std::uint32_t nkv, std::uint32_t head_dim, float theta,
                                             float eps) {
  atlas_pdl_enter();
  const std::uint32_t r = blockIdx.y;
  const std::uint32_t j = threadIdx.x;
  const std::uint32_t half = head_dim >> 1;
  if (r >= rows || j >= half) return;

  const std::uint32_t heads_per_layer = 2u * nkv;
  const std::uint32_t l = blockIdx.x / heads_per_layer;
  const std::uint32_t sub = blockIdx.x % heads_per_layer;
  if (l >= Qwen4DFlash2Drafter::kNumLayers) return;

  const std::uint32_t kv_dim = nkv * head_dim;
  const std::uint32_t pos = pos0 + r;
  const std::uint32_t slot = pos % ring_cap;
  const __nv_bfloat16* layer_in =
      ctx_kv_in + static_cast<std::size_t>(r) * (Qwen4DFlash2Drafter::kNumLayers * 2u * kv_dim) +
      static_cast<std::size_t>(l) * (2u * kv_dim);

  if (sub >= nkv) {
    const std::uint32_t h = sub - nkv;
    const __nv_bfloat16* src = layer_in + kv_dim + static_cast<std::size_t>(h) * head_dim;
    auto* dst = static_cast<__nv_bfloat16*>(ptrs.v_ring[l]) +
                (static_cast<std::size_t>(slot) * nkv + h) * head_dim;
    dst[j] = src[j];
    dst[j + half] = src[j + half];
    return;
  }

  const std::uint32_t h = sub;
  const __nv_bfloat16* src = layer_in + static_cast<std::size_t>(h) * head_dim;
  const auto* nw = static_cast<const __nv_bfloat16*>(ptrs.k_norm[l]);
  auto* dst = static_cast<__nv_bfloat16*>(ptrs.k_ring[l]) +
              (static_cast<std::size_t>(slot) * nkv + h) * head_dim;

  const float x0 = __bfloat162float(src[j]);
  const float x1 = __bfloat162float(src[j + half]);
  float ss = x0 * x0 + x1 * x1;
  const int lane = static_cast<int>(j) & 31;
  const int warp = static_cast<int>(j) >> 5;
#pragma unroll
  for (int off = 16; off > 0; off >>= 1) ss += __shfl_xor_sync(0xFFFFFFFFu, ss, off);
  __shared__ float s_w[4];
  if (lane == 0) s_w[warp] = ss;
  __syncthreads();
  const int nwarps = (half + 31u) >> 5;
  float tot = 0.0f;
  for (int w = 0; w < nwarps; ++w) tot += s_w[w];
  const float inv = rsqrtf(tot / static_cast<float>(head_dim) + eps);

  const float y0 = x0 * inv * __bfloat162float(nw[j]);
  const float y1 = x1 * inv * __bfloat162float(nw[j + half]);

  const float freq =
      static_cast<float>(1.0 / pow(static_cast<double>(theta),
                                   2.0 * static_cast<double>(j) / static_cast<double>(head_dim)));
  float s_val, c_val;
  __sincosf(static_cast<float>(pos) * freq, &s_val, &c_val);
  dst[j] = __float2bfloat16(y0 * c_val - y1 * s_val);
  dst[j + half] = __float2bfloat16(y1 * c_val + y0 * s_val);
}

__global__ void q4_df2_rope_neox_kernel(__nv_bfloat16* __restrict__ q,
                                        __nv_bfloat16* __restrict__ k,
                                        const std::uint32_t* __restrict__ d_pos,
                                        std::uint32_t rows, std::uint32_t nq, std::uint32_t nkv,
                                        std::uint32_t head_dim, float theta) {
  const std::uint32_t r = blockIdx.y;
  const std::uint32_t h = blockIdx.x;
  const std::uint32_t j = threadIdx.x;
  const std::uint32_t half = head_dim >> 1;
  if (r >= rows || j >= half) return;
  const float pos = static_cast<float>(d_pos[r]);
  const float freq =
      static_cast<float>(1.0 / pow(static_cast<double>(theta),
                                   2.0 * static_cast<double>(j) / static_cast<double>(head_dim)));
  float s_val, c_val;
  __sincosf(pos * freq, &s_val, &c_val);
  if (h < nq && q != nullptr) {
    auto* p = q + (static_cast<std::size_t>(r) * nq + h) * head_dim;
    const float x0 = __bfloat162float(p[j]);
    const float x1 = __bfloat162float(p[j + half]);
    p[j] = __float2bfloat16(x0 * c_val - x1 * s_val);
    p[j + half] = __float2bfloat16(x1 * c_val + x0 * s_val);
  }
  if (h < nkv && k != nullptr) {
    auto* p = k + (static_cast<std::size_t>(r) * nkv + h) * head_dim;
    const float x0 = __bfloat162float(p[j]);
    const float x1 = __bfloat162float(p[j + half]);
    p[j] = __float2bfloat16(x0 * c_val - x1 * s_val);
    p[j + half] = __float2bfloat16(x1 * c_val + x0 * s_val);
  }
}

__global__ void q4_df2_ring_kv_write_kernel(const __nv_bfloat16* __restrict__ k_in,
                                            const __nv_bfloat16* __restrict__ v_in,
                                            __nv_bfloat16* __restrict__ k_ring,
                                            __nv_bfloat16* __restrict__ v_ring,
                                            const std::uint32_t* __restrict__ d_slots,
                                            std::uint32_t rows, std::uint32_t kv_dim) {
  const std::uint32_t r = blockIdx.x;
  if (r >= rows) return;
  const std::uint32_t slot = d_slots[r];
  const std::uint32_t nvec = kv_dim / 8u;
  const auto* ks = reinterpret_cast<const uint4*>(k_in + static_cast<std::size_t>(r) * kv_dim);
  const auto* vs = reinterpret_cast<const uint4*>(v_in + static_cast<std::size_t>(r) * kv_dim);
  auto* kd = reinterpret_cast<uint4*>(k_ring + static_cast<std::size_t>(slot) * kv_dim);
  auto* vd = reinterpret_cast<uint4*>(v_ring + static_cast<std::size_t>(slot) * kv_dim);
  for (std::uint32_t i = threadIdx.x; i < nvec; i += blockDim.x) {
    kd[i] = ks[i];
    vd[i] = vs[i];
  }
}

// Split-K Shared-KV Non-causal GQA Attention for Qwen4 DFlash2 (gamma=8, nq=16, nkv=2, hd=128).
// Splits the 8 GQA Q-heads per KV head into 2 subgroups of 4 Q-heads each:
// Grid: (nkv * 2 = 4, splits = 12, 1) = 48 CTAs = 100% exact GB10 48-SM wave!
// Block: 256 threads (8 warps, warp w owns gamma row qr = w).
constexpr std::uint32_t kDfAttnSplits = 12u;
constexpr std::uint32_t kDfKvTile = 16u;

__global__ void q4_df2_bidir_attn_split_kernel(const __nv_bfloat16* __restrict__ Q,
                                               const __nv_bfloat16* __restrict__ K_ring,
                                               const __nv_bfloat16* __restrict__ V_ring,
                                               const __nv_bfloat16* __restrict__ K_noise,
                                               const __nv_bfloat16* __restrict__ V_noise,
                                               float* __restrict__ partials,
                                               const std::uint32_t* __restrict__ d_ctx_ring_info,
                                               std::uint32_t gamma, std::uint32_t ring_cap,
                                               std::uint32_t nq, std::uint32_t nkv,
                                               std::uint32_t head_dim) {
  atlas_pdl_enter();
  const std::uint32_t group = nq / nkv;          // 8 for Qwen4 DFlash2
  const std::uint32_t sub_groups = (group + 3u) / 4u;  // 2
  const std::uint32_t kvh = blockIdx.x / sub_groups;
  const std::uint32_t sub = blockIdx.x % sub_groups;
  const std::uint32_t qh_base = kvh * group + sub * 4u;
  const std::uint32_t qh_cnt = (kvh * group + group - qh_base < 4u)
                                   ? (kvh * group + group - qh_base)
                                   : 4u;
  const std::uint32_t sp = blockIdx.y;
  const std::uint32_t splits = gridDim.y;
  const std::uint32_t qr = threadIdx.x >> 5;   // 0..7 (gamma row)
  const std::uint32_t lane = threadIdx.x & 31; // 0..31 (4 dims/lane = 128 dims)
  const std::uint32_t kv_dim = nkv * head_dim;
  const float inv_sqrt_d = rsqrtf(static_cast<float>(head_dim));

  const std::uint32_t ctx_start = d_ctx_ring_info[0];
  const std::uint32_t ctx_count = d_ctx_ring_info[1];
  const std::uint32_t total_kv = ctx_count + gamma;
  const std::uint32_t per_sp = (total_kv + splits - 1u) / splits;
  const std::uint32_t t0 = sp * per_sp;
  const std::uint32_t t1 = (t0 + per_sp < total_kv) ? (t0 + per_sp) : total_kv;

  if (t0 >= t1) {
    if (qr < gamma && lane == 0) {
      for (std::uint32_t g = 0; g < qh_cnt; ++g) {
        const std::uint32_t qh = qh_base + g;
        float* out = partials +
                     ((static_cast<std::size_t>(qr) * nq + qh) * splits + sp) * (head_dim + 2u);
        out[0] = -1e30f;
        out[1] = 0.0f;
      }
    }
    return;
  }

  float q0[4], q1[4], q2[4], q3[4];
  float m_i[4], l_i[4];
  float o0[4], o1[4], o2[4], o3[4];
#pragma unroll
  for (std::uint32_t g = 0; g < 4u; ++g) {
    m_i[g] = -1e30f;
    l_i[g] = 0.0f;
    o0[g] = o1[g] = o2[g] = o3[g] = 0.0f;
    if (qr < gamma && g < qh_cnt) {
      const std::uint32_t qh = qh_base + g;
      const auto* qp = Q + (static_cast<std::size_t>(qr) * nq + qh) * head_dim + lane * 4u;
      const uint2 qraw = *reinterpret_cast<const uint2*>(qp);
      const float2 qf0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&qraw.x));
      const float2 qf1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&qraw.y));
      q0[g] = qf0.x * inv_sqrt_d;
      q1[g] = qf0.y * inv_sqrt_d;
      q2[g] = qf1.x * inv_sqrt_d;
      q3[g] = qf1.y * inv_sqrt_d;
    } else {
      q0[g] = q1[g] = q2[g] = q3[g] = 0.0f;
    }
  }

  __shared__ __align__(16) __nv_bfloat16 s_K[kDfKvTile][128];
  __shared__ __align__(16) __nv_bfloat16 s_V[kDfKvTile][128];

  const std::uint32_t load_tok = threadIdx.x >> 4;
  const std::uint32_t load_col = (threadIdx.x & 15u) * 8u;

  for (std::uint32_t tb = t0; tb < t1; tb += kDfKvTile) {
    const std::uint32_t tcnt = (t1 - tb < kDfKvTile) ? (t1 - tb) : kDfKvTile;
    if (load_tok < tcnt) {
      const std::uint32_t t = tb + load_tok;
      const __nv_bfloat16* kp;
      const __nv_bfloat16* vp;
      if (t < ctx_count) {
        const std::uint32_t slot = (ctx_start + t) % ring_cap;
        kp = K_ring + static_cast<std::size_t>(slot) * kv_dim + kvh * head_dim + load_col;
        vp = V_ring + static_cast<std::size_t>(slot) * kv_dim + kvh * head_dim + load_col;
      } else {
        const std::uint32_t nr = t - ctx_count;
        kp = K_noise + static_cast<std::size_t>(nr) * kv_dim + kvh * head_dim + load_col;
        vp = V_noise + static_cast<std::size_t>(nr) * kv_dim + kvh * head_dim + load_col;
      }
      *reinterpret_cast<uint4*>(&s_K[load_tok][load_col]) = *reinterpret_cast<const uint4*>(kp);
      *reinterpret_cast<uint4*>(&s_V[load_tok][load_col]) = *reinterpret_cast<const uint4*>(vp);
    }
    __syncthreads();

    if (qr < gamma) {
      for (std::uint32_t tk = 0; tk < tcnt; ++tk) {
        // Causal mask across the noise block (Qwen4-35B-A3B-Dflash2 has is_causal=true):
        // query row qr attends to all context tokens [0..ctx_count-1] and noise [0..qr].
        if (tb + tk > ctx_count + qr) break;
        const uint2 kraw = *reinterpret_cast<const uint2*>(&s_K[tk][lane * 4u]);
        const float2 kf0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&kraw.x));
        const float2 kf1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&kraw.y));
        const uint2 vraw = *reinterpret_cast<const uint2*>(&s_V[tk][lane * 4u]);
        const float2 vf0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&vraw.x));
        const float2 vf1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&vraw.y));
#pragma unroll
        for (std::uint32_t g = 0; g < 4u; ++g) {
          if (g >= qh_cnt) break;
          float dot = fmaf(q0[g], kf0.x, fmaf(q1[g], kf0.y, fmaf(q2[g], kf1.x, q3[g] * kf1.y)));
#pragma unroll
          for (int off = 16; off > 0; off >>= 1) {
            dot += __shfl_xor_sync(0xFFFFFFFFu, dot, off);
          }
          const float new_m = fmaxf(m_i[g], dot);
          const float alpha = __expf(m_i[g] - new_m);
          const float beta = __expf(dot - new_m);
          o0[g] = fmaf(o0[g], alpha, beta * vf0.x);
          o1[g] = fmaf(o1[g], alpha, beta * vf0.y);
          o2[g] = fmaf(o2[g], alpha, beta * vf1.x);
          o3[g] = fmaf(o3[g], alpha, beta * vf1.y);
          l_i[g] = fmaf(l_i[g], alpha, beta);
          m_i[g] = new_m;
        }
      }
    }
    __syncthreads();
  }

  if (qr < gamma) {
#pragma unroll
    for (std::uint32_t g = 0; g < 4u; ++g) {
      if (g >= qh_cnt) break;
      const std::uint32_t qh = qh_base + g;
      float* out = partials +
                   ((static_cast<std::size_t>(qr) * nq + qh) * splits + sp) * (head_dim + 2u);
      if (lane == 0) {
        out[0] = m_i[g];
        out[1] = l_i[g];
      }
      out[2u + lane * 4u + 0u] = o0[g];
      out[2u + lane * 4u + 1u] = o1[g];
      out[2u + lane * 4u + 2u] = o2[g];
      out[2u + lane * 4u + 3u] = o3[g];
    }
  }
}

__global__ void q4_df2_bidir_attn_combine_kernel(const float* __restrict__ partials,
                                                 __nv_bfloat16* __restrict__ Out,
                                                 std::uint32_t nq, std::uint32_t splits,
                                                 std::uint32_t head_dim) {
  atlas_pdl_enter();
  const std::uint32_t qh = blockIdx.x;
  const std::uint32_t qr = blockIdx.y;
  const std::uint32_t d = threadIdx.x;
  if (d >= head_dim) return;
  const std::size_t stride = head_dim + 2u;
  const float* p = partials + (static_cast<std::size_t>(qr) * nq + qh) * splits * stride;

  float gm = -1e30f;
  for (std::uint32_t s = 0; s < splits; ++s) {
    const float ms = p[s * stride];
    if (ms > gm) gm = ms;
  }
  float gl = 0.0f;
  float go = 0.0f;
  for (std::uint32_t s = 0; s < splits; ++s) {
    const float* ps = p + s * stride;
    const float ls = ps[1];
    if (ls <= 0.0f) continue;
    const float w = __expf(ps[0] - gm);
    gl += ls * w;
    go += ps[2u + d] * w;
  }
  const float val = (gl > 0.0f) ? (go / gl) : 0.0f;
  Out[(static_cast<std::size_t>(qr) * nq + qh) * head_dim + d] = __float2bfloat16(val);
}

__global__ void q4_df2_silu_mul_packed_vec8_kernel(const __nv_bfloat16* __restrict__ gate_up,
                                                   __nv_bfloat16* __restrict__ out,
                                                   std::uint32_t rows, std::uint32_t inter) {
  atlas_pdl_enter();
  const std::uint32_t nvec = inter >> 3;
  const std::uint32_t idx = blockIdx.x * blockDim.x + threadIdx.x;
  if (idx >= rows * nvec) return;
  const std::uint32_t r = idx / nvec;
  const std::uint32_t c = idx % nvec;
  const auto* row_in = gate_up + static_cast<std::size_t>(r) * (2u * inter);
  const uint4 graw = reinterpret_cast<const uint4*>(row_in)[c];
  const uint4 uraw = reinterpret_cast<const uint4*>(row_in + inter)[c];
  const auto* gp = reinterpret_cast<const __nv_bfloat162*>(&graw);
  const auto* up = reinterpret_cast<const __nv_bfloat162*>(&uraw);
  uint4 out_v;
  auto* op = reinterpret_cast<__nv_bfloat162*>(&out_v);
#pragma unroll
  for (int i = 0; i < 4; ++i) {
    const float2 gf = __bfloat1622float2(gp[i]);
    const float2 uf = __bfloat1622float2(up[i]);
    const float r0 = (gf.x / (1.0f + __expf(-gf.x))) * uf.x;
    const float r1 = (gf.y / (1.0f + __expf(-gf.y))) * uf.y;
    op[i] = __halves2bfloat162(__float2bfloat16(r0), __float2bfloat16(r1));
  }
  reinterpret_cast<uint4*>(out + static_cast<std::size_t>(r) * inter)[c] = out_v;
}

__global__ void q4_df2_silu_mul_kernel(const __nv_bfloat16* __restrict__ gate,
                                       const __nv_bfloat16* __restrict__ up,
                                       __nv_bfloat16* __restrict__ out, std::uint32_t total) {
  const std::uint32_t i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= total) return;
  const float g = __bfloat162float(gate[i]);
  const float u = __bfloat162float(up[i]);
  out[i] = __float2bfloat16((g / (1.0f + __expf(-g))) * u);
}

__global__ void q4_df2_res_add_vec8_kernel(__nv_bfloat16* __restrict__ dst,
                                           const __nv_bfloat16* __restrict__ add,
                                           std::uint32_t total_vec8) {
  atlas_pdl_enter();
  const std::uint32_t i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= total_vec8) return;
  const uint4 d_raw = reinterpret_cast<const uint4*>(dst)[i];
  const uint4 a_raw = reinterpret_cast<const uint4*>(add)[i];
  const auto* dp = reinterpret_cast<const __nv_bfloat162*>(&d_raw);
  const auto* ap = reinterpret_cast<const __nv_bfloat162*>(&a_raw);
  uint4 out_v;
  auto* op = reinterpret_cast<__nv_bfloat162*>(&out_v);
#pragma unroll
  for (int g = 0; g < 4; ++g) {
    const float2 df = __bfloat1622float2(dp[g]);
    const float2 af = __bfloat1622float2(ap[g]);
    op[g] = __halves2bfloat162(__float2bfloat16(df.x + af.x), __float2bfloat16(df.y + af.y));
  }
  reinterpret_cast<uint4*>(dst)[i] = out_v;
}

__global__ void q4_df2_res_add_kernel(__nv_bfloat16* __restrict__ dst,
                                      const __nv_bfloat16* __restrict__ add,
                                      std::uint32_t total) {
  const std::uint32_t i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= total) return;
  dst[i] = __float2bfloat16(__bfloat162float(dst[i]) + __bfloat162float(add[i]));
}

__global__ void q4_df2_tap_store_kernel(const __nv_bfloat16* __restrict__ src,
                                        __nv_bfloat16* __restrict__ dst, std::uint32_t rows,
                                        std::uint32_t hidden, std::uint32_t slot,
                                        std::uint32_t num_taps) {
  atlas_pdl_enter();
  const std::uint32_t r = blockIdx.x;
  if (r >= rows) return;
  const std::uint32_t nvec = hidden / 8u;
  const auto* s = reinterpret_cast<const uint4*>(src + static_cast<std::size_t>(r) * hidden);
  auto* d = reinterpret_cast<uint4*>(
      dst + (static_cast<std::size_t>(r) * num_taps + slot) * hidden);
  for (std::uint32_t i = threadIdx.x; i < nvec; i += blockDim.x) {
    d[i] = s[i];
  }
}

}  // namespace

void launch_dflash2_fp8_quantize_rows(const void* w_bf16, void* w_fp8, float* row_scales,
                                      std::uint32_t N, std::uint32_t K, void* stream) {
  if (N == 0 || K == 0) return;
  auto s = static_cast<cudaStream_t>(stream);
  q4_df2_fp8_quantize_rows_kernel<<<N, 256, 0, s>>>(static_cast<const __nv_bfloat16*>(w_bf16),
                                                    static_cast<unsigned char*>(w_fp8), row_scales,
                                                    N, K);
}

float launch_dflash2_nvfp4_quantize_bf16(const void* w_bf16, void* w_packed, void* w_scales,
                                         std::uint32_t N, std::uint32_t K, void* d_amax_tmp,
                                         void* stream) {
  if (N == 0 || K == 0) return 1.0f;
  auto s = static_cast<cudaStream_t>(stream);
  auto* d_bits = static_cast<unsigned int*>(d_amax_tmp);
  cudaMemsetAsync(d_bits, 0, sizeof(unsigned int), s);
  const std::size_t n_elems = static_cast<std::size_t>(N) * K;
  const std::uint32_t amax_blocks =
      static_cast<std::uint32_t>(std::min<std::size_t>(512u, ((n_elems >> 3) + 255u) / 256u));
  q4_df2_amax_bf16_kernel<<<std::max(1u, amax_blocks), 256, 0, s>>>(
      static_cast<const __nv_bfloat16*>(w_bf16), n_elems, d_bits);
  unsigned int h_bits = 0u;
  cudaMemcpyAsync(&h_bits, d_bits, sizeof(unsigned int), cudaMemcpyDeviceToHost, s);
  cudaStreamSynchronize(s);
  float amax = 0.0f;
  std::memcpy(&amax, &h_bits, sizeof(float));
  const float scale2 = (amax > 1e-12f) ? (amax / (448.0f * 6.0f)) : 1.0f;
  const float inv_scale2 = (amax > 1e-12f) ? ((448.0f * 6.0f) / amax) : 0.0f;

  const std::size_t total_groups = static_cast<std::size_t>(N) * (K >> 4);
  const std::uint32_t qblocks = static_cast<std::uint32_t>((total_groups + 255u) / 256u);
  q4_df2_nvfp4_quantize_bf16_kernel<<<qblocks, 256, 0, s>>>(
      static_cast<const __nv_bfloat16*>(w_bf16), static_cast<unsigned char*>(w_packed),
      static_cast<unsigned char*>(w_scales), N, K, inv_scale2);
  return scale2;
}

void launch_dflash2_fp8_gather_lm_head(const void* target_lm_head_w, const float* target_row_scales,
                                      const std::uint32_t* d_hot_ids, std::uint32_t hot_n,
                                      std::uint32_t K, void* out_fp8, float* out_scales,
                                      void* stream) {
  if (hot_n == 0 || K == 0) return;
  auto s = static_cast<cudaStream_t>(stream);
  q4_df2_lm_head_gather_fp8_kernel<<<hot_n, 128, 0, s>>>(
      static_cast<const unsigned char*>(target_lm_head_w), target_row_scales, d_hot_ids, hot_n, K,
      static_cast<unsigned char*>(out_fp8), out_scales);
}

float launch_dflash2_nvfp4_gather_lm_head(const void* target_lm_head_w,
                                          const float* target_row_scales, bool target_is_fp8,
                                          const std::uint32_t* d_hot_ids, std::uint32_t hot_n,
                                          std::uint32_t K, void* w_packed, void* w_scales,
                                          void* d_amax_tmp, void* stream) {
  if (hot_n == 0 || K == 0) return 1.0f;
  auto s = static_cast<cudaStream_t>(stream);
  auto* d_bits = static_cast<unsigned int*>(d_amax_tmp);
  cudaMemsetAsync(d_bits, 0, sizeof(unsigned int), s);
  q4_df2_lm_head_gather_amax_kernel<<<hot_n, 256, 0, s>>>(
      target_lm_head_w, target_row_scales, target_is_fp8, d_hot_ids, hot_n, K, d_bits);
  unsigned int h_bits = 0u;
  cudaMemcpyAsync(&h_bits, d_bits, sizeof(unsigned int), cudaMemcpyDeviceToHost, s);
  cudaStreamSynchronize(s);
  float amax = 0.0f;
  std::memcpy(&amax, &h_bits, sizeof(float));
  const float scale2 = (amax > 1e-12f) ? (amax / (448.0f * 6.0f)) : 1.0f;
  const float inv_scale2 = (amax > 1e-12f) ? ((448.0f * 6.0f) / amax) : 0.0f;

  const std::size_t total_groups = static_cast<std::size_t>(hot_n) * (K >> 4);
  const std::uint32_t qblocks = static_cast<std::uint32_t>((total_groups + 255u) / 256u);
  q4_df2_lm_head_gather_nvfp4_kernel<<<qblocks, 256, 0, s>>>(
      target_lm_head_w, target_row_scales, target_is_fp8, d_hot_ids, hot_n, K, inv_scale2,
      static_cast<unsigned char*>(w_packed), static_cast<unsigned char*>(w_scales));
  return scale2;
}

void launch_dflash2_nvfp4_linear_bf16(const void* x_bf16, const void* w_packed,
                                      const void* w_scales, float scale2, void* out_bf16,
                                      std::uint32_t rows, std::uint32_t N, std::uint32_t K,
                                      void* stream) {
  if (rows == 0 || N == 0 || K == 0) return;
  auto s = static_cast<cudaStream_t>(stream);
  const std::uint32_t tiles = (N + 15u) / 16u;
  const auto* x_base = static_cast<const __nv_bfloat16*>(x_bf16);
  auto* y_base = static_cast<__nv_bfloat16*>(out_bf16);
  const auto* wp = static_cast<const unsigned char*>(w_packed);
  const auto* ws = static_cast<const unsigned char*>(w_scales);

  const bool small_k = (K < 1024u);
  for (std::uint32_t r0 = 0u; r0 < rows; r0 += 64u) {
    const std::uint32_t cnt = (rows - r0 < 64u) ? (rows - r0) : 64u;
    const __nv_bfloat16* x_ptr = x_base + static_cast<std::size_t>(r0) * K;
    __nv_bfloat16* y_ptr = y_base + static_cast<std::size_t>(r0) * N;
    if (small_k) {
      if (cnt <= 8u) {
        launch_pdl(q4_df2_skinny_w4a16_fast_k1_t1, dim3(tiles, 1u, 1u), dim3(32u, 1u, 1u), 0u, s,
                   x_ptr, cnt, K, N, wp, ws, scale2, y_ptr, N,
                   static_cast<const unsigned char*>(nullptr),
                   static_cast<const unsigned char*>(nullptr), 0.0f,
                   static_cast<__nv_bfloat16*>(nullptr), 0u);
      } else if (cnt <= 16u) {
        launch_pdl(q4_df2_skinny_w4a16_fast_k1_t2, dim3(tiles, 1u, 1u), dim3(32u, 1u, 1u), 0u, s,
                   x_ptr, cnt, K, N, wp, ws, scale2, y_ptr, N,
                   static_cast<const unsigned char*>(nullptr),
                   static_cast<const unsigned char*>(nullptr), 0.0f,
                   static_cast<__nv_bfloat16*>(nullptr), 0u);
      } else if (cnt <= 32u) {
        launch_pdl(q4_df2_skinny_w4a16_fast_k1_w4, dim3(tiles, 1u, 1u), dim3(32u, 1u, 1u), 0u, s,
                   x_ptr, cnt, K, N, wp, ws, scale2, y_ptr, N,
                   static_cast<const unsigned char*>(nullptr),
                   static_cast<const unsigned char*>(nullptr), 0.0f,
                   static_cast<__nv_bfloat16*>(nullptr), 0u);
      } else {
        launch_pdl(q4_df2_skinny_w4a16_fast_k1_w8, dim3(tiles, 1u, 1u), dim3(32u, 1u, 1u), 0u, s,
                   x_ptr, cnt, K, N, wp, ws, scale2, y_ptr, N,
                   static_cast<const unsigned char*>(nullptr),
                   static_cast<const unsigned char*>(nullptr), 0.0f,
                   static_cast<__nv_bfloat16*>(nullptr), 0u);
      }
    } else if (cnt <= 8u) {
      launch_pdl(q4_df2_skinny_w4a16_t1, dim3(tiles, 1u, 1u), dim3(256u, 1u, 1u), 0u, s, x_ptr, cnt,
                 K, N, wp, ws, scale2, y_ptr, N, static_cast<const unsigned char*>(nullptr),
                 static_cast<const unsigned char*>(nullptr), 0.0f,
                 static_cast<__nv_bfloat16*>(nullptr), 0u);
    } else if (cnt <= 16u) {
      launch_pdl(q4_df2_skinny_w4a16_t2, dim3(tiles, 1u, 1u), dim3(256u, 1u, 1u), 0u, s, x_ptr, cnt,
                 K, N, wp, ws, scale2, y_ptr, N, static_cast<const unsigned char*>(nullptr),
                 static_cast<const unsigned char*>(nullptr), 0.0f,
                 static_cast<__nv_bfloat16*>(nullptr), 0u);
    } else if (cnt <= 32u) {
      launch_pdl(q4_df2_skinny_w4a16_w4, dim3(tiles, 1u, 1u), dim3(256u, 1u, 1u), 0u, s, x_ptr, cnt,
                 K, N, wp, ws, scale2, y_ptr, N, static_cast<const unsigned char*>(nullptr),
                 static_cast<const unsigned char*>(nullptr), 0.0f,
                 static_cast<__nv_bfloat16*>(nullptr), 0u);
    } else {
      const std::uint32_t x8_grid = (tiles + 1u) / 2u;
      launch_pdl(q4_df2_skinny_w4a16_x8, dim3(x8_grid, 1u, 1u), dim3(256u, 1u, 1u), 0u, s, x_ptr,
                 cnt, K, N, wp, ws, scale2, y_ptr, N, static_cast<const unsigned char*>(nullptr),
                 static_cast<const unsigned char*>(nullptr), 0.0f,
                 static_cast<__nv_bfloat16*>(nullptr), 0u);
    }
  }
}

void launch_dflash2_nvfp4_swiglu_packed(const void* x_bf16, const void* w_packed,
                                        const void* w_scales, float scale2, void* out_bf16,
                                        std::uint32_t rows, std::uint32_t inter, std::uint32_t K,
                                        void* stream) {
  if (rows == 0 || inter == 0 || K == 0) return;
  auto s = static_cast<cudaStream_t>(stream);
  const std::uint32_t tiles = (inter + 7u) / 8u;
  const auto* x_base = static_cast<const __nv_bfloat16*>(x_bf16);
  auto* y_base = static_cast<__nv_bfloat16*>(out_bf16);
  const auto* wp0 = static_cast<const unsigned char*>(w_packed);
  const auto* ws0 = static_cast<const unsigned char*>(w_scales);
  const auto* wp1 = wp0 + static_cast<std::size_t>(inter) * (K >> 1);
  const auto* ws1 = ws0 + static_cast<std::size_t>(inter) * (K >> 4);
  for (std::uint32_t r0 = 0u; r0 < rows; r0 += 64u) {
    const std::uint32_t cnt = (rows - r0 < 64u) ? (rows - r0) : 64u;
    const __nv_bfloat16* x_ptr = x_base + static_cast<std::size_t>(r0) * K;
    __nv_bfloat16* y_ptr = y_base + static_cast<std::size_t>(r0) * inter;
    if (cnt <= 8u) {
      launch_pdl(q4_df2_skinny_w4a16_swiglu_fast_t1, dim3(tiles, 1u, 1u), dim3(128u, 1u, 1u), 0u, s,
                 x_ptr, cnt, K, inter, wp0, ws0, scale2, y_ptr, inter, wp1, ws1, scale2,
                 static_cast<__nv_bfloat16*>(nullptr), inter);
    } else if (cnt <= 16u) {
      launch_pdl(q4_df2_skinny_w4a16_swiglu_fast_t2, dim3(tiles, 1u, 1u), dim3(128u, 1u, 1u), 0u, s,
                 x_ptr, cnt, K, inter, wp0, ws0, scale2, y_ptr, inter, wp1, ws1, scale2,
                 static_cast<__nv_bfloat16*>(nullptr), inter);
    } else if (cnt <= 32u) {
      launch_pdl(q4_df2_skinny_w4a16_swiglu_fast_w4, dim3(tiles, 1u, 1u), dim3(128u, 1u, 1u), 0u, s,
                 x_ptr, cnt, K, inter, wp0, ws0, scale2, y_ptr, inter, wp1, ws1, scale2,
                 static_cast<__nv_bfloat16*>(nullptr), inter);
    } else {
      launch_pdl(q4_df2_skinny_w4a16_swiglu_fast_w8, dim3(tiles, 1u, 1u), dim3(128u, 1u, 1u), 0u, s,
                 x_ptr, cnt, K, inter, wp0, ws0, scale2, y_ptr, inter, wp1, ws1, scale2,
                 static_cast<__nv_bfloat16*>(nullptr), inter);
    }
  }
}

void launch_dflash2_fp8_linear_bf16(const void* x_bf16, const void* w_fp8, const float* row_scales,
                                    void* out_bf16, std::uint32_t rows, std::uint32_t N,
                                    std::uint32_t K, void* stream) {
  if (rows == 0 || N == 0 || K == 0) return;
  if ((K % 512u) == 0u) {
    // Fast Tensor-Core FP8 GEMV (`fp8_gemv_m32/m64/m128` + PDL) for all Qwen4 DFlash2 shapes!
    launch_fp8_linear_bf16(x_bf16, w_fp8, row_scales, out_bf16, rows, N, K, stream);
    return;
  }
  auto s = static_cast<cudaStream_t>(stream);
  dim3 grid((N + 7u) / 8u, (rows + kFp8RowTile - 1u) / kFp8RowTile, 1u);
  q4_df2_fp8_linear_bf16_kernel<<<grid, 256, 0, s>>>(
      static_cast<const __nv_bfloat16*>(x_bf16), static_cast<const unsigned char*>(w_fp8),
      row_scales, static_cast<__nv_bfloat16*>(out_bf16), rows, N, K);
}

void launch_dflash2_bf16_linear_small_m(const void* x_bf16, const void* w_bf16, void* out_bf16,
                                        std::uint32_t rows, std::uint32_t N, std::uint32_t K,
                                        void* stream) {
  if (rows == 0 || N == 0 || K == 0) return;
  if (rows <= 32u && (K % 256u) == 0u && N >= 16u) {
    launch_bf16_linear(x_bf16, w_bf16, out_bf16, rows, N, K, stream);
    return;
  }
  auto s = static_cast<cudaStream_t>(stream);
  dim3 grid((N + 7u) / 8u, (rows + kFp8RowTile - 1u) / kFp8RowTile, 1u);
  q4_df2_bf16_linear_small_m_kernel<<<grid, 256, 0, s>>>(
      static_cast<const __nv_bfloat16*>(x_bf16), static_cast<const __nv_bfloat16*>(w_bf16),
      static_cast<__nv_bfloat16*>(out_bf16), rows, N, K);
}

void launch_dflash2_rms_norm(const void* x_bf16, const void* w_bf16, void* y_bf16,
                             std::uint32_t rows, std::uint32_t dim, float eps, void* stream) {
  if (rows == 0 || dim == 0) return;
  auto s = static_cast<cudaStream_t>(stream);
  const std::uint32_t threads = (dim <= 128u) ? 128u : 256u;
  launch_pdl(q4_df2_rms_norm_kernel, dim3(rows, 1u, 1u), dim3(threads, 1u, 1u), 0u, s,
             static_cast<const __nv_bfloat16*>(x_bf16), static_cast<const __nv_bfloat16*>(w_bf16),
             static_cast<__nv_bfloat16*>(y_bf16), rows, dim, eps);
}

void launch_dflash2_qkv_prep(const void* qkv_in_bf16, const void* q_norm_bf16,
                             const void* k_norm_bf16, void* q_out_bf16, void* k_out_bf16,
                             void* v_out_bf16, const std::uint32_t* d_pos, std::uint32_t rows,
                             std::uint32_t nq, std::uint32_t nkv, std::uint32_t head_dim,
                             float theta, float eps, void* stream) {
  if (rows == 0 || head_dim == 0) return;
  auto s = static_cast<cudaStream_t>(stream);
  launch_pdl(q4_df2_qkv_prep_kernel, dim3(nq + 2u * nkv, rows, 1u), dim3(head_dim / 2u, 1u, 1u),
             0u, s, static_cast<const __nv_bfloat16*>(qkv_in_bf16),
             static_cast<const __nv_bfloat16*>(q_norm_bf16),
             static_cast<const __nv_bfloat16*>(k_norm_bf16), static_cast<__nv_bfloat16*>(q_out_bf16),
             static_cast<__nv_bfloat16*>(k_out_bf16), static_cast<__nv_bfloat16*>(v_out_bf16),
             d_pos, rows, nq, nkv, head_dim, theta, eps);
}

void launch_dflash2_ctx_kv_scatter(const void* ctx_kv_bf16, const Df2CtxLayerPtrs& ptrs,
                                   std::uint32_t rows, std::uint32_t pos0, std::uint32_t ring_cap,
                                   std::uint32_t nkv, std::uint32_t head_dim, float theta,
                                   float eps, void* stream) {
  if (rows == 0 || head_dim == 0) return;
  auto s = static_cast<cudaStream_t>(stream);
  const std::uint32_t gx = Qwen4DFlash2Drafter::kNumLayers * 2u * nkv;
  launch_pdl(q4_df2_ctx_kv_scatter_kernel, dim3(gx, rows, 1u), dim3(head_dim / 2u, 1u, 1u), 0u, s,
             static_cast<const __nv_bfloat16*>(ctx_kv_bf16), ptrs, rows, pos0, ring_cap, nkv,
             head_dim, theta, eps);
}

void launch_dflash2_silu_mul_packed(const void* gate_up_bf16, void* out_bf16, std::uint32_t rows,
                                    std::uint32_t inter, void* stream) {
  if (rows == 0 || inter == 0) return;
  auto s = static_cast<cudaStream_t>(stream);
  const std::uint32_t total_vec = rows * (inter >> 3);
  launch_pdl(q4_df2_silu_mul_packed_vec8_kernel, dim3((total_vec + 255u) / 256u, 1u, 1u),
             dim3(256u, 1u, 1u), 0u, s, static_cast<const __nv_bfloat16*>(gate_up_bf16),
             static_cast<__nv_bfloat16*>(out_bf16), rows, inter);
}

void launch_dflash2_conv(const void* x_bf16, const void* delta_bf16, const void* base_bf16,
                         void* y_bf16, std::uint32_t gamma, std::uint32_t hidden,
                         std::uint32_t group_size, std::uint32_t num_groups, std::uint32_t taps,
                         void* stream) {
  if (gamma == 0 || hidden == 0) return;
  auto s = static_cast<cudaStream_t>(stream);
  const std::uint32_t total = gamma * hidden;
  dim3 grid((total + 255u) / 256u, 1u, 1u);
  launch_pdl(q4_dflash2_grouped_dynamic_causal_conv, grid, dim3(256u, 1u, 1u), 0u, s,
             static_cast<__nv_bfloat16*>(y_bf16), static_cast<const __nv_bfloat16*>(x_bf16),
             static_cast<const __nv_bfloat16*>(delta_bf16),
             static_cast<const __nv_bfloat16*>(base_bf16), gamma, hidden, group_size, num_groups,
             taps);
}

void launch_dflash2_rope_neox(void* q_bf16, void* k_bf16, const std::uint32_t* d_pos,
                              std::uint32_t rows, std::uint32_t nq, std::uint32_t nkv,
                              std::uint32_t head_dim, float theta, void* stream) {
  const std::uint32_t max_h = (nq > nkv) ? nq : nkv;
  if (rows == 0 || max_h == 0) return;
  auto s = static_cast<cudaStream_t>(stream);
  dim3 grid(max_h, rows, 1u);
  q4_df2_rope_neox_kernel<<<grid, head_dim / 2u, 0, s>>>(
      static_cast<__nv_bfloat16*>(q_bf16), static_cast<__nv_bfloat16*>(k_bf16), d_pos, rows, nq,
      nkv, head_dim, theta);
}

void launch_dflash2_ring_kv_write(const void* k_bf16, const void* v_bf16, void* k_ring,
                                  void* v_ring, const std::uint32_t* d_slots, std::uint32_t rows,
                                  std::uint32_t kv_dim, void* stream) {
  if (rows == 0 || kv_dim == 0) return;
  auto s = static_cast<cudaStream_t>(stream);
  q4_df2_ring_kv_write_kernel<<<rows, 128, 0, s>>>(
      static_cast<const __nv_bfloat16*>(k_bf16), static_cast<const __nv_bfloat16*>(v_bf16),
      static_cast<__nv_bfloat16*>(k_ring), static_cast<__nv_bfloat16*>(v_ring), d_slots, rows,
      kv_dim);
}

void launch_dflash2_bidir_attn(const void* q_bf16, const void* k_ring, const void* v_ring,
                               const void* k_noise, const void* v_noise, float* partials_f32,
                               void* out_bf16, const std::uint32_t* d_ctx_ring_info,
                               std::uint32_t gamma, std::uint32_t ring_cap, std::uint32_t nq,
                               std::uint32_t nkv, std::uint32_t head_dim, void* stream) {
  if (gamma == 0 || nq == 0 || nkv == 0) return;
  auto s = static_cast<cudaStream_t>(stream);
  const std::uint32_t group = nq / nkv;
  const std::uint32_t sub_groups = (group + 3u) / 4u;
  dim3 sgrid(nkv * sub_groups, kDfAttnSplits, 1u);
  launch_pdl(q4_df2_bidir_attn_split_kernel, sgrid, dim3(256u, 1u, 1u), 0u, s,
             static_cast<const __nv_bfloat16*>(q_bf16), static_cast<const __nv_bfloat16*>(k_ring),
             static_cast<const __nv_bfloat16*>(v_ring), static_cast<const __nv_bfloat16*>(k_noise),
             static_cast<const __nv_bfloat16*>(v_noise), partials_f32, d_ctx_ring_info, gamma,
             ring_cap, nq, nkv, head_dim);
  dim3 cgrid(nq, gamma, 1u);
  launch_pdl(q4_df2_bidir_attn_combine_kernel, cgrid, dim3(head_dim, 1u, 1u), 0u, s, partials_f32,
             static_cast<__nv_bfloat16*>(out_bf16), nq, kDfAttnSplits, head_dim);
}

void launch_dflash2_silu_mul(const void* gate_bf16, const void* up_bf16, void* out_bf16,
                             std::uint32_t total_elems, void* stream) {
  if (total_elems == 0) return;
  auto s = static_cast<cudaStream_t>(stream);
  q4_df2_silu_mul_kernel<<<(total_elems + 255u) / 256u, 256, 0, s>>>(
      static_cast<const __nv_bfloat16*>(gate_bf16), static_cast<const __nv_bfloat16*>(up_bf16),
      static_cast<__nv_bfloat16*>(out_bf16), total_elems);
}

void launch_dflash2_res_add(void* dst_bf16, const void* add_bf16, std::uint32_t total_elems,
                            void* stream) {
  if (total_elems == 0) return;
  auto s = static_cast<cudaStream_t>(stream);
  if ((total_elems & 7u) == 0u) {
    const std::uint32_t total_vec = total_elems >> 3;
    launch_pdl(q4_df2_res_add_vec8_kernel, dim3((total_vec + 255u) / 256u, 1u, 1u),
               dim3(256u, 1u, 1u), 0u, s, static_cast<__nv_bfloat16*>(dst_bf16),
               static_cast<const __nv_bfloat16*>(add_bf16), total_vec);
    return;
  }
  q4_df2_res_add_kernel<<<(total_elems + 255u) / 256u, 256, 0, s>>>(
      static_cast<__nv_bfloat16*>(dst_bf16), static_cast<const __nv_bfloat16*>(add_bf16),
      total_elems);
}

void launch_dflash2_candidate_selector(const void* logits_bf16, const void* proj_hidden_bf16,
                                       const void* pred_cb_bf16, const void* succ_cb_bf16,
                                       std::uint32_t* d_out_tokens, const std::uint32_t* d_anchor,
                                       std::uint32_t gamma, std::uint32_t logit_cols,
                                       std::uint32_t vocab_size,
                                       const std::uint32_t* d_hot_vocab_ids, std::uint32_t rank,
                                       std::uint32_t top_k, std::uint32_t* d_scratch,
                                       void* stream) {
  auto s = static_cast<cudaStream_t>(stream);
  dim3 grid(DF2_SEL_MAX_SPLITS, gamma, 1u);
  q4_dflash2_candidate_selector<<<grid, DF2_SEL_THREADS, 0, s>>>(
      static_cast<const __nv_bfloat16*>(logits_bf16),
      static_cast<const __nv_bfloat16*>(proj_hidden_bf16),
      static_cast<const __nv_bfloat16*>(pred_cb_bf16),
      static_cast<const __nv_bfloat16*>(succ_cb_bf16), d_out_tokens, d_anchor, nullptr, gamma,
      vocab_size, logit_cols, d_hot_vocab_ids, rank, top_k, 0xFFFFFFFFu, 0xFFFFFFFFu, 0xFFFFFFFFu,
      0xFFFFFFFFu, d_scratch);
}

void launch_dflash2_tap_store(const void* src_bf16, void* dst_taps_bf16, std::uint32_t rows,
                              std::uint32_t hidden_size, std::uint32_t tap_slot,
                              std::uint32_t num_taps, void* stream) {
  if (rows == 0 || hidden_size == 0) return;
  auto s = static_cast<cudaStream_t>(stream);
  launch_pdl(q4_df2_tap_store_kernel, dim3(rows, 1u, 1u), dim3(256u, 1u, 1u), 0u, s,
             static_cast<const __nv_bfloat16*>(src_bf16), static_cast<__nv_bfloat16*>(dst_taps_bf16),
             rows, hidden_size, tap_slot, num_taps);
}

}  // namespace glitter::sparkqwen
