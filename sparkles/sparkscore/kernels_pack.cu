// SPDX-License-Identifier: Apache-2.0
#include "kernels_sparkscore.hpp"

#include <cuda_bf16.h>
#include <cuda_fp8.h>
#include <cuda_runtime.h>

#include "kernels/glitter_pdl.cuh"
#include "kernels/pdl_launch.cuh"

namespace glitter::sparkscore {

namespace {

// Compress one GDN layer's head recurrent state `h` [nv, vd, kd] FP32 -> FP8 E4M3 + per-head F32
// scale [nv]. Grid: (nv), Block: 256. Each CTA owns 1 value head (128x128 = 16,384 floats).
__global__ void __launch_bounds__(256) save_pack_gdn_h_fp8_kernel(
    const float* __restrict__ h_f32, unsigned char* __restrict__ h_fp8,
    float* __restrict__ h_scale, std::uint32_t head_elems) {
  glitter_pdl_enter();
  const std::uint32_t hv = blockIdx.x;
  const std::uint32_t tid = threadIdx.x;
  const float* src = h_f32 + static_cast<std::size_t>(hv) * head_elems;
  unsigned char* dst = h_fp8 + static_cast<std::size_t>(hv) * head_elems;

  const std::uint32_t nvec = head_elems >> 2;
  float amax = 0.0f;
  for (std::uint32_t i = tid; i < nvec; i += blockDim.x) {
    const float4 v = reinterpret_cast<const float4*>(src)[i];
    amax = fmaxf(amax, fmaxf(fmaxf(fabsf(v.x), fabsf(v.y)), fmaxf(fabsf(v.z), fabsf(v.w))));
  }
#pragma unroll
  for (int off = 16; off > 0; off >>= 1) {
    amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, off));
  }
  __shared__ float sm[8];
  const std::uint32_t warp = tid >> 5;
  const std::uint32_t lane = tid & 31u;
  if (lane == 0u) sm[warp] = amax;
  __syncthreads();
  if (warp == 0u) {
    float v = (lane < 8u) ? sm[lane] : 0.0f;
#pragma unroll
    for (int off = 4; off > 0; off >>= 1) v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, off));
    if (lane == 0u) {
      const float sc = (v > 0.0f) ? (v * (1.0f / 448.0f)) : 1.0f;
      h_scale[hv] = sc;
      sm[0] = (v > 0.0f) ? (448.0f / v) : 0.0f;
    }
  }
  __syncthreads();
  const float inv = sm[0];

  for (std::uint32_t i = tid; i < nvec; i += blockDim.x) {
    const float4 v = reinterpret_cast<const float4*>(src)[i];
    __nv_fp8_e4m3 q0(v.x * inv), q1(v.y * inv), q2(v.z * inv), q3(v.w * inv);
    const std::uint32_t packed = static_cast<std::uint32_t>(q0.__x) |
                                 (static_cast<std::uint32_t>(q1.__x) << 8) |
                                 (static_cast<std::uint32_t>(q2.__x) << 16) |
                                 (static_cast<std::uint32_t>(q3.__x) << 24);
    reinterpret_cast<std::uint32_t*>(dst)[i] = packed;
  }
}

// Compress one GDN layer's 4-tap conv state `[conv_dim, 4]` FP32 -> 3-tap BF16 `[conv_dim, 3]`,
// dropping slot 0 (which is unused at the next step: `gdn_chunk_tc_conv1d_varlen` shifts taps 1,2,3
// into slots 0,1,2 and places the first new token at slot 3!).
__global__ void __launch_bounds__(256) save_pack_gdn_conv_bf16_kernel(
    const float* __restrict__ conv_f32, __nv_bfloat16* __restrict__ conv_bf16,
    std::uint32_t conv_dim) {
  glitter_pdl_enter();
  const std::uint32_t ch = blockIdx.x * blockDim.x + threadIdx.x;
  if (ch >= conv_dim) return;
  const float4 v = reinterpret_cast<const float4*>(conv_f32)[ch];
  __nv_bfloat16* dst = conv_bf16 + static_cast<std::size_t>(ch) * 3u;
  dst[0] = __float2bfloat16(v.y);
  dst[1] = __float2bfloat16(v.z);
  dst[2] = __float2bfloat16(v.w);
}

// Save paged BF16 K/V for `num_tokens` contiguous prefix tokens (mapped via `block_table`) into
// flat FP8 E4M3 `[num_tokens, nkv, 256]` + per-(token, head) FP32 scale `[num_tokens, nkv]`.
// Grid: (num_tokens, nkv * 2), Block: 32 (1 warp per (token, k_or_v, head), 8 elements per lane!).
__global__ void __launch_bounds__(32) save_pack_kv_fp8_d256_kernel(
    const __nv_bfloat16* __restrict__ k_cache, const __nv_bfloat16* __restrict__ v_cache,
    const int* __restrict__ block_table, unsigned char* __restrict__ k_fp8,
    unsigned char* __restrict__ v_fp8, float* __restrict__ k_scale, float* __restrict__ v_scale,
    std::uint32_t num_tokens, std::uint32_t nkv, std::uint32_t block_size) {
  glitter_pdl_enter();
  const std::uint32_t tok = blockIdx.x;
  const std::uint32_t hk = blockIdx.y;  // 0..nkv-1 = K, nkv..2*nkv-1 = V
  if (tok >= num_tokens) return;
  const bool is_v = (hk >= nkv);
  const std::uint32_t kvh = is_v ? (hk - nkv) : hk;
  const std::uint32_t lane = threadIdx.x & 31u;

  const int phys = block_table[tok / block_size];
  const std::uint32_t boff = tok % block_size;
  const std::size_t kv_elems = static_cast<std::size_t>(nkv) * 256u;
  const std::size_t cache_off =
      (static_cast<std::size_t>(phys) * block_size + boff) * kv_elems +
      static_cast<std::size_t>(kvh) * 256u;
  const __nv_bfloat16* src = (is_v ? v_cache : k_cache) + cache_off;

  const uint4 xv = reinterpret_cast<const uint4*>(src)[lane];
  const unsigned int xw[4] = {xv.x, xv.y, xv.z, xv.w};
  float xf[8];
  float amax = 0.0f;
#pragma unroll
  for (int i = 0; i < 4; ++i) {
    const float2 f = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&xw[i]));
    xf[2 * i] = f.x;
    xf[2 * i + 1] = f.y;
    amax = fmaxf(amax, fmaxf(fabsf(f.x), fabsf(f.y)));
  }
#pragma unroll
  for (int off = 16; off > 0; off >>= 1) {
    amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, off));
  }
  const float sc = (amax > 0.0f) ? (amax * (1.0f / 448.0f)) : 1.0f;
  const float inv = (amax > 0.0f) ? (448.0f / amax) : 0.0f;
  const std::size_t sc_idx = static_cast<std::size_t>(tok) * nkv + kvh;
  if (lane == 0u) (is_v ? v_scale : k_scale)[sc_idx] = sc;

  unsigned int q0 = 0u, q1 = 0u;
#pragma unroll
  for (int i = 0; i < 4; ++i) {
    __nv_fp8_e4m3 a(xf[i] * inv);
    __nv_fp8_e4m3 b(xf[4 + i] * inv);
    q0 |= static_cast<unsigned int>(a.__x) << (8 * i);
    q1 |= static_cast<unsigned int>(b.__x) << (8 * i);
  }
  unsigned char* dst = (is_v ? v_fp8 : k_fp8) + sc_idx * 256u;
  reinterpret_cast<uint2*>(dst)[lane] = make_uint2(q0, q1);
}

// Unpack flat FP8 K/V `[num_tokens, nkv, 256]` + F32 scales directly into paged BF16 `k_cache` /
// `v_cache` at physical blocks `[base_block .. base_block + ceil(num_tokens/block_size))`.
// Grid: (num_tokens, nkv * 2), Block: 32 (1 warp per (token, k_or_v, head), coalesced uint4 stores!).
__global__ void __launch_bounds__(32) unpack_pack_kv_fp8_d256_kernel(
    const unsigned char* __restrict__ k_fp8, const unsigned char* __restrict__ v_fp8,
    const float* __restrict__ k_scale, const float* __restrict__ v_scale,
    __nv_bfloat16* __restrict__ k_cache, __nv_bfloat16* __restrict__ v_cache, int base_block,
    std::uint32_t num_tokens, std::uint32_t nkv, std::uint32_t block_size) {
  glitter_pdl_enter();
  const std::uint32_t tok = blockIdx.x;
  const std::uint32_t hk = blockIdx.y;
  if (tok >= num_tokens) return;
  const bool is_v = (hk >= nkv);
  const std::uint32_t kvh = is_v ? (hk - nkv) : hk;
  const std::uint32_t lane = threadIdx.x & 31u;

  const std::size_t sc_idx = static_cast<std::size_t>(tok) * nkv + kvh;
  const float sc = (is_v ? v_scale : k_scale)[sc_idx];
  const unsigned char* src = (is_v ? v_fp8 : k_fp8) + sc_idx * 256u;
  const uint2 qv = reinterpret_cast<const uint2*>(src)[lane];
  const unsigned int qw[2] = {qv.x, qv.y};

  unsigned int ow[4];
#pragma unroll
  for (int i = 0; i < 4; ++i) {
    const unsigned int word = qw[i >> 1];
    const int sh = (i & 1) * 16;
    __nv_fp8_e4m3 a, b;
    a.__x = static_cast<unsigned char>((word >> sh) & 0xFFu);
    b.__x = static_cast<unsigned char>((word >> (sh + 8)) & 0xFFu);
    const __nv_bfloat162 p =
        __floats2bfloat162_rn(static_cast<float>(a) * sc, static_cast<float>(b) * sc);
    ow[i] = *reinterpret_cast<const unsigned int*>(&p);
  }

  const int phys = base_block + static_cast<int>(tok / block_size);
  const std::uint32_t boff = tok % block_size;
  const std::size_t kv_elems = static_cast<std::size_t>(nkv) * 256u;
  const std::size_t cache_off =
      (static_cast<std::size_t>(phys) * block_size + boff) * kv_elems +
      static_cast<std::size_t>(kvh) * 256u;
  __nv_bfloat16* dst = (is_v ? v_cache : k_cache) + cache_off;
  reinterpret_cast<uint4*>(dst)[lane] = make_uint4(ow[0], ow[1], ow[2], ow[3]);
}

}  // namespace

void launch_save_pack_gdn_fp8(const float* h_f32, const float* conv_f32, unsigned char* h_fp8,
                              float* h_scale, void* conv_bf16, std::uint32_t nv, std::uint32_t vd,
                              std::uint32_t kd, std::uint32_t conv_dim, void* stream) {
  auto s = static_cast<cudaStream_t>(stream);
  pdl_launch(save_pack_gdn_h_fp8_kernel, dim3(nv), dim3(256), 0, s, h_f32, h_fp8, h_scale,
             vd * kd);
  pdl_launch(save_pack_gdn_conv_bf16_kernel, dim3((conv_dim + 255u) / 256u), dim3(256), 0, s,
             conv_f32, static_cast<__nv_bfloat16*>(conv_bf16), conv_dim);
}

void launch_save_pack_kv_fp8(const void* k_cache, const void* v_cache, const int* block_table,
                             unsigned char* k_fp8, unsigned char* v_fp8, float* k_scale,
                             float* v_scale, std::uint32_t num_tokens, std::uint32_t nkv,
                             std::uint32_t block_size, void* stream) {
  if (num_tokens == 0) return;
  auto s = static_cast<cudaStream_t>(stream);
  pdl_launch(save_pack_kv_fp8_d256_kernel, dim3(num_tokens, nkv * 2u), dim3(32), 0, s,
             static_cast<const __nv_bfloat16*>(k_cache), static_cast<const __nv_bfloat16*>(v_cache),
             block_table, k_fp8, v_fp8, k_scale, v_scale, num_tokens, nkv, block_size);
}

void launch_unpack_pack_kv_fp8(const unsigned char* k_fp8, const unsigned char* v_fp8,
                               const float* k_scale, const float* v_scale, void* k_cache,
                               void* v_cache, int base_block, std::uint32_t num_tokens,
                               std::uint32_t nkv, std::uint32_t block_size, void* stream) {
  if (num_tokens == 0) return;
  auto s = static_cast<cudaStream_t>(stream);
  pdl_launch(unpack_pack_kv_fp8_d256_kernel, dim3(num_tokens, nkv * 2u), dim3(32), 0, s, k_fp8,
             v_fp8, k_scale, v_scale, static_cast<__nv_bfloat16*>(k_cache),
             static_cast<__nv_bfloat16*>(v_cache), base_block, num_tokens, nkv, block_size);
}

}  // namespace glitter::sparkscore
