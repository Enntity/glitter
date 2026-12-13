// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 Enntity Labs
#include "kernels_sparkscore.hpp"

#include <cuda_bf16.h>
#include <cuda_fp8.h>
#include <cuda_runtime.h>

#include "kernels/glitter_pdl.cuh"
#include "kernels/pdl_launch.cuh"

namespace glitter::sparkscore {

namespace {

__device__ __forceinline__ float elem_warp_sum(float v) {
#pragma unroll
  for (int off = 16; off > 0; off >>= 1) {
    v += __shfl_xor_sync(0xffffffffu, v, off);
  }
  return v;
}

__device__ __forceinline__ float elem_block_sum(float v, float* smem) {
  const unsigned int lane = threadIdx.x & 31u;
  const unsigned int warp = threadIdx.x >> 5;
  const unsigned int nwarps = (blockDim.x + 31u) >> 5;
  v = elem_warp_sum(v);
  if (lane == 0u) smem[warp] = v;
  __syncthreads();
  float out = 0.0f;
  if (warp == 0u) {
    out = (lane < nwarps) ? smem[lane] : 0.0f;
    out = elem_warp_sum(out);
    if (lane == 0u) smem[0] = out;
  }
  __syncthreads();
  return smem[0];
}

// Offset-from-1 RMSNorm: out[j] = x[j] * rsqrt(mean(x^2) + eps) * (1 + weight[j]).
// No __restrict__ on input/output so in-place calls (input == output) are alias-safe.
__global__ void rms_norm_offset_kernel(const __nv_bfloat16* input,
                                       const __nv_bfloat16* __restrict__ weight,
                                       __nv_bfloat16* output, std::uint32_t dim, float eps) {
  glitter_pdl_enter();
  __shared__ float smem[32];
  const std::size_t row_off = static_cast<std::size_t>(blockIdx.x) * dim;
  const __nv_bfloat16* x = input + row_off;
  __nv_bfloat16* out = output + row_off;

  float sq = 0.0f;
  const std::uint32_t pairs = dim >> 1;
  const auto* x2 = reinterpret_cast<const __nv_bfloat162*>(x);
  for (std::uint32_t i = threadIdx.x; i < pairs; i += blockDim.x) {
    const __nv_bfloat162 b = x2[i];
    const float f0 = __bfloat162float(__low2bfloat16(b));
    const float f1 = __bfloat162float(__high2bfloat16(b));
    sq += f0 * f0 + f1 * f1;
  }
  if ((dim & 1u) != 0u && threadIdx.x == 0u) {
    const float f = __bfloat162float(x[dim - 1u]);
    sq += f * f;
  }
  const float inv_rms = rsqrtf(elem_block_sum(sq, smem) / static_cast<float>(dim) + eps);

  const auto* w2 = reinterpret_cast<const __nv_bfloat162*>(weight);
  auto* o2 = reinterpret_cast<__nv_bfloat162*>(out);
  for (std::uint32_t i = threadIdx.x; i < pairs; i += blockDim.x) {
    const __nv_bfloat162 xb = x2[i];
    const __nv_bfloat162 wb = w2[i];
    const float y0 = __bfloat162float(__low2bfloat16(xb)) * inv_rms *
                     (1.0f + __bfloat162float(__low2bfloat16(wb)));
    const float y1 = __bfloat162float(__high2bfloat16(xb)) * inv_rms *
                     (1.0f + __bfloat162float(__high2bfloat16(wb)));
    o2[i] = __floats2bfloat162_rn(y0, y1);
  }
  if ((dim & 1u) != 0u && threadIdx.x == 0u) {
    const float y = __bfloat162float(x[dim - 1u]) * inv_rms *
                    (1.0f + __bfloat162float(weight[dim - 1u]));
    out[dim - 1u] = __float2bfloat16(y);
  }
}

// Generic fused residual add + offset-from-1 RMSNorm fallback for non-H5120 hidden sizes.
__global__ void residual_add_rms_norm_generic_kernel(__nv_bfloat16* __restrict__ hidden,
                                                     const __nv_bfloat16* __restrict__ src,
                                                     const __nv_bfloat16* __restrict__ weight,
                                                     __nv_bfloat16* __restrict__ output,
                                                     std::uint32_t dim, float eps) {
  glitter_pdl_enter();
  __shared__ float smem[32];
  const std::size_t row_off = static_cast<std::size_t>(blockIdx.x) * dim;
  __nv_bfloat16* h = hidden + row_off;
  const __nv_bfloat16* s = src + row_off;
  __nv_bfloat16* out = output + row_off;

  float sq = 0.0f;
  for (std::uint32_t i = threadIdx.x; i < dim; i += blockDim.x) {
    const float v = __bfloat162float(h[i]) + __bfloat162float(s[i]);
    h[i] = __float2bfloat16(v);
    sq += v * v;
  }
  const float inv_rms = rsqrtf(elem_block_sum(sq, smem) / static_cast<float>(dim) + eps);
  for (std::uint32_t i = threadIdx.x; i < dim; i += blockDim.x) {
    const float y = __bfloat162float(h[i]) * inv_rms * (1.0f + __bfloat162float(weight[i]));
    out[i] = __float2bfloat16(y);
  }
}

// Per-head SiLU-gated RMSNorm (plain weight, non-offset) used on GDN prefill fallback path.
// One warp handles one (token, head) slice; 8 warps (256 threads) per CTA.
__global__ void __launch_bounds__(256)
    gated_rms_norm_silu_kernel(const __nv_bfloat16* __restrict__ input,
                               const __nv_bfloat16* __restrict__ gate,
                               const __nv_bfloat16* __restrict__ weight,
                               __nv_bfloat16* __restrict__ output, std::uint32_t head_dim,
                               float eps, std::uint32_t input_stride, std::uint32_t gate_stride,
                               std::uint32_t heads, std::uint32_t tokens) {
  glitter_pdl_enter();
  const std::uint32_t lane = threadIdx.x & 31u;
  const std::uint64_t item =
      static_cast<std::uint64_t>(blockIdx.x) * (blockDim.x >> 5) + (threadIdx.x >> 5);
  if (item >= static_cast<std::uint64_t>(tokens) * heads) return;
  const std::uint32_t token = static_cast<std::uint32_t>(item / heads);
  const std::uint32_t head = static_cast<std::uint32_t>(item % heads);

  const __nv_bfloat16* x =
      input + static_cast<std::size_t>(token) * input_stride + static_cast<std::size_t>(head) * head_dim;
  const __nv_bfloat16* g =
      gate + static_cast<std::size_t>(token) * gate_stride + static_cast<std::size_t>(head) * head_dim;
  __nv_bfloat16* out =
      output + static_cast<std::size_t>(token) * input_stride + static_cast<std::size_t>(head) * head_dim;

  float sq = 0.0f;
  for (std::uint32_t d = lane; d < head_dim; d += 32u) {
    const float xf = __bfloat162float(x[d]);
    sq += xf * xf;
  }
  const float inv_rms = rsqrtf(elem_warp_sum(sq) / static_cast<float>(head_dim) + eps);
  for (std::uint32_t d = lane; d < head_dim; d += 32u) {
    const float xf = __bfloat162float(x[d]);
    const float wf = __bfloat162float(weight[d]);
    const float gf = __bfloat162float(g[d]);
    const float silu_g = gf / (1.0f + expf(-gf));
    out[d] = __float2bfloat16(xf * inv_rms * wf * silu_g);
  }
}

// Scalar tail fallback for BF16 residual add when total_elems is not a multiple of 8.
__global__ void bf16_residual_add_scalar_kernel(__nv_bfloat16* __restrict__ residual,
                                                const __nv_bfloat16* __restrict__ src,
                                                std::uint32_t n) {
  glitter_pdl_enter();
  const std::uint32_t i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i < n) {
    residual[i] = __float2bfloat16(__bfloat162float(residual[i]) + __bfloat162float(src[i]));
  }
}

// Scalar tail fallback for BF16 sigmoid gate multiply when total_elems is not a multiple of 8.
__global__ void sigmoid_gate_mul_scalar_kernel(const __nv_bfloat16* __restrict__ attn,
                                               const __nv_bfloat16* __restrict__ gate,
                                               __nv_bfloat16* __restrict__ out, std::uint32_t n) {
  glitter_pdl_enter();
  const std::uint32_t i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i < n) {
    const float x = __bfloat162float(attn[i]);
    const float g = __bfloat162float(gate[i]);
    out[i] = __float2bfloat16(x / (1.0f + expf(-g)));
  }
}

__device__ __forceinline__ std::size_t elem_sf_swz(unsigned int r, unsigned int kb,
                                                   unsigned int k_blks_pad) {
  return (static_cast<std::size_t>(r >> 7) * (k_blks_pad >> 2) + (kb >> 2)) * 512u +
         (r & 31u) * 16u + ((r >> 5) & 3u) * 4u + (kb & 3u);
}

__global__ void embed_gather_kernel(const __nv_bfloat16* __restrict__ table,
                                    const std::uint32_t* __restrict__ token_ids,
                                    __nv_bfloat16* __restrict__ out, std::uint32_t hidden_size) {
  glitter_pdl_enter();
  const std::uint32_t tok = blockIdx.x;
  const std::uint32_t tid = threadIdx.x;
  const std::uint32_t id = token_ids[tok];
  const auto* src = reinterpret_cast<const uint4*>(
      table + static_cast<unsigned long long>(id) * hidden_size);
  auto* dst =
      reinterpret_cast<uint4*>(out + static_cast<unsigned long long>(tok) * hidden_size);
  const std::uint32_t nvec = hidden_size / 8;
  for (std::uint32_t i = tid; i < nvec; i += blockDim.x) {
    dst[i] = src[i];
  }
}

__global__ void splice_vision_rows_kernel(__nv_bfloat16* __restrict__ hidden,
                                          const __nv_bfloat16* __restrict__ vision_rows,
                                          const std::uint32_t* __restrict__ dst_rows,
                                          std::uint32_t hidden_size) {
  glitter_pdl_enter();
  const std::uint32_t vi = blockIdx.x;
  const std::uint32_t dst_r = dst_rows[vi];
  const std::uint32_t tid = threadIdx.x;
  const auto* src = reinterpret_cast<const uint4*>(
      vision_rows + static_cast<unsigned long long>(vi) * hidden_size);
  auto* dst = reinterpret_cast<uint4*>(
      hidden + static_cast<unsigned long long>(dst_r) * hidden_size);
  const std::uint32_t nvec = hidden_size / 8u;
  for (std::uint32_t i = tid; i < nvec; i += blockDim.x) {
    dst[i] = src[i];
  }
}

__global__ void gather_rows_kernel(const __nv_bfloat16* __restrict__ src_all,
                                   const std::uint32_t* __restrict__ row_indices,
                                   __nv_bfloat16* __restrict__ out, std::uint32_t hidden_size) {
  glitter_pdl_enter();
  const std::uint32_t out_row = blockIdx.x;
  const std::uint32_t src_row = row_indices[out_row];
  const std::uint32_t tid = threadIdx.x;
  const auto* src = reinterpret_cast<const uint4*>(
      src_all + static_cast<unsigned long long>(src_row) * hidden_size);
  auto* dst =
      reinterpret_cast<uint4*>(out + static_cast<unsigned long long>(out_row) * hidden_size);
  const std::uint32_t nvec = hidden_size / 8;
  for (std::uint32_t i = tid; i < nvec; i += blockDim.x) {
    dst[i] = src[i];
  }
}

// Vectorized uint4 residual_add (8 BF16 elements per thread)
__global__ void bf16_residual_add_vec8_kernel(__nv_bfloat16* __restrict__ residual,
                                              const __nv_bfloat16* __restrict__ src,
                                              std::uint32_t nvec8) {
  glitter_pdl_enter();
  const std::uint32_t i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= nvec8) return;
  const uint4 rv = reinterpret_cast<const uint4*>(residual)[i];
  const uint4 sv = reinterpret_cast<const uint4*>(src)[i];
  const unsigned int rw[4] = {rv.x, rv.y, rv.z, rv.w};
  const unsigned int sw[4] = {sv.x, sv.y, sv.z, sv.w};
  unsigned int ow[4];
#pragma unroll
  for (int k = 0; k < 4; ++k) {
    const float2 rf = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&rw[k]));
    const float2 sf = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&sw[k]));
    const __nv_bfloat162 p = __floats2bfloat162_rn(rf.x + sf.x, rf.y + sf.y);
    ow[k] = *reinterpret_cast<const unsigned int*>(&p);
  }
  reinterpret_cast<uint4*>(residual)[i] = make_uint4(ow[0], ow[1], ow[2], ow[3]);
}

// Vectorized uint4 sigmoid_gate_mul: out = attn * sigmoid(gate)
__global__ void sigmoid_gate_mul_vec8_kernel(const __nv_bfloat16* __restrict__ attn,
                                             const __nv_bfloat16* __restrict__ gate,
                                             __nv_bfloat16* __restrict__ out,
                                             std::uint32_t nvec8) {
  glitter_pdl_enter();
  const std::uint32_t i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= nvec8) return;
  const uint4 av = reinterpret_cast<const uint4*>(attn)[i];
  const uint4 gv = reinterpret_cast<const uint4*>(gate)[i];
  const unsigned int aw[4] = {av.x, av.y, av.z, av.w};
  const unsigned int gw[4] = {gv.x, gv.y, gv.z, gv.w};
  unsigned int ow[4];
#pragma unroll
  for (int k = 0; k < 4; ++k) {
    const float2 af = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&aw[k]));
    const float2 gf = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&gw[k]));
    const float y0 = af.x * __frcp_rn(1.0f + __expf(-gf.x));
    const float y1 = af.y * __frcp_rn(1.0f + __expf(-gf.y));
    const __nv_bfloat162 p = __floats2bfloat162_rn(y0, y1);
    ow[k] = *reinterpret_cast<const unsigned int*>(&p);
  }
  reinterpret_cast<uint4*>(out)[i] = make_uint4(ow[0], ow[1], ow[2], ow[3]);
}

// 100%-coalesced warp-row fused `attn * sigmoid(gate)` -> packed NVFP4 + 128x4 swizzled scales!
// Grid: (ceil(K / 512), align128(rows)), Block: 64 (2 warps, 8 contiguous BF16s/thread = 1 uint4!).
// Pairs of adjacent threads `(2*kb, 2*kb+1)` share 1 NVFP4 block-16 via 1-cycle warp shuffle.
__global__ void __launch_bounds__(64) sigmoid_gate_mul_quant_fp4_swz_tiled_kernel(
    const __nv_bfloat16* __restrict__ attn, const __nv_bfloat16* __restrict__ gate,
    unsigned char* __restrict__ q_out, unsigned char* __restrict__ s_swz_out, std::uint32_t rows,
    std::uint32_t K, float inv_g_a) {
  glitter_pdl_enter();
  const std::uint32_t r = blockIdx.y;
  const std::uint32_t t = blockIdx.x * 64u + threadIdx.x;  // 8-elem chunk index
  const std::uint32_t kb = t >> 1;                         // 16-elem block index
  const std::uint32_t k_blks = K >> 4;
  const std::uint32_t k_pad = (k_blks + 3u) & ~3u;
  const std::uint32_t lane = threadIdx.x & 31u;

  unsigned int s0 = 0u;
  if (r < rows && kb < k_blks) {
    const std::size_t off = static_cast<std::size_t>(r) * K + static_cast<std::size_t>(t) * 8u;
    const uint4 av = *reinterpret_cast<const uint4*>(attn + off);
    const uint4 gv = *reinterpret_cast<const uint4*>(gate + off);
    const unsigned int aw[4] = {av.x, av.y, av.z, av.w};
    const unsigned int gw[4] = {gv.x, gv.y, gv.z, gv.w};
    float v[8];
    float amax = 0.0f;
#pragma unroll
    for (int k = 0; k < 4; ++k) {
      const float2 af = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&aw[k]));
      const float2 gf = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&gw[k]));
      v[2 * k] = af.x * __frcp_rn(1.0f + __expf(-gf.x));
      v[2 * k + 1] = af.y * __frcp_rn(1.0f + __expf(-gf.y));
      amax = fmaxf(amax, fmaxf(fabsf(v[2 * k]), fabsf(v[2 * k + 1])));
    }
    amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 1));
    const float inv_g6 = inv_g_a * (1.0f / 6.0f);
    const float g_a = __frcp_rn(inv_g_a);
    __nv_fp8_e4m3 f8(amax * inv_g6);
    s0 = static_cast<unsigned int>(f8.__x);
    const float dec = __fmul_rn(static_cast<float>(f8), g_a);
    const float inv = (dec > 0.0f) ? __frcp_rn(dec) : 0.0f;
    unsigned int packed = 0u;
#pragma unroll
    for (int k = 0; k < 4; ++k) {
      unsigned int b;
      asm("{ .reg .b8 q; cvt.rn.satfinite.e2m1x2.f32 q, %2, %1; cvt.u32.u8 %0, q; }"
          : "=r"(b)
          : "f"(__fmul_rn(v[2 * k], inv)), "f"(__fmul_rn(v[2 * k + 1], inv)));
      packed |= b << (8 * k);
    }
    reinterpret_cast<std::uint32_t*>(q_out + static_cast<std::size_t>(r) * (K >> 1))[t] = packed;
  } else {
    // Keep all 32 lanes active for shuffle below
    (void)__shfl_xor_sync(0xffffffffu, 0.0f, 1);
  }

  const unsigned int s1 = __shfl_down_sync(0xffffffffu, s0, 2);
  const unsigned int s2 = __shfl_down_sync(0xffffffffu, s0, 4);
  const unsigned int s3 = __shfl_down_sync(0xffffffffu, s0, 6);
  if ((lane & 7u) == 0u && kb < k_pad) {
    const std::uint32_t sw = s0 | (s1 << 8) | (s2 << 16) | (s3 << 24);
    *reinterpret_cast<std::uint32_t*>(s_swz_out + elem_sf_swz(r, kb, k_pad)) = sw;
  }
}

__device__ __forceinline__ float elem_pow2_scale(float amax, float max_code) {
  if (!(amax > 0.0f)) return 1.0f;
  const float raw = amax / max_code;
  unsigned int bits = __float_as_uint(raw);
  if (bits & 0x7FFFFFu) bits = (bits & 0xFF800000u) + 0x00800000u;
  return __uint_as_float(bits);
}

// 100%-coalesced 640-thread (20-warp) fused residual_add + offset-from-1 RMSNorm for H == 5120!
// Each thread owns 8 contiguous BF16s = 1 uint4 = 16 bytes -> 512B coalesced warp burst!
// Template modes:
//   QUANT_MODE == 0: BF16 output only (`normed_bf16`)
//   QUANT_MODE == 1: optional BF16 output + packed NVFP4 + 128x4 swizzled scales (handles pad rows!)
//   QUANT_MODE == 2: optional BF16 output + per-token dynamic E4M3 FP8 (`q_out` + `ag_out`)
template <int QUANT_MODE>
__global__ void __launch_bounds__(640, 2) residual_add_rms_norm_h5120_kernel(
    __nv_bfloat16* __restrict__ hidden, const __nv_bfloat16* __restrict__ src,
    const __nv_bfloat16* __restrict__ weight, __nv_bfloat16* __restrict__ normed_bf16,
    unsigned char* __restrict__ q_out, unsigned char* __restrict__ s_swz_out,
    float* __restrict__ ag_out, std::uint32_t rows, float eps, float inv_scale) {
  glitter_pdl_enter();
  const std::uint32_t r = blockIdx.x;
  const std::uint32_t tid = threadIdx.x;  // 0..639 = 8-elem chunk index
  const std::uint32_t warp = tid >> 5;
  const std::uint32_t lane = tid & 31u;
  constexpr std::uint32_t H = 5120u;
  constexpr std::uint32_t K_BLKS = 320u;  // 320 % 4 == 0

  if (r >= rows) {
    if constexpr (QUANT_MODE == 1) {
      if ((lane & 7u) == 0u) {
        *reinterpret_cast<std::uint32_t*>(s_swz_out + elem_sf_swz(r, tid >> 1, K_BLKS)) = 0u;
      }
    }
    return;
  }

  __nv_bfloat16* h_ptr = hidden + static_cast<std::size_t>(r) * H + static_cast<std::size_t>(tid) * 8u;
  const __nv_bfloat16* s_ptr = src + static_cast<std::size_t>(r) * H + static_cast<std::size_t>(tid) * 8u;
  const __nv_bfloat16* w_ptr = weight + static_cast<std::size_t>(tid) * 8u;

  const uint4 hv = *reinterpret_cast<const uint4*>(h_ptr);
  const uint4 sv = *reinterpret_cast<const uint4*>(s_ptr);
  const unsigned int hw[4] = {hv.x, hv.y, hv.z, hv.w};
  const unsigned int sw[4] = {sv.x, sv.y, sv.z, sv.w};

  float nv[8];
  unsigned int nhw[4];
  float sum_sq = 0.0f;
#pragma unroll
  for (int k = 0; k < 4; ++k) {
    const float2 hf = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&hw[k]));
    const float2 sf = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&sw[k]));
    const __nv_bfloat162 p = __floats2bfloat162_rn(hf.x + sf.x, hf.y + sf.y);
    nhw[k] = *reinterpret_cast<const unsigned int*>(&p);
    const float2 rf = __bfloat1622float2(p);
    nv[2 * k] = rf.x;
    nv[2 * k + 1] = rf.y;
    sum_sq += rf.x * rf.x + rf.y * rf.y;
  }
  *reinterpret_cast<uint4*>(h_ptr) = make_uint4(nhw[0], nhw[1], nhw[2], nhw[3]);

  // 20-warp block reduction
#pragma unroll
  for (int off = 16; off > 0; off >>= 1) {
    sum_sq += __shfl_xor_sync(0xffffffffu, sum_sq, off);
  }
  __shared__ float warp_sums[20];
  if (lane == 0u) warp_sums[warp] = sum_sq;
  __syncthreads();
  if (warp == 0u) {
    float v = (lane < 20u) ? warp_sums[lane] : 0.0f;
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) v += __shfl_xor_sync(0xffffffffu, v, off);
    if (lane == 0u) warp_sums[0] = rsqrtf(v * (1.0f / 5120.0f) + eps);
  }
  __syncthreads();
  const float inv_rms = warp_sums[0];

  const uint4 wv = *reinterpret_cast<const uint4*>(w_ptr);
  const unsigned int ww[4] = {wv.x, wv.y, wv.z, wv.w};

  float y[8];
  unsigned int ow[4];
#pragma unroll
  for (int k = 0; k < 4; ++k) {
    const float2 wf = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&ww[k]));
    const __nv_bfloat162 p =
        __floats2bfloat162_rn(nv[2 * k] * inv_rms * (1.0f + wf.x),
                              nv[2 * k + 1] * inv_rms * (1.0f + wf.y));
    ow[k] = *reinterpret_cast<const unsigned int*>(&p);
    if constexpr (QUANT_MODE != 0) {
      const float2 yf = __bfloat1622float2(p);
      y[2 * k] = yf.x;
      y[2 * k + 1] = yf.y;
    }
  }
  if (normed_bf16 != nullptr) {
    __nv_bfloat16* out_ptr =
        normed_bf16 + static_cast<std::size_t>(r) * H + static_cast<std::size_t>(tid) * 8u;
    *reinterpret_cast<uint4*>(out_ptr) = make_uint4(ow[0], ow[1], ow[2], ow[3]);
  }

  if constexpr (QUANT_MODE == 1) {
    float amax = 0.0f;
#pragma unroll
    for (int k = 0; k < 8; ++k) amax = fmaxf(amax, fabsf(y[k]));
    amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 1));
    const float inv_g6 = inv_scale * (1.0f / 6.0f);
    const float g_a = __frcp_rn(inv_scale);
    __nv_fp8_e4m3 f8(amax * inv_g6);
    const unsigned int s0 = static_cast<unsigned int>(f8.__x);
    const unsigned int s1 = __shfl_down_sync(0xffffffffu, s0, 2);
    const unsigned int s2 = __shfl_down_sync(0xffffffffu, s0, 4);
    const unsigned int s3 = __shfl_down_sync(0xffffffffu, s0, 6);
    if ((lane & 7u) == 0u) {
      const std::uint32_t sw_pack = s0 | (s1 << 8) | (s2 << 16) | (s3 << 24);
      *reinterpret_cast<std::uint32_t*>(s_swz_out + elem_sf_swz(r, tid >> 1, K_BLKS)) = sw_pack;
    }
    const float dec = __fmul_rn(static_cast<float>(f8), g_a);
    const float inv = (dec > 0.0f) ? __frcp_rn(dec) : 0.0f;
    unsigned int packed = 0u;
#pragma unroll
    for (int k = 0; k < 4; ++k) {
      unsigned int b;
      asm("{ .reg .b8 q; cvt.rn.satfinite.e2m1x2.f32 q, %2, %1; cvt.u32.u8 %0, q; }"
          : "=r"(b)
          : "f"(__fmul_rn(y[2 * k], inv)), "f"(__fmul_rn(y[2 * k + 1], inv)));
      packed |= b << (8 * k);
    }
    reinterpret_cast<std::uint32_t*>(q_out + static_cast<std::size_t>(r) * (H >> 1))[tid] = packed;
  } else if constexpr (QUANT_MODE == 2) {
    float amax = 0.0f;
#pragma unroll
    for (int k = 0; k < 8; ++k) amax = fmaxf(amax, fabsf(y[k]));
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, off));
    if (lane == 0u) warp_sums[warp] = amax;
    __syncthreads();
    if (warp == 0u) {
      float m = (lane < 20u) ? warp_sums[lane] : 0.0f;
#pragma unroll
      for (int off = 16; off > 0; off >>= 1) m = fmaxf(m, __shfl_xor_sync(0xffffffffu, m, off));
      if (lane == 0u) {
        const float sc = elem_pow2_scale(m, 448.0f);
        warp_sums[0] = 1.0f / sc;
        ag_out[r] = sc;
      }
    }
    __syncthreads();
    const float inv = warp_sums[0];
    unsigned int o[2] = {0u, 0u};
#pragma unroll
    for (int k = 0; k < 4; ++k) {
      unsigned short pair;
      asm("cvt.rn.satfinite.e4m3x2.f32 %0, %1, %2;"
          : "=h"(pair)
          : "f"(y[2 * k + 1] * inv), "f"(y[2 * k] * inv));
      o[k >> 1] |= static_cast<unsigned int>(pair) << (16 * (k & 1));
    }
    reinterpret_cast<uint2*>(q_out + static_cast<std::size_t>(r) * H)[tid] = make_uint2(o[0], o[1]);
  }
}

// Fused GDN gated RMSNorm (w * silu(z), 48 heads x 128 head_dim = 6144) + per-token dynamic FP8 quant!
// Grid: tokens, Block: 384 (12 warps -> 4 heads/warp, 4 elems/lane -> 16 floats in registers!).
// Eliminates writing and re-reading [M, 6144] BF16 + 48 `dl_quant_fp8` launches per pass!
__global__ void __launch_bounds__(384, 2) gated_rms_norm_quant_fp8_d128_h48_kernel(
    const __nv_bfloat16* __restrict__ input, const __nv_bfloat16* __restrict__ gate,
    const __nv_bfloat16* __restrict__ weight, unsigned char* __restrict__ q_fp8_out,
    float* __restrict__ ag_out, float eps, std::uint32_t input_stride, std::uint32_t gate_stride,
    std::uint32_t tokens) {
  glitter_pdl_enter();
  const std::uint32_t tok = blockIdx.x;
  if (tok >= tokens) return;
  const std::uint32_t warp = threadIdx.x >> 5;
  const std::uint32_t lane = threadIdx.x & 31u;

  // Load 4 weights once (shared across all 48 heads, 128 elements total -> 4 per lane!)
  const uint2 wv = reinterpret_cast<const uint2*>(weight)[lane];
  const float2 wf0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&wv.x));
  const float2 wf1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&wv.y));
  const float w[4] = {wf0.x, wf0.y, wf1.x, wf1.y};

  const __nv_bfloat16* in_row = input + static_cast<std::size_t>(tok) * input_stride;
  const __nv_bfloat16* g_row = gate + static_cast<std::size_t>(tok) * gate_stride;

  float y[4][4];
  float amax = 0.0f;
#pragma unroll
  for (int hi = 0; hi < 4; ++hi) {
    const std::uint32_t h = warp * 4u + static_cast<std::uint32_t>(hi);
    const uint2 xv = reinterpret_cast<const uint2*>(in_row + h * 128u)[lane];
    const uint2 zv = reinterpret_cast<const uint2*>(g_row + h * 128u)[lane];
    const float2 xf0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&xv.x));
    const float2 xf1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&xv.y));
    const float2 zf0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&zv.x));
    const float2 zf1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&zv.y));
    float sq = xf0.x * xf0.x + xf0.y * xf0.y + xf1.x * xf1.x + xf1.y * xf1.y;
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) sq += __shfl_xor_sync(0xffffffffu, sq, off);
    const float inv_rms = rsqrtf(sq * (1.0f / 128.0f) + eps);
    const float xs[4] = {xf0.x, xf0.y, xf1.x, xf1.y};
    const float zs[4] = {zf0.x, zf0.y, zf1.x, zf1.y};
#pragma unroll
    for (int k = 0; k < 4; ++k) {
      const float silu_z = zs[k] * __frcp_rn(1.0f + __expf(-zs[k]));
      // Match BF16 intermediate precision of unfused gated_rms_norm -> dl_quant_fp8
      const float val = __bfloat162float(__float2bfloat16(xs[k] * inv_rms * w[k] * silu_z));
      y[hi][k] = val;
      amax = fmaxf(amax, fabsf(val));
    }
  }

  // 12-warp block max -> power-of-two per-token FP8 scale
#pragma unroll
  for (int off = 16; off > 0; off >>= 1) amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, off));
  __shared__ float warp_max[12];
  if (lane == 0u) warp_max[warp] = amax;
  __syncthreads();
  if (warp == 0u) {
    float m = (lane < 12u) ? warp_max[lane] : 0.0f;
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) m = fmaxf(m, __shfl_xor_sync(0xffffffffu, m, off));
    if (lane == 0u) {
      const float sc = elem_pow2_scale(m, 448.0f);
      warp_max[0] = 1.0f / sc;
      ag_out[tok] = sc;
    }
  }
  __syncthreads();
  const float inv = warp_max[0];

  unsigned char* out_row = q_fp8_out + static_cast<std::size_t>(tok) * 6144u;
#pragma unroll
  for (int hi = 0; hi < 4; ++hi) {
    const std::uint32_t h = warp * 4u + static_cast<std::uint32_t>(hi);
    unsigned short p0, p1;
    asm("cvt.rn.satfinite.e4m3x2.f32 %0, %1, %2;" : "=h"(p0) : "f"(y[hi][1] * inv), "f"(y[hi][0] * inv));
    asm("cvt.rn.satfinite.e4m3x2.f32 %0, %1, %2;" : "=h"(p1) : "f"(y[hi][3] * inv), "f"(y[hi][2] * inv));
    const unsigned int packed = static_cast<unsigned int>(p0) | (static_cast<unsigned int>(p1) << 16);
    reinterpret_cast<unsigned int*>(out_row + h * 128u)[lane] = packed;
  }
}

// Fused GDN gated RMSNorm (w * silu(z), 48 heads x 128 = 6144) -> NVFP4 + 128x4 swizzled scales!
// Grid: align128(tokens), Block: 384 (12 warps -> 4 heads/warp, 4 elems/lane; 4 lanes = 1 block-16).
__global__ void __launch_bounds__(384, 2) gated_rms_norm_quant_fp4_swz_d128_h48_kernel(
    const __nv_bfloat16* __restrict__ input, const __nv_bfloat16* __restrict__ gate,
    const __nv_bfloat16* __restrict__ weight, unsigned char* __restrict__ q_out,
    unsigned char* __restrict__ s_swz_out, float eps, std::uint32_t input_stride,
    std::uint32_t gate_stride, std::uint32_t tokens, float inv_g_a) {
  glitter_pdl_enter();
  const std::uint32_t tok = blockIdx.x;
  const std::uint32_t warp = threadIdx.x >> 5;
  const std::uint32_t lane = threadIdx.x & 31u;
  constexpr std::uint32_t K_BLKS = 384u;  // 6144 / 16 = 384 (% 4 == 0)

  if (tok >= tokens) {
    if ((lane & 15u) == 0u) {
#pragma unroll
      for (int hi = 0; hi < 4; ++hi) {
        const std::uint32_t h = warp * 4u + static_cast<std::uint32_t>(hi);
        const std::uint32_t kb = h * 8u + (lane >> 2);
        *reinterpret_cast<std::uint32_t*>(s_swz_out + elem_sf_swz(tok, kb, K_BLKS)) = 0u;
      }
    }
    return;
  }

  const uint2 wv = reinterpret_cast<const uint2*>(weight)[lane];
  const float2 wf0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&wv.x));
  const float2 wf1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&wv.y));
  const float w[4] = {wf0.x, wf0.y, wf1.x, wf1.y};

  const __nv_bfloat16* in_row = input + static_cast<std::size_t>(tok) * input_stride;
  const __nv_bfloat16* g_row = gate + static_cast<std::size_t>(tok) * gate_stride;
  unsigned char* out_row = q_out + static_cast<std::size_t>(tok) * 3072u;
  const float inv_g6 = inv_g_a * (1.0f / 6.0f);
  const float g_a = __frcp_rn(inv_g_a);

#pragma unroll
  for (int hi = 0; hi < 4; ++hi) {
    const std::uint32_t h = warp * 4u + static_cast<std::uint32_t>(hi);
    const uint2 xv = reinterpret_cast<const uint2*>(in_row + h * 128u)[lane];
    const uint2 zv = reinterpret_cast<const uint2*>(g_row + h * 128u)[lane];
    const float2 xf0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&xv.x));
    const float2 xf1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&xv.y));
    const float2 zf0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&zv.x));
    const float2 zf1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&zv.y));
    float sq = xf0.x * xf0.x + xf0.y * xf0.y + xf1.x * xf1.x + xf1.y * xf1.y;
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) sq += __shfl_xor_sync(0xffffffffu, sq, off);
    const float inv_rms = rsqrtf(sq * (1.0f / 128.0f) + eps);
    const float xs[4] = {xf0.x, xf0.y, xf1.x, xf1.y};
    const float zs[4] = {zf0.x, zf0.y, zf1.x, zf1.y};
    float y[4];
    float amax = 0.0f;
#pragma unroll
    for (int k = 0; k < 4; ++k) {
      const float silu_z = zs[k] * __frcp_rn(1.0f + __expf(-zs[k]));
      y[k] = __bfloat162float(__float2bfloat16(xs[k] * inv_rms * w[k] * silu_z));
      amax = fmaxf(amax, fabsf(y[k]));
    }
    // 4 adjacent lanes = 16 contiguous elements = 1 exact NVFP4 block
    amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 1));
    amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 2));
    __nv_fp8_e4m3 f8(amax * inv_g6);
    const unsigned int s0 = static_cast<unsigned int>(f8.__x);
    const unsigned int s1 = __shfl_down_sync(0xffffffffu, s0, 4);
    const unsigned int s2 = __shfl_down_sync(0xffffffffu, s0, 8);
    const unsigned int s3 = __shfl_down_sync(0xffffffffu, s0, 12);
    if ((lane & 15u) == 0u) {
      const std::uint32_t kb = h * 8u + (lane >> 2);
      const std::uint32_t sw_pack = s0 | (s1 << 8) | (s2 << 16) | (s3 << 24);
      *reinterpret_cast<std::uint32_t*>(s_swz_out + elem_sf_swz(tok, kb, K_BLKS)) = sw_pack;
    }
    const float dec = __fmul_rn(static_cast<float>(f8), g_a);
    const float inv = (dec > 0.0f) ? __frcp_rn(dec) : 0.0f;
    unsigned int b0, b1;
    asm("{ .reg .b8 q; cvt.rn.satfinite.e2m1x2.f32 q, %2, %1; cvt.u32.u8 %0, q; }"
        : "=r"(b0)
        : "f"(__fmul_rn(y[0], inv)), "f"(__fmul_rn(y[1], inv)));
    asm("{ .reg .b8 q; cvt.rn.satfinite.e2m1x2.f32 q, %2, %1; cvt.u32.u8 %0, q; }"
        : "=r"(b1)
        : "f"(__fmul_rn(y[2], inv)), "f"(__fmul_rn(y[3], inv)));
    const std::uint16_t packed = static_cast<std::uint16_t>(b0 | (b1 << 8));
    reinterpret_cast<std::uint16_t*>(out_row + h * 64u)[lane] = packed;
  }
}

// Exact FP32 GPU readout dot product: 1 CTA (256 threads) per (branch, option) pair.
__global__ void __launch_bounds__(256) gpu_readout_logits_kernel(
    const __nv_bfloat16* __restrict__ normed_bf16, const float* __restrict__ readout_f32,
    const std::uint32_t* __restrict__ branch_of, const std::uint32_t* __restrict__ code_idx,
    float* __restrict__ logits_out, std::uint32_t total_pairs, std::uint32_t hidden_size) {
  glitter_pdl_enter();
  const std::uint32_t pid = blockIdx.x;
  if (pid >= total_pairs) return;
  const std::uint32_t br = branch_of[pid];
  const std::uint32_t ci = code_idx[pid];
  if (ci == 0xFFFFFFFFu) {
    if (threadIdx.x == 0) logits_out[pid] = -1e9f;
    return;
  }
  const __nv_bfloat16* x = normed_bf16 + static_cast<std::size_t>(br) * hidden_size;
  const float* w = readout_f32 + static_cast<std::size_t>(ci) * hidden_size;
  double acc = 0.0;
  const std::uint32_t nvec = hidden_size / 8u;
  for (std::uint32_t i = threadIdx.x; i < nvec; i += blockDim.x) {
    const uint4 xv = reinterpret_cast<const uint4*>(x)[i];
    const float4 w0 = reinterpret_cast<const float4*>(w + i * 8u)[0];
    const float4 w1 = reinterpret_cast<const float4*>(w + i * 8u)[1];
    const float2 f0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&xv.x));
    const float2 f1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&xv.y));
    const float2 f2 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&xv.z));
    const float2 f3 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&xv.w));
    acc += static_cast<double>(f0.x) * w0.x + static_cast<double>(f0.y) * w0.y +
           static_cast<double>(f1.x) * w0.z + static_cast<double>(f1.y) * w0.w +
           static_cast<double>(f2.x) * w1.x + static_cast<double>(f2.y) * w1.y +
           static_cast<double>(f3.x) * w1.z + static_cast<double>(f3.y) * w1.w;
  }
  __shared__ double sm[8];
  const std::uint32_t warp = threadIdx.x >> 5;
  const std::uint32_t lane = threadIdx.x & 31u;
  for (int off = 16; off > 0; off >>= 1) {
    acc += __shfl_xor_sync(0xffffffffu, acc, off);
  }
  if (lane == 0u) sm[warp] = acc;
  __syncthreads();
  if (warp == 0u) {
    double v = (lane < 8u) ? sm[lane] : 0.0;
    for (int off = 4; off > 0; off >>= 1) {
      v += __shfl_xor_sync(0xffffffffu, v, off);
    }
    if (lane == 0u) logits_out[pid] = static_cast<float>(v);
  }
}

}  // namespace

void launch_rms_norm_offset(const void* input_bf16, const void* weight_bf16, void* output_bf16,
                            std::uint32_t rows, std::uint32_t dim, float eps, void* stream) {
  if (rows == 0) return;
  auto s = static_cast<cudaStream_t>(stream);
  const std::uint32_t threads = dim < 1024u ? dim : 1024u;
  pdl_launch(rms_norm_offset_kernel, dim3(rows), dim3(threads), 0, s,
             static_cast<const __nv_bfloat16*>(input_bf16),
             static_cast<const __nv_bfloat16*>(weight_bf16),
             static_cast<__nv_bfloat16*>(output_bf16), dim, eps);
}

void launch_residual_add_rms_norm(void* hidden_bf16, const void* src_bf16, const void* weight_bf16,
                                  void* output_bf16, std::uint32_t rows, std::uint32_t dim,
                                  float eps, void* stream) {
  if (rows == 0) return;
  auto s = static_cast<cudaStream_t>(stream);
  if (dim == 5120u) {
    pdl_launch(residual_add_rms_norm_h5120_kernel<0>, dim3(rows), dim3(640), 0, s,
               static_cast<__nv_bfloat16*>(hidden_bf16),
               static_cast<const __nv_bfloat16*>(src_bf16),
               static_cast<const __nv_bfloat16*>(weight_bf16),
               static_cast<__nv_bfloat16*>(output_bf16), static_cast<unsigned char*>(nullptr),
               static_cast<unsigned char*>(nullptr), static_cast<float*>(nullptr), rows, eps, 1.0f);
    return;
  }
  const std::uint32_t threads = dim < 512u ? 256u : 512u;
  pdl_launch(residual_add_rms_norm_generic_kernel, dim3(rows), dim3(threads), 0, s,
             static_cast<__nv_bfloat16*>(hidden_bf16), static_cast<const __nv_bfloat16*>(src_bf16),
             static_cast<const __nv_bfloat16*>(weight_bf16),
             static_cast<__nv_bfloat16*>(output_bf16), dim, eps);
}

void launch_residual_add_rms_norm_quant_fp4_swz(void* hidden_bf16, const void* src_bf16,
                                                const void* weight_bf16, void* opt_normed_bf16,
                                                void* q_out, void* s_swz_out, std::uint32_t rows,
                                                std::uint32_t dim, float eps, float inv_g_a,
                                                void* stream) {
  if (rows == 0) return;
  auto s = static_cast<cudaStream_t>(stream);
  (void)dim;
  const std::uint32_t m_pad = (rows + 127u) & ~127u;
  pdl_launch(residual_add_rms_norm_h5120_kernel<1>, dim3(m_pad), dim3(640), 0, s,
             static_cast<__nv_bfloat16*>(hidden_bf16), static_cast<const __nv_bfloat16*>(src_bf16),
             static_cast<const __nv_bfloat16*>(weight_bf16),
             static_cast<__nv_bfloat16*>(opt_normed_bf16), static_cast<unsigned char*>(q_out),
             static_cast<unsigned char*>(s_swz_out), static_cast<float*>(nullptr), rows, eps,
             inv_g_a);
}

void launch_residual_add_rms_norm_quant_fp8_dyn(void* hidden_bf16, const void* src_bf16,
                                                const void* weight_bf16, void* opt_normed_bf16,
                                                void* q_fp8_out, float* ag_out, std::uint32_t rows,
                                                std::uint32_t dim, float eps, void* stream) {
  if (rows == 0) return;
  auto s = static_cast<cudaStream_t>(stream);
  (void)dim;
  pdl_launch(residual_add_rms_norm_h5120_kernel<2>, dim3(rows), dim3(640), 0, s,
             static_cast<__nv_bfloat16*>(hidden_bf16), static_cast<const __nv_bfloat16*>(src_bf16),
             static_cast<const __nv_bfloat16*>(weight_bf16),
             static_cast<__nv_bfloat16*>(opt_normed_bf16), static_cast<unsigned char*>(q_fp8_out),
             static_cast<unsigned char*>(nullptr), ag_out, rows, eps, 1.0f);
}

void launch_gated_rms_norm_quant_fp8_dyn(const void* input_bf16, const void* gate_bf16,
                                         const void* weight_bf16, void* q_fp8_out, float* ag_out,
                                         std::uint32_t head_dim, float eps,
                                         std::uint32_t input_stride, std::uint32_t gate_stride,
                                         std::uint32_t heads, std::uint32_t tokens, void* stream) {
  if (tokens == 0) return;
  auto s = static_cast<cudaStream_t>(stream);
  (void)head_dim;
  (void)heads;
  pdl_launch(gated_rms_norm_quant_fp8_d128_h48_kernel, dim3(tokens), dim3(384), 0, s,
             static_cast<const __nv_bfloat16*>(input_bf16),
             static_cast<const __nv_bfloat16*>(gate_bf16),
             static_cast<const __nv_bfloat16*>(weight_bf16),
             static_cast<unsigned char*>(q_fp8_out), ag_out, eps, input_stride, gate_stride,
             tokens);
}

void launch_gated_rms_norm_quant_fp4_swz(const void* input_bf16, const void* gate_bf16,
                                         const void* weight_bf16, void* q_out, void* s_swz_out,
                                         std::uint32_t head_dim, float eps,
                                         std::uint32_t input_stride, std::uint32_t gate_stride,
                                         std::uint32_t heads, std::uint32_t tokens, float inv_g_a,
                                         void* stream) {
  if (tokens == 0) return;
  auto s = static_cast<cudaStream_t>(stream);
  (void)head_dim;
  (void)heads;
  const std::uint32_t m_pad = (tokens + 127u) & ~127u;
  pdl_launch(gated_rms_norm_quant_fp4_swz_d128_h48_kernel, dim3(m_pad), dim3(384), 0, s,
             static_cast<const __nv_bfloat16*>(input_bf16),
             static_cast<const __nv_bfloat16*>(gate_bf16),
             static_cast<const __nv_bfloat16*>(weight_bf16), static_cast<unsigned char*>(q_out),
             static_cast<unsigned char*>(s_swz_out), eps, input_stride, gate_stride, tokens,
             inv_g_a);
}

void launch_bf16_residual_add(void* residual_bf16, const void* src_bf16, std::uint32_t total_elems,
                              void* stream) {
  if (total_elems == 0) return;
  auto s = static_cast<cudaStream_t>(stream);
  if ((total_elems & 7u) == 0u) {
    const std::uint32_t nvec8 = total_elems >> 3;
    pdl_launch(bf16_residual_add_vec8_kernel, dim3((nvec8 + 255u) / 256u), dim3(256), 0, s,
               static_cast<__nv_bfloat16*>(residual_bf16),
               static_cast<const __nv_bfloat16*>(src_bf16), nvec8);
    return;
  }
  pdl_launch(bf16_residual_add_scalar_kernel, dim3((total_elems + 255u) / 256u), dim3(256), 0, s,
             static_cast<__nv_bfloat16*>(residual_bf16),
             static_cast<const __nv_bfloat16*>(src_bf16), total_elems);
}

void launch_gated_rms_norm_prefill(const void* input_bf16, const void* gate_bf16,
                                   const void* weight_bf16, void* output_bf16,
                                   std::uint32_t head_dim, float eps, std::uint32_t input_stride,
                                   std::uint32_t gate_stride, std::uint32_t heads,
                                   std::uint32_t tokens, void* stream) {
  if (tokens == 0) return;
  auto s = static_cast<cudaStream_t>(stream);
  const std::uint32_t total_heads = tokens * heads;
  const std::uint32_t blocks = (total_heads + 7u) / 8u;
  pdl_launch(gated_rms_norm_silu_kernel, dim3(blocks), dim3(256), 0, s,
             static_cast<const __nv_bfloat16*>(input_bf16),
             static_cast<const __nv_bfloat16*>(gate_bf16),
             static_cast<const __nv_bfloat16*>(weight_bf16),
             static_cast<__nv_bfloat16*>(output_bf16), head_dim, eps, input_stride, gate_stride,
             heads, tokens);
}

void launch_sigmoid_gate_mul(const void* attn_bf16, const void* gate_bf16, void* out_bf16,
                             std::uint32_t total_elems, void* stream) {
  if (total_elems == 0) return;
  auto s = static_cast<cudaStream_t>(stream);
  if ((total_elems & 7u) == 0u) {
    const std::uint32_t nvec8 = total_elems >> 3;
    pdl_launch(sigmoid_gate_mul_vec8_kernel, dim3((nvec8 + 255u) / 256u), dim3(256), 0, s,
               static_cast<const __nv_bfloat16*>(attn_bf16),
               static_cast<const __nv_bfloat16*>(gate_bf16),
               static_cast<__nv_bfloat16*>(out_bf16), nvec8);
    return;
  }
  pdl_launch(sigmoid_gate_mul_scalar_kernel, dim3((total_elems + 255u) / 256u), dim3(256), 0, s,
             static_cast<const __nv_bfloat16*>(attn_bf16),
             static_cast<const __nv_bfloat16*>(gate_bf16), static_cast<__nv_bfloat16*>(out_bf16),
             total_elems);
}

void launch_sigmoid_gate_mul_quant_fp4_swz(const void* attn_bf16, const void* gate_bf16,
                                           void* q_out, void* s_swz_out, std::uint32_t rows,
                                           std::uint32_t K, float inv_g_a, void* stream) {
  if (rows == 0) return;
  auto s = static_cast<cudaStream_t>(stream);
  const std::uint32_t m_pad = (rows + 127u) & ~127u;
  dim3 grid((K + 511u) / 512u, m_pad, 1u);
  pdl_launch(sigmoid_gate_mul_quant_fp4_swz_tiled_kernel, grid, dim3(64), 0, s,
             static_cast<const __nv_bfloat16*>(attn_bf16),
             static_cast<const __nv_bfloat16*>(gate_bf16), static_cast<unsigned char*>(q_out),
             static_cast<unsigned char*>(s_swz_out), rows, K, inv_g_a);
}

void launch_embed_gather(const void* embed_bf16, const std::uint32_t* token_ids, void* out_bf16,
                         std::uint32_t num_tokens, std::uint32_t hidden_size, void* stream) {
  if (num_tokens == 0) return;
  auto s = static_cast<cudaStream_t>(stream);
  pdl_launch(embed_gather_kernel, dim3(num_tokens), dim3(256), 0, s,
             static_cast<const __nv_bfloat16*>(embed_bf16), token_ids,
             static_cast<__nv_bfloat16*>(out_bf16), hidden_size);
}

void launch_splice_vision_rows(void* hidden_bf16, const void* vision_bf16,
                               const std::uint32_t* dst_rows, std::uint32_t num_rows,
                               std::uint32_t hidden_size, void* stream) {
  if (num_rows == 0) return;
  auto s = static_cast<cudaStream_t>(stream);
  pdl_launch(splice_vision_rows_kernel, dim3(num_rows), dim3(256), 0, s,
             static_cast<__nv_bfloat16*>(hidden_bf16),
             static_cast<const __nv_bfloat16*>(vision_bf16), dst_rows, hidden_size);
}

void launch_gather_rows(const void* src_bf16, const std::uint32_t* row_indices, void* out_bf16,
                        std::uint32_t num_rows, std::uint32_t hidden_size, void* stream) {
  if (num_rows == 0) return;
  auto s = static_cast<cudaStream_t>(stream);
  pdl_launch(gather_rows_kernel, dim3(num_rows), dim3(256), 0, s,
             static_cast<const __nv_bfloat16*>(src_bf16), row_indices,
             static_cast<__nv_bfloat16*>(out_bf16), hidden_size);
}

void launch_gpu_readout_logits(const void* normed_bf16, const float* readout_f32,
                               const std::uint32_t* branch_of, const std::uint32_t* code_idx,
                               float* logits_out, std::uint32_t total_pairs,
                               std::uint32_t hidden_size, void* stream) {
  if (total_pairs == 0) return;
  auto s = static_cast<cudaStream_t>(stream);
  pdl_launch(gpu_readout_logits_kernel, dim3(total_pairs), dim3(256), 0, s,
             static_cast<const __nv_bfloat16*>(normed_bf16), readout_f32, branch_of, code_idx,
             logits_out, total_pairs, hidden_size);
}

}  // namespace glitter::sparkscore
