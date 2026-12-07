#include "glitter/kernels.hpp"
#include "glitter/cuda_ctx.hpp"
#include "glitter/dtype.hpp"

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_fp8.h>
#include <cuda_runtime.h>

#include <cmath>
#include <cstdint>

namespace glitter::kernels {

namespace {

__device__ __forceinline__ float warp_sum(float val) {
  for (int offset = 16; offset > 0; offset >>= 1) {
    val += __shfl_down_sync(0xffffffffu, val, offset);
  }
  return val;
}

__device__ __forceinline__ float warp_max(float val) {
  for (int offset = 16; offset > 0; offset >>= 1) {
    val = fmaxf(val, __shfl_down_sync(0xffffffffu, val, offset));
  }
  return val;
}

__global__ void embed_lookup_bf16_kernel(__nv_bfloat16* __restrict__ out,
                                         const __nv_bfloat16* __restrict__ table,
                                         std::uint32_t token_id, int hidden) {
  const int idx = blockIdx.x * blockDim.x + threadIdx.x;
  if (idx < hidden) {
    out[idx] = table[static_cast<std::size_t>(token_id) * hidden + idx];
  }
}

__global__ void rmsnorm_bf16_kernel(__nv_bfloat16* __restrict__ out,
                                    const __nv_bfloat16* __restrict__ x,
                                    const __nv_bfloat16* __restrict__ w, int hidden, float eps) {
  const int row = blockIdx.x;
  const int tid = threadIdx.x;
  const int nthreads = blockDim.x;
  const int base = row * hidden;

  float sq_sum = 0.0f;

  if ((hidden & 7) == 0) {
    const int vec_n = hidden >> 3;
    const auto* x_vec = reinterpret_cast<const uint4*>(x + base);
    for (int i = tid; i < vec_n; i += nthreads) {
      const uint4 v = x_vec[i];
      const auto* b = reinterpret_cast<const __nv_bfloat16*>(&v);
#pragma unroll
      for (int j = 0; j < 8; ++j) {
        const float f = __bfloat162float(b[j]);
        sq_sum += f * f;
      }
    }
  } else {
    for (int i = tid; i < hidden; i += nthreads) {
      const float f = __bfloat162float(x[base + i]);
      sq_sum += f * f;
    }
  }

  __shared__ float warp_totals[32];
  const int lane = tid & 31;
  const int warp = tid >> 5;
  sq_sum = warp_sum(sq_sum);
  if (lane == 0) warp_totals[warp] = sq_sum;
  __syncthreads();

  if (warp == 0) {
    const int num_warps = (nthreads + 31) >> 5;
    float total = lane < num_warps ? warp_totals[lane] : 0.0f;
    total = warp_sum(total);
    if (lane == 0) warp_totals[0] = rsqrtf(total / static_cast<float>(hidden) + eps);
  }
  __syncthreads();

  const float inv_rms = warp_totals[0];

  if ((hidden & 7) == 0) {
    const int vec_n = hidden >> 3;
    const auto* x_vec = reinterpret_cast<const uint4*>(x + base);
    const auto* w_vec = reinterpret_cast<const uint4*>(w);
    auto* o_vec = reinterpret_cast<uint4*>(out + base);
    for (int i = tid; i < vec_n; i += nthreads) {
      const uint4 xv = x_vec[i];
      const uint4 wv = w_vec[i];
      uint4 ov{};
      const auto* xb = reinterpret_cast<const __nv_bfloat16*>(&xv);
      const auto* wb = reinterpret_cast<const __nv_bfloat16*>(&wv);
      auto* ob = reinterpret_cast<__nv_bfloat16*>(&ov);
#pragma unroll
      for (int j = 0; j < 8; ++j) {
        ob[j] = __float2bfloat16(__bfloat162float(xb[j]) * inv_rms * __bfloat162float(wb[j]));
      }
      o_vec[i] = ov;
    }
  } else {
    for (int i = tid; i < hidden; i += nthreads) {
      const float val = __bfloat162float(x[base + i]) * inv_rms * __bfloat162float(w[i]);
      out[base + i] = __float2bfloat16(val);
    }
  }
}

#if !defined(__CUDA_ARCH__) || __CUDA_ARCH__ < 1200
__device__ __constant__ float kE2M1Lut[16] = {
    0.0f,  0.5f,  1.0f,  1.5f,  2.0f,  3.0f,  4.0f,  6.0f,
    -0.0f, -0.5f, -1.0f, -1.5f, -2.0f, -3.0f, -4.0f, -6.0f,
};
#endif

/// Blackwell SM120/SM121 hardware FP4 E2M1x8 -> F32 dot product (zero smem, zero bank conflicts!).
__device__ __forceinline__ float dot8_e2m1_f32(std::uint32_t packed, float2 a0, float2 a1,
                                               float2 a2, float2 a3) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1200
  std::uint32_t h0, h1, h2, h3;
  asm volatile(
      "{\n"
      ".reg .b8 b0, b1, b2, b3;\n"
      "mov.b32 {b0, b1, b2, b3}, %4;\n"
      "cvt.rn.f16x2.e2m1x2 %0, b0;\n"
      "cvt.rn.f16x2.e2m1x2 %1, b1;\n"
      "cvt.rn.f16x2.e2m1x2 %2, b2;\n"
      "cvt.rn.f16x2.e2m1x2 %3, b3;\n"
      "}\n"
      : "=r"(h0), "=r"(h1), "=r"(h2), "=r"(h3)
      : "r"(packed));
  const float2 w0 = __half22float2(*reinterpret_cast<const __half2*>(&h0));
  const float2 w1 = __half22float2(*reinterpret_cast<const __half2*>(&h1));
  const float2 w2 = __half22float2(*reinterpret_cast<const __half2*>(&h2));
  const float2 w3 = __half22float2(*reinterpret_cast<const __half2*>(&h3));
  float d = fmaf(w0.x, a0.x, 0.0f);
  d = fmaf(w0.y, a0.y, d);
  d = fmaf(w1.x, a1.x, d);
  d = fmaf(w1.y, a1.y, d);
  d = fmaf(w2.x, a2.x, d);
  d = fmaf(w2.y, a2.y, d);
  d = fmaf(w3.x, a3.x, d);
  return fmaf(w3.y, a3.y, d);
#else
  float d = fmaf(kE2M1Lut[packed & 0xFu], a0.x, 0.0f);
  d = fmaf(kE2M1Lut[(packed >> 4) & 0xFu], a0.y, d);
  d = fmaf(kE2M1Lut[(packed >> 8) & 0xFu], a1.x, d);
  d = fmaf(kE2M1Lut[(packed >> 12) & 0xFu], a1.y, d);
  d = fmaf(kE2M1Lut[(packed >> 16) & 0xFu], a2.x, d);
  d = fmaf(kE2M1Lut[(packed >> 20) & 0xFu], a2.y, d);
  d = fmaf(kE2M1Lut[(packed >> 24) & 0xFu], a3.x, d);
  return fmaf(kE2M1Lut[(packed >> 28) & 0xFu], a3.y, d);
#endif
}

/// 1 warp = 2 output rows; 8 warps (256 threads) = 16 rows per CTA.
/// Uses native SM120/SM121 cvt.rn.f16x2.e2m1x2 hardware FP4 unpack (zero smem, zero sync!).
__global__ void nvfp4_gemv_bf16_kernel(__nv_bfloat16* __restrict__ out,
                                       const __nv_bfloat16* __restrict__ x,
                                       const std::uint8_t* __restrict__ w_packed,
                                       const std::uint8_t* __restrict__ w_scales,
                                       float tensor_scale,
                                       const __nv_bfloat16* __restrict__ bias, int M, int K) {
  constexpr int kWarpsPerBlock = 8;
  const int warp_in_block = threadIdx.x >> 5;
  const int lane = threadIdx.x & 31;
  const int r0 = (blockIdx.x * kWarpsPerBlock + warp_in_block) * 2;
  if (r0 >= M) return;
  const int r1 = r0 + 1;
  const bool has_r1 = (r1 < M);

  const int num_blocks_k = K >> 4;  // K / 16
  const auto* w0 =
      reinterpret_cast<const uint2*>(w_packed + static_cast<std::size_t>(r0) * (K >> 1));
  const auto* s0 = w_scales + static_cast<std::size_t>(r0) * num_blocks_k;
  const auto* w1 = has_r1
                       ? reinterpret_cast<const uint2*>(w_packed +
                                                        static_cast<std::size_t>(r1) * (K >> 1))
                       : nullptr;
  const auto* s1 = has_r1 ? (w_scales + static_cast<std::size_t>(r1) * num_blocks_k) : nullptr;
  const auto* x_vec = reinterpret_cast<const uint4*>(x);

  float acc0 = 0.0f;
  float acc1 = 0.0f;
  for (int blk = lane; blk < num_blocks_k; blk += 32) {
    const uint4 x0 = __ldg(&x_vec[blk * 2 + 0]);
    const uint4 x1 = __ldg(&x_vec[blk * 2 + 1]);
    const auto* xb0 = reinterpret_cast<const __nv_bfloat162*>(&x0);
    const auto* xb1 = reinterpret_cast<const __nv_bfloat162*>(&x1);
    const float2 a0 = __bfloat1622float2(xb0[0]);
    const float2 a1 = __bfloat1622float2(xb0[1]);
    const float2 a2 = __bfloat1622float2(xb0[2]);
    const float2 a3 = __bfloat1622float2(xb0[3]);
    const float2 a4 = __bfloat1622float2(xb1[0]);
    const float2 a5 = __bfloat1622float2(xb1[1]);
    const float2 a6 = __bfloat1622float2(xb1[2]);
    const float2 a7 = __bfloat1622float2(xb1[3]);

    const uint2 p0 = __ldg(&w0[blk]);
    const float sc0 = static_cast<float>(*reinterpret_cast<const __nv_fp8_e4m3*>(s0 + blk));
    const float d0 = dot8_e2m1_f32(p0.x, a0, a1, a2, a3) + dot8_e2m1_f32(p0.y, a4, a5, a6, a7);
    acc0 = fmaf(d0, sc0, acc0);

    if (has_r1) {
      const uint2 p1 = __ldg(&w1[blk]);
      const float sc1 = static_cast<float>(*reinterpret_cast<const __nv_fp8_e4m3*>(s1 + blk));
      const float d1 = dot8_e2m1_f32(p1.x, a0, a1, a2, a3) + dot8_e2m1_f32(p1.y, a4, a5, a6, a7);
      acc1 = fmaf(d1, sc1, acc1);
    }
  }

  acc0 = warp_sum(acc0);
  if (lane == 0) {
    float v = acc0 * tensor_scale;
    if (bias != nullptr) v += __bfloat162float(bias[r0]);
    out[r0] = __float2bfloat16(v);
  }
  if (has_r1) {
    acc1 = warp_sum(acc1);
    if (lane == 0) {
      float v = acc1 * tensor_scale;
      if (bias != nullptr) v += __bfloat162float(bias[r1]);
      out[r1] = __float2bfloat16(v);
    }
  }
}

/// Fused single-token NVFP4 SwiGLU (2 rows/warp = 16 rows/CTA, hardware e2m1x2 unpack!).
__global__ void nvfp4_gemv_swiglu_bf16_kernel(
    __nv_bfloat16* __restrict__ out, const __nv_bfloat16* __restrict__ x,
    const std::uint8_t* __restrict__ gw, const std::uint8_t* __restrict__ gs, float gs2,
    const std::uint8_t* __restrict__ uw, const std::uint8_t* __restrict__ us, float us2, int M,
    int K) {
  constexpr int kWarpsPerBlock = 8;
  const int warp_in_block = threadIdx.x >> 5;
  const int lane = threadIdx.x & 31;
  const int r0 = (blockIdx.x * kWarpsPerBlock + warp_in_block) * 2;
  if (r0 >= M) return;
  const int r1 = r0 + 1;
  const bool has_r1 = (r1 < M);

  const int num_blocks_k = K >> 4;
  const std::size_t half_k = static_cast<std::size_t>(K >> 1);
  const auto* wg0 = reinterpret_cast<const uint2*>(gw + static_cast<std::size_t>(r0) * half_k);
  const auto* wu0 = reinterpret_cast<const uint2*>(uw + static_cast<std::size_t>(r0) * half_k);
  const auto* sg0 = gs + static_cast<std::size_t>(r0) * num_blocks_k;
  const auto* su0 = us + static_cast<std::size_t>(r0) * num_blocks_k;
  const auto* wg1 =
      has_r1 ? reinterpret_cast<const uint2*>(gw + static_cast<std::size_t>(r1) * half_k) : nullptr;
  const auto* wu1 =
      has_r1 ? reinterpret_cast<const uint2*>(uw + static_cast<std::size_t>(r1) * half_k) : nullptr;
  const auto* sg1 = has_r1 ? (gs + static_cast<std::size_t>(r1) * num_blocks_k) : nullptr;
  const auto* su1 = has_r1 ? (us + static_cast<std::size_t>(r1) * num_blocks_k) : nullptr;
  const auto* x_vec = reinterpret_cast<const uint4*>(x);

  float ag0 = 0.0f, au0 = 0.0f, ag1 = 0.0f, au1 = 0.0f;
  for (int blk = lane; blk < num_blocks_k; blk += 32) {
    const uint4 x0 = __ldg(&x_vec[blk * 2 + 0]);
    const uint4 x1 = __ldg(&x_vec[blk * 2 + 1]);
    const auto* xb0 = reinterpret_cast<const __nv_bfloat162*>(&x0);
    const auto* xb1 = reinterpret_cast<const __nv_bfloat162*>(&x1);
    const float2 a0 = __bfloat1622float2(xb0[0]);
    const float2 a1 = __bfloat1622float2(xb0[1]);
    const float2 a2 = __bfloat1622float2(xb0[2]);
    const float2 a3 = __bfloat1622float2(xb0[3]);
    const float2 a4 = __bfloat1622float2(xb1[0]);
    const float2 a5 = __bfloat1622float2(xb1[1]);
    const float2 a6 = __bfloat1622float2(xb1[2]);
    const float2 a7 = __bfloat1622float2(xb1[3]);

    const uint2 pg0 = __ldg(&wg0[blk]);
    const uint2 pu0 = __ldg(&wu0[blk]);
    const float scg0 = static_cast<float>(*reinterpret_cast<const __nv_fp8_e4m3*>(sg0 + blk));
    const float scu0 = static_cast<float>(*reinterpret_cast<const __nv_fp8_e4m3*>(su0 + blk));
    ag0 = fmaf(dot8_e2m1_f32(pg0.x, a0, a1, a2, a3) + dot8_e2m1_f32(pg0.y, a4, a5, a6, a7), scg0,
               ag0);
    au0 = fmaf(dot8_e2m1_f32(pu0.x, a0, a1, a2, a3) + dot8_e2m1_f32(pu0.y, a4, a5, a6, a7), scu0,
               au0);

    if (has_r1) {
      const uint2 pg1 = __ldg(&wg1[blk]);
      const uint2 pu1 = __ldg(&wu1[blk]);
      const float scg1 = static_cast<float>(*reinterpret_cast<const __nv_fp8_e4m3*>(sg1 + blk));
      const float scu1 = static_cast<float>(*reinterpret_cast<const __nv_fp8_e4m3*>(su1 + blk));
      ag1 = fmaf(dot8_e2m1_f32(pg1.x, a0, a1, a2, a3) + dot8_e2m1_f32(pg1.y, a4, a5, a6, a7), scg1,
                 ag1);
      au1 = fmaf(dot8_e2m1_f32(pu1.x, a0, a1, a2, a3) + dot8_e2m1_f32(pu1.y, a4, a5, a6, a7), scu1,
                 au1);
    }
  }

  ag0 = warp_sum(ag0);
  au0 = warp_sum(au0);
  if (lane == 0) {
    const float g = ag0 * gs2;
    out[r0] = __float2bfloat16((g / (1.0f + __expf(-g))) * (au0 * us2));
  }
  if (has_r1) {
    ag1 = warp_sum(ag1);
    au1 = warp_sum(au1);
    if (lane == 0) {
      const float g = ag1 * gs2;
      out[r1] = __float2bfloat16((g / (1.0f + __expf(-g))) * (au1 * us2));
    }
  }
}

/// 4-row batched NVFP4 GEMV (`1 <= B <= 4`): reads each NVFP4 weight once and computes up to
/// 4 output tokens in registers — 4x faster prefill with zero workspace!
template <int B>
__global__ void nvfp4_gemv_batch_bf16_kernel(__nv_bfloat16* __restrict__ out,
                                             const __nv_bfloat16* __restrict__ x,
                                             const std::uint8_t* __restrict__ w_packed,
                                             const std::uint8_t* __restrict__ w_scales,
                                             float tensor_scale,
                                             const __nv_bfloat16* __restrict__ bias, int M,
                                             int K) {
  constexpr int kWarpsPerBlock = 8;
  const int warp_in_block = threadIdx.x >> 5;
  const int lane = threadIdx.x & 31;
  const int row = blockIdx.x * kWarpsPerBlock + warp_in_block;
  if (row >= M) return;

  const int num_blocks_k = K >> 4;
  const auto* row_w =
      reinterpret_cast<const uint2*>(w_packed + static_cast<std::size_t>(row) * (K >> 1));
  const auto* row_s = w_scales + static_cast<std::size_t>(row) * num_blocks_k;

  float acc[B];
#pragma unroll
  for (int b = 0; b < B; ++b) acc[b] = 0.0f;

  for (int blk = lane; blk < num_blocks_k; blk += 32) {
    const uint2 packed = __ldg(&row_w[blk]);
    const float scale = static_cast<float>(*reinterpret_cast<const __nv_fp8_e4m3*>(row_s + blk));
    float2 w0, w1, w2, w3, w4, w5, w6, w7;
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1200
    std::uint32_t h0, h1, h2, h3, h4, h5, h6, h7;
    asm volatile(
        "{\n"
        ".reg .b8 b0, b1, b2, b3;\n"
        "mov.b32 {b0, b1, b2, b3}, %4;\n"
        "cvt.rn.f16x2.e2m1x2 %0, b0;\n"
        "cvt.rn.f16x2.e2m1x2 %1, b1;\n"
        "cvt.rn.f16x2.e2m1x2 %2, b2;\n"
        "cvt.rn.f16x2.e2m1x2 %3, b3;\n"
        "}\n"
        : "=r"(h0), "=r"(h1), "=r"(h2), "=r"(h3)
        : "r"(packed.x));
    asm volatile(
        "{\n"
        ".reg .b8 b0, b1, b2, b3;\n"
        "mov.b32 {b0, b1, b2, b3}, %4;\n"
        "cvt.rn.f16x2.e2m1x2 %0, b0;\n"
        "cvt.rn.f16x2.e2m1x2 %1, b1;\n"
        "cvt.rn.f16x2.e2m1x2 %2, b2;\n"
        "cvt.rn.f16x2.e2m1x2 %3, b3;\n"
        "}\n"
        : "=r"(h4), "=r"(h5), "=r"(h6), "=r"(h7)
        : "r"(packed.y));
    w0 = __half22float2(*reinterpret_cast<const __half2*>(&h0));
    w1 = __half22float2(*reinterpret_cast<const __half2*>(&h1));
    w2 = __half22float2(*reinterpret_cast<const __half2*>(&h2));
    w3 = __half22float2(*reinterpret_cast<const __half2*>(&h3));
    w4 = __half22float2(*reinterpret_cast<const __half2*>(&h4));
    w5 = __half22float2(*reinterpret_cast<const __half2*>(&h5));
    w6 = __half22float2(*reinterpret_cast<const __half2*>(&h6));
    w7 = __half22float2(*reinterpret_cast<const __half2*>(&h7));
#else
    w0 = make_float2(kE2M1Lut[packed.x & 0xFu], kE2M1Lut[(packed.x >> 4) & 0xFu]);
    w1 = make_float2(kE2M1Lut[(packed.x >> 8) & 0xFu], kE2M1Lut[(packed.x >> 12) & 0xFu]);
    w2 = make_float2(kE2M1Lut[(packed.x >> 16) & 0xFu], kE2M1Lut[(packed.x >> 20) & 0xFu]);
    w3 = make_float2(kE2M1Lut[(packed.x >> 24) & 0xFu], kE2M1Lut[(packed.x >> 28) & 0xFu]);
    w4 = make_float2(kE2M1Lut[packed.y & 0xFu], kE2M1Lut[(packed.y >> 4) & 0xFu]);
    w5 = make_float2(kE2M1Lut[(packed.y >> 8) & 0xFu], kE2M1Lut[(packed.y >> 12) & 0xFu]);
    w6 = make_float2(kE2M1Lut[(packed.y >> 16) & 0xFu], kE2M1Lut[(packed.y >> 20) & 0xFu]);
    w7 = make_float2(kE2M1Lut[(packed.y >> 24) & 0xFu], kE2M1Lut[(packed.y >> 28) & 0xFu]);
#endif

#pragma unroll
    for (int b = 0; b < B; ++b) {
      const auto* x_vec = reinterpret_cast<const uint4*>(x + static_cast<std::size_t>(b) * K);
      const uint4 x0 = __ldg(&x_vec[blk * 2 + 0]);
      const uint4 x1 = __ldg(&x_vec[blk * 2 + 1]);
      const auto* xb0 = reinterpret_cast<const __nv_bfloat162*>(&x0);
      const auto* xb1 = reinterpret_cast<const __nv_bfloat162*>(&x1);
      const float2 a0 = __bfloat1622float2(xb0[0]);
      const float2 a1 = __bfloat1622float2(xb0[1]);
      const float2 a2 = __bfloat1622float2(xb0[2]);
      const float2 a3 = __bfloat1622float2(xb0[3]);
      const float2 a4 = __bfloat1622float2(xb1[0]);
      const float2 a5 = __bfloat1622float2(xb1[1]);
      const float2 a6 = __bfloat1622float2(xb1[2]);
      const float2 a7 = __bfloat1622float2(xb1[3]);
      float dot = fmaf(w0.x, a0.x, 0.0f);
      dot = fmaf(w0.y, a0.y, dot);
      dot = fmaf(w1.x, a1.x, dot);
      dot = fmaf(w1.y, a1.y, dot);
      dot = fmaf(w2.x, a2.x, dot);
      dot = fmaf(w2.y, a2.y, dot);
      dot = fmaf(w3.x, a3.x, dot);
      dot = fmaf(w3.y, a3.y, dot);
      dot = fmaf(w4.x, a4.x, dot);
      dot = fmaf(w4.y, a4.y, dot);
      dot = fmaf(w5.x, a5.x, dot);
      dot = fmaf(w5.y, a5.y, dot);
      dot = fmaf(w6.x, a6.x, dot);
      dot = fmaf(w6.y, a6.y, dot);
      dot = fmaf(w7.x, a7.x, dot);
      dot = fmaf(w7.y, a7.y, dot);
      acc[b] = fmaf(dot, scale, acc[b]);
    }
  }

  const float bval = (bias != nullptr) ? __bfloat162float(bias[row]) : 0.0f;
#pragma unroll
  for (int b = 0; b < B; ++b) {
    float v = warp_sum(acc[b]);
    if (lane == 0) {
      out[static_cast<std::size_t>(b) * M + row] = __float2bfloat16(v * tensor_scale + bval);
    }
  }
}

/// Vectorized multi-row BF16 GEMV (8 warps/block, 1 warp/row; reads W ONCE across B rows!).
template <int B>
__global__ void bf16_gemv_batch_bf16_kernel(__nv_bfloat16* __restrict__ out,
                                            const __nv_bfloat16* __restrict__ x,
                                            const __nv_bfloat16* __restrict__ w,
                                            const __nv_bfloat16* __restrict__ bias, int M, int K) {
  constexpr int kWarpsPerBlock = 8;
  const int warp_in_block = threadIdx.x >> 5;
  const int lane = threadIdx.x & 31;
  const int row = blockIdx.x * kWarpsPerBlock + warp_in_block;
  if (row >= M) return;

  const int vec_k = K >> 3;  // K / 8
  const auto* row_w = reinterpret_cast<const uint4*>(w + static_cast<std::size_t>(row) * K);

  float acc[B];
#pragma unroll
  for (int b = 0; b < B; ++b) acc[b] = 0.0f;

  for (int i = lane; i < vec_k; i += 32) {
    const uint4 wv = __ldg(&row_w[i]);
    const auto* wb2 = reinterpret_cast<const __nv_bfloat162*>(&wv);
    const float2 wf0 = __bfloat1622float2(wb2[0]);
    const float2 wf1 = __bfloat1622float2(wb2[1]);
    const float2 wf2 = __bfloat1622float2(wb2[2]);
    const float2 wf3 = __bfloat1622float2(wb2[3]);

#pragma unroll
    for (int b = 0; b < B; ++b) {
      const auto* x_vec = reinterpret_cast<const uint4*>(x + static_cast<std::size_t>(b) * K);
      const uint4 xv = __ldg(&x_vec[i]);
      const auto* xb2 = reinterpret_cast<const __nv_bfloat162*>(&xv);
      const float2 xf0 = __bfloat1622float2(xb2[0]);
      const float2 xf1 = __bfloat1622float2(xb2[1]);
      const float2 xf2 = __bfloat1622float2(xb2[2]);
      const float2 xf3 = __bfloat1622float2(xb2[3]);
      float sum = acc[b];
      sum = fmaf(wf0.x, xf0.x, sum);
      sum = fmaf(wf0.y, xf0.y, sum);
      sum = fmaf(wf1.x, xf1.x, sum);
      sum = fmaf(wf1.y, xf1.y, sum);
      sum = fmaf(wf2.x, xf2.x, sum);
      sum = fmaf(wf2.y, xf2.y, sum);
      sum = fmaf(wf3.x, xf3.x, sum);
      sum = fmaf(wf3.y, xf3.y, sum);
      acc[b] = sum;
    }
  }

  const float bval = (bias != nullptr) ? __bfloat162float(bias[row]) : 0.0f;
#pragma unroll
  for (int b = 0; b < B; ++b) {
    float v = warp_sum(acc[b]);
    if (lane == 0) {
      out[static_cast<std::size_t>(b) * M + row] = __float2bfloat16(v + bval);
    }
  }
}

/// Fused vectorized multi-row BF16 SwiGLU GEMV (reads x ONCE per gate+up pair and W ONCE across B rows!).
template <int B>
__global__ void bf16_gemv_swiglu_batch_bf16_kernel(__nv_bfloat16* __restrict__ out,
                                                   const __nv_bfloat16* __restrict__ x,
                                                   const __nv_bfloat16* __restrict__ gate_w,
                                                   const __nv_bfloat16* __restrict__ up_w, int M,
                                                   int K) {
  constexpr int kWarpsPerBlock = 8;
  const int warp_in_block = threadIdx.x >> 5;
  const int lane = threadIdx.x & 31;
  const int row = blockIdx.x * kWarpsPerBlock + warp_in_block;
  if (row >= M) return;

  const int vec_k = K >> 3;
  const auto* gw = reinterpret_cast<const uint4*>(gate_w + static_cast<std::size_t>(row) * K);
  const auto* uw = reinterpret_cast<const uint4*>(up_w + static_cast<std::size_t>(row) * K);

  float ag[B], au[B];
#pragma unroll
  for (int b = 0; b < B; ++b) {
    ag[b] = 0.0f;
    au[b] = 0.0f;
  }

  for (int i = lane; i < vec_k; i += 32) {
    const uint4 gv = __ldg(&gw[i]);
    const uint4 uv = __ldg(&uw[i]);
    const auto* gb2 = reinterpret_cast<const __nv_bfloat162*>(&gv);
    const auto* ub2 = reinterpret_cast<const __nv_bfloat162*>(&uv);
    const float2 gf0 = __bfloat1622float2(gb2[0]);
    const float2 gf1 = __bfloat1622float2(gb2[1]);
    const float2 gf2 = __bfloat1622float2(gb2[2]);
    const float2 gf3 = __bfloat1622float2(gb2[3]);
    const float2 uf0 = __bfloat1622float2(ub2[0]);
    const float2 uf1 = __bfloat1622float2(ub2[1]);
    const float2 uf2 = __bfloat1622float2(ub2[2]);
    const float2 uf3 = __bfloat1622float2(ub2[3]);

#pragma unroll
    for (int b = 0; b < B; ++b) {
      const auto* x_vec = reinterpret_cast<const uint4*>(x + static_cast<std::size_t>(b) * K);
      const uint4 xv = __ldg(&x_vec[i]);
      const auto* xb2 = reinterpret_cast<const __nv_bfloat162*>(&xv);
      const float2 xf0 = __bfloat1622float2(xb2[0]);
      const float2 xf1 = __bfloat1622float2(xb2[1]);
      const float2 xf2 = __bfloat1622float2(xb2[2]);
      const float2 xf3 = __bfloat1622float2(xb2[3]);
      float sg = ag[b];
      sg = fmaf(gf0.x, xf0.x, sg);
      sg = fmaf(gf0.y, xf0.y, sg);
      sg = fmaf(gf1.x, xf1.x, sg);
      sg = fmaf(gf1.y, xf1.y, sg);
      sg = fmaf(gf2.x, xf2.x, sg);
      sg = fmaf(gf2.y, xf2.y, sg);
      sg = fmaf(gf3.x, xf3.x, sg);
      sg = fmaf(gf3.y, xf3.y, sg);
      ag[b] = sg;

      float su = au[b];
      su = fmaf(uf0.x, xf0.x, su);
      su = fmaf(uf0.y, xf0.y, su);
      su = fmaf(uf1.x, xf1.x, su);
      su = fmaf(uf1.y, xf1.y, su);
      su = fmaf(uf2.x, xf2.x, su);
      su = fmaf(uf2.y, xf2.y, su);
      su = fmaf(uf3.x, xf3.x, su);
      su = fmaf(uf3.y, xf3.y, su);
      au[b] = su;
    }
  }

#pragma unroll
  for (int b = 0; b < B; ++b) {
    const float g = warp_sum(ag[b]);
    const float u = warp_sum(au[b]);
    if (lane == 0) {
      out[static_cast<std::size_t>(b) * M + row] =
          __float2bfloat16((g / (1.0f + __expf(-g))) * u);
    }
  }
}

__global__ void rope_qk_inplace_bf16_kernel(__nv_bfloat16* __restrict__ q,
                                            __nv_bfloat16* __restrict__ k, int num_q_heads,
                                            int num_kv_heads, int head_dim, int pos,
                                            double inv_log_theta) {
  const int half = head_dim >> 1;
  const int head = blockIdx.x;
  const int i = threadIdx.x;
  if (i >= half) return;

  const double angle =
      static_cast<double>(pos) * exp(-inv_log_theta * (2.0 * static_cast<double>(i) / head_dim));
  const float c = static_cast<float>(cos(angle));
  const float s = static_cast<float>(sin(angle));

  if (head < num_q_heads) {
    __nv_bfloat16* qh = q + head * head_dim;
    const float q0 = __bfloat162float(qh[i]);
    const float q1 = __bfloat162float(qh[i + half]);
    qh[i] = __float2bfloat16(q0 * c - q1 * s);
    qh[i + half] = __float2bfloat16(q1 * c + q0 * s);
  } else {
    const int kh_idx = head - num_q_heads;
    if (kh_idx < num_kv_heads) {
      __nv_bfloat16* kh = k + kh_idx * head_dim;
      const float k0 = __bfloat162float(kh[i]);
      const float k1 = __bfloat162float(kh[i + half]);
      kh[i] = __float2bfloat16(k0 * c - k1 * s);
      kh[i + half] = __float2bfloat16(k1 * c + k0 * s);
    }
  }
}

__global__ void paged_kv_append_bf16_kernel(std::byte* __restrict__ kv_pool_base,
                                            std::size_t page_bytes, std::uint32_t page_id,
                                            std::uint32_t token_slot,
                                            const __nv_bfloat16* __restrict__ k_in,
                                            const __nv_bfloat16* __restrict__ v_in,
                                            int kv_elems, std::size_t v_offset_bytes) {
  const int idx = blockIdx.x * blockDim.x + threadIdx.x;
  if (idx >= kv_elems) return;

  std::byte* page = kv_pool_base + static_cast<std::size_t>(page_id) * page_bytes;
  auto* k_dst = reinterpret_cast<__nv_bfloat16*>(page) +
                static_cast<std::size_t>(token_slot) * kv_elems;
  auto* v_dst = reinterpret_cast<__nv_bfloat16*>(page + v_offset_bytes) +
                static_cast<std::size_t>(token_slot) * kv_elems;

  k_dst[idx] = k_in[idx];
  v_dst[idx] = v_in[idx];
}

/// Exact single-token Paged GQA Attention over Glitter's global KvPagePool (seq_len <= 4096).
__global__ void paged_gqa_attn_bf16_kernel(__nv_bfloat16* __restrict__ out,
                                           const __nv_bfloat16* __restrict__ q,
                                           const std::byte* __restrict__ kv_pool_base,
                                           std::size_t page_bytes, std::size_t v_offset_bytes,
                                           const std::uint32_t* __restrict__ block_table,
                                           int tokens_per_page, int seq_len, int num_q_heads,
                                           int num_kv_heads, int head_dim) {
  constexpr int kMaxSeq = 4096;
  const int q_h = blockIdx.x;
  if (q_h >= num_q_heads) return;

  const int gqa_ratio = num_q_heads / num_kv_heads;
  const int kv_h = q_h / gqa_ratio;
  const int kv_elems = num_kv_heads * head_dim;
  const int tid = threadIdx.x;
  const int nthreads = blockDim.x;
  const float scale = rsqrtf(static_cast<float>(head_dim));

  __shared__ float s_q[256];
  __shared__ float s_scores[kMaxSeq];
  __shared__ float s_red[32];

  for (int d = tid; d < head_dim; d += nthreads) {
    s_q[d] = __bfloat162float(q[q_h * head_dim + d]);
  }
  __syncthreads();

  const int eff_seq = seq_len < kMaxSeq ? seq_len : kMaxSeq;

  // Pass 1: dot(q, k_t) * scale + max
  float local_max = -1e30f;
  for (int t = tid; t < eff_seq; t += nthreads) {
    const int p_idx = t / tokens_per_page;
    const int slot = t % tokens_per_page;
    const std::uint32_t pid = block_table[p_idx];
    const std::byte* page = kv_pool_base + static_cast<std::size_t>(pid) * page_bytes;
    const auto* k_tok = reinterpret_cast<const __nv_bfloat16*>(page) +
                        static_cast<std::size_t>(slot) * kv_elems + kv_h * head_dim;
    float dot = 0.0f;
    for (int d = 0; d < head_dim; ++d) {
      dot = fmaf(s_q[d], __bfloat162float(k_tok[d]), dot);
    }
    const float sc = dot * scale;
    s_scores[t] = sc;
    local_max = fmaxf(local_max, sc);
  }

  const int lane = tid & 31;
  const int warp = tid >> 5;
  local_max = warp_max(local_max);
  if (lane == 0) s_red[warp] = local_max;
  __syncthreads();

  if (warp == 0) {
    const int num_warps = (nthreads + 31) >> 5;
    float m = lane < num_warps ? s_red[lane] : -1e30f;
    m = warp_max(m);
    if (lane == 0) s_red[0] = m;
  }
  __syncthreads();
  const float max_score = s_red[0];

  // Pass 2: exp(score - max) + sum
  float local_sum = 0.0f;
  for (int t = tid; t < eff_seq; t += nthreads) {
    const float w = expf(s_scores[t] - max_score);
    s_scores[t] = w;
    local_sum += w;
  }

  local_sum = warp_sum(local_sum);
  if (lane == 0) s_red[warp] = local_sum;
  __syncthreads();

  if (warp == 0) {
    const int num_warps = (nthreads + 31) >> 5;
    float s = lane < num_warps ? s_red[lane] : 0.0f;
    s = warp_sum(s);
    if (lane == 0) s_red[0] = 1.0f / (s + 1e-12f);
  }
  __syncthreads();
  const float inv_sum = s_red[0];

  for (int t = tid; t < eff_seq; t += nthreads) {
    s_scores[t] *= inv_sum;
  }
  __syncthreads();

  // Pass 3: weighted sum of V along head_dim
  if (tid < head_dim) {
    float acc = 0.0f;
    for (int t = 0; t < eff_seq; ++t) {
      const int p_idx = t / tokens_per_page;
      const int slot = t % tokens_per_page;
      const std::uint32_t pid = block_table[p_idx];
      const std::byte* page = kv_pool_base + static_cast<std::size_t>(pid) * page_bytes;
      const auto* v_tok = reinterpret_cast<const __nv_bfloat16*>(page + v_offset_bytes) +
                          static_cast<std::size_t>(slot) * kv_elems + kv_h * head_dim;
      acc = fmaf(s_scores[t], __bfloat162float(v_tok[tid]), acc);
    }
    out[q_h * head_dim + tid] = __float2bfloat16(acc);
  }
}

__global__ void silu_mul_bf16_kernel(__nv_bfloat16* __restrict__ out,
                                     const __nv_bfloat16* __restrict__ gate,
                                     const __nv_bfloat16* __restrict__ up, int n) {
  const int idx = blockIdx.x * blockDim.x + threadIdx.x;
  if (idx < n) {
    const float g = __bfloat162float(gate[idx]);
    const float u = __bfloat162float(up[idx]);
    const float silu = g / (1.0f + expf(-g));
    out[idx] = __float2bfloat16(silu * u);
  }
}

__global__ void add_inplace_bf16_kernel(__nv_bfloat16* __restrict__ dst,
                                        const __nv_bfloat16* __restrict__ src, int n) {
  const int idx = blockIdx.x * blockDim.x + threadIdx.x;
  if (idx < n) {
    dst[idx] = __float2bfloat16(__bfloat162float(dst[idx]) + __bfloat162float(src[idx]));
  }
}

__global__ void argmax_bf16_kernel(std::uint32_t* __restrict__ out_id,
                                   const __nv_bfloat16* __restrict__ logits, int vocab_size) {
  const int tid = threadIdx.x;
  const int nthreads = blockDim.x;

  float best_val = -1e30f;
  std::uint32_t best_idx = 0;
  for (int i = tid; i < vocab_size; i += nthreads) {
    const float v = __bfloat162float(logits[i]);
    if (v > best_val) {
      best_val = v;
      best_idx = static_cast<std::uint32_t>(i);
    }
  }

  __shared__ float s_val[256];
  __shared__ std::uint32_t s_idx[256];
  s_val[tid] = best_val;
  s_idx[tid] = best_idx;
  __syncthreads();

  for (int stride = nthreads >> 1; stride > 0; stride >>= 1) {
    if (tid < stride) {
      if (s_val[tid + stride] > s_val[tid]) {
        s_val[tid] = s_val[tid + stride];
        s_idx[tid] = s_idx[tid + stride];
      }
    }
    __syncthreads();
  }

  if (tid == 0) {
    *out_id = s_idx[0];
  }
}

__global__ void l2_norm_f32_from_bf16_kernel(float* __restrict__ out,
                                             const __nv_bfloat16* __restrict__ x, int n) {
  const int tid = threadIdx.x;
  const int nthreads = blockDim.x;

  float sq = 0.0f;
  for (int i = tid; i < n; i += nthreads) {
    const float v = __bfloat162float(x[i]);
    sq += v * v;
  }

  __shared__ float warp_tot[32];
  const int lane = tid & 31;
  const int warp = tid >> 5;
  sq = warp_sum(sq);
  if (lane == 0) warp_tot[warp] = sq;
  __syncthreads();

  if (warp == 0) {
    const int nw = (nthreads + 31) >> 5;
    float total = lane < nw ? warp_tot[lane] : 0.0f;
    total = warp_sum(total);
    if (lane == 0) warp_tot[0] = rsqrtf(total + 1e-12f);
  }
  __syncthreads();

  const float inv = warp_tot[0];
  for (int i = tid; i < n; i += nthreads) {
    out[i] = __bfloat162float(x[i]) * inv;
  }
}

__global__ void bandwidth_copy_kernel(uint4* __restrict__ dst, const uint4* __restrict__ src,
                                      std::size_t n_vec) {
  const std::size_t idx = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  const std::size_t stride = static_cast<std::size_t>(gridDim.x) * blockDim.x;
  for (std::size_t i = idx; i < n_vec; i += stride) {
    dst[i] = src[i];
  }
}

}  // namespace

void launch_embed_lookup_bf16(void* out_bf16, const void* embed_bf16, std::uint32_t token_id,
                              int hidden, cudaStream_t stream) {
  if (hidden <= 0) return;
  constexpr int kThreads = 256;
  const int blocks = (hidden + kThreads - 1) / kThreads;
  embed_lookup_bf16_kernel<<<blocks, kThreads, 0, stream>>>(
      static_cast<__nv_bfloat16*>(out_bf16), static_cast<const __nv_bfloat16*>(embed_bf16),
      token_id, hidden);
}

void launch_rmsnorm_bf16(void* out_bf16, const void* x_bf16, const void* weight_bf16, int rows,
                         int hidden, float eps, cudaStream_t stream) {
  if (rows <= 0 || hidden <= 0) return;
  const int threads = hidden >= 2048 ? 256 : 128;
  rmsnorm_bf16_kernel<<<rows, threads, 0, stream>>>(
      static_cast<__nv_bfloat16*>(out_bf16), static_cast<const __nv_bfloat16*>(x_bf16),
      static_cast<const __nv_bfloat16*>(weight_bf16), hidden, eps);
}

void launch_nvfp4_gemv_bf16(void* out_bf16, const void* x_bf16, const std::uint8_t* w_packed_u8,
                            const std::uint8_t* w_scales_fp8, float tensor_scale,
                            const void* bias_bf16, int M, int K, cudaStream_t stream) {
  if (M <= 0 || K <= 0 || (K & 15) != 0) return;
  constexpr int kWarpsPerBlock = 8;
  constexpr int kRowsPerBlock = kWarpsPerBlock * 2;  // 16 rows/CTA
  const int blocks = (M + kRowsPerBlock - 1) / kRowsPerBlock;
  nvfp4_gemv_bf16_kernel<<<blocks, kWarpsPerBlock * 32, 0, stream>>>(
      static_cast<__nv_bfloat16*>(out_bf16), static_cast<const __nv_bfloat16*>(x_bf16),
      w_packed_u8, w_scales_fp8, tensor_scale, static_cast<const __nv_bfloat16*>(bias_bf16), M, K);
}

void launch_nvfp4_gemv_swiglu_bf16(void* out_bf16, const void* x_bf16,
                                   const std::uint8_t* gate_w, const std::uint8_t* gate_s,
                                   float gate_s2, const std::uint8_t* up_w,
                                   const std::uint8_t* up_s, float up_s2, int M, int K,
                                   cudaStream_t stream) {
  if (M <= 0 || K <= 0 || (K & 15) != 0) return;
  constexpr int kWarpsPerBlock = 8;
  constexpr int kRowsPerBlock = kWarpsPerBlock * 2;
  const int blocks = (M + kRowsPerBlock - 1) / kRowsPerBlock;
  nvfp4_gemv_swiglu_bf16_kernel<<<blocks, kWarpsPerBlock * 32, 0, stream>>>(
      static_cast<__nv_bfloat16*>(out_bf16), static_cast<const __nv_bfloat16*>(x_bf16), gate_w,
      gate_s, gate_s2, up_w, up_s, up_s2, M, K);
}

void launch_nvfp4_gemv_rows_bf16(void* out_bf16, const void* x_bf16,
                                 const std::uint8_t* w_packed_u8,
                                 const std::uint8_t* w_scales_fp8, float tensor_scale,
                                 const void* bias_bf16, int rows, int M, int K,
                                 cudaStream_t stream) {
  if (rows <= 0 || M <= 0 || K <= 0 || (K & 15) != 0) return;
  if (rows == 1) {
    launch_nvfp4_gemv_bf16(out_bf16, x_bf16, w_packed_u8, w_scales_fp8, tensor_scale, bias_bf16, M,
                           K, stream);
    return;
  }
  constexpr int kWarpsPerBlock = 8;
  const int blocks = (M + kWarpsPerBlock - 1) / kWarpsPerBlock;
  const auto* xb = static_cast<const __nv_bfloat16*>(x_bf16);
  auto* ob = static_cast<__nv_bfloat16*>(out_bf16);
  const auto* bb = static_cast<const __nv_bfloat16*>(bias_bf16);
  int r = 0;
  while (r + 4 <= rows) {
    nvfp4_gemv_batch_bf16_kernel<4><<<blocks, kWarpsPerBlock * 32, 0, stream>>>(
        ob + static_cast<std::size_t>(r) * M, xb + static_cast<std::size_t>(r) * K, w_packed_u8,
        w_scales_fp8, tensor_scale, bb, M, K);
    r += 4;
  }
  const int rem = rows - r;
  if (rem == 3) {
    nvfp4_gemv_batch_bf16_kernel<3><<<blocks, kWarpsPerBlock * 32, 0, stream>>>(
        ob + static_cast<std::size_t>(r) * M, xb + static_cast<std::size_t>(r) * K, w_packed_u8,
        w_scales_fp8, tensor_scale, bb, M, K);
  } else if (rem == 2) {
    nvfp4_gemv_batch_bf16_kernel<2><<<blocks, kWarpsPerBlock * 32, 0, stream>>>(
        ob + static_cast<std::size_t>(r) * M, xb + static_cast<std::size_t>(r) * K, w_packed_u8,
        w_scales_fp8, tensor_scale, bb, M, K);
  } else if (rem == 1) {
    launch_nvfp4_gemv_bf16(ob + static_cast<std::size_t>(r) * M,
                           xb + static_cast<std::size_t>(r) * K, w_packed_u8, w_scales_fp8,
                           tensor_scale, bias_bf16, M, K, stream);
  }
}

void launch_bf16_gemv_bf16(void* out_bf16, const void* x_bf16, const void* w_bf16,
                           const void* bias_bf16, int M, int K, cudaStream_t stream) {
  launch_bf16_gemv_rows_bf16(out_bf16, x_bf16, w_bf16, bias_bf16, 1, M, K, stream);
}

void launch_bf16_gemv_rows_bf16(void* out_bf16, const void* x_bf16, const void* w_bf16,
                                const void* bias_bf16, int rows, int M, int K,
                                cudaStream_t stream) {
  if (rows <= 0 || M <= 0 || K <= 0 || (K & 7) != 0) return;
  constexpr int kWarpsPerBlock = 8;
  const int blocks = (M + kWarpsPerBlock - 1) / kWarpsPerBlock;
  const auto* xb = static_cast<const __nv_bfloat16*>(x_bf16);
  auto* ob = static_cast<__nv_bfloat16*>(out_bf16);
  const auto* wb = static_cast<const __nv_bfloat16*>(w_bf16);
  const auto* bb = static_cast<const __nv_bfloat16*>(bias_bf16);
  int r = 0;
  while (r + 4 <= rows) {
    bf16_gemv_batch_bf16_kernel<4><<<blocks, kWarpsPerBlock * 32, 0, stream>>>(
        ob + static_cast<std::size_t>(r) * M, xb + static_cast<std::size_t>(r) * K, wb, bb, M, K);
    r += 4;
  }
  const int rem = rows - r;
  if (rem == 3) {
    bf16_gemv_batch_bf16_kernel<3><<<blocks, kWarpsPerBlock * 32, 0, stream>>>(
        ob + static_cast<std::size_t>(r) * M, xb + static_cast<std::size_t>(r) * K, wb, bb, M, K);
  } else if (rem == 2) {
    bf16_gemv_batch_bf16_kernel<2><<<blocks, kWarpsPerBlock * 32, 0, stream>>>(
        ob + static_cast<std::size_t>(r) * M, xb + static_cast<std::size_t>(r) * K, wb, bb, M, K);
  } else if (rem == 1) {
    bf16_gemv_batch_bf16_kernel<1><<<blocks, kWarpsPerBlock * 32, 0, stream>>>(
        ob + static_cast<std::size_t>(r) * M, xb + static_cast<std::size_t>(r) * K, wb, bb, M, K);
  }
}

void launch_bf16_gemv_swiglu_rows_bf16(void* out_bf16, const void* x_bf16, const void* gate_w_bf16,
                                       const void* up_w_bf16, int rows, int M, int K,
                                       cudaStream_t stream) {
  if (rows <= 0 || M <= 0 || K <= 0 || (K & 7) != 0) return;
  constexpr int kWarpsPerBlock = 8;
  const int blocks = (M + kWarpsPerBlock - 1) / kWarpsPerBlock;
  const auto* xb = static_cast<const __nv_bfloat16*>(x_bf16);
  auto* ob = static_cast<__nv_bfloat16*>(out_bf16);
  const auto* gw = static_cast<const __nv_bfloat16*>(gate_w_bf16);
  const auto* uw = static_cast<const __nv_bfloat16*>(up_w_bf16);
  int r = 0;
  while (r + 4 <= rows) {
    bf16_gemv_swiglu_batch_bf16_kernel<4><<<blocks, kWarpsPerBlock * 32, 0, stream>>>(
        ob + static_cast<std::size_t>(r) * M, xb + static_cast<std::size_t>(r) * K, gw, uw, M, K);
    r += 4;
  }
  const int rem = rows - r;
  if (rem == 3) {
    bf16_gemv_swiglu_batch_bf16_kernel<3><<<blocks, kWarpsPerBlock * 32, 0, stream>>>(
        ob + static_cast<std::size_t>(r) * M, xb + static_cast<std::size_t>(r) * K, gw, uw, M, K);
  } else if (rem == 2) {
    bf16_gemv_swiglu_batch_bf16_kernel<2><<<blocks, kWarpsPerBlock * 32, 0, stream>>>(
        ob + static_cast<std::size_t>(r) * M, xb + static_cast<std::size_t>(r) * K, gw, uw, M, K);
  } else if (rem == 1) {
    bf16_gemv_swiglu_batch_bf16_kernel<1><<<blocks, kWarpsPerBlock * 32, 0, stream>>>(
        ob + static_cast<std::size_t>(r) * M, xb + static_cast<std::size_t>(r) * K, gw, uw, M, K);
  }
}

void launch_rope_qk_inplace_bf16(void* q_bf16, void* k_bf16, int num_q_heads, int num_kv_heads,
                                 int head_dim, int pos, float rope_theta, cudaStream_t stream) {
  const int total_heads = num_q_heads + num_kv_heads;
  const int half = head_dim >> 1;
  if (total_heads <= 0 || half <= 0) return;
  const double log_theta = std::log(static_cast<double>(rope_theta));
  rope_qk_inplace_bf16_kernel<<<total_heads, half, 0, stream>>>(
      static_cast<__nv_bfloat16*>(q_bf16), static_cast<__nv_bfloat16*>(k_bf16), num_q_heads,
      num_kv_heads, head_dim, pos, log_theta);
}

void launch_paged_kv_append_bf16(std::byte* kv_pool_base, std::size_t page_bytes,
                                 std::uint32_t page_id, std::uint32_t token_slot_in_page,
                                 const void* k_bf16, const void* v_bf16, int num_kv_heads,
                                 int head_dim, std::size_t v_offset_in_page_bytes,
                                 cudaStream_t stream) {
  const int kv_elems = num_kv_heads * head_dim;
  if (kv_elems <= 0) return;
  constexpr int kThreads = 256;
  const int blocks = (kv_elems + kThreads - 1) / kThreads;
  paged_kv_append_bf16_kernel<<<blocks, kThreads, 0, stream>>>(
      kv_pool_base, page_bytes, page_id, token_slot_in_page,
      static_cast<const __nv_bfloat16*>(k_bf16), static_cast<const __nv_bfloat16*>(v_bf16),
      kv_elems, v_offset_in_page_bytes);
}

void launch_paged_gqa_attn_bf16(void* out_bf16, const void* q_bf16, const std::byte* kv_pool_base,
                                std::size_t page_bytes, std::size_t v_offset_in_page_bytes,
                                const std::uint32_t* block_table_dev, int tokens_per_page,
                                int seq_len, int num_q_heads, int num_kv_heads, int head_dim,
                                cudaStream_t stream) {
  if (num_q_heads <= 0 || seq_len <= 0) return;
  constexpr int kThreads = 256;
  paged_gqa_attn_bf16_kernel<<<num_q_heads, kThreads, 0, stream>>>(
      static_cast<__nv_bfloat16*>(out_bf16), static_cast<const __nv_bfloat16*>(q_bf16),
      kv_pool_base, page_bytes, v_offset_in_page_bytes, block_table_dev, tokens_per_page, seq_len,
      num_q_heads, num_kv_heads, head_dim);
}

void launch_silu_mul_bf16(void* out_bf16, const void* gate_bf16, const void* up_bf16, int n,
                          cudaStream_t stream) {
  if (n <= 0) return;
  constexpr int kThreads = 256;
  const int blocks = (n + kThreads - 1) / kThreads;
  silu_mul_bf16_kernel<<<blocks, kThreads, 0, stream>>>(
      static_cast<__nv_bfloat16*>(out_bf16), static_cast<const __nv_bfloat16*>(gate_bf16),
      static_cast<const __nv_bfloat16*>(up_bf16), n);
}

void launch_add_inplace_bf16(void* dst_bf16, const void* src_bf16, int n, cudaStream_t stream) {
  if (n <= 0) return;
  constexpr int kThreads = 256;
  const int blocks = (n + kThreads - 1) / kThreads;
  add_inplace_bf16_kernel<<<blocks, kThreads, 0, stream>>>(
      static_cast<__nv_bfloat16*>(dst_bf16), static_cast<const __nv_bfloat16*>(src_bf16), n);
}

void launch_argmax_bf16(std::uint32_t* out_token_id_dev, const void* logits_bf16, int vocab_size,
                        cudaStream_t stream) {
  if (vocab_size <= 0) return;
  argmax_bf16_kernel<<<1, 256, 0, stream>>>(
      out_token_id_dev, static_cast<const __nv_bfloat16*>(logits_bf16), vocab_size);
}

void launch_l2_norm_f32_from_bf16(float* out_f32, const void* x_bf16, int n, cudaStream_t stream) {
  if (n <= 0) return;
  l2_norm_f32_from_bf16_kernel<<<1, 256, 0, stream>>>(
      out_f32, static_cast<const __nv_bfloat16*>(x_bf16), n);
}

double benchmark_bandwidth_gbps(void* dst, const void* src, std::size_t bytes, int iters,
                                cudaStream_t stream) {
  const std::size_t n_vec = bytes / sizeof(uint4);
  if (n_vec == 0 || iters <= 0) return 0.0;

  constexpr int kThreads = 256;
  const int blocks = static_cast<int>((n_vec + kThreads - 1) / kThreads > 2048
                                          ? 2048
                                          : (n_vec + kThreads - 1) / kThreads);

  bandwidth_copy_kernel<<<blocks, kThreads, 0, stream>>>(static_cast<uint4*>(dst),
                                                         static_cast<const uint4*>(src), n_vec);
  cudaStreamSynchronize(stream);

  CudaTimer timer;
  timer.start(stream);
  for (int i = 0; i < iters; ++i) {
    bandwidth_copy_kernel<<<blocks, kThreads, 0, stream>>>(static_cast<uint4*>(dst),
                                                           static_cast<const uint4*>(src), n_vec);
  }
  const float ms = timer.stop_ms(stream);
  if (ms <= 0.0f) return 0.0;

  const double total_bytes = 2.0 * static_cast<double>(n_vec * sizeof(uint4)) * iters;
  return (total_bytes / 1e9) / (static_cast<double>(ms) / 1e3);
}

GemvBenchResult benchmark_nvfp4_gemv(int M, int K, int iters, cudaStream_t stream) {
  GemvBenchResult res{};
  if (M <= 0 || K <= 0 || (K & 15) != 0 || iters <= 0) return res;

  const std::size_t w_bytes = static_cast<std::size_t>(M) * (K / 2);
  const std::size_t s_bytes = static_cast<std::size_t>(M) * (K / 16);
  const std::size_t x_bytes = static_cast<std::size_t>(K) * sizeof(__nv_bfloat16);
  const std::size_t o_bytes = static_cast<std::size_t>(M) * sizeof(__nv_bfloat16);

  std::uint8_t* d_w = nullptr;
  std::uint8_t* d_s = nullptr;
  void* d_x = nullptr;
  void* d_o = nullptr;

  if (cudaMalloc(&d_w, w_bytes) != cudaSuccess || cudaMalloc(&d_s, s_bytes) != cudaSuccess ||
      cudaMalloc(&d_x, x_bytes) != cudaSuccess || cudaMalloc(&d_o, o_bytes) != cudaSuccess) {
    if (d_w) cudaFree(d_w);
    if (d_s) cudaFree(d_s);
    if (d_x) cudaFree(d_x);
    if (d_o) cudaFree(d_o);
    return res;
  }

  cudaMemsetAsync(d_w, 0x22, w_bytes, stream);
  cudaMemsetAsync(d_s, 0x38, s_bytes, stream);
  cudaMemsetAsync(d_x, 0x3F, x_bytes, stream);
  cudaStreamSynchronize(stream);

  CudaGraphSlot graph;
  bool use_graph = false;
  if (graph.begin_capture(stream)) {
    launch_nvfp4_gemv_bf16(d_o, d_x, d_w, d_s, 1.0f, nullptr, M, K, stream);
    use_graph = graph.end_capture(stream);
  }

  for (int i = 0; i < 10; ++i) {
    if (use_graph) {
      (void)graph.launch(stream);
    } else {
      launch_nvfp4_gemv_bf16(d_o, d_x, d_w, d_s, 1.0f, nullptr, M, K, stream);
    }
  }
  cudaStreamSynchronize(stream);

  CudaTimer timer;
  timer.start(stream);
  for (int i = 0; i < iters; ++i) {
    if (use_graph) {
      (void)graph.launch(stream);
    } else {
      launch_nvfp4_gemv_bf16(d_o, d_x, d_w, d_s, 1.0f, nullptr, M, K, stream);
    }
  }
  const float ms = timer.stop_ms(stream);

  res.latency_us = (static_cast<double>(ms) * 1000.0) / static_cast<double>(iters);
  const double bytes_moved = static_cast<double>(w_bytes + s_bytes + x_bytes + o_bytes);
  res.effective_gbps = (bytes_moved / 1e9) / (res.latency_us / 1e6);

  cudaFree(d_w);
  cudaFree(d_s);
  cudaFree(d_x);
  cudaFree(d_o);
  return res;
}

}  // namespace glitter::kernels
