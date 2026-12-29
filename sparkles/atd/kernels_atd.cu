// SPDX-License-Identifier: Apache-2.0
#include "kernels_atd.hpp"

#include <cublas_v2.h>
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_fp8.h>
#include <cuda_runtime.h>
#include <math.h>
#include <stdint.h>

namespace glitter::kernels::atd {

namespace {

cublasHandle_t g_atd_cublas = nullptr;
void* g_atd_cublas_ws = nullptr;
std::size_t g_atd_cublas_ws_bytes = 0;
bool g_atd_cublas_ws_bound = false;

bool ensure_atd_cublas() {
  if (g_atd_cublas == nullptr) {
    if (cublasCreate(&g_atd_cublas) != CUBLAS_STATUS_SUCCESS) {
      g_atd_cublas = nullptr;
      return false;
    }
    cublasSetMathMode(g_atd_cublas, CUBLAS_DEFAULT_MATH);
    g_atd_cublas_ws_bound = false;
  }
  if (!g_atd_cublas_ws_bound && g_atd_cublas_ws != nullptr && g_atd_cublas_ws_bytes > 0) {
    cublasSetWorkspace(g_atd_cublas, g_atd_cublas_ws, g_atd_cublas_ws_bytes);
    g_atd_cublas_ws_bound = true;
  }
  return true;
}

__device__ __forceinline__ float b2f(__nv_bfloat16 v) { return __bfloat162float(v); }
__device__ __forceinline__ __nv_bfloat16 f2b(float v) { return __float2bfloat16(v); }

__device__ __forceinline__ float exact_gelu(float x) {
  return 0.5f * x * (1.0f + erff(x * 0.70710678118654752440f));
}

__device__ __forceinline__ float warp_sum(float v) {
#pragma unroll
  for (int o = 16; o > 0; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
  return v;
}

__device__ __forceinline__ float block_sum(float v, float* smem) {
  const int tid = threadIdx.x;
  const int lane = tid & 31;
  const int wid = tid >> 5;
  v = warp_sum(v);
  if (lane == 0) smem[wid] = v;
  __syncthreads();
  const int nw = (blockDim.x + 31) >> 5;
  v = (tid < nw) ? smem[tid] : 0.0f;
  if (wid == 0) {
    v = warp_sum(v);
    if (lane == 0) smem[0] = v;
  }
  __syncthreads();
  return smem[0];
}

#if !defined(__CUDA_ARCH__) || __CUDA_ARCH__ < 1200
__device__ __constant__ float kE2M1Lut[16] = {
    0.0f,  0.5f,  1.0f,  1.5f,  2.0f,  3.0f,  4.0f,  6.0f,
    -0.0f, -0.5f, -1.0f, -1.5f, -2.0f, -3.0f, -4.0f, -6.0f,
};
#endif

__device__ __forceinline__ void unpack_e2m1x16_f32(uint2 packed, float2& w0, float2& w1, float2& w2,
                                                   float2& w3, float2& w4, float2& w5, float2& w6,
                                                   float2& w7) {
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
}

// 0a. GPU 32-frame 400-pt STFT + Slaney 128-mel log10 directly into 300-frame ring buffer.
//     Grid: (32 frames, 1, 1), Block: (256, 1, 1):
//       Step 1: threads 0..200 compute power[k] = re^2 + im^2 over 400 Hann-windowed samples.
//       Step 2: threads 0..127 compute sparse Slaney mel dot product + log10(max(acc, 1e-10)).
__global__ void atd_stft_logmel_32f_kernel(const float* __restrict__ pcm_5360,
                                           const float* __restrict__ win_400,
                                           const float* __restrict__ cos_201x400,
                                           const float* __restrict__ sin_201x400,
                                           const float* __restrict__ fb_128x201,
                                           const int* __restrict__ fb_lo,
                                           const int* __restrict__ fb_hi,
                                           float* __restrict__ mel_ring_300x128,
                                           const int* __restrict__ mel_meta) {
  __shared__ float s_x[400];
  __shared__ float s_pow[201];
  const int f = blockIdx.x;  // 0..31
  const int tid = threadIdx.x;
  const float* frame_pcm = pcm_5360 + f * 160;
  for (int n = tid; n < 400; n += blockDim.x) {
    s_x[n] = frame_pcm[n] * __ldg(&win_400[n]);
  }
  __syncthreads();

  if (tid < 201) {
    const float* cr = cos_201x400 + static_cast<size_t>(tid) * 400u;
    const float* sr = sin_201x400 + static_cast<size_t>(tid) * 400u;
    float re = 0.0f;
    float im = 0.0f;
    for (int n = 0; n < 400; ++n) {
      const float x = s_x[n];
      re = fmaf(x, __ldg(&cr[n]), re);
      im = fmaf(-x, __ldg(&sr[n]), im);
    }
    s_pow[tid] = re * re + im * im;
  }
  __syncthreads();

  if (tid < 128) {
    const int lo = __ldg(&fb_lo[tid]);
    const int hi = __ldg(&fb_hi[tid]);
    const float* fb_row = fb_128x201 + static_cast<size_t>(tid) * 201u;
    double acc = 0.0;
    for (int k = lo; k < hi; ++k) {
      acc += static_cast<double>(__ldg(&fb_row[k])) * static_cast<double>(s_pow[k]);
    }
    const int write_slot = (mel_meta[0] + f) % 300;
    mel_ring_300x128[static_cast<size_t>(write_slot) * 128u + tid] =
        static_cast<float>(log10(fmax(acc, 1e-10)));
  }
}

// 0b. Pack 300-frame causal ring buffer into [3, 128, 100] BF16 with left zero-padding.
__global__ void atd_pack_mel_ring_bf16_kernel(const float* __restrict__ mel_ring_300x128,
                                              const int* __restrict__ mel_meta, float floor_val,
                                              float norm_offset, float inv_norm_scale,
                                              __nv_bfloat16* __restrict__ mel_bf16_out) {
  const int idx = blockIdx.x * blockDim.x + threadIdx.x;
  constexpr int kTotal = 3 * 128 * 100;
  if (idx >= kTotal) return;
  const int b = idx / 12800;
  const int rem = idx - b * 12800;
  const int m = rem / 100;
  const int t_local = rem - m * 100;
  const int col = b * 100 + t_local;  // 0..299

  const int n_valid = mel_meta[1];  // 1..300
  const int pad_cols = 300 - n_valid;
  if (col < pad_cols) {
    mel_bf16_out[idx] = __float2bfloat16(0.0f);
    return;
  }
  const int write_end = (mel_meta[0] + 32) % 300;
  int ring_f = write_end - (300 - col);
  if (ring_f < 0) ring_f += 300;
  const float raw = mel_ring_300x128[static_cast<size_t>(ring_f) * 128u + m];
  const float v = (fmaxf(raw, floor_val) + norm_offset) * inv_norm_scale;
  mel_bf16_out[idx] = f2b(v);
}

// 1a-0. One-time load-time Conv1 weight pad: [C_out, 9] -> [C_out, 16] BF16.
__global__ void pad_conv1_w_k9_to_k16_kernel(const __nv_bfloat16* __restrict__ src,
                                             __nv_bfloat16* __restrict__ dst, int C_out) {
  const int idx = blockIdx.x * blockDim.x + threadIdx.x;
  const int total = C_out * 16;
  if (idx >= total) return;
  const int co = idx >> 4;
  const int k = idx & 15;
  dst[idx] = (k < 9) ? src[co * 9 + k] : __float2bfloat16(0.0f);
}

// 1a. One-time load-time Conv2d weight transform: [C_out, C_in, 9] -> [C_out, 9, C_in].
__global__ void transpose_conv_w_oihw_to_ohwi_kernel(const __nv_bfloat16* __restrict__ src,
                                                     __nv_bfloat16* __restrict__ dst, int C_out,
                                                     int C_in) {
  const size_t total = static_cast<size_t>(C_out) * static_cast<size_t>(C_in) * 9u;
  const size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (idx >= total) return;
  const int tap_c = 9 * C_in;
  const int co = static_cast<int>(idx / tap_c);
  const int rem = static_cast<int>(idx - static_cast<size_t>(co) * tap_c);
  const int tap = rem / C_in;
  const int ci = rem - tap * C_in;
  dst[idx] = src[(static_cast<size_t>(co) * C_in + ci) * 9u + tap];
}

// 1b. NHWC stride-2, pad-1, 3x3 im2col for C_in == 1 with K=16 zero padding for Tensor Cores.
__global__ void im2col_nhwc_s2_c1_pad16_kernel(const __nv_bfloat16* __restrict__ x,
                                               __nv_bfloat16* __restrict__ col, int B, int H_in,
                                               int W_in, int H_out, int W_out) {
  const int total_rows = B * H_out * W_out;
  const size_t total = static_cast<size_t>(total_rows) * 16u;
  const size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (idx >= total) return;
  const int r = static_cast<int>(idx >> 4);
  const int k = static_cast<int>(idx & 15u);
  if (k >= 9) {
    col[idx] = __float2bfloat16(0.0f);
    return;
  }
  const int hw_out = H_out * W_out;
  const int b = r / hw_out;
  const int hw = r - b * hw_out;
  const int ho = hw / W_out;
  const int wo = hw - ho * W_out;
  const int kh = k / 3;
  const int kw = k - kh * 3;
  const int hi = ho * 2 + kh - 1;
  const int wi = wo * 2 + kw - 1;
  if (hi >= 0 && hi < H_in && wi >= 0 && wi < W_in) {
    col[idx] = x[(static_cast<size_t>(b) * H_in + hi) * W_in + wi];
  } else {
    col[idx] = __float2bfloat16(0.0f);
  }
}

// 1c. Vectorized 128-bit (uint4 = 8x BF16) NHWC stride-2, pad-1, 3x3 im2col for C_in % 8 == 0.
// Grid: (B * H_out * W_out, 9, 1), Block: (128, 1, 1) — each block copies C_in/8 uint4s.
__global__ void im2col_nhwc_s2_vec8_kernel(const __nv_bfloat16* __restrict__ x,
                                           __nv_bfloat16* __restrict__ col, int H_in, int W_in,
                                           int C_in, int H_out, int W_out) {
  const int r = blockIdx.x;
  const int tap = blockIdx.y;  // 0..8
  const int hw_out = H_out * W_out;
  const int b = r / hw_out;
  const int hw = r - b * hw_out;
  const int ho = hw / W_out;
  const int wo = hw - ho * W_out;
  const int kh = tap / 3;
  const int kw = tap - kh * 3;
  const int hi = ho * 2 + kh - 1;
  const int wi = wo * 2 + kw - 1;

  const int c8 = C_in >> 3;
  auto* dst = reinterpret_cast<uint4*>(col + (static_cast<size_t>(r) * 9u + tap) * C_in);
  if (hi >= 0 && hi < H_in && wi >= 0 && wi < W_in) {
    const auto* src = reinterpret_cast<const uint4*>(
        x + ((static_cast<size_t>(b) * H_in + hi) * W_in + wi) * C_in);
    for (int i = threadIdx.x; i < c8; i += blockDim.x) {
      dst[i] = __ldg(&src[i]);
    }
  } else {
    const uint4 zero4 = make_uint4(0u, 0u, 0u, 0u);
    for (int i = threadIdx.x; i < c8; i += blockDim.x) {
      dst[i] = zero4;
    }
  }
}

// 1d. Fused bias + exact GELU in-place: y[r, m] = gelu(y[r, m] + bias[m]).
__global__ void add_bias_gelu_rows_bf16_kernel(__nv_bfloat16* __restrict__ y,
                                               const __nv_bfloat16* __restrict__ bias, int rows,
                                               int M) {
  const size_t total = static_cast<size_t>(rows) * M;
  const size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (idx >= total) return;
  const int m = static_cast<int>(idx % M);
  const float v = b2f(y[idx]) + (bias ? b2f(bias[m]) : 0.0f);
  y[idx] = f2b(exact_gelu(v));
}

// 1e. Fused residual add (+ optional bias): dst[r, m] += x[r, m] [+ bias[m]].
__global__ void add_bias_residual_rows_bf16_kernel(__nv_bfloat16* __restrict__ dst,
                                                   const __nv_bfloat16* __restrict__ x,
                                                   const __nv_bfloat16* __restrict__ bias, int rows,
                                                   int M) {
  const size_t total = static_cast<size_t>(rows) * M;
  const size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (idx >= total) return;
  const int m = static_cast<int>(idx % M);
  const float v = b2f(dst[idx]) + b2f(x[idx]) + (bias ? b2f(bias[m]) : 0.0f);
  dst[idx] = f2b(v);
}

// 2. Permute NHWC [B, F, T, C] -> [B * T, C * F].
__global__ void permute_nhwc_to_bt_cf_kernel(const __nv_bfloat16* __restrict__ x,
                                             __nv_bfloat16* __restrict__ out, int B, int F, int T,
                                             int C) {
  const size_t total = static_cast<size_t>(B) * F * T * C;
  const size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (idx >= total) return;
  const int cf = C * F;
  const int bt = static_cast<int>(idx / cf);
  const int cf_i = static_cast<int>(idx - static_cast<size_t>(bt) * cf);
  const int b = bt / T;
  const int t = bt - b * T;
  const int c = cf_i / F;
  const int f = cf_i - c * F;
  out[idx] = x[((static_cast<size_t>(b) * F + f) * T + t) * C + c];
}

// 3. Vectorized LayerNorm with bias: [rows, hidden] (uint4 fast path when hidden % 8 == 0).
__global__ void layernorm_bf16_kernel(const __nv_bfloat16* __restrict__ x,
                                      const __nv_bfloat16* __restrict__ w,
                                      const __nv_bfloat16* __restrict__ b,
                                      __nv_bfloat16* __restrict__ out, int hidden, float eps) {
  __shared__ float smem[32];
  const int row = blockIdx.x;
  const int tid = threadIdx.x;
  const __nv_bfloat16* xr = x + static_cast<size_t>(row) * hidden;
  __nv_bfloat16* orow = out + static_cast<size_t>(row) * hidden;

  if ((hidden & 7) == 0) {
    const int h8 = hidden >> 3;
    const auto* xv = reinterpret_cast<const uint4*>(xr);
    const auto* wv = reinterpret_cast<const uint4*>(w);
    const auto* bv = b ? reinterpret_cast<const uint4*>(b) : nullptr;
    auto* ov = reinterpret_cast<uint4*>(orow);

    float s1 = 0.0f;
    for (int i = tid; i < h8; i += blockDim.x) {
      const uint4 u = __ldg(&xv[i]);
      const auto* p = reinterpret_cast<const __nv_bfloat162*>(&u);
#pragma unroll
      for (int j = 0; j < 4; ++j) {
        const float2 f = __bfloat1622float2(p[j]);
        s1 += f.x + f.y;
      }
    }
    const float mean = block_sum(s1, smem) / static_cast<float>(hidden);

    float s2 = 0.0f;
    for (int i = tid; i < h8; i += blockDim.x) {
      const uint4 u = __ldg(&xv[i]);
      const auto* p = reinterpret_cast<const __nv_bfloat162*>(&u);
#pragma unroll
      for (int j = 0; j < 4; ++j) {
        const float2 f = __bfloat1622float2(p[j]);
        const float d0 = f.x - mean;
        const float d1 = f.y - mean;
        s2 = fmaf(d0, d0, s2);
        s2 = fmaf(d1, d1, s2);
      }
    }
    const float inv_std = rsqrtf(block_sum(s2, smem) / static_cast<float>(hidden) + eps);

    for (int i = tid; i < h8; i += blockDim.x) {
      const uint4 xu = __ldg(&xv[i]);
      const uint4 wu = __ldg(&wv[i]);
      const uint4 bu = bv ? __ldg(&bv[i]) : make_uint4(0u, 0u, 0u, 0u);
      const auto* xp = reinterpret_cast<const __nv_bfloat162*>(&xu);
      const auto* wp = reinterpret_cast<const __nv_bfloat162*>(&wu);
      const auto* bp = reinterpret_cast<const __nv_bfloat162*>(&bu);
      uint4 ou{};
      auto* op = reinterpret_cast<__nv_bfloat162*>(&ou);
#pragma unroll
      for (int j = 0; j < 4; ++j) {
        const float2 xf = __bfloat1622float2(xp[j]);
        const float2 wf = __bfloat1622float2(wp[j]);
        const float2 bf = bv ? __bfloat1622float2(bp[j]) : make_float2(0.0f, 0.0f);
        const float y0 = (xf.x - mean) * inv_std * wf.x + bf.x;
        const float y1 = (xf.y - mean) * inv_std * wf.y + bf.y;
        op[j] = __floats2bfloat162_rn(y0, y1);
      }
      ov[i] = ou;
    }
    return;
  }

  float s1 = 0.0f;
  for (int c = tid; c < hidden; c += blockDim.x) s1 += b2f(xr[c]);
  const float mean = block_sum(s1, smem) / static_cast<float>(hidden);
  float s2 = 0.0f;
  for (int c = tid; c < hidden; c += blockDim.x) {
    const float d = b2f(xr[c]) - mean;
    s2 += d * d;
  }
  const float inv_std = rsqrtf(block_sum(s2, smem) / static_cast<float>(hidden) + eps);
  for (int c = tid; c < hidden; c += blockDim.x) {
    const float n = (b2f(xr[c]) - mean) * inv_std;
    orow[c] = f2b(n * b2f(w[c]) + (b ? b2f(b[c]) : 0.0f));
  }
}

__global__ void gelu_inplace_bf16_kernel(__nv_bfloat16* __restrict__ x, int n) {
  const int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i < n) x[i] = f2b(exact_gelu(b2f(x[i])));
}

__global__ void add_bias_rows_bf16_kernel(__nv_bfloat16* __restrict__ y,
                                          const __nv_bfloat16* __restrict__ bias, int rows, int M) {
  const size_t total = static_cast<size_t>(rows) * M;
  const size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (idx >= total) return;
  const int m = static_cast<int>(idx % M);
  y[idx] = f2b(b2f(y[idx]) + b2f(bias[m]));
}

// 4a. Zero-smem, zero-barrier 1-warp-per-head complex-pair RoPE MHA for head_dim == 64!
// Each lane p in [0..31] owns complex pair (2p, 2p+1) -> 32 lanes == 64 head_dim.
// Grid: (seq_len, (num_heads + 3) / 4, 1), Block: (128, 1, 1) (4 warps = 4 heads/CTA).
__global__ void audio_rope_mha_hd64_bf16_kernel(
    const __nv_bfloat16* __restrict__ q_in, const __nv_bfloat16* __restrict__ k_in,
    const __nv_bfloat16* __restrict__ v_in, const float* __restrict__ rope_cos,
    const float* __restrict__ rope_sin, __nv_bfloat16* __restrict__ out, int seq_len, int num_heads,
    int win_left, int win_right) {
  const int qi = blockIdx.x;
  const int wid = threadIdx.x >> 5;
  const int pair = threadIdx.x & 31;  // 0..31
  const int h = blockIdx.y * 4 + wid;
  if (h >= num_heads) return;

  constexpr int kHd = 64;
  constexpr int kHalf = 32;
  const int d_model = num_heads * kHd;
  const float scale = 0.125f;  // 1 / sqrt(64)

  const auto* q_p =
      reinterpret_cast<const __nv_bfloat162*>(q_in + static_cast<size_t>(qi) * d_model + h * kHd);
  const float2 qf = __bfloat1622float2(__ldg(&q_p[pair]));
  const float cq = __ldg(&rope_cos[qi * kHalf + pair]);
  const float sq = __ldg(&rope_sin[qi * kHalf + pair]);
  const float qr0 = qf.x * cq - qf.y * sq;
  const float qr1 = qf.y * cq + qf.x * sq;

  const int lo = (win_left >= 0) ? max(0, qi - win_left) : 0;
  const int hi = (win_right >= 0) ? min(seq_len - 1, qi + win_right) : (seq_len - 1);

  float m_max = -1e30f;
  float l_sum = 0.0f;
  float acc0 = 0.0f;
  float acc1 = 0.0f;

  for (int ki = lo; ki <= hi; ++ki) {
    const auto* k_p =
        reinterpret_cast<const __nv_bfloat162*>(k_in + static_cast<size_t>(ki) * d_model + h * kHd);
    const auto* v_p =
        reinterpret_cast<const __nv_bfloat162*>(v_in + static_cast<size_t>(ki) * d_model + h * kHd);
    const float2 kf = __bfloat1622float2(__ldg(&k_p[pair]));
    const float ck = __ldg(&rope_cos[ki * kHalf + pair]);
    const float sk = __ldg(&rope_sin[ki * kHalf + pair]);
    const float kr0 = kf.x * ck - kf.y * sk;
    const float kr1 = kf.y * ck + kf.x * sk;

    const float dot = warp_sum(fmaf(qr0, kr0, qr1 * kr1)) * scale;
    const float new_m = fmaxf(m_max, dot);
    const float exp_old = __expf(m_max - new_m);
    const float exp_cur = __expf(dot - new_m);
    const float2 vf = __bfloat1622float2(__ldg(&v_p[pair]));
    acc0 = fmaf(acc0, exp_old, exp_cur * vf.x);
    acc1 = fmaf(acc1, exp_old, exp_cur * vf.y);
    l_sum = fmaf(l_sum, exp_old, exp_cur);
    m_max = new_m;
  }

  const float inv_l = 1.0f / fmaxf(l_sum, 1e-12f);
  auto* o_p =
      reinterpret_cast<__nv_bfloat162*>(out + static_cast<size_t>(qi) * d_model + h * kHd);
  o_p[pair] = __floats2bfloat162_rn(acc0 * inv_l, acc1 * inv_l);
}

// 4b. Generic fallback RoPE MHA for head_dim != 64.
__global__ void audio_rope_mha_generic_bf16_kernel(
    const __nv_bfloat16* __restrict__ q_in, const __nv_bfloat16* __restrict__ k_in,
    const __nv_bfloat16* __restrict__ v_in, const float* __restrict__ rope_cos,
    const float* __restrict__ rope_sin, __nv_bfloat16* __restrict__ out, int seq_len, int num_heads,
    int head_dim, int win_left, int win_right) {
  __shared__ float s_q[128];
  __shared__ float s_k[128];
  __shared__ float smem[32];

  const int qi = blockIdx.x;
  const int h = blockIdx.y;
  const int d = threadIdx.x;
  if (d >= head_dim) return;

  const int d_model = num_heads * head_dim;
  const int half_d = head_dim >> 1;
  const float scale = rsqrtf(static_cast<float>(head_dim));
  const int pair = d >> 1;
  const bool is_odd = (d & 1) != 0;

  s_q[d] = b2f(q_in[static_cast<size_t>(qi) * d_model + h * head_dim + d]);
  __syncthreads();
  const float cq = rope_cos[qi * half_d + pair];
  const float sq = rope_sin[qi * half_d + pair];
  const float q0 = s_q[2 * pair], q1 = s_q[2 * pair + 1];
  const float q_rot = is_odd ? (q1 * cq + q0 * sq) : (q0 * cq - q1 * sq);

  const int lo = (win_left >= 0) ? max(0, qi - win_left) : 0;
  const int hi = (win_right >= 0) ? min(seq_len - 1, qi + win_right) : (seq_len - 1);

  float m_max = -1e30f;
  float l_sum = 0.0f;
  float acc = 0.0f;
  for (int ki = lo; ki <= hi; ++ki) {
    s_k[d] = b2f(k_in[static_cast<size_t>(ki) * d_model + h * head_dim + d]);
    __syncthreads();
    const float ck = rope_cos[ki * half_d + pair];
    const float sk = rope_sin[ki * half_d + pair];
    const float k0 = s_k[2 * pair], k1 = s_k[2 * pair + 1];
    const float k_rot = is_odd ? (k1 * ck + k0 * sk) : (k0 * ck - k1 * sk);
    const float dot = block_sum(q_rot * k_rot, smem) * scale;
    const float new_m = fmaxf(m_max, dot);
    const float exp_old = __expf(m_max - new_m);
    const float exp_cur = __expf(dot - new_m);
    acc = fmaf(acc, exp_old, exp_cur * b2f(v_in[static_cast<size_t>(ki) * d_model + h * head_dim + d]));
    l_sum = fmaf(l_sum, exp_old, exp_cur);
    m_max = new_m;
  }
  out[static_cast<size_t>(qi) * d_model + h * head_dim + d] = f2b(acc / fmaxf(l_sum, 1e-12f));
}

// 5. Vectorized assemble 8-token chunk embedding table.
__global__ void assemble_chunk_embeds_kernel(const int32_t* __restrict__ token_rows,
                                             const __nv_bfloat16* __restrict__ embed_special,
                                             const __nv_bfloat16* __restrict__ audio_emb,
                                             __nv_bfloat16* __restrict__ out, int hidden) {
  const int row = blockIdx.x;  // 0..7
  const int tid = threadIdx.x;
  const __nv_bfloat16* src = (row >= 2 && row <= 5)
                                 ? (audio_emb + static_cast<size_t>(row - 2) * hidden)
                                 : (embed_special + static_cast<size_t>(token_rows[row]) * hidden);
  __nv_bfloat16* dst = out + static_cast<size_t>(row) * hidden;
  if ((hidden & 7) == 0) {
    const int h8 = hidden >> 3;
    const auto* sv = reinterpret_cast<const uint4*>(src);
    auto* dv = reinterpret_cast<uint4*>(dst);
    for (int i = tid; i < h8; i += blockDim.x) dv[i] = __ldg(&sv[i]);
  } else {
    for (int c = tid; c < hidden; c += blockDim.x) dst[c] = src[c];
  }
}

// 6. Vectorized Zero-centered RMSNorm with optional residual add & writeback (`1 + w`).
__global__ void zero_rmsnorm_bf16_kernel(const __nv_bfloat16* __restrict__ x,
                                         const __nv_bfloat16* __restrict__ res_in,
                                         const __nv_bfloat16* __restrict__ w,
                                         __nv_bfloat16* __restrict__ norm_out,
                                         __nv_bfloat16* __restrict__ res_out, int hidden,
                                         float eps) {
  __shared__ float smem[32];
  const int row = blockIdx.x;
  const int tid = threadIdx.x;
  const __nv_bfloat16* xr = x + static_cast<size_t>(row) * hidden;
  const __nv_bfloat16* rr = res_in ? (res_in + static_cast<size_t>(row) * hidden) : nullptr;
  __nv_bfloat16* nr = norm_out + static_cast<size_t>(row) * hidden;
  __nv_bfloat16* ro = res_out ? (res_out + static_cast<size_t>(row) * hidden) : nullptr;

  if ((hidden & 7) == 0) {
    const int h8 = hidden >> 3;
    const auto* xv = reinterpret_cast<const uint4*>(xr);
    const auto* rv = rr ? reinterpret_cast<const uint4*>(rr) : nullptr;
    const auto* wv = reinterpret_cast<const uint4*>(w);
    auto* nv = reinterpret_cast<uint4*>(nr);
    auto* rov = ro ? reinterpret_cast<uint4*>(ro) : nullptr;

    float sq = 0.0f;
    for (int i = tid; i < h8; i += blockDim.x) {
      const uint4 xu = __ldg(&xv[i]);
      const uint4 ru = rv ? __ldg(&rv[i]) : make_uint4(0u, 0u, 0u, 0u);
      const auto* xp = reinterpret_cast<const __nv_bfloat162*>(&xu);
      const auto* rp = reinterpret_cast<const __nv_bfloat162*>(&ru);
      uint4 out_r{};
      auto* orp = reinterpret_cast<__nv_bfloat162*>(&out_r);
#pragma unroll
      for (int j = 0; j < 4; ++j) {
        const float2 xf = __bfloat1622float2(xp[j]);
        const float2 rf = rv ? __bfloat1622float2(rp[j]) : make_float2(0.0f, 0.0f);
        const float v0 = xf.x + rf.x;
        const float v1 = xf.y + rf.y;
        sq = fmaf(v0, v0, sq);
        sq = fmaf(v1, v1, sq);
        if (rov) orp[j] = __floats2bfloat162_rn(v0, v1);
      }
      if (rov) rov[i] = out_r;
    }
    const float inv_rms = rsqrtf(block_sum(sq, smem) / static_cast<float>(hidden) + eps);
    for (int i = tid; i < h8; i += blockDim.x) {
      const uint4 vu = rov ? rov[i] : __ldg(&xv[i]);
      const uint4 ru = (!rov && rv) ? __ldg(&rv[i]) : make_uint4(0u, 0u, 0u, 0u);
      const uint4 wu = __ldg(&wv[i]);
      const auto* vp = reinterpret_cast<const __nv_bfloat162*>(&vu);
      const auto* rp = reinterpret_cast<const __nv_bfloat162*>(&ru);
      const auto* wp = reinterpret_cast<const __nv_bfloat162*>(&wu);
      uint4 nu{};
      auto* np = reinterpret_cast<__nv_bfloat162*>(&nu);
#pragma unroll
      for (int j = 0; j < 4; ++j) {
        float2 vf = __bfloat1622float2(vp[j]);
        if (!rov && rv) {
          const float2 rf = __bfloat1622float2(rp[j]);
          vf.x += rf.x;
          vf.y += rf.y;
        }
        const float2 wf = __bfloat1622float2(wp[j]);
        np[j] = __floats2bfloat162_rn(vf.x * inv_rms * (1.0f + wf.x),
                                      vf.y * inv_rms * (1.0f + wf.y));
      }
      nv[i] = nu;
    }
    return;
  }

  float sq = 0.0f;
  for (int c = tid; c < hidden; c += blockDim.x) {
    const float v = b2f(xr[c]) + (rr ? b2f(rr[c]) : 0.0f);
    if (ro) ro[c] = f2b(v);
    sq += v * v;
  }
  const float inv_rms = rsqrtf(block_sum(sq, smem) / static_cast<float>(hidden) + eps);
  for (int c = tid; c < hidden; c += blockDim.x) {
    const float v = ro ? b2f(ro[c]) : (b2f(xr[c]) + (rr ? b2f(rr[c]) : 0.0f));
    nr[c] = f2b(v * inv_rms * (1.0f + b2f(w[c])));
  }
}

// 7. Fused GDN causal conv1d (d_conv=4) + SiLU + per-head L2-norm on Q & K.
__global__ void gdn_conv1d_silu_l2norm_kernel(float* __restrict__ conv_state,
                                              const __nv_bfloat16* __restrict__ qkv_in,
                                              const __nv_bfloat16* __restrict__ conv_w,
                                              __nv_bfloat16* __restrict__ qkv_out, int seq_len,
                                              int total_dim, int qk_heads, int head_dim) {
  __shared__ float smem[32];
  const int head = blockIdx.x;
  const int d = threadIdx.x;
  if (d >= head_dim) return;
  const int ch = head * head_dim + d;
  const bool do_l2 = (head < qk_heads);

  float4* st4 = reinterpret_cast<float4*>(conv_state + static_cast<size_t>(ch) * 4);
  const uint2 w_u = __ldg(reinterpret_cast<const uint2*>(conv_w + static_cast<size_t>(ch) * 4));
  const auto* wb = reinterpret_cast<const __nv_bfloat162*>(&w_u);
  const float2 w01 = __bfloat1622float2(wb[0]);
  const float2 w23 = __bfloat1622float2(wb[1]);
  float4 st = *st4;

  for (int t = 0; t < seq_len; ++t) {
    const float x = b2f(qkv_in[static_cast<size_t>(t) * total_dim + ch]);
    st.x = st.y;
    st.y = st.z;
    st.z = st.w;
    st.w = x;
    const float acc = st.x * w01.x + st.y * w01.y + st.z * w23.x + st.w * w23.y;
    float v = acc / (1.0f + __expf(-acc));
    if (do_l2) {
      const float sq_sum = block_sum(v * v, smem);
      v *= rsqrtf(sq_sum + 1e-6f);
    }
    qkv_out[static_cast<size_t>(t) * total_dim + ch] = f2b(v);
  }
  *st4 = st;
}

// 8. Fused single-weight-read GDN in_proj_a + in_proj_b BF16 GEMV + gate & beta across rows <= 8!
// Grid: ((num_v_heads + 7) / 8, 1, 1), Block: (256, 1, 1) — reads w_a & w_b ONCE for all 8 rows!
__global__ void gdn_ab_gate_beta_multirow_kernel(const __nv_bfloat16* __restrict__ x,
                                                 const __nv_bfloat16* __restrict__ w_a,
                                                 const __nv_bfloat16* __restrict__ w_b,
                                                 const float* __restrict__ a_log,
                                                 const float* __restrict__ dt_bias,
                                                 float* __restrict__ gate,
                                                 float* __restrict__ beta, int rows,
                                                 int num_v_heads, int hidden) {
  const int wid = threadIdx.x >> 5;
  const int lane = threadIdx.x & 31;
  const int vh = blockIdx.x * 8 + wid;
  if (vh >= num_v_heads) return;

  const int k8 = hidden >> 3;
  const auto* wav = reinterpret_cast<const uint4*>(w_a + static_cast<size_t>(vh) * hidden);
  const auto* wbv = reinterpret_cast<const uint4*>(w_b + static_cast<size_t>(vh) * hidden);

  float acc_a[8] = {0, 0, 0, 0, 0, 0, 0, 0};
  float acc_b[8] = {0, 0, 0, 0, 0, 0, 0, 0};

  for (int i = lane; i < k8; i += 32) {
    const uint4 au = __ldg(&wav[i]);
    const uint4 bu = __ldg(&wbv[i]);
    const auto* ab = reinterpret_cast<const __nv_bfloat162*>(&au);
    const auto* bb = reinterpret_cast<const __nv_bfloat162*>(&bu);
    float2 af[4], bf[4];
#pragma unroll
    for (int j = 0; j < 4; ++j) {
      af[j] = __bfloat1622float2(ab[j]);
      bf[j] = __bfloat1622float2(bb[j]);
    }
    for (int r = 0; r < rows; ++r) {
      const auto* xv = reinterpret_cast<const uint4*>(x + static_cast<size_t>(r) * hidden);
      const uint4 xu = __ldg(&xv[i]);
      const auto* xb = reinterpret_cast<const __nv_bfloat162*>(&xu);
      float sa = acc_a[r];
      float sb = acc_b[r];
#pragma unroll
      for (int j = 0; j < 4; ++j) {
        const float2 xf = __bfloat1622float2(xb[j]);
        sa = fmaf(xf.x, af[j].x, sa);
        sa = fmaf(xf.y, af[j].y, sa);
        sb = fmaf(xf.x, bf[j].x, sb);
        sb = fmaf(xf.y, bf[j].y, sb);
      }
      acc_a[r] = sa;
      acc_b[r] = sb;
    }
  }

  const float al = __expf(a_log[vh]);
  const float dtb = dt_bias[vh];
  for (int r = 0; r < rows; ++r) {
    const float va = warp_sum(acc_a[r]);
    const float vb = warp_sum(acc_b[r]);
    if (lane == 0) {
      const size_t idx = static_cast<size_t>(r) * num_v_heads + vh;
      const float xv_a = va + dtb;
      const float sp = (xv_a > 20.0f) ? xv_a : log1pf(__expf(xv_a));
      gate[idx] = __expf(-al * sp);
      beta[idx] = 1.0f / (1.0f + __expf(-vb));
    }
  }
}

// 9. Register-resident coalesced GDN recurrence (k_dim = v_dim = 128).
__global__ void __launch_bounds__(128, 4) gdn_recurrence_kernel(
    float* __restrict__ h_state, const __nv_bfloat16* __restrict__ qkv_smooth,
    const float* __restrict__ gate, const float* __restrict__ beta,
    __nv_bfloat16* __restrict__ output, int seq_len, int num_k_heads, int num_v_heads,
    int head_dim) {
  const int vh = blockIdx.x;
  const int wid = threadIdx.x >> 5;
  const int lane = threadIdx.x & 31;
  const int col = blockIdx.y * 4 + wid;
  if (vh >= num_v_heads || col >= head_dim) return;

  const int kh = vh / (num_v_heads / num_k_heads);
  const int qk_dim = num_k_heads * head_dim;
  const int v_dim_tot = num_v_heads * head_dim;
  const int qkv_stride = 2 * qk_dim + v_dim_tot;

  float4* H_col = reinterpret_cast<float4*>(
      h_state + (static_cast<size_t>(vh) * head_dim + col) * head_dim);
  float4 s = H_col[lane];
  const float inv_sqrt_d = rsqrtf(static_cast<float>(head_dim));

  for (int t = 0; t < seq_len; ++t) {
    const __nv_bfloat16* row = qkv_smooth + static_cast<size_t>(t) * qkv_stride;
    const uint2 q_u = __ldg(reinterpret_cast<const uint2*>(row + kh * head_dim) + lane);
    const uint2 k_u = __ldg(reinterpret_cast<const uint2*>(row + qk_dim + kh * head_dim) + lane);
    const auto* qb = reinterpret_cast<const __nv_bfloat162*>(&q_u);
    const auto* kb = reinterpret_cast<const __nv_bfloat162*>(&k_u);
    const float2 q01 = __bfloat1622float2(qb[0]);
    const float2 q23 = __bfloat1622float2(qb[1]);
    const float2 k01 = __bfloat1622float2(kb[0]);
    const float2 k23 = __bfloat1622float2(kb[1]);

    const float g = fminf(fmaxf(gate[static_cast<size_t>(t) * num_v_heads + vh], 1e-6f), 1.0f - 1e-6f);
    const float bt = beta[static_cast<size_t>(t) * num_v_heads + vh];
    const float v_col = b2f(row[2 * qk_dim + vh * head_dim + col]);

    const float kv = warp_sum(s.x * k01.x + s.y * k01.y + s.z * k23.x + s.w * k23.y);
    const float v_new = (v_col - g * kv) * bt;
    s.x = fmaf(k01.x, v_new, g * s.x);
    s.y = fmaf(k01.y, v_new, g * s.y);
    s.z = fmaf(k23.x, v_new, g * s.z);
    s.w = fmaf(k23.y, v_new, g * s.w);

    const float q_dot = warp_sum(s.x * q01.x + s.y * q01.y + s.z * q23.x + s.w * q23.y);
    if (lane == 0) {
      output[(static_cast<size_t>(t) * num_v_heads + vh) * head_dim + col] = f2b(q_dot * inv_sqrt_d);
    }
  }
  H_col[lane] = s;
}

// 10. Plain-weight per-head RMSNorm * SiLU(z).
__global__ void gdn_gated_rmsnorm_kernel(const __nv_bfloat16* __restrict__ y,
                                         const __nv_bfloat16* __restrict__ z,
                                         const __nv_bfloat16* __restrict__ w,
                                         __nv_bfloat16* __restrict__ out, int head_dim, float eps) {
  __shared__ float smem[32];
  const int row = blockIdx.x;
  const int d = threadIdx.x;
  if (d >= head_dim) return;
  const size_t off = static_cast<size_t>(row) * head_dim + d;
  const float yv = b2f(y[off]);
  const float inv_rms = rsqrtf(block_sum(yv * yv, smem) / static_cast<float>(head_dim) + eps);
  const float zv = b2f(z[off]);
  const float silu_z = zv / (1.0f + __expf(-zv));
  out[off] = f2b(yv * inv_rms * b2f(w[d]) * silu_z);
}

// 11. FullAttn Q/Gate split + zero-centered Q/K norm + partial rotate-half RoPE (precomputed
//     inv_freq + dynamic *pos_start_dev for CUDA Graph) + Paged KV append.
__global__ void fullattn_qkv_rope_paged_kernel(
    const __nv_bfloat16* __restrict__ q_gate, const __nv_bfloat16* __restrict__ k_in,
    const __nv_bfloat16* __restrict__ v_in, const __nv_bfloat16* __restrict__ qn_w,
    const __nv_bfloat16* __restrict__ kn_w, const float* __restrict__ rope_inv_freq,
    __nv_bfloat16* __restrict__ q_out, __nv_bfloat16* __restrict__ gate_out,
    std::byte* __restrict__ kv_pool_base, size_t page_bytes, size_t v_off_bytes,
    const uint32_t* __restrict__ block_table, int tokens_per_page,
    const int* __restrict__ pos_start_dev, int nq, int nkv, int head_dim, int rotary_dim,
    float eps) {
  __shared__ float smem[32];
  __shared__ float s_vec[256];
  const int row = blockIdx.x;
  const int h_idx = blockIdx.y;
  const int d = threadIdx.x;
  if (d >= head_dim) return;

  const int pos = (*pos_start_dev) + row;
  const int half_rot = rotary_dim >> 1;

  if (h_idx < nq) {
    const __nv_bfloat16* q_src = q_gate + (static_cast<size_t>(row) * nq + h_idx) * (2 * head_dim);
    const __nv_bfloat16* g_src = q_src + head_dim;
    const size_t dst_off = (static_cast<size_t>(row) * nq + h_idx) * head_dim;
    gate_out[dst_off + d] = g_src[d];

    const float val = b2f(q_src[d]);
    const float inv_rms = rsqrtf(block_sum(val * val, smem) / static_cast<float>(head_dim) + eps);
    s_vec[d] = val * inv_rms * (1.0f + b2f(qn_w[d]));
    __syncthreads();

    float out_v = s_vec[d];
    if (d < rotary_dim) {
      const int pair = (d < half_rot) ? d : (d - half_rot);
      const float ang = static_cast<float>(pos) * __ldg(&rope_inv_freq[pair]);
      float s = 0.0f, c = 1.0f;
      __sincosf(ang, &s, &c);
      const float x0 = s_vec[pair], x1 = s_vec[pair + half_rot];
      out_v = (d < half_rot) ? (x0 * c - x1 * s) : (x1 * c + x0 * s);
    }
    q_out[dst_off + d] = f2b(out_v);
  } else {
    const int kvh = h_idx - nq;
    const size_t src_off = (static_cast<size_t>(row) * nkv + kvh) * head_dim;
    const int page_idx = pos / tokens_per_page;
    const int slot = pos - page_idx * tokens_per_page;
    const uint32_t phys = block_table[page_idx];
    std::byte* page_ptr = kv_pool_base + static_cast<size_t>(phys) * page_bytes;
    const int kv_elems = nkv * head_dim;
    auto* k_dst = reinterpret_cast<__nv_bfloat16*>(page_ptr) + static_cast<size_t>(slot) * kv_elems +
                  kvh * head_dim;
    auto* v_dst = reinterpret_cast<__nv_bfloat16*>(page_ptr + v_off_bytes) +
                  static_cast<size_t>(slot) * kv_elems + kvh * head_dim;
    v_dst[d] = v_in[src_off + d];

    const float val = b2f(k_in[src_off + d]);
    const float inv_rms = rsqrtf(block_sum(val * val, smem) / static_cast<float>(head_dim) + eps);
    s_vec[d] = val * inv_rms * (1.0f + b2f(kn_w[d]));
    __syncthreads();

    float out_v = s_vec[d];
    if (d < rotary_dim) {
      const int pair = (d < half_rot) ? d : (d - half_rot);
      const float ang = static_cast<float>(pos) * __ldg(&rope_inv_freq[pair]);
      float s = 0.0f, c = 1.0f;
      __sincosf(ang, &s, &c);
      const float x0 = s_vec[pair], x1 = s_vec[pair + half_rot];
      out_v = (d < half_rot) ? (x0 * c - x1 * s) : (x1 * c + x0 * s);
    }
    k_dst[d] = f2b(out_v);
  }
}

// 12a. FullAttn Split-K + 32-Query-Shared-KV Paged Causal GQA Phase 1:
//      1 CTA per (kvh, split) with 256 threads (8 warps = rows 0..7), cooperatively loading
//      8 KV tokens (256 uint4s = 1 uint4/thread!) ONCE from DRAM into shared memory and reusing
//      them across ALL 8 rows x 4 Q-heads = 32 queries (32x less KV DRAM traffic + 16x Split-K!).
//      100% CUDA Graph capture-safe via dynamic *pos_start_dev and fixed kAtdAttnSplits = 16!
__global__ void fullattn_paged_gqa_splitk_phase1_kernel(
    const __nv_bfloat16* __restrict__ q, const std::byte* __restrict__ kv_pool_base,
    size_t page_bytes, size_t v_off_bytes, const uint32_t* __restrict__ block_table,
    int tokens_per_page, float* __restrict__ split_o, float* __restrict__ split_ml,
    const int* __restrict__ pos_start_dev, int nq, int nkv, int head_dim) {
  constexpr int kTile = 8;
  __shared__ uint4 s_k[kTile][32];
  __shared__ uint4 s_v[kTile][32];

  const int kvh = blockIdx.x;
  const int split = blockIdx.y;
  const int tid = threadIdx.x;
  const int row = tid >> 5;   // 0..7
  const int lane = tid & 31;  // 0..31 (each lane owns 8 dims of head_dim=256)
  const int gqa = nq / nkv;   // 4

  const int pos_start = *pos_start_dev;
  const int total_toks = pos_start + 8;
  const int raw_chunk = (total_toks + kAtdAttnSplits - 1) / kAtdAttnSplits;
  const int chunk = ((raw_chunk + 7) & ~7);  // round up to 8-token tile
  const int t_begin = split * chunk;
  const int t_end = min(total_toks, t_begin + chunk);
  const int my_max_pos = pos_start + row;

  const size_t ml_base = ((static_cast<size_t>(split) * 8u + row) * nq + kvh * gqa) * 2u;
  const size_t o_base = ((static_cast<size_t>(split) * 8u + row) * nq + kvh * gqa) * head_dim;

  if (t_begin >= t_end || t_begin > my_max_pos) {
    if (lane == 0) {
      for (int g = 0; g < gqa; ++g) {
        split_ml[ml_base + g * 2 + 0] = -1e30f;
        split_ml[ml_base + g * 2 + 1] = 0.0f;
      }
    }
    return;
  }

  // Load this warp's 4 Q heads (for this `row` and `kvh`) into registers ONCE.
  float qf[4][8];
#pragma unroll
  for (int g = 0; g < 4; ++g) {
    if (g < gqa) {
      const int qh = kvh * gqa + g;
      const size_t q_off = (static_cast<size_t>(row) * nq + qh) * head_dim + lane * 8;
      const uint4 qv4 = __ldg(reinterpret_cast<const uint4*>(q + q_off));
      const auto* qb = reinterpret_cast<const __nv_bfloat162*>(&qv4);
#pragma unroll
      for (int i = 0; i < 4; ++i) {
        const float2 f = __bfloat1622float2(qb[i]);
        qf[g][2 * i] = f.x;
        qf[g][2 * i + 1] = f.y;
      }
    }
  }

  float m_max[4] = {-1e30f, -1e30f, -1e30f, -1e30f};
  float l_sum[4] = {0.0f, 0.0f, 0.0f, 0.0f};
  float acc[4][8];
#pragma unroll
  for (int g = 0; g < 4; ++g) {
#pragma unroll
    for (int i = 0; i < 8; ++i) acc[g][i] = 0.0f;
  }

  const int kv_elems = nkv * head_dim;
  const size_t kvh_off = static_cast<size_t>(kvh) * head_dim + lane * 8;
  const float scale = rsqrtf(static_cast<float>(head_dim));

  for (int t0 = t_begin; t0 < t_end; t0 += kTile) {
    // Cooperative 256-thread load: row (0..7) = token within tile, lane (0..31) = 8-dim uint4!
    const int tok_pos = t0 + row;
    if (tok_pos < t_end) {
      const int pi = tok_pos / tokens_per_page;
      const int slot = tok_pos - pi * tokens_per_page;
      const uint32_t phys = __ldg(&block_table[pi]);
      const std::byte* page_ptr = kv_pool_base + static_cast<size_t>(phys) * page_bytes;
      const size_t soff = static_cast<size_t>(slot) * kv_elems + kvh_off;
      s_k[row][lane] = __ldg(reinterpret_cast<const uint4*>(
          reinterpret_cast<const __nv_bfloat16*>(page_ptr) + soff));
      s_v[row][lane] = __ldg(reinterpret_cast<const uint4*>(
          reinterpret_cast<const __nv_bfloat16*>(page_ptr + v_off_bytes) + soff));
    }
    __syncthreads();

    const int tile_n = min(kTile, t_end - t0);
    for (int ti = 0; ti < tile_n; ++ti) {
      if (t0 + ti > my_max_pos) break;
      const uint4 kv4 = s_k[ti][lane];
      const uint4 vv4 = s_v[ti][lane];
      const auto* kb = reinterpret_cast<const __nv_bfloat162*>(&kv4);
      const auto* vb = reinterpret_cast<const __nv_bfloat162*>(&vv4);
      float kf[8], vf[8];
#pragma unroll
      for (int i = 0; i < 4; ++i) {
        const float2 k2 = __bfloat1622float2(kb[i]);
        const float2 v2 = __bfloat1622float2(vb[i]);
        kf[2 * i] = k2.x;
        kf[2 * i + 1] = k2.y;
        vf[2 * i] = v2.x;
        vf[2 * i + 1] = v2.y;
      }

#pragma unroll
      for (int g = 0; g < 4; ++g) {
        if (g >= gqa) break;
        float dot = 0.0f;
#pragma unroll
        for (int i = 0; i < 8; ++i) dot = fmaf(qf[g][i], kf[i], dot);
        const float score = warp_sum(dot) * scale;
        const float new_m = fmaxf(m_max[g], score);
        const float exp_old = __expf(m_max[g] - new_m);
        const float exp_cur = __expf(score - new_m);
#pragma unroll
        for (int i = 0; i < 8; ++i) acc[g][i] = fmaf(acc[g][i], exp_old, exp_cur * vf[i]);
        l_sum[g] = fmaf(l_sum[g], exp_old, exp_cur);
        m_max[g] = new_m;
      }
    }
    __syncthreads();
  }

  // Write unnormalized partial outputs + (m_max, l_sum) for Phase 2 reduction.
#pragma unroll
  for (int g = 0; g < 4; ++g) {
    if (g >= gqa) break;
    if (lane == 0) {
      split_ml[ml_base + g * 2 + 0] = m_max[g];
      split_ml[ml_base + g * 2 + 1] = l_sum[g];
    }
    float* dst = split_o + o_base + static_cast<size_t>(g) * head_dim + lane * 8;
#pragma unroll
    for (int i = 0; i < 8; ++i) dst[i] = acc[g][i];
  }
}

// 12b. FullAttn Split-K Phase 2: exact online-softmax reduction across kAtdAttnSplits + sigmoid(gate).
//      Grid: (nq, rows), Block: (32) (1 warp = 32 lanes * 8 dims = 256 head_dim).
__global__ void fullattn_paged_gqa_splitk_reduce_gated_kernel(
    const float* __restrict__ split_o, const float* __restrict__ split_ml,
    const __nv_bfloat16* __restrict__ gate, __nv_bfloat16* __restrict__ out, int nq, int head_dim) {
  const int qh = blockIdx.x;
  const int row = blockIdx.y;
  const int lane = threadIdx.x;

  float m_glob = -1e30f;
  float m_s[kAtdAttnSplits];
  float l_s[kAtdAttnSplits];
#pragma unroll
  for (int s = 0; s < kAtdAttnSplits; ++s) {
    const size_t ml_off = ((static_cast<size_t>(s) * 8u + row) * nq + qh) * 2u;
    m_s[s] = split_ml[ml_off + 0];
    l_s[s] = split_ml[ml_off + 1];
    if (l_s[s] > 0.0f) m_glob = fmaxf(m_glob, m_s[s]);
  }

  float l_glob = 0.0f;
  float acc[8] = {0, 0, 0, 0, 0, 0, 0, 0};
  for (int s = 0; s < kAtdAttnSplits; ++s) {
    if (l_s[s] <= 0.0f) continue;
    const float w = __expf(m_s[s] - m_glob);
    l_glob = fmaf(w, l_s[s], l_glob);
    const float* src =
        split_o + ((static_cast<size_t>(s) * 8u + row) * nq + qh) * head_dim + lane * 8;
#pragma unroll
    for (int i = 0; i < 8; ++i) acc[i] = fmaf(w, src[i], acc[i]);
  }

  const float inv_l = 1.0f / fmaxf(l_glob, 1e-12f);
  const size_t q_off = (static_cast<size_t>(row) * nq + qh) * head_dim;
  const uint4 gv4 = __ldg(reinterpret_cast<const uint4*>(gate + q_off + lane * 8));
  const auto* gb = reinterpret_cast<const __nv_bfloat162*>(&gv4);
  uint4 out_u{};
  auto* ob = reinterpret_cast<__nv_bfloat162*>(&out_u);
#pragma unroll
  for (int i = 0; i < 4; ++i) {
    const float2 gf = __bfloat1622float2(gb[i]);
    const float s0 = 1.0f / (1.0f + __expf(-gf.x));
    const float s1 = 1.0f / (1.0f + __expf(-gf.y));
    ob[i] = __floats2bfloat162_rn(acc[2 * i] * inv_l * s0, acc[2 * i + 1] * inv_l * s1);
  }
  reinterpret_cast<uint4*>(out + q_off + lane * 8)[0] = out_u;
}

// 13a. Single-weight-read 8-row vectorized BF16 GEMV (reads W ONCE across all 8 rows!).
__global__ void bf16_gemv_8rows_bf16_kernel(__nv_bfloat16* __restrict__ out,
                                            const __nv_bfloat16* __restrict__ x,
                                            const __nv_bfloat16* __restrict__ w,
                                            const __nv_bfloat16* __restrict__ bias, int M, int K) {
  constexpr int kWarpsPerBlock = 8;
  const int wid = threadIdx.x >> 5;
  const int lane = threadIdx.x & 31;
  const int row = blockIdx.x * kWarpsPerBlock + wid;
  if (row >= M) return;

  const int k8 = K >> 3;
  const auto* row_w = reinterpret_cast<const uint4*>(w + static_cast<size_t>(row) * K);

  float acc[8] = {0, 0, 0, 0, 0, 0, 0, 0};
  for (int i = lane; i < k8; i += 32) {
    const uint4 wv = __ldg(&row_w[i]);
    const auto* wb2 = reinterpret_cast<const __nv_bfloat162*>(&wv);
    const float2 wf0 = __bfloat1622float2(wb2[0]);
    const float2 wf1 = __bfloat1622float2(wb2[1]);
    const float2 wf2 = __bfloat1622float2(wb2[2]);
    const float2 wf3 = __bfloat1622float2(wb2[3]);

#pragma unroll
    for (int b = 0; b < 8; ++b) {
      const auto* x_vec = reinterpret_cast<const uint4*>(x + static_cast<size_t>(b) * K);
      const uint4 xv = __ldg(&x_vec[i]);
      const auto* xb2 = reinterpret_cast<const __nv_bfloat162*>(&xv);
      const float2 xf0 = __bfloat1622float2(xb2[0]);
      const float2 xf1 = __bfloat1622float2(xb2[1]);
      const float2 xf2 = __bfloat1622float2(xb2[2]);
      const float2 xf3 = __bfloat1622float2(xb2[3]);
      float s = acc[b];
      s = fmaf(wf0.x, xf0.x, s);
      s = fmaf(wf0.y, xf0.y, s);
      s = fmaf(wf1.x, xf1.x, s);
      s = fmaf(wf1.y, xf1.y, s);
      s = fmaf(wf2.x, xf2.x, s);
      s = fmaf(wf2.y, xf2.y, s);
      s = fmaf(wf3.x, xf3.x, s);
      s = fmaf(wf3.y, xf3.y, s);
      acc[b] = s;
    }
  }

  const float bval = bias ? b2f(bias[row]) : 0.0f;
#pragma unroll
  for (int b = 0; b < 8; ++b) {
    const float v = warp_sum(acc[b]);
    if (lane == 0) out[static_cast<size_t>(b) * M + row] = f2b(v + bval);
  }
}

// 13b. Fused single-weight-read 8-row BF16 SwiGLU (reads x, gw, uw ONCE across all 8 rows!).
__global__ void bf16_gemv_swiglu_8rows_bf16_kernel(__nv_bfloat16* __restrict__ out,
                                                   const __nv_bfloat16* __restrict__ x,
                                                   const __nv_bfloat16* __restrict__ gate_w,
                                                   const __nv_bfloat16* __restrict__ up_w, int M,
                                                   int K) {
  constexpr int kWarpsPerBlock = 8;
  const int wid = threadIdx.x >> 5;
  const int lane = threadIdx.x & 31;
  const int row = blockIdx.x * kWarpsPerBlock + wid;
  if (row >= M) return;

  const int k8 = K >> 3;
  const auto* gw = reinterpret_cast<const uint4*>(gate_w + static_cast<size_t>(row) * K);
  const auto* uw = reinterpret_cast<const uint4*>(up_w + static_cast<size_t>(row) * K);

  float ag[8] = {0, 0, 0, 0, 0, 0, 0, 0};
  float au[8] = {0, 0, 0, 0, 0, 0, 0, 0};

  for (int i = lane; i < k8; i += 32) {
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
    for (int b = 0; b < 8; ++b) {
      const auto* x_vec = reinterpret_cast<const uint4*>(x + static_cast<size_t>(b) * K);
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
  for (int b = 0; b < 8; ++b) {
    const float vg = warp_sum(ag[b]);
    const float vu = warp_sum(au[b]);
    if (lane == 0) {
      const float silu_g = vg / (1.0f + __expf(-vg));
      out[static_cast<size_t>(b) * M + row] = f2b(silu_g * vu);
    }
  }
}

// 13c. SM121 Blackwell Tensor Core W4A16 MMA (`mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32`):
//      Reads NVFP4 weights ONCE via L1::no_allocate streaming loads (software-pipelined),
//      exact register dequantization (E2M1 * E4M3 -> BF16x2), and executes Tensor Core MMA.
//      Requires K % 256 == 0 (true for EVERY linear projection in Realtime1-Mini-ATD!).
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
__device__ __forceinline__ uint4 atd_ldw(const void* p) {
  uint4 v;
  asm volatile("ld.global.nc.L1::no_allocate.v4.u32 {%0,%1,%2,%3}, [%4];"
               : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w)
               : "l"(p));
  return v;
}
__device__ __forceinline__ unsigned atd_ldw32(const void* p) {
  unsigned v;
  asm volatile("ld.global.nc.L1::no_allocate.u32 %0, [%1];" : "=r"(v) : "l"(p));
  return v;
}
__device__ __forceinline__ uint4 atd_lda(const void* p) {
  uint4 v;
  asm volatile("ld.global.nc.v4.u32 {%0,%1,%2,%3}, [%4];"
               : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w)
               : "l"(p));
  return v;
}
__device__ __forceinline__ void atd_bm_scales(unsigned int s4, unsigned int out[4]) {
#pragma unroll
  for (int i = 0; i < 2; i++) {
    __half2_raw h = __nv_cvt_fp8x2_to_halfraw2(
        (__nv_fp8x2_storage_t)((s4 >> (16 * i)) & 0xFFFF), __NV_E4M3);
    const float2 v = __half22float2(__half2(h));
    const __nv_bfloat162 lo = __floats2bfloat162_rn(v.x * 0x1p118f, v.x * 0x1p118f);
    const __nv_bfloat162 hi = __floats2bfloat162_rn(v.y * 0x1p118f, v.y * 0x1p118f);
    out[2 * i] = *reinterpret_cast<const unsigned int*>(&lo);
    out[2 * i + 1] = *reinterpret_cast<const unsigned int*>(&hi);
  }
}
__device__ __forceinline__ unsigned int atd_mul_bf16x2(unsigned int a, unsigned int s) {
  unsigned int d;
  asm("mul.rn.bf16x2 %0, %1, %2;" : "=r"(d) : "r"(a), "r"(s));
  return d;
}
__device__ __forceinline__ void atd_bm_dequant4(unsigned int w, const unsigned int s[4],
                                                unsigned int out[4]) {
  const unsigned int v = w << 4;
  const unsigned int z01 = __byte_perm(w, v, 0x0145);
  const unsigned int z23 = __byte_perm(w, v, 0x2367);
  const unsigned int S = 0x80008000u, M = 0x01C001C0u;
  out[0] = atd_mul_bf16x2((z01 & S) | ((z01 >> 6) & M), s[0]);
  out[1] = atd_mul_bf16x2(((z01 << 8) & S) | ((z01 << 2) & M), s[1]);
  out[2] = atd_mul_bf16x2((z23 & S) | ((z23 >> 6) & M), s[2]);
  out[3] = atd_mul_bf16x2(((z23 << 8) & S) | ((z23 << 2) & M), s[3]);
}
__device__ __forceinline__ void atd_mma_m16n8k16(float c[4], unsigned int a0, unsigned int a1,
                                                 unsigned int a2, unsigned int a3, unsigned int b0,
                                                 unsigned int b1) {
  asm volatile(
      "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
      "{%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%0,%1,%2,%3};"
      : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
      : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}
__device__ __forceinline__ unsigned atd_b0(const uint4 (&x)[8], int j) {
  return (j & 1) ? x[j >> 1].z : x[j >> 1].x;
}
__device__ __forceinline__ unsigned atd_b1(const uint4 (&x)[8], int j) {
  return (j & 1) ? x[j >> 1].w : x[j >> 1].y;
}
struct AtdSkW {
  uint4 w0[2], w1[2];
  unsigned s0, s1;
};
__device__ __forceinline__ void atd_load_w4(AtdSkW& t, const uint8_t* w0p, const uint8_t* w1p,
                                            const uint8_t* s0p, const uint8_t* s1p, bool v0,
                                            bool v1, unsigned ch, unsigned c) {
  const uint4 z = make_uint4(0u, 0u, 0u, 0u);
  const unsigned kb = ch * 256u + 64u * c;
  const unsigned off = kb >> 1;
  t.w0[0] = t.w0[1] = t.w1[0] = t.w1[1] = z;
  t.s0 = t.s1 = 0u;
  if (v0) {
    t.w0[0] = atd_ldw(w0p + off);
    t.w0[1] = atd_ldw(w0p + off + 16u);
    t.s0 = atd_ldw32(s0p + (kb >> 4));
  }
  if (v1) {
    t.w1[0] = atd_ldw(w1p + off);
    t.w1[1] = atd_ldw(w1p + off + 16u);
    t.s1 = atd_ldw32(s1p + (kb >> 4));
  }
}
template <int NT>
__device__ __forceinline__ void atd_load_a(uint4 (&x)[NT][8], const __nv_bfloat16* __restrict__ A,
                                           unsigned K, unsigned M, unsigned g, unsigned ch,
                                           unsigned c) {
  const unsigned kb = ch * 256u + 64u * c;
#pragma unroll
  for (int tt = 0; tt < NT; ++tt) {
    const unsigned row = 8u * tt + g;
    if (row < M) {
      const __nv_bfloat16* p = A + static_cast<size_t>(row) * K + kb;
#pragma unroll
      for (int i = 0; i < 8; ++i) x[tt][i] = atd_lda(p + 8 * i);
    } else {
#pragma unroll
      for (int i = 0; i < 8; ++i) x[tt][i] = make_uint4(0u, 0u, 0u, 0u);
    }
  }
}
template <int NT>
__device__ __forceinline__ void atd_mma_chunk_w4(float (&acc)[NT][4], const AtdSkW& t,
                                                 const uint4 (&x)[NT][8]) {
  unsigned sc0[4], sc1[4];
  atd_bm_scales(t.s0, sc0);
  atd_bm_scales(t.s1, sc1);
  const unsigned w0[8] = {t.w0[0].x, t.w0[0].y, t.w0[0].z, t.w0[0].w,
                          t.w0[1].x, t.w0[1].y, t.w0[1].z, t.w0[1].w};
  const unsigned w1[8] = {t.w1[0].x, t.w1[0].y, t.w1[0].z, t.w1[0].w,
                          t.w1[1].x, t.w1[1].y, t.w1[1].z, t.w1[1].w};
#pragma unroll
  for (int q = 0; q < 8; ++q) {
    const unsigned s0[4] = {sc0[q >> 1], sc0[q >> 1], sc0[q >> 1], sc0[q >> 1]};
    const unsigned s1[4] = {sc1[q >> 1], sc1[q >> 1], sc1[q >> 1], sc1[q >> 1]};
    unsigned d0[4], d1[4];
    atd_bm_dequant4(w0[q], s0, d0);
    atd_bm_dequant4(w1[q], s1, d1);
#pragma unroll
    for (int h = 0; h < 2; ++h) {
      const int j = 2 * q + h;
#pragma unroll
      for (int tt = 0; tt < NT; ++tt) {
        atd_mma_m16n8k16(acc[tt], d0[2 * h], d1[2 * h], d0[2 * h + 1], d1[2 * h + 1],
                         atd_b0(x[tt], j), atd_b1(x[tt], j));
      }
    }
  }
}
#endif

// Tensor Core W4A16 MMA for M <= 8 (rows = 1..8: backbone M=8, proj1/proj2 M=4).
// Templated over WARPS (5 for K=1280/2560, 6 for K=9216, 8 for K=4096) for 100% warp balance!
template <unsigned WARPS>
__global__ void __launch_bounds__(WARPS * 32, 1) atd_skinny_w4a16_t1_kernel(
    __nv_bfloat16* __restrict__ C, const __nv_bfloat16* __restrict__ A,
    const std::uint8_t* __restrict__ W, const std::uint8_t* __restrict__ S, float fscale,
    const __nv_bfloat16* __restrict__ bias, unsigned M, unsigned N, unsigned K) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
  __shared__ float s_red[WARPS][4][32];
  __shared__ __align__(16) __nv_bfloat16 s_out[8][16];
  const unsigned warp = threadIdx.x >> 5;
  const unsigned lane = threadIdx.x & 31u;
  const unsigned g = lane >> 2;
  const unsigned c = lane & 3u;
  const unsigned chunks = K >> 8;
  const unsigned r0_base = blockIdx.x * 16u;
  const unsigned r0 = r0_base + g;
  const unsigned r1 = r0 + 8u;
  const bool v0 = (r0 < N);
  const bool v1 = (r1 < N);
  const size_t row_wb = static_cast<size_t>(K >> 1);
  const size_t row_sb = static_cast<size_t>(K >> 4);
  const uint8_t* w0p = W + (v0 ? static_cast<size_t>(r0) : 0u) * row_wb;
  const uint8_t* w1p = W + (v1 ? static_cast<size_t>(r1) : 0u) * row_wb;
  const uint8_t* s0p = S + (v0 ? static_cast<size_t>(r0) : 0u) * row_sb;
  const uint8_t* s1p = S + (v1 ? static_cast<size_t>(r1) : 0u) * row_sb;

  float acc[1][4] = {{0.0f, 0.0f, 0.0f, 0.0f}};
  AtdSkW cur, nxt;
  uint4 xc[1][8];
  if (warp < chunks) atd_load_w4(cur, w0p, w1p, s0p, s1p, v0, v1, warp, c);
  nxt = cur;
  for (unsigned ch = warp; ch < chunks; ch += WARPS) {
    if (ch + WARPS < chunks) atd_load_w4(nxt, w0p, w1p, s0p, s1p, v0, v1, ch + WARPS, c);
    atd_load_a<1>(xc, A, K, M, g, ch, c);
    atd_mma_chunk_w4<1>(acc, cur, xc);
    cur = nxt;
  }
#pragma unroll
  for (int i = 0; i < 4; ++i) s_red[warp][i][lane] = acc[0][i];
  __syncthreads();
  if (warp != 0u) return;

  const float b0 = (bias && v0) ? b2f(bias[r0]) : 0.0f;
  const float b1 = (bias && v1) ? b2f(bias[r1]) : 0.0f;
  __nv_bfloat16 bv[4];
#pragma unroll
  for (int i = 0; i < 4; ++i) {
    float v = 0.0f;
#pragma unroll
    for (unsigned ww = 0; ww < WARPS; ++ww) v += s_red[ww][i][lane];
    bv[i] = f2b(fmaf(v, fscale, (i < 2) ? b0 : b1));
  }
  __syncwarp();
  s_out[2u * c][g] = bv[0];
  s_out[2u * c + 1u][g] = bv[1];
  s_out[2u * c][g + 8u] = bv[2];
  s_out[2u * c + 1u][g + 8u] = bv[3];
  __syncwarp();
  const unsigned col = lane & 15u;
  const unsigned row_hi = lane >> 4;
  if (r0_base + col < N) {
#pragma unroll
    for (unsigned rm = 0; rm < 8u; rm += 2u) {
      const unsigned m = rm + row_hi;
      if (m < M) C[static_cast<size_t>(m) * N + r0_base + col] = s_out[m][col];
    }
  }
#else
  (void)C; (void)A; (void)W; (void)S; (void)fscale; (void)bias; (void)M; (void)N; (void)K;
#endif
}

// Tensor Core W4A16 Wide 2-Output-Tile MMA for M <= 48 (audio encoder M = 39 in ONE weight pass!).
// Templated over WARPS (5 for K=1280/5120/7680 -> 0 idle warps!).
template <int NT, unsigned WARPS>
__global__ void __launch_bounds__(WARPS * 32, 1) atd_skinny_w4a16_wide_o2_kernel(
    __nv_bfloat16* __restrict__ C, const __nv_bfloat16* __restrict__ A,
    const std::uint8_t* __restrict__ W, const std::uint8_t* __restrict__ S, float fscale,
    const __nv_bfloat16* __restrict__ bias, unsigned M, unsigned N, unsigned K) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
  static_assert(NT % 2 == 0, "NT must be even");
  __shared__ float s_red[WARPS][8][32];
  const unsigned warp = threadIdx.x >> 5;
  const unsigned lane = threadIdx.x & 31u;
  const unsigned g = lane >> 2;
  const unsigned c = lane & 3u;
  const unsigned chunks = K >> 8;
  const size_t row_wb = static_cast<size_t>(K >> 1);
  const size_t row_sb = static_cast<size_t>(K >> 4);

  unsigned r0[2];
  bool v0[2], v1[2];
  const uint8_t *w0p[2], *w1p[2], *s0p[2], *s1p[2];
#pragma unroll
  for (int o = 0; o < 2; ++o) {
    r0[o] = (2u * blockIdx.x + o) * 16u + g;
    const unsigned r1 = r0[o] + 8u;
    v0[o] = (r0[o] < N);
    v1[o] = (r1 < N);
    w0p[o] = W + (v0[o] ? static_cast<size_t>(r0[o]) : 0u) * row_wb;
    w1p[o] = W + (v1[o] ? static_cast<size_t>(r1) : 0u) * row_wb;
    s0p[o] = S + (v0[o] ? static_cast<size_t>(r0[o]) : 0u) * row_sb;
    s1p[o] = S + (v1[o] ? static_cast<size_t>(r1) : 0u) * row_sb;
  }

  float acc[2][NT][4];
#pragma unroll
  for (int o = 0; o < 2; ++o)
#pragma unroll
    for (int tt = 0; tt < NT; ++tt) acc[o][tt][0] = acc[o][tt][1] = acc[o][tt][2] = acc[o][tt][3] = 0.0f;

  AtdSkW cur[2], nxt[2];
  if (warp < chunks) {
    atd_load_w4(cur[0], w0p[0], w1p[0], s0p[0], s1p[0], v0[0], v1[0], warp, c);
    atd_load_w4(cur[1], w0p[1], w1p[1], s0p[1], s1p[1], v0[1], v1[1], warp, c);
  }
  nxt[0] = cur[0];
  nxt[1] = cur[1];

  for (unsigned ch = warp; ch < chunks; ch += WARPS) {
    if (ch + WARPS < chunks) {
      atd_load_w4(nxt[0], w0p[0], w1p[0], s0p[0], s1p[0], v0[0], v1[0], ch + WARPS, c);
      atd_load_w4(nxt[1], w0p[1], w1p[1], s0p[1], s1p[1], v0[1], v1[1], ch + WARPS, c);
    }
    unsigned sc[2][2][4];
#pragma unroll
    for (int o = 0; o < 2; ++o) {
      atd_bm_scales(cur[o].s0, sc[o][0]);
      atd_bm_scales(cur[o].s1, sc[o][1]);
    }
#pragma unroll
    for (int tp = 0; tp < NT; tp += 2) {
      if (8u * tp >= M) break;
      uint4 x[2][8];
      atd_load_a<2>(x, A + static_cast<size_t>(8u * tp) * K, K, M - 8u * tp, g, ch, c);
#pragma unroll
      for (int q = 0; q < 8; ++q) {
#pragma unroll
        for (int o = 0; o < 2; ++o) {
          const unsigned wq0 = (q < 4) ? reinterpret_cast<const unsigned*>(&cur[o].w0[0])[q]
                                       : reinterpret_cast<const unsigned*>(&cur[o].w0[1])[q - 4];
          const unsigned wq1 = (q < 4) ? reinterpret_cast<const unsigned*>(&cur[o].w1[0])[q]
                                       : reinterpret_cast<const unsigned*>(&cur[o].w1[1])[q - 4];
          const unsigned s0a[4] = {sc[o][0][q >> 1], sc[o][0][q >> 1], sc[o][0][q >> 1], sc[o][0][q >> 1]};
          const unsigned s1a[4] = {sc[o][1][q >> 1], sc[o][1][q >> 1], sc[o][1][q >> 1], sc[o][1][q >> 1]};
          unsigned d0[4], d1[4];
          atd_bm_dequant4(wq0, s0a, d0);
          atd_bm_dequant4(wq1, s1a, d1);
#pragma unroll
          for (int h = 0; h < 2; ++h) {
            const int j = 2 * q + h;
#pragma unroll
            for (int tt = 0; tt < 2; ++tt) {
              atd_mma_m16n8k16(acc[o][tp + tt], d0[2 * h], d1[2 * h], d0[2 * h + 1], d1[2 * h + 1],
                               atd_b0(x[tt], j), atd_b1(x[tt], j));
            }
          }
        }
      }
    }
    cur[0] = nxt[0];
    cur[1] = nxt[1];
  }

#pragma unroll
  for (int o = 0; o < 2; ++o) {
    const float b0 = (bias && v0[o]) ? b2f(bias[r0[o]]) : 0.0f;
    const float b1 = (bias && v1[o]) ? b2f(bias[r0[o] + 8u]) : 0.0f;
#pragma unroll
    for (int tp = 0; tp < NT; tp += 2) {
      if (8u * tp >= M) break;
#pragma unroll
      for (int tt = 0; tt < 2; ++tt)
#pragma unroll
        for (int i = 0; i < 4; ++i) s_red[warp][4 * tt + i][lane] = acc[o][tp + tt][i];
      __syncthreads();
      if (warp == 0u) {
#pragma unroll
        for (int tt = 0; tt < 2; ++tt)
#pragma unroll
          for (int i = 0; i < 4; ++i) {
            const unsigned n = (i < 2) ? r0[o] : (r0[o] + 8u);
            const unsigned m = 8u * (tp + tt) + 2u * c + (i & 1u);
            float v = 0.0f;
#pragma unroll
            for (unsigned ww = 0; ww < WARPS; ++ww) v += s_red[ww][4 * tt + i][lane];
            if (n < N && m < M) {
              C[static_cast<size_t>(m) * N + n] = f2b(fmaf(v, fscale, (i < 2) ? b0 : b1));
            }
          }
      }
      __syncthreads();
    }
  }
#else
  (void)C; (void)A; (void)W; (void)S; (void)fscale; (void)bias; (void)M; (void)N; (void)K;
#endif
}

// Tensor Core Fused 8-Row W4A16 SwiGLU (`out[8, N] = silu(A*Wg^T) * (A*Wu^T)`):
// Templated over WARPS (5 for K=2560 -> 0 idle warps!).
template <unsigned WARPS>
__global__ void __launch_bounds__(WARPS * 32, 1) atd_skinny_w4a16_swiglu_t1_kernel(
    __nv_bfloat16* __restrict__ C, const __nv_bfloat16* __restrict__ A,
    const std::uint8_t* __restrict__ Wg, const std::uint8_t* __restrict__ Sg, float fscale_g,
    const std::uint8_t* __restrict__ Wu, const std::uint8_t* __restrict__ Su, float fscale_u,
    unsigned N, unsigned K) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
  __shared__ float s_red[WARPS][8][32];
  __shared__ __align__(16) __nv_bfloat16 s_out[8][16];
  const unsigned warp = threadIdx.x >> 5;
  const unsigned lane = threadIdx.x & 31u;
  const unsigned g = lane >> 2;
  const unsigned c = lane & 3u;
  const unsigned chunks = K >> 8;
  const unsigned r0_base = blockIdx.x * 16u;
  const unsigned r0 = r0_base + g;
  const unsigned r1 = r0 + 8u;
  const bool v0 = (r0 < N);
  const bool v1 = (r1 < N);
  const size_t row_wb = static_cast<size_t>(K >> 1);
  const size_t row_sb = static_cast<size_t>(K >> 4);
  const size_t o0_w = (v0 ? static_cast<size_t>(r0) : 0u) * row_wb;
  const size_t o1_w = (v1 ? static_cast<size_t>(r1) : 0u) * row_wb;
  const size_t o0_s = (v0 ? static_cast<size_t>(r0) : 0u) * row_sb;
  const size_t o1_s = (v1 ? static_cast<size_t>(r1) : 0u) * row_sb;

  float ag[1][4] = {{0.0f, 0.0f, 0.0f, 0.0f}};
  float au[1][4] = {{0.0f, 0.0f, 0.0f, 0.0f}};
  AtdSkW cg, ng, cu, nu;
  uint4 xc[1][8];
  if (warp < chunks) {
    atd_load_w4(cg, Wg + o0_w, Wg + o1_w, Sg + o0_s, Sg + o1_s, v0, v1, warp, c);
    atd_load_w4(cu, Wu + o0_w, Wu + o1_w, Su + o0_s, Su + o1_s, v0, v1, warp, c);
  }
  ng = cg;
  nu = cu;
  for (unsigned ch = warp; ch < chunks; ch += WARPS) {
    if (ch + WARPS < chunks) {
      atd_load_w4(ng, Wg + o0_w, Wg + o1_w, Sg + o0_s, Sg + o1_s, v0, v1, ch + WARPS, c);
      atd_load_w4(nu, Wu + o0_w, Wu + o1_w, Su + o0_s, Su + o1_s, v0, v1, ch + WARPS, c);
    }
    atd_load_a<1>(xc, A, K, 8u, g, ch, c);
    atd_mma_chunk_w4<1>(ag, cg, xc);
    atd_mma_chunk_w4<1>(au, cu, xc);
    cg = ng;
    cu = nu;
  }
#pragma unroll
  for (int i = 0; i < 4; ++i) {
    s_red[warp][i][lane] = ag[0][i];
    s_red[warp][4 + i][lane] = au[0][i];
  }
  __syncthreads();
  if (warp != 0u) return;

  __nv_bfloat16 bv[4];
#pragma unroll
  for (int i = 0; i < 4; ++i) {
    float sg = 0.0f, su = 0.0f;
#pragma unroll
    for (unsigned ww = 0; ww < WARPS; ++ww) {
      sg += s_red[ww][i][lane];
      su += s_red[ww][4 + i][lane];
    }
    const float vg = sg * fscale_g;
    const float vu = su * fscale_u;
    bv[i] = f2b((vg / (1.0f + __expf(-vg))) * vu);
  }
  __syncwarp();
  s_out[2u * c][g] = bv[0];
  s_out[2u * c + 1u][g] = bv[1];
  s_out[2u * c][g + 8u] = bv[2];
  s_out[2u * c + 1u][g + 8u] = bv[3];
  __syncwarp();
  const unsigned col = lane & 15u;
  const unsigned row_hi = lane >> 4;
  if (r0_base + col < N) {
#pragma unroll
    for (unsigned rm = 0; rm < 8u; rm += 2u) {
      const unsigned m = rm + row_hi;
      C[static_cast<size_t>(m) * N + r0_base + col] = s_out[m][col];
    }
  }
#else
  (void)C; (void)A; (void)Wg; (void)Sg; (void)fscale_g; (void)Wu; (void)Su; (void)fscale_u; (void)N; (void)K;
#endif
}

// 13c-fallback. Single-weight-read B-row SM121 NVFP4 GEMV (used only when K % 256 != 0).
template <int B>
__global__ void nvfp4_gemv_batch_atd_kernel(__nv_bfloat16* __restrict__ out,
                                            const __nv_bfloat16* __restrict__ x,
                                            const std::uint8_t* __restrict__ w_packed,
                                            const std::uint8_t* __restrict__ w_scales,
                                            float tensor_scale,
                                            const __nv_bfloat16* __restrict__ bias, int M, int K) {
  constexpr int kWarpsPerBlock = 8;
  const int wid = threadIdx.x >> 5;
  const int lane = threadIdx.x & 31;
  const int row = blockIdx.x * kWarpsPerBlock + wid;
  if (row >= M) return;

  const int num_blocks_k = K >> 4;
  const auto* row_w =
      reinterpret_cast<const uint2*>(w_packed + static_cast<size_t>(row) * (K >> 1));
  const auto* row_s = w_scales + static_cast<size_t>(row) * num_blocks_k;

  float acc[B];
#pragma unroll
  for (int b = 0; b < B; ++b) acc[b] = 0.0f;

  for (int blk = lane; blk < num_blocks_k; blk += 32) {
    const uint2 packed = __ldg(&row_w[blk]);
    const float scale = static_cast<float>(*reinterpret_cast<const __nv_fp8_e4m3*>(row_s + blk));
    float2 w0, w1, w2, w3, w4, w5, w6, w7;
    unpack_e2m1x16_f32(packed, w0, w1, w2, w3, w4, w5, w6, w7);

#pragma unroll
    for (int b = 0; b < B; ++b) {
      const auto* x_vec = reinterpret_cast<const uint4*>(x + static_cast<size_t>(b) * K);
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

  const float bval = bias ? b2f(bias[row]) : 0.0f;
#pragma unroll
  for (int b = 0; b < B; ++b) {
    const float v = warp_sum(acc[b]);
    if (lane == 0) out[static_cast<size_t>(b) * M + row] = f2b(v * tensor_scale + bval);
  }
}

// 13d. Fused single-weight-read 8-row SM121 NVFP4 SwiGLU (reads x, gw, uw ONCE across all 8 rows!).
__global__ void nvfp4_gemv_swiglu_8rows_kernel(__nv_bfloat16* __restrict__ out,
                                               const __nv_bfloat16* __restrict__ x,
                                               const std::uint8_t* __restrict__ gw,
                                               const std::uint8_t* __restrict__ gs, float gs2,
                                               const std::uint8_t* __restrict__ uw,
                                               const std::uint8_t* __restrict__ us, float us2,
                                               int M, int K) {
  constexpr int kWarpsPerBlock = 8;
  const int wid = threadIdx.x >> 5;
  const int lane = threadIdx.x & 31;
  const int row = blockIdx.x * kWarpsPerBlock + wid;
  if (row >= M) return;

  const int num_blocks_k = K >> 4;
  const size_t half_k = static_cast<size_t>(K >> 1);
  const auto* row_gw = reinterpret_cast<const uint2*>(gw + static_cast<size_t>(row) * half_k);
  const auto* row_gs = gs + static_cast<size_t>(row) * num_blocks_k;
  const auto* row_uw = reinterpret_cast<const uint2*>(uw + static_cast<size_t>(row) * half_k);
  const auto* row_us = us + static_cast<size_t>(row) * num_blocks_k;

  float ag[8] = {0, 0, 0, 0, 0, 0, 0, 0};
  float au[8] = {0, 0, 0, 0, 0, 0, 0, 0};

  for (int blk = lane; blk < num_blocks_k; blk += 32) {
    const uint2 pg = __ldg(&row_gw[blk]);
    const uint2 pu = __ldg(&row_uw[blk]);
    const float scg = static_cast<float>(*reinterpret_cast<const __nv_fp8_e4m3*>(row_gs + blk));
    const float scu = static_cast<float>(*reinterpret_cast<const __nv_fp8_e4m3*>(row_us + blk));

    float2 g0, g1, g2, g3, g4, g5, g6, g7;
    float2 u0, u1, u2, u3, u4, u5, u6, u7;
    unpack_e2m1x16_f32(pg, g0, g1, g2, g3, g4, g5, g6, g7);
    unpack_e2m1x16_f32(pu, u0, u1, u2, u3, u4, u5, u6, u7);

#pragma unroll
    for (int b = 0; b < 8; ++b) {
      const auto* x_vec = reinterpret_cast<const uint4*>(x + static_cast<size_t>(b) * K);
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

      float dg = fmaf(g0.x, a0.x, 0.0f);
      dg = fmaf(g0.y, a0.y, dg);
      dg = fmaf(g1.x, a1.x, dg);
      dg = fmaf(g1.y, a1.y, dg);
      dg = fmaf(g2.x, a2.x, dg);
      dg = fmaf(g2.y, a2.y, dg);
      dg = fmaf(g3.x, a3.x, dg);
      dg = fmaf(g3.y, a3.y, dg);
      dg = fmaf(g4.x, a4.x, dg);
      dg = fmaf(g4.y, a4.y, dg);
      dg = fmaf(g5.x, a5.x, dg);
      dg = fmaf(g5.y, a5.y, dg);
      dg = fmaf(g6.x, a6.x, dg);
      dg = fmaf(g6.y, a6.y, dg);
      dg = fmaf(g7.x, a7.x, dg);
      dg = fmaf(g7.y, a7.y, dg);
      ag[b] = fmaf(dg, scg, ag[b]);

      float du = fmaf(u0.x, a0.x, 0.0f);
      du = fmaf(u0.y, a0.y, du);
      du = fmaf(u1.x, a1.x, du);
      du = fmaf(u1.y, a1.y, du);
      du = fmaf(u2.x, a2.x, du);
      du = fmaf(u2.y, a2.y, du);
      du = fmaf(u3.x, a3.x, du);
      du = fmaf(u3.y, a3.y, du);
      du = fmaf(u4.x, a4.x, du);
      du = fmaf(u4.y, a4.y, du);
      du = fmaf(u5.x, a5.x, du);
      du = fmaf(u5.y, a5.y, du);
      du = fmaf(u6.x, a6.x, du);
      du = fmaf(u6.y, a6.y, du);
      du = fmaf(u7.x, a7.x, du);
      du = fmaf(u7.y, a7.y, du);
      au[b] = fmaf(du, scu, au[b]);
    }
  }

#pragma unroll
  for (int b = 0; b < 8; ++b) {
    const float vg = warp_sum(ag[b]) * gs2;
    const float vu = warp_sum(au[b]) * us2;
    if (lane == 0) {
      const float silu_g = vg / (1.0f + __expf(-vg));
      out[static_cast<size_t>(b) * M + row] = f2b(silu_g * vu);
    }
  }
}

// 14. Vectorized 8-way turn logits dot product in FP32.
__global__ void turn_logits_f32_kernel(const __nv_bfloat16* __restrict__ h_last,
                                       const __nv_bfloat16* __restrict__ turn_head,
                                       float* __restrict__ logits_out, int hidden) {
  __shared__ float smem[32];
  const int c = blockIdx.x;
  const int tid = threadIdx.x;
  const __nv_bfloat16* w = turn_head + static_cast<size_t>(c) * hidden;
  float acc = 0.0f;
  if ((hidden & 7) == 0) {
    const int h8 = hidden >> 3;
    const auto* hv = reinterpret_cast<const uint4*>(h_last);
    const auto* wv = reinterpret_cast<const uint4*>(w);
    for (int i = tid; i < h8; i += blockDim.x) {
      const uint4 hu = __ldg(&hv[i]);
      const uint4 wu = __ldg(&wv[i]);
      const auto* hp = reinterpret_cast<const __nv_bfloat162*>(&hu);
      const auto* wp = reinterpret_cast<const __nv_bfloat162*>(&wu);
#pragma unroll
      for (int j = 0; j < 4; ++j) {
        const float2 hf = __bfloat1622float2(hp[j]);
        const float2 wf = __bfloat1622float2(wp[j]);
        acc = fmaf(hf.x, wf.x, acc);
        acc = fmaf(hf.y, wf.y, acc);
      }
    }
  } else {
    for (int k = tid; k < hidden; k += blockDim.x) {
      acc = fmaf(b2f(h_last[k]), b2f(w[k]), acc);
    }
  }
  const float sum = block_sum(acc, smem);
  if (tid == 0) logits_out[c] = sum;
}

}  // namespace

void set_atd_cublas_workspace(void* ws, std::size_t bytes) {
  g_atd_cublas_ws = ws;
  g_atd_cublas_ws_bytes = bytes;
  g_atd_cublas_ws_bound = false;
  if (g_atd_cublas != nullptr && ws != nullptr && bytes > 0) {
    cublasSetWorkspace(g_atd_cublas, ws, bytes);
    g_atd_cublas_ws_bound = true;
  }
}

void clear_atd_cublas_workspace(void* ws) noexcept {
  if (g_atd_cublas_ws == ws) {
    g_atd_cublas_ws = nullptr;
    g_atd_cublas_ws_bytes = 0;
    g_atd_cublas_ws_bound = false;
    if (g_atd_cublas != nullptr) {
      cublasSetWorkspace(g_atd_cublas, nullptr, 0);
    }
  }
}

void launch_atd_stft_mel_pack_bf16(const float* pcm_5360, const float* hann_win_400,
                                   const float* cos_201x400, const float* sin_201x400,
                                   const float* fb_128x201, const int* fb_lo_128,
                                   const int* fb_hi_128, float* mel_ring_300x128,
                                   const int* mel_meta_dev, float floor_val, float norm_offset,
                                   float inv_norm_scale, void* mel_bf16_out, cudaStream_t stream) {
  atd_stft_logmel_32f_kernel<<<32, 256, 0, stream>>>(pcm_5360, hann_win_400, cos_201x400,
                                                     sin_201x400, fb_128x201, fb_lo_128, fb_hi_128,
                                                     mel_ring_300x128, mel_meta_dev);
  constexpr int kTotal = 3 * 128 * 100;
  atd_pack_mel_ring_bf16_kernel<<<(kTotal + 255) / 256, 256, 0, stream>>>(
      mel_ring_300x128, mel_meta_dev, floor_val, norm_offset, inv_norm_scale,
      static_cast<__nv_bfloat16*>(mel_bf16_out));
}

void launch_pad_conv1_w_k9_to_k16_bf16(const void* w_k9, void* w_k16, int C_out,
                                       cudaStream_t stream) {
  const int total = C_out * 16;
  const int blocks = (total + 255) / 256;
  pad_conv1_w_k9_to_k16_kernel<<<blocks, 256, 0, stream>>>(
      static_cast<const __nv_bfloat16*>(w_k9), static_cast<__nv_bfloat16*>(w_k16), C_out);
}

void launch_transpose_conv_w_oihw_to_ohwi_bf16(const void* w_oihw, void* w_ohwi, int C_out,
                                               int C_in, cudaStream_t stream) {
  const size_t total = static_cast<size_t>(C_out) * static_cast<size_t>(C_in) * 9u;
  const int blocks = static_cast<int>((total + 255u) / 256u);
  transpose_conv_w_oihw_to_ohwi_kernel<<<blocks, 256, 0, stream>>>(
      static_cast<const __nv_bfloat16*>(w_oihw), static_cast<__nv_bfloat16*>(w_ohwi), C_out, C_in);
}

void launch_im2col_nhwc_s2_bf16(const void* x_nhwc, void* col_bf16, int B, int H_in, int W_in,
                                int C_in, cudaStream_t stream) {
  const int H_out = (H_in + 1) / 2;
  const int W_out = (W_in + 1) / 2;
  const int total_rows = B * H_out * W_out;
  if (C_in == 1) {
    const size_t total = static_cast<size_t>(total_rows) * 16u;
    const int blocks = static_cast<int>((total + 255u) / 256u);
    im2col_nhwc_s2_c1_pad16_kernel<<<blocks, 256, 0, stream>>>(
        static_cast<const __nv_bfloat16*>(x_nhwc), static_cast<__nv_bfloat16*>(col_bf16), B, H_in,
        W_in, H_out, W_out);
  } else {
    dim3 grid(static_cast<unsigned>(total_rows), 9u, 1u);
    im2col_nhwc_s2_vec8_kernel<<<grid, 128, 0, stream>>>(
        static_cast<const __nv_bfloat16*>(x_nhwc), static_cast<__nv_bfloat16*>(col_bf16), H_in,
        W_in, C_in, H_out, W_out);
  }
}

void launch_add_bias_gelu_rows_bf16(void* y_bf16, const void* bias_bf16, int rows, int M,
                                    cudaStream_t stream) {
  const size_t total = static_cast<size_t>(rows) * static_cast<size_t>(M);
  const int blocks = static_cast<int>((total + 255u) / 256u);
  add_bias_gelu_rows_bf16_kernel<<<blocks, 256, 0, stream>>>(
      static_cast<__nv_bfloat16*>(y_bf16), static_cast<const __nv_bfloat16*>(bias_bf16), rows, M);
}

void launch_add_bias_residual_rows_bf16(void* dst_res_bf16, const void* x_bf16,
                                        const void* bias_bf16, int rows, int M,
                                        cudaStream_t stream) {
  const size_t total = static_cast<size_t>(rows) * static_cast<size_t>(M);
  const int blocks = static_cast<int>((total + 255u) / 256u);
  add_bias_residual_rows_bf16_kernel<<<blocks, 256, 0, stream>>>(
      static_cast<__nv_bfloat16*>(dst_res_bf16), static_cast<const __nv_bfloat16*>(x_bf16),
      static_cast<const __nv_bfloat16*>(bias_bf16), rows, M);
}

void launch_permute_nhwc_to_bt_cf_bf16(const void* x_nhwc, void* out, int B, int F, int T, int C,
                                       cudaStream_t stream) {
  const size_t total = static_cast<size_t>(B) * F * T * C;
  const int blocks = static_cast<int>((total + 255u) / 256u);
  permute_nhwc_to_bt_cf_kernel<<<blocks, 256, 0, stream>>>(
      static_cast<const __nv_bfloat16*>(x_nhwc), static_cast<__nv_bfloat16*>(out), B, F, T, C);
}

void launch_layernorm_bf16(const void* x, const void* w, const void* b, void* out, int rows,
                           int hidden, float eps, cudaStream_t stream) {
  layernorm_bf16_kernel<<<rows, 256, 0, stream>>>(
      static_cast<const __nv_bfloat16*>(x), static_cast<const __nv_bfloat16*>(w),
      static_cast<const __nv_bfloat16*>(b), static_cast<__nv_bfloat16*>(out), hidden, eps);
}

void launch_gelu_inplace_bf16(void* x, int n, cudaStream_t stream) {
  const int blocks = (n + 255) / 256;
  gelu_inplace_bf16_kernel<<<blocks, 256, 0, stream>>>(static_cast<__nv_bfloat16*>(x), n);
}

void launch_audio_rope_mha_bf16(const void* q_in, const void* k_in, const void* v_in,
                                const float* rope_cos, const float* rope_sin, void* out,
                                int seq_len, int num_heads, int head_dim, int win_left,
                                int win_right, cudaStream_t stream) {
  if (head_dim == 64) {
    dim3 grid(static_cast<unsigned>(seq_len), static_cast<unsigned>((num_heads + 3) / 4), 1u);
    audio_rope_mha_hd64_bf16_kernel<<<grid, 128, 0, stream>>>(
        static_cast<const __nv_bfloat16*>(q_in), static_cast<const __nv_bfloat16*>(k_in),
        static_cast<const __nv_bfloat16*>(v_in), rope_cos, rope_sin,
        static_cast<__nv_bfloat16*>(out), seq_len, num_heads, win_left, win_right);
  } else {
    dim3 grid(static_cast<unsigned>(seq_len), static_cast<unsigned>(num_heads), 1u);
    audio_rope_mha_generic_bf16_kernel<<<grid, head_dim, 0, stream>>>(
        static_cast<const __nv_bfloat16*>(q_in), static_cast<const __nv_bfloat16*>(k_in),
        static_cast<const __nv_bfloat16*>(v_in), rope_cos, rope_sin,
        static_cast<__nv_bfloat16*>(out), seq_len, num_heads, head_dim, win_left, win_right);
  }
}

void launch_assemble_chunk_embeds_bf16(const std::int32_t* token_rows, const void* embed_special,
                                       const void* audio_emb, void* out, int hidden,
                                       cudaStream_t stream) {
  assemble_chunk_embeds_kernel<<<8, 256, 0, stream>>>(
      token_rows, static_cast<const __nv_bfloat16*>(embed_special),
      static_cast<const __nv_bfloat16*>(audio_emb), static_cast<__nv_bfloat16*>(out), hidden);
}

void launch_zero_rmsnorm_bf16(const void* x, const void* res_in, const void* weight, void* norm_out,
                              void* res_out, int rows, int hidden, float eps, cudaStream_t stream) {
  zero_rmsnorm_bf16_kernel<<<rows, 256, 0, stream>>>(
      static_cast<const __nv_bfloat16*>(x), static_cast<const __nv_bfloat16*>(res_in),
      static_cast<const __nv_bfloat16*>(weight), static_cast<__nv_bfloat16*>(norm_out),
      static_cast<__nv_bfloat16*>(res_out), hidden, eps);
}

void launch_gdn_conv1d_silu_l2norm_bf16(float* conv_state, const void* qkv_in, const void* conv_w,
                                        void* qkv_out, int seq_len, int num_k_heads,
                                        int num_v_heads, int head_dim, cudaStream_t stream) {
  const int total_heads = 2 * num_k_heads + num_v_heads;
  const int total_dim = total_heads * head_dim;
  gdn_conv1d_silu_l2norm_kernel<<<total_heads, head_dim, 0, stream>>>(
      conv_state, static_cast<const __nv_bfloat16*>(qkv_in),
      static_cast<const __nv_bfloat16*>(conv_w), static_cast<__nv_bfloat16*>(qkv_out), seq_len,
      total_dim, 2 * num_k_heads, head_dim);
}

void launch_gdn_ab_gate_beta_bf16(const void* x_bf16, const void* w_a_bf16, const void* w_b_bf16,
                                  const float* a_log_f32, const float* dt_bias_f32, float* gate_out,
                                  float* beta_out, int rows, int num_v_heads, int hidden,
                                  cudaStream_t stream) {
  const int blocks = (num_v_heads + 7) / 8;
  gdn_ab_gate_beta_multirow_kernel<<<blocks, 256, 0, stream>>>(
      static_cast<const __nv_bfloat16*>(x_bf16), static_cast<const __nv_bfloat16*>(w_a_bf16),
      static_cast<const __nv_bfloat16*>(w_b_bf16), a_log_f32, dt_bias_f32, gate_out, beta_out,
      rows, num_v_heads, hidden);
}

void launch_gdn_recurrence_bf16(float* h_state, const void* qkv_smooth, const float* gate_f32,
                                const float* beta_f32, void* y_out, int seq_len, int num_k_heads,
                                int num_v_heads, int head_dim, cudaStream_t stream) {
  dim3 grid(static_cast<unsigned>(num_v_heads), static_cast<unsigned>((head_dim + 3) / 4), 1u);
  gdn_recurrence_kernel<<<grid, 128, 0, stream>>>(
      h_state, static_cast<const __nv_bfloat16*>(qkv_smooth), gate_f32, beta_f32,
      static_cast<__nv_bfloat16*>(y_out), seq_len, num_k_heads, num_v_heads, head_dim);
}

void launch_gdn_gated_rmsnorm_bf16(const void* y_bf16, const void* z_bf16, const void* norm_w_bf16,
                                   void* out_bf16, int seq_len, int num_v_heads, int head_dim,
                                   float eps, cudaStream_t stream) {
  gdn_gated_rmsnorm_kernel<<<seq_len * num_v_heads, head_dim, 0, stream>>>(
      static_cast<const __nv_bfloat16*>(y_bf16), static_cast<const __nv_bfloat16*>(z_bf16),
      static_cast<const __nv_bfloat16*>(norm_w_bf16), static_cast<__nv_bfloat16*>(out_bf16),
      head_dim, eps);
}

void launch_fullattn_qkv_rope_paged_bf16(const void* q_gate_interleaved, const void* k_in,
                                         const void* v_in, const void* q_norm_w,
                                         const void* k_norm_w, const float* rope_inv_freq,
                                         void* q_out, void* gate_out, std::byte* kv_pool_base,
                                         std::size_t page_bytes, std::size_t v_offset_in_page,
                                         const std::uint32_t* block_table_dev, int tokens_per_page,
                                         int rows, const int* pos_start_dev, int num_q_heads,
                                         int num_kv_heads, int head_dim, int rotary_dim, float eps,
                                         cudaStream_t stream) {
  dim3 grid(static_cast<unsigned>(rows), static_cast<unsigned>(num_q_heads + num_kv_heads), 1u);
  fullattn_qkv_rope_paged_kernel<<<grid, head_dim, 0, stream>>>(
      static_cast<const __nv_bfloat16*>(q_gate_interleaved),
      static_cast<const __nv_bfloat16*>(k_in), static_cast<const __nv_bfloat16*>(v_in),
      static_cast<const __nv_bfloat16*>(q_norm_w), static_cast<const __nv_bfloat16*>(k_norm_w),
      rope_inv_freq, static_cast<__nv_bfloat16*>(q_out), static_cast<__nv_bfloat16*>(gate_out),
      kv_pool_base, page_bytes, v_offset_in_page, block_table_dev, tokens_per_page, pos_start_dev,
      num_q_heads, num_kv_heads, head_dim, rotary_dim, eps);
}

void launch_fullattn_paged_gqa_gated_bf16(const void* q_in, const void* gate_in,
                                          const std::byte* kv_pool_base, std::size_t page_bytes,
                                          std::size_t v_offset_in_page,
                                          const std::uint32_t* block_table_dev, int tokens_per_page,
                                          float* split_o_f32, float* split_ml_f32,
                                          void* attn_out, int rows, const int* pos_start_dev,
                                          int num_q_heads, int num_kv_heads, int head_dim,
                                          cudaStream_t stream) {
  dim3 grid1(static_cast<unsigned>(num_kv_heads), static_cast<unsigned>(kAtdAttnSplits), 1u);
  fullattn_paged_gqa_splitk_phase1_kernel<<<grid1, 256, 0, stream>>>(
      static_cast<const __nv_bfloat16*>(q_in), kv_pool_base, page_bytes, v_offset_in_page,
      block_table_dev, tokens_per_page, split_o_f32, split_ml_f32, pos_start_dev, num_q_heads,
      num_kv_heads, head_dim);
  dim3 grid2(static_cast<unsigned>(num_q_heads), static_cast<unsigned>(rows), 1u);
  fullattn_paged_gqa_splitk_reduce_gated_kernel<<<grid2, 32, 0, stream>>>(
      split_o_f32, split_ml_f32, static_cast<const __nv_bfloat16*>(gate_in),
      static_cast<__nv_bfloat16*>(attn_out), num_q_heads, head_dim);
}

void launch_bf16_linear_cublas(const void* x_bf16, const void* w_bf16, const void* bias_bf16,
                               void* y_bf16, int rows, int M, int K, cudaStream_t stream) {
  if (!ensure_atd_cublas()) return;
  cublasSetStream(g_atd_cublas, stream);
  const float alpha = 1.0f;
  const float beta = 0.0f;
  // Row-major Y[rows, M] = X[rows, K] * W[M, K]^T  <=>  Col-major Y^T[M, rows] = W * X^T
  cublasGemmEx(g_atd_cublas, CUBLAS_OP_T, CUBLAS_OP_N, M, rows, K, &alpha, w_bf16, CUDA_R_16BF, K,
               x_bf16, CUDA_R_16BF, K, &beta, y_bf16, CUDA_R_16BF, M, CUBLAS_COMPUTE_32F,
               CUBLAS_GEMM_DEFAULT_TENSOR_OP);
  if (bias_bf16) {
    const size_t total = static_cast<size_t>(rows) * static_cast<size_t>(M);
    const int blocks = static_cast<int>((total + 255u) / 256u);
    add_bias_rows_bf16_kernel<<<blocks, 256, 0, stream>>>(
        static_cast<__nv_bfloat16*>(y_bf16), static_cast<const __nv_bfloat16*>(bias_bf16), rows, M);
  }
}

void launch_bf16_gemv_8rows_bf16(void* out_bf16, const void* x_bf16, const void* w_bf16,
                                 const void* bias_bf16, int M, int K, cudaStream_t stream) {
  const int blocks = (M + 7) / 8;
  bf16_gemv_8rows_bf16_kernel<<<blocks, 256, 0, stream>>>(
      static_cast<__nv_bfloat16*>(out_bf16), static_cast<const __nv_bfloat16*>(x_bf16),
      static_cast<const __nv_bfloat16*>(w_bf16), static_cast<const __nv_bfloat16*>(bias_bf16), M,
      K);
}

void launch_bf16_gemv_swiglu_8rows_bf16(void* out_bf16, const void* x_bf16,
                                        const void* gate_w_bf16, const void* up_w_bf16, int M,
                                        int K, cudaStream_t stream) {
  const int blocks = (M + 7) / 8;
  bf16_gemv_swiglu_8rows_bf16_kernel<<<blocks, 256, 0, stream>>>(
      static_cast<__nv_bfloat16*>(out_bf16), static_cast<const __nv_bfloat16*>(x_bf16),
      static_cast<const __nv_bfloat16*>(gate_w_bf16), static_cast<const __nv_bfloat16*>(up_w_bf16),
      M, K);
}

void launch_nvfp4_gemv_atd_bf16(void* out_bf16, const void* x_bf16, const std::uint8_t* w_packed,
                                const std::uint8_t* w_scales, float tensor_scale,
                                const void* bias_bf16, int rows, int M, int K,
                                cudaStream_t stream) {
  auto* y_base = static_cast<__nv_bfloat16*>(out_bf16);
  const auto* x_base = static_cast<const __nv_bfloat16*>(x_bf16);
  const auto* b_ptr = static_cast<const __nv_bfloat16*>(bias_bf16);
  if ((K & 255) == 0) {
    const float fscale = tensor_scale * 256.0f;
    const unsigned chunks = static_cast<unsigned>(K >> 8);
    if (rows <= 8) {
      const unsigned tiles = static_cast<unsigned>((M + 15) / 16);
      if ((chunks % 5u) == 0u && (chunks % 8u) != 0u) {
        atd_skinny_w4a16_t1_kernel<5u><<<tiles, 5u * 32u, 0, stream>>>(
            y_base, x_base, w_packed, w_scales, fscale, b_ptr, static_cast<unsigned>(rows),
            static_cast<unsigned>(M), static_cast<unsigned>(K));
      } else if ((chunks % 6u) == 0u && (chunks % 8u) != 0u) {
        atd_skinny_w4a16_t1_kernel<6u><<<tiles, 6u * 32u, 0, stream>>>(
            y_base, x_base, w_packed, w_scales, fscale, b_ptr, static_cast<unsigned>(rows),
            static_cast<unsigned>(M), static_cast<unsigned>(K));
      } else {
        atd_skinny_w4a16_t1_kernel<8u><<<tiles, 8u * 32u, 0, stream>>>(
            y_base, x_base, w_packed, w_scales, fscale, b_ptr, static_cast<unsigned>(rows),
            static_cast<unsigned>(M), static_cast<unsigned>(K));
      }
      return;
    }
    if (rows <= 48) {
      const unsigned tiles = static_cast<unsigned>((M + 31) / 32);
      if ((chunks % 5u) == 0u && (chunks % 8u) != 0u) {
        atd_skinny_w4a16_wide_o2_kernel<6, 5u><<<tiles, 5u * 32u, 0, stream>>>(
            y_base, x_base, w_packed, w_scales, fscale, b_ptr, static_cast<unsigned>(rows),
            static_cast<unsigned>(M), static_cast<unsigned>(K));
      } else {
        atd_skinny_w4a16_wide_o2_kernel<6, 8u><<<tiles, 8u * 32u, 0, stream>>>(
            y_base, x_base, w_packed, w_scales, fscale, b_ptr, static_cast<unsigned>(rows),
            static_cast<unsigned>(M), static_cast<unsigned>(K));
      }
      return;
    }
  }
  const int blocks = (M + 7) / 8;
  int off = 0;
  while (off < rows) {
    const int rem = rows - off;
    if (rem >= 13 && (rem == 13 || rem == 26 || rem == 39)) {
      nvfp4_gemv_batch_atd_kernel<13><<<blocks, 256, 0, stream>>>(
          y_base + static_cast<size_t>(off) * M, x_base + static_cast<size_t>(off) * K, w_packed,
          w_scales, tensor_scale, b_ptr, M, K);
      off += 13;
    } else if (rem >= 8) {
      nvfp4_gemv_batch_atd_kernel<8><<<blocks, 256, 0, stream>>>(
          y_base + static_cast<size_t>(off) * M, x_base + static_cast<size_t>(off) * K, w_packed,
          w_scales, tensor_scale, b_ptr, M, K);
      off += 8;
    } else if (rem >= 4) {
      nvfp4_gemv_batch_atd_kernel<4><<<blocks, 256, 0, stream>>>(
          y_base + static_cast<size_t>(off) * M, x_base + static_cast<size_t>(off) * K, w_packed,
          w_scales, tensor_scale, b_ptr, M, K);
      off += 4;
    } else {
      nvfp4_gemv_batch_atd_kernel<1><<<blocks, 256, 0, stream>>>(
          y_base + static_cast<size_t>(off) * M, x_base + static_cast<size_t>(off) * K, w_packed,
          w_scales, tensor_scale, b_ptr, M, K);
      off += 1;
    }
  }
}

void launch_nvfp4_gemv_swiglu_8rows_bf16(void* out_bf16, const void* x_bf16,
                                         const std::uint8_t* gw, const std::uint8_t* gs, float gs2,
                                         const std::uint8_t* uw, const std::uint8_t* us, float us2,
                                         int M, int K, cudaStream_t stream) {
  if ((K & 255) == 0) {
    const unsigned tiles = static_cast<unsigned>((M + 15) / 16);
    const unsigned chunks = static_cast<unsigned>(K >> 8);
    if ((chunks % 5u) == 0u && (chunks % 8u) != 0u) {
      atd_skinny_w4a16_swiglu_t1_kernel<5u><<<tiles, 5u * 32u, 0, stream>>>(
          static_cast<__nv_bfloat16*>(out_bf16), static_cast<const __nv_bfloat16*>(x_bf16), gw, gs,
          gs2 * 256.0f, uw, us, us2 * 256.0f, static_cast<unsigned>(M), static_cast<unsigned>(K));
    } else {
      atd_skinny_w4a16_swiglu_t1_kernel<8u><<<tiles, 8u * 32u, 0, stream>>>(
          static_cast<__nv_bfloat16*>(out_bf16), static_cast<const __nv_bfloat16*>(x_bf16), gw, gs,
          gs2 * 256.0f, uw, us, us2 * 256.0f, static_cast<unsigned>(M), static_cast<unsigned>(K));
    }
    return;
  }
  const int blocks = (M + 7) / 8;
  nvfp4_gemv_swiglu_8rows_kernel<<<blocks, 256, 0, stream>>>(
      static_cast<__nv_bfloat16*>(out_bf16), static_cast<const __nv_bfloat16*>(x_bf16), gw, gs, gs2,
      uw, us, us2, M, K);
}

void launch_turn_logits_f32(const void* h_last_bf16, const void* turn_head_bf16,
                            float* logits_f32_out, int num_classes, int hidden,
                            cudaStream_t stream) {
  turn_logits_f32_kernel<<<num_classes, 256, 0, stream>>>(
      static_cast<const __nv_bfloat16*>(h_last_bf16),
      static_cast<const __nv_bfloat16*>(turn_head_bf16), logits_f32_out, hidden);
}

}  // namespace glitter::kernels::atd
