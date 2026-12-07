// SPDX-License-Identifier: Apache-2.0
// Qwen3.5/3.8 ViT CUDA kernels: GPU Catmull-Rom resize+patchify, GPU bilinear pos_embed + 2D RoPE,
// cached cuBLASLt BF16+bias GEMM, LayerNorm, gelu_pytorch_tanh, spatial merge, and FlashAttn d72.
// FlashAttention d72 & LayerNorm kernels adapted from Atlas (`Enntity/atlas`).

#include "vision.hpp"

#include <cublasLt.h>
#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <mutex>
#include <vector>

namespace glitter::sparkscore {

namespace {

__device__ __forceinline__ float bf2f(__nv_bfloat16 v) { return __bfloat162float(v); }
__device__ __forceinline__ __nv_bfloat16 f2bf(float v) { return __float2bfloat16(v); }

__device__ __forceinline__ float catmull_rom(float x) {
  x = fabsf(x);
  if (x < 1.0f) return (1.5f * x - 2.5f) * x * x + 1.0f;
  if (x < 2.0f) return ((-0.5f * x + 2.5f) * x - 4.0f) * x + 2.0f;
  return 0.0f;
}

// Pass 1 of separable Catmull-Rom bicubic resize: horizontal `[orig_h, orig_w, 3]` u8 -> `[orig_h, target_w, 3]` f32
__global__ void vision_resize_horiz_kernel(const std::uint8_t* __restrict__ src,
                                           float* __restrict__ dst, std::uint32_t orig_w,
                                           std::uint32_t orig_h, std::uint32_t target_w) {
  const std::uint32_t x = blockIdx.x * blockDim.x + threadIdx.x;
  const std::uint32_t y = blockIdx.y * blockDim.y + threadIdx.y;
  if (x >= target_w || y >= orig_h) return;

  const float ratio = static_cast<float>(orig_w) / static_cast<float>(target_w);
  const float scale = fmaxf(ratio, 1.0f);
  const float support = 2.0f * scale;
  const float center = (static_cast<float>(x) + 0.5f) * ratio;
  const int left = max(0, static_cast<int>(floorf(center - support)));
  const int right = min(static_cast<int>(orig_w) - 1, static_cast<int>(ceilf(center + support)));

  float r = 0.0f, g = 0.0f, b = 0.0f, wsum = 0.0f;
  const std::size_t row_off = static_cast<std::size_t>(y) * orig_w * 3u;
  for (int ix = left; ix <= right; ++ix) {
    const float w = catmull_rom((static_cast<float>(ix) + 0.5f - center) / scale);
    if (w == 0.0f) continue;
    const std::size_t p = row_off + static_cast<std::size_t>(ix) * 3u;
    r += w * static_cast<float>(src[p]);
    g += w * static_cast<float>(src[p + 1]);
    b += w * static_cast<float>(src[p + 2]);
    wsum += w;
  }
  const float inv = (wsum != 0.0f) ? (1.0f / wsum) : 0.0f;
  const std::size_t doff = (static_cast<std::size_t>(y) * target_w + x) * 3u;
  dst[doff] = fminf(fmaxf(r * inv, 0.0f), 255.0f);
  dst[doff + 1] = fminf(fmaxf(g * inv, 0.0f), 255.0f);
  dst[doff + 2] = fminf(fmaxf(b * inv, 0.0f), 255.0f);
}

// Pass 2: vertical Catmull-Rom + SigLIP normalize `(val/255 - 0.5)/0.5` + temporal-dup patchify
// Output layout: `[P, C, T, Hp, Wp]` BF16 (`C=3, T=2, Hp=Wp=16 -> 1536 BF16/patch`).
__global__ void vision_resize_vert_patchify_kernel(const float* __restrict__ h_rgb,
                                                   __nv_bfloat16* __restrict__ patches,
                                                   std::uint32_t orig_h, std::uint32_t target_w,
                                                   std::uint32_t target_h, std::uint32_t ps,
                                                   std::uint32_t tp) {
  const std::uint32_t px = blockIdx.x * blockDim.x + threadIdx.x;
  const std::uint32_t py = blockIdx.y * blockDim.y + threadIdx.y;
  if (px >= target_w || py >= target_h) return;

  const float ratio = static_cast<float>(orig_h) / static_cast<float>(target_h);
  const float scale = fmaxf(ratio, 1.0f);
  const float support = 2.0f * scale;
  const float center = (static_cast<float>(py) + 0.5f) * ratio;
  const int top = max(0, static_cast<int>(floorf(center - support)));
  const int bot = min(static_cast<int>(orig_h) - 1, static_cast<int>(ceilf(center + support)));

  float rgb[3] = {0.0f, 0.0f, 0.0f};
  float wsum = 0.0f;
  for (int iy = top; iy <= bot; ++iy) {
    const float w = catmull_rom((static_cast<float>(iy) + 0.5f - center) / scale);
    if (w == 0.0f) continue;
    const std::size_t p = (static_cast<std::size_t>(iy) * target_w + px) * 3u;
    rgb[0] += w * h_rgb[p];
    rgb[1] += w * h_rgb[p + 1];
    rgb[2] += w * h_rgb[p + 2];
    wsum += w;
  }
  const float inv = (wsum != 0.0f) ? (1.0f / wsum) : 0.0f;

  const std::uint32_t grid_w = target_w / ps;
  const std::uint32_t patch_idx = (py / ps) * grid_w + (px / ps);
  const std::uint32_t ly = py % ps;
  const std::uint32_t lx = px % ps;
  const std::size_t ps2 = static_cast<std::size_t>(ps) * ps;
  const std::size_t patch_dim = 3u * tp * ps2;
  const std::size_t base = static_cast<std::size_t>(patch_idx) * patch_dim;

#pragma unroll
  for (int c = 0; c < 3; ++c) {
    // Round to nearest u8 to match PIL/image::resize u8 intermediate before SigLIP norm
    const float u8_val = rintf(fminf(fmaxf(rgb[c] * inv, 0.0f), 255.0f));
    const __nv_bfloat16 norm = f2bf((u8_val * (1.0f / 255.0f) - 0.5f) * 2.0f);
    for (std::uint32_t t = 0; t < tp; ++t) {
      patches[base + c * tp * ps2 + t * ps2 + ly * ps + lx] = norm;
    }
  }
}

// Fast-path direct patchify when `orig_w == target_w && orig_h == target_h` (zero resize!)
__global__ void vision_direct_patchify_kernel(const std::uint8_t* __restrict__ src,
                                              __nv_bfloat16* __restrict__ patches,
                                              std::uint32_t w, std::uint32_t h, std::uint32_t ps,
                                              std::uint32_t tp) {
  const std::uint32_t px = blockIdx.x * blockDim.x + threadIdx.x;
  const std::uint32_t py = blockIdx.y * blockDim.y + threadIdx.y;
  if (px >= w || py >= h) return;

  const std::size_t p = (static_cast<std::size_t>(py) * w + px) * 3u;
  const std::uint32_t grid_w = w / ps;
  const std::uint32_t patch_idx = (py / ps) * grid_w + (px / ps);
  const std::uint32_t ly = py % ps;
  const std::uint32_t lx = px % ps;
  const std::size_t ps2 = static_cast<std::size_t>(ps) * ps;
  const std::size_t patch_dim = 3u * tp * ps2;
  const std::size_t base = static_cast<std::size_t>(patch_idx) * patch_dim;

#pragma unroll
  for (int c = 0; c < 3; ++c) {
    const __nv_bfloat16 norm = f2bf((static_cast<float>(src[p + c]) * (1.0f / 255.0f) - 0.5f) * 2.0f);
    for (std::uint32_t t = 0; t < tp; ++t) {
      patches[base + c * tp * ps2 + t * ps2 + ly * ps + lx] = norm;
    }
  }
}

// GPU bilinear interpolation of learned `pos_embed` [grid_n * grid_n, H] -> [grid_h * grid_w, H]
__global__ void vision_pos_embed_interp_kernel(const __nv_bfloat16* __restrict__ pos_embed,
                                               __nv_bfloat16* __restrict__ out,
                                               std::uint32_t grid_n, std::uint32_t grid_h,
                                               std::uint32_t grid_w, std::uint32_t H) {
  const std::uint32_t patch = blockIdx.x;
  if (patch >= grid_h * grid_w) return;
  const std::uint32_t gh = patch / grid_w;
  const std::uint32_t gw = patch % grid_w;

  const float denom_h = static_cast<float>(grid_h > 1u ? (grid_h - 1u) : 1u);
  const float denom_w = static_cast<float>(grid_w > 1u ? (grid_w - 1u) : 1u);
  const float fy = (grid_h <= 1u) ? 0.0f : (static_cast<float>(gh) * (grid_n - 1u) / denom_h);
  const float fx = (grid_w <= 1u) ? 0.0f : (static_cast<float>(gw) * (grid_n - 1u) / denom_w);
  const int yf = static_cast<int>(floorf(fy));
  const int xf = static_cast<int>(floorf(fx));
  const int yc = min(yf + 1, static_cast<int>(grid_n) - 1);
  const int xc = min(xf + 1, static_cast<int>(grid_n) - 1);
  const float dy = fy - static_cast<float>(yf);
  const float dx = fx - static_cast<float>(xf);

  const float w00 = (1.0f - dy) * (1.0f - dx);
  const float w01 = (1.0f - dy) * dx;
  const float w10 = dy * (1.0f - dx);
  const float w11 = dy * dx;

  const std::size_t i00 = (static_cast<std::size_t>(yf) * grid_n + xf) * H;
  const std::size_t i01 = (static_cast<std::size_t>(yf) * grid_n + xc) * H;
  const std::size_t i10 = (static_cast<std::size_t>(yc) * grid_n + xf) * H;
  const std::size_t i11 = (static_cast<std::size_t>(yc) * grid_n + xc) * H;
  __nv_bfloat16* dst = out + static_cast<std::size_t>(patch) * H;

  for (std::uint32_t k = threadIdx.x; k < H; k += blockDim.x) {
    const float v = w00 * bf2f(pos_embed[i00 + k]) + w01 * bf2f(pos_embed[i01 + k]) +
                    w10 * bf2f(pos_embed[i10 + k]) + w11 * bf2f(pos_embed[i11 + k]);
    dst[k] = f2bf(v);
  }
}

// GPU 2D ViT rotary cos/sin table: `[row_freq(18); col_freq(18); row_freq(18); col_freq(18)]`
// Matching HF Qwen3-VL `rot_pos_emb` (theta = 10000.0, inv_freq_k = 1 / 10000^(2k / (head_dim/2))).
__global__ void vision_rope_cossin_kernel(__nv_bfloat16* __restrict__ cos_out,
                                          __nv_bfloat16* __restrict__ sin_out,
                                          std::uint32_t grid_h, std::uint32_t grid_w,
                                          std::uint32_t head_dim) {
  const std::uint32_t patch = blockIdx.x;
  const std::uint32_t inv_n = head_dim >> 2;  // 18 for head_dim=72
  const std::uint32_t half = head_dim >> 1;   // 36
  if (patch >= grid_h * grid_w) return;
  const std::uint32_t k = threadIdx.x;
  if (k >= inv_n) return;

  const float row = static_cast<float>(patch / grid_w);
  const float col = static_cast<float>(patch % grid_w);
  const float inv_freq = 1.0f / powf(10000.0f, static_cast<float>(2u * k) / static_cast<float>(half));
  float rs, rc, cs, cc;
  sincosf(row * inv_freq, &rs, &rc);
  sincosf(col * inv_freq, &cs, &cc);

  const std::size_t off = static_cast<std::size_t>(patch) * head_dim;
  const __nv_bfloat16 rcb = f2bf(rc), rsb = f2bf(rs);
  const __nv_bfloat16 ccb = f2bf(cc), csb = f2bf(cs);
  cos_out[off + k] = rcb;
  sin_out[off + k] = rsb;
  cos_out[off + inv_n + k] = ccb;
  sin_out[off + inv_n + k] = csb;
  cos_out[off + half + k] = rcb;
  sin_out[off + half + k] = rsb;
  cos_out[off + half + inv_n + k] = ccb;
  sin_out[off + half + inv_n + k] = csb;
}

__global__ void __launch_bounds__(256) vision_layer_norm_to_kernel(
    const __nv_bfloat16* src, __nv_bfloat16* dst, const __nv_bfloat16* __restrict__ w,
    const __nv_bfloat16* __restrict__ b, std::uint32_t N, std::uint32_t D, float eps) {
  const std::uint32_t row = blockIdx.x;
  if (row >= N) return;
  const __nv_bfloat16* s = src + static_cast<std::size_t>(row) * D;
  __nv_bfloat16* d = dst + static_cast<std::size_t>(row) * D;
  const std::uint32_t warp = threadIdx.x >> 5;
  const std::uint32_t lane = threadIdx.x & 31u;
  __shared__ float red[32];
  __shared__ float stat;

  for (std::uint32_t v = warp; v < 32u; v += 8u) {
    float sum = 0.0f;
    for (std::uint32_t i = v * 32u + lane; i < D; i += 1024u) sum += bf2f(s[i]);
    for (int off = 16; off > 0; off >>= 1) sum += __shfl_down_sync(0xffffffffu, sum, off);
    if (lane == 0u) red[v] = sum;
  }
  __syncthreads();
  if (warp == 0u) {
    float sum = red[lane];
    for (int off = 16; off > 0; off >>= 1) sum += __shfl_down_sync(0xffffffffu, sum, off);
    if (lane == 0u) stat = sum / static_cast<float>(D);
  }
  __syncthreads();
  const float mean_val = stat;
  __syncthreads();

  for (std::uint32_t v = warp; v < 32u; v += 8u) {
    float var = 0.0f;
    for (std::uint32_t i = v * 32u + lane; i < D; i += 1024u) {
      const float diff = bf2f(s[i]) - mean_val;
      var += diff * diff;
    }
    for (int off = 16; off > 0; off >>= 1) var += __shfl_down_sync(0xffffffffu, var, off);
    if (lane == 0u) red[v] = var;
  }
  __syncthreads();
  if (warp == 0u) {
    float var = red[lane];
    for (int off = 16; off > 0; off >>= 1) var += __shfl_down_sync(0xffffffffu, var, off);
    if (lane == 0u) stat = rsqrtf(var / static_cast<float>(D) + eps);
  }
  __syncthreads();
  const float inv_std = stat;

  for (std::uint32_t i = threadIdx.x; i < D; i += blockDim.x) {
    const float val = (bf2f(s[i]) - mean_val) * inv_std * bf2f(w[i]) + bf2f(b[i]);
    d[i] = f2bf(val);
  }
}

__global__ void vision_add_inplace_kernel(__nv_bfloat16* __restrict__ dst,
                                          const __nv_bfloat16* __restrict__ src,
                                          std::uint32_t n) {
  const std::uint32_t i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i < n) dst[i] = f2bf(bf2f(dst[i]) + bf2f(src[i]));
}

// PyTorch tanh-approximation GELU (`gelu_pytorch_tanh`) matching Qwen3.5/3.8 ViT
__global__ void vision_gelu_tanh_kernel(__nv_bfloat16* __restrict__ x, std::uint32_t n) {
  const std::uint32_t i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= n) return;
  const float v = bf2f(x[i]);
  constexpr float kSqrt2OverPi = 0.7978845608028654f;
  constexpr float kCoeff = 0.044715f;
  const float inner = kSqrt2OverPi * (v + kCoeff * v * v * v);
  x[i] = f2bf(0.5f * v * (1.0f + tanhf(inner)));
}

__global__ void vit_rope_deinterleave_kernel(const __nv_bfloat16* __restrict__ QKV,
                                             __nv_bfloat16* __restrict__ Qr,
                                             __nv_bfloat16* __restrict__ Kr,
                                             const __nv_bfloat16* __restrict__ rope_cos,
                                             const __nv_bfloat16* __restrict__ rope_sin,
                                             std::uint32_t seq, std::uint32_t H, std::uint32_t D) {
  const std::uint32_t h = blockIdx.y;
  const std::uint32_t lin = blockIdx.x * blockDim.x + threadIdx.x;
  if (h >= H || lin >= seq * D) return;
  const std::uint32_t tok = lin / D;
  const std::uint32_t d = lin % D;
  const std::uint32_t half_D = D >> 1;

  const std::size_t stride_qkv = 3u * static_cast<std::size_t>(H) * D;
  const __nv_bfloat16* Q_row = QKV + static_cast<std::size_t>(tok) * stride_qkv + h * D;
  const __nv_bfloat16* K_row = QKV + static_cast<std::size_t>(tok) * stride_qkv + H * D + h * D;

  const float cos_v = bf2f(rope_cos[static_cast<std::size_t>(tok) * D + d]);
  const float sin_v = bf2f(rope_sin[static_cast<std::size_t>(tok) * D + d]);

  const float qv = bf2f(Q_row[d]);
  const float qpart = (d < half_D) ? bf2f(Q_row[d + half_D]) : bf2f(Q_row[d - half_D]);
  const float qrot = (d < half_D) ? -qpart : qpart;
  const float kv = bf2f(K_row[d]);
  const float kpart = (d < half_D) ? bf2f(K_row[d + half_D]) : bf2f(K_row[d - half_D]);
  const float krot = (d < half_D) ? -kpart : kpart;

  const std::size_t hc =
      static_cast<std::size_t>(h) * seq * D + static_cast<std::size_t>(tok) * D + d;
  Qr[hc] = f2bf(qv * cos_v + qrot * sin_v);
  Kr[hc] = f2bf(kv * cos_v + krot * sin_v);
}

#define VIT_FA_D 72
#define VIT_FA_DP 80
#define VIT_FA_BM 64
#define VIT_FA_BN 64
#define VIT_FA_KSTRIDE (VIT_FA_DP + 8)
#define VIT_FA_VSTRIDE (VIT_FA_BN + 8)

__device__ __forceinline__ void vit_mma_bf16(float c[4], const unsigned int a[4], unsigned int b0,
                                             unsigned int b1) {
  asm volatile(
      "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
      "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};"
      : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
      : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}

__device__ __forceinline__ unsigned int vit_pack_bf16(float lo, float hi) {
  __nv_bfloat162 v = __floats2bfloat162_rn(lo, hi);
  return *reinterpret_cast<unsigned int*>(&v);
}

__global__ void __launch_bounds__(128) vit_flash_attention_d72_kernel(
    const __nv_bfloat16* __restrict__ Qr, const __nv_bfloat16* __restrict__ Kr,
    const __nv_bfloat16* __restrict__ QKV, __nv_bfloat16* __restrict__ O, std::uint32_t seq,
    std::uint32_t H) {
  __shared__ __align__(16) __nv_bfloat16 s_k[VIT_FA_BN][VIT_FA_KSTRIDE];
  __shared__ __align__(16) __nv_bfloat16 s_vt[VIT_FA_D][VIT_FA_VSTRIDE];
  const std::uint32_t head = blockIdx.y;
  const std::uint32_t hidden = H * VIT_FA_D;
  const std::size_t qkv_stride = 3u * static_cast<std::size_t>(hidden);
  const __nv_bfloat16* q_base = Qr + static_cast<std::size_t>(head) * seq * VIT_FA_D;
  const __nv_bfloat16* k_base = Kr + static_cast<std::size_t>(head) * seq * VIT_FA_D;
  const __nv_bfloat16* v_base = QKV + 2u * static_cast<std::size_t>(hidden) + head * VIT_FA_D;
  const std::uint32_t warp = threadIdx.x >> 5, lane = threadIdx.x & 31u;
  const std::uint32_t group = lane >> 2, quad = lane & 3u;
  const std::uint32_t r0 = blockIdx.x * VIT_FA_BM + warp * 16u + group, r1 = r0 + 8u;

  unsigned int qa[5][4];
#pragma unroll
  for (int ks = 0; ks < 5; ++ks) {
    const std::uint32_t c0 = ks * 16u + quad * 2u, c1 = c0 + 8u;
    const bool v0 = c0 < VIT_FA_D, v1 = c1 < VIT_FA_D;
    qa[ks][0] = (r0 < seq && v0)
                    ? *reinterpret_cast<const unsigned int*>(q_base + static_cast<std::size_t>(r0) * VIT_FA_D + c0)
                    : 0u;
    qa[ks][1] = (r1 < seq && v0)
                    ? *reinterpret_cast<const unsigned int*>(q_base + static_cast<std::size_t>(r1) * VIT_FA_D + c0)
                    : 0u;
    qa[ks][2] = (r0 < seq && v1)
                    ? *reinterpret_cast<const unsigned int*>(q_base + static_cast<std::size_t>(r0) * VIT_FA_D + c1)
                    : 0u;
    qa[ks][3] = (r1 < seq && v1)
                    ? *reinterpret_cast<const unsigned int*>(q_base + static_cast<std::size_t>(r1) * VIT_FA_D + c1)
                    : 0u;
  }
  for (std::uint32_t key = threadIdx.x; key < VIT_FA_BN; key += 128u) {
    *reinterpret_cast<uint4*>(&s_k[key][VIT_FA_D]) = make_uint4(0, 0, 0, 0);
  }

  const float scale_log2 = rsqrtf(static_cast<float>(VIT_FA_D)) * 1.4426950408889634f;
  float m0 = -INFINITY, m1 = -INFINITY, l0 = 0.0f, l1 = 0.0f;
  float o[9][4];
#pragma unroll
  for (int i = 0; i < 9; ++i) o[i][0] = o[i][1] = o[i][2] = o[i][3] = 0.0f;

  for (std::uint32_t kv0 = 0; kv0 < seq; kv0 += VIT_FA_BN) {
    __syncthreads();
    for (std::uint32_t c = threadIdx.x; c < VIT_FA_BN * (VIT_FA_D / 8u); c += 128u) {
      const std::uint32_t key = c / (VIT_FA_D / 8u), d = (c % (VIT_FA_D / 8u)) * 8u;
      uint4 kv = make_uint4(0, 0, 0, 0), vv = make_uint4(0, 0, 0, 0);
      if (kv0 + key < seq) {
        kv = *reinterpret_cast<const uint4*>(k_base + static_cast<std::size_t>(kv0 + key) * VIT_FA_D + d);
        vv = *reinterpret_cast<const uint4*>(v_base + static_cast<std::size_t>(kv0 + key) * qkv_stride + d);
      }
      *reinterpret_cast<uint4*>(&s_k[key][d]) = kv;
      const auto* v8 = reinterpret_cast<const __nv_bfloat16*>(&vv);
#pragma unroll
      for (int e = 0; e < 8; ++e) s_vt[d + e][key] = v8[e];
    }
    __syncthreads();

    float s[8][4];
#pragma unroll
    for (int nt = 0; nt < 8; ++nt) {
      s[nt][0] = s[nt][1] = s[nt][2] = s[nt][3] = 0.0f;
      const __nv_bfloat16* krow = s_k[nt * 8 + group];
#pragma unroll
      for (int ks = 0; ks < 5; ++ks) {
        vit_mma_bf16(s[nt], qa[ks], *reinterpret_cast<const unsigned int*>(krow + ks * 16 + quad * 2),
                     *reinterpret_cast<const unsigned int*>(krow + ks * 16 + 8 + quad * 2));
      }
    }

    float t0 = m0, t1 = m1;
#pragma unroll
    for (int nt = 0; nt < 8; ++nt) {
      const std::uint32_t key = kv0 + nt * 8u + quad * 2u;
#pragma unroll
      for (int j = 0; j < 2; ++j) {
        const bool valid = (key + j < seq);
        s[nt][j] = valid ? s[nt][j] * scale_log2 : -INFINITY;
        s[nt][2 + j] = valid ? s[nt][2 + j] * scale_log2 : -INFINITY;
        t0 = fmaxf(t0, s[nt][j]);
        t1 = fmaxf(t1, s[nt][2 + j]);
      }
    }
#pragma unroll
    for (int off = 1; off < 4; off <<= 1) {
      t0 = fmaxf(t0, __shfl_xor_sync(0xffffffffu, t0, off));
      t1 = fmaxf(t1, __shfl_xor_sync(0xffffffffu, t1, off));
    }
    const float alpha0 = exp2f(m0 - t0), alpha1 = exp2f(m1 - t1);
    m0 = t0;
    m1 = t1;
    l0 *= alpha0;
    l1 *= alpha1;
#pragma unroll
    for (int dt = 0; dt < 9; ++dt) {
      o[dt][0] *= alpha0;
      o[dt][1] *= alpha0;
      o[dt][2] *= alpha1;
      o[dt][3] *= alpha1;
    }
#pragma unroll
    for (int nt = 0; nt < 8; ++nt) {
      s[nt][0] = exp2f(s[nt][0] - m0);
      s[nt][1] = exp2f(s[nt][1] - m0);
      s[nt][2] = exp2f(s[nt][2] - m1);
      s[nt][3] = exp2f(s[nt][3] - m1);
      l0 += s[nt][0] + s[nt][1];
      l1 += s[nt][2] + s[nt][3];
    }
#pragma unroll
    for (int j = 0; j < 4; ++j) {
      const unsigned int pa[4] = {
          vit_pack_bf16(s[2 * j][0], s[2 * j][1]),
          vit_pack_bf16(s[2 * j][2], s[2 * j][3]),
          vit_pack_bf16(s[2 * j + 1][0], s[2 * j + 1][1]),
          vit_pack_bf16(s[2 * j + 1][2], s[2 * j + 1][3]),
      };
#pragma unroll
      for (int dt = 0; dt < 9; ++dt) {
        const __nv_bfloat16* vrow = s_vt[dt * 8 + group];
        vit_mma_bf16(o[dt], pa, *reinterpret_cast<const unsigned int*>(vrow + j * 16 + quad * 2),
                     *reinterpret_cast<const unsigned int*>(vrow + j * 16 + 8 + quad * 2));
      }
    }
  }

#pragma unroll
  for (int off = 1; off < 4; off <<= 1) {
    l0 += __shfl_xor_sync(0xffffffffu, l0, off);
    l1 += __shfl_xor_sync(0xffffffffu, l1, off);
  }
  const float inv0 = 1.0f / l0, inv1 = 1.0f / l1;
#pragma unroll
  for (int dt = 0; dt < 9; ++dt) {
    const std::uint32_t col = head * VIT_FA_D + dt * 8u + quad * 2u;
    if (r0 < seq) {
      *reinterpret_cast<__nv_bfloat162*>(O + static_cast<std::size_t>(r0) * hidden + col) =
          __floats2bfloat162_rn(o[dt][0] * inv0, o[dt][1] * inv0);
    }
    if (r1 < seq) {
      *reinterpret_cast<__nv_bfloat162*>(O + static_cast<std::size_t>(r1) * hidden + col) =
          __floats2bfloat162_rn(o[dt][2] * inv1, o[dt][3] * inv1);
    }
  }
}

__global__ void vision_spatial_merge_kernel(const __nv_bfloat16* __restrict__ src,
                                            __nv_bfloat16* __restrict__ dst, std::uint32_t grid_h,
                                            std::uint32_t grid_w, std::uint32_t D,
                                            std::uint32_t m) {
  const std::uint32_t out_idx = blockIdx.x;
  const std::uint32_t m2 = m * m;
  const std::uint32_t out_gh = grid_h / m;
  const std::uint32_t out_gw = grid_w / m;
  if (out_idx >= out_gh * out_gw) return;

  const std::uint32_t oh = out_idx / out_gw;
  const std::uint32_t ow = out_idx % out_gw;
  for (std::uint32_t pi = threadIdx.x; pi < m2 * D; pi += blockDim.x) {
    const std::uint32_t p_local = pi / D;
    const std::uint32_t d = pi % D;
    const std::uint32_t ph = oh * m + p_local / m;
    const std::uint32_t pw = ow * m + p_local % m;
    dst[static_cast<std::size_t>(out_idx) * (m2 * D) + pi] =
        src[(static_cast<std::size_t>(ph) * grid_w + pw) * D + d];
  }
}

// ── Cached cuBLASLt BF16 + fused bias epilogue GEMM ──────────────────────────
struct VisLtCtx {
  std::mutex mu;
  bool init{false};
  bool ok{false};
  cublasLtHandle_t handle{nullptr};
  void* ws{nullptr};
  static constexpr std::size_t kWs = 16ull * 1024ull * 1024ull;

  bool ensure() {
    std::lock_guard<std::mutex> lk(mu);
    if (init) return ok;
    init = true;
    if (cublasLtCreate(&handle) != CUBLAS_STATUS_SUCCESS) return false;
    if (cudaMalloc(&ws, kWs) != cudaSuccess) {
      cublasLtDestroy(handle);
      handle = nullptr;
      return false;
    }
    ok = true;
    return true;
  }

  ~VisLtCtx() {
    if (ws) cudaFree(ws);
    if (handle) cublasLtDestroy(handle);
  }
};

VisLtCtx& vis_lt_ctx() {
  static VisLtCtx ctx;
  return ctx;
}

}  // namespace

void launch_vision_resize_patchify_bf16(const std::uint8_t* d_rgb, float* d_tmp_rgb,
                                        void* d_patches_bf16, std::uint32_t orig_w,
                                        std::uint32_t orig_h, std::uint32_t target_w,
                                        std::uint32_t target_h, std::uint32_t patch_size,
                                        std::uint32_t temporal_patch_size, void* stream) {
  auto s = static_cast<cudaStream_t>(stream);
  dim3 blk(16, 16);
  if (orig_w == target_w && orig_h == target_h) {
    dim3 grd((target_w + 15u) / 16u, (target_h + 15u) / 16u);
    vision_direct_patchify_kernel<<<grd, blk, 0, s>>>(
        d_rgb, static_cast<__nv_bfloat16*>(d_patches_bf16), target_w, target_h, patch_size,
        temporal_patch_size);
    return;
  }
  dim3 grd_h((target_w + 15u) / 16u, (orig_h + 15u) / 16u);
  vision_resize_horiz_kernel<<<grd_h, blk, 0, s>>>(d_rgb, d_tmp_rgb, orig_w, orig_h, target_w);
  dim3 grd_v((target_w + 15u) / 16u, (target_h + 15u) / 16u);
  vision_resize_vert_patchify_kernel<<<grd_v, blk, 0, s>>>(
      d_tmp_rgb, static_cast<__nv_bfloat16*>(d_patches_bf16), orig_h, target_w, target_h,
      patch_size, temporal_patch_size);
}

void launch_vision_pos_and_rope(const void* pos_embed_bf16, void* pos_out_bf16, void* cos_out_bf16,
                                void* sin_out_bf16, std::uint32_t grid_n, std::uint32_t grid_h,
                                std::uint32_t grid_w, std::uint32_t hidden_size,
                                std::uint32_t head_dim, void* stream) {
  auto s = static_cast<cudaStream_t>(stream);
  const std::uint32_t P = grid_h * grid_w;
  if (P == 0) return;
  vision_pos_embed_interp_kernel<<<P, 256, 0, s>>>(
      static_cast<const __nv_bfloat16*>(pos_embed_bf16), static_cast<__nv_bfloat16*>(pos_out_bf16),
      grid_n, grid_h, grid_w, hidden_size);
  vision_rope_cossin_kernel<<<P, 32, 0, s>>>(static_cast<__nv_bfloat16*>(cos_out_bf16),
                                             static_cast<__nv_bfloat16*>(sin_out_bf16), grid_h,
                                             grid_w, head_dim);
}

bool launch_cublaslt_bf16_gemm_bias(const void* a_bf16, const void* b_bf16, const void* bias_bf16,
                                    void* c_bf16, std::uint32_t M, std::uint32_t N, std::uint32_t K,
                                    void* stream) {
  auto& ctx = vis_lt_ctx();
  if (!ctx.ensure() || M == 0 || N == 0 || K == 0) return false;
  auto s = static_cast<cudaStream_t>(stream);

  cublasLtMatmulDesc_t desc = nullptr;
  cublasLtMatrixLayout_t la = nullptr, lb = nullptr, lc = nullptr;
  cublasLtMatmulPreference_t pref = nullptr;
  auto cleanup = [&]() {
    if (pref) cublasLtMatmulPreferenceDestroy(pref);
    if (lc) cublasLtMatrixLayoutDestroy(lc);
    if (lb) cublasLtMatrixLayoutDestroy(lb);
    if (la) cublasLtMatrixLayoutDestroy(la);
    if (desc) cublasLtMatmulDescDestroy(desc);
  };

  // Column-major view of row-major C[M, N] = A[M, K] @ B[N, K]^T + bias[N]:
  // C_cm[N, M] = B_cm[K, N]^T @ A_cm[K, M] + bias[N]
  const cublasOperation_t ta = CUBLAS_OP_T;
  const cublasOperation_t tb = CUBLAS_OP_N;
  const cublasLtEpilogue_t epilogue =
      (bias_bf16 != nullptr) ? CUBLASLT_EPILOGUE_BIAS : CUBLASLT_EPILOGUE_DEFAULT;
  const cudaDataType_t bias_dt = CUDA_R_16BF;

  if (cublasLtMatmulDescCreate(&desc, CUBLAS_COMPUTE_32F, CUDA_R_32F) != CUBLAS_STATUS_SUCCESS ||
      cublasLtMatmulDescSetAttribute(desc, CUBLASLT_MATMUL_DESC_TRANSA, &ta, sizeof(ta)) !=
          CUBLAS_STATUS_SUCCESS ||
      cublasLtMatmulDescSetAttribute(desc, CUBLASLT_MATMUL_DESC_TRANSB, &tb, sizeof(tb)) !=
          CUBLAS_STATUS_SUCCESS ||
      cublasLtMatmulDescSetAttribute(desc, CUBLASLT_MATMUL_DESC_EPILOGUE, &epilogue,
                                     sizeof(epilogue)) != CUBLAS_STATUS_SUCCESS) {
    cleanup();
    return false;
  }
  if (bias_bf16 != nullptr) {
    if (cublasLtMatmulDescSetAttribute(desc, CUBLASLT_MATMUL_DESC_BIAS_POINTER, &bias_bf16,
                                       sizeof(bias_bf16)) != CUBLAS_STATUS_SUCCESS ||
        cublasLtMatmulDescSetAttribute(desc, CUBLASLT_MATMUL_DESC_BIAS_DATA_TYPE, &bias_dt,
                                       sizeof(bias_dt)) != CUBLAS_STATUS_SUCCESS) {
      cleanup();
      return false;
    }
  }
  if (cublasLtMatrixLayoutCreate(&la, CUDA_R_16BF, K, N, K) != CUBLAS_STATUS_SUCCESS ||
      cublasLtMatrixLayoutCreate(&lb, CUDA_R_16BF, K, M, K) != CUBLAS_STATUS_SUCCESS ||
      cublasLtMatrixLayoutCreate(&lc, CUDA_R_16BF, N, M, N) != CUBLAS_STATUS_SUCCESS ||
      cublasLtMatmulPreferenceCreate(&pref) != CUBLAS_STATUS_SUCCESS) {
    cleanup();
    return false;
  }
  const std::size_t ws_lim = VisLtCtx::kWs;
  (void)cublasLtMatmulPreferenceSetAttribute(pref, CUBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES,
                                             &ws_lim, sizeof(ws_lim));
  cublasLtMatmulHeuristicResult_t heur{};
  int ret = 0;
  bool ok = false;
  if (cublasLtMatmulAlgoGetHeuristic(ctx.handle, desc, la, lb, lc, lc, pref, 1, &heur, &ret) ==
          CUBLAS_STATUS_SUCCESS &&
      ret > 0) {
    const float alpha = 1.0f, beta = 0.0f;
    ok = (cublasLtMatmul(ctx.handle, desc, &alpha, b_bf16, la, a_bf16, lb, &beta, c_bf16, lc,
                         c_bf16, lc, &heur.algo, ctx.ws, VisLtCtx::kWs, s) ==
          CUBLAS_STATUS_SUCCESS);
  }
  cleanup();
  return ok;
}

void launch_vision_layer_norm(const void* src_bf16, void* dst_bf16, const void* w_bf16,
                              const void* b_bf16, std::uint32_t rows, std::uint32_t dim, float eps,
                              void* stream) {
  if (rows == 0) return;
  auto s = static_cast<cudaStream_t>(stream);
  vision_layer_norm_to_kernel<<<rows, 256, 0, s>>>(
      static_cast<const __nv_bfloat16*>(src_bf16), static_cast<__nv_bfloat16*>(dst_bf16),
      static_cast<const __nv_bfloat16*>(w_bf16), static_cast<const __nv_bfloat16*>(b_bf16), rows,
      dim, eps);
}

void launch_vision_add_inplace(void* dst_bf16, const void* src_bf16, std::uint32_t n_elems,
                               void* stream) {
  if (n_elems == 0) return;
  auto s = static_cast<cudaStream_t>(stream);
  vision_add_inplace_kernel<<<(n_elems + 255u) / 256u, 256, 0, s>>>(
      static_cast<__nv_bfloat16*>(dst_bf16), static_cast<const __nv_bfloat16*>(src_bf16), n_elems);
}

void launch_vision_gelu_tanh(void* x_bf16, std::uint32_t n_elems, void* stream) {
  if (n_elems == 0) return;
  auto s = static_cast<cudaStream_t>(stream);
  vision_gelu_tanh_kernel<<<(n_elems + 255u) / 256u, 256, 0, s>>>(
      static_cast<__nv_bfloat16*>(x_bf16), n_elems);
}

void launch_vision_rope_flash_attn_d72(const void* qkv_bf16, void* qr_bf16, void* kr_bf16,
                                       const void* rope_cos_bf16, const void* rope_sin_bf16,
                                       void* out_bf16, std::uint32_t seq, std::uint32_t num_heads,
                                       void* stream) {
  if (seq == 0) return;
  auto s = static_cast<cudaStream_t>(stream);
  dim3 grd_r((seq * VIT_FA_D + 255u) / 256u, num_heads);
  vit_rope_deinterleave_kernel<<<grd_r, 256, 0, s>>>(
      static_cast<const __nv_bfloat16*>(qkv_bf16), static_cast<__nv_bfloat16*>(qr_bf16),
      static_cast<__nv_bfloat16*>(kr_bf16), static_cast<const __nv_bfloat16*>(rope_cos_bf16),
      static_cast<const __nv_bfloat16*>(rope_sin_bf16), seq, num_heads, VIT_FA_D);
  dim3 grd_fa((seq + VIT_FA_BM - 1u) / VIT_FA_BM, num_heads);
  vit_flash_attention_d72_kernel<<<grd_fa, 128, 0, s>>>(
      static_cast<const __nv_bfloat16*>(qr_bf16), static_cast<const __nv_bfloat16*>(kr_bf16),
      static_cast<const __nv_bfloat16*>(qkv_bf16), static_cast<__nv_bfloat16*>(out_bf16), seq,
      num_heads);
}

void launch_vision_spatial_merge(const void* src_bf16, void* dst_bf16, std::uint32_t grid_h,
                                 std::uint32_t grid_w, std::uint32_t hidden_size,
                                 std::uint32_t merge_size, void* stream) {
  const std::uint32_t out_n = (grid_h / merge_size) * (grid_w / merge_size);
  if (out_n == 0) return;
  auto s = static_cast<cudaStream_t>(stream);
  const std::uint32_t blk = std::min<std::uint32_t>(merge_size * merge_size * hidden_size, 1024u);
  vision_spatial_merge_kernel<<<out_n, blk, 0, s>>>(
      static_cast<const __nv_bfloat16*>(src_bf16), static_cast<__nv_bfloat16*>(dst_bf16), grid_h,
      grid_w, hidden_size, merge_size);
}

}  // namespace glitter::sparkscore
