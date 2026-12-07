// SPDX-License-Identifier: Apache-2.0
// Native SM121 CUDA kernels for Inkling 2 Mini Vision Tower (23L ViT-L/20 + 2D axial pairwise RoPE).

#include "vision_inkling.hpp"

#include <cublasLt.h>
#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <cmath>
#include <cstdint>
#include <mutex>

namespace glitter::inkling {

namespace {

__device__ __forceinline__ float bf2f(__nv_bfloat16 v) { return __bfloat162float(v); }
__device__ __forceinline__ __nv_bfloat16 f2bf(float v) { return __float2bfloat16(v); }

// Pad RGB8 [orig_h, orig_w, 3] with -1.0 on 0..255 scale to (grid_rows*40, grid_cols*40),
// rescale+normalize `(px/255 - 0.5)/0.5`, and emit [N_patches, 1200] BF16 in 2x2 merge-block
// `(block_r, block_c, in_r, in_c)` order with HWC [20, 20, 3] layout per patch.
// Matches HF `Inkling2ImageProcessor._preprocess` + `Inkling2VisionEmbeddings.forward` bit-for-bit.
__global__ void inkling_vis_pad_patchify_kernel(const std::uint8_t* __restrict__ rgb,
                                                __nv_bfloat16* __restrict__ patches,
                                                std::uint32_t orig_w, std::uint32_t orig_h,
                                                std::uint32_t grid_rows, std::uint32_t grid_cols) {
  const std::uint32_t patch_idx = blockIdx.x;
  const std::uint32_t n_patches = grid_rows * grid_cols * 4u;
  if (patch_idx >= n_patches) return;

  const std::uint32_t in_c = patch_idx & 1u;
  const std::uint32_t in_r = (patch_idx >> 1) & 1u;
  const std::uint32_t blk = patch_idx >> 2;
  const std::uint32_t blk_c = blk % grid_cols;
  const std::uint32_t blk_r = blk / grid_cols;
  const std::uint32_t py0 = (blk_r * 2u + in_r) * 20u;
  const std::uint32_t px0 = (blk_c * 2u + in_c) * 20u;

  __nv_bfloat16* dst = patches + static_cast<std::size_t>(patch_idx) * 1200u;
  for (std::uint32_t pix = threadIdx.x; pix < 400u; pix += blockDim.x) {
    const std::uint32_t ly = pix / 20u;
    const std::uint32_t lx = pix % 20u;
    const std::uint32_t gy = py0 + ly;
    const std::uint32_t gx = px0 + lx;
    const bool in_bounds = (gy < orig_h) && (gx < orig_w);
    const std::size_t src_off = (static_cast<std::size_t>(gy) * orig_w + gx) * 3u;
#pragma unroll
    for (int c = 0; c < 3; ++c) {
      const float raw = in_bounds ? static_cast<float>(rgb[src_off + c]) : -1.0f;
      dst[pix * 3u + c] = f2bf((raw * (1.0f / 255.0f) - 0.5f) * 2.0f);
    }
  }
}

// Assemble per-image sequence [1 + N_patches, H]:
//   row 0        = cls_embed (class_embedding + cls_position_embedding)
//   row 1 + idx  = patch_emb[idx] + bilinear_interp(pos_embed[32x32], align_corners=False, border)
__global__ void inkling_vis_assemble_cls_pos_kernel(const __nv_bfloat16* __restrict__ patch_emb,
                                                    const __nv_bfloat16* __restrict__ pos_embed,
                                                    const __nv_bfloat16* __restrict__ cls_embed,
                                                    __nv_bfloat16* __restrict__ seq_out,
                                                    std::uint32_t grid_n, std::uint32_t grid_rows,
                                                    std::uint32_t grid_cols, std::uint32_t H) {
  const std::uint32_t tok = blockIdx.x;
  const std::uint32_t n_patches = grid_rows * grid_cols * 4u;
  if (tok > n_patches) return;

  __nv_bfloat16* dst = seq_out + static_cast<std::size_t>(tok) * H;
  if (tok == 0u) {
    for (std::uint32_t k = threadIdx.x; k < H; k += blockDim.x) {
      dst[k] = cls_embed[k];
    }
    return;
  }

  const std::uint32_t idx = tok - 1u;
  const std::uint32_t in_c = idx & 1u;
  const std::uint32_t in_r = (idx >> 1) & 1u;
  const std::uint32_t blk = idx >> 2;
  const std::uint32_t blk_c = blk % grid_cols;
  const std::uint32_t blk_r = blk / grid_cols;
  const std::uint32_t pr = blk_r * 2u + in_r;
  const std::uint32_t pc = blk_c * 2u + in_c;
  const std::uint32_t hp = grid_rows * 2u;
  const std::uint32_t wp = grid_cols * 2u;

  // Exact match to HF `_interpolation_axis_taps_weights(..., mode="bilinear", align_corners=False, padding="border")`
  const float src_r = (static_cast<float>(pr) + 0.5f) * static_cast<float>(grid_n) / static_cast<float>(hp) - 0.5f;
  const float src_c = (static_cast<float>(pc) + 0.5f) * static_cast<float>(grid_n) / static_cast<float>(wp) - 0.5f;
  const float rf_f = floorf(src_r);
  const float cf_f = floorf(src_c);
  const int rf = static_cast<int>(rf_f);
  const int cf = static_cast<int>(cf_f);
  const int gn_max = static_cast<int>(grid_n) - 1;
  const int r0 = min(max(rf, 0), gn_max);
  const int r1 = min(max(rf + 1, 0), gn_max);
  const int c0 = min(max(cf, 0), gn_max);
  const int c1 = min(max(cf + 1, 0), gn_max);

  const float dr0 = fabsf(src_r - rf_f);
  const float dr1 = fabsf(src_r - (rf_f + 1.0f));
  const float dc0 = fabsf(src_c - cf_f);
  const float dc1 = fabsf(src_c - (cf_f + 1.0f));
  const float wr0 = fmaxf(1.0f - dr0, 0.0f);
  const float wr1 = fmaxf(1.0f - dr1, 0.0f);
  const float wc0 = fmaxf(1.0f - dc0, 0.0f);
  const float wc1 = fmaxf(1.0f - dc1, 0.0f);

  const float w00 = wr0 * wc0;
  const float w01 = wr0 * wc1;
  const float w10 = wr1 * wc0;
  const float w11 = wr1 * wc1;

  const std::size_t i00 = (static_cast<std::size_t>(r0) * grid_n + c0) * H;
  const std::size_t i01 = (static_cast<std::size_t>(r0) * grid_n + c1) * H;
  const std::size_t i10 = (static_cast<std::size_t>(r1) * grid_n + c0) * H;
  const std::size_t i11 = (static_cast<std::size_t>(r1) * grid_n + c1) * H;
  const __nv_bfloat16* pe_row = patch_emb + static_cast<std::size_t>(idx) * H;

  for (std::uint32_t k = threadIdx.x; k < H; k += blockDim.x) {
    const float pos_v = w00 * bf2f(pos_embed[i00 + k]) + w01 * bf2f(pos_embed[i01 + k]) +
                        w10 * bf2f(pos_embed[i10 + k]) + w11 * bf2f(pos_embed[i11 + k]);
    dst[k] = f2bf(bf2f(pe_row[k]) + pos_v);
  }
}

// 2D axial RoPE cos/sin table for Inkling 2 Vision (head_dim=64, spatial_dim=32, theta=10000):
//   CLS token (tok=0) -> (h=0, w=0)
//   Patch (pr, pc)    -> (h=pr+1, w=pc+1)  [1-indexed!]
//   Layout: concat([freq_w (16), freq_h (16)]).repeat_interleave(2) -> 64 dims (WIDTH first!)
__global__ void inkling_vis_rope_cossin_kernel(__nv_bfloat16* __restrict__ cos_out,
                                               __nv_bfloat16* __restrict__ sin_out,
                                               std::uint32_t grid_rows, std::uint32_t grid_cols) {
  const std::uint32_t tok = blockIdx.x;
  const std::uint32_t n_patches = grid_rows * grid_cols * 4u;
  if (tok > n_patches) return;
  const std::uint32_t k = threadIdx.x;
  if (k >= 16u) return;

  float h_pos = 0.0f;
  float w_pos = 0.0f;
  if (tok > 0u) {
    const std::uint32_t idx = tok - 1u;
    const std::uint32_t in_c = idx & 1u;
    const std::uint32_t in_r = (idx >> 1) & 1u;
    const std::uint32_t blk = idx >> 2;
    const std::uint32_t blk_c = blk % grid_cols;
    const std::uint32_t blk_r = blk / grid_cols;
    h_pos = static_cast<float>(blk_r * 2u + in_r + 1u);
    w_pos = static_cast<float>(blk_c * 2u + in_c + 1u);
  }

  const float inv_freq = 1.0f / powf(10000.0f, static_cast<float>(2u * k) / 32.0f);
  float ws, wc, hs, hc;
  sincosf(w_pos * inv_freq, &ws, &wc);
  sincosf(h_pos * inv_freq, &hs, &hc);

  const std::size_t off = static_cast<std::size_t>(tok) * 64u;
  const __nv_bfloat16 wcb = f2bf(wc), wsb = f2bf(ws);
  const __nv_bfloat16 hcb = f2bf(hc), hsb = f2bf(hs);
  cos_out[off + 2u * k] = wcb;
  cos_out[off + 2u * k + 1u] = wcb;
  sin_out[off + 2u * k] = wsb;
  sin_out[off + 2u * k + 1u] = wsb;
  cos_out[off + 32u + 2u * k] = hcb;
  cos_out[off + 32u + 2u * k + 1u] = hcb;
  sin_out[off + 32u + 2u * k] = hsb;
  sin_out[off + 32u + 2u * k + 1u] = hsb;
}

__global__ void __launch_bounds__(256) inkling_vis_layernorm_kernel(
    const __nv_bfloat16* src, __nv_bfloat16* dst, const __nv_bfloat16* __restrict__ w,
    const __nv_bfloat16* __restrict__ b, std::uint32_t N, std::uint32_t D, float eps) {
  const std::uint32_t row = blockIdx.x;
  if (row >= N) return;
  const __nv_bfloat16* s = src + static_cast<std::size_t>(row) * D;
  const std::uint32_t warp = threadIdx.x >> 5;
  const std::uint32_t lane = threadIdx.x & 31u;
  __shared__ float red[8];
  __shared__ float stat;

  float sum = 0.0f;
  for (std::uint32_t i = threadIdx.x; i < D; i += 256u) sum += bf2f(s[i]);
  for (int off = 16; off > 0; off >>= 1) sum += __shfl_down_sync(0xffffffffu, sum, off);
  if (lane == 0u) red[warp] = sum;
  __syncthreads();
  if (warp == 0u) {
    float v = (lane < 8u) ? red[lane] : 0.0f;
    for (int off = 4; off > 0; off >>= 1) v += __shfl_down_sync(0xffffffffu, v, off);
    if (lane == 0u) stat = v / static_cast<float>(D);
  }
  __syncthreads();
  const float mean_val = stat;
  __syncthreads();

  float var = 0.0f;
  for (std::uint32_t i = threadIdx.x; i < D; i += 256u) {
    const float diff = bf2f(s[i]) - mean_val;
    var += diff * diff;
  }
  for (int off = 16; off > 0; off >>= 1) var += __shfl_down_sync(0xffffffffu, var, off);
  if (lane == 0u) red[warp] = var;
  __syncthreads();
  if (warp == 0u) {
    float v = (lane < 8u) ? red[lane] : 0.0f;
    for (int off = 4; off > 0; off >>= 1) v += __shfl_down_sync(0xffffffffu, v, off);
    if (lane == 0u) stat = rsqrtf(v / static_cast<float>(D) + eps);
  }
  __syncthreads();
  const float inv_std = stat;

  for (std::uint32_t i = threadIdx.x; i < D; i += 256u) {
    dst[static_cast<std::size_t>(row) * D + i] =
        f2bf((bf2f(s[i]) - mean_val) * inv_std * bf2f(w[i]) + bf2f(b[i]));
  }
}

__global__ void inkling_vis_layerscale_add_kernel(__nv_bfloat16* __restrict__ dst,
                                                  const __nv_bfloat16* __restrict__ delta,
                                                  const __nv_bfloat16* __restrict__ gamma,
                                                  std::uint32_t rows, std::uint32_t dim) {
  const std::uint32_t i = blockIdx.x * blockDim.x + threadIdx.x;
  const std::uint32_t total = rows * dim;
  if (i >= total) return;
  const std::uint32_t col = i % dim;
  dst[i] = f2bf(bf2f(dst[i]) + bf2f(gamma[col]) * bf2f(delta[i]));
}

// Exact erf GELU matching HF `hidden_act: "gelu"`
__global__ void inkling_vis_gelu_exact_kernel(__nv_bfloat16* __restrict__ x, std::uint32_t n) {
  const std::uint32_t i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= n) return;
  const float v = bf2f(x[i]);
  x[i] = f2bf(0.5f * v * (1.0f + erff(v * 0.7071067811865475f)));
}

// Pairwise 2D RoPE + head-first deinterleave matching HF `rotate_pairwise`:
//   (x0, x1) -> (x0*cos - x1*sin, x1*cos + x0*sin)
__global__ void inkling_vis_rope_deinterleave_kernel(const __nv_bfloat16* __restrict__ QKV,
                                                     __nv_bfloat16* __restrict__ Qr,
                                                     __nv_bfloat16* __restrict__ Kr,
                                                     const __nv_bfloat16* __restrict__ rope_cos,
                                                     const __nv_bfloat16* __restrict__ rope_sin,
                                                     std::uint32_t seq, std::uint32_t H) {
  constexpr std::uint32_t D = 64u;
  constexpr std::uint32_t PAIRS = 32u;
  const std::uint32_t h = blockIdx.y;
  const std::uint32_t lin = blockIdx.x * blockDim.x + threadIdx.x;
  if (h >= H || lin >= seq * PAIRS) return;

  const std::uint32_t tok = lin / PAIRS;
  const std::uint32_t p = lin % PAIRS;
  const std::uint32_t d0 = 2u * p;
  const std::uint32_t d1 = d0 + 1u;

  const std::size_t hidden = static_cast<std::size_t>(H) * D;
  const std::size_t stride_qkv = 3u * hidden;
  const __nv_bfloat16* Q_row = QKV + static_cast<std::size_t>(tok) * stride_qkv + h * D;
  const __nv_bfloat16* K_row = QKV + static_cast<std::size_t>(tok) * stride_qkv + hidden + h * D;

  const float c = bf2f(rope_cos[static_cast<std::size_t>(tok) * D + d0]);
  const float s = bf2f(rope_sin[static_cast<std::size_t>(tok) * D + d0]);

  const float q0 = bf2f(Q_row[d0]), q1 = bf2f(Q_row[d1]);
  const float k0 = bf2f(K_row[d0]), k1 = bf2f(K_row[d1]);

  const std::size_t hc =
      static_cast<std::size_t>(h) * seq * D + static_cast<std::size_t>(tok) * D;
  Qr[hc + d0] = f2bf(q0 * c - q1 * s);
  Qr[hc + d1] = f2bf(q1 * c + q0 * s);
  Kr[hc + d0] = f2bf(k0 * c - k1 * s);
  Kr[hc + d1] = f2bf(k1 * c + k0 * s);
}

#define IV_FA_D 64
#define IV_FA_BM 64
#define IV_FA_BN 64
#define IV_FA_KSTRIDE (IV_FA_D + 8)
#define IV_FA_VSTRIDE (IV_FA_BN + 8)

__device__ __forceinline__ void iv_mma_bf16(float c[4], const unsigned int a[4], unsigned int b0,
                                            unsigned int b1) {
  asm volatile(
      "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
      "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};"
      : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
      : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}

__device__ __forceinline__ unsigned int iv_pack_bf16(float lo, float hi) {
  __nv_bfloat162 v = __floats2bfloat162_rn(lo, hi);
  return *reinterpret_cast<unsigned int*>(&v);
}

// Tensor-core bidirectional FlashAttention for head_dim = 64 (exact 4x16 K-tiles, 8x8 D-tiles).
__global__ void __launch_bounds__(128) inkling_vis_flash_attn_d64_kernel(
    const __nv_bfloat16* __restrict__ Qr, const __nv_bfloat16* __restrict__ Kr,
    const __nv_bfloat16* __restrict__ QKV, __nv_bfloat16* __restrict__ O, std::uint32_t seq,
    std::uint32_t H) {
  __shared__ __align__(16) __nv_bfloat16 s_k[IV_FA_BN][IV_FA_KSTRIDE];
  __shared__ __align__(16) __nv_bfloat16 s_vt[IV_FA_D][IV_FA_VSTRIDE];
  const std::uint32_t head = blockIdx.y;
  const std::uint32_t hidden = H * IV_FA_D;
  const std::size_t qkv_stride = 3u * static_cast<std::size_t>(hidden);
  const __nv_bfloat16* q_base = Qr + static_cast<std::size_t>(head) * seq * IV_FA_D;
  const __nv_bfloat16* k_base = Kr + static_cast<std::size_t>(head) * seq * IV_FA_D;
  const __nv_bfloat16* v_base = QKV + 2u * static_cast<std::size_t>(hidden) + head * IV_FA_D;
  const std::uint32_t warp = threadIdx.x >> 5, lane = threadIdx.x & 31u;
  const std::uint32_t group = lane >> 2, quad = lane & 3u;
  const std::uint32_t r0 = blockIdx.x * IV_FA_BM + warp * 16u + group, r1 = r0 + 8u;

  unsigned int qa[4][4];
#pragma unroll
  for (int ks = 0; ks < 4; ++ks) {
    const std::uint32_t c0 = ks * 16u + quad * 2u, c1 = c0 + 8u;
    qa[ks][0] = (r0 < seq)
                    ? *reinterpret_cast<const unsigned int*>(q_base + static_cast<std::size_t>(r0) * IV_FA_D + c0)
                    : 0u;
    qa[ks][1] = (r1 < seq)
                    ? *reinterpret_cast<const unsigned int*>(q_base + static_cast<std::size_t>(r1) * IV_FA_D + c0)
                    : 0u;
    qa[ks][2] = (r0 < seq)
                    ? *reinterpret_cast<const unsigned int*>(q_base + static_cast<std::size_t>(r0) * IV_FA_D + c1)
                    : 0u;
    qa[ks][3] = (r1 < seq)
                    ? *reinterpret_cast<const unsigned int*>(q_base + static_cast<std::size_t>(r1) * IV_FA_D + c1)
                    : 0u;
  }

  const float scale_log2 = 0.125f * 1.4426950408889634f;  // (1 / sqrt(64)) * log2(e)
  float m0 = -INFINITY, m1 = -INFINITY, l0 = 0.0f, l1 = 0.0f;
  float o[8][4];
#pragma unroll
  for (int i = 0; i < 8; ++i) o[i][0] = o[i][1] = o[i][2] = o[i][3] = 0.0f;

  for (std::uint32_t kv0 = 0; kv0 < seq; kv0 += IV_FA_BN) {
    __syncthreads();
    for (std::uint32_t c = threadIdx.x; c < IV_FA_BN * (IV_FA_D / 8u); c += 128u) {
      const std::uint32_t key = c / (IV_FA_D / 8u), d = (c % (IV_FA_D / 8u)) * 8u;
      uint4 kv = make_uint4(0, 0, 0, 0), vv = make_uint4(0, 0, 0, 0);
      if (kv0 + key < seq) {
        kv = *reinterpret_cast<const uint4*>(k_base + static_cast<std::size_t>(kv0 + key) * IV_FA_D + d);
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
      for (int ks = 0; ks < 4; ++ks) {
        iv_mma_bf16(s[nt], qa[ks], *reinterpret_cast<const unsigned int*>(krow + ks * 16 + quad * 2),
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
    for (int dt = 0; dt < 8; ++dt) {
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
          iv_pack_bf16(s[2 * j][0], s[2 * j][1]),
          iv_pack_bf16(s[2 * j][2], s[2 * j][3]),
          iv_pack_bf16(s[2 * j + 1][0], s[2 * j + 1][1]),
          iv_pack_bf16(s[2 * j + 1][2], s[2 * j + 1][3]),
      };
#pragma unroll
      for (int dt = 0; dt < 8; ++dt) {
        const __nv_bfloat16* vrow = s_vt[dt * 8 + group];
        iv_mma_bf16(o[dt], pa, *reinterpret_cast<const unsigned int*>(vrow + j * 16 + quad * 2),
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
  for (int dt = 0; dt < 8; ++dt) {
    const std::uint32_t col = head * IV_FA_D + dt * 8u + quad * 2u;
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

struct InkVisLtCtx {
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

  ~InkVisLtCtx() {
    if (ws) cudaFree(ws);
    if (handle) cublasLtDestroy(handle);
  }
};

InkVisLtCtx& ink_vis_lt_ctx() {
  static InkVisLtCtx ctx;
  return ctx;
}

}  // namespace

void launch_inkling_vis_pad_patchify(const std::uint8_t* d_rgb, void* d_patches_bf16,
                                     std::uint32_t orig_w, std::uint32_t orig_h,
                                     std::uint32_t grid_rows, std::uint32_t grid_cols,
                                     void* stream) {
  const std::uint32_t n_patches = grid_rows * grid_cols * 4u;
  if (n_patches == 0u) return;
  auto s = static_cast<cudaStream_t>(stream);
  inkling_vis_pad_patchify_kernel<<<n_patches, 256, 0, s>>>(
      d_rgb, static_cast<__nv_bfloat16*>(d_patches_bf16), orig_w, orig_h, grid_rows, grid_cols);
}

void launch_inkling_vis_assemble_cls_pos_rope(const void* patch_emb_bf16, const void* pos_embed_bf16,
                                              const void* cls_embed_bf16, void* seq_out_bf16,
                                              void* cos_out_bf16, void* sin_out_bf16,
                                              std::uint32_t grid_n, std::uint32_t grid_rows,
                                              std::uint32_t grid_cols, std::uint32_t hidden_size,
                                              void* stream) {
  const std::uint32_t seq = grid_rows * grid_cols * 4u + 1u;
  auto s = static_cast<cudaStream_t>(stream);
  inkling_vis_assemble_cls_pos_kernel<<<seq, 256, 0, s>>>(
      static_cast<const __nv_bfloat16*>(patch_emb_bf16),
      static_cast<const __nv_bfloat16*>(pos_embed_bf16),
      static_cast<const __nv_bfloat16*>(cls_embed_bf16),
      static_cast<__nv_bfloat16*>(seq_out_bf16), grid_n, grid_rows, grid_cols, hidden_size);
  inkling_vis_rope_cossin_kernel<<<seq, 32, 0, s>>>(
      static_cast<__nv_bfloat16*>(cos_out_bf16), static_cast<__nv_bfloat16*>(sin_out_bf16),
      grid_rows, grid_cols);
}

bool launch_inkling_vis_gemm(const void* a_bf16, const void* b_bf16, const void* bias_bf16,
                             void* c_bf16, std::uint32_t M, std::uint32_t N, std::uint32_t K,
                             void* stream) {
  auto& ctx = ink_vis_lt_ctx();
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
  const std::size_t ws_lim = InkVisLtCtx::kWs;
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
                         c_bf16, lc, &heur.algo, ctx.ws, InkVisLtCtx::kWs, s) ==
          CUBLAS_STATUS_SUCCESS);
  }
  cleanup();
  return ok;
}

void launch_inkling_vis_layernorm(const void* src_bf16, void* dst_bf16, const void* w_bf16,
                                  const void* b_bf16, std::uint32_t rows, std::uint32_t dim,
                                  float eps, void* stream) {
  if (rows == 0u) return;
  auto s = static_cast<cudaStream_t>(stream);
  inkling_vis_layernorm_kernel<<<rows, 256, 0, s>>>(
      static_cast<const __nv_bfloat16*>(src_bf16), static_cast<__nv_bfloat16*>(dst_bf16),
      static_cast<const __nv_bfloat16*>(w_bf16), static_cast<const __nv_bfloat16*>(b_bf16), rows,
      dim, eps);
}

void launch_inkling_vis_rope_flash_attn_d64(const void* qkv_bf16, void* qr_bf16, void* kr_bf16,
                                            const void* rope_cos_bf16, const void* rope_sin_bf16,
                                            void* out_bf16, std::uint32_t seq,
                                            std::uint32_t num_heads, void* stream) {
  if (seq == 0u) return;
  auto s = static_cast<cudaStream_t>(stream);
  dim3 grd_r((seq * 32u + 255u) / 256u, num_heads);
  inkling_vis_rope_deinterleave_kernel<<<grd_r, 256, 0, s>>>(
      static_cast<const __nv_bfloat16*>(qkv_bf16), static_cast<__nv_bfloat16*>(qr_bf16),
      static_cast<__nv_bfloat16*>(kr_bf16), static_cast<const __nv_bfloat16*>(rope_cos_bf16),
      static_cast<const __nv_bfloat16*>(rope_sin_bf16), seq, num_heads);
  dim3 grd_fa((seq + IV_FA_BM - 1u) / IV_FA_BM, num_heads);
  inkling_vis_flash_attn_d64_kernel<<<grd_fa, 128, 0, s>>>(
      static_cast<const __nv_bfloat16*>(qr_bf16), static_cast<const __nv_bfloat16*>(kr_bf16),
      static_cast<const __nv_bfloat16*>(qkv_bf16), static_cast<__nv_bfloat16*>(out_bf16), seq,
      num_heads);
}

void launch_inkling_vis_layerscale_add(void* dst_bf16, const void* delta_bf16,
                                       const void* gamma_bf16, std::uint32_t rows,
                                       std::uint32_t dim, void* stream) {
  const std::uint32_t total = rows * dim;
  if (total == 0u) return;
  auto s = static_cast<cudaStream_t>(stream);
  inkling_vis_layerscale_add_kernel<<<(total + 255u) / 256u, 256, 0, s>>>(
      static_cast<__nv_bfloat16*>(dst_bf16), static_cast<const __nv_bfloat16*>(delta_bf16),
      static_cast<const __nv_bfloat16*>(gamma_bf16), rows, dim);
}

void launch_inkling_vis_gelu_exact(void* x_bf16, std::uint32_t n_elems, void* stream) {
  if (n_elems == 0u) return;
  auto s = static_cast<cudaStream_t>(stream);
  inkling_vis_gelu_exact_kernel<<<(n_elems + 255u) / 256u, 256, 0, s>>>(
      static_cast<__nv_bfloat16*>(x_bf16), n_elems);
}

}  // namespace glitter::inkling
