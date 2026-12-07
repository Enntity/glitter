#include "kernels_inkling.hpp"

#include <cmath>
#include <cuda_bf16.h>
#include <cuda_fp8.h>
#include <cuda_runtime.h>

#include "kernels/dflash2_conv.cu"
#define DF2_SEL_CONF 1
#include "kernels/dflash2_candidate_selector.cu"

namespace glitter::inkling {

namespace {

// Load-time per-row BF16 -> FP8 E4M3 quantization (1 block per output row).
__global__ void fp8_quantize_rows_kernel(const __nv_bfloat16* __restrict__ w,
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

// High-bandwidth tiled FP8 E4M3 weight x BF16 activations (up to 8 rows per block-y tile).
// Reads each FP8 weight byte ONCE across up to 8 rows using 16-byte vectorized loads and SMEM A-staging!
constexpr std::uint32_t kFp8RowTile = 8u;
constexpr std::uint32_t kFp8KTile = 512u;

__global__ void fp8_linear_bf16_kernel(const __nv_bfloat16* __restrict__ A,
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
    // Stage [mr, kt] of A into SMEM (uint4 = 8 BF16 per load)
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
      // Each lane processes 16 elements per step (32 lanes * 16 = 512 elements = 1 full kFp8KTile!)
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

// Small-M BF16 x BF16 linear (for exact BF16 candidate_selector.hidden_projection [256, 2304])
__global__ void bf16_linear_small_m_kernel(const __nv_bfloat16* __restrict__ A,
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

__global__ void dflash2_rms_norm_kernel(const __nv_bfloat16* __restrict__ x,
                                        const __nv_bfloat16* __restrict__ w,
                                        __nv_bfloat16* __restrict__ y, std::uint32_t rows,
                                        std::uint32_t dim, float eps) {
  const std::uint32_t r = blockIdx.x;
  if (r >= rows) return;
  const auto* xr = x + static_cast<std::size_t>(r) * dim;
  auto* yr = y + static_cast<std::size_t>(r) * dim;
  float ss = 0.0f;
  for (std::uint32_t c = threadIdx.x; c < dim; c += blockDim.x) {
    const float v = __bfloat162float(xr[c]);
    ss = fmaf(v, v, ss);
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
  for (std::uint32_t c = threadIdx.x; c < dim; c += blockDim.x) {
    yr[c] = __float2bfloat16(__bfloat162float(xr[c]) * inv * __bfloat162float(w[c]));
  }
}

__global__ void dflash2_rope_neox_kernel(__nv_bfloat16* __restrict__ q,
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
  const float freq = powf(theta, -2.0f * static_cast<float>(j) / static_cast<float>(head_dim));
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

__global__ void dflash2_ring_kv_write_kernel(const __nv_bfloat16* __restrict__ k_in,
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

// Split-K Shared-KV Non-causal GQA Attention for DFlash2 (gamma=8, nq=32, nkv=8, hd=128).
// Each CTA owns one (kv_head, split) and shares EVERY K/V ring load across ALL 4 GQA heads AND
// ALL 8 gamma rows (32x KV bandwidth reduction!).
// Grid: (nkv=8, splits=8, 1), Block: 256 threads (8 warps, warp w owns gamma row qr = w).
constexpr std::uint32_t kDfAttnSplits = 8u;
constexpr std::uint32_t kDfKvTile = 16u;

__global__ void dflash2_bidir_attn_split_kernel(const __nv_bfloat16* __restrict__ Q,
                                                const __nv_bfloat16* __restrict__ K_ring,
                                                const __nv_bfloat16* __restrict__ V_ring,
                                                const __nv_bfloat16* __restrict__ K_noise,
                                                const __nv_bfloat16* __restrict__ V_noise,
                                                float* __restrict__ partials,
                                                const std::uint32_t* __restrict__ d_ctx_ring_info,
                                                std::uint32_t gamma, std::uint32_t ring_cap,
                                                std::uint32_t nq, std::uint32_t nkv,
                                                std::uint32_t head_dim) {
  const std::uint32_t kvh = blockIdx.x;
  const std::uint32_t sp = blockIdx.y;
  const std::uint32_t splits = gridDim.y;
  const std::uint32_t qr = threadIdx.x >> 5;   // 0..7 (gamma row)
  const std::uint32_t lane = threadIdx.x & 31; // 0..31 (4 dims/lane = 128 dims)
  const std::uint32_t group = nq / nkv;        // 4
  const std::uint32_t kv_dim = nkv * head_dim;
  const float inv_sqrt_d = rsqrtf(static_cast<float>(head_dim));

  const std::uint32_t ctx_start = d_ctx_ring_info[0];
  const std::uint32_t ctx_count = d_ctx_ring_info[1];
  const std::uint32_t total_kv = ctx_count + gamma;
  const std::uint32_t per_sp = (total_kv + splits - 1u) / splits;
  const std::uint32_t t0 = sp * per_sp;
  const std::uint32_t t1 = (t0 + per_sp < total_kv) ? (t0 + per_sp) : total_kv;

  // partials[((qr * nq + qh) * splits + sp) * (head_dim + 2)]: m, l, o[head_dim]
  if (t0 >= t1) {
    if (qr < gamma && lane == 0) {
      for (std::uint32_t g = 0; g < group; ++g) {
        const std::uint32_t qh = kvh * group + g;
        float* out = partials +
                     ((static_cast<std::size_t>(qr) * nq + qh) * splits + sp) * (head_dim + 2u);
        out[0] = -1e30f;
        out[1] = 0.0f;
      }
    }
    return;
  }

  // Load this warp's 4 GQA query heads (each lane holds 4 dims -> 16 regs total!)
  float q0[4], q1[4], q2[4], q3[4];
  float m_i[4], l_i[4];
  float o0[4], o1[4], o2[4], o3[4];
#pragma unroll
  for (std::uint32_t g = 0; g < 4u; ++g) {
    m_i[g] = -1e30f;
    l_i[g] = 0.0f;
    o0[g] = 0.0f;
    o1[g] = 0.0f;
    o2[g] = 0.0f;
    o3[g] = 0.0f;
    if (qr < gamma && g < group) {
      const std::uint32_t qh = kvh * group + g;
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

  const std::uint32_t load_tok = threadIdx.x >> 4;        // 0..15
  const std::uint32_t load_col = (threadIdx.x & 15u) * 8u; // 0..120 (8 BF16 per uint4!)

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
        const uint2 kraw = *reinterpret_cast<const uint2*>(&s_K[tk][lane * 4u]);
        const float2 kf0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&kraw.x));
        const float2 kf1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&kraw.y));
        const uint2 vraw = *reinterpret_cast<const uint2*>(&s_V[tk][lane * 4u]);
        const float2 vf0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&vraw.x));
        const float2 vf1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&vraw.y));
#pragma unroll
        for (std::uint32_t g = 0; g < 4u; ++g) {
          if (g >= group) break;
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
      if (g >= group) break;
      const std::uint32_t qh = kvh * group + g;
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

__global__ void dflash2_bidir_attn_combine_kernel(const float* __restrict__ partials,
                                                  __nv_bfloat16* __restrict__ Out,
                                                  std::uint32_t nq, std::uint32_t splits,
                                                  std::uint32_t head_dim) {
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

__global__ void dflash2_silu_mul_kernel(const __nv_bfloat16* __restrict__ gate,
                                        const __nv_bfloat16* __restrict__ up,
                                        __nv_bfloat16* __restrict__ out, std::uint32_t total) {
  const std::uint32_t i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= total) return;
  const float g = __bfloat162float(gate[i]);
  const float u = __bfloat162float(up[i]);
  out[i] = __float2bfloat16((g / (1.0f + __expf(-g))) * u);
}

__global__ void dflash2_res_add_kernel(__nv_bfloat16* __restrict__ dst,
                                       const __nv_bfloat16* __restrict__ add,
                                       std::uint32_t total) {
  const std::uint32_t i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= total) return;
  dst[i] = __float2bfloat16(__bfloat162float(dst[i]) + __bfloat162float(add[i]));
}

}  // namespace

void launch_fp8_quantize_rows(const void* w_bf16, void* w_fp8, float* row_scales,
                              std::uint32_t N, std::uint32_t K, void* stream) {
  if (N == 0 || K == 0) return;
  auto s = static_cast<cudaStream_t>(stream);
  fp8_quantize_rows_kernel<<<N, 256, 0, s>>>(static_cast<const __nv_bfloat16*>(w_bf16),
                                             static_cast<unsigned char*>(w_fp8), row_scales, N, K);
}

void launch_fp8_linear_bf16(const void* x_bf16, const void* w_fp8, const float* row_scales,
                            void* out_bf16, std::uint32_t rows, std::uint32_t N, std::uint32_t K,
                            void* stream) {
  if (rows == 0 || N == 0 || K == 0) return;
  auto s = static_cast<cudaStream_t>(stream);
  dim3 grid((N + 7u) / 8u, (rows + kFp8RowTile - 1u) / kFp8RowTile, 1u);
  fp8_linear_bf16_kernel<<<grid, 256, 0, s>>>(static_cast<const __nv_bfloat16*>(x_bf16),
                                              static_cast<const unsigned char*>(w_fp8), row_scales,
                                              static_cast<__nv_bfloat16*>(out_bf16), rows, N, K);
}

void launch_bf16_linear_small_m(const void* x_bf16, const void* w_bf16, void* out_bf16,
                                std::uint32_t rows, std::uint32_t N, std::uint32_t K,
                                void* stream) {
  if (rows == 0 || N == 0 || K == 0) return;
  auto s = static_cast<cudaStream_t>(stream);
  dim3 grid((N + 7u) / 8u, (rows + kFp8RowTile - 1u) / kFp8RowTile, 1u);
  bf16_linear_small_m_kernel<<<grid, 256, 0, s>>>(static_cast<const __nv_bfloat16*>(x_bf16),
                                                  static_cast<const __nv_bfloat16*>(w_bf16),
                                                  static_cast<__nv_bfloat16*>(out_bf16), rows, N,
                                                  K);
}

void launch_dflash2_rms_norm(const void* x_bf16, const void* w_bf16, void* y_bf16,
                             std::uint32_t rows, std::uint32_t dim, float eps, void* stream) {
  if (rows == 0 || dim == 0) return;
  auto s = static_cast<cudaStream_t>(stream);
  const std::uint32_t threads = (dim <= 128u) ? 128u : 256u;
  dflash2_rms_norm_kernel<<<rows, threads, 0, s>>>(static_cast<const __nv_bfloat16*>(x_bf16),
                                                   static_cast<const __nv_bfloat16*>(w_bf16),
                                                   static_cast<__nv_bfloat16*>(y_bf16), rows, dim,
                                                   eps);
}

void launch_dflash2_conv(const void* x_bf16, const void* delta_bf16, const void* base_bf16,
                         void* y_bf16, std::uint32_t gamma, std::uint32_t hidden,
                         std::uint32_t group_size, std::uint32_t num_groups, std::uint32_t taps,
                         void* stream) {
  if (gamma == 0 || hidden == 0) return;
  auto s = static_cast<cudaStream_t>(stream);
  const std::uint32_t total = gamma * hidden;
  dim3 grid((total + 255u) / 256u, 1u, 1u);
  dflash2_grouped_dynamic_causal_conv<<<grid, 256, 0, s>>>(
      static_cast<__nv_bfloat16*>(y_bf16), static_cast<const __nv_bfloat16*>(x_bf16),
      static_cast<const __nv_bfloat16*>(delta_bf16), static_cast<const __nv_bfloat16*>(base_bf16),
      gamma, hidden, group_size, num_groups, taps);
}

void launch_dflash2_rope_neox(void* q_bf16, void* k_bf16, const std::uint32_t* d_pos,
                              std::uint32_t rows, std::uint32_t nq, std::uint32_t nkv,
                              std::uint32_t head_dim, float theta, void* stream) {
  const std::uint32_t max_h = (nq > nkv) ? nq : nkv;
  if (rows == 0 || max_h == 0) return;
  auto s = static_cast<cudaStream_t>(stream);
  dim3 grid(max_h, rows, 1u);
  dflash2_rope_neox_kernel<<<grid, head_dim / 2u, 0, s>>>(
      static_cast<__nv_bfloat16*>(q_bf16), static_cast<__nv_bfloat16*>(k_bf16), d_pos, rows, nq,
      nkv, head_dim, theta);
}

void launch_dflash2_ring_kv_write(const void* k_bf16, const void* v_bf16, void* k_ring,
                                  void* v_ring, const std::uint32_t* d_slots, std::uint32_t rows,
                                  std::uint32_t kv_dim, void* stream) {
  if (rows == 0 || kv_dim == 0) return;
  auto s = static_cast<cudaStream_t>(stream);
  dflash2_ring_kv_write_kernel<<<rows, 128, 0, s>>>(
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
  dim3 sgrid(nkv, kDfAttnSplits, 1u);
  dflash2_bidir_attn_split_kernel<<<sgrid, 256, 0, s>>>(
      static_cast<const __nv_bfloat16*>(q_bf16), static_cast<const __nv_bfloat16*>(k_ring),
      static_cast<const __nv_bfloat16*>(v_ring), static_cast<const __nv_bfloat16*>(k_noise),
      static_cast<const __nv_bfloat16*>(v_noise), partials_f32, d_ctx_ring_info, gamma, ring_cap,
      nq, nkv, head_dim);
  dim3 cgrid(nq, gamma, 1u);
  dflash2_bidir_attn_combine_kernel<<<cgrid, head_dim, 0, s>>>(
      partials_f32, static_cast<__nv_bfloat16*>(out_bf16), nq, kDfAttnSplits, head_dim);
}

void launch_dflash2_silu_mul(const void* gate_bf16, const void* up_bf16, void* out_bf16,
                             std::uint32_t total_elems, void* stream) {
  if (total_elems == 0) return;
  auto s = static_cast<cudaStream_t>(stream);
  dflash2_silu_mul_kernel<<<(total_elems + 255u) / 256u, 256, 0, s>>>(
      static_cast<const __nv_bfloat16*>(gate_bf16), static_cast<const __nv_bfloat16*>(up_bf16),
      static_cast<__nv_bfloat16*>(out_bf16), total_elems);
}

void launch_dflash2_res_add(void* dst_bf16, const void* add_bf16, std::uint32_t total_elems,
                            void* stream) {
  if (total_elems == 0) return;
  auto s = static_cast<cudaStream_t>(stream);
  dflash2_res_add_kernel<<<(total_elems + 255u) / 256u, 256, 0, s>>>(
      static_cast<__nv_bfloat16*>(dst_bf16), static_cast<const __nv_bfloat16*>(add_bf16),
      total_elems);
}

void launch_dflash2_candidate_selector(const void* logits_bf16, const void* proj_hidden_bf16,
                                       const void* pred_cb_bf16, const void* succ_cb_bf16,
                                       std::uint32_t* d_out_tokens, const std::uint32_t* d_anchor,
                                       std::uint32_t gamma, std::uint32_t vocab_stride,
                                       std::uint32_t rank, std::uint32_t top_k,
                                       std::uint32_t* d_scratch, void* stream) {
  auto s = static_cast<cudaStream_t>(stream);
  dim3 grid(DF2_SEL_MAX_SPLITS, gamma, 1u);
  dflash2_candidate_selector<<<grid, DF2_SEL_THREADS, 0, s>>>(
      static_cast<const __nv_bfloat16*>(logits_bf16),
      static_cast<const __nv_bfloat16*>(proj_hidden_bf16),
      static_cast<const __nv_bfloat16*>(pred_cb_bf16),
      static_cast<const __nv_bfloat16*>(succ_cb_bf16), d_out_tokens, d_anchor, nullptr, gamma,
      vocab_stride, rank, top_k, 0xFFFFFFFFu, 0xFFFFFFFFu, 0xFFFFFFFFu, 0xFFFFFFFFu, d_scratch);
}

}  // namespace glitter::inkling
