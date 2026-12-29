#include "kernels_flashhead.hpp"

#include <cublasLt.h>
#include <cublas_v2.h>
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_fp8.h>
#include <cuda_runtime.h>
#include <math.h>
#include <stdint.h>

#include <algorithm>
#include <cstdio>
#include <limits>
#include <mutex>
#include <utility>
#include <vector>

namespace glitter::kernels::flashhead {

namespace {

cublasHandle_t g_cublas = nullptr;

// ---------------------------------------------------------------------------
// SM121 cuBLASLt NVFP4 (`CUDA_R_4F_E2M1` + `VEC16_UE4M3`) engine
// ---------------------------------------------------------------------------
constexpr std::size_t kFhCublasLtWorkspaceBytes = 32ull * 1024ull * 1024ull;
constexpr int kFhMaxHeuristicAlgos = 8;

inline std::size_t fh_align256(std::size_t x) { return (x + 255ull) & ~255ull; }

struct FhNvfp4Problem {
  cublasLtMatmulDesc_t desc{nullptr};
  cublasLtMatrixLayout_t la{nullptr};
  cublasLtMatrixLayout_t lb{nullptr};
  cublasLtMatrixLayout_t ld{nullptr};

  ~FhNvfp4Problem() {
    if (ld) cublasLtMatrixLayoutDestroy(ld);
    if (lb) cublasLtMatrixLayoutDestroy(lb);
    if (la) cublasLtMatrixLayoutDestroy(la);
    if (desc) cublasLtMatmulDescDestroy(desc);
  }

  bool init(std::uint32_t m, std::uint32_t n, std::uint32_t k, const void* w_sf,
            const void* act_sf) {
    if (cublasLtMatmulDescCreate(&desc, CUBLAS_COMPUTE_32F, CUDA_R_32F) != CUBLAS_STATUS_SUCCESS) {
      return false;
    }
    const cublasOperation_t ta = CUBLAS_OP_T;
    const cublasOperation_t tb = CUBLAS_OP_N;
    const cublasLtMatmulMatrixScale_t mode = CUBLASLT_MATMUL_MATRIX_SCALE_VEC16_UE4M3;
    if (cublasLtMatmulDescSetAttribute(desc, CUBLASLT_MATMUL_DESC_TRANSA, &ta, sizeof(ta)) !=
            CUBLAS_STATUS_SUCCESS ||
        cublasLtMatmulDescSetAttribute(desc, CUBLASLT_MATMUL_DESC_TRANSB, &tb, sizeof(tb)) !=
            CUBLAS_STATUS_SUCCESS ||
        cublasLtMatmulDescSetAttribute(desc, CUBLASLT_MATMUL_DESC_A_SCALE_MODE, &mode,
                                       sizeof(mode)) != CUBLAS_STATUS_SUCCESS ||
        cublasLtMatmulDescSetAttribute(desc, CUBLASLT_MATMUL_DESC_B_SCALE_MODE, &mode,
                                       sizeof(mode)) != CUBLAS_STATUS_SUCCESS ||
        cublasLtMatmulDescSetAttribute(desc, CUBLASLT_MATMUL_DESC_A_SCALE_POINTER, &w_sf,
                                       sizeof(w_sf)) != CUBLAS_STATUS_SUCCESS ||
        cublasLtMatmulDescSetAttribute(desc, CUBLASLT_MATMUL_DESC_B_SCALE_POINTER, &act_sf,
                                       sizeof(act_sf)) != CUBLAS_STATUS_SUCCESS) {
      return false;
    }
    if (cublasLtMatrixLayoutCreate(&la, CUDA_R_4F_E2M1, k, n, k) != CUBLAS_STATUS_SUCCESS ||
        cublasLtMatrixLayoutCreate(&lb, CUDA_R_4F_E2M1, k, m, k) != CUBLAS_STATUS_SUCCESS ||
        cublasLtMatrixLayoutCreate(&ld, CUDA_R_16BF, n, m, n) != CUBLAS_STATUS_SUCCESS) {
      return false;
    }
    return true;
  }
};

struct FhAlgoKey {
  std::uint32_t m;
  std::uint32_t n;
  std::uint32_t k;
  bool operator==(const FhAlgoKey& o) const { return m == o.m && n == o.n && k == o.k; }
};

struct FhCublasLtCtx {
  std::mutex mu;
  bool initialized{false};
  bool ok{false};
  cublasLtHandle_t handle{nullptr};
  void* workspace{nullptr};
  std::vector<std::pair<FhAlgoKey, cublasLtMatmulAlgo_t>> cache;

  bool ensure_init() {
    std::lock_guard<std::mutex> lk(mu);
    if (initialized) return ok;
    initialized = true;
    if (cublasLtCreate(&handle) != CUBLAS_STATUS_SUCCESS) {
      handle = nullptr;
      return false;
    }
    if (cudaMalloc(&workspace, kFhCublasLtWorkspaceBytes) != cudaSuccess) {
      cublasLtDestroy(handle);
      handle = nullptr;
      workspace = nullptr;
      return false;
    }
    ok = true;
    return true;
  }

  ~FhCublasLtCtx() {
    if (workspace) cudaFree(workspace);
    if (handle) cublasLtDestroy(handle);
  }
};

FhCublasLtCtx& fh_lt_ctx() {
  static FhCublasLtCtx ctx;
  return ctx;
}

cublasStatus_t fh_run_matmul(FhCublasLtCtx& ctx, const FhNvfp4Problem& p,
                             const cublasLtMatmulAlgo_t& algo, float alpha, const void* w_fp4,
                             const void* act_fp4, void* out_bf16, cudaStream_t s) {
  const float beta = 0.0f;
  return cublasLtMatmul(ctx.handle, p.desc, &alpha, w_fp4, p.la, act_fp4, p.lb, &beta, out_bf16,
                        p.ld, out_bf16, p.ld, &algo, ctx.workspace, kFhCublasLtWorkspaceBytes, s);
}

int fh_get_heuristics(FhCublasLtCtx& ctx, const FhNvfp4Problem& p,
                      cublasLtMatmulHeuristicResult_t out[kFhMaxHeuristicAlgos]) {
  cublasLtMatmulPreference_t pref = nullptr;
  if (cublasLtMatmulPreferenceCreate(&pref) != CUBLAS_STATUS_SUCCESS) return 0;
  const std::size_t ws = kFhCublasLtWorkspaceBytes;
  (void)cublasLtMatmulPreferenceSetAttribute(pref, CUBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES, &ws,
                                             sizeof(ws));
  int returned = 0;
  const cublasStatus_t st = cublasLtMatmulAlgoGetHeuristic(
      ctx.handle, p.desc, p.la, p.lb, p.ld, p.ld, pref, kFhMaxHeuristicAlgos, out, &returned);
  cublasLtMatmulPreferenceDestroy(pref);
  if (st != CUBLAS_STATUS_SUCCESS || returned <= 0) return 0;
  return std::min(returned, kFhMaxHeuristicAlgos);
}

bool fh_select_best_algo(FhCublasLtCtx& ctx, const FhNvfp4Problem& p, FhAlgoKey key, float alpha,
                         const void* w_fp4, const void* act_fp4, void* out_bf16, cudaStream_t s,
                         cublasLtMatmulAlgo_t& out_algo) {
  {
    std::lock_guard<std::mutex> lk(ctx.mu);
    for (const auto& entry : ctx.cache) {
      if (entry.first == key) {
        out_algo = entry.second;
        return true;
      }
    }
  }
  cublasLtMatmulHeuristicResult_t cands[kFhMaxHeuristicAlgos]{};
  const int n_cands = fh_get_heuristics(ctx, p, cands);
  if (n_cands <= 0) return false;

  cublasLtMatmulAlgo_t best = cands[0].algo;
  float best_ms = std::numeric_limits<float>::infinity();
  bool any_ok = false;

  cudaEvent_t e0 = nullptr, e1 = nullptr;
  if (cudaEventCreate(&e0) == cudaSuccess && cudaEventCreate(&e1) == cudaSuccess) {
    for (int i = 0; i < n_cands; ++i) {
      if (fh_run_matmul(ctx, p, cands[i].algo, alpha, w_fp4, act_fp4, out_bf16, s) !=
          CUBLAS_STATUS_SUCCESS) {
        continue;
      }
      any_ok = true;
      (void)fh_run_matmul(ctx, p, cands[i].algo, alpha, w_fp4, act_fp4, out_bf16, s);
      (void)cudaEventRecord(e0, s);
      for (int t = 0; t < 5; ++t) {
        (void)fh_run_matmul(ctx, p, cands[i].algo, alpha, w_fp4, act_fp4, out_bf16, s);
      }
      (void)cudaEventRecord(e1, s);
      if (cudaEventSynchronize(e1) == cudaSuccess) {
        float ms = 0.0f;
        if (cudaEventElapsedTime(&ms, e0, e1) == cudaSuccess && ms < best_ms) {
          best_ms = ms;
          best = cands[i].algo;
        }
      }
    }
  }
  if (e0) cudaEventDestroy(e0);
  if (e1) cudaEventDestroy(e1);
  if (!any_ok) return false;

  {
    std::lock_guard<std::mutex> lk(ctx.mu);
    bool exists = false;
    for (const auto& entry : ctx.cache) {
      if (entry.first == key) {
        exists = true;
        break;
      }
    }
    if (!exists) ctx.cache.emplace_back(key, best);
  }
  out_algo = best;
  return true;
}

__device__ __forceinline__ size_t fh_sf_swz(unsigned int r, unsigned int kb, unsigned int k_pad) {
  return ((static_cast<size_t>(r >> 7) * (k_pad >> 2) + (kb >> 2)) << 9) +
         ((r & 31u) << 4) + (((r >> 5) & 3u) << 2) + (kb & 3u);
}

#if !defined(__CUDA_ARCH__) || __CUDA_ARCH__ < 1200
__device__ __forceinline__ uint8_t fh_float_to_e2m1_fallback(float x) {
  const uint8_t sign = (x < 0.0f) ? 8u : 0u;
  const float ax = fabsf(x);
  uint8_t mag = 7;
  if (ax <= 0.25f) mag = 0;
  else if (ax <= 0.75f) mag = 1;
  else if (ax <= 1.25f) mag = 2;
  else if (ax <= 1.75f) mag = 3;
  else if (ax <= 2.5f) mag = 4;
  else if (ax <= 3.5f) mag = 5;
  else if (ax <= 5.0f) mag = 6;
  return sign | mag;
}
#endif

__device__ __forceinline__ void fh_quant16_pack(const float v[16], float amax, uint8_t& sf_out,
                                                uint2& packed_out) {
  const float sf_f = fminf(amax * (1.0f / 6.0f), 448.0f);
  const __nv_fp8_e4m3 f8(sf_f);
  sf_out = f8.__x;
  const float dec = static_cast<float>(f8);
  const float inv = (dec > 0.0f) ? __frcp_rn(dec) : 0.0f;
  unsigned int p0 = 0u, p1 = 0u;
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1200
#pragma unroll
  for (int k = 0; k < 4; ++k) {
    unsigned int b;
    asm("{ .reg .b8 q; cvt.rn.satfinite.e2m1x2.f32 q, %2, %1; cvt.u32.u8 %0, q; }"
        : "=r"(b)
        : "f"(__fmul_rn(v[2 * k], inv)), "f"(__fmul_rn(v[2 * k + 1], inv)));
    p0 |= b << (8 * k);
  }
#pragma unroll
  for (int k = 0; k < 4; ++k) {
    unsigned int b;
    asm("{ .reg .b8 q; cvt.rn.satfinite.e2m1x2.f32 q, %2, %1; cvt.u32.u8 %0, q; }"
        : "=r"(b)
        : "f"(__fmul_rn(v[8 + 2 * k], inv)), "f"(__fmul_rn(v[8 + 2 * k + 1], inv)));
    p1 |= b << (8 * k);
  }
#else
#pragma unroll
  for (int k = 0; k < 4; ++k) {
    const unsigned int b = fh_float_to_e2m1_fallback(v[2 * k] * inv) |
                           (fh_float_to_e2m1_fallback(v[2 * k + 1] * inv) << 4);
    p0 |= b << (8 * k);
  }
#pragma unroll
  for (int k = 0; k < 4; ++k) {
    const unsigned int b = fh_float_to_e2m1_fallback(v[8 + 2 * k] * inv) |
                           (fh_float_to_e2m1_fallback(v[8 + 2 * k + 1] * inv) << 4);
    p1 |= b << (8 * k);
  }
#endif
  packed_out = make_uint2(p0, p1);
}

__global__ void fh_swizzle_sf_nvfp4_kernel(const uint8_t* __restrict__ src,
                                           uint8_t* __restrict__ dst, unsigned int R,
                                           unsigned int K_blks) {
  const unsigned int r_pad = (R + 127u) & ~127u;
  const unsigned int k_pad = (K_blks + 3u) & ~3u;
  const size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (idx >= static_cast<size_t>(r_pad) * k_pad) return;
  const unsigned int r = static_cast<unsigned int>(idx / k_pad);
  const unsigned int kb = static_cast<unsigned int>(idx % k_pad);
  const uint8_t v = (r < R && kb < K_blks) ? src[static_cast<size_t>(r) * K_blks + kb] : 0u;
  dst[fh_sf_swz(r, kb, k_pad)] = v;
}

__global__ void __launch_bounds__(256)
    fh_quant_fp4_swizzled_kernel(const __nv_bfloat16* __restrict__ x, uint8_t* __restrict__ q,
                                 uint8_t* __restrict__ s_swz, unsigned int rows, unsigned int K) {
  const unsigned int k_blks = K >> 4;
  const unsigned int k_pad = (k_blks + 3u) & ~3u;
  const unsigned int m_pad = (rows + 127u) & ~127u;
  const size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (idx >= static_cast<size_t>(m_pad) * k_pad) return;
  const unsigned int r = static_cast<unsigned int>(idx / k_pad);
  const unsigned int kb = static_cast<unsigned int>(idx % k_pad);
  if (r >= rows || kb >= k_blks) {
    s_swz[fh_sf_swz(r, kb, k_pad)] = 0u;
    return;
  }
  const __nv_bfloat16* p = x + static_cast<size_t>(r) * K + static_cast<size_t>(kb) * 16u;
  const uint4 w0 = reinterpret_cast<const uint4*>(p)[0];
  const uint4 w1 = reinterpret_cast<const uint4*>(p)[1];
  const unsigned int w[8] = {w0.x, w0.y, w0.z, w0.w, w1.x, w1.y, w1.z, w1.w};
  float v[16];
  float amax = 0.0f;
#pragma unroll
  for (int k = 0; k < 8; ++k) {
    v[2 * k] = __uint_as_float(w[k] << 16);
    v[2 * k + 1] = __uint_as_float(w[k] & 0xFFFF0000u);
    amax = fmaxf(amax, fmaxf(fabsf(v[2 * k]), fabsf(v[2 * k + 1])));
  }
  uint8_t sf = 0;
  uint2 pk{};
  fh_quant16_pack(v, amax, sf, pk);
  s_swz[fh_sf_swz(r, kb, k_pad)] = sf;
  reinterpret_cast<uint2*>(q + static_cast<size_t>(r) * (K >> 1))[kb] = pk;
}

__device__ __forceinline__ float b2f(__nv_bfloat16 v) { return __bfloat162float(v); }
__device__ __forceinline__ __nv_bfloat16 f2b(float v) { return __float2bfloat16(v); }

__device__ __forceinline__ float warp_sum(float v) {
#pragma unroll
  for (int o = 16; o > 0; o >>= 1) v += __shfl_down_sync(0xffffffffu, v, o);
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
  const float res = smem[0];
  __syncthreads();
  return res;
}

__global__ void patchify_cat_kernel(const __nv_bfloat16* __restrict__ x,
                                    const __nv_bfloat16* __restrict__ y,
                                    __nv_bfloat16* __restrict__ out, int c_ch, int spatial_len) {
  const int tok = blockIdx.x;
  __nv_bfloat16* dst = out + static_cast<size_t>(tok) * (2 * c_ch);
  for (int c = threadIdx.x; c < c_ch; c += blockDim.x) {
    const size_t src = static_cast<size_t>(c) * spatial_len + tok;
    dst[c] = x[src];
    dst[c_ch + c] = y[src];
  }
}

__global__ void unpatchify_kernel(const __nv_bfloat16* __restrict__ x,
                                  __nv_bfloat16* __restrict__ out, int c_ch, int spatial_len) {
  const int tok = blockIdx.x;
  const __nv_bfloat16* src = x + static_cast<size_t>(tok) * c_ch;
  for (int c = threadIdx.x; c < c_ch; c += blockDim.x) {
    out[static_cast<size_t>(c) * spatial_len + tok] = src[c];
  }
}

__global__ void layernorm_adaln_kernel(const __nv_bfloat16* __restrict__ x,
                                       const __nv_bfloat16* __restrict__ block_mod,
                                       const __nv_bfloat16* __restrict__ t_mod,
                                       __nv_bfloat16* __restrict__ out, int dim, int shift_slot,
                                       int scale_slot, int t_mod_broadcast, float eps) {
  __shared__ float smem[32];
  const int row = blockIdx.x;
  const __nv_bfloat16* xr = x + static_cast<size_t>(row) * dim;
  __nv_bfloat16* yr = out + static_cast<size_t>(row) * dim;

  float sum = 0.0f;
  for (int c = threadIdx.x; c < dim; c += blockDim.x) sum += b2f(xr[c]);
  const float mean = block_sum(sum, smem) / static_cast<float>(dim);

  float vsum = 0.0f;
  for (int c = threadIdx.x; c < dim; c += blockDim.x) {
    const float d = b2f(xr[c]) - mean;
    vsum += d * d;
  }
  const float inv_std = rsqrtf(block_sum(vsum, smem) / static_cast<float>(dim) + eps);

  const __nv_bfloat16* bm_sh = block_mod + static_cast<size_t>(shift_slot) * dim;
  const __nv_bfloat16* bm_sc = block_mod + static_cast<size_t>(scale_slot) * dim;
  const __nv_bfloat16* tm_sh = t_mod + static_cast<size_t>(t_mod_broadcast ? 0 : shift_slot) * dim;
  const __nv_bfloat16* tm_sc = t_mod + static_cast<size_t>(t_mod_broadcast ? 0 : scale_slot) * dim;

  for (int c = threadIdx.x; c < dim; c += blockDim.x) {
    const float n = (b2f(xr[c]) - mean) * inv_std;
    const float sh = b2f(bm_sh[c]) + b2f(tm_sh[c]);
    const float sc = b2f(bm_sc[c]) + b2f(tm_sc[c]);
    yr[c] = f2b(n * (1.0f + sc) + sh);
  }
}

__global__ void layernorm_affine_kernel(const __nv_bfloat16* __restrict__ x,
                                        const __nv_bfloat16* __restrict__ w,
                                        const __nv_bfloat16* __restrict__ b,
                                        __nv_bfloat16* __restrict__ out, int dim, float eps) {
  __shared__ float smem[32];
  const int row = blockIdx.x;
  const __nv_bfloat16* xr = x + static_cast<size_t>(row) * dim;
  __nv_bfloat16* yr = out + static_cast<size_t>(row) * dim;

  float sum = 0.0f;
  for (int c = threadIdx.x; c < dim; c += blockDim.x) sum += b2f(xr[c]);
  const float mean = block_sum(sum, smem) / static_cast<float>(dim);

  float vsum = 0.0f;
  for (int c = threadIdx.x; c < dim; c += blockDim.x) {
    const float d = b2f(xr[c]) - mean;
    vsum += d * d;
  }
  const float inv_std = rsqrtf(block_sum(vsum, smem) / static_cast<float>(dim) + eps);
  for (int c = threadIdx.x; c < dim; c += blockDim.x) {
    yr[c] = f2b(((b2f(xr[c]) - mean) * inv_std) * b2f(w[c]) + b2f(b[c]));
  }
}

__global__ void rmsnorm_plain_kernel(const __nv_bfloat16* __restrict__ x,
                                     const __nv_bfloat16* __restrict__ w,
                                     __nv_bfloat16* __restrict__ out, int dim, float eps) {
  __shared__ float smem[32];
  const int row = blockIdx.x;
  const __nv_bfloat16* xr = x + static_cast<size_t>(row) * dim;
  __nv_bfloat16* yr = out + static_cast<size_t>(row) * dim;

  float sq = 0.0f;
  for (int c = threadIdx.x; c < dim; c += blockDim.x) {
    const float v = b2f(xr[c]);
    sq += v * v;
  }
  const float inv_rms = rsqrtf(block_sum(sq, smem) / static_cast<float>(dim) + eps);
  for (int c = threadIdx.x; c < dim; c += blockDim.x) {
    yr[c] = f2b(b2f(xr[c]) * inv_rms * b2f(w[c]));
  }
}

__global__ void rope3d_apply_kernel(__nv_bfloat16* __restrict__ x, int grid_f, int grid_h,
                                    int grid_w, int num_heads, int head_dim) {
  const int tok = blockIdx.x;
  const int h_idx = blockIdx.y;
  const int pair = threadIdx.x;
  const int half_d = head_dim >> 1;
  if (pair >= half_d) return;

  const int w_pos = tok % grid_w;
  const int rem = tok / grid_w;
  const int h_pos = rem % grid_h;
  const int f_pos = rem / grid_h;
  if (f_pos >= grid_f) return;

  const int c_hw = half_d / 3;
  const int c_f = half_d - 2 * c_hw;
  float angle;
  if (pair < c_f) {
    angle = static_cast<float>(f_pos) / powf(10000.0f, static_cast<float>(pair) / static_cast<float>(c_f));
  } else if (pair < c_f + c_hw) {
    const int k = pair - c_f;
    angle = static_cast<float>(h_pos) / powf(10000.0f, static_cast<float>(k) / static_cast<float>(c_hw));
  } else {
    const int k = pair - c_f - c_hw;
    angle = static_cast<float>(w_pos) / powf(10000.0f, static_cast<float>(k) / static_cast<float>(c_hw));
  }
  const size_t off = (static_cast<size_t>(tok) * num_heads + h_idx) * head_dim + 2 * pair;
  const float xr = b2f(x[off]), xi = b2f(x[off + 1]);
  const float ca = cosf(angle), sa = sinf(angle);
  x[off] = f2b(xr * ca - xi * sa);
  x[off + 1] = f2b(xr * sa + xi * ca);
}

__global__ void sdpa_d128_kernel(const __nv_bfloat16* __restrict__ q,
                                 const __nv_bfloat16* __restrict__ k,
                                 const __nv_bfloat16* __restrict__ v,
                                 __nv_bfloat16* __restrict__ out, int seq_q, int seq_kv,
                                 int num_heads) {
  constexpr int D = 128;
  constexpr int TILE_KV = 16;
  __shared__ __nv_bfloat16 sk[TILE_KV][D];
  __shared__ __nv_bfloat16 sv[TILE_KV][D];

  const int tid = threadIdx.x;
  const int wid = tid >> 5;
  const int lane = tid & 31;
  const int q_row = blockIdx.x * 4 + wid;
  const int h_idx = blockIdx.y;
  const int b_idx = blockIdx.z;

  float qv[4] = {0.0f, 0.0f, 0.0f, 0.0f};
  if (q_row < seq_q) {
    const size_t qo = ((static_cast<size_t>(b_idx) * seq_q + q_row) * num_heads + h_idx) * D + lane * 4;
    qv[0] = b2f(q[qo]);
    qv[1] = b2f(q[qo + 1]);
    qv[2] = b2f(q[qo + 2]);
    qv[3] = b2f(q[qo + 3]);
  }

  constexpr float scale = 0.0883883476f;  // 1 / sqrt(128)
  float m_max = -1e30f;
  float l_sum = 0.0f;
  float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};

  for (int kv0 = 0; kv0 < seq_kv; kv0 += TILE_KV) {
    const int tlen = (kv0 + TILE_KV <= seq_kv) ? TILE_KV : (seq_kv - kv0);
    for (int idx = tid; idx < TILE_KV * D; idx += 128) {
      const int tr = idx / D;
      const int tc = idx % D;
      if (tr < tlen) {
        const size_t kvo = ((static_cast<size_t>(b_idx) * seq_kv + kv0 + tr) * num_heads + h_idx) * D + tc;
        sk[tr][tc] = k[kvo];
        sv[tr][tc] = v[kvo];
      }
    }
    __syncthreads();

    if (q_row < seq_q) {
      for (int t = 0; t < tlen; ++t) {
        float dot = qv[0] * b2f(sk[t][lane * 4]) + qv[1] * b2f(sk[t][lane * 4 + 1]) +
                    qv[2] * b2f(sk[t][lane * 4 + 2]) + qv[3] * b2f(sk[t][lane * 4 + 3]);
#pragma unroll
        for (int o = 16; o > 0; o >>= 1) dot += __shfl_xor_sync(0xffffffffu, dot, o);
        dot *= scale;
        const float nm = fmaxf(m_max, dot);
        const float al = __expf(m_max - nm);
        const float p = __expf(dot - nm);
        acc[0] = acc[0] * al + p * b2f(sv[t][lane * 4]);
        acc[1] = acc[1] * al + p * b2f(sv[t][lane * 4 + 1]);
        acc[2] = acc[2] * al + p * b2f(sv[t][lane * 4 + 2]);
        acc[3] = acc[3] * al + p * b2f(sv[t][lane * 4 + 3]);
        l_sum = l_sum * al + p;
        m_max = nm;
      }
    }
    __syncthreads();
  }

  if (q_row < seq_q) {
    const float inv_l = 1.0f / fmaxf(l_sum, 1e-12f);
    const size_t oo = ((static_cast<size_t>(b_idx) * seq_q + q_row) * num_heads + h_idx) * D + lane * 4;
    out[oo] = f2b(acc[0] * inv_l);
    out[oo + 1] = f2b(acc[1] * inv_l);
    out[oo + 2] = f2b(acc[2] * inv_l);
    out[oo + 3] = f2b(acc[3] * inv_l);
  }
}

__global__ void transpose_kv_kernel(const __nv_bfloat16* __restrict__ k_shd,
                                    const __nv_bfloat16* __restrict__ v_shd,
                                    __nv_bfloat16* __restrict__ k_hsd,
                                    __nv_bfloat16* __restrict__ v_hds, int seq_len, int num_heads,
                                    int head_dim) {
  const int idx = blockIdx.x * blockDim.x + threadIdx.x;
  const int total = seq_len * num_heads * head_dim;
  if (idx >= total) return;
  const int d = idx % head_dim;
  const int rem = idx / head_dim;
  const int h = rem % num_heads;
  const int s = rem / num_heads;
  k_hsd[(static_cast<size_t>(h) * seq_len + s) * head_dim + d] = k_shd[idx];
  v_hds[(static_cast<size_t>(h) * head_dim + d) * seq_len + s] = v_shd[idx];
}

__global__ void softmax_scale_kernel(__nv_bfloat16* __restrict__ scores, int cols, float scale) {
  __shared__ float smem[32];
  __nv_bfloat16* row = scores + static_cast<size_t>(blockIdx.x) * cols;
  float lmax = -1e30f;
  for (int c = threadIdx.x; c < cols; c += blockDim.x) lmax = fmaxf(lmax, b2f(row[c]) * scale);
  const int tid = threadIdx.x;
  const int lane = tid & 31;
  const int wid = tid >> 5;
  float v = lmax;
#pragma unroll
  for (int o = 16; o > 0; o >>= 1) v = fmaxf(v, __shfl_down_sync(0xffffffffu, v, o));
  if (lane == 0) smem[wid] = v;
  __syncthreads();
  const int nw = (blockDim.x + 31) >> 5;
  v = (tid < nw) ? smem[tid] : -1e30f;
  if (wid == 0) {
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) v = fmaxf(v, __shfl_down_sync(0xffffffffu, v, o));
    if (lane == 0) smem[0] = v;
  }
  __syncthreads();
  const float rmax = smem[0];

  float lsum = 0.0f;
  for (int c = threadIdx.x; c < cols; c += blockDim.x) {
    const float e = __expf(b2f(row[c]) * scale - rmax);
    row[c] = f2b(e);
    lsum += e;
  }
  const float inv = 1.0f / fmaxf(block_sum(lsum, smem), 1e-12f);
  for (int c = threadIdx.x; c < cols; c += blockDim.x) row[c] = f2b(b2f(row[c]) * inv);
}

__global__ void split_qkv_bias_kernel(const __nv_bfloat16* __restrict__ qkv,
                                      const __nv_bfloat16* __restrict__ bias,
                                      __nv_bfloat16* __restrict__ q_out,
                                      __nv_bfloat16* __restrict__ k_out,
                                      __nv_bfloat16* __restrict__ v_out, int dim, int total_elems) {
  const int idx = blockIdx.x * blockDim.x + threadIdx.x;
  if (idx >= total_elems) return;
  const int r = idx / dim;
  const int c = idx % dim;
  const size_t base = static_cast<size_t>(r) * (3 * dim);
  q_out[idx] = f2b(b2f(qkv[base + c]) + b2f(bias[c]));
  k_out[idx] = f2b(b2f(qkv[base + dim + c]) + b2f(bias[dim + c]));
  v_out[idx] = f2b(b2f(qkv[base + 2 * dim + c]) + b2f(bias[2 * dim + c]));
}

__global__ void epilogue_kernel(const __nv_bfloat16* __restrict__ gemm_out,
                                const __nv_bfloat16* __restrict__ bias,
                                const __nv_bfloat16* __restrict__ block_mod,
                                const __nv_bfloat16* __restrict__ t_mod,
                                __nv_bfloat16* __restrict__ dst, int cols, int total_elems,
                                int act_mode, int residual_mode, int gate_slot) {
  const int idx = blockIdx.x * blockDim.x + threadIdx.x;
  if (idx >= total_elems) return;
  const int c = idx % cols;
  float v = b2f(gemm_out[idx]) + (bias ? b2f(bias[c]) : 0.0f);
  if (act_mode == 1) {
    const float inner = 0.7978845608f * (v + 0.044715f * v * v * v);
    v = 0.5f * v * (1.0f + tanhf(inner));
  } else if (act_mode == 2) {
    v = fmaxf(v, 0.0f);
  } else if (act_mode == 3) {
    v = v / (1.0f + __expf(-v));
  }
  if (residual_mode == 0) {
    dst[idx] = f2b(v);
  } else if (residual_mode == 1) {
    dst[idx] = f2b(b2f(dst[idx]) + v);
  } else {
    const size_t go = static_cast<size_t>(gate_slot) * cols + c;
    const float g = b2f(block_mod[go]) + b2f(t_mod[go]);
    dst[idx] = f2b(b2f(dst[idx]) + v * g);
  }
}

__global__ void euler_step_kernel(__nv_bfloat16* __restrict__ noise,
                                  const __nv_bfloat16* __restrict__ flow_pred,
                                  const __nv_bfloat16* __restrict__ next_eps,
                                  const __nv_bfloat16* __restrict__ motion_prefix, float t_cur,
                                  float t_next, int grid_f, int hw_len, int motion_f,
                                  int total_elems, const __nv_bfloat16* __restrict__ way,
                                  PoseHold hold) {
  const int idx = blockIdx.x * blockDim.x + threadIdx.x;
  if (idx >= total_elems) return;
  const int f_stride = grid_f * hw_len;
  const int c = idx / f_stride;
  const int rem = idx % f_stride;
  const int f = rem / hw_len;
  const int hw = rem % hw_len;
  if (f < motion_f) {
    noise[idx] = motion_prefix[(static_cast<size_t>(c) * motion_f + f) * hw_len + hw];
    return;
  }
  float x0 = b2f(noise[idx]) - b2f(flow_pred[idx]) * t_cur;
  // What she is held to goes into the clean prediction, which is re-noised on the SAME schedule as the
  // free samples. Injecting a clean future into the noisy input can cause an early cut.
  const float w = hold.at(f - motion_f);
  if (w > 0.0f) {
    const float pose = way ? b2f(way[idx])
                                : b2f(motion_prefix[(static_cast<size_t>(c) * motion_f + motion_f - 1) * hw_len + hw]);
    x0 += w * (pose - x0);
  }
  const float nxt = (t_next > 0.0f) ? ((1.0f - t_next) * x0 + t_next * b2f(next_eps[idx])) : x0;
  noise[idx] = f2b(nxt);
}

// GPU-native Wav2Vec2 window pack: [50, 9216] FP16 -> first[5*9216] + latter[4*12*9216] BF16.
__global__ void pack_wav2vec_windows_kernel(const __half* __restrict__ w2v_fp16,
                                            __nv_bfloat16* __restrict__ first_bf16,
                                            __nv_bfloat16* __restrict__ latter_bf16) {
  constexpr int kRow = 12 * 768;  // 9216
  constexpr int kFirstTotal = 5 * kRow;
  constexpr int kLatterTotal = 4 * 12 * kRow;
  const int idx = blockIdx.x * blockDim.x + threadIdx.x;
  if (idx < kFirstTotal) {
    const int slot = idx / kRow;
    const int elem = idx % kRow;
    const int src_row = 15 + slot;
    first_bf16[idx] = f2b(__half2float(w2v_fp16[static_cast<size_t>(src_row) * kRow + elem]));
  }
  if (idx < kLatterTotal) {
    const int l = idx / (12 * kRow);
    const int rem = idx % (12 * kRow);
    const int k = rem / kRow;
    const int elem = rem % kRow;
    int src_row = 16 + 8 * l + k;
    if (src_row > 49) src_row = 49;
    latter_bf16[idx] = f2b(__half2float(w2v_fp16[static_cast<size_t>(src_row) * kRow + elem]));
  }
}

__device__ __forceinline__ uint64_t splitmix64(uint64_t x) {
  x += 0x9e3779b97f4a7c15ULL;
  x = (x ^ (x >> 30)) * 0xbf58476d1ce4e5b9ULL;
  x = (x ^ (x >> 27)) * 0x94d049bb133111ebULL;
  return x ^ (x >> 31);
}

__global__ void gaussian_noise_kernel(__nv_bfloat16* __restrict__ out,
                                      const __nv_bfloat16* __restrict__ motion_prefix,
                                      uint64_t seed, int grid_f, int hw_len, int motion_f,
                                      int total_elems) {
  const int idx = blockIdx.x * blockDim.x + threadIdx.x;
  if (idx >= total_elems) return;
  if (motion_prefix != nullptr) {
    const int f_stride = grid_f * hw_len;
    const int c = idx / f_stride;
    const int rem = idx % f_stride;
    const int f = rem / hw_len;
    const int hw = rem % hw_len;
    if (f < motion_f) {
      out[idx] = motion_prefix[(static_cast<size_t>(c) * motion_f + f) * hw_len + hw];
      return;
    }
  }
  const uint64_t h1 = splitmix64(seed ^ (static_cast<uint64_t>(idx) * 0x9e3779b97f4a7c15ULL));
  const uint64_t h2 = splitmix64(h1 ^ 0xd1b54a32d192ed03ULL);
  const float u1 = fmaxf(static_cast<float>((h1 >> 40) & 0xFFFFFFu) * (1.0f / 16777216.0f), 1e-7f);
  const float u2 = static_cast<float>((h2 >> 40) & 0xFFFFFFu) * (1.0f / 16777216.0f);
  const float r = sqrtf(-2.0f * logf(u1));
  out[idx] = f2b(r * cosf(6.28318530718f * u2));
}

__global__ void bf16_to_fp16_kernel(const __nv_bfloat16* __restrict__ src, __half* __restrict__ dst,
                                    int n) {
  const int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i < n) dst[i] = __float2half(b2f(src[i]));
}

__global__ void fp16_to_bf16_kernel(const __half* __restrict__ src, __nv_bfloat16* __restrict__ dst,
                                    int n) {
  const int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i < n) dst[i] = f2b(__half2float(src[i]));
}

__global__ void fp16_nchw_to_rgb_kernel(const __half* __restrict__ src_cthw,
                                        uint8_t* __restrict__ dst_thwc, int frames, int hw_len) {
  const int idx = blockIdx.x * blockDim.x + threadIdx.x;
  const int total = frames * hw_len;
  if (idx >= total) return;
  const int f = idx / hw_len;
  const int hw = idx % hw_len;
  const size_t plane = static_cast<size_t>(frames) * hw_len;
  const size_t pos = static_cast<size_t>(f) * hw_len + hw;
  for (int ch = 0; ch < 3; ++ch) {
    const float v = __half2float(src_cthw[ch * plane + pos]);
    const float u = fminf(fmaxf((v + 1.0f) * 127.5f, 0.0f), 255.0f);
    dst_thwc[static_cast<size_t>(idx) * 3 + ch] = static_cast<uint8_t>(u + 0.5f);
  }
}

__device__ __forceinline__ float srgb_to_lin(float c) {
  return (c > 0.04045f) ? exp2f(2.4f * __log2f((c + 0.055f) * (1.0f / 1.055f))) : (c * (1.0f / 12.92f));
}
__device__ __forceinline__ float lin_to_srgb(float c) {
  c = fmaxf(c, 0.0f);
  return (c > 0.0031308f) ? (1.055f * exp2f(0.41666667f * __log2f(c)) - 0.055f) : (12.92f * c);
}
__device__ __forceinline__ float lab_f(float t) {
  t = fminf(fmaxf(t, 1e-8f), 1.0f);
  return (t > 0.008856f) ? exp2f(0.33333333f * __log2f(t)) : ((903.3f * t + 16.0f) * (1.0f / 116.0f));
}
__device__ __forceinline__ void rgb01_to_lab(float r, float g, float b, float& L, float& a,
                                             float& bv) {
  const float lr = srgb_to_lin(r), lg = srgb_to_lin(g), lb = srgb_to_lin(b);
  const float x = (0.4124564f * lr + 0.3575761f * lg + 0.1804375f * lb) * (1.0f / 0.95047f);
  const float y = (0.2126729f * lr + 0.7151522f * lg + 0.0721750f * lb);
  const float z = (0.0193339f * lr + 0.1191920f * lg + 0.9503041f * lb) * (1.0f / 1.08883f);
  const float fx = lab_f(x), fy = lab_f(y), fz = lab_f(z);
  L = 116.0f * fy - 16.0f;
  a = 500.0f * (fx - fy);
  bv = 200.0f * (fy - fz);
}

// Multi-block Lab stats (grid = (16, frames)) saturates all 48 SMs on GB10!
__global__ void lab_stats_partial_kernel(const __half* __restrict__ cthw,
                                         float* __restrict__ accum_out, int frames, int hw_len) {
  __shared__ float smem[32];
  const int f = blockIdx.y;
  if (f >= frames) return;
  const int parts = gridDim.x;
  const int part = blockIdx.x;
  const int chunk = (hw_len + parts - 1) / parts;
  const int p0 = part * chunk;
  const int p1 = min(p0 + chunk, hw_len);
  const size_t plane = static_cast<size_t>(frames) * hw_len;
  const size_t foff = static_cast<size_t>(f) * hw_len;
  float sL = 0, sa = 0, sb = 0, qL = 0, qa = 0, qb = 0;
  for (int p = p0 + threadIdx.x; p < p1; p += blockDim.x) {
    const float r = fminf(fmaxf((__half2float(cthw[foff + p]) + 1.0f) * 0.5f, 0.0f), 1.0f);
    const float g = fminf(fmaxf((__half2float(cthw[plane + foff + p]) + 1.0f) * 0.5f, 0.0f), 1.0f);
    const float b = fminf(fmaxf((__half2float(cthw[2 * plane + foff + p]) + 1.0f) * 0.5f, 0.0f), 1.0f);
    float L, a, bv;
    rgb01_to_lab(r, g, b, L, a, bv);
    sL += L; sa += a; sb += bv;
    qL += L * L; qa += a * a; qb += bv * bv;
  }
  const float bL = block_sum(sL, smem);
  const float ba = block_sum(sa, smem);
  const float bb = block_sum(sb, smem);
  const float bqL = block_sum(qL, smem);
  const float bqa = block_sum(qa, smem);
  const float bqb = block_sum(qb, smem);
  if (threadIdx.x == 0) {
    atomicAdd(&accum_out[f * 6 + 0], bL);
    atomicAdd(&accum_out[f * 6 + 1], ba);
    atomicAdd(&accum_out[f * 6 + 2], bb);
    atomicAdd(&accum_out[f * 6 + 3], bqL);
    atomicAdd(&accum_out[f * 6 + 4], bqa);
    atomicAdd(&accum_out[f * 6 + 5], bqb);
  }
}

__global__ void lab_stats_finalize_kernel(float* __restrict__ stats, int frames, int hw_len) {
  const int f = threadIdx.x;
  if (f >= frames) return;
  const float inv_n = 1.0f / static_cast<float>(hw_len);
  const float mL = stats[f * 6 + 0] * inv_n;
  const float ma = stats[f * 6 + 1] * inv_n;
  const float mb = stats[f * 6 + 2] * inv_n;
  const float vL = fmaxf(stats[f * 6 + 3] * inv_n - mL * mL, 1e-6f);
  const float va = fmaxf(stats[f * 6 + 4] * inv_n - ma * ma, 1e-6f);
  const float vb = fmaxf(stats[f * 6 + 5] * inv_n - mb * mb, 1e-6f);
  stats[f * 6 + 0] = mL;
  stats[f * 6 + 1] = ma;
  stats[f * 6 + 2] = mb;
  stats[f * 6 + 3] = sqrtf(vL);
  stats[f * 6 + 4] = sqrtf(va);
  stats[f * 6 + 5] = sqrtf(vb);
}

__global__ void lab_match_to_rgb_and_tail9_kernel(const __half* __restrict__ cthw,
                                                  const float* __restrict__ src_stats, float r0m,
                                                  float r1m, float r2m, float r0s, float r1s,
                                                  float r2s, float strength,
                                                  uint8_t* __restrict__ rgb_out,
                                                  __half* __restrict__ tail9_out, int frames,
                                                  int hw_len, const float* __restrict__ from) {
  const int idx = blockIdx.x * blockDim.x + threadIdx.x;
  const int total = frames * hw_len;
  if (idx >= total) return;
  const int f = idx / hw_len;
  const int hw = idx % hw_len;
  const size_t plane = static_cast<size_t>(frames) * hw_len;
  const size_t pos = static_cast<size_t>(f) * hw_len + hw;
  const float r0 = fminf(fmaxf((__half2float(cthw[pos]) + 1.0f) * 0.5f, 0.0f), 1.0f);
  const float g0 = fminf(fmaxf((__half2float(cthw[plane + pos]) + 1.0f) * 0.5f, 0.0f), 1.0f);
  const float b0 = fminf(fmaxf((__half2float(cthw[2 * plane + pos]) + 1.0f) * 0.5f, 0.0f), 1.0f);
  float L, a, bv;
  rgb01_to_lab(r0, g0, b0, L, a, bv);
  const float* st = src_stats + f * 6;
  // Leave the color on screen gradually. A short onset shows 21 frames.
  const float u = from ? fminf((f + 1) * (1.0f / 20.0f), 1.0f) : 1.0f;
  if (u < 1.0f) {
    const float w = 1.0f - u * u * (3.0f - 2.0f * u);
    r0m += w * (from[0] - r0m);
    r1m += w * (from[1] - r1m);
    r2m += w * (from[2] - r2m);
    r0s += w * (from[3] - r0s);
    r1s += w * (from[4] - r1s);
    r2s += w * (from[5] - r2s);
  }
  L = (L - st[0]) * (r0s / fmaxf(st[3], 1e-4f)) + r0m;
  a = (a - st[1]) * (r1s / fmaxf(st[4], 1e-4f)) + r1m;
  bv = (bv - st[2]) * (r2s / fmaxf(st[5], 1e-4f)) + r2m;
  const float fy = (L + 16.0f) * (1.0f / 116.0f);
  const float fx = a * 0.002f + fy;
  const float fz = fy - bv * 0.005f;
  const float fx3 = fx * fx * fx, fy3 = fy * fy * fy, fz3 = fz * fz * fz;
  const float x = ((fx3 > 0.008856f) ? fx3 : ((116.0f * fx - 16.0f) * (1.0f / 903.3f))) * 0.95047f;
  const float y = (L > 7.9996248f) ? fy3 : (L * (1.0f / 903.3f));
  const float z = ((fz3 > 0.008856f) ? fz3 : ((116.0f * fz - 16.0f) * (1.0f / 903.3f))) * 1.08883f;
  const float r1 = fminf(fmaxf(lin_to_srgb(3.2404542f * x - 1.5371385f * y - 0.4985314f * z), 0.0f), 1.0f);
  const float g1 = fminf(fmaxf(lin_to_srgb(-0.9692660f * x + 1.8760108f * y + 0.0415560f * z), 0.0f), 1.0f);
  const float b1 = fminf(fmaxf(lin_to_srgb(0.0556434f * x - 0.2040259f * y + 1.0572252f * z), 0.0f), 1.0f);
  const float inv = 1.0f - strength;
  const float rf = inv * r0 + strength * r1;
  const float gf = inv * g0 + strength * g1;
  const float bf = inv * b0 + strength * b1;
  const size_t rgb_off = static_cast<size_t>(idx) * 3;
  rgb_out[rgb_off + 0] = static_cast<uint8_t>(fminf(fmaxf(rf * 255.0f, 0.0f), 255.0f) + 0.5f);
  rgb_out[rgb_off + 1] = static_cast<uint8_t>(fminf(fmaxf(gf * 255.0f, 0.0f), 255.0f) + 0.5f);
  rgb_out[rgb_off + 2] = static_cast<uint8_t>(fminf(fmaxf(bf * 255.0f, 0.0f), 255.0f) + 0.5f);
  if (tail9_out != nullptr && f >= frames - 9) {
    const int f9 = f - (frames - 9);
    const size_t tplane = static_cast<size_t>(9) * hw_len;
    const size_t tpos = static_cast<size_t>(f9) * hw_len + hw;
    tail9_out[tpos] = __float2half(rf * 2.0f - 1.0f);
    tail9_out[tplane + tpos] = __float2half(gf * 2.0f - 1.0f);
    tail9_out[2 * tplane + tpos] = __float2half(bf * 2.0f - 1.0f);
  }
}

__global__ void lab_match_kernel(__half* __restrict__ cthw, const float* __restrict__ src_stats,
                                 float r0m, float r1m, float r2m, float r0s, float r1s, float r2s,
                                 float strength, int frames, int hw_len) {
  const int idx = blockIdx.x * blockDim.x + threadIdx.x;
  const int total = frames * hw_len;
  if (idx >= total) return;
  const int f = idx / hw_len;
  const int hw = idx % hw_len;
  const size_t plane = static_cast<size_t>(frames) * hw_len;
  const size_t pos = static_cast<size_t>(f) * hw_len + hw;
  const float r0 = fminf(fmaxf((__half2float(cthw[pos]) + 1.0f) * 0.5f, 0.0f), 1.0f);
  const float g0 = fminf(fmaxf((__half2float(cthw[plane + pos]) + 1.0f) * 0.5f, 0.0f), 1.0f);
  const float b0 = fminf(fmaxf((__half2float(cthw[2 * plane + pos]) + 1.0f) * 0.5f, 0.0f), 1.0f);
  float L, a, bv;
  rgb01_to_lab(r0, g0, b0, L, a, bv);
  const float* st = src_stats + f * 6;
  L = (L - st[0]) * (r0s / fmaxf(st[3], 1e-4f)) + r0m;
  a = (a - st[1]) * (r1s / fmaxf(st[4], 1e-4f)) + r1m;
  bv = (bv - st[2]) * (r2s / fmaxf(st[5], 1e-4f)) + r2m;
  const float fy = (L + 16.0f) * (1.0f / 116.0f);
  const float fx = a * 0.002f + fy;
  const float fz = fy - bv * 0.005f;
  const float fx3 = fx * fx * fx, fy3 = fy * fy * fy, fz3 = fz * fz * fz;
  const float x = ((fx3 > 0.008856f) ? fx3 : ((116.0f * fx - 16.0f) * (1.0f / 903.3f))) * 0.95047f;
  const float y = (L > 7.9996248f) ? fy3 : (L * (1.0f / 903.3f));
  const float z = ((fz3 > 0.008856f) ? fz3 : ((116.0f * fz - 16.0f) * (1.0f / 903.3f))) * 1.08883f;
  const float r1 = fminf(fmaxf(lin_to_srgb(3.2404542f * x - 1.5371385f * y - 0.4985314f * z), 0.0f), 1.0f);
  const float g1 = fminf(fmaxf(lin_to_srgb(-0.9692660f * x + 1.8760108f * y + 0.0415560f * z), 0.0f), 1.0f);
  const float b1 = fminf(fmaxf(lin_to_srgb(0.0556434f * x - 0.2040259f * y + 1.0572252f * z), 0.0f), 1.0f);
  const float inv = 1.0f - strength;
  cthw[pos] = __float2half((inv * r0 + strength * r1) * 2.0f - 1.0f);
  cthw[plane + pos] = __float2half((inv * g0 + strength * g1) * 2.0f - 1.0f);
  cthw[2 * plane + pos] = __float2half((inv * b0 + strength * b1) * 2.0f - 1.0f);
}

// ---------------------------------------------------------------------------
// Fused FlashHead DiT kernels (Zero intermediate BF16 round-trips!)
// ---------------------------------------------------------------------------

__global__ void precompute_rope3d_cs_kernel(float2* __restrict__ cs_out, int grid_f, int grid_h,
                                            int grid_w, int half_d) {
  const int tok = blockIdx.x;
  const int pair = threadIdx.x;
  if (pair >= half_d) return;
  const int w_pos = tok % grid_w;
  const int rem = tok / grid_w;
  const int h_pos = rem % grid_h;
  const int f_pos = rem / grid_h;
  if (f_pos >= grid_f) return;
  const int c_hw = half_d / 3;
  const int c_f = half_d - 2 * c_hw;
  float angle;
  if (pair < c_f) {
    angle = static_cast<float>(f_pos) / powf(10000.0f, static_cast<float>(pair) / static_cast<float>(c_f));
  } else if (pair < c_f + c_hw) {
    const int k = pair - c_f;
    angle = static_cast<float>(h_pos) / powf(10000.0f, static_cast<float>(k) / static_cast<float>(c_hw));
  } else {
    const int k = pair - c_f - c_hw;
    angle = static_cast<float>(w_pos) / powf(10000.0f, static_cast<float>(k) / static_cast<float>(c_hw));
  }
  cs_out[static_cast<size_t>(tok) * half_d + pair] = make_float2(cosf(angle), sinf(angle));
}

// 1-pass LayerNorm + adaLN -> NVFP4 packed codes + 128x4 swizzled scales (zero norm_x DRAM!)
// Grid: (m_pad), Block: (groups_aligned_to_32 = 96 for dim=1536). Each thread owns 16 elems.
__global__ void layernorm_adaln_quant_fp4_kernel(
    const __nv_bfloat16* __restrict__ x, const __nv_bfloat16* __restrict__ block_mod,
    const __nv_bfloat16* __restrict__ t_mod, uint8_t* __restrict__ q_out,
    uint8_t* __restrict__ sf_swz, int rows, int dim, int shift_slot, int scale_slot,
    int t_mod_broadcast, float eps) {
  __shared__ float smem[32];
  const unsigned int row = blockIdx.x;
  const unsigned int tid = threadIdx.x;
  const unsigned int groups = static_cast<unsigned int>(dim >> 4);
  const unsigned int k_pad = (groups + 3u) & ~3u;
  if (row >= static_cast<unsigned int>(rows)) {
    if (tid < k_pad) sf_swz[fh_sf_swz(row, tid, k_pad)] = 0u;
    return;
  }

  float v[16];
  float lsum = 0.0f;
  if (tid < groups) {
    const __nv_bfloat16* xr = x + static_cast<size_t>(row) * dim + static_cast<size_t>(tid) * 16u;
    const uint4 u0 = reinterpret_cast<const uint4*>(xr)[0];
    const uint4 u1 = reinterpret_cast<const uint4*>(xr)[1];
    const unsigned int w[8] = {u0.x, u0.y, u0.z, u0.w, u1.x, u1.y, u1.z, u1.w};
#pragma unroll
    for (int i = 0; i < 8; ++i) {
      v[2 * i] = __uint_as_float(w[i] << 16);
      v[2 * i + 1] = __uint_as_float(w[i] & 0xFFFF0000u);
      lsum += v[2 * i] + v[2 * i + 1];
    }
  }
  const float inv_dim = 1.0f / static_cast<float>(dim);
  const float mean = block_sum(lsum, smem) * inv_dim;

  float lvsum = 0.0f;
  if (tid < groups) {
#pragma unroll
    for (int i = 0; i < 16; ++i) {
      const float d = v[i] - mean;
      v[i] = d;
      lvsum = fmaf(d, d, lvsum);
    }
  }
  const float inv_std = rsqrtf(block_sum(lvsum, smem) * inv_dim + eps);

  if (tid < groups) {
    const size_t goff = static_cast<size_t>(tid) * 16u;
    const __nv_bfloat16* bm_sh = block_mod + static_cast<size_t>(shift_slot) * dim + goff;
    const __nv_bfloat16* bm_sc = block_mod + static_cast<size_t>(scale_slot) * dim + goff;
    const __nv_bfloat16* tm_sh =
        t_mod + static_cast<size_t>(t_mod_broadcast ? 0 : shift_slot) * dim + goff;
    const __nv_bfloat16* tm_sc =
        t_mod + static_cast<size_t>(t_mod_broadcast ? 0 : scale_slot) * dim + goff;
    const uint4 bsh0 = __ldg(reinterpret_cast<const uint4*>(bm_sh) + 0);
    const uint4 bsh1 = __ldg(reinterpret_cast<const uint4*>(bm_sh) + 1);
    const uint4 bsc0 = __ldg(reinterpret_cast<const uint4*>(bm_sc) + 0);
    const uint4 bsc1 = __ldg(reinterpret_cast<const uint4*>(bm_sc) + 1);
    const uint4 tsh0 = __ldg(reinterpret_cast<const uint4*>(tm_sh) + 0);
    const uint4 tsh1 = __ldg(reinterpret_cast<const uint4*>(tm_sh) + 1);
    const uint4 tsc0 = __ldg(reinterpret_cast<const uint4*>(tm_sc) + 0);
    const uint4 tsc1 = __ldg(reinterpret_cast<const uint4*>(tm_sc) + 1);
    const unsigned int bsh[8] = {bsh0.x, bsh0.y, bsh0.z, bsh0.w, bsh1.x, bsh1.y, bsh1.z, bsh1.w};
    const unsigned int bsc[8] = {bsc0.x, bsc0.y, bsc0.z, bsc0.w, bsc1.x, bsc1.y, bsc1.z, bsc1.w};
    const unsigned int tsh[8] = {tsh0.x, tsh0.y, tsh0.z, tsh0.w, tsh1.x, tsh1.y, tsh1.z, tsh1.w};
    const unsigned int tsc[8] = {tsc0.x, tsc0.y, tsc0.z, tsc0.w, tsc1.x, tsc1.y, tsc1.z, tsc1.w};
    float amax = 0.0f;
#pragma unroll
    for (int i = 0; i < 8; ++i) {
      const float sh0 = __uint_as_float(bsh[i] << 16) + __uint_as_float(tsh[i] << 16);
      const float sh1 = __uint_as_float(bsh[i] & 0xFFFF0000u) + __uint_as_float(tsh[i] & 0xFFFF0000u);
      const float sc0 = __uint_as_float(bsc[i] << 16) + __uint_as_float(tsc[i] << 16);
      const float sc1 = __uint_as_float(bsc[i] & 0xFFFF0000u) + __uint_as_float(tsc[i] & 0xFFFF0000u);
      const float y0 = fmaf(v[2 * i] * inv_std, 1.0f + sc0, sh0);
      const float y1 = fmaf(v[2 * i + 1] * inv_std, 1.0f + sc1, sh1);
      v[2 * i] = y0;
      v[2 * i + 1] = y1;
      amax = fmaxf(amax, fmaxf(fabsf(y0), fabsf(y1)));
    }
    uint8_t sf = 0;
    uint2 pk{};
    fh_quant16_pack(v, amax, sf, pk);
    sf_swz[fh_sf_swz(row, tid, k_pad)] = sf;
    reinterpret_cast<uint2*>(q_out + static_cast<size_t>(row) * (dim >> 1))[tid] = pk;
  } else if (tid < k_pad) {
    sf_swz[fh_sf_swz(row, tid, k_pad)] = 0u;
  }
}

__global__ void layernorm_affine_quant_fp4_kernel(
    const __nv_bfloat16* __restrict__ x, const __nv_bfloat16* __restrict__ nw,
    const __nv_bfloat16* __restrict__ nb, uint8_t* __restrict__ q_out, uint8_t* __restrict__ sf_swz,
    int rows, int dim, float eps) {
  __shared__ float smem[32];
  const unsigned int row = blockIdx.x;
  const unsigned int tid = threadIdx.x;
  const unsigned int groups = static_cast<unsigned int>(dim >> 4);
  const unsigned int k_pad = (groups + 3u) & ~3u;
  if (row >= static_cast<unsigned int>(rows)) {
    if (tid < k_pad) sf_swz[fh_sf_swz(row, tid, k_pad)] = 0u;
    return;
  }

  float v[16];
  float lsum = 0.0f;
  if (tid < groups) {
    const __nv_bfloat16* xr = x + static_cast<size_t>(row) * dim + static_cast<size_t>(tid) * 16u;
    const uint4 u0 = reinterpret_cast<const uint4*>(xr)[0];
    const uint4 u1 = reinterpret_cast<const uint4*>(xr)[1];
    const unsigned int w[8] = {u0.x, u0.y, u0.z, u0.w, u1.x, u1.y, u1.z, u1.w};
#pragma unroll
    for (int i = 0; i < 8; ++i) {
      v[2 * i] = __uint_as_float(w[i] << 16);
      v[2 * i + 1] = __uint_as_float(w[i] & 0xFFFF0000u);
      lsum += v[2 * i] + v[2 * i + 1];
    }
  }
  const float inv_dim = 1.0f / static_cast<float>(dim);
  const float mean = block_sum(lsum, smem) * inv_dim;

  float lvsum = 0.0f;
  if (tid < groups) {
#pragma unroll
    for (int i = 0; i < 16; ++i) {
      const float d = v[i] - mean;
      v[i] = d;
      lvsum = fmaf(d, d, lvsum);
    }
  }
  const float inv_std = rsqrtf(block_sum(lvsum, smem) * inv_dim + eps);

  if (tid < groups) {
    const size_t goff = static_cast<size_t>(tid) * 16u;
    const uint4 nw0 = __ldg(reinterpret_cast<const uint4*>(nw + goff) + 0);
    const uint4 nw1 = __ldg(reinterpret_cast<const uint4*>(nw + goff) + 1);
    const uint4 nb0 = __ldg(reinterpret_cast<const uint4*>(nb + goff) + 0);
    const uint4 nb1 = __ldg(reinterpret_cast<const uint4*>(nb + goff) + 1);
    const unsigned int wa[8] = {nw0.x, nw0.y, nw0.z, nw0.w, nw1.x, nw1.y, nw1.z, nw1.w};
    const unsigned int ba[8] = {nb0.x, nb0.y, nb0.z, nb0.w, nb1.x, nb1.y, nb1.z, nb1.w};
    float amax = 0.0f;
#pragma unroll
    for (int i = 0; i < 8; ++i) {
      const float y0 = fmaf(v[2 * i] * inv_std, __uint_as_float(wa[i] << 16), __uint_as_float(ba[i] << 16));
      const float y1 = fmaf(v[2 * i + 1] * inv_std, __uint_as_float(wa[i] & 0xFFFF0000u),
                            __uint_as_float(ba[i] & 0xFFFF0000u));
      v[2 * i] = y0;
      v[2 * i + 1] = y1;
      amax = fmaxf(amax, fmaxf(fabsf(y0), fabsf(y1)));
    }
    uint8_t sf = 0;
    uint2 pk{};
    fh_quant16_pack(v, amax, sf, pk);
    sf_swz[fh_sf_swz(row, tid, k_pad)] = sf;
    reinterpret_cast<uint2*>(q_out + static_cast<size_t>(row) * (dim >> 1))[tid] = pk;
  } else if (tid < k_pad) {
    sf_swz[fh_sf_swz(row, tid, k_pad)] = 0u;
  }
}

// Fused FFN Bias + GELU(tanh) -> NVFP4 packed codes + swizzled scales (eliminates ffn_mid_ DRAM!)
__global__ void __launch_bounds__(256)
    bias_gelu_quant_fp4_kernel(const __nv_bfloat16* __restrict__ gemm_out,
                               const __nv_bfloat16* __restrict__ bias, uint8_t* __restrict__ q_out,
                               uint8_t* __restrict__ sf_swz, unsigned int rows, unsigned int cols) {
  const unsigned int k_blks = cols >> 4;
  const unsigned int k_pad = (k_blks + 3u) & ~3u;
  const unsigned int m_pad = (rows + 127u) & ~127u;
  const size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (idx >= static_cast<size_t>(m_pad) * k_pad) return;
  const unsigned int r = static_cast<unsigned int>(idx / k_pad);
  const unsigned int kb = static_cast<unsigned int>(idx % k_pad);
  if (r >= rows || kb >= k_blks) {
    sf_swz[fh_sf_swz(r, kb, k_pad)] = 0u;
    return;
  }
  const size_t col0 = static_cast<size_t>(kb) * 16u;
  const __nv_bfloat16* gp = gemm_out + static_cast<size_t>(r) * cols + col0;
  const uint4 g0 = reinterpret_cast<const uint4*>(gp)[0];
  const uint4 g1 = reinterpret_cast<const uint4*>(gp)[1];
  const uint4 b0 = __ldg(reinterpret_cast<const uint4*>(bias + col0) + 0);
  const uint4 b1 = __ldg(reinterpret_cast<const uint4*>(bias + col0) + 1);
  const unsigned int ga[8] = {g0.x, g0.y, g0.z, g0.w, g1.x, g1.y, g1.z, g1.w};
  const unsigned int ba[8] = {b0.x, b0.y, b0.z, b0.w, b1.x, b1.y, b1.z, b1.w};
  float v[16];
  float amax = 0.0f;
#pragma unroll
  for (int i = 0; i < 8; ++i) {
    const float x0 = __uint_as_float(ga[i] << 16) + __uint_as_float(ba[i] << 16);
    const float x1 = __uint_as_float(ga[i] & 0xFFFF0000u) + __uint_as_float(ba[i] & 0xFFFF0000u);
    float t0, t1;
    const float in0 = 0.7978845608f * fmaf(0.044715f * x0 * x0, x0, x0);
    const float in1 = 0.7978845608f * fmaf(0.044715f * x1 * x1, x1, x1);
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 750
    asm("tanh.approx.f32 %0, %1;" : "=f"(t0) : "f"(in0));
    asm("tanh.approx.f32 %0, %1;" : "=f"(t1) : "f"(in1));
#else
    t0 = tanhf(in0);
    t1 = tanhf(in1);
#endif
    const float y0 = 0.5f * x0 * (1.0f + t0);
    const float y1 = 0.5f * x1 * (1.0f + t1);
    v[2 * i] = y0;
    v[2 * i + 1] = y1;
    amax = fmaxf(amax, fmaxf(fabsf(y0), fabsf(y1)));
  }
  uint8_t sf = 0;
  uint2 pk{};
  fh_quant16_pack(v, amax, sf, pk);
  sf_swz[fh_sf_swz(r, kb, k_pad)] = sf;
  reinterpret_cast<uint2*>(q_out + static_cast<size_t>(r) * (cols >> 1))[kb] = pk;
}

// Fused Split-QKV-Bias + full-dim RMSNorm(Q,K) + 3D RoPE(Q,K) in ONE kernel!
// Grid: (rows), Block: (dim / 8 = 192 for dim=1536). Each thread owns 8 BF16 = 4 complex pairs.
__global__ void qkv_split_rmsnorm_rope3d_kernel(
    const __nv_bfloat16* __restrict__ qkv, const __nv_bfloat16* __restrict__ bias,
    const __nv_bfloat16* __restrict__ qn_w, const __nv_bfloat16* __restrict__ kn_w,
    const float2* __restrict__ rope_cs, __nv_bfloat16* __restrict__ q_out,
    __nv_bfloat16* __restrict__ k_out, __nv_bfloat16* __restrict__ v_out, int dim, int head_dim,
    float eps) {
  __shared__ float smem[32];
  const int row = blockIdx.x;
  const int tid = threadIdx.x;
  const int c0 = tid << 3;
  const size_t base = static_cast<size_t>(row) * (3 * dim);

  const uint4 q_u = *reinterpret_cast<const uint4*>(qkv + base + c0);
  const uint4 k_u = *reinterpret_cast<const uint4*>(qkv + base + dim + c0);
  const uint4 v_u = *reinterpret_cast<const uint4*>(qkv + base + 2 * dim + c0);
  const uint4 bq_u = __ldg(reinterpret_cast<const uint4*>(bias + c0));
  const uint4 bk_u = __ldg(reinterpret_cast<const uint4*>(bias + dim + c0));
  const uint4 bv_u = __ldg(reinterpret_cast<const uint4*>(bias + 2 * dim + c0));

  const auto* qb = reinterpret_cast<const __nv_bfloat162*>(&q_u);
  const auto* kb = reinterpret_cast<const __nv_bfloat162*>(&k_u);
  const auto* vb = reinterpret_cast<const __nv_bfloat162*>(&v_u);
  const auto* bqb = reinterpret_cast<const __nv_bfloat162*>(&bq_u);
  const auto* bkb = reinterpret_cast<const __nv_bfloat162*>(&bk_u);
  const auto* bvb = reinterpret_cast<const __nv_bfloat162*>(&bv_u);

  uint4 vo_u{};
  auto* vob = reinterpret_cast<__nv_bfloat162*>(&vo_u);
  float qf[8], kf[8];
  float sq_q = 0.0f, sq_k = 0.0f;
#pragma unroll
  for (int i = 0; i < 4; ++i) {
    const float2 vf = __bfloat1622float2(vb[i]);
    const float2 vbf = __bfloat1622float2(bvb[i]);
    vob[i] = __floats2bfloat162_rn(vf.x + vbf.x, vf.y + vbf.y);

    const float2 qv = __bfloat1622float2(qb[i]);
    const float2 qbf = __bfloat1622float2(bqb[i]);
    const float q0 = qv.x + qbf.x, q1 = qv.y + qbf.y;
    qf[2 * i] = q0;
    qf[2 * i + 1] = q1;
    sq_q = fmaf(q0, q0, fmaf(q1, q1, sq_q));

    const float2 kv = __bfloat1622float2(kb[i]);
    const float2 kbf = __bfloat1622float2(bkb[i]);
    const float k0 = kv.x + kbf.x, k1 = kv.y + kbf.y;
    kf[2 * i] = k0;
    kf[2 * i + 1] = k1;
    sq_k = fmaf(k0, k0, fmaf(k1, k1, sq_k));
  }
  *reinterpret_cast<uint4*>(v_out + static_cast<size_t>(row) * dim + c0) = vo_u;

  const float inv_dim = 1.0f / static_cast<float>(dim);
  const float inv_q = rsqrtf(block_sum(sq_q, smem) * inv_dim + eps);
  const float inv_k = rsqrtf(block_sum(sq_k, smem) * inv_dim + eps);

  const uint4 qnw_u = __ldg(reinterpret_cast<const uint4*>(qn_w + c0));
  const uint4 knw_u = __ldg(reinterpret_cast<const uint4*>(kn_w + c0));
  const auto* qnwb = reinterpret_cast<const __nv_bfloat162*>(&qnw_u);
  const auto* knwb = reinterpret_cast<const __nv_bfloat162*>(&knw_u);

  const int half_d = head_dim >> 1;
  const int pair0 = (c0 % head_dim) >> 1;
  const float2* cs_row = rope_cs + static_cast<size_t>(row) * half_d + pair0;

  uint4 qo_u{}, ko_u{};
  auto* qob = reinterpret_cast<__nv_bfloat162*>(&qo_u);
  auto* kob = reinterpret_cast<__nv_bfloat162*>(&ko_u);
#pragma unroll
  for (int i = 0; i < 4; ++i) {
    const float2 cs = __ldg(cs_row + i);
    const float2 qw = __bfloat1622float2(qnwb[i]);
    const float qr = qf[2 * i] * inv_q * qw.x;
    const float qi = qf[2 * i + 1] * inv_q * qw.y;
    qob[i] = __floats2bfloat162_rn(qr * cs.x - qi * cs.y, qr * cs.y + qi * cs.x);

    const float2 kw = __bfloat1622float2(knwb[i]);
    const float kr = kf[2 * i] * inv_k * kw.x;
    const float ki = kf[2 * i + 1] * inv_k * kw.y;
    kob[i] = __floats2bfloat162_rn(kr * cs.x - ki * cs.y, kr * cs.y + ki * cs.x);
  }
  *reinterpret_cast<uint4*>(q_out + static_cast<size_t>(row) * dim + c0) = qo_u;
  *reinterpret_cast<uint4*>(k_out + static_cast<size_t>(row) * dim + c0) = ko_u;
}

// Fused Bias + RMSNorm for Cross-Attn Q (eliminates gemm_tmp_ -> q_buf_ copy!)
__global__ void bias_rmsnorm_vec8_kernel(const __nv_bfloat16* __restrict__ gemm_out,
                                         const __nv_bfloat16* __restrict__ bias,
                                         const __nv_bfloat16* __restrict__ norm_w,
                                         __nv_bfloat16* __restrict__ dst, int dim, float eps) {
  __shared__ float smem[32];
  const int row = blockIdx.x;
  const int c0 = threadIdx.x << 3;
  const uint4 g_u = *reinterpret_cast<const uint4*>(gemm_out + static_cast<size_t>(row) * dim + c0);
  const uint4 b_u = __ldg(reinterpret_cast<const uint4*>(bias + c0));
  const auto* gb = reinterpret_cast<const __nv_bfloat162*>(&g_u);
  const auto* bb = reinterpret_cast<const __nv_bfloat162*>(&b_u);
  float v[8];
  float sq = 0.0f;
#pragma unroll
  for (int i = 0; i < 4; ++i) {
    const float2 gf = __bfloat1622float2(gb[i]);
    const float2 bf = __bfloat1622float2(bb[i]);
    const float x0 = gf.x + bf.x, x1 = gf.y + bf.y;
    v[2 * i] = x0;
    v[2 * i + 1] = x1;
    sq = fmaf(x0, x0, fmaf(x1, x1, sq));
  }
  const float inv_rms = rsqrtf(block_sum(sq, smem) / static_cast<float>(dim) + eps);
  const uint4 nw_u = __ldg(reinterpret_cast<const uint4*>(norm_w + c0));
  const auto* nwb = reinterpret_cast<const __nv_bfloat162*>(&nw_u);
  uint4 out_u{};
  auto* ob = reinterpret_cast<__nv_bfloat162*>(&out_u);
#pragma unroll
  for (int i = 0; i < 4; ++i) {
    const float2 wf = __bfloat1622float2(nwb[i]);
    ob[i] = __floats2bfloat162_rn(v[2 * i] * inv_rms * wf.x, v[2 * i + 1] * inv_rms * wf.y);
  }
  *reinterpret_cast<uint4*>(dst + static_cast<size_t>(row) * dim + c0) = out_u;
}

// Vectorized uint4 epilogue (zero integer division/modulo, 128-bit coalesced!)
__global__ void epilogue_vec8_kernel(const __nv_bfloat16* __restrict__ gemm_out,
                                     const __nv_bfloat16* __restrict__ bias,
                                     const __nv_bfloat16* __restrict__ block_mod,
                                     const __nv_bfloat16* __restrict__ t_mod,
                                     __nv_bfloat16* __restrict__ dst, int cols8, int act_mode,
                                     int residual_mode, int gate_slot) {
  const int c8 = blockIdx.x * blockDim.x + threadIdx.x;
  const int row = blockIdx.y;
  if (c8 >= cols8) return;
  const size_t off8 = static_cast<size_t>(row) * cols8 + c8;
  const uint4 g_u = reinterpret_cast<const uint4*>(gemm_out)[off8];
  const auto* gb = reinterpret_cast<const __nv_bfloat162*>(&g_u);

  uint4 b_u{};
  const __nv_bfloat162* bb = nullptr;
  if (bias) {
    b_u = __ldg(reinterpret_cast<const uint4*>(bias) + c8);
    bb = reinterpret_cast<const __nv_bfloat162*>(&b_u);
  }
  uint4 d_u{};
  const __nv_bfloat162* db = nullptr;
  if (residual_mode != 0) {
    d_u = reinterpret_cast<const uint4*>(dst)[off8];
    db = reinterpret_cast<const __nv_bfloat162*>(&d_u);
  }
  uint4 bm_u{}, tm_u{};
  const __nv_bfloat162 *bmb = nullptr, *tmb = nullptr;
  if (residual_mode == 2) {
    const size_t go8 = static_cast<size_t>(gate_slot) * cols8 + c8;
    bm_u = __ldg(reinterpret_cast<const uint4*>(block_mod) + go8);
    tm_u = __ldg(reinterpret_cast<const uint4*>(t_mod) + go8);
    bmb = reinterpret_cast<const __nv_bfloat162*>(&bm_u);
    tmb = reinterpret_cast<const __nv_bfloat162*>(&tm_u);
  }

  auto apply_act = [&](float v) -> float {
    if (act_mode == 1) {
      const float in = 0.7978845608f * fmaf(0.044715f * v * v, v, v);
      float t;
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 750
      asm("tanh.approx.f32 %0, %1;" : "=f"(t) : "f"(in));
#else
      t = tanhf(in);
#endif
      return 0.5f * v * (1.0f + t);
    }
    if (act_mode == 2) return fmaxf(v, 0.0f);
    if (act_mode == 3) return v * __frcp_rn(1.0f + __expf(-v));
    return v;
  };

  uint4 out_u{};
  auto* ob = reinterpret_cast<__nv_bfloat162*>(&out_u);
#pragma unroll
  for (int i = 0; i < 4; ++i) {
    float2 v = __bfloat1622float2(gb[i]);
    if (bb) {
      const float2 bf = __bfloat1622float2(bb[i]);
      v.x += bf.x;
      v.y += bf.y;
    }
    if (act_mode != 0) {
      v.x = apply_act(v.x);
      v.y = apply_act(v.y);
    }
    if (residual_mode == 1) {
      const float2 df = __bfloat1622float2(db[i]);
      v.x += df.x;
      v.y += df.y;
    } else if (residual_mode == 2) {
      const float2 df = __bfloat1622float2(db[i]);
      const float2 bmf = __bfloat1622float2(bmb[i]);
      const float2 tmf = __bfloat1622float2(tmb[i]);
      v.x = fmaf(v.x, bmf.x + tmf.x, df.x);
      v.y = fmaf(v.y, bmf.y + tmf.y, df.y);
    }
    ob[i] = __floats2bfloat162_rn(v.x, v.y);
  }
  reinterpret_cast<uint4*>(dst)[off8] = out_u;
}

// ---------------------------------------------------------------------------
// Tensor-Core FlashAttention-2 d=128 BF16 (non-causal, SM80+/SM121!)
// Eliminates 28 GB/chunk score matrix DRAM traffic for FlashHead self-attn & cross-attn.
// ---------------------------------------------------------------------------
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
__device__ __forceinline__ void fh_fa_cp16(unsigned int s, const void* gmem, bool pred) {
  const int n = pred ? 16 : 0;
  asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;\n" ::"r"(s), "l"(gmem), "r"(n));
}

__device__ __forceinline__ void fh_fa_mma(float* c, const unsigned int* a, unsigned int b0,
                                          unsigned int b1) {
  asm volatile(
      "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
      "{%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%0,%1,%2,%3};\n"
      : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
      : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}

__device__ __forceinline__ unsigned int fh_fa_pack(float lo, float hi) {
  const __nv_bfloat162 v = __floats2bfloat162_rn(lo, hi);
  return *reinterpret_cast<const unsigned int*>(&v);
}

__device__ __forceinline__ float fh_fa_ex2(float x) {
  float y;
  asm("ex2.approx.ftz.f32 %0, %1;\n" : "=f"(y) : "f"(x));
  return y;
}

__device__ __forceinline__ unsigned int fh_fa_at(unsigned int base, unsigned int row,
                                                 unsigned int chunk) {
  return base + (row * 128u + ((chunk ^ (row & 7u)) * 8u)) * 2u;
}
#endif

__global__ void __launch_bounds__(128, 2)
    flash_attn_d128_bf16_kernel(const __nv_bfloat16* __restrict__ Q,
                                const __nv_bfloat16* __restrict__ K,
                                const __nv_bfloat16* __restrict__ V,
                                __nv_bfloat16* __restrict__ O, int seq_q, int seq_kv,
                                int num_heads) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
  constexpr unsigned int BQ = 64u;
  constexpr unsigned int BC = 64u;
  constexpr unsigned int HD = 128u;
  constexpr float kScaleLog2E = 0.08838834764831843f * 1.4426950408889634f;

  __shared__ __align__(128) __nv_bfloat16 Ks[BC * HD];
  __shared__ __align__(128) __nv_bfloat16 Vs[BC * HD];

  const unsigned int q0 = blockIdx.x * BQ;
  const unsigned int head = blockIdx.y;
  const unsigned int b = blockIdx.z;
  const unsigned int tid = threadIdx.x;
  const unsigned int warp = tid >> 5;
  const unsigned int lane = tid & 31u;
  if (q0 >= static_cast<unsigned int>(seq_q)) return;

  const unsigned int g8 = lane >> 2;
  const unsigned int t2 = (lane & 3u) * 2u;
  const unsigned int r_base = q0 + warp * 16u;
  const unsigned int r0 = r_base + g8;
  const unsigned int r1 = r0 + 8u;
  const bool warp_rows = r_base < static_cast<unsigned int>(seq_q);

  const size_t stride = static_cast<size_t>(num_heads) * HD;
  const size_t qb_off = static_cast<size_t>(b) * seq_q * stride;
  const size_t kvb_off = static_cast<size_t>(b) * seq_kv * stride;

  unsigned int qf[HD / 16u][4];
  {
    const unsigned int cr0 = min(r0, static_cast<unsigned int>(seq_q - 1));
    const unsigned int cr1 = min(r1, static_cast<unsigned int>(seq_q - 1));
    const __nv_bfloat16* p0 = Q + qb_off + static_cast<size_t>(cr0) * stride + head * HD;
    const __nv_bfloat16* p1 = Q + qb_off + static_cast<size_t>(cr1) * stride + head * HD;
#pragma unroll
    for (int k = 0; k < 8; ++k) {
      qf[k][0] = *reinterpret_cast<const unsigned int*>(p0 + k * 16 + t2);
      qf[k][1] = *reinterpret_cast<const unsigned int*>(p1 + k * 16 + t2);
      qf[k][2] = *reinterpret_cast<const unsigned int*>(p0 + k * 16 + t2 + 8);
      qf[k][3] = *reinterpret_cast<const unsigned int*>(p1 + k * 16 + t2 + 8);
    }
  }

  const unsigned int ks = static_cast<unsigned int>(__cvta_generic_to_shared(Ks));
  const unsigned int vs = static_cast<unsigned int>(__cvta_generic_to_shared(Vs));

  auto issue = [&](unsigned int dst, const __nv_bfloat16* src, int t) {
    const unsigned int chunk = tid & 15u;
#pragma unroll
    for (int i = 0; i < 8; ++i) {
      const unsigned int row = (tid >> 4) + static_cast<unsigned int>(i) * 8u;
      const unsigned int pos = static_cast<unsigned int>(t) * BC + row;
      const bool ok = pos < static_cast<unsigned int>(seq_kv);
      const size_t off = ok ? (kvb_off + static_cast<size_t>(pos) * stride + head * HD + chunk * 8u) : 0u;
      fh_fa_cp16(fh_fa_at(dst, row, chunk), src + off, ok);
    }
    asm volatile("cp.async.commit_group;\n" ::);
  };

  float acc[HD / 8u][4];
#pragma unroll
  for (int i = 0; i < 16; ++i) acc[i][0] = acc[i][1] = acc[i][2] = acc[i][3] = 0.0f;
  float m0 = -INFINITY, m1 = -INFINITY, l0 = 0.0f, l1 = 0.0f;

  const int num_tiles = (seq_kv + static_cast<int>(BC) - 1) / static_cast<int>(BC);
  if (num_tiles > 0) issue(ks, K, 0);

  for (int t = 0; t < num_tiles; ++t) {
    const unsigned int kt = static_cast<unsigned int>(t) * BC;
    asm volatile("cp.async.wait_group 0;\n" ::);
    __syncthreads();
    issue(vs, V, t);

    float s[BC / 8u][4];
    if (warp_rows) {
#pragma unroll
      for (int n = 0; n < 8; ++n) s[n][0] = s[n][1] = s[n][2] = s[n][3] = 0.0f;
#pragma unroll
      for (int k = 0; k < 8; ++k) {
#pragma unroll
        for (int np = 0; np < 4; ++np) {
          const unsigned int key = 8u * (2u * np + (lane >> 4)) + (lane & 7u);
          const unsigned int chunk = 2u * k + ((lane >> 3) & 1u);
          unsigned int b0, b1, b2, b3;
          asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n"
                       : "=r"(b0), "=r"(b1), "=r"(b2), "=r"(b3)
                       : "r"(fh_fa_at(ks, key, chunk)));
          fh_fa_mma(s[2 * np], qf[k], b0, b1);
          fh_fa_mma(s[2 * np + 1], qf[k], b2, b3);
        }
      }

#pragma unroll
      for (int n = 0; n < 8; ++n) {
#pragma unroll
        for (int j = 0; j < 4; ++j) s[n][j] *= kScaleLog2E;
      }

      if (kt + BC > static_cast<unsigned int>(seq_kv)) {
#pragma unroll
        for (int n = 0; n < 8; ++n) {
#pragma unroll
          for (int j = 0; j < 4; ++j) {
            const unsigned int key = kt + n * 8u + t2 + (j & 1u);
            if (key >= static_cast<unsigned int>(seq_kv)) s[n][j] = -INFINITY;
          }
        }
      }

      float tmax0 = -INFINITY, tmax1 = -INFINITY;
#pragma unroll
      for (int n = 0; n < 8; ++n) {
        tmax0 = fmaxf(tmax0, fmaxf(s[n][0], s[n][1]));
        tmax1 = fmaxf(tmax1, fmaxf(s[n][2], s[n][3]));
      }
      tmax0 = fmaxf(tmax0, __shfl_xor_sync(0xffffffffu, tmax0, 1));
      tmax0 = fmaxf(tmax0, __shfl_xor_sync(0xffffffffu, tmax0, 2));
      tmax1 = fmaxf(tmax1, __shfl_xor_sync(0xffffffffu, tmax1, 1));
      tmax1 = fmaxf(tmax1, __shfl_xor_sync(0xffffffffu, tmax1, 2));

      const float nm0 = fmaxf(m0, tmax0), nm1 = fmaxf(m1, tmax1);
      const float u0 = (nm0 == -INFINITY) ? 0.0f : nm0;
      const float u1 = (nm1 == -INFINITY) ? 0.0f : nm1;
      const float e0 = fh_fa_ex2(m0 - u0), e1 = fh_fa_ex2(m1 - u1);
      m0 = nm0;
      m1 = nm1;
      float ps0 = 0.0f, ps1 = 0.0f;
#pragma unroll
      for (int n = 0; n < 8; ++n) {
        s[n][0] = fh_fa_ex2(s[n][0] - u0);
        s[n][1] = fh_fa_ex2(s[n][1] - u0);
        s[n][2] = fh_fa_ex2(s[n][2] - u1);
        s[n][3] = fh_fa_ex2(s[n][3] - u1);
        ps0 += s[n][0] + s[n][1];
        ps1 += s[n][2] + s[n][3];
      }
      ps0 += __shfl_xor_sync(0xffffffffu, ps0, 1);
      ps0 += __shfl_xor_sync(0xffffffffu, ps0, 2);
      ps1 += __shfl_xor_sync(0xffffffffu, ps1, 1);
      ps1 += __shfl_xor_sync(0xffffffffu, ps1, 2);
      l0 = l0 * e0 + ps0;
      l1 = l1 * e1 + ps1;
#pragma unroll
      for (int i = 0; i < 16; ++i) {
        acc[i][0] *= e0;
        acc[i][1] *= e0;
        acc[i][2] *= e1;
        acc[i][3] *= e1;
      }
    }

    asm volatile("cp.async.wait_group 0;\n" ::);
    __syncthreads();
    if (t + 1 < num_tiles) issue(ks, K, t + 1);

    if (warp_rows) {
#pragma unroll
      for (int kk = 0; kk < 4; ++kk) {
        const unsigned int pa[4] = {
            fh_fa_pack(s[2 * kk][0], s[2 * kk][1]),
            fh_fa_pack(s[2 * kk][2], s[2 * kk][3]),
            fh_fa_pack(s[2 * kk + 1][0], s[2 * kk + 1][1]),
            fh_fa_pack(s[2 * kk + 1][2], s[2 * kk + 1][3]),
        };
#pragma unroll
        for (int dp = 0; dp < 8; ++dp) {
          const unsigned int i4 = lane >> 3;
          const unsigned int key = 16u * kk + 8u * (i4 & 1u) + (lane & 7u);
          const unsigned int chunk = 2u * dp + (i4 >> 1);
          unsigned int v0, v1, v2, v3;
          asm volatile("ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0,%1,%2,%3}, [%4];\n"
                       : "=r"(v0), "=r"(v1), "=r"(v2), "=r"(v3)
                       : "r"(fh_fa_at(vs, key, chunk)));
          fh_fa_mma(acc[2 * dp], pa, v0, v1);
          fh_fa_mma(acc[2 * dp + 1], pa, v2, v3);
        }
      }
    }
  }
  asm volatile("cp.async.wait_group 0;\n" ::);

  if (!warp_rows) return;
  const float inv0 = 1.0f / fmaxf(l0, 1e-12f);
  const float inv1 = 1.0f / fmaxf(l1, 1e-12f);
#pragma unroll
  for (int d = 0; d < 16; ++d) {
    const unsigned int col = head * HD + d * 8u + t2;
    if (r0 < static_cast<unsigned int>(seq_q)) {
      *reinterpret_cast<__nv_bfloat162*>(O + qb_off + static_cast<size_t>(r0) * stride + col) =
          __floats2bfloat162_rn(acc[d][0] * inv0, acc[d][1] * inv0);
    }
    if (r1 < static_cast<unsigned int>(seq_q)) {
      *reinterpret_cast<__nv_bfloat162*>(O + qb_off + static_cast<size_t>(r1) * stride + col) =
          __floats2bfloat162_rn(acc[d][2] * inv1, acc[d][3] * inv1);
    }
  }
#else
  (void)Q; (void)K; (void)V; (void)O; (void)seq_q; (void)seq_kv; (void)num_heads;
#endif
}

__global__ void slice_tail9_kernel(const __half* __restrict__ src_24f,
                                   __half* __restrict__ dst_9f, int src_frames, int hw_len) {
  const int idx = blockIdx.x * blockDim.x + threadIdx.x;
  const int dp = 9 * hw_len;
  const int total = 3 * dp;
  if (idx >= total) return;
  const int ch = idx / dp;
  const int rem = idx % dp;
  const int f9 = rem / hw_len;
  const int hw = rem % hw_len;
  const int sf = (src_frames - 9) + f9;
  dst_9f[idx] = src_24f[(static_cast<size_t>(ch) * src_frames + sf) * hw_len + hw];
}

__global__ void rgb_u8_thwc_to_fp16_cthw_kernel(const std::uint8_t* __restrict__ src_thwc,
                                                __half* __restrict__ dst_cthw, int frames,
                                                int hw_len) {
  const int idx = blockIdx.x * blockDim.x + threadIdx.x;
  const int total = frames * hw_len;
  if (idx >= total) return;
  const int f = idx / hw_len;
  const int hw = idx % hw_len;
  const size_t plane = static_cast<size_t>(frames) * hw_len;
  const size_t pos = static_cast<size_t>(f) * hw_len + hw;
  const size_t sb = pos * 3;
  dst_cthw[pos] = __float2half(static_cast<float>(src_thwc[sb + 0]) / 127.5f - 1.0f);
  dst_cthw[plane + pos] = __float2half(static_cast<float>(src_thwc[sb + 1]) / 127.5f - 1.0f);
  dst_cthw[2 * plane + pos] = __float2half(static_cast<float>(src_thwc[sb + 2]) / 127.5f - 1.0f);
}

}  // namespace

bool init_blas() {
  if (g_cublas != nullptr) return true;
  if (cublasCreate(&g_cublas) != CUBLAS_STATUS_SUCCESS) {
    g_cublas = nullptr;
    return false;
  }
  cublasSetMathMode(g_cublas, CUBLAS_DEFAULT_MATH);
  return true;
}

void shutdown_blas() {
  if (g_cublas != nullptr) {
    cublasDestroy(g_cublas);
    g_cublas = nullptr;
  }
}

bool gemm_bf16_tn(const void* act_bf16, const void* weight_bf16, void* out_bf16, int m, int n,
                  int k, cudaStream_t stream) {
  if (!g_cublas && !init_blas()) return false;
  cublasSetStream(g_cublas, stream);
  const float alpha = 1.0f, beta = 0.0f;
  // Row-major C[m,n] = A[m,k] @ W[n,k]^T  <==>  Col-major C^T[n,m] = W[k,n]^T @ A[k,m]
  return cublasGemmEx(g_cublas, CUBLAS_OP_T, CUBLAS_OP_N, n, m, k, &alpha, weight_bf16, CUDA_R_16BF,
                      k, act_bf16, CUDA_R_16BF, k, &beta, out_bf16, CUDA_R_16BF, n,
                      CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP) == CUBLAS_STATUS_SUCCESS;
}

bool grouped_gemm_bf16_tn(const void* act_bf16, const void* weight_bf16, void* out_bf16, int m,
                          int g, int n, int k, int a_stride, int c_stride, cudaStream_t stream) {
  if (!g_cublas && !init_blas()) return false;
  cublasSetStream(g_cublas, stream);
  const float alpha = 1.0f, beta = 0.0f;
  return cublasGemmStridedBatchedEx(
             g_cublas, CUBLAS_OP_T, CUBLAS_OP_N, n, m, k, &alpha, weight_bf16, CUDA_R_16BF, k,
             static_cast<long long>(n) * k, act_bf16, CUDA_R_16BF, a_stride,
             static_cast<long long>(k), &beta, out_bf16, CUDA_R_16BF, c_stride,
             static_cast<long long>(n), g, CUBLAS_COMPUTE_32F,
             CUBLAS_GEMM_DEFAULT_TENSOR_OP) == CUBLAS_STATUS_SUCCESS;
}

#if !GLITTER_HAS_CUTLASS
std::size_t nvfp4_cutlass_sfb_bytes(int, int) { return 0; }
bool nvfp4_cutlass_prepack_sfb(const std::uint8_t*, std::uint8_t*, int, int, cudaStream_t) {
  return false;
}
bool nvfp4_cutlass_gemm_tn(const void*, const std::uint8_t*, const std::uint8_t*, float, void*, int,
                           int, int, void*, std::size_t, cudaStream_t) {
  return false;
}
#endif

void launch_patchify_cat_bf16(const void* x, const void* y, void* out, int c_ch, int spatial_len,
                              cudaStream_t stream) {
  patchify_cat_kernel<<<spatial_len, 256, 0, stream>>>(
      static_cast<const __nv_bfloat16*>(x), static_cast<const __nv_bfloat16*>(y),
      static_cast<__nv_bfloat16*>(out), c_ch, spatial_len);
}

void launch_unpatchify_bf16(const void* x, void* out, int c_ch, int spatial_len,
                            cudaStream_t stream) {
  unpatchify_kernel<<<spatial_len, 128, 0, stream>>>(
      static_cast<const __nv_bfloat16*>(x), static_cast<__nv_bfloat16*>(out), c_ch, spatial_len);
}

void launch_layernorm_adaln_bf16(const void* x, const void* block_mod, const void* t_mod, void* out,
                                 int rows, int dim, int shift_slot, int scale_slot,
                                 int t_mod_broadcast, float eps, cudaStream_t stream) {
  layernorm_adaln_kernel<<<rows, 256, 0, stream>>>(
      static_cast<const __nv_bfloat16*>(x), static_cast<const __nv_bfloat16*>(block_mod),
      static_cast<const __nv_bfloat16*>(t_mod), static_cast<__nv_bfloat16*>(out), dim, shift_slot,
      scale_slot, t_mod_broadcast, eps);
}

void launch_layernorm_affine_bf16(const void* x, const void* w, const void* b, void* out, int rows,
                                  int dim, float eps, cudaStream_t stream) {
  layernorm_affine_kernel<<<rows, 256, 0, stream>>>(
      static_cast<const __nv_bfloat16*>(x), static_cast<const __nv_bfloat16*>(w),
      static_cast<const __nv_bfloat16*>(b), static_cast<__nv_bfloat16*>(out), dim, eps);
}

void launch_rmsnorm_bf16(const void* x, const void* w, void* out, int rows, int dim, float eps,
                         cudaStream_t stream) {
  rmsnorm_plain_kernel<<<rows, 256, 0, stream>>>(
      static_cast<const __nv_bfloat16*>(x), static_cast<const __nv_bfloat16*>(w),
      static_cast<__nv_bfloat16*>(out), dim, eps);
}

void launch_rope3d_apply_bf16(void* x, int grid_f, int grid_h, int grid_w, int num_heads,
                              int head_dim, cudaStream_t stream) {
  const dim3 grid(grid_f * grid_h * grid_w, num_heads, 1);
  rope3d_apply_kernel<<<grid, head_dim / 2, 0, stream>>>(
      static_cast<__nv_bfloat16*>(x), grid_f, grid_h, grid_w, num_heads, head_dim);
}

void launch_sdpa_d128_bf16(const void* q, const void* k, const void* v, void* out, int batch,
                           int seq_q, int seq_kv, int num_heads, cudaStream_t stream) {
  const dim3 grid((seq_q + 3) / 4, num_heads, batch);
  sdpa_d128_kernel<<<grid, 128, 0, stream>>>(
      static_cast<const __nv_bfloat16*>(q), static_cast<const __nv_bfloat16*>(k),
      static_cast<const __nv_bfloat16*>(v), static_cast<__nv_bfloat16*>(out), seq_q, seq_kv,
      num_heads);
}

void launch_transpose_kv_bf16(const void* k_shd, const void* v_shd, void* k_hsd, void* v_hds,
                              int seq_len, int num_heads, int head_dim, cudaStream_t stream) {
  const int total = seq_len * num_heads * head_dim;
  transpose_kv_kernel<<<(total + 255) / 256, 256, 0, stream>>>(
      static_cast<const __nv_bfloat16*>(k_shd), static_cast<const __nv_bfloat16*>(v_shd),
      static_cast<__nv_bfloat16*>(k_hsd), static_cast<__nv_bfloat16*>(v_hds), seq_len, num_heads,
      head_dim);
}

void launch_softmax_scale_bf16(void* scores, int rows, int cols, float scale, cudaStream_t stream) {
  softmax_scale_kernel<<<rows, 256, 0, stream>>>(static_cast<__nv_bfloat16*>(scores), cols, scale);
}

void launch_split_qkv_bias_bf16(const void* qkv, const void* bias, void* q_out, void* k_out,
                                void* v_out, int rows, int dim, cudaStream_t stream) {
  const int total = rows * dim;
  split_qkv_bias_kernel<<<(total + 255) / 256, 256, 0, stream>>>(
      static_cast<const __nv_bfloat16*>(qkv), static_cast<const __nv_bfloat16*>(bias),
      static_cast<__nv_bfloat16*>(q_out), static_cast<__nv_bfloat16*>(k_out),
      static_cast<__nv_bfloat16*>(v_out), dim, total);
}

void launch_epilogue_bf16(const void* gemm_out, const void* bias, const void* block_mod,
                          const void* t_mod, void* dst, int rows, int cols, int act_mode,
                          int residual_mode, int gate_slot, cudaStream_t stream) {
  if ((cols & 7) == 0 && cols > 0) {
    const int cols8 = cols >> 3;
    const dim3 grid((cols8 + 255) / 256, rows, 1);
    epilogue_vec8_kernel<<<grid, 256, 0, stream>>>(
        static_cast<const __nv_bfloat16*>(gemm_out), static_cast<const __nv_bfloat16*>(bias),
        static_cast<const __nv_bfloat16*>(block_mod), static_cast<const __nv_bfloat16*>(t_mod),
        static_cast<__nv_bfloat16*>(dst), cols8, act_mode, residual_mode, gate_slot);
    return;
  }
  const int total = rows * cols;
  epilogue_kernel<<<(total + 255) / 256, 256, 0, stream>>>(
      static_cast<const __nv_bfloat16*>(gemm_out), static_cast<const __nv_bfloat16*>(bias),
      static_cast<const __nv_bfloat16*>(block_mod), static_cast<const __nv_bfloat16*>(t_mod),
      static_cast<__nv_bfloat16*>(dst), cols, total, act_mode, residual_mode, gate_slot);
}

bool nvfp4_cublaslt_available() { return fh_lt_ctx().ensure_init(); }

std::size_t nvfp4_swizzled_sf_bytes(int rows, int k) {
  const std::size_t r_pad = static_cast<std::size_t>((rows + 127) & ~127);
  const std::size_t k_pad = static_cast<std::size_t>(((k >> 4) + 3) & ~3);
  return fh_align256(r_pad * k_pad);
}

void launch_swizzle_sf_nvfp4(const std::uint8_t* src_nk_fp8, std::uint8_t* dst_swz, int n, int k,
                             cudaStream_t stream) {
  const unsigned int r_pad = static_cast<unsigned int>((n + 127) & ~127);
  const unsigned int k_blks = static_cast<unsigned int>(k >> 4);
  const unsigned int k_pad = (k_blks + 3u) & ~3u;
  const std::size_t total = static_cast<std::size_t>(r_pad) * k_pad;
  const unsigned int grid = static_cast<unsigned int>((total + 255ull) / 256ull);
  fh_swizzle_sf_nvfp4_kernel<<<grid, 256, 0, stream>>>(src_nk_fp8, dst_swz,
                                                       static_cast<unsigned int>(n), k_blks);
}

void launch_quant_fp4_swizzled_bf16(const void* act_bf16, std::uint8_t* q_out,
                                    std::uint8_t* sf_swz_out, int m, int k, cudaStream_t stream) {
  const unsigned int m_pad = static_cast<unsigned int>((m + 127) & ~127);
  const unsigned int k_pad = static_cast<unsigned int>(((k >> 4) + 3) & ~3);
  const std::size_t total = static_cast<std::size_t>(m_pad) * k_pad;
  const unsigned int grid = static_cast<unsigned int>((total + 255ull) / 256ull);
  fh_quant_fp4_swizzled_kernel<<<grid, 256, 0, stream>>>(
      static_cast<const __nv_bfloat16*>(act_bf16), q_out, sf_swz_out, static_cast<unsigned int>(m),
      static_cast<unsigned int>(k));
}

void nvfp4_cublaslt_prewarm(const int (*shapes_mnk)[3], std::size_t n_shapes, cudaStream_t stream) {
  auto& ctx = fh_lt_ctx();
  if (!ctx.ensure_init() || !shapes_mnk || n_shapes == 0) return;
  int max_m = 0, max_n = 0, max_k = 0;
  for (std::size_t i = 0; i < n_shapes; ++i) {
    max_m = std::max(max_m, shapes_mnk[i][0]);
    max_n = std::max(max_n, shapes_mnk[i][1]);
    max_k = std::max(max_k, shapes_mnk[i][2]);
  }
  if (max_m <= 0 || max_n <= 0 || max_k <= 0) return;
  const std::size_t act_b = fh_align256(static_cast<std::size_t>(max_m) * (max_k >> 1));
  const std::size_t asf_b = nvfp4_swizzled_sf_bytes(max_m, max_k);
  const std::size_t w_b = fh_align256(static_cast<std::size_t>(max_n) * (max_k >> 1));
  const std::size_t wsf_b = nvfp4_swizzled_sf_bytes(max_n, max_k);
  const std::size_t out_b = fh_align256(static_cast<std::size_t>(max_m) * max_n * 2);
  const std::size_t total = act_b + asf_b + w_b + wsf_b + out_b;
  std::uint8_t* buf = nullptr;
  if (cudaMalloc(&buf, total) != cudaSuccess) return;
  (void)cudaMemsetAsync(buf, 0, total, stream);
  const void* act = buf;
  const void* asf = buf + act_b;
  const void* w = buf + act_b + asf_b;
  const void* wsf = buf + act_b + asf_b + w_b;
  void* out = buf + act_b + asf_b + w_b + wsf_b;
  int tuned = 0;
  for (std::size_t i = 0; i < n_shapes; ++i) {
    const std::uint32_t m = static_cast<std::uint32_t>(shapes_mnk[i][0]);
    const std::uint32_t n = static_cast<std::uint32_t>(shapes_mnk[i][1]);
    const std::uint32_t k = static_cast<std::uint32_t>(shapes_mnk[i][2]);
    if (m == 0 || (n % 16u) != 0 || (k % 32u) != 0) continue;
    FhNvfp4Problem p;
    cublasLtMatmulAlgo_t algo{};
    if (p.init(m, n, k, wsf, asf) &&
        fh_select_best_algo(ctx, p, FhAlgoKey{m, n, k}, 1.0f, w, act, out, stream, algo)) {
      ++tuned;
    }
  }
  (void)cudaStreamSynchronize(stream);
  cudaFree(buf);
  std::fprintf(stderr, "[glitter-flashhead] cuBLASLt NVFP4 pre-warmed (%d shapes)\n", tuned);
}

bool nvfp4_cublaslt_gemm_prequant_tn(const std::uint8_t* act_fp4, const std::uint8_t* act_sf,
                                     const std::uint8_t* weight_packed,
                                     const std::uint8_t* weight_sfb_swizzled, float scale2,
                                     void* out_bf16, int m, int n, int k, cudaStream_t stream) {
  auto& ctx = fh_lt_ctx();
  if (!ctx.ensure_init() || m <= 0 || n <= 0 || k <= 0 || (n % 16) != 0 || (k % 32) != 0) {
    return false;
  }
  const auto mu = static_cast<std::uint32_t>(m);
  const auto nu = static_cast<std::uint32_t>(n);
  const auto ku = static_cast<std::uint32_t>(k);
  FhNvfp4Problem p;
  if (!p.init(mu, nu, ku, weight_sfb_swizzled, act_sf)) return false;
  cublasLtMatmulAlgo_t algo{};
  if (!fh_select_best_algo(ctx, p, FhAlgoKey{mu, nu, ku}, scale2, weight_packed, act_fp4, out_bf16,
                           stream, algo)) {
    return false;
  }
  if (fh_run_matmul(ctx, p, algo, scale2, weight_packed, act_fp4, out_bf16, stream) ==
      CUBLAS_STATUS_SUCCESS) {
    return true;
  }
  cublasLtMatmulHeuristicResult_t cands[kFhMaxHeuristicAlgos]{};
  if (fh_get_heuristics(ctx, p, cands) > 0 &&
      fh_run_matmul(ctx, p, cands[0].algo, scale2, weight_packed, act_fp4, out_bf16, stream) ==
          CUBLAS_STATUS_SUCCESS) {
    return true;
  }
  return false;
}

bool nvfp4_cublaslt_gemm_tn(const void* act_bf16, const std::uint8_t* weight_packed,
                            const std::uint8_t* weight_sfb_swizzled, float scale2, void* out_bf16,
                            int m, int n, int k, void* workspace, std::size_t workspace_bytes,
                            cudaStream_t stream) {
  if (!workspace || m <= 0 || n <= 0 || k <= 0 || (k & 15) != 0) return false;
  const std::size_t a_bytes = fh_align256(static_cast<std::size_t>(m) * (k >> 1));
  const std::size_t sfa_bytes = nvfp4_swizzled_sf_bytes(m, k);
  if (a_bytes + sfa_bytes > workspace_bytes) return false;
  auto* act_fp4 = static_cast<std::uint8_t*>(workspace);
  auto* act_sf = act_fp4 + a_bytes;
  launch_quant_fp4_swizzled_bf16(act_bf16, act_fp4, act_sf, m, k, stream);
  return nvfp4_cublaslt_gemm_prequant_tn(act_fp4, act_sf, weight_packed, weight_sfb_swizzled,
                                         scale2, out_bf16, m, n, k, stream);
}

void launch_precompute_rope3d_cs(float* cs_out, int grid_f, int grid_h, int grid_w, int head_dim,
                                 cudaStream_t stream) {
  const int total_toks = grid_f * grid_h * grid_w;
  const int half_d = head_dim >> 1;
  precompute_rope3d_cs_kernel<<<total_toks, half_d, 0, stream>>>(
      reinterpret_cast<float2*>(cs_out), grid_f, grid_h, grid_w, half_d);
}

void launch_layernorm_adaln_quant_fp4_bf16(const void* x, const void* block_mod, const void* t_mod,
                                           std::uint8_t* q_out, std::uint8_t* sf_swz_out, int rows,
                                           int dim, int shift_slot, int scale_slot,
                                           int t_mod_broadcast, float eps, cudaStream_t stream) {
  const int m_pad = (rows + 127) & ~127;
  const int groups = dim >> 4;
  const int threads = (groups + 31) & ~31;
  layernorm_adaln_quant_fp4_kernel<<<m_pad, threads, 0, stream>>>(
      static_cast<const __nv_bfloat16*>(x), static_cast<const __nv_bfloat16*>(block_mod),
      static_cast<const __nv_bfloat16*>(t_mod), q_out, sf_swz_out, rows, dim, shift_slot,
      scale_slot, t_mod_broadcast, eps);
}

void launch_layernorm_affine_quant_fp4_bf16(const void* x, const void* w, const void* b,
                                            std::uint8_t* q_out, std::uint8_t* sf_swz_out, int rows,
                                            int dim, float eps, cudaStream_t stream) {
  const int m_pad = (rows + 127) & ~127;
  const int groups = dim >> 4;
  const int threads = (groups + 31) & ~31;
  layernorm_affine_quant_fp4_kernel<<<m_pad, threads, 0, stream>>>(
      static_cast<const __nv_bfloat16*>(x), static_cast<const __nv_bfloat16*>(w),
      static_cast<const __nv_bfloat16*>(b), q_out, sf_swz_out, rows, dim, eps);
}

void launch_bias_gelu_quant_fp4_bf16(const void* gemm_out, const void* bias, std::uint8_t* q_out,
                                     std::uint8_t* sf_swz_out, int rows, int cols,
                                     cudaStream_t stream) {
  const unsigned int m_pad = static_cast<unsigned int>((rows + 127) & ~127);
  const unsigned int k_pad = static_cast<unsigned int>(((cols >> 4) + 3) & ~3);
  const std::size_t total = static_cast<std::size_t>(m_pad) * k_pad;
  const unsigned int grid = static_cast<unsigned int>((total + 255ull) / 256ull);
  bias_gelu_quant_fp4_kernel<<<grid, 256, 0, stream>>>(
      static_cast<const __nv_bfloat16*>(gemm_out), static_cast<const __nv_bfloat16*>(bias), q_out,
      sf_swz_out, static_cast<unsigned int>(rows), static_cast<unsigned int>(cols));
}

void launch_qkv_split_rmsnorm_rope3d_bf16(const void* qkv_gemm, const void* bias, const void* qn_w,
                                          const void* kn_w, const float* rope_cs, void* q_out,
                                          void* k_out, void* v_out, int rows, int dim,
                                          int num_heads, int head_dim, float eps,
                                          cudaStream_t stream) {
  (void)num_heads;
  const int threads = dim >> 3;  // 192 threads for dim=1536 (8 BF16/thread)
  qkv_split_rmsnorm_rope3d_kernel<<<rows, threads, 0, stream>>>(
      static_cast<const __nv_bfloat16*>(qkv_gemm), static_cast<const __nv_bfloat16*>(bias),
      static_cast<const __nv_bfloat16*>(qn_w), static_cast<const __nv_bfloat16*>(kn_w),
      reinterpret_cast<const float2*>(rope_cs), static_cast<__nv_bfloat16*>(q_out),
      static_cast<__nv_bfloat16*>(k_out), static_cast<__nv_bfloat16*>(v_out), dim, head_dim, eps);
}

void launch_bias_rmsnorm_bf16(const void* gemm_out, const void* bias, const void* norm_w, void* dst,
                              int rows, int dim, float eps, cudaStream_t stream) {
  const int threads = dim >> 3;
  bias_rmsnorm_vec8_kernel<<<rows, threads, 0, stream>>>(
      static_cast<const __nv_bfloat16*>(gemm_out), static_cast<const __nv_bfloat16*>(bias),
      static_cast<const __nv_bfloat16*>(norm_w), static_cast<__nv_bfloat16*>(dst), dim, eps);
}

void launch_flash_attn_d128_bf16(const void* q, const void* k, const void* v, void* out, int batch,
                                 int seq_q, int seq_kv, int num_heads, cudaStream_t stream) {
  const dim3 grid((seq_q + 63) / 64, num_heads, batch);
  flash_attn_d128_bf16_kernel<<<grid, 128, 0, stream>>>(
      static_cast<const __nv_bfloat16*>(q), static_cast<const __nv_bfloat16*>(k),
      static_cast<const __nv_bfloat16*>(v), static_cast<__nv_bfloat16*>(out), seq_q, seq_kv,
      num_heads);
}

void launch_lab_match_to_rgb_and_tail9_fp16(const void* cthw_in, const float* src_stats,
                                            const float ref_lab[6], float strength,
                                            std::uint8_t* rgb_u8_out, void* tail9_fp16_opt,
                                            int frames, int hw_len, cudaStream_t stream,
                                            const float* from_lab) {
  const int total = frames * hw_len;
  lab_match_to_rgb_and_tail9_kernel<<<(total + 255) / 256, 256, 0, stream>>>(
      static_cast<const __half*>(cthw_in), src_stats, ref_lab[0], ref_lab[1], ref_lab[2],
      ref_lab[3], ref_lab[4], ref_lab[5], strength, rgb_u8_out,
      static_cast<__half*>(tail9_fp16_opt), frames, hw_len, from_lab);
}

void launch_euler_step_bf16(void* noise, const void* flow_pred, const void* next_eps,
                            const void* motion_prefix, float t_cur, float t_next, int grid_f,
                            int hw_len, int motion_f, int total_elems, cudaStream_t stream,
                            const void* way, PoseHold hold) {
  euler_step_kernel<<<(total_elems + 255) / 256, 256, 0, stream>>>(
      static_cast<__nv_bfloat16*>(noise), static_cast<const __nv_bfloat16*>(flow_pred),
      static_cast<const __nv_bfloat16*>(next_eps), static_cast<const __nv_bfloat16*>(motion_prefix),
      t_cur, t_next, grid_f, hw_len, motion_f, total_elems, static_cast<const __nv_bfloat16*>(way), hold);
}

void launch_pack_wav2vec_windows_bf16(const void* w2v_fp16, void* first_bf16, void* latter_bf16,
                                      cudaStream_t stream) {
  constexpr int kLatterTotal = 4 * 12 * 12 * 768;
  pack_wav2vec_windows_kernel<<<(kLatterTotal + 255) / 256, 256, 0, stream>>>(
      static_cast<const __half*>(w2v_fp16), static_cast<__nv_bfloat16*>(first_bf16),
      static_cast<__nv_bfloat16*>(latter_bf16));
}

void launch_gaussian_noise_bf16(void* out_bf16, const void* motion_prefix_opt, std::uint64_t seed,
                                int grid_f, int hw_len, int motion_f, int total_elems,
                                cudaStream_t stream) {
  gaussian_noise_kernel<<<(total_elems + 255) / 256, 256, 0, stream>>>(
      static_cast<__nv_bfloat16*>(out_bf16), static_cast<const __nv_bfloat16*>(motion_prefix_opt),
      seed, grid_f, hw_len, motion_f, total_elems);
}

void launch_bf16_to_fp16(const void* src, void* dst, int total_elems, cudaStream_t stream) {
  bf16_to_fp16_kernel<<<(total_elems + 255) / 256, 256, 0, stream>>>(
      static_cast<const __nv_bfloat16*>(src), static_cast<__half*>(dst), total_elems);
}

void launch_fp16_to_bf16(const void* src, void* dst, int total_elems, cudaStream_t stream) {
  fp16_to_bf16_kernel<<<(total_elems + 255) / 256, 256, 0, stream>>>(
      static_cast<const __half*>(src), static_cast<__nv_bfloat16*>(dst), total_elems);
}

void launch_fp16_nchw_to_rgb_u8(const void* src_cthw, std::uint8_t* dst_thwc, int frames,
                                 int hw_len, cudaStream_t stream) {
  const int total = frames * hw_len;
  fp16_nchw_to_rgb_kernel<<<(total + 255) / 256, 256, 0, stream>>>(
      static_cast<const __half*>(src_cthw), dst_thwc, frames, hw_len);
}

void launch_rgb_u8_thwc_to_fp16_cthw(const std::uint8_t* src_thwc, void* dst_cthw, int frames,
                                     int hw_len, cudaStream_t stream) {
  const int total = frames * hw_len;
  rgb_u8_thwc_to_fp16_cthw_kernel<<<(total + 255) / 256, 256, 0, stream>>>(
      src_thwc, static_cast<__half*>(dst_cthw), frames, hw_len);
}

void launch_lab_stats_fp16(const void* cthw, float* stats_out, int frames, int hw_len,
                           cudaStream_t stream) {
  cudaMemsetAsync(stats_out, 0, static_cast<size_t>(frames) * 6 * sizeof(float), stream);
  const dim3 grid(16, frames, 1);
  lab_stats_partial_kernel<<<grid, 256, 0, stream>>>(static_cast<const __half*>(cthw), stats_out,
                                                     frames, hw_len);
  lab_stats_finalize_kernel<<<1, frames, 0, stream>>>(stats_out, frames, hw_len);
}

void launch_lab_match_fp16(void* cthw, const float* src_stats, const float ref_lab[6],
                           float strength, int frames, int hw_len, cudaStream_t stream) {
  const int total = frames * hw_len;
  lab_match_kernel<<<(total + 255) / 256, 256, 0, stream>>>(
      static_cast<__half*>(cthw), src_stats, ref_lab[0], ref_lab[1], ref_lab[2], ref_lab[3],
      ref_lab[4], ref_lab[5], strength, frames, hw_len);
}

void launch_slice_tail9_fp16(const void* src_24f, void* dst_9f, int src_frames, int hw_len,
                             cudaStream_t stream) {
  const int total = 3 * 9 * hw_len;
  slice_tail9_kernel<<<(total + 255) / 256, 256, 0, stream>>>(
      static_cast<const __half*>(src_24f), static_cast<__half*>(dst_9f), src_frames, hw_len);
}

}  // namespace glitter::kernels::flashhead
