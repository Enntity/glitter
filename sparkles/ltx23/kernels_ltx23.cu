#include "kernels_ltx23.hpp"

#include "../sparkqwen/kernels/mxfp8_act_quant.cuh"

#include <cublasLt.h>
#include <cublas_v2.h>
#include <cuda_bf16.h>
#include <cuda_fp8.h>
#include <cuda_runtime.h>
#include <math.h>
#include <stdint.h>

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <mutex>
#include <utility>
#include <vector>

namespace glitter::kernels::ltx23 {

namespace {

cublasHandle_t g_cublas = nullptr;

// ---------------------------------------------------------------------------
// SM121 cuBLASLt NVFP4 (`CUDA_R_4F_E2M1` + `VEC16_UE4M3`) engine
// ---------------------------------------------------------------------------
constexpr std::size_t kLtxCublasLtWorkspaceBytes = 64ull * 1024ull * 1024ull;
constexpr int kLtxMaxHeuristicAlgos = 16;

inline std::size_t ltx_align256(std::size_t x) { return (x + 255ull) & ~255ull; }

struct LtxNvfp4Problem {
  cublasLtMatmulDesc_t desc{nullptr};
  cublasLtMatrixLayout_t la{nullptr};
  cublasLtMatrixLayout_t lb{nullptr};
  cublasLtMatrixLayout_t lc{nullptr};
  cublasLtMatrixLayout_t ld{nullptr};

  ~LtxNvfp4Problem() {
    if (ld) cublasLtMatrixLayoutDestroy(ld);
    if (lc && lc != ld) cublasLtMatrixLayoutDestroy(lc);
    if (lb) cublasLtMatrixLayoutDestroy(lb);
    if (la) cublasLtMatrixLayoutDestroy(la);
    if (desc) cublasLtMatmulDescDestroy(desc);
  }

  // epilogue_kind: 0 = BF16 out, 1 = BF16 out + BIAS, 2 = NVFP4 out + GELU_BIAS!
  // mxfp8: both sides are E4M3 with one power of two for each 32 values, in place of NVFP4.
  bool init(std::uint32_t m, std::uint32_t n, std::uint32_t k, const void* w_sf,
            const void* act_sf, const void* bias_bf16 = nullptr, int epilogue_kind = 0,
            const void* d_out_sf = nullptr, const float* d_scale_one = nullptr,
            bool mxfp8 = false) {
    if (cublasLtMatmulDescCreate(&desc, CUBLAS_COMPUTE_32F, CUDA_R_32F) != CUBLAS_STATUS_SUCCESS) {
      return false;
    }
    const cublasOperation_t ta = CUBLAS_OP_T;
    const cublasOperation_t tb = CUBLAS_OP_N;
    const cublasLtMatmulMatrixScale_t mode = mxfp8 ? CUBLASLT_MATMUL_MATRIX_SCALE_VEC32_UE8M0
                                                   : CUBLASLT_MATMUL_MATRIX_SCALE_VEC16_UE4M3;
    const cudaDataType_t side = mxfp8 ? CUDA_R_8F_E4M3 : CUDA_R_4F_E2M1;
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
    if (epilogue_kind == 2) {
      const cublasLtEpilogue_t ep = CUBLASLT_EPILOGUE_GELU_BIAS;
      const cudaDataType_t bt = CUDA_R_16BF;
      if (!bias_bf16 || !d_out_sf || !d_scale_one ||
          cublasLtMatmulDescSetAttribute(desc, CUBLASLT_MATMUL_DESC_D_OUT_SCALE_MODE, &mode,
                                         sizeof(mode)) != CUBLAS_STATUS_SUCCESS ||
          cublasLtMatmulDescSetAttribute(desc, CUBLASLT_MATMUL_DESC_D_OUT_SCALE_POINTER, &d_out_sf,
                                         sizeof(d_out_sf)) != CUBLAS_STATUS_SUCCESS ||
          cublasLtMatmulDescSetAttribute(desc, CUBLASLT_MATMUL_DESC_D_SCALE_POINTER, &d_scale_one,
                                         sizeof(d_scale_one)) != CUBLAS_STATUS_SUCCESS ||
          cublasLtMatmulDescSetAttribute(desc, CUBLASLT_MATMUL_DESC_EPILOGUE, &ep, sizeof(ep)) !=
              CUBLAS_STATUS_SUCCESS ||
          cublasLtMatmulDescSetAttribute(desc, CUBLASLT_MATMUL_DESC_BIAS_POINTER, &bias_bf16,
                                         sizeof(bias_bf16)) != CUBLAS_STATUS_SUCCESS ||
          cublasLtMatmulDescSetAttribute(desc, CUBLASLT_MATMUL_DESC_BIAS_DATA_TYPE, &bt,
                                         sizeof(bt)) != CUBLAS_STATUS_SUCCESS) {
        return false;
      }
    } else if (bias_bf16 != nullptr || epilogue_kind == 1) {
      const cublasLtEpilogue_t ep = CUBLASLT_EPILOGUE_BIAS;
      const cudaDataType_t bt = CUDA_R_16BF;
      if (!bias_bf16 ||
          cublasLtMatmulDescSetAttribute(desc, CUBLASLT_MATMUL_DESC_EPILOGUE, &ep, sizeof(ep)) !=
              CUBLAS_STATUS_SUCCESS ||
          cublasLtMatmulDescSetAttribute(desc, CUBLASLT_MATMUL_DESC_BIAS_POINTER, &bias_bf16,
                                         sizeof(bias_bf16)) != CUBLAS_STATUS_SUCCESS ||
          cublasLtMatmulDescSetAttribute(desc, CUBLASLT_MATMUL_DESC_BIAS_DATA_TYPE, &bt,
                                         sizeof(bt)) != CUBLAS_STATUS_SUCCESS) {
        return false;
      }
    }
    if (cublasLtMatrixLayoutCreate(&la, side, k, n, k) != CUBLAS_STATUS_SUCCESS ||
        cublasLtMatrixLayoutCreate(&lb, side, k, m, k) != CUBLAS_STATUS_SUCCESS) {
      return false;
    }
    if (epilogue_kind == 2) {
      if (cublasLtMatrixLayoutCreate(&lc, CUDA_R_16BF, n, m, n) != CUBLAS_STATUS_SUCCESS ||
          cublasLtMatrixLayoutCreate(&ld, CUDA_R_4F_E2M1, n, m, n) != CUBLAS_STATUS_SUCCESS) {
        return false;
      }
    } else {
      if (cublasLtMatrixLayoutCreate(&ld, CUDA_R_16BF, n, m, n) != CUBLAS_STATUS_SUCCESS) {
        return false;
      }
      lc = ld;
    }
    return true;
  }
};

constexpr std::uint8_t kLtxMxfp8Key = 0x80;  // beside the epilogue in LtxAlgoKey

struct LtxAlgoKey {
  std::uint32_t m;
  std::uint32_t n;
  std::uint32_t k;
  std::uint8_t epilogue_kind{0};
  bool operator==(const LtxAlgoKey& o) const {
    return m == o.m && n == o.n && k == o.k && epilogue_kind == o.epilogue_kind;
  }
};

struct LtxCublasLtCtx {
  std::mutex mu;
  bool initialized{false};
  bool ok{false};
  cublasLtHandle_t handle{nullptr};
  void* workspace{nullptr};
  float* d_one{nullptr};
  std::vector<std::pair<LtxAlgoKey, cublasLtMatmulAlgo_t>> cache;

  bool ensure_init() {
    std::lock_guard<std::mutex> lk(mu);
    if (initialized) return ok;
    initialized = true;
    if (cublasLtCreate(&handle) != CUBLAS_STATUS_SUCCESS) {
      handle = nullptr;
      return false;
    }
    if (cudaMalloc(&workspace, kLtxCublasLtWorkspaceBytes) != cudaSuccess ||
        cudaMalloc(&d_one, sizeof(float)) != cudaSuccess) {
      if (workspace) cudaFree(workspace);
      if (d_one) cudaFree(d_one);
      cublasLtDestroy(handle);
      handle = nullptr;
      workspace = nullptr;
      d_one = nullptr;
      return false;
    }
    const float one = 1.0f;
    (void)cudaMemcpy(d_one, &one, sizeof(float), cudaMemcpyHostToDevice);
    ok = true;
    return true;
  }

  ~LtxCublasLtCtx() {
    if (d_one) cudaFree(d_one);
    if (workspace) cudaFree(workspace);
    if (handle) cublasLtDestroy(handle);
  }
};

LtxCublasLtCtx& ltx_lt_ctx() {
  static LtxCublasLtCtx ctx;
  return ctx;
}

cublasStatus_t ltx_run_matmul(LtxCublasLtCtx& ctx, const LtxNvfp4Problem& p,
                              const cublasLtMatmulAlgo_t& algo, float alpha, const void* w_fp4,
                              const void* act_fp4, void* c_buf, void* d_buf, cudaStream_t s) {
  const float beta = 0.0f;
  return cublasLtMatmul(ctx.handle, p.desc, &alpha, w_fp4, p.la, act_fp4, p.lb, &beta, c_buf,
                        p.lc, d_buf, p.ld, &algo, ctx.workspace, kLtxCublasLtWorkspaceBytes, s);
}

int ltx_get_heuristics(LtxCublasLtCtx& ctx, const LtxNvfp4Problem& p,
                       cublasLtMatmulHeuristicResult_t out[kLtxMaxHeuristicAlgos]) {
  cublasLtMatmulPreference_t pref = nullptr;
  if (cublasLtMatmulPreferenceCreate(&pref) != CUBLAS_STATUS_SUCCESS) return 0;
  const std::size_t ws = kLtxCublasLtWorkspaceBytes;
  (void)cublasLtMatmulPreferenceSetAttribute(pref, CUBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES, &ws,
                                             sizeof(ws));
  int returned = 0;
  const cublasStatus_t st = cublasLtMatmulAlgoGetHeuristic(
      ctx.handle, p.desc, p.la, p.lb, p.lc, p.ld, pref, kLtxMaxHeuristicAlgos, out, &returned);
  cublasLtMatmulPreferenceDestroy(pref);
  if (st != CUBLAS_STATUS_SUCCESS || returned <= 0) return 0;
  return std::min(returned, kLtxMaxHeuristicAlgos);
}

bool ltx_select_best_algo(LtxCublasLtCtx& ctx, const LtxNvfp4Problem& p, LtxAlgoKey key,
                          float alpha, const void* w_fp4, const void* act_fp4, void* c_buf,
                          void* d_buf, cudaStream_t s, cublasLtMatmulAlgo_t& out_algo) {
  {
    std::lock_guard<std::mutex> lk(ctx.mu);
    for (const auto& entry : ctx.cache) {
      if (entry.first == key) {
        out_algo = entry.second;
        return true;
      }
    }
  }
  cublasLtMatmulHeuristicResult_t cands[kLtxMaxHeuristicAlgos]{};
  const int n_cands = ltx_get_heuristics(ctx, p, cands);
  if (n_cands <= 0) return false;

  cublasLtMatmulAlgo_t best = cands[0].algo;
  float best_ms = std::numeric_limits<float>::infinity();
  bool any_ok = false;

  cudaEvent_t e0 = nullptr, e1 = nullptr;
  if (cudaEventCreate(&e0) == cudaSuccess && cudaEventCreate(&e1) == cudaSuccess) {
    for (int i = 0; i < n_cands; ++i) {
      if (ltx_run_matmul(ctx, p, cands[i].algo, alpha, w_fp4, act_fp4, c_buf, d_buf, s) !=
          CUBLAS_STATUS_SUCCESS) {
        continue;
      }
      any_ok = true;
      (void)ltx_run_matmul(ctx, p, cands[i].algo, alpha, w_fp4, act_fp4, c_buf, d_buf, s);
      (void)cudaEventRecord(e0, s);
      for (int t = 0; t < 5; ++t) {
        (void)ltx_run_matmul(ctx, p, cands[i].algo, alpha, w_fp4, act_fp4, c_buf, d_buf, s);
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

// ---------------------------------------------------------------------------
// Device helpers: SM121 hardware FP4 pack + 128x4 swizzle + block reductions
// ---------------------------------------------------------------------------
__device__ __forceinline__ float b2f(__nv_bfloat16 v) { return __bfloat162float(v); }
__device__ __forceinline__ __nv_bfloat16 f2b(float v) { return __float2bfloat16(v); }

__device__ __forceinline__ size_t ltx_sf_swz(unsigned int r, unsigned int kb, unsigned int k_pad) {
  return ((static_cast<size_t>(r >> 7) * (k_pad >> 2) + (kb >> 2)) << 9) +
         ((r & 31u) << 4) + (((r >> 5) & 3u) << 2) + (kb & 3u);
}

#if !defined(__CUDA_ARCH__) || __CUDA_ARCH__ < 1200
__device__ __forceinline__ uint8_t ltx_float_to_e2m1_fallback(float x) {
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

__device__ __forceinline__ void ltx_quant16_pack(const float v[16], float amax, uint8_t& sf_out,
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
    const unsigned int b = ltx_float_to_e2m1_fallback(v[2 * k] * inv) |
                           (ltx_float_to_e2m1_fallback(v[2 * k + 1] * inv) << 4);
    p0 |= b << (8 * k);
  }
#pragma unroll
  for (int k = 0; k < 4; ++k) {
    const unsigned int b = ltx_float_to_e2m1_fallback(v[8 + 2 * k] * inv) |
                           (ltx_float_to_e2m1_fallback(v[8 + 2 * k + 1] * inv) << 4);
    p1 |= b << (8 * k);
  }
#endif
  packed_out = make_uint2(p0, p1);
}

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

__device__ __forceinline__ float2 block_sum2(float v0, float v1, float* smem) {
  const int tid = threadIdx.x;
  const int lane = tid & 31;
  const int wid = tid >> 5;
  v0 = warp_sum(v0);
  v1 = warp_sum(v1);
  if (lane == 0) {
    smem[wid] = v0;
    smem[32 + wid] = v1;
  }
  __syncthreads();
  const int nw = (blockDim.x + 31) >> 5;
  float r0 = (tid < nw) ? smem[tid] : 0.0f;
  float r1 = (tid < nw) ? smem[32 + tid] : 0.0f;
  if (wid == 0) {
    r0 = warp_sum(r0);
    r1 = warp_sum(r1);
    if (lane == 0) {
      smem[0] = r0;
      smem[32] = r1;
    }
  }
  __syncthreads();
  const float2 res = make_float2(smem[0], smem[32]);
  __syncthreads();
  return res;
}

// ---------------------------------------------------------------------------
// NVFP4 scale swizzle & standalone activation quantize
// ---------------------------------------------------------------------------
__global__ void ltx_swizzle_sf_kernel(const uint8_t* __restrict__ src, uint8_t* __restrict__ dst,
                                      unsigned int R, unsigned int K_blks) {
  const unsigned int r_pad = (R + 127u) & ~127u;
  const unsigned int k_pad = (K_blks + 3u) & ~3u;
  const size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (idx >= static_cast<size_t>(r_pad) * k_pad) return;
  const unsigned int r = static_cast<unsigned int>(idx / k_pad);
  const unsigned int kb = static_cast<unsigned int>(idx % k_pad);
  const uint8_t v = (r < R && kb < K_blks) ? src[static_cast<size_t>(r) * K_blks + kb] : 0u;
  dst[ltx_sf_swz(r, kb, k_pad)] = v;
}

__global__ void __launch_bounds__(256)
    ltx_quant_fp4_swizzled_kernel(const __nv_bfloat16* __restrict__ x, uint8_t* __restrict__ q,
                                  uint8_t* __restrict__ s_swz, float pre_scale, unsigned int rows,
                                  unsigned int K) {
  const unsigned int k_blks = K >> 4;
  const unsigned int k_pad = (k_blks + 3u) & ~3u;
  const unsigned int m_pad = (rows + 127u) & ~127u;
  const size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (idx >= static_cast<size_t>(m_pad) * k_pad) return;
  const unsigned int r = static_cast<unsigned int>(idx / k_pad);
  const unsigned int kb = static_cast<unsigned int>(idx % k_pad);
  if (r >= rows || kb >= k_blks) {
    s_swz[ltx_sf_swz(r, kb, k_pad)] = 0u;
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
    v[2 * k] = __uint_as_float(w[k] << 16) * pre_scale;
    v[2 * k + 1] = __uint_as_float(w[k] & 0xFFFF0000u) * pre_scale;
    amax = fmaxf(amax, fmaxf(fabsf(v[2 * k]), fabsf(v[2 * k + 1])));
  }
  uint8_t sf = 0;
  uint2 pk{};
  ltx_quant16_pack(v, amax, sf, pk);
  s_swz[ltx_sf_swz(r, kb, k_pad)] = sf;
  reinterpret_cast<uint2*>(q + static_cast<size_t>(r) * (K >> 1))[kb] = pk;
}

// One thread for 8 values, four in a row for the 32 that share a scale.
__global__ void __launch_bounds__(256)
    ltx_quant_fp8_swizzled_kernel(const __nv_bfloat16* __restrict__ x, uint8_t* __restrict__ q,
                                  uint8_t* __restrict__ s_swz, unsigned int rows, unsigned int K) {
  const unsigned int per_row = K >> 3;
  const unsigned int k_pad = ((K >> 5) + 3u) & ~3u;
  const size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  const bool live = idx < static_cast<size_t>(rows) * per_row;
  uint4 raw = make_uint4(0u, 0u, 0u, 0u);
  if (live) raw = reinterpret_cast<const uint4*>(x)[idx];
  const unsigned int w[4] = {raw.x, raw.y, raw.z, raw.w};
  float v[8];
#pragma unroll
  for (int j = 0; j < 4; ++j) {
    v[2 * j] = __uint_as_float(w[j] << 16);
    v[2 * j + 1] = __uint_as_float(w[j] & 0xFFFF0000u);
  }
  uint2 packed;
  const uint8_t s = mx_quant8_quad(v, packed);
  if (!live) return;
  reinterpret_cast<uint2*>(q)[idx] = packed;
  const unsigned int r = static_cast<unsigned int>(idx / per_row);
  const unsigned int c = static_cast<unsigned int>(idx % per_row);
  if ((c & 3u) != 0u) return;
  s_swz[mx_sf_offset(r, c >> 2, k_pad)] = s;
  if ((c >> 2) + 1u == (K >> 5)) mx_sf_zero_pad(s_swz, r, K >> 5, k_pad);
}

// ---------------------------------------------------------------------------
// 1-pass RMSNorm (parameter-free) + AdaLN(shift, scale) -> NVFP4 + optional BF16
// Grid: (m_pad), Block: (dim/16 = 256 for dim=4096, 128 for dim=2048).
// Each thread owns 16 contiguous elements (1 NVFP4 block)!
// ---------------------------------------------------------------------------
__global__ void rmsnorm_adaln_dual_bf16_fp4_kernel(
    const __nv_bfloat16* __restrict__ x, const __nv_bfloat16* __restrict__ block_sst,
    const __nv_bfloat16* __restrict__ t_mod, __nv_bfloat16* __restrict__ norm_bf16_opt,
    uint8_t* __restrict__ q_out, uint8_t* __restrict__ sf_swz, int rows, int dim, int n_clean,
    int k_ts, int num_slots, int shift_slot, int scale_slot, float eps) {
  __shared__ float smem[32];
  const unsigned int row = blockIdx.x;
  const unsigned int tid = threadIdx.x;
  const unsigned int groups = static_cast<unsigned int>(dim >> 4);
  const unsigned int k_pad = (groups + 3u) & ~3u;
  if (row >= static_cast<unsigned int>(rows)) {
    if (tid < k_pad && sf_swz != nullptr) sf_swz[ltx_sf_swz(row, tid, k_pad)] = 0u;
    return;
  }

  float v[16];
  float lsq = 0.0f;
  if (tid < groups) {
    const __nv_bfloat16* xr = x + static_cast<size_t>(row) * dim + static_cast<size_t>(tid) * 16u;
    const uint4 u0 = reinterpret_cast<const uint4*>(xr)[0];
    const uint4 u1 = reinterpret_cast<const uint4*>(xr)[1];
    const unsigned int w[8] = {u0.x, u0.y, u0.z, u0.w, u1.x, u1.y, u1.z, u1.w};
#pragma unroll
    for (int i = 0; i < 8; ++i) {
      const float a = __uint_as_float(w[i] << 16);
      const float b = __uint_as_float(w[i] & 0xFFFF0000u);
      v[2 * i] = a;
      v[2 * i + 1] = b;
      lsq = fmaf(a, a, fmaf(b, b, lsq));
    }
  }
  const float inv_rms = rsqrtf(block_sum(lsq, smem) / static_cast<float>(dim) + eps);

  if (tid < groups) {
    const int t_idx = (k_ts > 1 && static_cast<int>(row) >= n_clean) ? 1 : 0;
    const size_t goff = static_cast<size_t>(tid) * 16u;
    const size_t t_base = static_cast<size_t>(t_idx) * num_slots * dim;
    const __nv_bfloat16* bsh_p = block_sst + static_cast<size_t>(shift_slot) * dim + goff;
    const __nv_bfloat16* bsc_p = block_sst + static_cast<size_t>(scale_slot) * dim + goff;
    const __nv_bfloat16* tsh_p = t_mod + t_base + static_cast<size_t>(shift_slot) * dim + goff;
    const __nv_bfloat16* tsc_p = t_mod + t_base + static_cast<size_t>(scale_slot) * dim + goff;

    const uint4 bsh0 = __ldg(reinterpret_cast<const uint4*>(bsh_p) + 0);
    const uint4 bsh1 = __ldg(reinterpret_cast<const uint4*>(bsh_p) + 1);
    const uint4 bsc0 = __ldg(reinterpret_cast<const uint4*>(bsc_p) + 0);
    const uint4 bsc1 = __ldg(reinterpret_cast<const uint4*>(bsc_p) + 1);
    const uint4 tsh0 = __ldg(reinterpret_cast<const uint4*>(tsh_p) + 0);
    const uint4 tsh1 = __ldg(reinterpret_cast<const uint4*>(tsh_p) + 1);
    const uint4 tsc0 = __ldg(reinterpret_cast<const uint4*>(tsc_p) + 0);
    const uint4 tsc1 = __ldg(reinterpret_cast<const uint4*>(tsc_p) + 1);

    const unsigned int bsh[8] = {bsh0.x, bsh0.y, bsh0.z, bsh0.w, bsh1.x, bsh1.y, bsh1.z, bsh1.w};
    const unsigned int bsc[8] = {bsc0.x, bsc0.y, bsc0.z, bsc0.w, bsc1.x, bsc1.y, bsc1.z, bsc1.w};
    const unsigned int tsh[8] = {tsh0.x, tsh0.y, tsh0.z, tsh0.w, tsh1.x, tsh1.y, tsh1.z, tsh1.w};
    const unsigned int tsc[8] = {tsc0.x, tsc0.y, tsc0.z, tsc0.w, tsc1.x, tsc1.y, tsc1.z, tsc1.w};

    uint4 out0{}, out1{};
    auto* ob0 = reinterpret_cast<__nv_bfloat162*>(&out0);
    auto* ob1 = reinterpret_cast<__nv_bfloat162*>(&out1);
    float amax = 0.0f;
#pragma unroll
    for (int i = 0; i < 8; ++i) {
      const float sh0 = __uint_as_float(bsh[i] << 16) + __uint_as_float(tsh[i] << 16);
      const float sh1 = __uint_as_float(bsh[i] & 0xFFFF0000u) + __uint_as_float(tsh[i] & 0xFFFF0000u);
      const float sc0 = __uint_as_float(bsc[i] << 16) + __uint_as_float(tsc[i] << 16);
      const float sc1 = __uint_as_float(bsc[i] & 0xFFFF0000u) + __uint_as_float(tsc[i] & 0xFFFF0000u);
      const float y0 = fmaf(v[2 * i] * inv_rms, 1.0f + sc0, sh0);
      const float y1 = fmaf(v[2 * i + 1] * inv_rms, 1.0f + sc1, sh1);
      v[2 * i] = y0;
      v[2 * i + 1] = y1;
      amax = fmaxf(amax, fmaxf(fabsf(y0), fabsf(y1)));
      if (norm_bf16_opt != nullptr) {
        if (i < 4) ob0[i] = __floats2bfloat162_rn(y0, y1);
        else ob1[i - 4] = __floats2bfloat162_rn(y0, y1);
      }
    }
    if (norm_bf16_opt != nullptr) {
      __nv_bfloat16* dst = norm_bf16_opt + static_cast<size_t>(row) * dim + goff;
      reinterpret_cast<uint4*>(dst)[0] = out0;
      reinterpret_cast<uint4*>(dst)[1] = out1;
    }
    if (q_out != nullptr && sf_swz != nullptr) {
      uint8_t sf = 0;
      uint2 pk{};
      ltx_quant16_pack(v, amax, sf, pk);
      sf_swz[ltx_sf_swz(row, tid, k_pad)] = sf;
      reinterpret_cast<uint2*>(q_out + static_cast<size_t>(row) * (dim >> 1))[tid] = pk;
    }
  } else if (tid < k_pad && sf_swz != nullptr) {
    sf_swz[ltx_sf_swz(row, tid, k_pad)] = 0u;
  }
}

// ---------------------------------------------------------------------------
// 1-pass FUSED Gated Residual Update (vx += (gemm+b)*gate) + NEXT RMSNorm + AdaLN -> NVFP4!
// Grid: (m_pad), Block: (dim/16 = 256). Each thread owns 16 contiguous elements (1 NVFP4 block).
// Eliminates 1 full-sequence DRAM read of vx per sub-layer (4x/layer = 1.54 GB/step!).
// ---------------------------------------------------------------------------
template <bool EMIT_AUX>
__global__ void resid_gate_rmsnorm_adaln_fp4_kernel(
    const __nv_bfloat16* __restrict__ gemm_out, const __nv_bfloat16* __restrict__ bias,
    const __nv_bfloat16* __restrict__ resid_sst, const __nv_bfloat16* __restrict__ resid_t_mod,
    __nv_bfloat16* __restrict__ vx_inout, int resid_mode, int resid_num_slots, int resid_gate_slot,
    const __nv_bfloat16* __restrict__ next_sst, const __nv_bfloat16* __restrict__ next_t_mod,
    int next_num_slots, int next_shift_slot, int next_scale_slot,
    __nv_bfloat16* __restrict__ norm_bf16_opt, uint8_t* __restrict__ q_out,
    uint8_t* __restrict__ sf_swz, uint8_t* __restrict__ q_aux, uint8_t* __restrict__ sf_aux,
    int aux_shift_slot, int aux_scale_slot, int rows, int dim, int n_clean, int k_ts, float eps) {
  __shared__ float smem[32];
  const unsigned int row = blockIdx.x;
  const unsigned int tid = threadIdx.x;
  const unsigned int groups = static_cast<unsigned int>(dim >> 4);
  const unsigned int k_pad = (groups + 3u) & ~3u;
  if (row >= static_cast<unsigned int>(rows)) {
    if (tid < k_pad) {
      if (sf_swz != nullptr) sf_swz[ltx_sf_swz(row, tid, k_pad)] = 0u;
      if constexpr (EMIT_AUX) {
        if (sf_aux != nullptr) sf_aux[ltx_sf_swz(row, tid, k_pad)] = 0u;
      }
    }
    return;
  }

  float v[16];
  float lsq = 0.0f;
  const int t_idx = (k_ts > 1 && static_cast<int>(row) >= n_clean) ? 1 : 0;
  const size_t goff = static_cast<size_t>(tid) * 16u;

  if (tid < groups) {
    const size_t row_off = static_cast<size_t>(row) * dim + goff;
    const uint4 g0 = reinterpret_cast<const uint4*>(gemm_out + row_off)[0];
    const uint4 g1 = reinterpret_cast<const uint4*>(gemm_out + row_off)[1];
    const uint4 x0 = reinterpret_cast<const uint4*>(vx_inout + row_off)[0];
    const uint4 x1 = reinterpret_cast<const uint4*>(vx_inout + row_off)[1];
    const uint4 b0 = __ldg(reinterpret_cast<const uint4*>(bias + goff) + 0);
    const uint4 b1 = __ldg(reinterpret_cast<const uint4*>(bias + goff) + 1);

    const __nv_bfloat16* rs_p = resid_sst + static_cast<size_t>(resid_gate_slot) * dim + goff;
    const uint4 rs0 = __ldg(reinterpret_cast<const uint4*>(rs_p) + 0);
    const uint4 rs1 = __ldg(reinterpret_cast<const uint4*>(rs_p) + 1);
    const __nv_bfloat16* rt_p =
        (resid_mode == 3)
            ? (resid_t_mod + goff)
            : (resid_t_mod +
               (static_cast<size_t>(t_idx) * resid_num_slots + resid_gate_slot) * dim + goff);
    const uint4 rt0 = __ldg(reinterpret_cast<const uint4*>(rt_p) + 0);
    const uint4 rt1 = __ldg(reinterpret_cast<const uint4*>(rt_p) + 1);

    const unsigned int ga[8] = {g0.x, g0.y, g0.z, g0.w, g1.x, g1.y, g1.z, g1.w};
    const unsigned int xa[8] = {x0.x, x0.y, x0.z, x0.w, x1.x, x1.y, x1.z, x1.w};
    const unsigned int ba[8] = {b0.x, b0.y, b0.z, b0.w, b1.x, b1.y, b1.z, b1.w};
    const unsigned int rsa[8] = {rs0.x, rs0.y, rs0.z, rs0.w, rs1.x, rs1.y, rs1.z, rs1.w};
    const unsigned int rta[8] = {rt0.x, rt0.y, rt0.z, rt0.w, rt1.x, rt1.y, rt1.z, rt1.w};

    uint4 vx0{}, vx1{};
    auto* vxb0 = reinterpret_cast<__nv_bfloat162*>(&vx0);
    auto* vxb1 = reinterpret_cast<__nv_bfloat162*>(&vx1);
#pragma unroll
    for (int i = 0; i < 8; ++i) {
      const float val0 = __uint_as_float(ga[i] << 16) + __uint_as_float(ba[i] << 16);
      const float val1 = __uint_as_float(ga[i] & 0xFFFF0000u) + __uint_as_float(ba[i] & 0xFFFF0000u);
      const float gt0 = __uint_as_float(rsa[i] << 16) + __uint_as_float(rta[i] << 16);
      const float gt1 =
          __uint_as_float(rsa[i] & 0xFFFF0000u) + __uint_as_float(rta[i] & 0xFFFF0000u);
      const float nx0 = fmaf(val0, gt0, __uint_as_float(xa[i] << 16));
      const float nx1 = fmaf(val1, gt1, __uint_as_float(xa[i] & 0xFFFF0000u));
      // Match BF16 rounding of stored residual state before RMSNorm
      const __nv_bfloat162 nb = __floats2bfloat162_rn(nx0, nx1);
      if (i < 4) vxb0[i] = nb;
      else vxb1[i - 4] = nb;
      const float2 nf = __bfloat1622float2(nb);
      v[2 * i] = nf.x;
      v[2 * i + 1] = nf.y;
      lsq = fmaf(nf.x, nf.x, fmaf(nf.y, nf.y, lsq));
    }
    reinterpret_cast<uint4*>(vx_inout + row_off)[0] = vx0;
    reinterpret_cast<uint4*>(vx_inout + row_off)[1] = vx1;
  }

  const float inv_rms = rsqrtf(block_sum(lsq, smem) / static_cast<float>(dim) + eps);

  if (tid < groups) {
    const size_t t_base = static_cast<size_t>(t_idx) * next_num_slots * dim;
    if constexpr (EMIT_AUX) {
      const __nv_bfloat16* ash_p = next_sst + static_cast<size_t>(aux_shift_slot) * dim + goff;
      const __nv_bfloat16* asc_p = next_sst + static_cast<size_t>(aux_scale_slot) * dim + goff;
      const __nv_bfloat16* tash_p =
          next_t_mod + t_base + static_cast<size_t>(aux_shift_slot) * dim + goff;
      const __nv_bfloat16* tasc_p =
          next_t_mod + t_base + static_cast<size_t>(aux_scale_slot) * dim + goff;
      const uint4 ash0 = __ldg(reinterpret_cast<const uint4*>(ash_p) + 0);
      const uint4 ash1 = __ldg(reinterpret_cast<const uint4*>(ash_p) + 1);
      const uint4 asc0 = __ldg(reinterpret_cast<const uint4*>(asc_p) + 0);
      const uint4 asc1 = __ldg(reinterpret_cast<const uint4*>(asc_p) + 1);
      const uint4 tash0 = __ldg(reinterpret_cast<const uint4*>(tash_p) + 0);
      const uint4 tash1 = __ldg(reinterpret_cast<const uint4*>(tash_p) + 1);
      const uint4 tasc0 = __ldg(reinterpret_cast<const uint4*>(tasc_p) + 0);
      const uint4 tasc1 = __ldg(reinterpret_cast<const uint4*>(tasc_p) + 1);
      const unsigned int ash[8] = {ash0.x, ash0.y, ash0.z, ash0.w, ash1.x, ash1.y, ash1.z, ash1.w};
      const unsigned int asc[8] = {asc0.x, asc0.y, asc0.z, asc0.w, asc1.x, asc1.y, asc1.z, asc1.w};
      const unsigned int tash[8] = {tash0.x, tash0.y, tash0.z, tash0.w, tash1.x, tash1.y, tash1.z, tash1.w};
      const unsigned int tasc[8] = {tasc0.x, tasc0.y, tasc0.z, tasc0.w, tasc1.x, tasc1.y, tasc1.z, tasc1.w};
      float va[16];
      float amax_a = 0.0f;
#pragma unroll
      for (int i = 0; i < 8; ++i) {
        const float sh0 = __uint_as_float(ash[i] << 16) + __uint_as_float(tash[i] << 16);
        const float sh1 = __uint_as_float(ash[i] & 0xFFFF0000u) + __uint_as_float(tash[i] & 0xFFFF0000u);
        const float sc0 = __uint_as_float(asc[i] << 16) + __uint_as_float(tasc[i] << 16);
        const float sc1 = __uint_as_float(asc[i] & 0xFFFF0000u) + __uint_as_float(tasc[i] & 0xFFFF0000u);
        const float y0 = fmaf(v[2 * i] * inv_rms, 1.0f + sc0, sh0);
        const float y1 = fmaf(v[2 * i + 1] * inv_rms, 1.0f + sc1, sh1);
        va[2 * i] = y0;
        va[2 * i + 1] = y1;
        amax_a = fmaxf(amax_a, fmaxf(fabsf(y0), fabsf(y1)));
      }
      uint8_t sfa = 0;
      uint2 pka{};
      ltx_quant16_pack(va, amax_a, sfa, pka);
      sf_aux[ltx_sf_swz(row, tid, k_pad)] = sfa;
      reinterpret_cast<uint2*>(q_aux + static_cast<size_t>(row) * (dim >> 1))[tid] = pka;
    }
    const __nv_bfloat16* bsh_p = next_sst + static_cast<size_t>(next_shift_slot) * dim + goff;
    const __nv_bfloat16* bsc_p = next_sst + static_cast<size_t>(next_scale_slot) * dim + goff;
    const __nv_bfloat16* tsh_p =
        next_t_mod + t_base + static_cast<size_t>(next_shift_slot) * dim + goff;
    const __nv_bfloat16* tsc_p =
        next_t_mod + t_base + static_cast<size_t>(next_scale_slot) * dim + goff;

    const uint4 bsh0 = __ldg(reinterpret_cast<const uint4*>(bsh_p) + 0);
    const uint4 bsh1 = __ldg(reinterpret_cast<const uint4*>(bsh_p) + 1);
    const uint4 bsc0 = __ldg(reinterpret_cast<const uint4*>(bsc_p) + 0);
    const uint4 bsc1 = __ldg(reinterpret_cast<const uint4*>(bsc_p) + 1);
    const uint4 tsh0 = __ldg(reinterpret_cast<const uint4*>(tsh_p) + 0);
    const uint4 tsh1 = __ldg(reinterpret_cast<const uint4*>(tsh_p) + 1);
    const uint4 tsc0 = __ldg(reinterpret_cast<const uint4*>(tsc_p) + 0);
    const uint4 tsc1 = __ldg(reinterpret_cast<const uint4*>(tsc_p) + 1);

    const unsigned int bsh[8] = {bsh0.x, bsh0.y, bsh0.z, bsh0.w, bsh1.x, bsh1.y, bsh1.z, bsh1.w};
    const unsigned int bsc[8] = {bsc0.x, bsc0.y, bsc0.z, bsc0.w, bsc1.x, bsc1.y, bsc1.z, bsc1.w};
    const unsigned int tsh[8] = {tsh0.x, tsh0.y, tsh0.z, tsh0.w, tsh1.x, tsh1.y, tsh1.z, tsh1.w};
    const unsigned int tsc[8] = {tsc0.x, tsc0.y, tsc0.z, tsc0.w, tsc1.x, tsc1.y, tsc1.z, tsc1.w};

    uint4 out0{}, out1{};
    auto* ob0 = reinterpret_cast<__nv_bfloat162*>(&out0);
    auto* ob1 = reinterpret_cast<__nv_bfloat162*>(&out1);
    float amax = 0.0f;
#pragma unroll
    for (int i = 0; i < 8; ++i) {
      const float sh0 = __uint_as_float(bsh[i] << 16) + __uint_as_float(tsh[i] << 16);
      const float sh1 =
          __uint_as_float(bsh[i] & 0xFFFF0000u) + __uint_as_float(tsh[i] & 0xFFFF0000u);
      const float sc0 = __uint_as_float(bsc[i] << 16) + __uint_as_float(tsc[i] << 16);
      const float sc1 =
          __uint_as_float(bsc[i] & 0xFFFF0000u) + __uint_as_float(tsc[i] & 0xFFFF0000u);
      const float y0 = fmaf(v[2 * i] * inv_rms, 1.0f + sc0, sh0);
      const float y1 = fmaf(v[2 * i + 1] * inv_rms, 1.0f + sc1, sh1);
      v[2 * i] = y0;
      v[2 * i + 1] = y1;
      amax = fmaxf(amax, fmaxf(fabsf(y0), fabsf(y1)));
      if (norm_bf16_opt != nullptr) {
        if (i < 4) ob0[i] = __floats2bfloat162_rn(y0, y1);
        else ob1[i - 4] = __floats2bfloat162_rn(y0, y1);
      }
    }
    if (norm_bf16_opt != nullptr) {
      __nv_bfloat16* dst = norm_bf16_opt + static_cast<size_t>(row) * dim + goff;
      reinterpret_cast<uint4*>(dst)[0] = out0;
      reinterpret_cast<uint4*>(dst)[1] = out1;
    }
    uint8_t sf = 0;
    uint2 pk{};
    ltx_quant16_pack(v, amax, sf, pk);
    sf_swz[ltx_sf_swz(row, tid, k_pad)] = sf;
    reinterpret_cast<uint2*>(q_out + static_cast<size_t>(row) * (dim >> 1))[tid] = pk;
  } else if (tid < k_pad) {
    if (sf_swz != nullptr) sf_swz[ltx_sf_swz(row, tid, k_pad)] = 0u;
    if constexpr (EMIT_AUX) {
      if (sf_aux != nullptr) sf_aux[ltx_sf_swz(row, tid, k_pad)] = 0u;
    }
  }
}

// ---------------------------------------------------------------------------
// Fused Multi-Row (4 rows/block) RMSNorm + AdaLN -> NVFP4 + In-Register Exact BF16 Gate!
// Eliminates BOTH `norm_v_` DRAM writes AND separate cuBLAS BF16 gate GEMMs (`[m,4096]x[32,4096]^T`).
// Grid: (m_pad / 8), Block: (256 = dim/16 for dim=4096). `g_w` (256 KB) stays 100% L2-resident
// with 8x row reuse per g_w load and ZERO local-memory stack frame!
// ---------------------------------------------------------------------------
__device__ __forceinline__ void ltx_fused_gate_32h_8row(
    const unsigned int x_u[8][8], const __nv_bfloat16* __restrict__ g_w,
    __nv_bfloat16* __restrict__ gate_logits_out, unsigned int row0, unsigned int dim,
    unsigned int tid, float smem_g[8][8][32]) {
  const unsigned int wid = tid >> 5;
  const unsigned int lane = tid & 31u;
  const size_t goff = static_cast<size_t>(tid) * 16u;
#pragma unroll 2
  for (unsigned int h = 0; h < 32u; ++h) {
    const __nv_bfloat16* gwp = g_w + static_cast<size_t>(h) * dim + goff;
    const uint4 gw0 = __ldg(reinterpret_cast<const uint4*>(gwp) + 0);
    const uint4 gw1 = __ldg(reinterpret_cast<const uint4*>(gwp) + 1);
    const unsigned int ga[8] = {gw0.x, gw0.y, gw0.z, gw0.w, gw1.x, gw1.y, gw1.z, gw1.w};
    float d0 = 0.0f, d1 = 0.0f, d2 = 0.0f, d3 = 0.0f;
    float d4 = 0.0f, d5 = 0.0f, d6 = 0.0f, d7 = 0.0f;
#pragma unroll
    for (int i = 0; i < 8; ++i) {
      const float w0 = __uint_as_float(ga[i] << 16);
      const float w1 = __uint_as_float(ga[i] & 0xFFFF0000u);
      d0 = fmaf(__uint_as_float(x_u[0][i] << 16), w0,
                fmaf(__uint_as_float(x_u[0][i] & 0xFFFF0000u), w1, d0));
      d1 = fmaf(__uint_as_float(x_u[1][i] << 16), w0,
                fmaf(__uint_as_float(x_u[1][i] & 0xFFFF0000u), w1, d1));
      d2 = fmaf(__uint_as_float(x_u[2][i] << 16), w0,
                fmaf(__uint_as_float(x_u[2][i] & 0xFFFF0000u), w1, d2));
      d3 = fmaf(__uint_as_float(x_u[3][i] << 16), w0,
                fmaf(__uint_as_float(x_u[3][i] & 0xFFFF0000u), w1, d3));
      d4 = fmaf(__uint_as_float(x_u[4][i] << 16), w0,
                fmaf(__uint_as_float(x_u[4][i] & 0xFFFF0000u), w1, d4));
      d5 = fmaf(__uint_as_float(x_u[5][i] << 16), w0,
                fmaf(__uint_as_float(x_u[5][i] & 0xFFFF0000u), w1, d5));
      d6 = fmaf(__uint_as_float(x_u[6][i] << 16), w0,
                fmaf(__uint_as_float(x_u[6][i] & 0xFFFF0000u), w1, d6));
      d7 = fmaf(__uint_as_float(x_u[7][i] << 16), w0,
                fmaf(__uint_as_float(x_u[7][i] & 0xFFFF0000u), w1, d7));
    }
    d0 = warp_sum(d0); d1 = warp_sum(d1); d2 = warp_sum(d2); d3 = warp_sum(d3);
    d4 = warp_sum(d4); d5 = warp_sum(d5); d6 = warp_sum(d6); d7 = warp_sum(d7);
    if (lane == 0u) {
      smem_g[wid][0][h] = d0; smem_g[wid][1][h] = d1;
      smem_g[wid][2][h] = d2; smem_g[wid][3][h] = d3;
      smem_g[wid][4][h] = d4; smem_g[wid][5][h] = d5;
      smem_g[wid][6][h] = d6; smem_g[wid][7][h] = d7;
    }
  }
  __syncthreads();
  {
    const unsigned int r = tid >> 5;
    const unsigned int h = tid & 31u;
    float sum = 0.0f;
#pragma unroll
    for (int w = 0; w < 8; ++w) sum += smem_g[w][r][h];
    gate_logits_out[static_cast<size_t>(row0 + r) * 32u + h] = f2b(sum);
  }
}

__global__ void __launch_bounds__(256)
    rmsnorm_adaln_fp4_gate_kernel(const __nv_bfloat16* __restrict__ x,
                                  const __nv_bfloat16* __restrict__ block_sst,
                                  const __nv_bfloat16* __restrict__ t_mod,
                                  const __nv_bfloat16* __restrict__ g_w,
                                  __nv_bfloat16* __restrict__ gate_logits_out,
                                  uint8_t* __restrict__ q_out, uint8_t* __restrict__ sf_swz,
                                  int rows, int dim, int n_clean, int k_ts, int num_slots,
                                  int shift_slot, int scale_slot, float eps) {
  __shared__ float smem_red[32];
  __shared__ float smem_g[8][8][32];
  const unsigned int row0 = blockIdx.x * 8u;
  const unsigned int tid = threadIdx.x;
  const unsigned int groups = static_cast<unsigned int>(dim >> 4);
  const unsigned int k_pad = (groups + 3u) & ~3u;
  if (row0 >= static_cast<unsigned int>(rows)) {
    if (tid < k_pad && sf_swz != nullptr) {
#pragma unroll
      for (unsigned int r = 0; r < 8u; ++r) sf_swz[ltx_sf_swz(row0 + r, tid, k_pad)] = 0u;
    }
    return;
  }
  const size_t goff = static_cast<size_t>(tid) * 16u;
  unsigned int x_u[8][8];
  const float inv_dim = 1.0f / static_cast<float>(dim);
#pragma unroll
  for (unsigned int r = 0; r < 8u; ++r) {
    const unsigned int row = row0 + r;
    const __nv_bfloat16* xr = x + static_cast<size_t>(row) * dim + goff;
    const uint4 u0 = reinterpret_cast<const uint4*>(xr)[0];
    const uint4 u1 = reinterpret_cast<const uint4*>(xr)[1];
    const unsigned int w[8] = {u0.x, u0.y, u0.z, u0.w, u1.x, u1.y, u1.z, u1.w};
    float v[16];
    float lsq = 0.0f;
#pragma unroll
    for (int i = 0; i < 8; ++i) {
      const float a = __uint_as_float(w[i] << 16);
      const float b = __uint_as_float(w[i] & 0xFFFF0000u);
      v[2 * i] = a;
      v[2 * i + 1] = b;
      lsq = fmaf(a, a, fmaf(b, b, lsq));
    }
    const float inv_rms = rsqrtf(block_sum(lsq, smem_red) * inv_dim + eps);

    const uint4 bsh0 = __ldg(reinterpret_cast<const uint4*>(block_sst + static_cast<size_t>(shift_slot) * dim + goff) + 0);
    const uint4 bsh1 = __ldg(reinterpret_cast<const uint4*>(block_sst + static_cast<size_t>(shift_slot) * dim + goff) + 1);
    const uint4 bsc0 = __ldg(reinterpret_cast<const uint4*>(block_sst + static_cast<size_t>(scale_slot) * dim + goff) + 0);
    const uint4 bsc1 = __ldg(reinterpret_cast<const uint4*>(block_sst + static_cast<size_t>(scale_slot) * dim + goff) + 1);
    const unsigned int bsh[8] = {bsh0.x, bsh0.y, bsh0.z, bsh0.w, bsh1.x, bsh1.y, bsh1.z, bsh1.w};
    const unsigned int bsc[8] = {bsc0.x, bsc0.y, bsc0.z, bsc0.w, bsc1.x, bsc1.y, bsc1.z, bsc1.w};

    const int t_idx = (k_ts > 1 && static_cast<int>(row) >= n_clean) ? 1 : 0;
    const size_t t_base = static_cast<size_t>(t_idx) * num_slots * dim;
    const uint4 tsh0 = __ldg(reinterpret_cast<const uint4*>(t_mod + t_base + static_cast<size_t>(shift_slot) * dim + goff) + 0);
    const uint4 tsh1 = __ldg(reinterpret_cast<const uint4*>(t_mod + t_base + static_cast<size_t>(shift_slot) * dim + goff) + 1);
    const uint4 tsc0 = __ldg(reinterpret_cast<const uint4*>(t_mod + t_base + static_cast<size_t>(scale_slot) * dim + goff) + 0);
    const uint4 tsc1 = __ldg(reinterpret_cast<const uint4*>(t_mod + t_base + static_cast<size_t>(scale_slot) * dim + goff) + 1);
    const unsigned int tsh[8] = {tsh0.x, tsh0.y, tsh0.z, tsh0.w, tsh1.x, tsh1.y, tsh1.z, tsh1.w};
    const unsigned int tsc[8] = {tsc0.x, tsc0.y, tsc0.z, tsc0.w, tsc1.x, tsc1.y, tsc1.z, tsc1.w};

    float amax = 0.0f;
#pragma unroll
    for (int i = 0; i < 8; ++i) {
      const float sh0 = __uint_as_float(bsh[i] << 16) + __uint_as_float(tsh[i] << 16);
      const float sh1 = __uint_as_float(bsh[i] & 0xFFFF0000u) + __uint_as_float(tsh[i] & 0xFFFF0000u);
      const float sc0 = __uint_as_float(bsc[i] << 16) + __uint_as_float(tsc[i] << 16);
      const float sc1 = __uint_as_float(bsc[i] & 0xFFFF0000u) + __uint_as_float(tsc[i] & 0xFFFF0000u);
      const float y0 = fmaf(v[2 * i] * inv_rms, 1.0f + sc0, sh0);
      const float y1 = fmaf(v[2 * i + 1] * inv_rms, 1.0f + sc1, sh1);
      v[2 * i] = y0;
      v[2 * i + 1] = y1;
      amax = fmaxf(amax, fmaxf(fabsf(y0), fabsf(y1)));
      const __nv_bfloat162 nb = __floats2bfloat162_rn(y0, y1);
      x_u[r][i] = *reinterpret_cast<const unsigned int*>(&nb);
    }
    uint8_t sf = 0;
    uint2 pk{};
    ltx_quant16_pack(v, amax, sf, pk);
    sf_swz[ltx_sf_swz(row, tid, k_pad)] = sf;
    reinterpret_cast<uint2*>(q_out + static_cast<size_t>(row) * (dim >> 1))[tid] = pk;
  }
  ltx_fused_gate_32h_8row(x_u, g_w, gate_logits_out, row0, static_cast<unsigned int>(dim), tid,
                          smem_g);
}

template <bool EMIT_AUX>
__global__ void __launch_bounds__(256)
    resid_gate_rmsnorm_adaln_fp4_gate_kernel(
        const __nv_bfloat16* __restrict__ gemm_out, const __nv_bfloat16* __restrict__ bias,
        const __nv_bfloat16* __restrict__ resid_sst, const __nv_bfloat16* __restrict__ resid_t_mod,
        __nv_bfloat16* __restrict__ vx_inout, int resid_mode, int resid_num_slots,
        int resid_gate_slot, const __nv_bfloat16* __restrict__ next_sst,
        const __nv_bfloat16* __restrict__ next_t_mod, int next_num_slots, int next_shift_slot,
        int next_scale_slot, const __nv_bfloat16* __restrict__ g_w,
        __nv_bfloat16* __restrict__ gate_logits_out, uint8_t* __restrict__ q_out,
        uint8_t* __restrict__ sf_swz, uint8_t* __restrict__ q_aux, uint8_t* __restrict__ sf_aux,
        int aux_shift_slot, int aux_scale_slot, int rows, int dim, int n_clean, int k_ts,
        float eps) {
  __shared__ float smem_red[32];
  __shared__ float smem_g[8][8][32];
  const unsigned int row0 = blockIdx.x * 8u;
  const unsigned int tid = threadIdx.x;
  const unsigned int groups = static_cast<unsigned int>(dim >> 4);
  const unsigned int k_pad = (groups + 3u) & ~3u;
  if (row0 >= static_cast<unsigned int>(rows)) {
    if (tid < k_pad) {
#pragma unroll
      for (unsigned int r = 0; r < 8u; ++r) {
        if (sf_swz) sf_swz[ltx_sf_swz(row0 + r, tid, k_pad)] = 0u;
        if constexpr (EMIT_AUX) {
          if (sf_aux) sf_aux[ltx_sf_swz(row0 + r, tid, k_pad)] = 0u;
        }
      }
    }
    return;
  }

  const size_t goff = static_cast<size_t>(tid) * 16u;
  unsigned int x_u[8][8];
  const float inv_dim = 1.0f / static_cast<float>(dim);
#pragma unroll
  for (unsigned int r = 0; r < 8u; ++r) {
    const unsigned int row = row0 + r;
    const int t_idx = (k_ts > 1 && static_cast<int>(row) >= n_clean) ? 1 : 0;
    const size_t row_off = static_cast<size_t>(row) * dim + goff;
    const uint4 g0 = reinterpret_cast<const uint4*>(gemm_out + row_off)[0];
    const uint4 g1 = reinterpret_cast<const uint4*>(gemm_out + row_off)[1];
    const uint4 x0 = reinterpret_cast<const uint4*>(vx_inout + row_off)[0];
    const uint4 x1 = reinterpret_cast<const uint4*>(vx_inout + row_off)[1];
    const uint4 b0 = __ldg(reinterpret_cast<const uint4*>(bias + goff) + 0);
    const uint4 b1 = __ldg(reinterpret_cast<const uint4*>(bias + goff) + 1);
    const uint4 rs0 = __ldg(reinterpret_cast<const uint4*>(resid_sst + static_cast<size_t>(resid_gate_slot) * dim + goff) + 0);
    const uint4 rs1 = __ldg(reinterpret_cast<const uint4*>(resid_sst + static_cast<size_t>(resid_gate_slot) * dim + goff) + 1);
    const __nv_bfloat16* rt_p =
        (resid_mode == 3)
            ? (resid_t_mod + goff)
            : (resid_t_mod +
               (static_cast<size_t>(t_idx) * resid_num_slots + resid_gate_slot) * dim + goff);
    const uint4 rt0 = __ldg(reinterpret_cast<const uint4*>(rt_p) + 0);
    const uint4 rt1 = __ldg(reinterpret_cast<const uint4*>(rt_p) + 1);
    const unsigned int ga[8] = {g0.x, g0.y, g0.z, g0.w, g1.x, g1.y, g1.z, g1.w};
    const unsigned int xa[8] = {x0.x, x0.y, x0.z, x0.w, x1.x, x1.y, x1.z, x1.w};
    const unsigned int ba[8] = {b0.x, b0.y, b0.z, b0.w, b1.x, b1.y, b1.z, b1.w};
    const unsigned int rsa[8] = {rs0.x, rs0.y, rs0.z, rs0.w, rs1.x, rs1.y, rs1.z, rs1.w};
    const unsigned int rta[8] = {rt0.x, rt0.y, rt0.z, rt0.w, rt1.x, rt1.y, rt1.z, rt1.w};

    uint4 vx0{}, vx1{};
    auto* vxb0 = reinterpret_cast<__nv_bfloat162*>(&vx0);
    auto* vxb1 = reinterpret_cast<__nv_bfloat162*>(&vx1);
    float v[16];
    float lsq = 0.0f;
#pragma unroll
    for (int i = 0; i < 8; ++i) {
      const float val0 = __uint_as_float(ga[i] << 16) + __uint_as_float(ba[i] << 16);
      const float val1 = __uint_as_float(ga[i] & 0xFFFF0000u) + __uint_as_float(ba[i] & 0xFFFF0000u);
      const float gt0 = __uint_as_float(rsa[i] << 16) + __uint_as_float(rta[i] << 16);
      const float gt1 = __uint_as_float(rsa[i] & 0xFFFF0000u) + __uint_as_float(rta[i] & 0xFFFF0000u);
      const float nx0 = fmaf(val0, gt0, __uint_as_float(xa[i] << 16));
      const float nx1 = fmaf(val1, gt1, __uint_as_float(xa[i] & 0xFFFF0000u));
      const __nv_bfloat162 nb = __floats2bfloat162_rn(nx0, nx1);
      if (i < 4) vxb0[i] = nb;
      else vxb1[i - 4] = nb;
      const float2 nf = __bfloat1622float2(nb);
      v[2 * i] = nf.x;
      v[2 * i + 1] = nf.y;
      lsq = fmaf(nf.x, nf.x, fmaf(nf.y, nf.y, lsq));
    }
    reinterpret_cast<uint4*>(vx_inout + row_off)[0] = vx0;
    reinterpret_cast<uint4*>(vx_inout + row_off)[1] = vx1;

    const float inv_rms = rsqrtf(block_sum(lsq, smem_red) * inv_dim + eps);
    const size_t t_base = static_cast<size_t>(t_idx) * next_num_slots * dim;

    if constexpr (EMIT_AUX) {
      const uint4 ash0 = __ldg(reinterpret_cast<const uint4*>(next_sst + static_cast<size_t>(aux_shift_slot) * dim + goff) + 0);
      const uint4 ash1 = __ldg(reinterpret_cast<const uint4*>(next_sst + static_cast<size_t>(aux_shift_slot) * dim + goff) + 1);
      const uint4 asc0 = __ldg(reinterpret_cast<const uint4*>(next_sst + static_cast<size_t>(aux_scale_slot) * dim + goff) + 0);
      const uint4 asc1 = __ldg(reinterpret_cast<const uint4*>(next_sst + static_cast<size_t>(aux_scale_slot) * dim + goff) + 1);
      const unsigned int ash[8] = {ash0.x, ash0.y, ash0.z, ash0.w, ash1.x, ash1.y, ash1.z, ash1.w};
      const unsigned int asc[8] = {asc0.x, asc0.y, asc0.z, asc0.w, asc1.x, asc1.y, asc1.z, asc1.w};
      const uint4 tash0 = __ldg(reinterpret_cast<const uint4*>(next_t_mod + t_base + static_cast<size_t>(aux_shift_slot) * dim + goff) + 0);
      const uint4 tash1 = __ldg(reinterpret_cast<const uint4*>(next_t_mod + t_base + static_cast<size_t>(aux_shift_slot) * dim + goff) + 1);
      const uint4 tasc0 = __ldg(reinterpret_cast<const uint4*>(next_t_mod + t_base + static_cast<size_t>(aux_scale_slot) * dim + goff) + 0);
      const uint4 tasc1 = __ldg(reinterpret_cast<const uint4*>(next_t_mod + t_base + static_cast<size_t>(aux_scale_slot) * dim + goff) + 1);
      const unsigned int tash[8] = {tash0.x, tash0.y, tash0.z, tash0.w, tash1.x, tash1.y, tash1.z, tash1.w};
      const unsigned int tasc[8] = {tasc0.x, tasc0.y, tasc0.z, tasc0.w, tasc1.x, tasc1.y, tasc1.z, tasc1.w};
      float va[16];
      float amax_a = 0.0f;
#pragma unroll
      for (int i = 0; i < 8; ++i) {
        const float sh0 = __uint_as_float(ash[i] << 16) + __uint_as_float(tash[i] << 16);
        const float sh1 = __uint_as_float(ash[i] & 0xFFFF0000u) + __uint_as_float(tash[i] & 0xFFFF0000u);
        const float sc0 = __uint_as_float(asc[i] << 16) + __uint_as_float(tasc[i] << 16);
        const float sc1 = __uint_as_float(asc[i] & 0xFFFF0000u) + __uint_as_float(tasc[i] & 0xFFFF0000u);
        const float y0 = fmaf(v[2 * i] * inv_rms, 1.0f + sc0, sh0);
        const float y1 = fmaf(v[2 * i + 1] * inv_rms, 1.0f + sc1, sh1);
        va[2 * i] = y0;
        va[2 * i + 1] = y1;
        amax_a = fmaxf(amax_a, fmaxf(fabsf(y0), fabsf(y1)));
      }
      uint8_t sfa = 0;
      uint2 pka{};
      ltx_quant16_pack(va, amax_a, sfa, pka);
      sf_aux[ltx_sf_swz(row, tid, k_pad)] = sfa;
      reinterpret_cast<uint2*>(q_aux + static_cast<size_t>(row) * (dim >> 1))[tid] = pka;
    }

    const uint4 bsh0 = __ldg(reinterpret_cast<const uint4*>(next_sst + static_cast<size_t>(next_shift_slot) * dim + goff) + 0);
    const uint4 bsh1 = __ldg(reinterpret_cast<const uint4*>(next_sst + static_cast<size_t>(next_shift_slot) * dim + goff) + 1);
    const uint4 bsc0 = __ldg(reinterpret_cast<const uint4*>(next_sst + static_cast<size_t>(next_scale_slot) * dim + goff) + 0);
    const uint4 bsc1 = __ldg(reinterpret_cast<const uint4*>(next_sst + static_cast<size_t>(next_scale_slot) * dim + goff) + 1);
    const unsigned int bsh[8] = {bsh0.x, bsh0.y, bsh0.z, bsh0.w, bsh1.x, bsh1.y, bsh1.z, bsh1.w};
    const unsigned int bsc[8] = {bsc0.x, bsc0.y, bsc0.z, bsc0.w, bsc1.x, bsc1.y, bsc1.z, bsc1.w};
    const uint4 tsh0 = __ldg(reinterpret_cast<const uint4*>(next_t_mod + t_base + static_cast<size_t>(next_shift_slot) * dim + goff) + 0);
    const uint4 tsh1 = __ldg(reinterpret_cast<const uint4*>(next_t_mod + t_base + static_cast<size_t>(next_shift_slot) * dim + goff) + 1);
    const uint4 tsc0 = __ldg(reinterpret_cast<const uint4*>(next_t_mod + t_base + static_cast<size_t>(next_scale_slot) * dim + goff) + 0);
    const uint4 tsc1 = __ldg(reinterpret_cast<const uint4*>(next_t_mod + t_base + static_cast<size_t>(next_scale_slot) * dim + goff) + 1);
    const unsigned int tsh[8] = {tsh0.x, tsh0.y, tsh0.z, tsh0.w, tsh1.x, tsh1.y, tsh1.z, tsh1.w};
    const unsigned int tsc[8] = {tsc0.x, tsc0.y, tsc0.z, tsc0.w, tsc1.x, tsc1.y, tsc1.z, tsc1.w};

    float amax = 0.0f;
#pragma unroll
    for (int i = 0; i < 8; ++i) {
      const float sh0 = __uint_as_float(bsh[i] << 16) + __uint_as_float(tsh[i] << 16);
      const float sh1 = __uint_as_float(bsh[i] & 0xFFFF0000u) + __uint_as_float(tsh[i] & 0xFFFF0000u);
      const float sc0 = __uint_as_float(bsc[i] << 16) + __uint_as_float(tsc[i] << 16);
      const float sc1 = __uint_as_float(bsc[i] & 0xFFFF0000u) + __uint_as_float(tsc[i] & 0xFFFF0000u);
      const float y0 = fmaf(v[2 * i] * inv_rms, 1.0f + sc0, sh0);
      const float y1 = fmaf(v[2 * i + 1] * inv_rms, 1.0f + sc1, sh1);
      v[2 * i] = y0;
      v[2 * i + 1] = y1;
      amax = fmaxf(amax, fmaxf(fabsf(y0), fabsf(y1)));
      const __nv_bfloat162 nb = __floats2bfloat162_rn(y0, y1);
      x_u[r][i] = *reinterpret_cast<const unsigned int*>(&nb);
    }
    uint8_t sf = 0;
    uint2 pk{};
    ltx_quant16_pack(v, amax, sf, pk);
    sf_swz[ltx_sf_swz(row, tid, k_pad)] = sf;
    reinterpret_cast<uint2*>(q_out + static_cast<size_t>(row) * (dim >> 1))[tid] = pk;
  }
  ltx_fused_gate_32h_8row(x_u, g_w, gate_logits_out, row0, static_cast<unsigned int>(dim), tid,
                          smem_g);
}

// Pure LayerNorm (no affine) + AdaLN for final output head (`norm_out` in LTXModel._process_output).
__global__ void layernorm_out_adaln_kernel(const __nv_bfloat16* __restrict__ x,
                                           const __nv_bfloat16* __restrict__ out_sst,
                                           const __nv_bfloat16* __restrict__ emb_t,
                                           __nv_bfloat16* __restrict__ out, int dim, int n_clean,
                                           int k_ts, float eps) {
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

  const int t_idx = (k_ts > 1 && row >= n_clean) ? 1 : 0;
  const __nv_bfloat16* sh_p = out_sst;
  const __nv_bfloat16* sc_p = out_sst + dim;
  const __nv_bfloat16* et_p = emb_t + static_cast<size_t>(t_idx) * dim;
  for (int c = threadIdx.x; c < dim; c += blockDim.x) {
    const float n = (b2f(xr[c]) - mean) * inv_std;
    const float et = b2f(et_p[c]);
    const float sh = b2f(sh_p[c]) + et;
    const float sc = b2f(sc_p[c]) + et;
    yr[c] = f2b(n * (1.0f + sc) + sh);
  }
}

// Prompt context AdaLN modulation -> NVFP4 (+ optional BF16)
__global__ void __launch_bounds__(256)
    prompt_adaln_quant_fp4_kernel(const __nv_bfloat16* __restrict__ ctx,
                                  const __nv_bfloat16* __restrict__ psst,
                                  const __nv_bfloat16* __restrict__ pt_mod,
                                  __nv_bfloat16* __restrict__ out_bf16_opt,
                                  uint8_t* __restrict__ q_out, uint8_t* __restrict__ sf_swz,
                                  unsigned int rows, unsigned int dim) {
  const unsigned int k_blks = dim >> 4;
  const unsigned int k_pad = (k_blks + 3u) & ~3u;
  const unsigned int m_pad = (rows + 127u) & ~127u;
  const size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (idx >= static_cast<size_t>(m_pad) * k_pad) return;
  const unsigned int r = static_cast<unsigned int>(idx / k_pad);
  const unsigned int kb = static_cast<unsigned int>(idx % k_pad);
  if (r >= rows || kb >= k_blks) {
    if (sf_swz) sf_swz[ltx_sf_swz(r, kb, k_pad)] = 0u;
    return;
  }
  const size_t col0 = static_cast<size_t>(kb) * 16u;
  const __nv_bfloat16* cp = ctx + static_cast<size_t>(r) * dim + col0;
  const uint4 c0 = reinterpret_cast<const uint4*>(cp)[0];
  const uint4 c1 = reinterpret_cast<const uint4*>(cp)[1];
  const uint4 s0a = __ldg(reinterpret_cast<const uint4*>(psst + col0) + 0);
  const uint4 s0b = __ldg(reinterpret_cast<const uint4*>(psst + col0) + 1);
  const uint4 s1a = __ldg(reinterpret_cast<const uint4*>(psst + dim + col0) + 0);
  const uint4 s1b = __ldg(reinterpret_cast<const uint4*>(psst + dim + col0) + 1);
  const uint4 t0a = __ldg(reinterpret_cast<const uint4*>(pt_mod + col0) + 0);
  const uint4 t0b = __ldg(reinterpret_cast<const uint4*>(pt_mod + col0) + 1);
  const uint4 t1a = __ldg(reinterpret_cast<const uint4*>(pt_mod + dim + col0) + 0);
  const uint4 t1b = __ldg(reinterpret_cast<const uint4*>(pt_mod + dim + col0) + 1);

  const unsigned int ca[8] = {c0.x, c0.y, c0.z, c0.w, c1.x, c1.y, c1.z, c1.w};
  const unsigned int sh_p[8] = {s0a.x, s0a.y, s0a.z, s0a.w, s0b.x, s0b.y, s0b.z, s0b.w};
  const unsigned int sc_p[8] = {s1a.x, s1a.y, s1a.z, s1a.w, s1b.x, s1b.y, s1b.z, s1b.w};
  const unsigned int sh_t[8] = {t0a.x, t0a.y, t0a.z, t0a.w, t0b.x, t0b.y, t0b.z, t0b.w};
  const unsigned int sc_t[8] = {t1a.x, t1a.y, t1a.z, t1a.w, t1b.x, t1b.y, t1b.z, t1b.w};

  float v[16];
  float amax = 0.0f;
  uint4 out0{}, out1{};
  auto* ob0 = reinterpret_cast<__nv_bfloat162*>(&out0);
  auto* ob1 = reinterpret_cast<__nv_bfloat162*>(&out1);
#pragma unroll
  for (int i = 0; i < 8; ++i) {
    const float sh0 = __uint_as_float(sh_p[i] << 16) + __uint_as_float(sh_t[i] << 16);
    const float sh1 = __uint_as_float(sh_p[i] & 0xFFFF0000u) + __uint_as_float(sh_t[i] & 0xFFFF0000u);
    const float sc0 = __uint_as_float(sc_p[i] << 16) + __uint_as_float(sc_t[i] << 16);
    const float sc1 = __uint_as_float(sc_p[i] & 0xFFFF0000u) + __uint_as_float(sc_t[i] & 0xFFFF0000u);
    const float y0 = fmaf(__uint_as_float(ca[i] << 16), 1.0f + sc0, sh0);
    const float y1 = fmaf(__uint_as_float(ca[i] & 0xFFFF0000u), 1.0f + sc1, sh1);
    v[2 * i] = y0;
    v[2 * i + 1] = y1;
    amax = fmaxf(amax, fmaxf(fabsf(y0), fabsf(y1)));
    if (out_bf16_opt) {
      if (i < 4) ob0[i] = __floats2bfloat162_rn(y0, y1);
      else ob1[i - 4] = __floats2bfloat162_rn(y0, y1);
    }
  }
  if (out_bf16_opt) {
    __nv_bfloat16* dst = out_bf16_opt + static_cast<size_t>(r) * dim + col0;
    reinterpret_cast<uint4*>(dst)[0] = out0;
    reinterpret_cast<uint4*>(dst)[1] = out1;
  }
  if (q_out && sf_swz) {
    uint8_t sf = 0;
    uint2 pk{};
    ltx_quant16_pack(v, amax, sf, pk);
    sf_swz[ltx_sf_swz(r, kb, k_pad)] = sf;
    reinterpret_cast<uint2*>(q_out + static_cast<size_t>(r) * (dim >> 1))[kb] = pk;
  }
}

// ---------------------------------------------------------------------------
// Fused Split-QKV + Bias + Full-Dim RMSNorm(Q,K) + Per-Head Split-RoPE(Q,K)
// Grid: (rows), Block: (dim / 8 = 512 for dim=4096, 256 for dim=2048).
// Each thread owns 4 pairs: (c0..c0+3) in first half & (c1..c1+3) in second half of head!
// ---------------------------------------------------------------------------
__global__ void qkv_split_rmsnorm_splitrope_kernel(
    const __nv_bfloat16* __restrict__ qkv, const __nv_bfloat16* __restrict__ bias,
    const __nv_bfloat16* __restrict__ qn_w, const __nv_bfloat16* __restrict__ kn_w,
    const float2* __restrict__ rope_cs, __nv_bfloat16* __restrict__ q_out,
    __nv_bfloat16* __restrict__ k_out, __nv_bfloat16* __restrict__ v_out, int dim, int head_dim,
    float eps) {
  __shared__ float smem[32];
  const int row = blockIdx.x;
  const int tid = threadIdx.x;
  const int half_hd = head_dim >> 1;
  const int pair_base = tid << 2;  // 4 complex pairs per thread
  const int head = pair_base / half_hd;
  const int j0 = pair_base - head * half_hd;
  const int c0 = head * head_dim + j0;
  const int c1 = c0 + half_hd;
  const size_t base = static_cast<size_t>(row) * (3 * dim);
  const size_t out_row = static_cast<size_t>(row) * dim;

  // Load 4 BF16s from first half and 4 BF16s from second half for Q, K, V
  auto load4 = [&](const __nv_bfloat16* p, float dst[4]) {
    const uint2 u = *reinterpret_cast<const uint2*>(p);
    const auto* b = reinterpret_cast<const __nv_bfloat162*>(&u);
    const float2 f0 = __bfloat1622float2(b[0]);
    const float2 f1 = __bfloat1622float2(b[1]);
    dst[0] = f0.x; dst[1] = f0.y; dst[2] = f1.x; dst[3] = f1.y;
  };
  auto load4_ro = [&](const __nv_bfloat16* p, float dst[4]) {
    const uint2 u = __ldg(reinterpret_cast<const uint2*>(p));
    const auto* b = reinterpret_cast<const __nv_bfloat162*>(&u);
    const float2 f0 = __bfloat1622float2(b[0]);
    const float2 f1 = __bfloat1622float2(b[1]);
    dst[0] = f0.x; dst[1] = f0.y; dst[2] = f1.x; dst[3] = f1.y;
  };
  auto store4 = [&](__nv_bfloat16* p, const float src[4]) {
    uint2 u{};
    auto* b = reinterpret_cast<__nv_bfloat162*>(&u);
    b[0] = __floats2bfloat162_rn(src[0], src[1]);
    b[1] = __floats2bfloat162_rn(src[2], src[3]);
    *reinterpret_cast<uint2*>(p) = u;
  };

  float v0[4], v1[4], bv0[4], bv1[4];
  load4(qkv + base + 2 * dim + c0, v0);
  load4(qkv + base + 2 * dim + c1, v1);
  load4_ro(bias + 2 * dim + c0, bv0);
  load4_ro(bias + 2 * dim + c1, bv1);
#pragma unroll
  for (int i = 0; i < 4; ++i) {
    v0[i] += bv0[i];
    v1[i] += bv1[i];
  }
  store4(v_out + out_row + c0, v0);
  store4(v_out + out_row + c1, v1);

  float q0[4], q1[4], bq0[4], bq1[4];
  float k0[4], k1[4], bk0[4], bk1[4];
  load4(qkv + base + c0, q0);
  load4(qkv + base + c1, q1);
  load4_ro(bias + c0, bq0);
  load4_ro(bias + c1, bq1);
  load4(qkv + base + dim + c0, k0);
  load4(qkv + base + dim + c1, k1);
  load4_ro(bias + dim + c0, bk0);
  load4_ro(bias + dim + c1, bk1);

  float sq_q = 0.0f, sq_k = 0.0f;
#pragma unroll
  for (int i = 0; i < 4; ++i) {
    q0[i] += bq0[i]; q1[i] += bq1[i];
    k0[i] += bk0[i]; k1[i] += bk1[i];
    sq_q = fmaf(q0[i], q0[i], fmaf(q1[i], q1[i], sq_q));
    sq_k = fmaf(k0[i], k0[i], fmaf(k1[i], k1[i], sq_k));
  }
  const float inv_dim = 1.0f / static_cast<float>(dim);
  const float inv_q = rsqrtf(block_sum(sq_q, smem) * inv_dim + eps);
  const float inv_k = rsqrtf(block_sum(sq_k, smem) * inv_dim + eps);

  float qw0[4], qw1[4], kw0[4], kw1[4];
  load4_ro(qn_w + c0, qw0);
  load4_ro(qn_w + c1, qw1);
  load4_ro(kn_w + c0, kw0);
  load4_ro(kn_w + c1, kw1);

  const float2* cs_p = rope_cs + static_cast<size_t>(row) * (dim >> 1) + pair_base;
  float qo0[4], qo1[4], ko0[4], ko1[4];
#pragma unroll
  for (int i = 0; i < 4; ++i) {
    const float2 cs = __ldg(cs_p + i);
    const float qx = q0[i] * inv_q * qw0[i];
    const float qy = q1[i] * inv_q * qw1[i];
    qo0[i] = qx * cs.x - qy * cs.y;
    qo1[i] = qy * cs.x + qx * cs.y;

    const float kx = k0[i] * inv_k * kw0[i];
    const float ky = k1[i] * inv_k * kw1[i];
    ko0[i] = kx * cs.x - ky * cs.y;
    ko1[i] = ky * cs.x + kx * cs.y;
  }
  store4(q_out + out_row + c0, qo0);
  store4(q_out + out_row + c1, qo1);
  store4(k_out + out_row + c0, ko0);
  store4(k_out + out_row + c1, ko1);
}

// In-place Q+K Full-Dim RMSNorm + Split-RoPE inside strided QKV buffer (row stride = 3*dim).
// Bias is already fused by CUBLASLT_EPILOGUE_BIAS -> NEVER reads or writes V (unless capturing KV!).
// 512 threads/block (4 pairs/thread) keeps register count low (zero spill!) + combined block_sum2 + fused KV-carry!
__global__ void __launch_bounds__(512, 2)
    qk_rmsnorm_splitrope_strided_kernel(__nv_bfloat16* __restrict__ qkv,
                                        const __nv_bfloat16* __restrict__ qn_w,
                                        const __nv_bfloat16* __restrict__ kn_w,
                                        const float2* __restrict__ rope_cs,
                                        __nv_bfloat16* __restrict__ k_carry_dst,
                                        __nv_bfloat16* __restrict__ v_carry_dst, int n_clean_copy,
                                        int dim, int head_dim, float eps) {
  __shared__ float smem[64];
  const int row = blockIdx.x;
  const int tid = threadIdx.x;
  const int half_hd = head_dim >> 1;
  const int pair_base = tid << 2;  // 4 complex pairs per thread -> zero register spill!
  const int head = pair_base / half_hd;
  const int j0 = pair_base - head * half_hd;
  const int c0 = head * head_dim + j0;
  const int c1 = c0 + half_hd;
  const size_t base = static_cast<size_t>(row) * (3 * dim);

  auto load4 = [&](const __nv_bfloat16* p, float dst[4]) {
    const uint2 u = *reinterpret_cast<const uint2*>(p);
    dst[0] = __uint_as_float(u.x << 16);
    dst[1] = __uint_as_float(u.x & 0xFFFF0000u);
    dst[2] = __uint_as_float(u.y << 16);
    dst[3] = __uint_as_float(u.y & 0xFFFF0000u);
  };
  auto load4_ro = [&](const __nv_bfloat16* p, float dst[4]) {
    const uint2 u = __ldg(reinterpret_cast<const uint2*>(p));
    dst[0] = __uint_as_float(u.x << 16);
    dst[1] = __uint_as_float(u.x & 0xFFFF0000u);
    dst[2] = __uint_as_float(u.y << 16);
    dst[3] = __uint_as_float(u.y & 0xFFFF0000u);
  };
  auto pack4 = [&](const float src[4]) -> uint2 {
    uint2 u{};
    auto* b = reinterpret_cast<__nv_bfloat162*>(&u);
    b[0] = __floats2bfloat162_rn(src[0], src[1]);
    b[1] = __floats2bfloat162_rn(src[2], src[3]);
    return u;
  };

  float q0[4], q1[4], k0[4], k1[4];
  load4(qkv + base + c0, q0);
  load4(qkv + base + c1, q1);
  load4(qkv + base + dim + c0, k0);
  load4(qkv + base + dim + c1, k1);

  float sq_q = 0.0f, sq_k = 0.0f;
#pragma unroll
  for (int i = 0; i < 4; ++i) {
    sq_q = fmaf(q0[i], q0[i], fmaf(q1[i], q1[i], sq_q));
    sq_k = fmaf(k0[i], k0[i], fmaf(k1[i], k1[i], sq_k));
  }
  const float inv_dim = 1.0f / static_cast<float>(dim);
  const float2 sqs = block_sum2(sq_q, sq_k, smem);
  const float inv_q = rsqrtf(sqs.x * inv_dim + eps);
  const float inv_k = rsqrtf(sqs.y * inv_dim + eps);

  float qw0[4], qw1[4], kw0[4], kw1[4];
  load4_ro(qn_w + c0, qw0);
  load4_ro(qn_w + c1, qw1);
  load4_ro(kn_w + c0, kw0);
  load4_ro(kn_w + c1, kw1);

  const float2* cs_p = rope_cs + static_cast<size_t>(row) * (dim >> 1) + pair_base;
  float qo0[4], qo1[4], ko0[4], ko1[4];
#pragma unroll
  for (int i = 0; i < 4; ++i) {
    const float2 cs = __ldg(cs_p + i);
    const float qx = q0[i] * inv_q * qw0[i];
    const float qy = q1[i] * inv_q * qw1[i];
    qo0[i] = qx * cs.x - qy * cs.y;
    qo1[i] = qy * cs.x + qx * cs.y;
    const float kx = k0[i] * inv_k * kw0[i];
    const float ky = k1[i] * inv_k * kw1[i];
    ko0[i] = kx * cs.x - ky * cs.y;
    ko1[i] = ky * cs.x + kx * cs.y;
  }
  const uint2 uq0 = pack4(qo0);
  const uint2 uq1 = pack4(qo1);
  const uint2 uk0 = pack4(ko0);
  const uint2 uk1 = pack4(ko1);
  *reinterpret_cast<uint2*>(qkv + base + c0) = uq0;
  *reinterpret_cast<uint2*>(qkv + base + c1) = uq1;
  *reinterpret_cast<uint2*>(qkv + base + dim + c0) = uk0;
  *reinterpret_cast<uint2*>(qkv + base + dim + c1) = uk1;

  if (k_carry_dst != nullptr && row < n_clean_copy) {
    const size_t c_row = static_cast<size_t>(row) * dim;
    *reinterpret_cast<uint2*>(k_carry_dst + c_row + c0) = uk0;
    *reinterpret_cast<uint2*>(k_carry_dst + c_row + c1) = uk1;
    if (v_carry_dst != nullptr) {
      *reinterpret_cast<uint2*>(v_carry_dst + c_row + c0) =
          *reinterpret_cast<const uint2*>(qkv + base + 2 * dim + c0);
      *reinterpret_cast<uint2*>(v_carry_dst + c_row + c1) =
          *reinterpret_cast<const uint2*>(qkv + base + 2 * dim + c1);
    }
  }
}

// Single-tensor Fused Bias + Full-Dim RMSNorm (+ optional Per-Head Split-RoPE).
// Safe IN-PLACE (`dst == gemm_out`)! 512/256 threads/block (4 pairs/thread, zero register spill!).
__global__ void bias_rmsnorm_splitrope_kernel(const __nv_bfloat16* __restrict__ gemm_out,
                                              const __nv_bfloat16* __restrict__ bias,
                                              const __nv_bfloat16* __restrict__ norm_w,
                                              const float2* __restrict__ rope_cs_opt,
                                              __nv_bfloat16* __restrict__ dst, int dim,
                                              int head_dim, float eps) {
  __shared__ float smem[32];
  const int row = blockIdx.x;
  const int tid = threadIdx.x;
  const int half_hd = head_dim >> 1;
  const int pair_base = tid << 2;
  const int head = pair_base / half_hd;
  const int j0 = pair_base - head * half_hd;
  const int c0 = head * head_dim + j0;
  const int c1 = c0 + half_hd;
  const size_t r_off = static_cast<size_t>(row) * dim;

  auto load4 = [&](const __nv_bfloat16* p, float out[4]) {
    const uint2 u = *reinterpret_cast<const uint2*>(p);
    out[0] = __uint_as_float(u.x << 16);
    out[1] = __uint_as_float(u.x & 0xFFFF0000u);
    out[2] = __uint_as_float(u.y << 16);
    out[3] = __uint_as_float(u.y & 0xFFFF0000u);
  };
  auto load4_ro = [&](const __nv_bfloat16* p, float out[4]) {
    const uint2 u = __ldg(reinterpret_cast<const uint2*>(p));
    out[0] = __uint_as_float(u.x << 16);
    out[1] = __uint_as_float(u.x & 0xFFFF0000u);
    out[2] = __uint_as_float(u.y << 16);
    out[3] = __uint_as_float(u.y & 0xFFFF0000u);
  };
  auto store4 = [&](__nv_bfloat16* p, const float src[4]) {
    uint2 u{};
    auto* b = reinterpret_cast<__nv_bfloat162*>(&u);
    b[0] = __floats2bfloat162_rn(src[0], src[1]);
    b[1] = __floats2bfloat162_rn(src[2], src[3]);
    *reinterpret_cast<uint2*>(p) = u;
  };

  float x0[4], x1[4], b0[4], b1[4];
  load4(gemm_out + r_off + c0, x0);
  load4(gemm_out + r_off + c1, x1);
  load4_ro(bias + c0, b0);
  load4_ro(bias + c1, b1);

  float sq = 0.0f;
#pragma unroll
  for (int i = 0; i < 4; ++i) {
    x0[i] += b0[i];
    x1[i] += b1[i];
    sq = fmaf(x0[i], x0[i], fmaf(x1[i], x1[i], sq));
  }
  const float inv_rms = rsqrtf(block_sum(sq, smem) / static_cast<float>(dim) + eps);

  float w0[4], w1[4];
  load4_ro(norm_w + c0, w0);
  load4_ro(norm_w + c1, w1);

  float o0[4], o1[4];
  if (rope_cs_opt != nullptr) {
    const float2* cs_p = rope_cs_opt + static_cast<size_t>(row) * (dim >> 1) + pair_base;
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      const float2 cs = __ldg(cs_p + i);
      const float vx = x0[i] * inv_rms * w0[i];
      const float vy = x1[i] * inv_rms * w1[i];
      o0[i] = vx * cs.x - vy * cs.y;
      o1[i] = vy * cs.x + vx * cs.y;
    }
  } else {
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      o0[i] = x0[i] * inv_rms * w0[i];
      o1[i] = x1[i] * inv_rms * w1[i];
    }
  }
  store4(dst + r_off + c0, o0);
  store4(dst + r_off + c1, o1);
}

// ---------------------------------------------------------------------------
// Fused Per-Head Attention Gate (2 * sigmoid(logits + bias)) * attn_out -> NVFP4 (+ opt BF16)
// Because head_dim (128 or 64) is a multiple of 16, every 16-elem block shares ONE head gate!
// ---------------------------------------------------------------------------
__global__ void __launch_bounds__(256)
    head_gate_quant_fp4_kernel(const __nv_bfloat16* __restrict__ attn_out,
                               const __nv_bfloat16* __restrict__ gate_logits,
                               const __nv_bfloat16* __restrict__ gate_bias,
                               __nv_bfloat16* __restrict__ out_bf16_opt,
                               uint8_t* __restrict__ q_out, uint8_t* __restrict__ sf_swz,
                               unsigned int rows, unsigned int dim, unsigned int num_heads,
                               unsigned int head_dim) {
  const unsigned int k_blks = dim >> 4;
  const unsigned int k_pad = (k_blks + 3u) & ~3u;
  const unsigned int m_pad = (rows + 127u) & ~127u;
  const size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (idx >= static_cast<size_t>(m_pad) * k_pad) return;
  const unsigned int r = static_cast<unsigned int>(idx / k_pad);
  const unsigned int kb = static_cast<unsigned int>(idx % k_pad);
  if (r >= rows || kb >= k_blks) {
    if (sf_swz) sf_swz[ltx_sf_swz(r, kb, k_pad)] = 0u;
    return;
  }
  const unsigned int col0 = kb << 4;
  const unsigned int head = col0 / head_dim;
  const float g_in = b2f(gate_logits[static_cast<size_t>(r) * num_heads + head]) +
                     b2f(__ldg(gate_bias + head));
  const float gate = 2.0f * __frcp_rn(1.0f + __expf(-g_in));

  const __nv_bfloat16* ap = attn_out + static_cast<size_t>(r) * dim + col0;
  const uint4 a0 = reinterpret_cast<const uint4*>(ap)[0];
  const uint4 a1 = reinterpret_cast<const uint4*>(ap)[1];
  const unsigned int aa[8] = {a0.x, a0.y, a0.z, a0.w, a1.x, a1.y, a1.z, a1.w};
  float v[16];
  float amax = 0.0f;
  uint4 out0{}, out1{};
  auto* ob0 = reinterpret_cast<__nv_bfloat162*>(&out0);
  auto* ob1 = reinterpret_cast<__nv_bfloat162*>(&out1);
#pragma unroll
  for (int i = 0; i < 8; ++i) {
    const float y0 = __uint_as_float(aa[i] << 16) * gate;
    const float y1 = __uint_as_float(aa[i] & 0xFFFF0000u) * gate;
    v[2 * i] = y0;
    v[2 * i + 1] = y1;
    amax = fmaxf(amax, fmaxf(fabsf(y0), fabsf(y1)));
    if (out_bf16_opt) {
      if (i < 4) ob0[i] = __floats2bfloat162_rn(y0, y1);
      else ob1[i - 4] = __floats2bfloat162_rn(y0, y1);
    }
  }
  if (out_bf16_opt) {
    __nv_bfloat16* dst = out_bf16_opt + static_cast<size_t>(r) * dim + col0;
    reinterpret_cast<uint4*>(dst)[0] = out0;
    reinterpret_cast<uint4*>(dst)[1] = out1;
  }
  if (q_out && sf_swz) {
    uint8_t sf = 0;
    uint2 pk{};
    ltx_quant16_pack(v, amax, sf, pk);
    sf_swz[ltx_sf_swz(r, kb, k_pad)] = sf;
    reinterpret_cast<uint2*>(q_out + static_cast<size_t>(r) * (dim >> 1))[kb] = pk;
  }
}

// ---------------------------------------------------------------------------
// Fused Bias + GeLU(tanh-approx) -> NVFP4 packed + 128x4 swizzled scales
// ---------------------------------------------------------------------------
__global__ void __launch_bounds__(256)
    bias_gelu_quant_fp4_kernel(const __nv_bfloat16* __restrict__ gemm_out,
                               const __nv_bfloat16* __restrict__ bias,
                               uint8_t* __restrict__ q_out, uint8_t* __restrict__ sf_swz,
                               unsigned int rows, unsigned int cols) {
  const unsigned int k_blks = cols >> 4;
  const unsigned int k_pad = (k_blks + 3u) & ~3u;
  const unsigned int m_pad = (rows + 127u) & ~127u;
  const size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (idx >= static_cast<size_t>(m_pad) * k_pad) return;
  const unsigned int r = static_cast<unsigned int>(idx / k_pad);
  const unsigned int kb = static_cast<unsigned int>(idx % k_pad);
  if (r >= rows || kb >= k_blks) {
    sf_swz[ltx_sf_swz(r, kb, k_pad)] = 0u;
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
    const float in0 = 0.7978845608f * fmaf(0.044715f * x0 * x0, x0, x0);
    const float in1 = 0.7978845608f * fmaf(0.044715f * x1 * x1, x1, x1);
    float t0, t1;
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
  ltx_quant16_pack(v, amax, sf, pk);
  sf_swz[ltx_sf_swz(r, kb, k_pad)] = sf;
  reinterpret_cast<uint2*>(q_out + static_cast<size_t>(r) * (cols >> 1))[kb] = pk;
}

// ---------------------------------------------------------------------------
// Vectorized Bias + Act + Residual / Gated Residual Epilogue (128-bit coalesced)
// ---------------------------------------------------------------------------
__global__ void epilogue_vec8_kernel(const __nv_bfloat16* __restrict__ gemm_out,
                                     const __nv_bfloat16* __restrict__ bias,
                                     const __nv_bfloat16* __restrict__ block_sst,
                                     const __nv_bfloat16* __restrict__ t_mod,
                                     __nv_bfloat16* __restrict__ dst, int cols8, int n_clean,
                                     int k_ts, int num_slots, int act_mode, int resid_mode,
                                     int gate_slot) {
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
  if (resid_mode != 0) {
    d_u = reinterpret_cast<const uint4*>(dst)[off8];
    db = reinterpret_cast<const __nv_bfloat162*>(&d_u);
  }
  uint4 bm_u{}, tm_u{};
  const __nv_bfloat162 *bmb = nullptr, *tmb = nullptr;
  if (resid_mode == 2 || resid_mode == 3) {
    const size_t go8 = static_cast<size_t>(gate_slot) * cols8 + c8;
    bm_u = __ldg(reinterpret_cast<const uint4*>(block_sst) + go8);
    if (resid_mode == 2) {
      const int t_idx = (k_ts > 1 && row >= n_clean) ? 1 : 0;
      const size_t t_go8 =
          (static_cast<size_t>(t_idx) * num_slots + static_cast<size_t>(gate_slot)) * cols8 + c8;
      tm_u = __ldg(reinterpret_cast<const uint4*>(t_mod) + t_go8);
    } else {
      // resid_mode == 3: A2V / V2A cross gate_timestep is [1, dim] (broadcast across all tokens)
      tm_u = __ldg(reinterpret_cast<const uint4*>(t_mod) + c8);
    }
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
    if (resid_mode == 1) {
      const float2 df = __bfloat1622float2(db[i]);
      v.x += df.x;
      v.y += df.y;
    } else if (resid_mode == 2 || resid_mode == 3) {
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
// Tensor-Core FlashAttention-2 BF16 (d=128 and d=64, SM80+/SM121!)
// Supports zero-copy Clean-Carry KV prefix [K_carry(n_carry), K_new(seq_kv_new)]!
// ---------------------------------------------------------------------------
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
__device__ __forceinline__ void ltx_fa_cp16(unsigned int s, const void* gmem, bool pred) {
  const int n = pred ? 16 : 0;
  asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;\n" ::"r"(s), "l"(gmem), "r"(n));
}

__device__ __forceinline__ void ltx_fa_mma(float* c, const unsigned int* a, unsigned int b0,
                                           unsigned int b1) {
  asm volatile(
      "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
      "{%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%0,%1,%2,%3};\n"
      : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
      : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}

__device__ __forceinline__ unsigned int ltx_fa_pack(float lo, float hi) {
  const __nv_bfloat162 v = __floats2bfloat162_rn(lo, hi);
  return *reinterpret_cast<const unsigned int*>(&v);
}

__device__ __forceinline__ float ltx_fa_ex2(float x) {
  float y;
  asm("ex2.approx.ftz.f32 %0, %1;\n" : "=f"(y) : "f"(x));
  return y;
}

__device__ __forceinline__ unsigned int ltx_fa128_at(unsigned int base, unsigned int row,
                                                     unsigned int chunk) {
  return base + (row * 128u + ((chunk ^ (row & 7u)) * 8u)) * 2u;
}

__device__ __forceinline__ unsigned int ltx_fa64_at(unsigned int base, unsigned int row,
                                                    unsigned int chunk) {
  return base + (row * 64u + ((chunk ^ (row & 7u)) * 8u)) * 2u;
}

__device__ __forceinline__ void ltx_fa_quant16_4lane_store(float x0, float x1, float x2, float x3,
                                                           unsigned int lane, unsigned int r,
                                                           unsigned int seq_q, unsigned int kb,
                                                           unsigned int k_pad, size_t dim_half,
                                                           uint8_t* q_out, uint8_t* sf_swz) {
  float mx = fmaxf(fmaxf(fabsf(x0), fabsf(x1)), fmaxf(fabsf(x2), fabsf(x3)));
  mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, 1));
  mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, 2));
  const float sf_f = fminf(mx * (1.0f / 6.0f), 448.0f);
  const __nv_fp8_e4m3 f8(sf_f);
  const float dec = static_cast<float>(f8);
  const float inv = (dec > 0.0f) ? __frcp_rn(dec) : 0.0f;
  unsigned int b_lo = 0u, b_hi = 0u;
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1200
  asm("{ .reg .b8 q; cvt.rn.satfinite.e2m1x2.f32 q, %2, %1; cvt.u32.u8 %0, q; }"
      : "=r"(b_lo)
      : "f"(__fmul_rn(x0, inv)), "f"(__fmul_rn(x1, inv)));
  asm("{ .reg .b8 q; cvt.rn.satfinite.e2m1x2.f32 q, %2, %1; cvt.u32.u8 %0, q; }"
      : "=r"(b_hi)
      : "f"(__fmul_rn(x2, inv)), "f"(__fmul_rn(x3, inv)));
#else
  b_lo = ltx_float_to_e2m1_fallback(x0 * inv) | (ltx_float_to_e2m1_fallback(x1 * inv) << 4);
  b_hi = ltx_float_to_e2m1_fallback(x2 * inv) | (ltx_float_to_e2m1_fallback(x3 * inv) << 4);
#endif
  const unsigned int b_lo1 = __shfl_down_sync(0xffffffffu, b_lo, 1, 4);
  const unsigned int b_lo2 = __shfl_down_sync(0xffffffffu, b_lo, 2, 4);
  const unsigned int b_lo3 = __shfl_down_sync(0xffffffffu, b_lo, 3, 4);
  const unsigned int b_hi1 = __shfl_down_sync(0xffffffffu, b_hi, 1, 4);
  const unsigned int b_hi2 = __shfl_down_sync(0xffffffffu, b_hi, 2, 4);
  const unsigned int b_hi3 = __shfl_down_sync(0xffffffffu, b_hi, 3, 4);
  if ((lane & 3u) == 0u && r < seq_q) {
    const unsigned int p0 = b_lo | (b_lo1 << 8) | (b_lo2 << 16) | (b_lo3 << 24);
    const unsigned int p1 = b_hi | (b_hi1 << 8) | (b_hi2 << 16) | (b_hi3 << 24);
    reinterpret_cast<uint2*>(q_out + static_cast<size_t>(r) * dim_half)[kb] = make_uint2(p0, p1);
    sf_swz[ltx_sf_swz(r, kb, k_pad)] = f8.__x;
  }
}
#endif

template <unsigned int BC, int MIN_BLOCKS, bool FUSED_FP4_GATE>
__global__ void __launch_bounds__(128, MIN_BLOCKS)
    flash_attn_d128_bf16_kernel(const __nv_bfloat16* __restrict__ Q,
                                const __nv_bfloat16* __restrict__ K_new,
                                const __nv_bfloat16* __restrict__ V_new,
                                const __nv_bfloat16* __restrict__ K_carry,
                                const __nv_bfloat16* __restrict__ V_carry,
                                __nv_bfloat16* __restrict__ O,
                                const __nv_bfloat16* __restrict__ gate_logits,
                                const __nv_bfloat16* __restrict__ gate_bias,
                                uint8_t* __restrict__ q_out, uint8_t* __restrict__ sf_swz,
                                int seq_q, int seq_kv_new, int n_carry, int num_heads,
                                int q_stride_in, int kv_stride_in, int reg_start,
                                float reg_log2_bias, int gate_stride_in,
                                const __nv_bfloat16* __restrict__ K_ref,
                                const __nv_bfloat16* __restrict__ V_ref, int n_ref,
                                float ref_log2_bias, int ref_q_start, float ref_ramp_span) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
  constexpr unsigned int BQ = 64u;
  constexpr unsigned int HD = 128u;
  constexpr unsigned int N_TILES = BC / 8u;
  constexpr unsigned int NP = N_TILES / 2u;
  constexpr unsigned int KK = BC / 16u;
  constexpr unsigned int ISSUE_ITERS = BC / 8u;
  constexpr float kScaleLog2E = 0.08838834764831843f * 1.4426950408889634f;

  __shared__ __align__(128) __nv_bfloat16 Ks[BC * HD];
  __shared__ __align__(128) __nv_bfloat16 Vs[BC * HD];

  const unsigned int q0 = blockIdx.x * BQ;
  const unsigned int head = blockIdx.y;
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

  const size_t out_stride = static_cast<size_t>(num_heads) * HD;
  const size_t q_stride = static_cast<size_t>(q_stride_in);
  const size_t kv_stride = static_cast<size_t>(kv_stride_in);
  const unsigned int u_ref =
      (K_ref && n_ref > 0 && q0 >= static_cast<unsigned int>(ref_q_start))
          ? static_cast<unsigned int>(n_ref)
          : 0u;
  float eff_ref_bias = ref_log2_bias;
  if (u_ref > 0u && ref_ramp_span > 0.0f) {
    const unsigned int active_q =
        (static_cast<unsigned int>(seq_q) > static_cast<unsigned int>(ref_q_start))
            ? (static_cast<unsigned int>(seq_q) - static_cast<unsigned int>(ref_q_start))
            : u_ref;
    const unsigned int n_lat = active_q / u_ref;
    if (n_lat > 1u) {
      const unsigned int t_rel =
          min((q0 - static_cast<unsigned int>(ref_q_start)) / u_ref, n_lat - 1u);
      const float frac = static_cast<float>(t_rel) / static_cast<float>(n_lat - 1u);
      eff_ref_bias = ref_log2_bias - ref_ramp_span * (1.0f - frac);
    }
  }
  const unsigned int u_carry = (K_carry && n_carry > 0) ? static_cast<unsigned int>(n_carry) : 0u;
  const unsigned int u_prefix = u_ref + u_carry;
  const unsigned int total_kv = u_prefix + static_cast<unsigned int>(seq_kv_new);

  unsigned int qf[8][4];
  {
    const unsigned int cr0 = min(r0, static_cast<unsigned int>(seq_q - 1));
    const unsigned int cr1 = min(r1, static_cast<unsigned int>(seq_q - 1));
    const __nv_bfloat16* p0 = Q + static_cast<size_t>(cr0) * q_stride + head * HD;
    const __nv_bfloat16* p1 = Q + static_cast<size_t>(cr1) * q_stride + head * HD;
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

  auto issue = [&](unsigned int dst, const __nv_bfloat16* src_r, const __nv_bfloat16* src_c,
                   const __nv_bfloat16* src_n, int t) {
    const unsigned int chunk = tid & 15u;
#pragma unroll
    for (unsigned int i = 0; i < ISSUE_ITERS; ++i) {
      const unsigned int row = (tid >> 4) + i * 8u;
      const unsigned int pos = static_cast<unsigned int>(t) * BC + row;
      const bool ok = pos < total_kv;
      const bool in_r = pos < u_ref;
      const bool in_c = !in_r && (pos < u_prefix);
      const __nv_bfloat16* base_ptr = in_r ? src_r : (in_c ? src_c : src_n);
      const size_t st = (in_r || in_c) ? out_stride : kv_stride;
      const unsigned int local_pos = in_r ? pos : (in_c ? (pos - u_ref) : (pos - u_prefix));
      const size_t off = ok ? (static_cast<size_t>(local_pos) * st + head * HD + chunk * 8u) : 0u;
      ltx_fa_cp16(ltx_fa128_at(dst, row, chunk), base_ptr + off, ok);
    }
    asm volatile("cp.async.commit_group;\n" ::);
  };

  float acc[16][4];
#pragma unroll
  for (int i = 0; i < 16; ++i) acc[i][0] = acc[i][1] = acc[i][2] = acc[i][3] = 0.0f;
  float m0 = -INFINITY, m1 = -INFINITY, l0 = 0.0f, l1 = 0.0f;

  const int num_tiles = static_cast<int>((total_kv + BC - 1u) / BC);
  if (num_tiles > 0) issue(ks, K_ref, K_carry, K_new, 0);

  for (int t = 0; t < num_tiles; ++t) {
    const unsigned int kt = static_cast<unsigned int>(t) * BC;
    asm volatile("cp.async.wait_group 0;\n" ::);
    __syncthreads();
    issue(vs, V_ref, V_carry, V_new, t);

    float s[N_TILES][4];
    if (warp_rows) {
#pragma unroll
      for (unsigned int n = 0; n < N_TILES; ++n) s[n][0] = s[n][1] = s[n][2] = s[n][3] = 0.0f;
#pragma unroll
      for (int k = 0; k < 8; ++k) {
#pragma unroll
        for (unsigned int np = 0; np < NP; ++np) {
          const unsigned int key = 8u * (2u * np + (lane >> 4)) + (lane & 7u);
          const unsigned int chunk = 2u * k + ((lane >> 3) & 1u);
          unsigned int b0, b1, b2, b3;
          asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n"
                       : "=r"(b0), "=r"(b1), "=r"(b2), "=r"(b3)
                       : "r"(ltx_fa128_at(ks, key, chunk)));
          ltx_fa_mma(s[2 * np], qf[k], b0, b1);
          ltx_fa_mma(s[2 * np + 1], qf[k], b2, b3);
        }
      }
#pragma unroll
      for (unsigned int n = 0; n < N_TILES; ++n) {
#pragma unroll
        for (int j = 0; j < 4; ++j) s[n][j] *= kScaleLog2E;
      }
      if (u_ref > 0u && kt < u_ref && eff_ref_bias != 0.0f) {
#pragma unroll
        for (unsigned int n = 0; n < N_TILES; ++n) {
#pragma unroll
          for (int j = 0; j < 4; ++j) {
            const unsigned int key = kt + n * 8u + t2 + (j & 1u);
            if (key < u_ref) s[n][j] += eff_ref_bias;
          }
        }
      }
      if (reg_start > 0 && kt + BC > static_cast<unsigned int>(reg_start)) {
#pragma unroll
        for (unsigned int n = 0; n < N_TILES; ++n) {
#pragma unroll
          for (int j = 0; j < 4; ++j) {
            const unsigned int key = kt + n * 8u + t2 + (j & 1u);
            if (key >= static_cast<unsigned int>(reg_start) && key < total_kv) {
              s[n][j] += reg_log2_bias;
            }
          }
        }
      }
      if (kt + BC > total_kv) {
#pragma unroll
        for (unsigned int n = 0; n < N_TILES; ++n) {
#pragma unroll
          for (int j = 0; j < 4; ++j) {
            const unsigned int key = kt + n * 8u + t2 + (j & 1u);
            if (key >= total_kv) s[n][j] = -INFINITY;
          }
        }
      }
      float tmax0 = -INFINITY, tmax1 = -INFINITY;
#pragma unroll
      for (unsigned int n = 0; n < N_TILES; ++n) {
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
      const float e0 = ltx_fa_ex2(m0 - u0), e1 = ltx_fa_ex2(m1 - u1);
      m0 = nm0;
      m1 = nm1;
      float ps0 = 0.0f, ps1 = 0.0f;
#pragma unroll
      for (unsigned int n = 0; n < N_TILES; ++n) {
        s[n][0] = ltx_fa_ex2(s[n][0] - u0);
        s[n][1] = ltx_fa_ex2(s[n][1] - u0);
        s[n][2] = ltx_fa_ex2(s[n][2] - u1);
        s[n][3] = ltx_fa_ex2(s[n][3] - u1);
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
        acc[i][0] *= e0; acc[i][1] *= e0;
        acc[i][2] *= e1; acc[i][3] *= e1;
      }
    }

    asm volatile("cp.async.wait_group 0;\n" ::);
    __syncthreads();
    if (t + 1 < num_tiles) issue(ks, K_ref, K_carry, K_new, t + 1);

    if (warp_rows) {
#pragma unroll
      for (unsigned int kk = 0; kk < KK; ++kk) {
        const unsigned int pa[4] = {
            ltx_fa_pack(s[2 * kk][0], s[2 * kk][1]),
            ltx_fa_pack(s[2 * kk][2], s[2 * kk][3]),
            ltx_fa_pack(s[2 * kk + 1][0], s[2 * kk + 1][1]),
            ltx_fa_pack(s[2 * kk + 1][2], s[2 * kk + 1][3]),
        };
#pragma unroll
        for (int dp = 0; dp < 8; ++dp) {
          const unsigned int i4 = lane >> 3;
          const unsigned int key = 16u * kk + 8u * (i4 & 1u) + (lane & 7u);
          const unsigned int chunk = 2u * dp + (i4 >> 1);
          unsigned int v0, v1, v2, v3;
          asm volatile("ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0,%1,%2,%3}, [%4];\n"
                       : "=r"(v0), "=r"(v1), "=r"(v2), "=r"(v3)
                       : "r"(ltx_fa128_at(vs, key, chunk)));
          ltx_fa_mma(acc[2 * dp], pa, v0, v1);
          ltx_fa_mma(acc[2 * dp + 1], pa, v2, v3);
        }
      }
    }
  }
  asm volatile("cp.async.wait_group 0;\n" ::);

  if (!warp_rows) return;
  const float inv0 = 1.0f / fmaxf(l0, 1e-12f);
  const float inv1 = 1.0f / fmaxf(l1, 1e-12f);
  if constexpr (FUSED_FP4_GATE) {
    const unsigned int cr0 = min(r0, static_cast<unsigned int>(seq_q - 1));
    const unsigned int cr1 = min(r1, static_cast<unsigned int>(seq_q - 1));
    const float gb = gate_bias ? b2f(__ldg(gate_bias + head)) : 0.0f;
    const size_t g_st = static_cast<size_t>(gate_stride_in > 0 ? gate_stride_in : num_heads);
    const float g0 = 2.0f * __frcp_rn(1.0f + __expf(-(b2f(gate_logits[static_cast<size_t>(cr0) * g_st + head]) + gb)));
    const float g1 = 2.0f * __frcp_rn(1.0f + __expf(-(b2f(gate_logits[static_cast<size_t>(cr1) * g_st + head]) + gb)));
    const float sc0 = inv0 * g0;
    const float sc1 = inv1 * g1;
    const unsigned int k_pad = ((static_cast<unsigned int>(out_stride) >> 4) + 3u) & ~3u;
    const size_t dim_half = out_stride >> 1;
    const unsigned int kb_base = head * (HD >> 4);
#pragma unroll
    for (unsigned int g = 0; g < 8; ++g) {
      ltx_fa_quant16_4lane_store(acc[2 * g][0] * sc0, acc[2 * g][1] * sc0,
                                 acc[2 * g + 1][0] * sc0, acc[2 * g + 1][1] * sc0, lane, r0,
                                 static_cast<unsigned int>(seq_q), kb_base + g, k_pad, dim_half,
                                 q_out, sf_swz);
      ltx_fa_quant16_4lane_store(acc[2 * g][2] * sc1, acc[2 * g][3] * sc1,
                                 acc[2 * g + 1][2] * sc1, acc[2 * g + 1][3] * sc1, lane, r1,
                                 static_cast<unsigned int>(seq_q), kb_base + g, k_pad, dim_half,
                                 q_out, sf_swz);
    }
  } else {
#pragma unroll
    for (int d = 0; d < 16; ++d) {
      const unsigned int col = head * HD + d * 8u + t2;
      if (r0 < static_cast<unsigned int>(seq_q)) {
        *reinterpret_cast<__nv_bfloat162*>(O + static_cast<size_t>(r0) * out_stride + col) =
            __floats2bfloat162_rn(acc[d][0] * inv0, acc[d][1] * inv0);
      }
      if (r1 < static_cast<unsigned int>(seq_q)) {
        *reinterpret_cast<__nv_bfloat162*>(O + static_cast<size_t>(r1) * out_stride + col) =
            __floats2bfloat162_rn(acc[d][2] * inv1, acc[d][3] * inv1);
      }
    }
  }
#else
  (void)Q; (void)K_new; (void)V_new; (void)K_carry; (void)V_carry; (void)O;
  (void)gate_logits; (void)gate_bias; (void)q_out; (void)sf_swz;
  (void)seq_q; (void)seq_kv_new; (void)n_carry; (void)num_heads;
  (void)q_stride_in; (void)kv_stride_in; (void)reg_start; (void)reg_log2_bias;
  (void)gate_stride_in; (void)K_ref; (void)V_ref; (void)n_ref; (void)ref_log2_bias; (void)ref_q_start; (void)ref_ramp_span;
#endif
}

// ---------------------------------------------------------------------------
// SM121 FULL-FP8 FlashAttention-2 (d=128, m16n8k32 Q*K^T + m16n8k32 P*V)
// + Direct RMSNorm/Split-RoPE -> FP8 Quantizers & Online-Rescaled Tile V_sc!
// ---------------------------------------------------------------------------
__device__ __forceinline__ float ltx_warp_max(float v) {
#pragma unroll
  for (int o = 16; o > 0; o >>= 1) v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, o));
  return v;
}

__device__ __forceinline__ float ltx_halfwarp_max(float v) {
#pragma unroll
  for (int o = 8; o > 0; o >>= 1) v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, o));
  return v;
}

__device__ __forceinline__ unsigned int ltx_pack_fp8x4(float f0, float f1, float f2, float f3) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 890
  unsigned short lo, hi;
  asm("cvt.rn.satfinite.e4m3x2.f32 %0, %2, %1;" : "=h"(lo) : "f"(f0), "f"(f1));
  asm("cvt.rn.satfinite.e4m3x2.f32 %0, %2, %1;" : "=h"(hi) : "f"(f2), "f"(f3));
  return static_cast<unsigned int>(lo) | (static_cast<unsigned int>(hi) << 16);
#else
  const unsigned int b0 = __nv_fp8_e4m3(f0).__x;
  const unsigned int b1 = __nv_fp8_e4m3(f1).__x;
  const unsigned int b2 = __nv_fp8_e4m3(f2).__x;
  const unsigned int b3 = __nv_fp8_e4m3(f3).__x;
  return b0 | (b1 << 8) | (b2 << 16) | (b3 << 24);
#endif
}

// Fused Q+K RMSNorm + Split-RoPE -> per-row-head FP8 E4M3 (half the write bytes of BF16!).
// 512 threads/block (16 threads = exact half-warp per head for dim=4096, head_dim=128!).
__global__ void __launch_bounds__(512, 2)
    qk_rmsnorm_splitrope_strided_to_fp8_kernel(
        const __nv_bfloat16* __restrict__ qkv, const __nv_bfloat16* __restrict__ qn_w,
        const __nv_bfloat16* __restrict__ kn_w, const float2* __restrict__ rope_cs,
        uint8_t* __restrict__ q_fp8_out, float* __restrict__ q_sc_out,
        uint8_t* __restrict__ k_fp8_out, float* __restrict__ k_sc_out,
        uint8_t* __restrict__ k_carry_fp8_dst, float* __restrict__ k_carry_sc_dst,
        int n_clean_copy, int dim, int num_heads, int head_dim, float eps) {
  __shared__ float smem[64];
  const int row = blockIdx.x;
  const int tid = threadIdx.x;
  const int half_hd = head_dim >> 1;
  const int pair_base = tid << 2;
  const int head = pair_base / half_hd;
  const int j0 = pair_base - head * half_hd;
  const int c0 = head * head_dim + j0;
  const int c1 = c0 + half_hd;
  const size_t base = static_cast<size_t>(row) * (3 * dim);
  const size_t out_row = static_cast<size_t>(row) * dim;

  auto load4 = [&](const __nv_bfloat16* p, float dst[4]) {
    const uint2 u = *reinterpret_cast<const uint2*>(p);
    dst[0] = __uint_as_float(u.x << 16);
    dst[1] = __uint_as_float(u.x & 0xFFFF0000u);
    dst[2] = __uint_as_float(u.y << 16);
    dst[3] = __uint_as_float(u.y & 0xFFFF0000u);
  };
  auto load4_ro = [&](const __nv_bfloat16* p, float dst[4]) {
    const uint2 u = __ldg(reinterpret_cast<const uint2*>(p));
    dst[0] = __uint_as_float(u.x << 16);
    dst[1] = __uint_as_float(u.x & 0xFFFF0000u);
    dst[2] = __uint_as_float(u.y << 16);
    dst[3] = __uint_as_float(u.y & 0xFFFF0000u);
  };

  float q0[4], q1[4], k0[4], k1[4];
  load4(qkv + base + c0, q0);
  load4(qkv + base + c1, q1);
  load4(qkv + base + dim + c0, k0);
  load4(qkv + base + dim + c1, k1);

  float sq_q = 0.0f, sq_k = 0.0f;
#pragma unroll
  for (int i = 0; i < 4; ++i) {
    sq_q = fmaf(q0[i], q0[i], fmaf(q1[i], q1[i], sq_q));
    sq_k = fmaf(k0[i], k0[i], fmaf(k1[i], k1[i], sq_k));
  }
  const float inv_dim = 1.0f / static_cast<float>(dim);
  const float2 sqs = block_sum2(sq_q, sq_k, smem);
  const float inv_q = rsqrtf(sqs.x * inv_dim + eps);
  const float inv_k = rsqrtf(sqs.y * inv_dim + eps);

  float qw0[4], qw1[4], kw0[4], kw1[4];
  load4_ro(qn_w + c0, qw0);
  load4_ro(qn_w + c1, qw1);
  load4_ro(kn_w + c0, kw0);
  load4_ro(kn_w + c1, kw1);

  const float2* cs_p = rope_cs + static_cast<size_t>(row) * (dim >> 1) + pair_base;
  float qo0[4], qo1[4], ko0[4], ko1[4];
  float qmx = 0.0f, kmx = 0.0f;
#pragma unroll
  for (int i = 0; i < 4; ++i) {
    const float2 cs = __ldg(cs_p + i);
    const float qx = q0[i] * inv_q * qw0[i];
    const float qy = q1[i] * inv_q * qw1[i];
    qo0[i] = qx * cs.x - qy * cs.y;
    qo1[i] = qy * cs.x + qx * cs.y;
    qmx = fmaxf(qmx, fmaxf(fabsf(qo0[i]), fabsf(qo1[i])));

    const float kx = k0[i] * inv_k * kw0[i];
    const float ky = k1[i] * inv_k * kw1[i];
    ko0[i] = kx * cs.x - ky * cs.y;
    ko1[i] = ky * cs.x + kx * cs.y;
    kmx = fmaxf(kmx, fmaxf(fabsf(ko0[i]), fabsf(ko1[i])));
  }

  // Exact per-(row, head) amax via 16-thread half-warp shuffle (zero smem!)
  const float qsc = fmaxf(ltx_halfwarp_max(qmx), 1e-6f) * (1.0f / 448.0f);
  const float ksc = fmaxf(ltx_halfwarp_max(kmx), 1e-6f) * (1.0f / 448.0f);
  const float qinv = __frcp_rn(qsc);
  const float kinv = __frcp_rn(ksc);
  if ((tid & 15) == 0) {
    q_sc_out[static_cast<size_t>(row) * num_heads + head] = qsc;
    k_sc_out[static_cast<size_t>(row) * num_heads + head] = ksc;
    if (k_carry_sc_dst != nullptr && row < n_clean_copy) {
      k_carry_sc_dst[static_cast<size_t>(row) * num_heads + head] = ksc;
    }
  }
  const unsigned int pq0 = ltx_pack_fp8x4(qo0[0] * qinv, qo0[1] * qinv, qo0[2] * qinv, qo0[3] * qinv);
  const unsigned int pq1 = ltx_pack_fp8x4(qo1[0] * qinv, qo1[1] * qinv, qo1[2] * qinv, qo1[3] * qinv);
  const unsigned int pk0 = ltx_pack_fp8x4(ko0[0] * kinv, ko0[1] * kinv, ko0[2] * kinv, ko0[3] * kinv);
  const unsigned int pk1 = ltx_pack_fp8x4(ko1[0] * kinv, ko1[1] * kinv, ko1[2] * kinv, ko1[3] * kinv);
  *reinterpret_cast<unsigned int*>(q_fp8_out + out_row + c0) = pq0;
  *reinterpret_cast<unsigned int*>(q_fp8_out + out_row + c1) = pq1;
  *reinterpret_cast<unsigned int*>(k_fp8_out + out_row + c0) = pk0;
  *reinterpret_cast<unsigned int*>(k_fp8_out + out_row + c1) = pk1;
  if (k_carry_fp8_dst != nullptr && row < n_clean_copy) {
    *reinterpret_cast<unsigned int*>(k_carry_fp8_dst + out_row + c0) = pk0;
    *reinterpret_cast<unsigned int*>(k_carry_fp8_dst + out_row + c1) = pk1;
  }
}

// Fused Bias + RMSNorm (+ optional Split-RoPE) -> per-row-head FP8 E4M3 (for v2.q!)
__global__ void __launch_bounds__(512, 2)
    bias_rmsnorm_splitrope_to_fp8_kernel(
        const __nv_bfloat16* __restrict__ gemm_out, const __nv_bfloat16* __restrict__ bias,
        const __nv_bfloat16* __restrict__ norm_w, const float2* __restrict__ rope_cs_opt,
        uint8_t* __restrict__ q_fp8_out, float* __restrict__ q_sc_out, int dim, int num_heads,
        int head_dim, float eps) {
  __shared__ float smem[32];
  const int row = blockIdx.x;
  const int tid = threadIdx.x;
  const int half_hd = head_dim >> 1;
  const int pair_base = tid << 2;
  const int head = pair_base / half_hd;
  const int j0 = pair_base - head * half_hd;
  const int c0 = head * head_dim + j0;
  const int c1 = c0 + half_hd;
  const size_t r_off = static_cast<size_t>(row) * dim;

  auto load4 = [&](const __nv_bfloat16* p, float out[4]) {
    const uint2 u = *reinterpret_cast<const uint2*>(p);
    out[0] = __uint_as_float(u.x << 16);
    out[1] = __uint_as_float(u.x & 0xFFFF0000u);
    out[2] = __uint_as_float(u.y << 16);
    out[3] = __uint_as_float(u.y & 0xFFFF0000u);
  };
  auto load4_ro = [&](const __nv_bfloat16* p, float out[4]) {
    const uint2 u = __ldg(reinterpret_cast<const uint2*>(p));
    out[0] = __uint_as_float(u.x << 16);
    out[1] = __uint_as_float(u.x & 0xFFFF0000u);
    out[2] = __uint_as_float(u.y << 16);
    out[3] = __uint_as_float(u.y & 0xFFFF0000u);
  };

  float x0[4], x1[4], b0[4], b1[4];
  load4(gemm_out + r_off + c0, x0);
  load4(gemm_out + r_off + c1, x1);
  load4_ro(bias + c0, b0);
  load4_ro(bias + c1, b1);

  float sq = 0.0f;
#pragma unroll
  for (int i = 0; i < 4; ++i) {
    x0[i] += b0[i];
    x1[i] += b1[i];
    sq = fmaf(x0[i], x0[i], fmaf(x1[i], x1[i], sq));
  }
  const float inv_rms = rsqrtf(block_sum(sq, smem) / static_cast<float>(dim) + eps);

  float w0[4], w1[4];
  load4_ro(norm_w + c0, w0);
  load4_ro(norm_w + c1, w1);

  float o0[4], o1[4];
  float mx = 0.0f;
  if (rope_cs_opt != nullptr) {
    const float2* cs_p = rope_cs_opt + static_cast<size_t>(row) * (dim >> 1) + pair_base;
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      const float2 cs = __ldg(cs_p + i);
      const float vx = x0[i] * inv_rms * w0[i];
      const float vy = x1[i] * inv_rms * w1[i];
      o0[i] = vx * cs.x - vy * cs.y;
      o1[i] = vy * cs.x + vx * cs.y;
      mx = fmaxf(mx, fmaxf(fabsf(o0[i]), fabsf(o1[i])));
    }
  } else {
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      o0[i] = x0[i] * inv_rms * w0[i];
      o1[i] = x1[i] * inv_rms * w1[i];
      mx = fmaxf(mx, fmaxf(fabsf(o0[i]), fabsf(o1[i])));
    }
  }
  const float sc = fmaxf(ltx_halfwarp_max(mx), 1e-6f) * (1.0f / 448.0f);
  const float inv = __frcp_rn(sc);
  if ((tid & 15) == 0) q_sc_out[static_cast<size_t>(row) * num_heads + head] = sc;
  *reinterpret_cast<unsigned int*>(q_fp8_out + r_off + c0) =
      ltx_pack_fp8x4(o0[0] * inv, o0[1] * inv, o0[2] * inv, o0[3] * inv);
  *reinterpret_cast<unsigned int*>(q_fp8_out + r_off + c1) =
      ltx_pack_fp8x4(o1[0] * inv, o1[1] * inv, o1[2] * inv, o1[3] * inv);
}

// Per-BC64-tile-head FP8 quantizer for static prompt K_bf16 [seq_kv, num_heads*128].
__global__ void __launch_bounds__(256)
    quant_k_fp8_per_tile64_kernel(const __nv_bfloat16* __restrict__ K_bf16,
                                  uint8_t* __restrict__ K_fp8, float* __restrict__ K_sc, int seq_kv,
                                  int num_heads) {
  __shared__ __align__(128) __nv_bfloat16 smem_k[64][128];
  __shared__ float smem_max[8];
  const int tile = blockIdx.x, head = blockIdx.y, tid = threadIdx.x;
  const int row0 = tile * 64;
  const size_t stride = static_cast<size_t>(num_heads) * 128u;
  const int c8 = tid & 15;
  const int r_base = tid >> 4;
  float lmax = 0.0f;
#pragma unroll
  for (int it = 0; it < 4; ++it) {
    const int r = r_base + it * 16;
    const int gr = row0 + r;
    uint4 u{};
    if (gr < seq_kv) {
      u = *reinterpret_cast<const uint4*>(K_bf16 + static_cast<size_t>(gr) * stride + head * 128 +
                                          c8 * 8);
    }
    *reinterpret_cast<uint4*>(&smem_k[r][c8 * 8]) = u;
    const unsigned int a[4] = {u.x, u.y, u.z, u.w};
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      lmax = fmaxf(lmax, fmaxf(fabsf(__uint_as_float(a[i] << 16)),
                               fabsf(__uint_as_float(a[i] & 0xFFFF0000u))));
    }
  }
  lmax = ltx_warp_max(lmax);
  if ((tid & 31) == 0) smem_max[tid >> 5] = lmax;
  __syncthreads();
  float tmax = (tid < 8) ? smem_max[tid] : 0.0f;
  if (tid < 32) {
    tmax = ltx_warp_max(tmax);
    if (tid == 0) smem_max[0] = fmaxf(tmax, 1e-6f) * (1.0f / 448.0f);
  }
  __syncthreads();
  const float sc = smem_max[0];
  const float inv = __frcp_rn(sc);
  if (tid == 0) K_sc[static_cast<size_t>(tile) * num_heads + head] = sc;
#pragma unroll
  for (int it = 0; it < 4; ++it) {
    const int r = r_base + it * 16;
    const int gr = row0 + r;
    if (gr < seq_kv) {
      const uint4 u = *reinterpret_cast<const uint4*>(&smem_k[r][c8 * 8]);
      const unsigned int p0 = ltx_pack_fp8x4(
          __uint_as_float(u.x << 16) * inv, __uint_as_float(u.x & 0xFFFF0000u) * inv,
          __uint_as_float(u.y << 16) * inv, __uint_as_float(u.y & 0xFFFF0000u) * inv);
      const unsigned int p1 = ltx_pack_fp8x4(
          __uint_as_float(u.z << 16) * inv, __uint_as_float(u.z & 0xFFFF0000u) * inv,
          __uint_as_float(u.w << 16) * inv, __uint_as_float(u.w & 0xFFFF0000u) * inv);
      *reinterpret_cast<uint2*>(K_fp8 + static_cast<size_t>(gr) * stride + head * 128 + c8 * 8) =
          make_uint2(p0, p1);
    }
  }
}

// Single-pass strided V_bf16 -> transposed [H, ntiles, 128, 64] FP8 + per-tile V_sc [ntiles, H].
// Optionally writes carry prefix tiles (< n_carry_tiles) directly into vt_carry_dst / vsc_carry_dst!
__global__ void __launch_bounds__(256)
    quant_transpose_v_fp8_tile64_kernel(const __nv_bfloat16* __restrict__ V_bf16, int kv_stride,
                                        int seq_kv, int num_heads, uint8_t* __restrict__ Vt_fp8,
                                        float* __restrict__ V_sc,
                                        uint8_t* __restrict__ vt_carry_dst,
                                        float* __restrict__ vsc_carry_dst, int n_carry_tiles) {
  __shared__ __align__(128) __nv_bfloat16 smem_v[64][128 + 8];
  __shared__ float smem_max[8];
  const int tile = blockIdx.x, head = blockIdx.y, tid = threadIdx.x;
  const int ntiles = gridDim.x;
  const int row0 = tile * 64;
  const int c8 = tid & 15;
  const int r_base = tid >> 4;
  float lmax = 0.0f;
#pragma unroll
  for (int it = 0; it < 4; ++it) {
    const int r = r_base + it * 16;
    const int gr = row0 + r;
    uint4 u{};
    if (gr < seq_kv) {
      u = *reinterpret_cast<const uint4*>(V_bf16 + static_cast<size_t>(gr) * kv_stride +
                                          head * 128 + c8 * 8);
    }
    *reinterpret_cast<uint4*>(&smem_v[r][c8 * 8]) = u;
    const unsigned int a[4] = {u.x, u.y, u.z, u.w};
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      lmax = fmaxf(lmax, fmaxf(fabsf(__uint_as_float(a[i] << 16)),
                               fabsf(__uint_as_float(a[i] & 0xFFFF0000u))));
    }
  }
  lmax = ltx_warp_max(lmax);
  if ((tid & 31) == 0) smem_max[tid >> 5] = lmax;
  __syncthreads();
  float tmax = (tid < 8) ? smem_max[tid] : 0.0f;
  if (tid < 32) {
    tmax = ltx_warp_max(tmax);
    if (tid == 0) smem_max[0] = fmaxf(tmax, 1e-6f) * (1.0f / 448.0f);
  }
  __syncthreads();
  const float sc = smem_max[0];
  const float inv = __frcp_rn(sc);
  const bool do_carry = (vt_carry_dst != nullptr && tile < n_carry_tiles);
  if (tid == 0) {
    V_sc[static_cast<size_t>(tile) * num_heads + head] = sc;
    if (do_carry && vsc_carry_dst != nullptr) {
      vsc_carry_dst[static_cast<size_t>(tile) * num_heads + head] = sc;
    }
  }

  uint8_t* dst = Vt_fp8 + (static_cast<size_t>(head) * ntiles + tile) * (128u * 64u);
  uint8_t* dst_c =
      do_carry ? (vt_carry_dst + (static_cast<size_t>(head) * n_carry_tiles + tile) * (128u * 64u))
               : nullptr;
  const int r4 = (tid & 15) * 4;
  const int d_base = tid >> 4;
#pragma unroll
  for (int it = 0; it < 8; ++it) {
    const int d = d_base + it * 16;
    const unsigned int pk = ltx_pack_fp8x4(
        b2f(smem_v[r4 + 0][d]) * inv, b2f(smem_v[r4 + 1][d]) * inv, b2f(smem_v[r4 + 2][d]) * inv,
        b2f(smem_v[r4 + 3][d]) * inv);
    *reinterpret_cast<unsigned int*>(dst + d * 64 + r4) = pk;
    if (do_carry) *reinterpret_cast<unsigned int*>(dst_c + d * 64 + r4) = pk;
  }
}

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 890
__device__ __forceinline__ void ltx_fa_mma_fp8(float* c, const unsigned int* a, unsigned int b0,
                                               unsigned int b1) {
  asm volatile(
      "mma.sync.aligned.m16n8k32.row.col.f32.e4m3.e4m3.f32 "
      "{%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%0,%1,%2,%3};\n"
      : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
      : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}

__device__ __forceinline__ unsigned int ltx_fa_fp8_at128(unsigned int base, unsigned int row,
                                                         unsigned int ch16) {
  return base + row * 128u + ((ch16 ^ (row & 7u)) << 4);
}

__device__ __forceinline__ unsigned int ltx_fa_fp8_atvt(unsigned int base, unsigned int d_row,
                                                        unsigned int ch16) {
  return base + d_row * 64u + ((ch16 ^ (d_row & 3u)) << 4);
}
#endif

template <bool PER_TILE_K_SCALE>
__global__ void __launch_bounds__(128, 2)
    flash_attn_d128_full_fp8_gated_fp4_kernel(
        const uint8_t* __restrict__ Q_fp8, const float* __restrict__ Q_sc,
        const uint8_t* __restrict__ K_new_fp8, const float* __restrict__ K_new_sc,
        const uint8_t* __restrict__ Vt_new_fp8, const float* __restrict__ V_new_sc,
        const uint8_t* __restrict__ K_carry_fp8, const float* __restrict__ K_carry_sc,
        const uint8_t* __restrict__ Vt_carry_fp8, const float* __restrict__ V_carry_sc,
        const __nv_bfloat16* __restrict__ gate_logits, const __nv_bfloat16* __restrict__ gate_bias,
        uint8_t* __restrict__ q_out, uint8_t* __restrict__ sf_swz, int seq_q, int seq_kv_new,
        int n_carry, int num_heads, int reg_start, float reg_log2_bias, int gate_stride_in,
        const uint8_t* __restrict__ K_ref_fp8, const float* __restrict__ K_ref_sc,
        const uint8_t* __restrict__ Vt_ref_fp8, const float* __restrict__ V_ref_sc, int n_ref,
        float ref_log2_bias, int ref_q_start, float ref_ramp_span) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 890
  constexpr unsigned int BQ = 64u;
  constexpr unsigned int BC = 64u;
  constexpr unsigned int HD = 128u;
  constexpr unsigned int N_TILES = 8u;
  constexpr unsigned int NP = 4u;
  constexpr unsigned int KK = 2u;
  constexpr float kScaleLog2E = 0.08838834764831843f * 1.4426950408889634f;

  __shared__ __align__(128) uint8_t Ks[BC * HD];
  __shared__ __align__(128) uint8_t Vs[HD * BC];
  __shared__ float Ksc_s[BC];

  const unsigned int q0 = blockIdx.x * BQ;
  const unsigned int head = blockIdx.y;
  const unsigned int tid = threadIdx.x;
  const unsigned int warp = tid >> 5;
  const unsigned int lane = tid & 31u;
  if (q0 >= static_cast<unsigned int>(seq_q)) return;

  const unsigned int g8 = lane >> 2;
  const unsigned int t4 = (lane & 3u) * 4u;
  const unsigned int t2 = (lane & 3u) * 2u;
  const unsigned int r_base = q0 + warp * 16u;
  const unsigned int r0 = r_base + g8;
  const unsigned int r1 = r0 + 8u;
  const bool warp_rows = r_base < static_cast<unsigned int>(seq_q);

  const size_t stride = static_cast<size_t>(num_heads) * HD;
  const unsigned int u_ref =
      (K_ref_fp8 && n_ref > 0 && q0 >= static_cast<unsigned int>(ref_q_start))
          ? static_cast<unsigned int>(n_ref)
          : 0u;
  float eff_ref_bias = ref_log2_bias;
  if (u_ref > 0u && ref_ramp_span > 0.0f) {
    const unsigned int active_q =
        (static_cast<unsigned int>(seq_q) > static_cast<unsigned int>(ref_q_start))
            ? (static_cast<unsigned int>(seq_q) - static_cast<unsigned int>(ref_q_start))
            : u_ref;
    const unsigned int n_lat = active_q / u_ref;
    if (n_lat > 1u) {
      const unsigned int t_rel =
          min((q0 - static_cast<unsigned int>(ref_q_start)) / u_ref, n_lat - 1u);
      const float frac = static_cast<float>(t_rel) / static_cast<float>(n_lat - 1u);
      eff_ref_bias = ref_log2_bias - ref_ramp_span * (1.0f - frac);
    }
  }
  const unsigned int ref_tiles = u_ref / BC;
  const unsigned int u_carry =
      (K_carry_fp8 && n_carry > 0) ? static_cast<unsigned int>(n_carry) : 0u;
  const unsigned int carry_tiles = u_carry / BC;
  const unsigned int u_prefix = u_ref + u_carry;
  const unsigned int prefix_tiles = ref_tiles + carry_tiles;
  const unsigned int new_tiles = (static_cast<unsigned int>(seq_kv_new) + BC - 1u) / BC;
  const unsigned int total_kv = u_prefix + static_cast<unsigned int>(seq_kv_new);
  const int num_tiles = static_cast<int>(prefix_tiles + new_tiles);

  const unsigned int cr0 = min(r0, static_cast<unsigned int>(seq_q - 1));
  const unsigned int cr1 = min(r1, static_cast<unsigned int>(seq_q - 1));
  unsigned int qf[4][4];
  {
    const uint8_t* p0 = Q_fp8 + static_cast<size_t>(cr0) * stride + head * HD;
    const uint8_t* p1 = Q_fp8 + static_cast<size_t>(cr1) * stride + head * HD;
#pragma unroll
    for (int k = 0; k < 4; ++k) {
      qf[k][0] = *reinterpret_cast<const unsigned int*>(p0 + k * 32 + t4);
      qf[k][1] = *reinterpret_cast<const unsigned int*>(p1 + k * 32 + t4);
      qf[k][2] = *reinterpret_cast<const unsigned int*>(p0 + k * 32 + t4 + 16);
      qf[k][3] = *reinterpret_cast<const unsigned int*>(p1 + k * 32 + t4 + 16);
    }
  }
  const float qs0 = Q_sc[static_cast<size_t>(cr0) * num_heads + head] * kScaleLog2E;
  const float qs1 = Q_sc[static_cast<size_t>(cr1) * num_heads + head] * kScaleLog2E;

  const unsigned int ks = static_cast<unsigned int>(__cvta_generic_to_shared(Ks));
  const unsigned int vs = static_cast<unsigned int>(__cvta_generic_to_shared(Vs));

  auto issue_k = [&](int t) {
    const unsigned int ch = tid & 7u;
#pragma unroll
    for (unsigned int i = 0; i < 4u; ++i) {
      const unsigned int row = (tid >> 3) + i * 16u;
      const unsigned int pos = static_cast<unsigned int>(t) * BC + row;
      const bool ok = pos < total_kv;
      const bool in_r = pos < u_ref;
      const bool in_c = !in_r && (pos < u_prefix);
      const uint8_t* base_p = in_r ? K_ref_fp8 : (in_c ? K_carry_fp8 : K_new_fp8);
      const unsigned int lpos = in_r ? pos : (in_c ? (pos - u_ref) : (pos - u_prefix));
      const size_t off = ok ? (static_cast<size_t>(lpos) * stride + head * HD + ch * 16u) : 0u;
      ltx_fa_cp16(ltx_fa_fp8_at128(ks, row, ch), base_p + off, ok);
    }
    asm volatile("cp.async.commit_group;\n" ::);
  };

  auto issue_vt = [&](int t) {
    const unsigned int ut = static_cast<unsigned int>(t);
    const bool in_r = ut < ref_tiles;
    const bool in_c = !in_r && (ut < prefix_tiles);
    const uint8_t* base_p =
        in_r ? (Vt_ref_fp8 + (static_cast<size_t>(head) * ref_tiles + ut) * (HD * BC))
             : (in_c ? (Vt_carry_fp8 +
                        (static_cast<size_t>(head) * carry_tiles + (ut - ref_tiles)) * (HD * BC))
                     : (Vt_new_fp8 +
                        (static_cast<size_t>(head) * new_tiles + (ut - prefix_tiles)) * (HD * BC)));
    const unsigned int ch = tid & 3u;
#pragma unroll
    for (unsigned int i = 0; i < 4u; ++i) {
      const unsigned int d_row = (tid >> 2) + i * 32u;
      ltx_fa_cp16(ltx_fa_fp8_atvt(vs, d_row, ch), base_p + d_row * BC + ch * 16u, true);
    }
    asm volatile("cp.async.commit_group;\n" ::);
  };

  float acc[16][4];
#pragma unroll
  for (int i = 0; i < 16; ++i) acc[i][0] = acc[i][1] = acc[i][2] = acc[i][3] = 0.0f;
  float m0 = -INFINITY, m1 = -INFINITY, l0 = 0.0f, l1 = 0.0f;
  float vmax = 1e-12f;

  if (num_tiles > 0) issue_k(0);

  for (int t = 0; t < num_tiles; ++t) {
    const unsigned int kt = static_cast<unsigned int>(t) * BC;
    if constexpr (!PER_TILE_K_SCALE) {
      if (tid < BC) {
        const unsigned int pos = kt + tid;
        if (pos < total_kv) {
          const bool in_r = pos < u_ref;
          const bool in_c = !in_r && (pos < u_prefix);
          const float* scp = in_r ? K_ref_sc : (in_c ? K_carry_sc : K_new_sc);
          const unsigned int lpos = in_r ? pos : (in_c ? (pos - u_ref) : (pos - u_prefix));
          Ksc_s[tid] = __ldg(scp + static_cast<size_t>(lpos) * num_heads + head);
        } else {
          Ksc_s[tid] = 0.0f;
        }
      }
    }
    asm volatile("cp.async.wait_group 0;\n" ::);
    __syncthreads();
    issue_vt(t);

    float s[N_TILES][4];
    float p_scale = 448.0f;
    if (warp_rows) {
#pragma unroll
      for (unsigned int n = 0; n < N_TILES; ++n) s[n][0] = s[n][1] = s[n][2] = s[n][3] = 0.0f;
#pragma unroll
      for (int k = 0; k < 4; ++k) {
#pragma unroll
        for (unsigned int np = 0; np < NP; ++np) {
          const unsigned int key = 8u * (2u * np + (lane >> 4)) + (lane & 7u);
          const unsigned int ch16 = 2u * k + ((lane >> 3) & 1u);
          unsigned int b0, b1, b2, b3;
          asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n"
                       : "=r"(b0), "=r"(b1), "=r"(b2), "=r"(b3)
                       : "r"(ltx_fa_fp8_at128(ks, key, ch16)));
          ltx_fa_mma_fp8(s[2 * np], qf[k], b0, b1);
          ltx_fa_mma_fp8(s[2 * np + 1], qf[k], b2, b3);
        }
      }
      const unsigned int ut = static_cast<unsigned int>(t);
      if constexpr (PER_TILE_K_SCALE) {
        const bool in_r = ut < ref_tiles;
        const bool in_c = !in_r && (ut < prefix_tiles);
        const float kst =
            in_r ? __ldg(K_ref_sc + static_cast<size_t>(ut) * num_heads + head)
                 : (in_c ? __ldg(K_carry_sc + static_cast<size_t>(ut - ref_tiles) * num_heads + head)
                         : __ldg(K_new_sc + static_cast<size_t>(ut - prefix_tiles) * num_heads + head));
        const float sc0 = qs0 * kst, sc1 = qs1 * kst;
#pragma unroll
        for (unsigned int n = 0; n < N_TILES; ++n) {
          s[n][0] *= sc0; s[n][1] *= sc0;
          s[n][2] *= sc1; s[n][3] *= sc1;
        }
      } else {
#pragma unroll
        for (unsigned int n = 0; n < N_TILES; ++n) {
          const float ks_a = Ksc_s[n * 8u + t2];
          const float ks_b = Ksc_s[n * 8u + t2 + 1u];
          s[n][0] *= qs0 * ks_a; s[n][1] *= qs0 * ks_b;
          s[n][2] *= qs1 * ks_a; s[n][3] *= qs1 * ks_b;
        }
      }
      if (ut < ref_tiles && eff_ref_bias != 0.0f) {
#pragma unroll
        for (unsigned int n = 0; n < N_TILES; ++n) {
          s[n][0] += eff_ref_bias; s[n][1] += eff_ref_bias;
          s[n][2] += eff_ref_bias; s[n][3] += eff_ref_bias;
        }
      }
      if (reg_start > 0 && kt + BC > static_cast<unsigned int>(reg_start)) {
#pragma unroll
        for (unsigned int n = 0; n < N_TILES; ++n) {
#pragma unroll
          for (int j = 0; j < 4; ++j) {
            const unsigned int key = kt + n * 8u + t2 + (j & 1u);
            if (key >= static_cast<unsigned int>(reg_start) && key < total_kv) {
              s[n][j] += reg_log2_bias;
            }
          }
        }
      }
      if (kt + BC > total_kv) {
#pragma unroll
        for (unsigned int n = 0; n < N_TILES; ++n) {
#pragma unroll
          for (int j = 0; j < 4; ++j) {
            const unsigned int key = kt + n * 8u + t2 + (j & 1u);
            if (key >= total_kv) s[n][j] = -INFINITY;
          }
        }
      }
      float tmax0 = -INFINITY, tmax1 = -INFINITY;
#pragma unroll
      for (unsigned int n = 0; n < N_TILES; ++n) {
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
      const float e0 = ltx_fa_ex2(m0 - u0), e1 = ltx_fa_ex2(m1 - u1);
      m0 = nm0; m1 = nm1;
      float ps0 = 0.0f, ps1 = 0.0f;
#pragma unroll
      for (unsigned int n = 0; n < N_TILES; ++n) {
        s[n][0] = ltx_fa_ex2(s[n][0] - u0);
        s[n][1] = ltx_fa_ex2(s[n][1] - u0);
        s[n][2] = ltx_fa_ex2(s[n][2] - u1);
        s[n][3] = ltx_fa_ex2(s[n][3] - u1);
        ps0 += s[n][0] + s[n][1];
        ps1 += s[n][2] + s[n][3];
      }
      ps0 += __shfl_xor_sync(0xffffffffu, ps0, 1);
      ps0 += __shfl_xor_sync(0xffffffffu, ps0, 2);
      ps1 += __shfl_xor_sync(0xffffffffu, ps1, 1);
      ps1 += __shfl_xor_sync(0xffffffffu, ps1, 2);
      l0 = l0 * e0 + ps0;
      l1 = l1 * e1 + ps1;

      const bool in_r_v = ut < ref_tiles;
      const bool in_c_v = !in_r_v && (ut < prefix_tiles);
      const float vst =
          in_r_v ? __ldg(V_ref_sc + static_cast<size_t>(ut) * num_heads + head)
                 : (in_c_v
                        ? __ldg(V_carry_sc + static_cast<size_t>(ut - ref_tiles) * num_heads + head)
                        : __ldg(V_new_sc + static_cast<size_t>(ut - prefix_tiles) * num_heads + head));
      const float nvmax = fmaxf(vmax, vst);
      const float inv_nvmax = __frcp_rn(nvmax);
      const float v_res = vmax * inv_nvmax;
      p_scale = 448.0f * (vst * inv_nvmax);
      vmax = nvmax;
      const float e0_eff = e0 * v_res, e1_eff = e1 * v_res;
#pragma unroll
      for (int i = 0; i < 16; ++i) {
        acc[i][0] *= e0_eff; acc[i][1] *= e0_eff;
        acc[i][2] *= e1_eff; acc[i][3] *= e1_eff;
      }
    }

    asm volatile("cp.async.wait_group 0;\n" ::);
    __syncthreads();
    if (t + 1 < num_tiles) issue_k(t + 1);

    if (warp_rows) {
      auto pack2 = [p_scale](float a, float b) -> unsigned int {
        unsigned short h;
        asm("cvt.rn.satfinite.e4m3x2.f32 %0, %2, %1;"
            : "=h"(h)
            : "f"(a * p_scale), "f"(b * p_scale));
        return h;
      };
      const unsigned int c = lane & 3u, base_l = lane & ~3u;
      const unsigned int src0 = base_l + ((c & 1u) << 1), src1 = src0 + 1u;
#pragma unroll
      for (unsigned int kk = 0; kk < KK; ++kk) {
        const unsigned int p_lo0 = pack2(s[4 * kk + 0][0], s[4 * kk + 0][1]);
        const unsigned int p_lo1 = pack2(s[4 * kk + 1][0], s[4 * kk + 1][1]);
        const unsigned int p_hi0 = pack2(s[4 * kk + 2][0], s[4 * kk + 2][1]);
        const unsigned int p_hi1 = pack2(s[4 * kk + 3][0], s[4 * kk + 3][1]);
        const unsigned int q_lo0 = pack2(s[4 * kk + 0][2], s[4 * kk + 0][3]);
        const unsigned int q_lo1 = pack2(s[4 * kk + 1][2], s[4 * kk + 1][3]);
        const unsigned int q_hi0 = pack2(s[4 * kk + 2][2], s[4 * kk + 2][3]);
        const unsigned int q_hi1 = pack2(s[4 * kk + 3][2], s[4 * kk + 3][3]);
        const unsigned int v0a = __shfl_sync(0xffffffffu, p_lo0, src0);
        const unsigned int v0b = __shfl_sync(0xffffffffu, p_lo0, src1);
        const unsigned int v1a = __shfl_sync(0xffffffffu, p_lo1, src0);
        const unsigned int v1b = __shfl_sync(0xffffffffu, p_lo1, src1);
        const unsigned int v2a = __shfl_sync(0xffffffffu, p_hi0, src0);
        const unsigned int v2b = __shfl_sync(0xffffffffu, p_hi0, src1);
        const unsigned int v3a = __shfl_sync(0xffffffffu, p_hi1, src0);
        const unsigned int v3b = __shfl_sync(0xffffffffu, p_hi1, src1);
        const unsigned int w0a = __shfl_sync(0xffffffffu, q_lo0, src0);
        const unsigned int w0b = __shfl_sync(0xffffffffu, q_lo0, src1);
        const unsigned int w1a = __shfl_sync(0xffffffffu, q_lo1, src0);
        const unsigned int w1b = __shfl_sync(0xffffffffu, q_lo1, src1);
        const unsigned int w2a = __shfl_sync(0xffffffffu, q_hi0, src0);
        const unsigned int w2b = __shfl_sync(0xffffffffu, q_hi0, src1);
        const unsigned int w3a = __shfl_sync(0xffffffffu, q_hi1, src0);
        const unsigned int w3b = __shfl_sync(0xffffffffu, q_hi1, src1);
        const unsigned int pa[4] = {
            (c < 2u) ? (v0a | (v0b << 16)) : (v1a | (v1b << 16)),
            (c < 2u) ? (w0a | (w0b << 16)) : (w1a | (w1b << 16)),
            (c < 2u) ? (v2a | (v2b << 16)) : (v3a | (v3b << 16)),
            (c < 2u) ? (w2a | (w2b << 16)) : (w3a | (w3b << 16)),
        };
#pragma unroll
        for (int dp = 0; dp < 8; ++dp) {
          const unsigned int d_row = 16u * dp + 8u * (lane >> 4) + (lane & 7u);
          const unsigned int ch16 = 2u * kk + ((lane >> 3) & 1u);
          unsigned int v0, v1, v2, v3;
          asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n"
                       : "=r"(v0), "=r"(v1), "=r"(v2), "=r"(v3)
                       : "r"(ltx_fa_fp8_atvt(vs, d_row, ch16)));
          ltx_fa_mma_fp8(acc[2 * dp], pa, v0, v1);
          ltx_fa_mma_fp8(acc[2 * dp + 1], pa, v2, v3);
        }
      }
    }
  }
  asm volatile("cp.async.wait_group 0;\n" ::);

  if (!warp_rows) return;
  const float inv0 = (vmax * (1.0f / 448.0f)) / fmaxf(l0, 1e-12f);
  const float inv1 = (vmax * (1.0f / 448.0f)) / fmaxf(l1, 1e-12f);
  const float gb = gate_bias ? b2f(__ldg(gate_bias + head)) : 0.0f;
  const size_t g_st = static_cast<size_t>(gate_stride_in > 0 ? gate_stride_in : num_heads);
  const float g0 = 2.0f * __frcp_rn(1.0f + __expf(-(b2f(gate_logits[static_cast<size_t>(cr0) * g_st + head]) + gb)));
  const float g1 = 2.0f * __frcp_rn(1.0f + __expf(-(b2f(gate_logits[static_cast<size_t>(cr1) * g_st + head]) + gb)));
  const float sc0 = inv0 * g0;
  const float sc1 = inv1 * g1;
  const unsigned int k_pad = ((static_cast<unsigned int>(stride) >> 4) + 3u) & ~3u;
  const size_t dim_half = stride >> 1;
  const unsigned int kb_base = head * (HD >> 4);
#pragma unroll
  for (unsigned int g = 0; g < 8; ++g) {
    ltx_fa_quant16_4lane_store(acc[2 * g][0] * sc0, acc[2 * g][1] * sc0,
                               acc[2 * g + 1][0] * sc0, acc[2 * g + 1][1] * sc0, lane, r0,
                               static_cast<unsigned int>(seq_q), kb_base + g, k_pad, dim_half,
                               q_out, sf_swz);
    ltx_fa_quant16_4lane_store(acc[2 * g][2] * sc1, acc[2 * g][3] * sc1,
                               acc[2 * g + 1][2] * sc1, acc[2 * g + 1][3] * sc1, lane, r1,
                               static_cast<unsigned int>(seq_q), kb_base + g, k_pad, dim_half,
                               q_out, sf_swz);
  }
#else
  (void)Q_fp8; (void)Q_sc; (void)K_new_fp8; (void)K_new_sc; (void)Vt_new_fp8; (void)V_new_sc;
  (void)K_carry_fp8; (void)K_carry_sc; (void)Vt_carry_fp8; (void)V_carry_sc;
  (void)gate_logits; (void)gate_bias; (void)q_out; (void)sf_swz;
  (void)seq_q; (void)seq_kv_new; (void)n_carry; (void)num_heads;
  (void)reg_start; (void)reg_log2_bias; (void)gate_stride_in;
  (void)K_ref_fp8; (void)K_ref_sc; (void)Vt_ref_fp8; (void)V_ref_sc;
  (void)n_ref; (void)ref_log2_bias; (void)ref_q_start; (void)ref_ramp_span;
#endif
}

template <bool FUSED_FP4_GATE>
__global__ void __launch_bounds__(128, 4)
    flash_attn_d64_bf16_kernel(const __nv_bfloat16* __restrict__ Q,
                               const __nv_bfloat16* __restrict__ K_new,
                               const __nv_bfloat16* __restrict__ V_new,
                               const __nv_bfloat16* __restrict__ K_carry,
                               const __nv_bfloat16* __restrict__ V_carry,
                               __nv_bfloat16* __restrict__ O,
                               const __nv_bfloat16* __restrict__ gate_logits,
                               const __nv_bfloat16* __restrict__ gate_bias,
                               uint8_t* __restrict__ q_out, uint8_t* __restrict__ sf_swz,
                               int seq_q, int seq_kv_new, int n_carry, int num_heads,
                               int q_stride_in, int kv_stride_in, int reg_start,
                               float reg_log2_bias, int gate_stride_in) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
  constexpr unsigned int BQ = 64u;
  constexpr unsigned int BC = 64u;
  constexpr unsigned int HD = 64u;
  constexpr unsigned int N_TILES = 8u;
  constexpr float kScaleLog2E = 0.125f * 1.4426950408889634f;  // (1 / sqrt(64)) * log2(e)

  __shared__ __align__(128) __nv_bfloat16 Ks[BC * HD];
  __shared__ __align__(128) __nv_bfloat16 Vs[BC * HD];

  const unsigned int q0 = blockIdx.x * BQ;
  const unsigned int head = blockIdx.y;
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

  const size_t out_stride = static_cast<size_t>(num_heads) * HD;
  const size_t q_stride = static_cast<size_t>(q_stride_in);
  const size_t kv_stride = static_cast<size_t>(kv_stride_in);
  const unsigned int u_carry = (K_carry && n_carry > 0) ? static_cast<unsigned int>(n_carry) : 0u;
  const unsigned int total_kv = u_carry + static_cast<unsigned int>(seq_kv_new);

  unsigned int qf[4][4];
  {
    const unsigned int cr0 = min(r0, static_cast<unsigned int>(seq_q - 1));
    const unsigned int cr1 = min(r1, static_cast<unsigned int>(seq_q - 1));
    const __nv_bfloat16* p0 = Q + static_cast<size_t>(cr0) * q_stride + head * HD;
    const __nv_bfloat16* p1 = Q + static_cast<size_t>(cr1) * q_stride + head * HD;
#pragma unroll
    for (int k = 0; k < 4; ++k) {
      qf[k][0] = *reinterpret_cast<const unsigned int*>(p0 + k * 16 + t2);
      qf[k][1] = *reinterpret_cast<const unsigned int*>(p1 + k * 16 + t2);
      qf[k][2] = *reinterpret_cast<const unsigned int*>(p0 + k * 16 + t2 + 8);
      qf[k][3] = *reinterpret_cast<const unsigned int*>(p1 + k * 16 + t2 + 8);
    }
  }

  const unsigned int ks = static_cast<unsigned int>(__cvta_generic_to_shared(Ks));
  const unsigned int vs = static_cast<unsigned int>(__cvta_generic_to_shared(Vs));

  auto issue = [&](unsigned int dst, const __nv_bfloat16* src_c, const __nv_bfloat16* src_n, int t) {
    const unsigned int chunk = tid & 7u;  // 8 chunks of 8 BF16 = 64 BF16/row
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      const unsigned int row = (tid >> 3) + static_cast<unsigned int>(i) * 16u;
      const unsigned int pos = static_cast<unsigned int>(t) * BC + row;
      const bool ok = pos < total_kv;
      const bool in_c = pos < u_carry;
      const __nv_bfloat16* base_ptr = in_c ? src_c : src_n;
      const size_t st = in_c ? out_stride : kv_stride;
      const unsigned int local_pos = in_c ? pos : (pos - u_carry);
      const size_t off = ok ? (static_cast<size_t>(local_pos) * st + head * HD + chunk * 8u) : 0u;
      ltx_fa_cp16(ltx_fa64_at(dst, row, chunk), base_ptr + off, ok);
    }
    asm volatile("cp.async.commit_group;\n" ::);
  };

  float acc[8][4];
#pragma unroll
  for (int i = 0; i < 8; ++i) acc[i][0] = acc[i][1] = acc[i][2] = acc[i][3] = 0.0f;
  float m0 = -INFINITY, m1 = -INFINITY, l0 = 0.0f, l1 = 0.0f;

  const int num_tiles = static_cast<int>((total_kv + BC - 1u) / BC);
  if (num_tiles > 0) issue(ks, K_carry, K_new, 0);

  for (int t = 0; t < num_tiles; ++t) {
    const unsigned int kt = static_cast<unsigned int>(t) * BC;
    asm volatile("cp.async.wait_group 0;\n" ::);
    __syncthreads();
    issue(vs, V_carry, V_new, t);

    float s[8][4];
    if (warp_rows) {
#pragma unroll
      for (int n = 0; n < 8; ++n) s[n][0] = s[n][1] = s[n][2] = s[n][3] = 0.0f;
#pragma unroll
      for (int k = 0; k < 4; ++k) {
#pragma unroll
        for (int np = 0; np < 4; ++np) {
          const unsigned int key = 8u * (2u * np + (lane >> 4)) + (lane & 7u);
          const unsigned int chunk = 2u * k + ((lane >> 3) & 1u);
          unsigned int b0, b1, b2, b3;
          asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n"
                       : "=r"(b0), "=r"(b1), "=r"(b2), "=r"(b3)
                       : "r"(ltx_fa64_at(ks, key, chunk)));
          ltx_fa_mma(s[2 * np], qf[k], b0, b1);
          ltx_fa_mma(s[2 * np + 1], qf[k], b2, b3);
        }
      }
#pragma unroll
      for (int n = 0; n < 8; ++n) {
#pragma unroll
        for (int j = 0; j < 4; ++j) s[n][j] *= kScaleLog2E;
      }
      if (reg_start > 0 && kt + BC > static_cast<unsigned int>(reg_start)) {
#pragma unroll
        for (unsigned int n = 0; n < N_TILES; ++n) {
#pragma unroll
          for (int j = 0; j < 4; ++j) {
            const unsigned int key = kt + n * 8u + t2 + (j & 1u);
            if (key >= static_cast<unsigned int>(reg_start) && key < total_kv) {
              s[n][j] += reg_log2_bias;
            }
          }
        }
      }
      if (kt + BC > total_kv) {
#pragma unroll
        for (int n = 0; n < 8; ++n) {
#pragma unroll
          for (int j = 0; j < 4; ++j) {
            const unsigned int key = kt + n * 8u + t2 + (j & 1u);
            if (key >= total_kv) s[n][j] = -INFINITY;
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
      const float e0 = ltx_fa_ex2(m0 - u0), e1 = ltx_fa_ex2(m1 - u1);
      m0 = nm0;
      m1 = nm1;
      float ps0 = 0.0f, ps1 = 0.0f;
#pragma unroll
      for (int n = 0; n < 8; ++n) {
        s[n][0] = ltx_fa_ex2(s[n][0] - u0);
        s[n][1] = ltx_fa_ex2(s[n][1] - u0);
        s[n][2] = ltx_fa_ex2(s[n][2] - u1);
        s[n][3] = ltx_fa_ex2(s[n][3] - u1);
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
      for (int i = 0; i < 8; ++i) {
        acc[i][0] *= e0; acc[i][1] *= e0;
        acc[i][2] *= e1; acc[i][3] *= e1;
      }
    }

    asm volatile("cp.async.wait_group 0;\n" ::);
    __syncthreads();
    if (t + 1 < num_tiles) issue(ks, K_carry, K_new, t + 1);

    if (warp_rows) {
#pragma unroll
      for (int kk = 0; kk < 4; ++kk) {
        const unsigned int pa[4] = {
            ltx_fa_pack(s[2 * kk][0], s[2 * kk][1]),
            ltx_fa_pack(s[2 * kk][2], s[2 * kk][3]),
            ltx_fa_pack(s[2 * kk + 1][0], s[2 * kk + 1][1]),
            ltx_fa_pack(s[2 * kk + 1][2], s[2 * kk + 1][3]),
        };
#pragma unroll
        for (int dp = 0; dp < 4; ++dp) {
          const unsigned int i4 = lane >> 3;
          const unsigned int key = 16u * kk + 8u * (i4 & 1u) + (lane & 7u);
          const unsigned int chunk = 2u * dp + (i4 >> 1);
          unsigned int v0, v1, v2, v3;
          asm volatile("ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0,%1,%2,%3}, [%4];\n"
                       : "=r"(v0), "=r"(v1), "=r"(v2), "=r"(v3)
                       : "r"(ltx_fa64_at(vs, key, chunk)));
          ltx_fa_mma(acc[2 * dp], pa, v0, v1);
          ltx_fa_mma(acc[2 * dp + 1], pa, v2, v3);
        }
      }
    }
  }
  asm volatile("cp.async.wait_group 0;\n" ::);

  if (!warp_rows) return;
  const float inv0 = 1.0f / fmaxf(l0, 1e-12f);
  const float inv1 = 1.0f / fmaxf(l1, 1e-12f);
  if constexpr (FUSED_FP4_GATE) {
    const unsigned int cr0 = min(r0, static_cast<unsigned int>(seq_q - 1));
    const unsigned int cr1 = min(r1, static_cast<unsigned int>(seq_q - 1));
    const float gb = gate_bias ? b2f(__ldg(gate_bias + head)) : 0.0f;
    const size_t g_st = static_cast<size_t>(gate_stride_in > 0 ? gate_stride_in : num_heads);
    const float g0 = 2.0f * __frcp_rn(1.0f + __expf(-(b2f(gate_logits[static_cast<size_t>(cr0) * g_st + head]) + gb)));
    const float g1 = 2.0f * __frcp_rn(1.0f + __expf(-(b2f(gate_logits[static_cast<size_t>(cr1) * g_st + head]) + gb)));
    const float sc0 = inv0 * g0;
    const float sc1 = inv1 * g1;
    const unsigned int k_pad = ((static_cast<unsigned int>(out_stride) >> 4) + 3u) & ~3u;
    const size_t dim_half = out_stride >> 1;
    const unsigned int kb_base = head * (HD >> 4);
#pragma unroll
    for (unsigned int g = 0; g < 4; ++g) {
      ltx_fa_quant16_4lane_store(acc[2 * g][0] * sc0, acc[2 * g][1] * sc0,
                                 acc[2 * g + 1][0] * sc0, acc[2 * g + 1][1] * sc0, lane, r0,
                                 static_cast<unsigned int>(seq_q), kb_base + g, k_pad, dim_half,
                                 q_out, sf_swz);
      ltx_fa_quant16_4lane_store(acc[2 * g][2] * sc1, acc[2 * g][3] * sc1,
                                 acc[2 * g + 1][2] * sc1, acc[2 * g + 1][3] * sc1, lane, r1,
                                 static_cast<unsigned int>(seq_q), kb_base + g, k_pad, dim_half,
                                 q_out, sf_swz);
    }
  } else {
#pragma unroll
    for (int d = 0; d < 8; ++d) {
      const unsigned int col = head * HD + d * 8u + t2;
      if (r0 < static_cast<unsigned int>(seq_q)) {
        *reinterpret_cast<__nv_bfloat162*>(O + static_cast<size_t>(r0) * out_stride + col) =
            __floats2bfloat162_rn(acc[d][0] * inv0, acc[d][1] * inv0);
      }
      if (r1 < static_cast<unsigned int>(seq_q)) {
        *reinterpret_cast<__nv_bfloat162*>(O + static_cast<size_t>(r1) * out_stride + col) =
            __floats2bfloat162_rn(acc[d][2] * inv1, acc[d][3] * inv1);
      }
    }
  }
#else
  (void)Q; (void)K_new; (void)V_new; (void)K_carry; (void)V_carry; (void)O;
  (void)gate_logits; (void)gate_bias; (void)q_out; (void)sf_swz;
  (void)seq_q; (void)seq_kv_new; (void)n_carry; (void)num_heads;
  (void)q_stride_in; (void)kv_stride_in; (void)reg_start; (void)reg_log2_bias;
  (void)gate_stride_in;
#endif
}

// ---------------------------------------------------------------------------
// Patchify / Unpatchify / Euler RF / Noise / Pixel conversion kernels
// ---------------------------------------------------------------------------
__global__ void video_patchify_kernel(const __nv_bfloat16* __restrict__ cthw,
                                      __nv_bfloat16* __restrict__ seq, int c_ch, int seq_len) {
  const int tok = blockIdx.x;
  __nv_bfloat16* dst = seq + static_cast<size_t>(tok) * c_ch;
  for (int c = threadIdx.x; c < c_ch; c += blockDim.x) {
    dst[c] = cthw[static_cast<size_t>(c) * seq_len + tok];
  }
}

__global__ void video_unpatchify_f32_kernel(const __nv_bfloat16* __restrict__ seq,
                                            float* __restrict__ cthw, int c_ch, int seq_len) {
  const int tok = blockIdx.x;
  const __nv_bfloat16* src = seq + static_cast<size_t>(tok) * c_ch;
  for (int c = threadIdx.x; c < c_ch; c += blockDim.x) {
    cthw[static_cast<size_t>(c) * seq_len + tok] = b2f(src[c]);
  }
}

// Copy leading `n_clean` rows of K (col offset dim) and V (col offset 2*dim) from strided
// [sv, 3*dim] QKV buffer into contiguous [n_clean, dim] KV cache buffers (128-bit coalesced!).
__global__ void copy_strided_kv_prefix_vec8_kernel(const __nv_bfloat16* __restrict__ qkv_strided,
                                                   __nv_bfloat16* __restrict__ k_dst,
                                                   __nv_bfloat16* __restrict__ v_dst, int dim8) {
  const int c8 = blockIdx.x * blockDim.x + threadIdx.x;
  const int row = blockIdx.y;
  if (c8 >= dim8) return;
  const size_t src_row8 = static_cast<size_t>(row) * (3u * static_cast<size_t>(dim8));
  const size_t dst_off8 = static_cast<size_t>(row) * static_cast<size_t>(dim8) + c8;
  const auto* src8 = reinterpret_cast<const uint4*>(qkv_strided);
  reinterpret_cast<uint4*>(k_dst)[dst_off8] = src8[src_row8 + dim8 + c8];
  reinterpret_cast<uint4*>(v_dst)[dst_off8] = src8[src_row8 + 2u * dim8 + c8];
}

// Audio patchify with temporal slice offset: [C=8, total_t_a, F=16] F32 -> [out_t_a, C*F=128] BF16
__global__ void audio_patchify_slice_kernel(const float* __restrict__ ctf,
                                            __nv_bfloat16* __restrict__ seq, int c_ch,
                                            int total_t_a, int t_offset, int out_t_a, int f_bins) {
  const int t = blockIdx.x;
  const int cf = threadIdx.x;
  const int total_cf = c_ch * f_bins;
  if (t >= out_t_a || cf >= total_cf) return;
  const int src_t = t + t_offset;
  if (src_t < 0 || src_t >= total_t_a) return;
  const int c = cf / f_bins;
  const int f = cf % f_bins;
  seq[static_cast<size_t>(t) * total_cf + cf] =
      f2b(ctf[(static_cast<size_t>(c) * total_t_a + src_t) * f_bins + f]);
}

__device__ __forceinline__ uint64_t splitmix64(uint64_t x) {
  x += 0x9e3779b97f4a7c15ULL;
  x = (x ^ (x >> 30)) * 0xbf58476d1ce4e5b9ULL;
  x = (x ^ (x >> 27)) * 0x94d049bb133111ebULL;
  return x ^ (x >> 31);
}

__global__ void gaussian_noise_kernel(__nv_bfloat16* __restrict__ out, uint64_t seed, int n) {
  const int idx = blockIdx.x * blockDim.x + threadIdx.x;
  if (idx >= n) return;
  const uint64_t h1 = splitmix64(seed ^ (static_cast<uint64_t>(idx) * 0x9e3779b97f4a7c15ULL));
  const uint64_t h2 = splitmix64(h1 ^ 0xd1b54a32d192ed03ULL);
  const float u1 = fmaxf(static_cast<float>((h1 >> 40) & 0xFFFFFFu) * (1.0f / 16777216.0f), 1e-7f);
  const float u2 = static_cast<float>((h2 >> 40) & 0xFFFFFFu) * (1.0f / 16777216.0f);
  out[idx] = f2b(sqrtf(-2.0f * logf(u1)) * cosf(6.28318530718f * u2));
}

// Rectified-Flow Euler step:
//   x0 = sample - vel * sigma
//   sample_next = sample + (sample - x0) / sigma * (sigma_next - sigma)
//               = sample + vel * (sigma_next - sigma)   (for noisy tokens!)
//   clean tokens (tok < n_clean_toks) remain UNCHANGED!
__global__ void euler_rf_step_kernel(__nv_bfloat16* __restrict__ sample,
                                     const __nv_bfloat16* __restrict__ vel, float dt,
                                     int n_clean_toks, int total_toks, int channels) {
  const int idx = blockIdx.x * blockDim.x + threadIdx.x;
  const int total = total_toks * channels;
  if (idx >= total) return;
  const int tok = idx / channels;
  if (tok < n_clean_toks) return;
  const float s = b2f(sample[idx]);
  const float v = b2f(vel[idx]);
  sample[idx] = f2b(fmaf(v, dt, s));
}

__global__ void guide_velocity_kernel(__nv_bfloat16* __restrict__ vel, const __nv_bfloat16* __restrict__ wanted,
                                      float scale, int n) {
  const int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= n) return;
  const float v = b2f(vel[i]);
  vel[i] = f2b(fmaf(b2f(wanted[i]) - v, scale, v));
}

// LTX-2.5 Rectified-Flow Ancestral (SDE) Euler step (`EulerAncestralDiffusionStep`):
//   x0 = sample - sigma * vel
//   downstep_ratio = 1 + (sigma_next / sigma - 1) * eta
//   sigma_down = sigma_next * downstep_ratio
//   x_down = sample + (sigma_down - sigma) * vel
//   renoise_coeff = sqrt(max(0, sigma_next^2 - sigma_down^2 * ((1-sigma_next)/(1-sigma_down))^2))
//   sample_next = ((1-sigma_next)/(1-sigma_down)) * x_down + (s_noise * renoise_coeff) * z
__global__ void euler_ancestral_rf_step_kernel(__nv_bfloat16* __restrict__ sample,
                                               const __nv_bfloat16* __restrict__ vel,
                                               float dt_down, float vp_scale, float noise_scale,
                                               uint64_t noise_seed, int n_clean_toks,
                                               int total_toks, int channels) {
  const int idx = blockIdx.x * blockDim.x + threadIdx.x;
  const int total = total_toks * channels;
  if (idx >= total) return;
  const int tok = idx / channels;
  if (tok < n_clean_toks) return;
  const float s = b2f(sample[idx]);
  const float v = b2f(vel[idx]);
  float x_next = fmaf(v, dt_down, s) * vp_scale;
  if (noise_scale > 0.0f) {
    const uint64_t h1 =
        splitmix64(noise_seed ^ (static_cast<uint64_t>(idx) * 0x9e3779b97f4a7c15ULL));
    const uint64_t h2 = splitmix64(h1 ^ 0xd1b54a32d192ed03ULL);
    const float u1 =
        fmaxf(static_cast<float>((h1 >> 40) & 0xFFFFFFu) * (1.0f / 16777216.0f), 1e-7f);
    const float u2 = static_cast<float>((h2 >> 40) & 0xFFFFFFu) * (1.0f / 16777216.0f);
    const float z = sqrtf(-2.0f * logf(u1)) * cosf(6.28318530718f * u2);
    x_next = fmaf(noise_scale, z, x_next);
  }
  sample[idx] = f2b(x_next);
}

// Add 1D BF16 vector [dim] to each of `n_rows` contiguous rows (e.g. LTX-2.5 keyframes_abs_pos_embedding).
__global__ void add_row_bias_bf16_kernel(__nv_bfloat16* __restrict__ seq,
                                         const __nv_bfloat16* __restrict__ bias,
                                         int n_rows, int dim) {
  const int idx = blockIdx.x * blockDim.x + threadIdx.x;
  const int total = n_rows * dim;
  if (idx >= total) return;
  const int col = idx % dim;
  seq[idx] = f2b(b2f(seq[idx]) + b2f(bias[col]));
}

__global__ void f32_to_bf16_kernel(const float* __restrict__ src, __nv_bfloat16* __restrict__ dst,
                                   int n) {
  const int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i < n) dst[i] = f2b(src[i]);
}

__global__ void bf16_to_f32_kernel(const __nv_bfloat16* __restrict__ src, float* __restrict__ dst,
                                   int n) {
  const int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i < n) dst[i] = b2f(src[i]);
}

__global__ void f32_cthw_to_rgb_u8_kernel(const float* __restrict__ src_cthw,
                                          uint8_t* __restrict__ dst_thwc, int frames, int hw_len) {
  const int idx = blockIdx.x * blockDim.x + threadIdx.x;
  const int total = frames * hw_len;
  if (idx >= total) return;
  const int f = idx / hw_len;
  const int hw = idx % hw_len;
  const size_t plane = static_cast<size_t>(frames) * hw_len;
  const size_t pos = static_cast<size_t>(f) * hw_len + hw;
  for (int ch = 0; ch < 3; ++ch) {
    const float v = src_cthw[ch * plane + pos];
    const float u = fminf(fmaxf((v + 1.0f) * 127.5f, 0.0f), 255.0f);
    dst_thwc[static_cast<size_t>(idx) * 3 + ch] = static_cast<uint8_t>(u + 0.5f);
  }
}

__global__ void rgb_u8_thwc_to_f32_cthw_kernel(const uint8_t* __restrict__ src_thwc,
                                               float* __restrict__ dst_cthw, int frames,
                                               int hw_len) {
  const int idx = blockIdx.x * blockDim.x + threadIdx.x;
  const int total = frames * hw_len;
  if (idx >= total) return;
  const int f = idx / hw_len;
  const int hw = idx % hw_len;
  const size_t plane = static_cast<size_t>(frames) * hw_len;
  const size_t pos = static_cast<size_t>(f) * hw_len + hw;
  const size_t sb = static_cast<size_t>(idx) * 3;
  dst_cthw[pos] = static_cast<float>(src_thwc[sb + 0]) / 127.5f - 1.0f;
  dst_cthw[plane + pos] = static_cast<float>(src_thwc[sb + 1]) / 127.5f - 1.0f;
  dst_cthw[2 * plane + pos] = static_cast<float>(src_thwc[sb + 2]) / 127.5f - 1.0f;
}

__global__ void extract_frame_f32_cthw_kernel(const float* __restrict__ src_cthw,
                                              float* __restrict__ dst_c1hw, int frames,
                                              int frame_idx, int hw_len) {
  const int idx = blockIdx.x * blockDim.x + threadIdx.x;
  const int total = 3 * hw_len;
  if (idx >= total) return;
  const int ch = idx / hw_len;
  const int hw = idx % hw_len;
  const float v = src_cthw[(static_cast<size_t>(ch) * frames + frame_idx) * hw_len + hw];
  // Clamp to valid [-1, 1] range matching decoded RGB frame!
  dst_c1hw[idx] = fminf(fmaxf(v, -1.0f), 1.0f);
}

// 1 block (256 threads) per latent channel: computes exact FP32 mean & std across n_tokens.
__global__ void compute_latent_channel_stats_kernel(const __nv_bfloat16* __restrict__ seq,
                                                    float* __restrict__ mu_out,
                                                    float* __restrict__ std_out, int n_tokens,
                                                    int channels) {
  const int c = blockIdx.x;
  if (c >= channels || n_tokens <= 0) return;
  const int tid = threadIdx.x;
  float s1 = 0.0f;
  float s2 = 0.0f;
  for (int t = tid; t < n_tokens; t += blockDim.x) {
    const float v = b2f(seq[static_cast<size_t>(t) * channels + c]);
    s1 += v;
    s2 += v * v;
  }
  __shared__ float sm1[8];
  __shared__ float sm2[8];
  s1 = warp_sum(s1);
  s2 = warp_sum(s2);
  if ((tid & 31) == 0) {
    sm1[tid >> 5] = s1;
    sm2[tid >> 5] = s2;
  }
  __syncthreads();
  if (tid < 32) {
    float t1 = (tid < 8) ? sm1[tid] : 0.0f;
    float t2 = (tid < 8) ? sm2[tid] : 0.0f;
    t1 = warp_sum(t1);
    t2 = warp_sum(t2);
    if (tid == 0) {
      const float inv = 1.0f / static_cast<float>(n_tokens);
      const float mu = t1 * inv;
      const float var = fmaxf(t2 * inv - mu * mu, 1e-8f);
      mu_out[c] = mu;
      std_out[c] = sqrtf(var);
    }
  }
}

// 1 block (256 threads) per (channel, carry_frame): Huber-clamped soft AdaIN anchor in-place.
__global__ void anchor_carry_latent_kernel(__nv_bfloat16* __restrict__ carry,
                                           const float* __restrict__ anchor_mu,
                                           const float* __restrict__ anchor_std, int hw_lat,
                                           int channels, float mean_alpha, float std_alpha,
                                           float min_gain, float max_gain,
                                           float max_mu_shift_sigma) {
  const int c = blockIdx.x;
  const int f = blockIdx.y;
  if (c >= channels || hw_lat <= 0) return;
  const int tid = threadIdx.x;
  __nv_bfloat16* frame_ptr = carry + static_cast<size_t>(f) * hw_lat * channels;

  float s1 = 0.0f;
  float s2 = 0.0f;
  for (int p = tid; p < hw_lat; p += blockDim.x) {
    const float v = b2f(frame_ptr[static_cast<size_t>(p) * channels + c]);
    s1 += v;
    s2 += v * v;
  }
  __shared__ float sm1[8];
  __shared__ float sm2[8];
  __shared__ float s_mu_cur;
  __shared__ float s_gain;
  __shared__ float s_mu_tgt;
  s1 = warp_sum(s1);
  s2 = warp_sum(s2);
  if ((tid & 31) == 0) {
    sm1[tid >> 5] = s1;
    sm2[tid >> 5] = s2;
  }
  __syncthreads();
  if (tid < 32) {
    float t1 = (tid < 8) ? sm1[tid] : 0.0f;
    float t2 = (tid < 8) ? sm2[tid] : 0.0f;
    t1 = warp_sum(t1);
    t2 = warp_sum(t2);
    if (tid == 0) {
      const float inv = 1.0f / static_cast<float>(hw_lat);
      const float mu_cur = t1 * inv;
      const float std_cur = sqrtf(fmaxf(t2 * inv - mu_cur * mu_cur, 1e-8f));
      const float a_std = anchor_std[c];
      const float raw_dmu = mean_alpha * (anchor_mu[c] - mu_cur);
      const float max_dmu = max_mu_shift_sigma * fmaxf(a_std, 0.25f);
      const float dmu = fminf(fmaxf(raw_dmu, -max_dmu), max_dmu);
      const float mu_tgt = mu_cur + dmu;
      const float std_tgt = (1.0f - std_alpha) * std_cur + std_alpha * a_std;
      const float raw_gain = (std_cur > 1e-4f) ? (std_tgt / std_cur) : 1.0f;
      s_mu_cur = mu_cur;
      s_gain = fminf(fmaxf(raw_gain, min_gain), max_gain);
      s_mu_tgt = mu_tgt;
    }
  }
  __syncthreads();
  const float mu_cur = s_mu_cur;
  const float gain = s_gain;
  const float mu_tgt = s_mu_tgt;
  for (int p = tid; p < hw_lat; p += blockDim.x) {
    const size_t idx = static_cast<size_t>(p) * channels + c;
    const float v = b2f(frame_ptr[idx]);
    frame_ptr[idx] = f2b(fmaf(v - mu_cur, gain, mu_tgt));
  }
}

}  // namespace

// ---------------------------------------------------------------------------
// Public C++ Launch Wrappers
// ---------------------------------------------------------------------------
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
  return cublasGemmEx(g_cublas, CUBLAS_OP_T, CUBLAS_OP_N, n, m, k, &alpha, weight_bf16, CUDA_R_16BF,
                      k, act_bf16, CUDA_R_16BF, k, &beta, out_bf16, CUDA_R_16BF, n,
                      CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP) == CUBLAS_STATUS_SUCCESS;
}

bool nvfp4_cublaslt_available() { return ltx_lt_ctx().ensure_init(); }

std::size_t nvfp4_swizzled_sf_bytes(int rows, int k) {
  const std::size_t r_pad = static_cast<std::size_t>((rows + 127) & ~127);
  const std::size_t k_pad = static_cast<std::size_t>(((k >> 4) + 3) & ~3);
  return ltx_align256(r_pad * k_pad);
}

void launch_swizzle_sf_nvfp4(const std::uint8_t* src_nk_fp8, std::uint8_t* dst_swz, int n, int k,
                             cudaStream_t stream) {
  const unsigned int r_pad = static_cast<unsigned int>((n + 127) & ~127);
  const unsigned int k_blks = static_cast<unsigned int>(k >> 4);
  const unsigned int k_pad = (k_blks + 3u) & ~3u;
  const std::size_t total = static_cast<std::size_t>(r_pad) * k_pad;
  const unsigned int grid = static_cast<unsigned int>((total + 255ull) / 256ull);
  ltx_swizzle_sf_kernel<<<grid, 256, 0, stream>>>(src_nk_fp8, dst_swz, static_cast<unsigned int>(n),
                                                  k_blks);
}

void launch_quant_fp4_swizzled_bf16(const void* act_bf16, std::uint8_t* q_out,
                                    std::uint8_t* sf_swz_out, int m, int k, cudaStream_t stream) {
  const unsigned int m_pad = static_cast<unsigned int>((m + 127) & ~127);
  const unsigned int k_pad = static_cast<unsigned int>(((k >> 4) + 3) & ~3);
  const std::size_t total = static_cast<std::size_t>(m_pad) * k_pad;
  const unsigned int grid = static_cast<unsigned int>((total + 255ull) / 256ull);
  ltx_quant_fp4_swizzled_kernel<<<grid, 256, 0, stream>>>(
      static_cast<const __nv_bfloat16*>(act_bf16), q_out, sf_swz_out, 1.0f,
      static_cast<unsigned int>(m), static_cast<unsigned int>(k));
}

void launch_quant_fp8_swizzled_bf16(const void* x_bf16, std::uint8_t* q_out, std::uint8_t* sf_swz_out,
                                    int rows, int k, cudaStream_t stream) {
  const std::size_t total = static_cast<std::size_t>(rows) * (static_cast<std::size_t>(k) >> 3);
  ltx_quant_fp8_swizzled_kernel<<<static_cast<unsigned int>((total + 255ull) / 256ull), 256, 0,
                                  stream>>>(static_cast<const __nv_bfloat16*>(x_bf16), q_out,
                                            sf_swz_out, static_cast<unsigned int>(rows),
                                            static_cast<unsigned int>(k));
}

void launch_quant_fp4_weight_2level_bf16(const void* w_bf16, std::uint8_t* q_out,
                                         std::uint8_t* sf_swz_out, float inv_scale2, int n, int k,
                                         cudaStream_t stream) {
  const unsigned int n_pad = static_cast<unsigned int>((n + 127) & ~127);
  const unsigned int k_pad = static_cast<unsigned int>(((k >> 4) + 3) & ~3);
  const std::size_t total = static_cast<std::size_t>(n_pad) * k_pad;
  const unsigned int grid = static_cast<unsigned int>((total + 255ull) / 256ull);
  ltx_quant_fp4_swizzled_kernel<<<grid, 256, 0, stream>>>(
      static_cast<const __nv_bfloat16*>(w_bf16), q_out, sf_swz_out, inv_scale2,
      static_cast<unsigned int>(n), static_cast<unsigned int>(k));
}

void nvfp4_cublaslt_prewarm(const int (*shapes_mnkb)[4], std::size_t n_shapes, cudaStream_t stream) {
  auto& ctx = ltx_lt_ctx();
  if (!ctx.ensure_init() || !shapes_mnkb || n_shapes == 0) return;

  // Fast-path skip: check persistent process-wide algo cache BEFORE allocating any CUDA workspace!
  // On dormant LTX-2.5 swap-ins #2+, all shapes are already cached -> 0 cudaMalloc/cudaFree/Sync (~0.01 ms)!
  std::vector<std::size_t> uncached_idx;
  uncached_idx.reserve(n_shapes);
  {
    std::lock_guard<std::mutex> lk(ctx.mu);
    for (std::size_t i = 0; i < n_shapes; ++i) {
      const int m_i = shapes_mnkb[i][0];
      const int n_i = shapes_mnkb[i][1];
      const int k_i = shapes_mnkb[i][2];
      const int ep_i = shapes_mnkb[i][3];
      if (m_i <= 0 || n_i <= 0 || k_i <= 0 || (n_i % 16) != 0 || (k_i % 32) != 0) continue;
      const LtxAlgoKey key{static_cast<std::uint32_t>(m_i), static_cast<std::uint32_t>(n_i),
                           static_cast<std::uint32_t>(k_i), static_cast<std::uint8_t>(ep_i)};
      bool found = false;
      for (const auto& entry : ctx.cache) {
        if (entry.first == key) {
          found = true;
          break;
        }
      }
      if (!found) uncached_idx.push_back(i);
    }
  }
  if (uncached_idx.empty()) return;

  int max_m = 0, max_n = 0, max_k = 0;
  for (std::size_t i : uncached_idx) {
    max_m = std::max(max_m, shapes_mnkb[i][0]);
    max_n = std::max(max_n, shapes_mnkb[i][1]);
    max_k = std::max(max_k, shapes_mnkb[i][2]);
  }
  if (max_m <= 0 || max_n <= 0 || max_k <= 0) return;
  // A byte for each value, as MXFP8 needs: NVFP4 needs half of it.
  const std::size_t act_b = ltx_align256(static_cast<std::size_t>(max_m) * max_k);
  const std::size_t asf_b = nvfp4_swizzled_sf_bytes(max_m, max_k);
  const std::size_t w_b = ltx_align256(static_cast<std::size_t>(max_n) * max_k);
  const std::size_t wsf_b = nvfp4_swizzled_sf_bytes(max_n, max_k);
  const std::size_t out_b = ltx_align256(static_cast<std::size_t>(max_m) * max_n * 2);
  const std::size_t out_fp4_b = ltx_align256(static_cast<std::size_t>(max_m) * (max_n >> 1));
  const std::size_t dsf_b = nvfp4_swizzled_sf_bytes(max_m, max_n);
  const std::size_t bias_b = ltx_align256(static_cast<std::size_t>(max_n) * 2);
  const std::size_t total = act_b + asf_b + w_b + wsf_b + out_b + out_fp4_b + dsf_b + bias_b;
  std::uint8_t* buf = nullptr;
  if (cudaMalloc(&buf, total) != cudaSuccess) return;
  (void)cudaMemsetAsync(buf, 0, total, stream);
  const void* act = buf;
  const void* asf = buf + act_b;
  const void* w = buf + act_b + asf_b;
  const void* wsf = buf + act_b + asf_b + w_b;
  void* out = buf + act_b + asf_b + w_b + wsf_b;
  void* out_fp4 = buf + act_b + asf_b + w_b + wsf_b + out_b;
  void* dsf = buf + act_b + asf_b + w_b + wsf_b + out_b + out_fp4_b;
  const void* bias = buf + act_b + asf_b + w_b + wsf_b + out_b + out_fp4_b + dsf_b;
  int tuned = 0;
  for (std::size_t i : uncached_idx) {
    const std::uint32_t m = static_cast<std::uint32_t>(shapes_mnkb[i][0]);
    const std::uint32_t n = static_cast<std::uint32_t>(shapes_mnkb[i][1]);
    const std::uint32_t k = static_cast<std::uint32_t>(shapes_mnkb[i][2]);
    const int key_ep = shapes_mnkb[i][3];
    const int ep = key_ep & ~kLtxMxfp8Key;
    LtxNvfp4Problem p;
    cublasLtMatmulAlgo_t algo{};
    void* d_dst = (ep == 2) ? out_fp4 : out;
    if (p.init(m, n, k, wsf, asf, ep != 0 ? bias : nullptr, ep, ep == 2 ? dsf : nullptr,
               ep == 2 ? ctx.d_one : nullptr, key_ep != ep) &&
        ltx_select_best_algo(ctx, p, LtxAlgoKey{m, n, k, static_cast<std::uint8_t>(key_ep)}, 1.0f, w,
                             act, out, d_dst, stream, algo)) {
      ++tuned;
    }
  }
  (void)cudaStreamSynchronize(stream);
  cudaFree(buf);
  if (n_shapes > 1) {
    std::fprintf(stderr, "[glitter-ltx23] cuBLASLt NVFP4 pre-warmed (%d shapes)\n", tuned);
  }
}

static bool cublaslt_gemm_prequant_tn(const std::uint8_t* act_fp4, const std::uint8_t* act_sf,
                                      const std::uint8_t* weight_packed,
                                      const std::uint8_t* weight_sfb_swizzled, float scale2,
                                      const void* bias_bf16_opt, void* out_bf16, int m, int n,
                                      int k, bool mxfp8, cudaStream_t stream) {
  auto& ctx = ltx_lt_ctx();
  if (!ctx.ensure_init() || m <= 0 || n <= 0 || k <= 0 || (n % 16) != 0 || (k % 32) != 0) {
    return false;
  }
  const auto mu = static_cast<std::uint32_t>(m);
  const auto nu = static_cast<std::uint32_t>(n);
  const auto ku = static_cast<std::uint32_t>(k);
  const std::uint8_t ep = (bias_bf16_opt != nullptr) ? 1u : 0u;
  const auto key_ep = static_cast<std::uint8_t>(mxfp8 ? ep | kLtxMxfp8Key : ep);
  LtxNvfp4Problem p;
  if (!p.init(mu, nu, ku, weight_sfb_swizzled, act_sf, bias_bf16_opt, ep, nullptr, nullptr, mxfp8))
    return false;
  cublasLtMatmulAlgo_t algo{};
  if (!ltx_select_best_algo(ctx, p, LtxAlgoKey{mu, nu, ku, key_ep}, scale2, weight_packed, act_fp4,
                            out_bf16, out_bf16, stream, algo)) {
    return false;
  }
  if (ltx_run_matmul(ctx, p, algo, scale2, weight_packed, act_fp4, out_bf16, out_bf16, stream) ==
      CUBLAS_STATUS_SUCCESS) {
    return true;
  }
  cublasLtMatmulHeuristicResult_t cands[kLtxMaxHeuristicAlgos]{};
  if (ltx_get_heuristics(ctx, p, cands) > 0 &&
      ltx_run_matmul(ctx, p, cands[0].algo, scale2, weight_packed, act_fp4, out_bf16, out_bf16,
                     stream) == CUBLAS_STATUS_SUCCESS) {
    return true;
  }
  return false;
}

bool nvfp4_cublaslt_gemm_prequant_bias_tn(const std::uint8_t* act_fp4, const std::uint8_t* act_sf,
                                          const std::uint8_t* weight_packed,
                                          const std::uint8_t* weight_sfb_swizzled, float scale2,
                                          const void* bias_bf16_opt, void* out_bf16, int m, int n,
                                          int k, cudaStream_t stream) {
  return cublaslt_gemm_prequant_tn(act_fp4, act_sf, weight_packed, weight_sfb_swizzled, scale2,
                                   bias_bf16_opt, out_bf16, m, n, k, /*mxfp8=*/false, stream);
}

bool mxfp8_cublaslt_gemm_tn(const void* act_bf16, std::uint8_t* act_fp8_ws, std::uint8_t* act_sf_ws,
                            const std::uint8_t* weight_fp8, const std::uint8_t* weight_sf_swizzled,
                            void* out_bf16, int m, int n, int k, cudaStream_t stream) {
  if (!act_bf16 || !act_fp8_ws || !act_sf_ws || m <= 0 || k <= 0 || (k % 32) != 0) return false;
  launch_quant_fp8_swizzled_bf16(act_bf16, act_fp8_ws, act_sf_ws, m, k, stream);
  return cublaslt_gemm_prequant_tn(act_fp8_ws, act_sf_ws, weight_fp8, weight_sf_swizzled, 1.0f,
                                   nullptr, out_bf16, m, n, k, /*mxfp8=*/true, stream);
}

float mxfp8_gemm_error() {
  constexpr int m = 200, n = 256, k = 512;
  constexpr int cols = k / 32;
  const std::size_t sf_bytes = nvfp4_swizzled_sf_bytes(n, k / 2);
  std::vector<std::uint16_t> host(static_cast<std::size_t>(m + n) * k);
  std::uint32_t seed = 1;
  for (std::size_t i = 0; i < host.size(); ++i) {
    seed = seed * 1664525u + 1013904223u;
    const float v = (static_cast<float>(seed >> 8) / 8388608.0f - 1.0f) * ldexpf(1.0f, (i / 32) % 9);
    std::uint32_t bits;
    std::memcpy(&bits, &v, sizeof(bits));
    host[i] = static_cast<std::uint16_t>(bits >> 16);
  }
  // act, weight, its bytes, its scales twice, act bytes, act scales, two results
  const std::size_t sizes[] = {static_cast<std::size_t>(m) * k * 2, static_cast<std::size_t>(n) * k * 2,
                               static_cast<std::size_t>(n) * k, sf_bytes, static_cast<std::size_t>(n) * cols,
                               sf_bytes, static_cast<std::size_t>(m) * k, sf_bytes,
                               static_cast<std::size_t>(m) * n * 2, static_cast<std::size_t>(m) * n * 2};
  std::uint8_t* p[10];
  std::size_t total = 0;
  for (const std::size_t s : sizes) total += ltx_align256(s);
  std::uint8_t* buf = nullptr;
  if (cudaMalloc(&buf, total) != cudaSuccess) return -1.0f;
  std::size_t at = 0;
  for (int i = 0; i < 10; ++i) {
    p[i] = buf + at;
    at += ltx_align256(sizes[i]);
  }
  float err = -1.0f;
  (void)cudaMemcpy(p[0], host.data(), sizes[0], cudaMemcpyHostToDevice);
  (void)cudaMemcpy(p[1], host.data() + static_cast<std::size_t>(m) * k, sizes[1], cudaMemcpyHostToDevice);
  launch_quant_fp8_swizzled_bf16(p[1], p[2], p[3], n, k, nullptr);
  // As a pack holds them, row by row, and as the loader places them.
  std::vector<std::uint8_t> placed(sf_bytes), rows(static_cast<std::size_t>(n) * cols);
  (void)cudaMemcpy(placed.data(), p[3], sf_bytes, cudaMemcpyDeviceToHost);
  for (int r = 0; r < n; ++r) {
    for (int c = 0; c < cols; ++c) rows[static_cast<std::size_t>(r) * cols + c] = placed[mx_sf_offset(r, c, cols)];
  }
  (void)cudaMemcpy(p[4], rows.data(), rows.size(), cudaMemcpyHostToDevice);
  launch_swizzle_sf_nvfp4(p[4], p[5], n, k / 2, nullptr);
  if (gemm_bf16_tn(p[0], p[1], p[8], m, n, k, nullptr) &&
      mxfp8_cublaslt_gemm_tn(p[0], p[6], p[7], p[2], p[5], p[9], m, n, k, nullptr) &&
      cudaDeviceSynchronize() == cudaSuccess) {
    std::vector<std::uint16_t> want(static_cast<std::size_t>(m) * n), got(want.size());
    (void)cudaMemcpy(want.data(), p[8], sizes[8], cudaMemcpyDeviceToHost);
    (void)cudaMemcpy(got.data(), p[9], sizes[9], cudaMemcpyDeviceToHost);
    const auto f = [](std::uint16_t h) {
      const std::uint32_t bits = static_cast<std::uint32_t>(h) << 16;
      float v;
      std::memcpy(&v, &bits, sizeof(v));
      return v;
    };
    double off = 0.0, all = 0.0;
    for (std::size_t i = 0; i < want.size(); ++i) {
      const double w = f(want[i]), d = f(got[i]) - w;
      off += d * d;
      all += w * w;
    }
    err = static_cast<float>(std::sqrt(off / all));
  }
  cudaFree(buf);
  return err;
}

bool nvfp4_cublaslt_gemm_prequant_gelu_bias_fp4out_tn(
    const std::uint8_t* act_fp4, const std::uint8_t* act_sf, const std::uint8_t* weight_packed,
    const std::uint8_t* weight_sfb_swizzled, float scale2, const void* bias_bf16,
    void* c_dummy_bf16, std::uint8_t* out_fp4, std::uint8_t* out_sf, int m, int n, int k,
    cudaStream_t stream) {
  auto& ctx = ltx_lt_ctx();
  if (!ctx.ensure_init() || !bias_bf16 || !c_dummy_bf16 || !out_fp4 || !out_sf || m <= 0 ||
      n <= 0 || k <= 0 || (n % 16) != 0 || (k % 32) != 0) {
    return false;
  }
  const auto mu = static_cast<std::uint32_t>(m);
  const auto nu = static_cast<std::uint32_t>(n);
  const auto ku = static_cast<std::uint32_t>(k);
  LtxNvfp4Problem p;
  if (!p.init(mu, nu, ku, weight_sfb_swizzled, act_sf, bias_bf16, /*epilogue_kind=*/2, out_sf,
              ctx.d_one)) {
    return false;
  }
  cublasLtMatmulAlgo_t algo{};
  if (!ltx_select_best_algo(ctx, p, LtxAlgoKey{mu, nu, ku, 2u}, scale2, weight_packed, act_fp4,
                            c_dummy_bf16, out_fp4, stream, algo)) {
    return false;
  }
  if (ltx_run_matmul(ctx, p, algo, scale2, weight_packed, act_fp4, c_dummy_bf16, out_fp4, stream) ==
      CUBLAS_STATUS_SUCCESS) {
    return true;
  }
  cublasLtMatmulHeuristicResult_t cands[kLtxMaxHeuristicAlgos]{};
  if (ltx_get_heuristics(ctx, p, cands) > 0 &&
      ltx_run_matmul(ctx, p, cands[0].algo, scale2, weight_packed, act_fp4, c_dummy_bf16, out_fp4,
                     stream) == CUBLAS_STATUS_SUCCESS) {
    return true;
  }
  return false;
}

bool nvfp4_cublaslt_gemm_prequant_tn(const std::uint8_t* act_fp4, const std::uint8_t* act_sf,
                                     const std::uint8_t* weight_packed,
                                     const std::uint8_t* weight_sfb_swizzled, float scale2,
                                     void* out_bf16, int m, int n, int k, cudaStream_t stream) {
  return nvfp4_cublaslt_gemm_prequant_bias_tn(act_fp4, act_sf, weight_packed, weight_sfb_swizzled,
                                              scale2, nullptr, out_bf16, m, n, k, stream);
}

bool nvfp4_cublaslt_gemm_tn(const void* act_bf16, const std::uint8_t* weight_packed,
                            const std::uint8_t* weight_sfb_swizzled, float scale2, void* out_bf16,
                            int m, int n, int k, void* workspace, std::size_t workspace_bytes,
                            cudaStream_t stream) {
  if (!workspace || m <= 0 || n <= 0 || k <= 0 || (k & 15) != 0) return false;
  const std::size_t a_bytes = ltx_align256(static_cast<std::size_t>(m) * (k >> 1));
  const std::size_t sfa_bytes = nvfp4_swizzled_sf_bytes(m, k);
  if (a_bytes + sfa_bytes > workspace_bytes) return false;
  auto* act_fp4 = static_cast<std::uint8_t*>(workspace);
  auto* act_sf = act_fp4 + a_bytes;
  launch_quant_fp4_swizzled_bf16(act_bf16, act_fp4, act_sf, m, k, stream);
  return nvfp4_cublaslt_gemm_prequant_tn(act_fp4, act_sf, weight_packed, weight_sfb_swizzled,
                                         scale2, out_bf16, m, n, k, stream);
}

void launch_rmsnorm_adaln_dual_bf16_fp4(
    const void* x_bf16, const void* block_sst, const void* t_mod, void* norm_bf16_opt,
    std::uint8_t* q_out, std::uint8_t* sf_swz_out, int rows, int dim, int n_clean, int k_ts,
    int num_slots, int shift_slot, int scale_slot, float eps, cudaStream_t stream) {
  const int m_pad = (q_out && sf_swz_out) ? ((rows + 127) & ~127) : rows;
  const int groups = dim >> 4;
  const int threads = (groups + 31) & ~31;
  rmsnorm_adaln_dual_bf16_fp4_kernel<<<m_pad, threads, 0, stream>>>(
      static_cast<const __nv_bfloat16*>(x_bf16), static_cast<const __nv_bfloat16*>(block_sst),
      static_cast<const __nv_bfloat16*>(t_mod), static_cast<__nv_bfloat16*>(norm_bf16_opt), q_out,
      sf_swz_out, rows, dim, n_clean, k_ts, num_slots, shift_slot, scale_slot, eps);
}

void launch_rmsnorm_adaln_fp4_gate(
    const void* x_bf16, const void* block_sst, const void* t_mod, const void* gate_w_bf16,
    void* gate_logits_out, std::uint8_t* q_out, std::uint8_t* sf_swz_out, int rows, int dim,
    int num_heads, int n_clean, int k_ts, int num_slots, int shift_slot, int scale_slot, float eps,
    cudaStream_t stream) {
  (void)num_heads;
  const int m_pad = (rows + 127) & ~127;
  const int blocks = m_pad >> 3;
  rmsnorm_adaln_fp4_gate_kernel<<<blocks, 256, 0, stream>>>(
      static_cast<const __nv_bfloat16*>(x_bf16), static_cast<const __nv_bfloat16*>(block_sst),
      static_cast<const __nv_bfloat16*>(t_mod), static_cast<const __nv_bfloat16*>(gate_w_bf16),
      static_cast<__nv_bfloat16*>(gate_logits_out), q_out, sf_swz_out, rows, dim, n_clean, k_ts,
      num_slots, shift_slot, scale_slot, eps);
}

void launch_resid_gate_rmsnorm_adaln_fp4(
    const void* gemm_out, const void* bias, const void* resid_sst, const void* resid_t_mod,
    void* vx_inout, int resid_mode, int resid_num_slots, int resid_gate_slot,
    const void* next_sst, const void* next_t_mod, int next_num_slots, int next_shift_slot,
    int next_scale_slot, void* norm_bf16_opt, std::uint8_t* q_out, std::uint8_t* sf_swz_out,
    int rows, int dim, int n_clean, int k_ts, float eps, cudaStream_t stream,
    std::uint8_t* q_aux_opt, std::uint8_t* sf_aux_opt, int aux_shift_slot, int aux_scale_slot) {
  const int m_pad = (rows + 127) & ~127;
  const int groups = dim >> 4;
  const int threads = (groups + 31) & ~31;
  if (q_aux_opt != nullptr && sf_aux_opt != nullptr) {
    resid_gate_rmsnorm_adaln_fp4_kernel<true><<<m_pad, threads, 0, stream>>>(
        static_cast<const __nv_bfloat16*>(gemm_out), static_cast<const __nv_bfloat16*>(bias),
        static_cast<const __nv_bfloat16*>(resid_sst), static_cast<const __nv_bfloat16*>(resid_t_mod),
        static_cast<__nv_bfloat16*>(vx_inout), resid_mode, resid_num_slots, resid_gate_slot,
        static_cast<const __nv_bfloat16*>(next_sst), static_cast<const __nv_bfloat16*>(next_t_mod),
        next_num_slots, next_shift_slot, next_scale_slot,
        static_cast<__nv_bfloat16*>(norm_bf16_opt), q_out, sf_swz_out, q_aux_opt, sf_aux_opt,
        aux_shift_slot, aux_scale_slot, rows, dim, n_clean, k_ts, eps);
  } else {
    resid_gate_rmsnorm_adaln_fp4_kernel<false><<<m_pad, threads, 0, stream>>>(
        static_cast<const __nv_bfloat16*>(gemm_out), static_cast<const __nv_bfloat16*>(bias),
        static_cast<const __nv_bfloat16*>(resid_sst), static_cast<const __nv_bfloat16*>(resid_t_mod),
        static_cast<__nv_bfloat16*>(vx_inout), resid_mode, resid_num_slots, resid_gate_slot,
        static_cast<const __nv_bfloat16*>(next_sst), static_cast<const __nv_bfloat16*>(next_t_mod),
        next_num_slots, next_shift_slot, next_scale_slot,
        static_cast<__nv_bfloat16*>(norm_bf16_opt), q_out, sf_swz_out, nullptr, nullptr, 0, 0,
        rows, dim, n_clean, k_ts, eps);
  }
}

void launch_resid_gate_rmsnorm_adaln_fp4_gate(
    const void* gemm_out, const void* bias, const void* resid_sst, const void* resid_t_mod,
    void* vx_inout, int resid_mode, int resid_num_slots, int resid_gate_slot,
    const void* next_sst, const void* next_t_mod, int next_num_slots, int next_shift_slot,
    int next_scale_slot, const void* gate_w_bf16, void* gate_logits_out, std::uint8_t* q_out,
    std::uint8_t* sf_swz_out, int rows, int dim, int num_heads, int n_clean, int k_ts, float eps,
    cudaStream_t stream, std::uint8_t* q_aux_opt, std::uint8_t* sf_aux_opt, int aux_shift_slot,
    int aux_scale_slot) {
  (void)num_heads;
  const int m_pad = (rows + 127) & ~127;
  const int blocks = m_pad >> 3;
  if (q_aux_opt != nullptr && sf_aux_opt != nullptr) {
    resid_gate_rmsnorm_adaln_fp4_gate_kernel<true><<<blocks, 256, 0, stream>>>(
        static_cast<const __nv_bfloat16*>(gemm_out), static_cast<const __nv_bfloat16*>(bias),
        static_cast<const __nv_bfloat16*>(resid_sst), static_cast<const __nv_bfloat16*>(resid_t_mod),
        static_cast<__nv_bfloat16*>(vx_inout), resid_mode, resid_num_slots, resid_gate_slot,
        static_cast<const __nv_bfloat16*>(next_sst), static_cast<const __nv_bfloat16*>(next_t_mod),
        next_num_slots, next_shift_slot, next_scale_slot,
        static_cast<const __nv_bfloat16*>(gate_w_bf16),
        static_cast<__nv_bfloat16*>(gate_logits_out), q_out, sf_swz_out, q_aux_opt, sf_aux_opt,
        aux_shift_slot, aux_scale_slot, rows, dim, n_clean, k_ts, eps);
  } else {
    resid_gate_rmsnorm_adaln_fp4_gate_kernel<false><<<blocks, 256, 0, stream>>>(
        static_cast<const __nv_bfloat16*>(gemm_out), static_cast<const __nv_bfloat16*>(bias),
        static_cast<const __nv_bfloat16*>(resid_sst), static_cast<const __nv_bfloat16*>(resid_t_mod),
        static_cast<__nv_bfloat16*>(vx_inout), resid_mode, resid_num_slots, resid_gate_slot,
        static_cast<const __nv_bfloat16*>(next_sst), static_cast<const __nv_bfloat16*>(next_t_mod),
        next_num_slots, next_shift_slot, next_scale_slot,
        static_cast<const __nv_bfloat16*>(gate_w_bf16),
        static_cast<__nv_bfloat16*>(gate_logits_out), q_out, sf_swz_out, nullptr, nullptr, 0, 0,
        rows, dim, n_clean, k_ts, eps);
  }
}

void launch_rmsnorm_adaln_bf16(const void* x_bf16, const void* block_sst, const void* t_mod,
                               void* out_bf16, int rows, int dim, int n_clean, int k_ts,
                               int num_slots, int shift_slot, int scale_slot, float eps,
                               cudaStream_t stream) {
  launch_rmsnorm_adaln_dual_bf16_fp4(x_bf16, block_sst, t_mod, out_bf16, nullptr, nullptr, rows,
                                     dim, n_clean, k_ts, num_slots, shift_slot, scale_slot, eps,
                                     stream);
}

void launch_layernorm_out_adaln_bf16(const void* x_bf16, const void* out_sst,
                                     const void* embedded_t, void* out_bf16, int rows, int dim,
                                     int n_clean, int k_ts, float eps, cudaStream_t stream) {
  layernorm_out_adaln_kernel<<<rows, 256, 0, stream>>>(
      static_cast<const __nv_bfloat16*>(x_bf16), static_cast<const __nv_bfloat16*>(out_sst),
      static_cast<const __nv_bfloat16*>(embedded_t), static_cast<__nv_bfloat16*>(out_bf16), dim,
      n_clean, k_ts, eps);
}

void launch_prompt_adaln_quant_fp4_bf16(const void* ctx_bf16, const void* block_psst,
                                        const void* prompt_t_mod, void* out_bf16_opt,
                                        std::uint8_t* q_out, std::uint8_t* sf_swz_out, int rows,
                                        int dim, cudaStream_t stream) {
  const unsigned int m_pad = static_cast<unsigned int>((rows + 127) & ~127);
  const unsigned int k_pad = static_cast<unsigned int>(((dim >> 4) + 3) & ~3);
  const std::size_t total = static_cast<std::size_t>(m_pad) * k_pad;
  const unsigned int grid = static_cast<unsigned int>((total + 255ull) / 256ull);
  prompt_adaln_quant_fp4_kernel<<<grid, 256, 0, stream>>>(
      static_cast<const __nv_bfloat16*>(ctx_bf16), static_cast<const __nv_bfloat16*>(block_psst),
      static_cast<const __nv_bfloat16*>(prompt_t_mod), static_cast<__nv_bfloat16*>(out_bf16_opt),
      q_out, sf_swz_out, static_cast<unsigned int>(rows), static_cast<unsigned int>(dim));
}

void launch_qkv_split_rmsnorm_splitrope_bf16(const void* qkv_gemm, const void* bias,
                                             const void* qn_w, const void* kn_w,
                                             const float* rope_cs, void* q_out, void* k_out,
                                             void* v_out, int rows, int dim, int /*num_heads*/,
                                             int head_dim, float eps, cudaStream_t stream) {
  const int threads = dim >> 3;  // 512 for dim=4096, 256 for dim=2048
  qkv_split_rmsnorm_splitrope_kernel<<<rows, threads, 0, stream>>>(
      static_cast<const __nv_bfloat16*>(qkv_gemm), static_cast<const __nv_bfloat16*>(bias),
      static_cast<const __nv_bfloat16*>(qn_w), static_cast<const __nv_bfloat16*>(kn_w),
      reinterpret_cast<const float2*>(rope_cs), static_cast<__nv_bfloat16*>(q_out),
      static_cast<__nv_bfloat16*>(k_out), static_cast<__nv_bfloat16*>(v_out), dim, head_dim, eps);
}

void launch_qk_rmsnorm_splitrope_strided_bf16(void* qkv_inout, const void* qn_w, const void* kn_w,
                                              const float* rope_cs, int rows, int dim,
                                              int /*num_heads*/, int head_dim, float eps,
                                              cudaStream_t stream, void* k_carry_dst,
                                              void* v_carry_dst, int n_clean_copy) {
  const int threads = dim >> 3;  // 512 for dim=4096 (4 pairs/thread, zero register spill!)
  qk_rmsnorm_splitrope_strided_kernel<<<rows, threads, 0, stream>>>(
      static_cast<__nv_bfloat16*>(qkv_inout), static_cast<const __nv_bfloat16*>(qn_w),
      static_cast<const __nv_bfloat16*>(kn_w), reinterpret_cast<const float2*>(rope_cs),
      static_cast<__nv_bfloat16*>(k_carry_dst), static_cast<__nv_bfloat16*>(v_carry_dst),
      n_clean_copy, dim, head_dim, eps);
}

void launch_bias_rmsnorm_splitrope_bf16(const void* gemm_out, const void* bias, const void* norm_w,
                                        const float* rope_cs_opt, void* dst, int rows, int dim,
                                        int /*num_heads*/, int head_dim, float eps,
                                        cudaStream_t stream) {
  const int threads = dim >> 3;  // 512 for dim=4096, 256 for dim=2048 (zero register spill!)
  bias_rmsnorm_splitrope_kernel<<<rows, threads, 0, stream>>>(
      static_cast<const __nv_bfloat16*>(gemm_out), static_cast<const __nv_bfloat16*>(bias),
      static_cast<const __nv_bfloat16*>(norm_w), reinterpret_cast<const float2*>(rope_cs_opt),
      static_cast<__nv_bfloat16*>(dst), dim, head_dim, eps);
}

void launch_head_gate_quant_fp4_bf16(const void* attn_out, const void* gate_logits,
                                     const void* gate_bias, void* out_bf16_opt, std::uint8_t* q_out,
                                     std::uint8_t* sf_swz_out, int rows, int dim, int num_heads,
                                     int head_dim, cudaStream_t stream) {
  const unsigned int m_pad = static_cast<unsigned int>((rows + 127) & ~127);
  const unsigned int k_pad = static_cast<unsigned int>(((dim >> 4) + 3) & ~3);
  const std::size_t total = static_cast<std::size_t>(m_pad) * k_pad;
  const unsigned int grid = static_cast<unsigned int>((total + 255ull) / 256ull);
  head_gate_quant_fp4_kernel<<<grid, 256, 0, stream>>>(
      static_cast<const __nv_bfloat16*>(attn_out), static_cast<const __nv_bfloat16*>(gate_logits),
      static_cast<const __nv_bfloat16*>(gate_bias), static_cast<__nv_bfloat16*>(out_bf16_opt),
      q_out, sf_swz_out, static_cast<unsigned int>(rows), static_cast<unsigned int>(dim),
      static_cast<unsigned int>(num_heads), static_cast<unsigned int>(head_dim));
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

void launch_epilogue_bf16(const void* gemm_out, const void* bias, const void* block_sst,
                          const void* t_mod, void* dst, int rows, int cols, int n_clean, int k_ts,
                          int num_slots, int act_mode, int resid_mode, int gate_slot,
                          cudaStream_t stream) {
  const int cols8 = cols >> 3;
  const dim3 grid((cols8 + 255) / 256, rows, 1);
  epilogue_vec8_kernel<<<grid, 256, 0, stream>>>(
      static_cast<const __nv_bfloat16*>(gemm_out), static_cast<const __nv_bfloat16*>(bias),
      static_cast<const __nv_bfloat16*>(block_sst), static_cast<const __nv_bfloat16*>(t_mod),
      static_cast<__nv_bfloat16*>(dst), cols8, n_clean, k_ts, num_slots, act_mode, resid_mode,
      gate_slot);
}

static bool fa_use_bc32() {
  static const bool use32 = []() {
    const char* e = std::getenv("GLITTER_LTX23_FA_BC");
    return e && e[0] == '3' && e[1] == '2';
  }();
  return use32;
}

void launch_flash_attn_d128_bf16(const void* q, const void* k, const void* v, void* out, int seq_q,
                                 int seq_kv_new, int num_heads, const void* k_carry,
                                 const void* v_carry, int n_carry, cudaStream_t stream,
                                 int reg_start, float reg_log2_bias) {
  const dim3 grid((seq_q + 63) / 64, num_heads, 1);
  const int stride = num_heads * 128;
  flash_attn_d128_bf16_kernel<64u, 2, false><<<grid, 128, 0, stream>>>(
      static_cast<const __nv_bfloat16*>(q), static_cast<const __nv_bfloat16*>(k),
      static_cast<const __nv_bfloat16*>(v), static_cast<const __nv_bfloat16*>(k_carry),
      static_cast<const __nv_bfloat16*>(v_carry), static_cast<__nv_bfloat16*>(out), nullptr,
      nullptr, nullptr, nullptr, seq_q, seq_kv_new, n_carry, num_heads, stride, stride, reg_start,
      reg_log2_bias, num_heads, nullptr, nullptr, 0, 0.0f, 0, 0.0f);
}

void launch_flash_attn_d128_gated_fp4(const void* q, const void* k, const void* v, int q_stride,
                                      int kv_stride, const void* gate_logits,
                                      const void* gate_bias_opt, std::uint8_t* q_out,
                                      std::uint8_t* sf_swz_out, int seq_q, int seq_kv_new,
                                      int num_heads, const void* k_carry, const void* v_carry,
                                      int n_carry, cudaStream_t stream, int reg_start,
                                      float reg_log2_bias, int gate_stride, const void* k_ref,
                                      const void* v_ref, int n_ref, float ref_log2_bias,
                                      int ref_q_start, float ref_ramp_span) {
  const dim3 grid((seq_q + 63) / 64, num_heads, 1);
  const int gs = (gate_stride > 0) ? gate_stride : num_heads;
  if (fa_use_bc32()) {
    flash_attn_d128_bf16_kernel<32u, 3, true><<<grid, 128, 0, stream>>>(
        static_cast<const __nv_bfloat16*>(q), static_cast<const __nv_bfloat16*>(k),
        static_cast<const __nv_bfloat16*>(v), static_cast<const __nv_bfloat16*>(k_carry),
        static_cast<const __nv_bfloat16*>(v_carry), nullptr,
        static_cast<const __nv_bfloat16*>(gate_logits),
        static_cast<const __nv_bfloat16*>(gate_bias_opt), q_out, sf_swz_out, seq_q, seq_kv_new,
        n_carry, num_heads, q_stride, kv_stride, reg_start, reg_log2_bias, gs,
        static_cast<const __nv_bfloat16*>(k_ref), static_cast<const __nv_bfloat16*>(v_ref), n_ref,
        ref_log2_bias, ref_q_start, ref_ramp_span);
  } else {
    flash_attn_d128_bf16_kernel<64u, 2, true><<<grid, 128, 0, stream>>>(
        static_cast<const __nv_bfloat16*>(q), static_cast<const __nv_bfloat16*>(k),
        static_cast<const __nv_bfloat16*>(v), static_cast<const __nv_bfloat16*>(k_carry),
        static_cast<const __nv_bfloat16*>(v_carry), nullptr,
        static_cast<const __nv_bfloat16*>(gate_logits),
        static_cast<const __nv_bfloat16*>(gate_bias_opt), q_out, sf_swz_out, seq_q, seq_kv_new,
        n_carry, num_heads, q_stride, kv_stride, reg_start, reg_log2_bias, gs,
        static_cast<const __nv_bfloat16*>(k_ref), static_cast<const __nv_bfloat16*>(v_ref), n_ref,
        ref_log2_bias, ref_q_start, ref_ramp_span);
  }
}

void launch_qk_rmsnorm_splitrope_strided_to_fp8(
    const void* qkv_bf16, const void* qn_w, const void* kn_w, const float* rope_cs,
    std::uint8_t* q_fp8_out, float* q_sc_out, std::uint8_t* k_fp8_out, float* k_sc_out, int rows,
    int dim, int num_heads, int head_dim, float eps, cudaStream_t stream,
    std::uint8_t* k_carry_fp8_dst, float* k_carry_sc_dst, int n_clean_copy) {
  const int threads = dim >> 3;  // 512 for dim=4096 (16 threads = 1 half-warp per head!)
  qk_rmsnorm_splitrope_strided_to_fp8_kernel<<<rows, threads, 0, stream>>>(
      static_cast<const __nv_bfloat16*>(qkv_bf16), static_cast<const __nv_bfloat16*>(qn_w),
      static_cast<const __nv_bfloat16*>(kn_w), reinterpret_cast<const float2*>(rope_cs), q_fp8_out,
      q_sc_out, k_fp8_out, k_sc_out, k_carry_fp8_dst, k_carry_sc_dst, n_clean_copy, dim, num_heads,
      head_dim, eps);
}

void launch_bias_rmsnorm_splitrope_to_fp8(const void* gemm_out, const void* bias,
                                          const void* norm_w, const float* rope_cs_opt,
                                          std::uint8_t* q_fp8_out, float* q_sc_out, int rows,
                                          int dim, int num_heads, int head_dim, float eps,
                                          cudaStream_t stream) {
  const int threads = dim >> 3;
  bias_rmsnorm_splitrope_to_fp8_kernel<<<rows, threads, 0, stream>>>(
      static_cast<const __nv_bfloat16*>(gemm_out), static_cast<const __nv_bfloat16*>(bias),
      static_cast<const __nv_bfloat16*>(norm_w), reinterpret_cast<const float2*>(rope_cs_opt),
      q_fp8_out, q_sc_out, dim, num_heads, head_dim, eps);
}

void launch_quant_k_fp8_per_tile64(const void* k_bf16, std::uint8_t* k_fp8_out, float* k_sc_out,
                                   int seq_kv, int num_heads, cudaStream_t stream) {
  const int ntiles = (seq_kv + 63) / 64;
  const dim3 grid(ntiles, num_heads, 1);
  quant_k_fp8_per_tile64_kernel<<<grid, 256, 0, stream>>>(
      static_cast<const __nv_bfloat16*>(k_bf16), k_fp8_out, k_sc_out, seq_kv, num_heads);
}

void launch_quant_transpose_v_fp8_tile64(const void* v_bf16, int kv_stride, int seq_kv,
                                         int num_heads, std::uint8_t* vt_fp8_out, float* v_sc_out,
                                         cudaStream_t stream, std::uint8_t* vt_carry_dst,
                                         float* vsc_carry_dst, int n_carry_tiles) {
  const int ntiles = (seq_kv + 63) / 64;
  const dim3 grid(ntiles, num_heads, 1);
  quant_transpose_v_fp8_tile64_kernel<<<grid, 256, 0, stream>>>(
      static_cast<const __nv_bfloat16*>(v_bf16), kv_stride, seq_kv, num_heads, vt_fp8_out, v_sc_out,
      vt_carry_dst, vsc_carry_dst, n_carry_tiles);
}

void launch_flash_attn_d128_full_fp8_gated_fp4(
    const std::uint8_t* q_fp8, const float* q_sc, const std::uint8_t* k_fp8, const float* k_sc,
    const std::uint8_t* vt_fp8, const float* v_sc, const void* gate_logits,
    const void* gate_bias_opt, std::uint8_t* q_out, std::uint8_t* sf_swz_out, int seq_q,
    int seq_kv_new, int num_heads, bool per_tile_k_scale, const std::uint8_t* k_carry_fp8,
    const float* k_carry_sc, const std::uint8_t* vt_carry_fp8, const float* v_carry_sc, int n_carry,
    cudaStream_t stream, int reg_start, float reg_log2_bias, int gate_stride,
    const std::uint8_t* k_ref_fp8, const float* k_ref_sc, const std::uint8_t* vt_ref_fp8,
    const float* v_ref_sc, int n_ref, float ref_log2_bias, int ref_q_start, float ref_ramp_span) {
  const dim3 grid((seq_q + 63) / 64, num_heads, 1);
  const int gs = (gate_stride > 0) ? gate_stride : num_heads;
  if (per_tile_k_scale) {
    flash_attn_d128_full_fp8_gated_fp4_kernel<true><<<grid, 128, 0, stream>>>(
        q_fp8, q_sc, k_fp8, k_sc, vt_fp8, v_sc, k_carry_fp8, k_carry_sc, vt_carry_fp8, v_carry_sc,
        static_cast<const __nv_bfloat16*>(gate_logits),
        static_cast<const __nv_bfloat16*>(gate_bias_opt), q_out, sf_swz_out, seq_q, seq_kv_new,
        n_carry, num_heads, reg_start, reg_log2_bias, gs, k_ref_fp8, k_ref_sc, vt_ref_fp8, v_ref_sc,
        n_ref, ref_log2_bias, ref_q_start, ref_ramp_span);
  } else {
    flash_attn_d128_full_fp8_gated_fp4_kernel<false><<<grid, 128, 0, stream>>>(
        q_fp8, q_sc, k_fp8, k_sc, vt_fp8, v_sc, k_carry_fp8, k_carry_sc, vt_carry_fp8, v_carry_sc,
        static_cast<const __nv_bfloat16*>(gate_logits),
        static_cast<const __nv_bfloat16*>(gate_bias_opt), q_out, sf_swz_out, seq_q, seq_kv_new,
        n_carry, num_heads, reg_start, reg_log2_bias, gs, k_ref_fp8, k_ref_sc, vt_ref_fp8, v_ref_sc,
        n_ref, ref_log2_bias, ref_q_start, ref_ramp_span);
  }
}

void launch_flash_attn_d64_bf16(const void* q, const void* k, const void* v, void* out, int seq_q,
                                int seq_kv_new, int num_heads, const void* k_carry,
                                const void* v_carry, int n_carry, cudaStream_t stream,
                                int reg_start, float reg_log2_bias) {
  const dim3 grid((seq_q + 63) / 64, num_heads, 1);
  const int stride = num_heads * 64;
  flash_attn_d64_bf16_kernel<false><<<grid, 128, 0, stream>>>(
      static_cast<const __nv_bfloat16*>(q), static_cast<const __nv_bfloat16*>(k),
      static_cast<const __nv_bfloat16*>(v), static_cast<const __nv_bfloat16*>(k_carry),
      static_cast<const __nv_bfloat16*>(v_carry), static_cast<__nv_bfloat16*>(out), nullptr,
      nullptr, nullptr, nullptr, seq_q, seq_kv_new, n_carry, num_heads, stride, stride, reg_start,
      reg_log2_bias, num_heads);
}

void launch_flash_attn_d64_gated_fp4(const void* q, const void* k, const void* v, int q_stride,
                                     int kv_stride, const void* gate_logits,
                                     const void* gate_bias_opt, std::uint8_t* q_out,
                                     std::uint8_t* sf_swz_out, int seq_q, int seq_kv_new,
                                     int num_heads, const void* k_carry, const void* v_carry,
                                     int n_carry, cudaStream_t stream, int gate_stride) {
  const dim3 grid((seq_q + 63) / 64, num_heads, 1);
  const int gs = (gate_stride > 0) ? gate_stride : num_heads;
  flash_attn_d64_bf16_kernel<true><<<grid, 128, 0, stream>>>(
      static_cast<const __nv_bfloat16*>(q), static_cast<const __nv_bfloat16*>(k),
      static_cast<const __nv_bfloat16*>(v), static_cast<const __nv_bfloat16*>(k_carry),
      static_cast<const __nv_bfloat16*>(v_carry), nullptr,
      static_cast<const __nv_bfloat16*>(gate_logits),
      static_cast<const __nv_bfloat16*>(gate_bias_opt), q_out, sf_swz_out, seq_q, seq_kv_new,
      n_carry, num_heads, q_stride, kv_stride, 0, 0.0f, gs);
}

void launch_copy_strided_kv_prefix_bf16(const void* qkv_strided, void* k_carry_dst,
                                        void* v_carry_dst, int n_clean, int dim,
                                        cudaStream_t stream) {
  if (n_clean <= 0 || dim <= 0) return;
  const int dim8 = dim >> 3;
  const dim3 grid((dim8 + 255) / 256, n_clean, 1);
  copy_strided_kv_prefix_vec8_kernel<<<grid, 256, 0, stream>>>(
      static_cast<const __nv_bfloat16*>(qkv_strided), static_cast<__nv_bfloat16*>(k_carry_dst),
      static_cast<__nv_bfloat16*>(v_carry_dst), dim8);
}

void launch_video_patchify_bf16(const void* cthw_bf16, void* seq_bf16, int c_ch, int seq_len,
                                cudaStream_t stream) {
  video_patchify_kernel<<<seq_len, 128, 0, stream>>>(static_cast<const __nv_bfloat16*>(cthw_bf16),
                                                     static_cast<__nv_bfloat16*>(seq_bf16), c_ch,
                                                     seq_len);
}

void launch_video_unpatchify_f32(const void* seq_bf16, float* cthw_f32, int c_ch, int seq_len,
                                 cudaStream_t stream) {
  video_unpatchify_f32_kernel<<<seq_len, 128, 0, stream>>>(
      static_cast<const __nv_bfloat16*>(seq_bf16), cthw_f32, c_ch, seq_len);
}

void launch_audio_patchify_bf16(const float* ctf_f32, void* seq_bf16, int c_ch, int t_a, int f_bins,
                                cudaStream_t stream) {
  launch_audio_patchify_slice_bf16(ctf_f32, seq_bf16, c_ch, t_a, 0, t_a, f_bins, stream);
}

void launch_audio_patchify_slice_bf16(const float* ctf_f32, void* seq_bf16, int c_ch, int total_t_a,
                                      int t_offset, int out_t_a, int f_bins, cudaStream_t stream) {
  if (out_t_a <= 0) return;
  audio_patchify_slice_kernel<<<out_t_a, c_ch * f_bins, 0, stream>>>(
      ctf_f32, static_cast<__nv_bfloat16*>(seq_bf16), c_ch, total_t_a, t_offset, out_t_a, f_bins);
}

void launch_gaussian_noise_bf16(void* out_bf16, std::uint64_t seed, int total_elems,
                                cudaStream_t stream) {
  gaussian_noise_kernel<<<(total_elems + 255) / 256, 256, 0, stream>>>(
      static_cast<__nv_bfloat16*>(out_bf16), seed, total_elems);
}

void launch_copy_clean_prefix_bf16(const void* clean_seq_bf16, void* latent_seq_bf16, int n_tokens,
                                   int channels, cudaStream_t stream) {
  if (n_tokens <= 0) return;
  cudaMemcpyAsync(latent_seq_bf16, clean_seq_bf16,
                  static_cast<std::size_t>(n_tokens) * channels * 2, cudaMemcpyDeviceToDevice,
                  stream);
}

void launch_guide_velocity_bf16(void* vel_bf16, const void* wanted_bf16, float scale, int n, cudaStream_t stream) {
  guide_velocity_kernel<<<(n + 255) / 256, 256, 0, stream>>>(
      static_cast<__nv_bfloat16*>(vel_bf16), static_cast<const __nv_bfloat16*>(wanted_bf16), scale, n);
}

void launch_euler_rf_step_bf16(void* sample_seq_bf16, const void* vel_seq_bf16, float sigma,
                               float sigma_next, int n_clean_toks, int total_toks, int channels,
                               cudaStream_t stream) {
  const int total = total_toks * channels;
  const float dt = sigma_next - sigma;
  euler_rf_step_kernel<<<(total + 255) / 256, 256, 0, stream>>>(
      static_cast<__nv_bfloat16*>(sample_seq_bf16), static_cast<const __nv_bfloat16*>(vel_seq_bf16),
      dt, n_clean_toks, total_toks, channels);
}

void launch_euler_ancestral_rf_step_bf16(void* sample_seq_bf16, const void* vel_seq_bf16,
                                         float sigma, float sigma_next, float eta, float s_noise,
                                         std::uint64_t noise_seed, int n_clean_toks, int total_toks,
                                         int channels, cudaStream_t stream) {
  if (sigma_next <= 0.0f || eta <= 0.0f || sigma <= 0.0f) {
    launch_euler_rf_step_bf16(sample_seq_bf16, vel_seq_bf16, sigma, sigma_next, n_clean_toks,
                              total_toks, channels, stream);
    return;
  }
  const float downstep_ratio = 1.0f + (sigma_next / sigma - 1.0f) * eta;
  const float sigma_down = sigma_next * downstep_ratio;
  const float dt_down = sigma_down - sigma;
  const float alpha_next = 1.0f - sigma_next;
  const float alpha_down = fmaxf(1e-6f, 1.0f - sigma_down);
  const float vp_scale = alpha_next / alpha_down;
  const float var = fmaxf(0.0f, sigma_next * sigma_next -
                                    sigma_down * sigma_down * vp_scale * vp_scale);
  const float noise_scale = s_noise * sqrtf(var);
  const int total = total_toks * channels;
  euler_ancestral_rf_step_kernel<<<(total + 255) / 256, 256, 0, stream>>>(
      static_cast<__nv_bfloat16*>(sample_seq_bf16), static_cast<const __nv_bfloat16*>(vel_seq_bf16),
      dt_down, vp_scale, noise_scale, noise_seed, n_clean_toks, total_toks, channels);
}

void launch_add_row_bias_bf16(void* seq_bf16, const void* bias_bf16, int n_rows, int dim,
                              cudaStream_t stream) {
  if (!seq_bf16 || !bias_bf16 || n_rows <= 0 || dim <= 0) return;
  const int total = n_rows * dim;
  add_row_bias_bf16_kernel<<<(total + 255) / 256, 256, 0, stream>>>(
      static_cast<__nv_bfloat16*>(seq_bf16), static_cast<const __nv_bfloat16*>(bias_bf16),
      n_rows, dim);
}

void launch_f32_to_bf16(const float* src, void* dst, int n, cudaStream_t stream) {
  f32_to_bf16_kernel<<<(n + 255) / 256, 256, 0, stream>>>(
      src, static_cast<__nv_bfloat16*>(dst), n);
}

void launch_bf16_to_f32(const void* src, float* dst, int n, cudaStream_t stream) {
  bf16_to_f32_kernel<<<(n + 255) / 256, 256, 0, stream>>>(
      static_cast<const __nv_bfloat16*>(src), dst, n);
}

void launch_f32_cthw_to_rgb_u8(const float* src_cthw, std::uint8_t* dst_thwc, int frames,
                               int hw_len, cudaStream_t stream) {
  const int total = frames * hw_len;
  f32_cthw_to_rgb_u8_kernel<<<(total + 255) / 256, 256, 0, stream>>>(src_cthw, dst_thwc, frames,
                                                                     hw_len);
}

void launch_rgb_u8_thwc_to_f32_cthw(const std::uint8_t* src_thwc, float* dst_cthw, int frames,
                                   int hw_len, cudaStream_t stream) {
  const int total = frames * hw_len;
  rgb_u8_thwc_to_f32_cthw_kernel<<<(total + 255) / 256, 256, 0, stream>>>(src_thwc, dst_cthw,
                                                                          frames, hw_len);
}

void launch_extract_frame_f32_cthw(const float* src_cthw, float* dst_c1hw, int frames, int frame_idx,
                                   int hw_len, cudaStream_t stream) {
  const int total = 3 * hw_len;
  extract_frame_f32_cthw_kernel<<<(total + 255) / 256, 256, 0, stream>>>(
      src_cthw, dst_c1hw, frames, frame_idx, hw_len);
}

void launch_compute_latent_channel_stats_bf16(const void* seq_bf16, float* mu_out, float* std_out,
                                              int n_tokens, int channels, cudaStream_t stream) {
  if (!seq_bf16 || !mu_out || !std_out || n_tokens <= 0 || channels <= 0) return;
  compute_latent_channel_stats_kernel<<<channels, 256, 0, stream>>>(
      static_cast<const __nv_bfloat16*>(seq_bf16), mu_out, std_out, n_tokens, channels);
}

void launch_anchor_carry_latent_bf16(void* carry_bf16, const float* anchor_mu,
                                     const float* anchor_std, int n_frames, int hw_lat,
                                     int channels, float mean_alpha, float std_alpha,
                                     float min_gain, float max_gain, float max_mu_shift_sigma,
                                     cudaStream_t stream) {
  if (!carry_bf16 || !anchor_mu || !anchor_std || n_frames <= 0 || hw_lat <= 0 || channels <= 0 ||
      (mean_alpha <= 0.0f && std_alpha <= 0.0f)) {
    return;
  }
  const dim3 grid(static_cast<unsigned int>(channels), static_cast<unsigned int>(n_frames), 1u);
  anchor_carry_latent_kernel<<<grid, 256, 0, stream>>>(
      static_cast<__nv_bfloat16*>(carry_bf16), anchor_mu, anchor_std, hw_lat, channels, mean_alpha,
      std_alpha, min_gain, max_gain, max_mu_shift_sigma);
}

}  // namespace glitter::kernels::ltx23
