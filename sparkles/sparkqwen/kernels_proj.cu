// SPDX-License-Identifier: Apache-2.0
#include "kernels_sparkqwen.hpp"

#include <cublasLt.h>
#include <cuda_bf16.h>
#include <cuda_fp8.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <chrono>
#include <cstdio>
#include <mutex>
#include <unordered_map>
#include <vector>

#include "pdl_launch.cuh"

#include "kernels/bf16_gemv_m32.cu"
#include "kernels/fp8_gemv_m32.cu"
#include "kernels/fp8_gemv_wide.cu"
#include "kernels/lm_head_q2_exact.cu"
#include "kernels/mxfp8_act_quant.cu"
#include "kernels/mxfp8_gemv.cu"
#include "kernels/mxfp8_proj.cu"

namespace glitter::sparkqwen {
namespace {

constexpr std::size_t kCublasLtWsBytes = 32ull * 1024ull * 1024ull;
constexpr int kMxMaxCandidates = 16;

inline std::uint32_t next_pow2_clamped(std::uint32_t m, std::uint32_t lo,
                                       std::uint32_t hi) noexcept {
  if (m <= lo) return lo;
  if (m >= hi) return hi;
  std::uint32_t p = lo;
  while (p < m && p < hi) p <<= 1;
  return std::min(p, hi);
}

inline std::uint64_t make_algo_key(std::uint32_t tag, std::uint32_t mb, std::uint32_t N,
                                   std::uint32_t K) noexcept {
  return (static_cast<std::uint64_t>(tag & 0xFu) << 60) |
         (static_cast<std::uint64_t>(mb & 0xFFFFFu) << 40) |
         (static_cast<std::uint64_t>(N & 0xFFFFFu) << 20) |
         static_cast<std::uint64_t>(K & 0xFFFFFu);
}

struct NamedLtAlgo {
  cublasLtMatmulAlgo_t algo{};
};

struct CublasLtCtx {
  cublasLtHandle_t handle{nullptr};
  void* ws{nullptr};
  std::mutex mu;
  std::unordered_map<std::uint64_t, NamedLtAlgo> mx_algo_cache;
  std::unordered_map<std::uint64_t, NamedLtAlgo> bf16_algo_cache;
  bool mx_probed{false};
  bool mx_supported{false};

  void init_once() {
    if (handle != nullptr) return;
    cublasLtCreate(&handle);
    cudaMalloc(&ws, kCublasLtWsBytes);
  }

  ~CublasLtCtx() {
    if (ws) cudaFree(ws);
    if (handle) cublasLtDestroy(handle);
  }
};

CublasLtCtx& lt_ctx() {
  static CublasLtCtx ctx;
  return ctx;
}

void cublaslt_gemm_nt(const void* a_bf16, const void* w_bf16, void* c_ptr,
                      cudaDataType_t c_type, std::uint32_t M, std::uint32_t N, std::uint32_t K,
                      cudaStream_t stream) {
  auto& ctx = lt_ctx();
  std::lock_guard<std::mutex> lk(ctx.mu);
  ctx.init_once();

  cublasLtMatmulDesc_t op_desc = nullptr;
  cublasLtMatrixLayout_t a_desc = nullptr;
  cublasLtMatrixLayout_t b_desc = nullptr;
  cublasLtMatrixLayout_t c_desc = nullptr;

  cublasLtMatmulDescCreate(&op_desc, CUBLAS_COMPUTE_32F, CUDA_R_32F);
  const cublasOperation_t trans_a = CUBLAS_OP_T;
  const cublasOperation_t trans_b = CUBLAS_OP_N;
  cublasLtMatmulDescSetAttribute(op_desc, CUBLASLT_MATMUL_DESC_TRANSA, &trans_a, sizeof(trans_a));
  cublasLtMatmulDescSetAttribute(op_desc, CUBLASLT_MATMUL_DESC_TRANSB, &trans_b, sizeof(trans_b));

  cublasLtMatrixLayoutCreate(&a_desc, CUDA_R_16BF, K, N, K);
  cublasLtMatrixLayoutCreate(&b_desc, CUDA_R_16BF, K, M, K);
  cublasLtMatrixLayoutCreate(&c_desc, c_type, N, M, N);

  const std::uint32_t tag = (c_type == CUDA_R_32F) ? 1u : 0u;
  const std::uint32_t mb = next_pow2_clamped(M, 32u, 8192u);
  const std::uint64_t key = make_algo_key(tag, mb, N, K);

  cublasLtMatmulAlgo_t algo{};
  bool have_algo = false;
  auto it = ctx.bf16_algo_cache.find(key);
  if (it != ctx.bf16_algo_cache.end()) {
    cublasLtMatmulHeuristicResult_t chk{};
    if (cublasLtMatmulAlgoCheck(ctx.handle, op_desc, a_desc, b_desc, c_desc, c_desc,
                                 &it->second.algo, &chk) == CUBLAS_STATUS_SUCCESS &&
        chk.workspaceSize <= kCublasLtWsBytes) {
      algo = it->second.algo;
      have_algo = true;
    }
  }
  if (!have_algo) {
    cublasLtMatmulPreference_t pref = nullptr;
    if (cublasLtMatmulPreferenceCreate(&pref) == CUBLAS_STATUS_SUCCESS) {
      const std::size_t ws_bytes = kCublasLtWsBytes;
      cublasLtMatmulPreferenceSetAttribute(pref, CUBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES,
                                           &ws_bytes, sizeof(ws_bytes));
      constexpr int kBf16Cands = 8;
      cublasLtMatmulHeuristicResult_t heurs[kBf16Cands]{};
      int returned = 0;
      if (cublasLtMatmulAlgoGetHeuristic(ctx.handle, op_desc, a_desc, b_desc, c_desc, c_desc, pref,
                                         kBf16Cands, heurs, &returned) == CUBLAS_STATUS_SUCCESS &&
          returned > 0) {
        cublasLtMatmulAlgo_t fit[kBf16Cands]{};
        int n_fit = 0;
        for (int i = 0; i < returned && n_fit < kBf16Cands; ++i) {
          cublasLtMatmulHeuristicResult_t chk{};
          if (cublasLtMatmulAlgoCheck(ctx.handle, op_desc, a_desc, b_desc, c_desc, c_desc,
                                       &heurs[i].algo, &chk) == CUBLAS_STATUS_SUCCESS &&
              chk.workspaceSize <= kCublasLtWsBytes) {
            fit[n_fit++] = heurs[i].algo;
          }
        }
        if (n_fit == 0) fit[n_fit++] = heurs[0].algo;
        int best_idx = 0;
        cudaStreamCaptureStatus cap = cudaStreamCaptureStatusNone;
        const bool can_time = (n_fit > 1) && (M >= 64u) &&
                              (cudaStreamIsCapturing(stream, &cap) == cudaSuccess) &&
                              (cap == cudaStreamCaptureStatusNone);
        if (can_time) {
          const float a1 = 1.0f, b0 = 0.0f;
          float best_ms = 1e30f;
          cudaEvent_t e0 = nullptr, e1 = nullptr;
          if (cudaEventCreate(&e0) == cudaSuccess && cudaEventCreate(&e1) == cudaSuccess) {
            for (int i = 0; i < n_fit; ++i) {
              bool ok_run = true;
              for (int w = 0; w < 2; ++w) {
                if (cublasLtMatmul(ctx.handle, op_desc, &a1, w_bf16, a_desc, a_bf16, b_desc, &b0,
                                   c_ptr, c_desc, c_ptr, c_desc, &fit[i], ctx.ws, kCublasLtWsBytes,
                                   stream) != CUBLAS_STATUS_SUCCESS) {
                  ok_run = false;
                  break;
                }
              }
              if (!ok_run) continue;
              cudaEventRecord(e0, stream);
              for (int t = 0; t < 4; ++t) {
                cublasLtMatmul(ctx.handle, op_desc, &a1, w_bf16, a_desc, a_bf16, b_desc, &b0, c_ptr,
                               c_desc, c_ptr, c_desc, &fit[i], ctx.ws, kCublasLtWsBytes, stream);
              }
              cudaEventRecord(e1, stream);
              cudaEventSynchronize(e1);
              float ms = 1e30f;
              if (cudaEventElapsedTime(&ms, e0, e1) == cudaSuccess && ms < best_ms) {
                best_ms = ms;
                best_idx = i;
              }
            }
          }
          if (e0) cudaEventDestroy(e0);
          if (e1) cudaEventDestroy(e1);
        }
        algo = fit[best_idx];
        have_algo = true;
        ctx.bf16_algo_cache[key] = NamedLtAlgo{algo};
      }
      cublasLtMatmulPreferenceDestroy(pref);
    }
  }

  const float alpha = 1.0f;
  const float beta = 0.0f;
  if (have_algo) {
    cublasLtMatmul(ctx.handle, op_desc, &alpha, w_bf16, a_desc, a_bf16, b_desc, &beta, c_ptr,
                   c_desc, c_ptr, c_desc, &algo, ctx.ws, kCublasLtWsBytes, stream);
  } else {
    cublasLtMatmul(ctx.handle, op_desc, &alpha, w_bf16, a_desc, a_bf16, b_desc, &beta, c_ptr,
                   c_desc, c_ptr, c_desc, nullptr, nullptr, 0, stream);
  }

  cublasLtMatrixLayoutDestroy(c_desc);
  cublasLtMatrixLayoutDestroy(b_desc);
  cublasLtMatrixLayoutDestroy(a_desc);
  cublasLtMatmulDescDestroy(op_desc);
}

// Multi-row BF16 -> FP32 GEMV for small M <= 8 (reads weight W ONCE across all M rows -> 8x less
// DRAM traffic for the 40-layer MoE router [K, 256] during DFlash2 verify!).
__global__ void bf16_gemv_f32_multirow_kernel(const __nv_bfloat16* __restrict__ A,
                                              const __nv_bfloat16* __restrict__ W,
                                              float* __restrict__ C, std::uint32_t M,
                                              std::uint32_t N, std::uint32_t K) {
  atlas_pdl_enter();
  const std::uint32_t warp = threadIdx.x >> 5;
  const std::uint32_t lane = threadIdx.x & 31u;
  const std::uint32_t n = blockIdx.x * 8u + warp;
  if (n >= N) return;

  const __nv_bfloat16* w_row = W + static_cast<std::size_t>(n) * K;
  float acc[8];
#pragma unroll
  for (std::uint32_t r = 0; r < 8u; ++r) acc[r] = 0.0f;

  if ((K & 7u) == 0u) {
    const std::uint32_t k8 = K >> 3;
    const uint4* wv = reinterpret_cast<const uint4*>(w_row);
    const uint4* av = reinterpret_cast<const uint4*>(A);
    for (std::uint32_t i = lane; i < k8; i += 32u) {
      const uint4 w4 = wv[i];
      const unsigned int ww[4] = {w4.x, w4.y, w4.z, w4.w};
      float2 wf[4];
#pragma unroll
      for (int j = 0; j < 4; ++j) {
        wf[j] = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&ww[j]));
      }
      for (std::uint32_t r = 0; r < M; ++r) {
        const uint4 a4 = av[static_cast<std::size_t>(r) * k8 + i];
        const unsigned int aa[4] = {a4.x, a4.y, a4.z, a4.w};
        float s = acc[r];
#pragma unroll
        for (int j = 0; j < 4; ++j) {
          const float2 af = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&aa[j]));
          s = fmaf(af.x, wf[j].x, s);
          s = fmaf(af.y, wf[j].y, s);
        }
        acc[r] = s;
      }
    }
  } else {
    for (std::uint32_t k = lane; k < K; k += 32u) {
      const float wval = __bfloat162float(w_row[k]);
      for (std::uint32_t r = 0; r < M; ++r) {
        acc[r] = fmaf(__bfloat162float(A[static_cast<std::size_t>(r) * K + k]), wval, acc[r]);
      }
    }
  }

  for (std::uint32_t r = 0; r < M; ++r) {
    float v = acc[r];
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
      v += __shfl_down_sync(0xFFFFFFFFu, v, off);
    }
    if (lane == 0u) {
      C[static_cast<std::size_t>(r) * N + n] = v;
    }
  }
}

// Fast exact BF16 -> FP32 GEMV for small M (e.g. router [1..8, 256] or GDN BA [1..8, 64]).
__global__ void bf16_gemv_f32_kernel(const __nv_bfloat16* __restrict__ A,
                                     const __nv_bfloat16* __restrict__ W,
                                     float* __restrict__ C, std::uint32_t M, std::uint32_t N,
                                     std::uint32_t K) {
  const std::uint32_t warp = threadIdx.x >> 5;
  const std::uint32_t lane = threadIdx.x & 31u;
  const std::uint32_t n = blockIdx.x * 8u + warp;
  const std::uint32_t m = blockIdx.y;
  if (m >= M || n >= N) return;

  const __nv_bfloat16* a_row = A + static_cast<std::size_t>(m) * K;
  const __nv_bfloat16* w_row = W + static_cast<std::size_t>(n) * K;

  float acc = 0.0f;
  if ((K & 7u) == 0u) {
    const std::uint32_t k8 = K >> 3;
    const uint4* av = reinterpret_cast<const uint4*>(a_row);
    const uint4* wv = reinterpret_cast<const uint4*>(w_row);
    for (std::uint32_t i = lane; i < k8; i += 32u) {
      const uint4 a4 = av[i];
      const uint4 w4 = wv[i];
      const unsigned int aa[4] = {a4.x, a4.y, a4.z, a4.w};
      const unsigned int ww[4] = {w4.x, w4.y, w4.z, w4.w};
#pragma unroll
      for (int j = 0; j < 4; ++j) {
        const float2 af = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&aa[j]));
        const float2 wf = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&ww[j]));
        acc += af.x * wf.x + af.y * wf.y;
      }
    }
  } else {
    for (std::uint32_t k = lane; k < K; k += 32u) {
      acc += __bfloat162float(a_row[k]) * __bfloat162float(w_row[k]);
    }
  }

#pragma unroll
  for (int off = 16; off > 0; off >>= 1) {
    acc += __shfl_down_sync(0xFFFFFFFFu, acc, off);
  }
  if (lane == 0u) {
    C[static_cast<std::size_t>(m) * N + n] = acc;
  }
}

// Fused SiLU(gate) * up -> MXFP8 E4M3 + cuBLASLt tiled UE8M0 scales (separate gate/up buffers).
__global__ void __launch_bounds__(256) mxfp8_silu_mul_quant_act_sep(
    const __nv_bfloat16* __restrict__ gate, const __nv_bfloat16* __restrict__ up,
    unsigned char* __restrict__ q, unsigned char* __restrict__ sf, std::uint32_t M, std::uint32_t I,
    std::uint32_t inner_pad) {
  const std::uint64_t t = static_cast<std::uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  const std::uint32_t per_row = I / 8u;
  const std::uint64_t total = static_cast<std::uint64_t>(M) * per_row;
  const bool live = t < total;
  const std::uint32_t r = live ? static_cast<std::uint32_t>(t / per_row) : 0u;
  const std::uint32_t c8 = live ? static_cast<std::uint32_t>(t % per_row) : 0u;

  uint4 graw = make_uint4(0u, 0u, 0u, 0u);
  uint4 uraw = make_uint4(0u, 0u, 0u, 0u);
  if (live) {
    const std::size_t off = static_cast<std::size_t>(r) * I + static_cast<std::size_t>(c8) * 8u;
    graw = *reinterpret_cast<const uint4*>(gate + off);
    uraw = *reinterpret_cast<const uint4*>(up + off);
  }
  const __nv_bfloat162* gh = reinterpret_cast<const __nv_bfloat162*>(&graw);
  const __nv_bfloat162* uh = reinterpret_cast<const __nv_bfloat162*>(&uraw);
  float v[8];
#pragma unroll
  for (int j = 0; j < 4; ++j) {
    const float2 g = __bfloat1622float2(gh[j]);
    const float2 u = __bfloat1622float2(uh[j]);
    v[2 * j] = __bfloat162float(mx_swiglu(g.x, u.x));
    v[2 * j + 1] = __bfloat162float(mx_swiglu(g.y, u.y));
  }
  uint2 packed;
  const unsigned char s = mx_quant8_quad(v, packed);
  if (!live) return;
  *reinterpret_cast<uint2*>(q + static_cast<std::size_t>(r) * I +
                            static_cast<std::size_t>(c8) * 8u) = packed;
  if ((c8 & 3u) == 0u) {
    const std::uint32_t blk = c8 / 4u;
    sf[mx_sf_offset(r, blk, inner_pad)] = s;
    if (blk + 1u == I / 32u) mx_sf_zero_pad(sf, r, blk + 1u, inner_pad);
  }
}

#if defined(CUDART_VERSION) && (CUDART_VERSION >= 12080)
bool mx_algo_is_in_order(const cublasLtMatmulAlgo_t& algo) {
  std::uint32_t red = 0;
  int split_k = 1;
  std::size_t written = 0;
  if (cublasLtMatmulAlgoConfigGetAttribute(&algo, CUBLASLT_ALGO_CONFIG_REDUCTION_SCHEME, &red,
                                           sizeof(red), &written) == CUBLAS_STATUS_SUCCESS &&
      red != CUBLASLT_REDUCTION_SCHEME_NONE) {
    return false;
  }
  if (cublasLtMatmulAlgoConfigGetAttribute(&algo, CUBLASLT_ALGO_CONFIG_SPLITK_NUM, &split_k,
                                           sizeof(split_k), &written) == CUBLAS_STATUS_SUCCESS &&
      split_k != 1 && split_k != 0) {
    return false;
  }
  return true;
}

float time_mx_algo_ms(CublasLtCtx& ctx, cublasLtMatmulDesc_t desc, cublasLtMatrixLayout_t la,
                      cublasLtMatrixLayout_t lb, cublasLtMatrixLayout_t lc,
                      const cublasLtMatmulAlgo_t& algo, const std::uint8_t* w_e4m3,
                      const std::uint8_t* act_e4m3, void* out_bf16, cudaStream_t s) {
  const float alpha = 1.0f;
  const float beta = 0.0f;
  constexpr int kWarm = 2;
  constexpr int kTimed = 6;
  for (int i = 0; i < kWarm; ++i) {
    if (cublasLtMatmul(ctx.handle, desc, &alpha, w_e4m3, la, act_e4m3, lb, &beta, out_bf16, lc,
                       out_bf16, lc, &algo, ctx.ws, kCublasLtWsBytes, s) != CUBLAS_STATUS_SUCCESS) {
      return 1e30f;
    }
  }
  cudaEvent_t e0 = nullptr, e1 = nullptr;
  if (cudaEventCreate(&e0) != cudaSuccess || cudaEventCreate(&e1) != cudaSuccess) {
    if (e0) cudaEventDestroy(e0);
    if (e1) cudaEventDestroy(e1);
    return 1e30f;
  }
  float ms = 1e30f;
  if (cudaEventRecord(e0, s) == cudaSuccess) {
    bool ok = true;
    for (int i = 0; i < kTimed; ++i) {
      if (cublasLtMatmul(ctx.handle, desc, &alpha, w_e4m3, la, act_e4m3, lb, &beta, out_bf16, lc,
                         out_bf16, lc, &algo, ctx.ws, kCublasLtWsBytes,
                         s) != CUBLAS_STATUS_SUCCESS) {
        ok = false;
        break;
      }
    }
    if (ok && cudaEventRecord(e1, s) == cudaSuccess && cudaEventSynchronize(e1) == cudaSuccess) {
      float elapsed = 0.0f;
      if (cudaEventElapsedTime(&elapsed, e0, e1) == cudaSuccess) {
        ms = elapsed / static_cast<float>(kTimed);
      }
    }
  }
  cudaEventDestroy(e0);
  cudaEventDestroy(e1);
  return ms;
}
#endif

}  // namespace

void launch_bf16_linear(const void* a_bf16, const void* w_bf16, void* c_bf16, std::uint32_t M,
                        std::uint32_t N, std::uint32_t K, void* stream) {
  if (M == 0 || N == 0 || K == 0) return;
  auto s = static_cast<cudaStream_t>(stream);
  if (M <= 32u && (K % 256u == 0u) && N >= 16u) {
    if (N <= 512u) {
      const std::uint32_t grid = (N + 7u) / 8u;
      launch_pdl(bf16_gemv_m32_bn8, dim3(grid, 1u, 1u), dim3(128u, 1u, 1u), 0u, s,
                 static_cast<const __nv_bfloat16*>(a_bf16),
                 static_cast<const unsigned char*>(w_bf16), static_cast<__nv_bfloat16*>(c_bf16),
                 static_cast<int>(M), static_cast<int>(N), static_cast<int>(K),
                 static_cast<int>(N), 0);
      return;
    }
    const std::uint32_t grid = (N + static_cast<std::uint32_t>(B16G_BN) - 1u) /
                               static_cast<std::uint32_t>(B16G_BN);
    launch_pdl(bf16_gemv_m32, dim3(grid, 1u, 1u), dim3(128u, 1u, 1u), 0u, s,
               static_cast<const __nv_bfloat16*>(a_bf16),
               static_cast<const unsigned char*>(w_bf16), static_cast<__nv_bfloat16*>(c_bf16),
               static_cast<int>(M), static_cast<int>(N), static_cast<int>(K),
               static_cast<int>(N), 0);
    return;
  }
  cublaslt_gemm_nt(a_bf16, w_bf16, c_bf16, CUDA_R_16BF, M, N, K, s);
}

void launch_bf16_linear_f32(const void* a_bf16, const void* w_bf16, float* c_f32, std::uint32_t M,
                            std::uint32_t N, std::uint32_t K, void* stream) {
  if (M == 0 || N == 0 || K == 0) return;
  auto s = static_cast<cudaStream_t>(stream);
  if (M <= 8u) {
    launch_pdl(bf16_gemv_f32_multirow_kernel, dim3((N + 7u) / 8u, 1u, 1u), dim3(256u, 1u, 1u), 0u,
               s, static_cast<const __nv_bfloat16*>(a_bf16),
               static_cast<const __nv_bfloat16*>(w_bf16), c_f32, M, N, K);
    return;
  }
  if (M <= 16u) {
    dim3 grid((N + 7u) / 8u, M, 1u);
    bf16_gemv_f32_kernel<<<grid, 256, 0, s>>>(static_cast<const __nv_bfloat16*>(a_bf16),
                                              static_cast<const __nv_bfloat16*>(w_bf16), c_f32, M,
                                              N, K);
    return;
  }
  cublaslt_gemm_nt(a_bf16, w_bf16, c_f32, CUDA_R_32F, M, N, K, s);
}

void prepare_cublaslt_bf16_shapes(const std::pair<std::uint32_t, std::uint32_t>* bf16_nk,
                                  std::size_t num_bf16,
                                  const std::pair<std::uint32_t, std::uint32_t>* f32_nk,
                                  std::size_t num_f32, std::uint32_t ref_m, void* stream) {
  if (ref_m == 0 || (num_bf16 == 0 && num_f32 == 0)) return;
  auto s = static_cast<cudaStream_t>(stream);
  const auto t0 = std::chrono::steady_clock::now();

  std::uint32_t max_n = 0, max_k = 0;
  for (std::size_t i = 0; i < num_bf16; ++i) {
    max_n = std::max(max_n, bf16_nk[i].first);
    max_k = std::max(max_k, bf16_nk[i].second);
  }
  for (std::size_t i = 0; i < num_f32; ++i) {
    max_n = std::max(max_n, f32_nk[i].first);
    max_k = std::max(max_k, f32_nk[i].second);
  }
  if (max_n == 0 || max_k == 0) return;

  const std::uint32_t top_b = next_pow2_clamped(ref_m, 64u, 4096u);
  std::vector<std::uint32_t> buckets;
  for (std::uint32_t b = 64u; b <= top_b; b <<= 1) buckets.push_back(b);

  const std::size_t a_bytes = static_cast<std::size_t>(top_b) * max_k * 2u;
  const std::size_t w_bytes = static_cast<std::size_t>(max_n) * max_k * 2u;
  const std::size_t c_bytes = static_cast<std::size_t>(top_b) * max_n * 4u;

  void *d_a = nullptr, *d_w = nullptr, *d_c = nullptr;
  if (cudaMalloc(&d_a, a_bytes) != cudaSuccess || cudaMalloc(&d_w, w_bytes) != cudaSuccess ||
      cudaMalloc(&d_c, c_bytes) != cudaSuccess) {
    if (d_a) cudaFree(d_a);
    if (d_w) cudaFree(d_w);
    if (d_c) cudaFree(d_c);
    return;
  }
  cudaMemsetAsync(d_a, 0, a_bytes, s);
  cudaMemsetAsync(d_w, 0, w_bytes, s);
  cudaMemsetAsync(d_c, 0, c_bytes, s);

  std::size_t tuned = 0;
  for (std::size_t i = 0; i < num_bf16; ++i) {
    for (std::uint32_t mb : buckets) {
      cublaslt_gemm_nt(d_a, d_w, d_c, CUDA_R_16BF, mb, bf16_nk[i].first, bf16_nk[i].second, s);
      ++tuned;
    }
  }
  for (std::size_t i = 0; i < num_f32; ++i) {
    for (std::uint32_t mb : buckets) {
      cublaslt_gemm_nt(d_a, d_w, d_c, CUDA_R_32F, mb, f32_nk[i].first, f32_nk[i].second, s);
      ++tuned;
    }
  }
  cudaStreamSynchronize(s);
  cudaFree(d_c);
  cudaFree(d_w);
  cudaFree(d_a);

  const double ms =
      std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
  std::fprintf(stderr,
               "[glitter-sparkqwen] Pre-tuned %zu cuBLASLt BF16/F32 shape buckets in %.1f ms\n",
               tuned, ms);
}

void launch_mxfp8_lt_scale_tile(const std::uint8_t* src_e8m0, std::uint8_t* dst_lt_e8m0,
                                std::uint32_t rows, std::uint32_t K, void* stream) {
  if (rows == 0 || K == 0 || (K % 32u != 0u)) return;
  auto s = static_cast<cudaStream_t>(stream);
  const std::uint32_t inner = K / 32u;
  const std::uint32_t inner_pad = (inner + 3u) & ~3u;
  const std::uint32_t rows_pad = (rows + 127u) & ~127u;
  const std::uint64_t total = static_cast<std::uint64_t>(rows_pad) * inner_pad;
  mxfp8_lt_scale_tile<<<static_cast<std::uint32_t>((total + 255ull) / 256ull), 256, 0, s>>>(
      src_e8m0, dst_lt_e8m0, rows, inner, inner, inner_pad);
}

void launch_mxfp8_quant_act_bf16(const void* a_bf16, std::uint8_t* q_e4m3,
                                 std::uint8_t* sf_lt_e8m0, std::uint32_t M, std::uint32_t K,
                                 void* stream) {
  if (M == 0 || K == 0 || (K % 32u != 0u)) return;
  auto s = static_cast<cudaStream_t>(stream);
  const std::uint32_t inner_pad = ((K / 32u) + 3u) & ~3u;
  const std::uint64_t total = static_cast<std::uint64_t>(M) * (K / 8u);
  mxfp8_quant_act_bf16<<<static_cast<std::uint32_t>((total + 255ull) / 256ull), 256, 0, s>>>(
      static_cast<const __nv_bfloat16*>(a_bf16), q_e4m3, sf_lt_e8m0, M, K, K, inner_pad);
}

void launch_mxfp8_silu_mul_quant_act(const void* gate_bf16, const void* up_bf16,
                                     std::uint8_t* q_e4m3, std::uint8_t* sf_lt_e8m0,
                                     std::uint32_t M, std::uint32_t I, void* stream) {
  if (M == 0 || I == 0 || (I % 32u != 0u)) return;
  auto s = static_cast<cudaStream_t>(stream);
  const std::uint32_t inner_pad = ((I / 32u) + 3u) & ~3u;
  const std::uint64_t total = static_cast<std::uint64_t>(M) * (I / 8u);
  mxfp8_silu_mul_quant_act_sep<<<static_cast<std::uint32_t>((total + 255ull) / 256ull), 256, 0,
                                 s>>>(static_cast<const __nv_bfloat16*>(gate_bf16),
                                      static_cast<const __nv_bfloat16*>(up_bf16), q_e4m3,
                                      sf_lt_e8m0, M, I, inner_pad);
}

bool probe_cublaslt_mxfp8_w8a8() {
#if defined(CUDART_VERSION) && (CUDART_VERSION >= 12080)
  auto& ctx = lt_ctx();
  std::lock_guard<std::mutex> lk(ctx.mu);
  if (ctx.mx_probed) return ctx.mx_supported;
  ctx.mx_probed = true;
  ctx.init_once();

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
  const cublasLtMatmulMatrixScale_t smode = CUBLASLT_MATMUL_MATRIX_SCALE_VEC32_UE8M0;
  const void* dummy_ptr = ctx.ws;
  if (cublasLtMatmulDescCreate(&desc, CUBLAS_COMPUTE_32F, CUDA_R_32F) != CUBLAS_STATUS_SUCCESS ||
      cublasLtMatmulDescSetAttribute(desc, CUBLASLT_MATMUL_DESC_TRANSA, &ta, sizeof(ta)) !=
          CUBLAS_STATUS_SUCCESS ||
      cublasLtMatmulDescSetAttribute(desc, CUBLASLT_MATMUL_DESC_TRANSB, &tb, sizeof(tb)) !=
          CUBLAS_STATUS_SUCCESS ||
      cublasLtMatmulDescSetAttribute(desc, CUBLASLT_MATMUL_DESC_A_SCALE_MODE, &smode,
                                     sizeof(smode)) != CUBLAS_STATUS_SUCCESS ||
      cublasLtMatmulDescSetAttribute(desc, CUBLASLT_MATMUL_DESC_B_SCALE_MODE, &smode,
                                     sizeof(smode)) != CUBLAS_STATUS_SUCCESS ||
      cublasLtMatmulDescSetAttribute(desc, CUBLASLT_MATMUL_DESC_A_SCALE_POINTER, &dummy_ptr,
                                     sizeof(dummy_ptr)) != CUBLAS_STATUS_SUCCESS ||
      cublasLtMatmulDescSetAttribute(desc, CUBLASLT_MATMUL_DESC_B_SCALE_POINTER, &dummy_ptr,
                                     sizeof(dummy_ptr)) != CUBLAS_STATUS_SUCCESS ||
      cublasLtMatrixLayoutCreate(&la, CUDA_R_8F_E4M3, 2048, 2048, 2048) != CUBLAS_STATUS_SUCCESS ||
      cublasLtMatrixLayoutCreate(&lb, CUDA_R_8F_E4M3, 2048, 512, 2048) != CUBLAS_STATUS_SUCCESS ||
      cublasLtMatrixLayoutCreate(&lc, CUDA_R_16BF, 2048, 512, 2048) != CUBLAS_STATUS_SUCCESS ||
      cublasLtMatmulPreferenceCreate(&pref) != CUBLAS_STATUS_SUCCESS) {
    cleanup();
    return false;
  }
  const std::size_t ws_lim = kCublasLtWsBytes;
  cublasLtMatmulPreferenceSetAttribute(pref, CUBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES, &ws_lim,
                                       sizeof(ws_lim));
  cublasLtMatmulHeuristicResult_t heur{};
  int ret = 0;
  ctx.mx_supported =
      (cublasLtMatmulAlgoGetHeuristic(ctx.handle, desc, la, lb, lc, lc, pref, 1, &heur, &ret) ==
           CUBLAS_STATUS_SUCCESS &&
       ret > 0);
  cleanup();
  return ctx.mx_supported;
#else
  return false;
#endif
}

bool launch_mxfp8_w8a8_gemm(const std::uint8_t* act_e4m3, const std::uint8_t* act_sf_lt,
                            const std::uint8_t* w_e4m3, const std::uint8_t* w_sf_lt, void* out_bf16,
                            std::uint32_t M, std::uint32_t N, std::uint32_t K, void* stream) {
#if defined(CUDART_VERSION) && (CUDART_VERSION >= 12080)
  if (M == 0 || N == 0 || K == 0 || (K % 32u != 0u) || act_e4m3 == nullptr ||
      act_sf_lt == nullptr || w_e4m3 == nullptr || w_sf_lt == nullptr) {
    return false;
  }
  auto s = static_cast<cudaStream_t>(stream);
  auto& ctx = lt_ctx();
  std::lock_guard<std::mutex> lk(ctx.mu);
  ctx.init_once();

  cublasLtMatmulDesc_t desc = nullptr;
  cublasLtMatrixLayout_t la = nullptr, lb = nullptr, lc = nullptr;
  auto cleanup = [&]() {
    if (lc) cublasLtMatrixLayoutDestroy(lc);
    if (lb) cublasLtMatrixLayoutDestroy(lb);
    if (la) cublasLtMatrixLayoutDestroy(la);
    if (desc) cublasLtMatmulDescDestroy(desc);
  };

  const cublasOperation_t ta = CUBLAS_OP_T;
  const cublasOperation_t tb = CUBLAS_OP_N;
  const cublasLtMatmulMatrixScale_t smode = CUBLASLT_MATMUL_MATRIX_SCALE_VEC32_UE8M0;
  const void* a_sc = w_sf_lt;
  const void* b_sc = act_sf_lt;

  if (cublasLtMatmulDescCreate(&desc, CUBLAS_COMPUTE_32F, CUDA_R_32F) != CUBLAS_STATUS_SUCCESS ||
      cublasLtMatmulDescSetAttribute(desc, CUBLASLT_MATMUL_DESC_TRANSA, &ta, sizeof(ta)) !=
          CUBLAS_STATUS_SUCCESS ||
      cublasLtMatmulDescSetAttribute(desc, CUBLASLT_MATMUL_DESC_TRANSB, &tb, sizeof(tb)) !=
          CUBLAS_STATUS_SUCCESS ||
      cublasLtMatmulDescSetAttribute(desc, CUBLASLT_MATMUL_DESC_A_SCALE_MODE, &smode,
                                     sizeof(smode)) != CUBLAS_STATUS_SUCCESS ||
      cublasLtMatmulDescSetAttribute(desc, CUBLASLT_MATMUL_DESC_B_SCALE_MODE, &smode,
                                     sizeof(smode)) != CUBLAS_STATUS_SUCCESS ||
      cublasLtMatmulDescSetAttribute(desc, CUBLASLT_MATMUL_DESC_A_SCALE_POINTER, &a_sc,
                                     sizeof(a_sc)) != CUBLAS_STATUS_SUCCESS ||
      cublasLtMatmulDescSetAttribute(desc, CUBLASLT_MATMUL_DESC_B_SCALE_POINTER, &b_sc,
                                     sizeof(b_sc)) != CUBLAS_STATUS_SUCCESS ||
      cublasLtMatrixLayoutCreate(&la, CUDA_R_8F_E4M3, K, N, K) != CUBLAS_STATUS_SUCCESS ||
      cublasLtMatrixLayoutCreate(&lb, CUDA_R_8F_E4M3, K, M, K) != CUBLAS_STATUS_SUCCESS ||
      cublasLtMatrixLayoutCreate(&lc, CUDA_R_16BF, N, M, N) != CUBLAS_STATUS_SUCCESS) {
    cleanup();
    return false;
  }

  // Power-of-two row bucket cache (matching Atlas mx_algo.rs: 64..4096) with timed selection
  // over up to 16 in-order candidates (cuBLASLt's #1 heuristic is 2-3x slower on some GB10 shapes!).
  const std::uint32_t mb = next_pow2_clamped(M, 64u, 4096u);
  const std::uint64_t key = make_algo_key(2u, mb, N, K);
  cublasLtMatmulAlgo_t algo{};
  bool have_algo = false;
  auto it = ctx.mx_algo_cache.find(key);
  if (it != ctx.mx_algo_cache.end()) {
    cublasLtMatmulHeuristicResult_t chk{};
    if (cublasLtMatmulAlgoCheck(ctx.handle, desc, la, lb, lc, lc, &it->second.algo, &chk) ==
            CUBLAS_STATUS_SUCCESS &&
        chk.workspaceSize <= kCublasLtWsBytes) {
      algo = it->second.algo;
      have_algo = true;
    }
  }
  if (!have_algo) {
    cublasLtMatmulPreference_t pref = nullptr;
    if (cublasLtMatmulPreferenceCreate(&pref) == CUBLAS_STATUS_SUCCESS) {
      const std::size_t ws_lim = kCublasLtWsBytes;
      cublasLtMatmulPreferenceSetAttribute(pref, CUBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES, &ws_lim,
                                           sizeof(ws_lim));
      const std::uint32_t red_none = CUBLASLT_REDUCTION_SCHEME_NONE;
      cublasLtMatmulPreferenceSetAttribute(pref, CUBLASLT_MATMUL_PREF_REDUCTION_SCHEME_MASK,
                                           &red_none, sizeof(red_none));
      cublasLtMatmulHeuristicResult_t heurs[kMxMaxCandidates]{};
      int ret = 0;
      cublasStatus_t hs = cublasLtMatmulAlgoGetHeuristic(ctx.handle, desc, la, lb, lc, lc, pref,
                                                         kMxMaxCandidates, heurs, &ret);
      if (hs != CUBLAS_STATUS_SUCCESS || ret <= 0) {
        // Fallback without reduction mask if cuBLASLt offers no masked candidates.
        const std::uint32_t red_any = CUBLASLT_REDUCTION_SCHEME_MASK;
        cublasLtMatmulPreferenceSetAttribute(pref, CUBLASLT_MATMUL_PREF_REDUCTION_SCHEME_MASK,
                                             &red_any, sizeof(red_any));
        ret = 0;
        hs = cublasLtMatmulAlgoGetHeuristic(ctx.handle, desc, la, lb, lc, lc, pref,
                                            kMxMaxCandidates, heurs, &ret);
      }
      if (hs == CUBLAS_STATUS_SUCCESS && ret > 0) {
        cublasLtMatmulAlgo_t fit[kMxMaxCandidates]{};
        int n_fit = 0;
        for (int i = 0; i < ret && n_fit < kMxMaxCandidates; ++i) {
          cublasLtMatmulHeuristicResult_t chk{};
          if (mx_algo_is_in_order(heurs[i].algo) &&
              cublasLtMatmulAlgoCheck(ctx.handle, desc, la, lb, lc, lc, &heurs[i].algo, &chk) ==
                  CUBLAS_STATUS_SUCCESS &&
              chk.workspaceSize <= kCublasLtWsBytes) {
            fit[n_fit++] = heurs[i].algo;
          }
        }
        if (n_fit == 0) {
          fit[n_fit++] = heurs[0].algo;
        }
        cudaStreamCaptureStatus cap = cudaStreamCaptureStatusNone;
        const bool can_time = (n_fit > 1) &&
                              (cudaStreamIsCapturing(s, &cap) == cudaSuccess) &&
                              (cap == cudaStreamCaptureStatusNone);
        int best_idx = 0;
        if (can_time) {
          float best_ms = 1e30f;
          for (int i = 0; i < n_fit; ++i) {
            const float t_ms =
                time_mx_algo_ms(ctx, desc, la, lb, lc, fit[i], w_e4m3, act_e4m3, out_bf16, s);
            if (t_ms < best_ms) {
              best_ms = t_ms;
              best_idx = i;
            }
          }
        }
        algo = fit[best_idx];
        have_algo = true;
        ctx.mx_algo_cache[key] = NamedLtAlgo{algo};
      }
      cublasLtMatmulPreferenceDestroy(pref);
    }
  }

  bool ok = false;
  if (have_algo) {
    const float alpha = 1.0f;
    const float beta = 0.0f;
    ok = (cublasLtMatmul(ctx.handle, desc, &alpha, w_e4m3, la, act_e4m3, lb, &beta, out_bf16, lc,
                         out_bf16, lc, &algo, ctx.ws, kCublasLtWsBytes, s) ==
          CUBLAS_STATUS_SUCCESS);
  }
  cleanup();
  return ok;
#else
  (void)act_e4m3;
  (void)act_sf_lt;
  (void)w_e4m3;
  (void)w_sf_lt;
  (void)out_bf16;
  (void)M;
  (void)N;
  (void)K;
  (void)stream;
  return false;
#endif
}

void prepare_cublaslt_mxfp8_shapes(const std::pair<std::uint32_t, std::uint32_t>* nk_shapes,
                                   std::size_t num_shapes, std::uint32_t ref_m, void* stream) {
#if defined(CUDART_VERSION) && (CUDART_VERSION >= 12080)
  if (!nk_shapes || num_shapes == 0 || ref_m == 0 || !probe_cublaslt_mxfp8_w8a8()) return;
  auto s = static_cast<cudaStream_t>(stream);
  const auto t0 = std::chrono::steady_clock::now();

  std::uint32_t max_n = 0, max_k = 0;
  for (std::size_t i = 0; i < num_shapes; ++i) {
    max_n = std::max(max_n, nk_shapes[i].first);
    max_k = std::max(max_k, nk_shapes[i].second);
  }
  if (max_n == 0 || max_k == 0) return;

  std::vector<std::uint32_t> buckets;
  const std::uint32_t top_b = next_pow2_clamped(ref_m, 64u, 4096u);
  for (std::uint32_t b = 64u; b <= top_b; b <<= 1) {
    buckets.push_back(b);
  }

  const std::size_t act_bytes = static_cast<std::size_t>(top_b) * max_k;
  const std::size_t act_sf_bytes = mxfp8_lt_scale_bytes(top_b, max_k);
  const std::size_t w_bytes = static_cast<std::size_t>(max_n) * max_k;
  const std::size_t w_sf_bytes = mxfp8_lt_scale_bytes(max_n, max_k);
  const std::size_t out_bytes = static_cast<std::size_t>(top_b) * max_n * 2u;

  std::uint8_t *d_act = nullptr, *d_act_sf = nullptr, *d_w = nullptr, *d_w_sf = nullptr;
  void* d_out = nullptr;
  if (cudaMalloc(&d_act, act_bytes) != cudaSuccess ||
      cudaMalloc(&d_act_sf, act_sf_bytes) != cudaSuccess ||
      cudaMalloc(&d_w, w_bytes) != cudaSuccess ||
      cudaMalloc(&d_w_sf, w_sf_bytes) != cudaSuccess ||
      cudaMalloc(&d_out, out_bytes) != cudaSuccess) {
    if (d_act) cudaFree(d_act);
    if (d_act_sf) cudaFree(d_act_sf);
    if (d_w) cudaFree(d_w);
    if (d_w_sf) cudaFree(d_w_sf);
    if (d_out) cudaFree(d_out);
    return;
  }
  cudaMemsetAsync(d_act, 0, act_bytes, s);
  cudaMemsetAsync(d_act_sf, 127, act_sf_bytes, s);
  cudaMemsetAsync(d_w, 0, w_bytes, s);
  cudaMemsetAsync(d_w_sf, 127, w_sf_bytes, s);
  cudaMemsetAsync(d_out, 0, out_bytes, s);

  std::size_t tuned = 0;
  for (std::size_t i = 0; i < num_shapes; ++i) {
    const std::uint32_t N = nk_shapes[i].first;
    const std::uint32_t K = nk_shapes[i].second;
    if (N == 0 || K == 0 || (K % 32u) != 0u) continue;
    for (std::uint32_t mb : buckets) {
      if (launch_mxfp8_w8a8_gemm(d_act, d_act_sf, d_w, d_w_sf, d_out, mb, N, K, stream)) {
        ++tuned;
      }
    }
  }
  cudaStreamSynchronize(s);
  cudaFree(d_out);
  cudaFree(d_w_sf);
  cudaFree(d_w);
  cudaFree(d_act_sf);
  cudaFree(d_act);

  const double ms =
      std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
  std::fprintf(stderr,
               "[glitter-sparkqwen] Pre-tuned %zu cuBLASLt MXFP8 W8A8 shape buckets in %.1f ms\n",
               tuned, ms);
#else
  (void)nk_shapes;
  (void)num_shapes;
  (void)ref_m;
  (void)stream;
#endif
}

void launch_mxfp8_linear(const void* a_bf16, const std::uint8_t* w_e4m3,
                         const std::uint8_t* s_e8m0, void* c_bf16, void* w_bf16_scratch,
                         std::uint32_t M, std::uint32_t N, std::uint32_t K, void* stream,
                         const std::uint8_t* w_sf_lt, const std::uint8_t* act_e4m3,
                         const std::uint8_t* act_sf_lt) {
  if (M == 0 || N == 0 || K == 0) return;
  auto s = static_cast<cudaStream_t>(stream);

  // Small-M decode / DFlash2 verify: SM121 Tensor-Core BF16-MMA MXFP8 GEMV + PDL L2 touch!
  if (M <= 32u && (K % 32u == 0u)) {
    const std::uint32_t grid = (N + 15u) / 16u;
    const std::uint32_t touch_rows = pdl_enabled() ? std::min(N, 512u) : 0u;
    const std::uint32_t touch_ctas = pdl_enabled() ? 96u : 0u;
    if (M <= 8u) {
      launch_pdl(mxfp8_gemv_tc8_touch, dim3(grid, 1u, 1u), dim3(MX_WARPS * MX_WARP, 1u, 1u), 0u, s,
                 static_cast<const __nv_bfloat16*>(a_bf16), w_e4m3, s_e8m0,
                 static_cast<__nv_bfloat16*>(c_bf16), M, N, K, N, touch_rows, touch_ctas);
    } else if (M <= 16u) {
      launch_pdl(mxfp8_gemv_tc16_touch, dim3(grid, 1u, 1u), dim3(MX_WARPS * MX_WARP, 1u, 1u), 0u, s,
                 static_cast<const __nv_bfloat16*>(a_bf16), w_e4m3, s_e8m0,
                 static_cast<__nv_bfloat16*>(c_bf16), M, N, K, N, touch_rows, touch_ctas);
    } else {
      launch_pdl(mxfp8_gemv_tc32_touch, dim3(grid, 1u, 1u), dim3(MX_WARPS * MX_WARP, 1u, 1u), 0u, s,
                 static_cast<const __nv_bfloat16*>(a_bf16), w_e4m3, s_e8m0,
                 static_cast<__nv_bfloat16*>(c_bf16), M, N, K, N, touch_rows, touch_ctas);
    }
    return;
  }

  // Prefill (M > 32): native SM120/SM121 W8A8 MXFP8 cuBLASLt (~150-172 TFLOPS!) when available.
  if (w_sf_lt != nullptr && act_e4m3 != nullptr && act_sf_lt != nullptr && (K % 32u == 0u)) {
    if (launch_mxfp8_w8a8_gemm(act_e4m3, act_sf_lt, w_e4m3, w_sf_lt, c_bf16, M, N, K, stream)) {
      return;
    }
  }

  // Exact fallback: E4M3 * 2^(S-127) -> BF16 into shared staging buffer, then cuBLASLt BF16 GEMM.
  const std::uint64_t chunks = static_cast<std::uint64_t>(N) * (K / 16u);
  const std::uint32_t dgrid = static_cast<std::uint32_t>((chunks + 255ull) / 256ull);
  mxfp8_proj_dequant<<<dgrid, 256, 0, s>>>(w_e4m3, s_e8m0,
                                           static_cast<__nv_bfloat16*>(w_bf16_scratch), N, K);
  cublaslt_gemm_nt(a_bf16, w_bf16_scratch, c_bf16, CUDA_R_16BF, M, N, K, s);
}

void launch_mxfp8_linear_multi(const void* a_bf16, const std::uint8_t* w0, const std::uint8_t* s0,
                               void* c0, std::uint32_t N0, const std::uint8_t* w1,
                               const std::uint8_t* s1, void* c1, std::uint32_t N1,
                               const std::uint8_t* w2, const std::uint8_t* s2, void* c2,
                               std::uint32_t N2, std::uint32_t M, std::uint32_t K, void* stream) {
  if (M == 0 || K == 0 || (N0 == 0 && N1 == 0 && N2 == 0)) return;
  auto s = static_cast<cudaStream_t>(stream);
  const std::uint32_t grid = (N0 + 15u) / 16u + (N1 + 15u) / 16u + (N2 + 15u) / 16u;
  const std::uint32_t touch_rows = pdl_enabled() ? 512u : 0u;
  const std::uint32_t touch_ctas = pdl_enabled() ? 96u : 0u;
  if (M <= 8u) {
    launch_pdl(mxfp8_gemv_tc8_multi, dim3(grid, 1u, 1u), dim3(MX_WARPS * MX_WARP, 1u, 1u), 0u, s,
               static_cast<const __nv_bfloat16*>(a_bf16), w0, s0, static_cast<__nv_bfloat16*>(c0),
               N0, w1, s1, static_cast<__nv_bfloat16*>(c1), N1, w2, s2,
               static_cast<__nv_bfloat16*>(c2), N2, M, K, touch_rows, touch_ctas);
  } else if (M <= 16u) {
    launch_pdl(mxfp8_gemv_tc16_multi, dim3(grid, 1u, 1u), dim3(MX_WARPS * MX_WARP, 1u, 1u), 0u, s,
               static_cast<const __nv_bfloat16*>(a_bf16), w0, s0, static_cast<__nv_bfloat16*>(c0),
               N0, w1, s1, static_cast<__nv_bfloat16*>(c1), N1, w2, s2,
               static_cast<__nv_bfloat16*>(c2), N2, M, K, touch_rows, touch_ctas);
  } else {
    launch_pdl(mxfp8_gemv_tc32_multi, dim3(grid, 1u, 1u), dim3(MX_WARPS * MX_WARP, 1u, 1u), 0u, s,
               static_cast<const __nv_bfloat16*>(a_bf16), w0, s0, static_cast<__nv_bfloat16*>(c0),
               N0, w1, s1, static_cast<__nv_bfloat16*>(c1), N1, w2, s2,
               static_cast<__nv_bfloat16*>(c2), N2, M, K, touch_rows, touch_ctas);
  }
}

template <int NT>
__global__ void __launch_bounds__(MX_WARPS * MX_WARP) mxfp8_gemv_tc_quad_kernel(
    const __nv_bfloat16* __restrict__ A, const unsigned char* __restrict__ W0,
    const unsigned char* __restrict__ S0, __nv_bfloat16* C0, unsigned int N0,
    const unsigned char* __restrict__ W1, const unsigned char* __restrict__ S1, __nv_bfloat16* C1,
    unsigned int N1, const unsigned char* __restrict__ W2, const unsigned char* __restrict__ S2,
    __nv_bfloat16* C2, unsigned int N2, const unsigned char* __restrict__ W3,
    const unsigned char* __restrict__ S3, __nv_bfloat16* C3, unsigned int N3, unsigned int M,
    unsigned int K) {
  atlas_pdl_enter();
  const unsigned int b0 = (N0 + 15u) / 16u;
  const unsigned int b1 = (N1 + 15u) / 16u;
  const unsigned int b2 = (N2 + 15u) / 16u;
  const unsigned int b = blockIdx.x;
  if (b < b0) {
    mxfp8_gemv_tc_cta<NT, false, false, false>(A, W0, S0, C0, M, N0, K, K, N0, b);
  } else if (b < b0 + b1) {
    mxfp8_gemv_tc_cta<NT, false, false, false>(A, W1, S1, C1, M, N1, K, K, N1, b - b0);
  } else if (b < b0 + b1 + b2) {
    mxfp8_gemv_tc_cta<NT, false, false, false>(A, W2, S2, C2, M, N2, K, K, N2, b - b0 - b1);
  } else {
    mxfp8_gemv_tc_cta<NT, false, false, false>(A, W3, S3, C3, M, N3, K, K, N3, b - b0 - b1 - b2);
  }
}

void launch_mxfp8_linear_quad(const void* a_bf16, const std::uint8_t* w0, const std::uint8_t* s0,
                              void* c0, std::uint32_t N0, const std::uint8_t* w1,
                              const std::uint8_t* s1, void* c1, std::uint32_t N1,
                              const std::uint8_t* w2, const std::uint8_t* s2, void* c2,
                              std::uint32_t N2, const std::uint8_t* w3, const std::uint8_t* s3,
                              void* c3, std::uint32_t N3, std::uint32_t M, std::uint32_t K,
                              void* stream) {
  if (M == 0 || K == 0 || (N0 == 0 && N1 == 0 && N2 == 0 && N3 == 0)) return;
  auto s = static_cast<cudaStream_t>(stream);
  const std::uint32_t grid =
      (N0 + 15u) / 16u + (N1 + 15u) / 16u + (N2 + 15u) / 16u + (N3 + 15u) / 16u;
  if (M <= 8u) {
    launch_pdl(mxfp8_gemv_tc_quad_kernel<1>, dim3(grid, 1u, 1u), dim3(MX_WARPS * MX_WARP, 1u, 1u),
               0u, s, static_cast<const __nv_bfloat16*>(a_bf16), w0, s0,
               static_cast<__nv_bfloat16*>(c0), N0, w1, s1, static_cast<__nv_bfloat16*>(c1), N1, w2,
               s2, static_cast<__nv_bfloat16*>(c2), N2, w3, s3, static_cast<__nv_bfloat16*>(c3), N3,
               M, K);
  } else if (M <= 16u) {
    launch_pdl(mxfp8_gemv_tc_quad_kernel<2>, dim3(grid, 1u, 1u), dim3(MX_WARPS * MX_WARP, 1u, 1u),
               0u, s, static_cast<const __nv_bfloat16*>(a_bf16), w0, s0,
               static_cast<__nv_bfloat16*>(c0), N0, w1, s1, static_cast<__nv_bfloat16*>(c1), N1, w2,
               s2, static_cast<__nv_bfloat16*>(c2), N2, w3, s3, static_cast<__nv_bfloat16*>(c3), N3,
               M, K);
  } else {
    launch_pdl(mxfp8_gemv_tc_quad_kernel<4>, dim3(grid, 1u, 1u), dim3(MX_WARPS * MX_WARP, 1u, 1u),
               0u, s, static_cast<const __nv_bfloat16*>(a_bf16), w0, s0,
               static_cast<__nv_bfloat16*>(c0), N0, w1, s1, static_cast<__nv_bfloat16*>(c1), N1, w2,
               s2, static_cast<__nv_bfloat16*>(c2), N2, w3, s3, static_cast<__nv_bfloat16*>(c3), N3,
               M, K);
  }
}

template <int NT>
__global__ void __launch_bounds__(MX_WARPS * MX_WARP) mxfp8_gemv_tc_swiglu_sep_kernel(
    const __nv_bfloat16* __restrict__ A, const unsigned char* __restrict__ W_gate,
    const unsigned char* __restrict__ S_gate, const unsigned char* __restrict__ W_up,
    const unsigned char* __restrict__ S_up, __nv_bfloat16* __restrict__ C, unsigned int M,
    unsigned int N, unsigned int K) {
  atlas_pdl_enter();
  mxfp8_gemv_tc_cta<NT, false, false, true>(A, W_gate, S_gate, C, M, N, K, K, N, blockIdx.x, 0u,
                                            W_up, S_up);
}

void launch_mxfp8_swiglu_sep(const void* a_bf16, const std::uint8_t* w_gate,
                             const std::uint8_t* s_gate, const std::uint8_t* w_up,
                             const std::uint8_t* s_up, void* out_bf16, std::uint32_t M,
                             std::uint32_t N, std::uint32_t K, void* stream) {
  if (M == 0 || N == 0 || K == 0) return;
  auto s = static_cast<cudaStream_t>(stream);
  const std::uint32_t grid = (N + 7u) / 8u;
  if (M <= 8u) {
    launch_pdl(mxfp8_gemv_tc_swiglu_sep_kernel<1>, dim3(grid, 1u, 1u),
               dim3(MX_WARPS * MX_WARP, 1u, 1u), 0u, s, static_cast<const __nv_bfloat16*>(a_bf16),
               w_gate, s_gate, w_up, s_up, static_cast<__nv_bfloat16*>(out_bf16), M, N, K);
  } else if (M <= 16u) {
    launch_pdl(mxfp8_gemv_tc_swiglu_sep_kernel<2>, dim3(grid, 1u, 1u),
               dim3(MX_WARPS * MX_WARP, 1u, 1u), 0u, s, static_cast<const __nv_bfloat16*>(a_bf16),
               w_gate, s_gate, w_up, s_up, static_cast<__nv_bfloat16*>(out_bf16), M, N, K);
  } else {
    launch_pdl(mxfp8_gemv_tc_swiglu_sep_kernel<4>, dim3(grid, 1u, 1u),
               dim3(MX_WARPS * MX_WARP, 1u, 1u), 0u, s, static_cast<const __nv_bfloat16*>(a_bf16),
               w_gate, s_gate, w_up, s_up, static_cast<__nv_bfloat16*>(out_bf16), M, N, K);
  }
}

template <int NT>
__global__ void __launch_bounds__(MX_WARPS * MX_WARP) mxfp8_gemv_tc_pair_strided_kernel(
    const __nv_bfloat16* __restrict__ A, const unsigned char* __restrict__ W0,
    const unsigned char* __restrict__ S0, __nv_bfloat16* C0, unsigned int N0,
    const unsigned char* __restrict__ W1, const unsigned char* __restrict__ S1, __nv_bfloat16* C1,
    unsigned int N1, unsigned int M, unsigned int K, unsigned int out_stride,
    unsigned int touch_rows, unsigned int touch_ctas) {
  atlas_pdl_enter_touch_tri({W0, K, K}, {S0, K / 32u, K / 32u}, {W1, K, K}, {S1, K / 32u, K / 32u},
                            {nullptr, 0u, 0u}, {nullptr, 0u, 0u},
                            mx_multi_touch_rows(touch_rows, N0, N1, 0u),
                            mx_multi_role(N0, N1, 0u, touch_ctas));
  const unsigned int b0 = (N0 + 15u) / 16u;
  const unsigned int b = blockIdx.x;
  if (b < b0) {
    mxfp8_gemv_tc_cta<NT, false, false, false>(A, W0, S0, C0, M, N0, K, K, out_stride, b);
  } else {
    mxfp8_gemv_tc_cta<NT, false, false, false>(A, W1, S1, C1, M, N1, K, K, out_stride, b - b0);
  }
}

void launch_mxfp8_linear_pair_strided(const void* a_bf16, const std::uint8_t* w0,
                                      const std::uint8_t* s0, void* c0, std::uint32_t N0,
                                      const std::uint8_t* w1, const std::uint8_t* s1, void* c1,
                                      std::uint32_t N1, std::uint32_t M, std::uint32_t K,
                                      std::uint32_t out_stride, void* stream) {
  if (M == 0 || K == 0 || (N0 == 0 && N1 == 0)) return;
  auto s = static_cast<cudaStream_t>(stream);
  const std::uint32_t grid = (N0 + 15u) / 16u + (N1 + 15u) / 16u;
  const std::uint32_t touch_rows = pdl_enabled() ? 512u : 0u;
  const std::uint32_t touch_ctas = pdl_enabled() ? 96u : 0u;
  if (M <= 8u) {
    launch_pdl(mxfp8_gemv_tc_pair_strided_kernel<1>, dim3(grid, 1u, 1u),
               dim3(MX_WARPS * MX_WARP, 1u, 1u), 0u, s, static_cast<const __nv_bfloat16*>(a_bf16),
               w0, s0, static_cast<__nv_bfloat16*>(c0), N0, w1, s1, static_cast<__nv_bfloat16*>(c1),
               N1, M, K, out_stride, touch_rows, touch_ctas);
  } else if (M <= 16u) {
    launch_pdl(mxfp8_gemv_tc_pair_strided_kernel<2>, dim3(grid, 1u, 1u),
               dim3(MX_WARPS * MX_WARP, 1u, 1u), 0u, s, static_cast<const __nv_bfloat16*>(a_bf16),
               w0, s0, static_cast<__nv_bfloat16*>(c0), N0, w1, s1, static_cast<__nv_bfloat16*>(c1),
               N1, M, K, out_stride, touch_rows, touch_ctas);
  } else {
    launch_pdl(mxfp8_gemv_tc_pair_strided_kernel<4>, dim3(grid, 1u, 1u),
               dim3(MX_WARPS * MX_WARP, 1u, 1u), 0u, s, static_cast<const __nv_bfloat16*>(a_bf16),
               w0, s0, static_cast<__nv_bfloat16*>(c0), N0, w1, s1, static_cast<__nv_bfloat16*>(c1),
               N1, M, K, out_stride, touch_rows, touch_ctas);
  }
}

void launch_fp8_linear_bf16(const void* a_bf16, const void* w_fp8, const float* row_scale_f32,
                            void* c_bf16, std::uint32_t M, std::uint32_t N, std::uint32_t K,
                            void* stream) {
  if (M == 0 || N == 0 || K == 0) return;
  auto s = static_cast<cudaStream_t>(stream);
  const auto* a = static_cast<const __nv_bfloat16*>(a_bf16);
  const auto* w8 = static_cast<const unsigned char*>(w_fp8);
  const auto* rs = reinterpret_cast<const unsigned char*>(row_scale_f32);
  auto* out = static_cast<__nv_bfloat16*>(c_bf16);

  std::uint32_t done = 0;
  while (done < M) {
    const std::uint32_t rem = M - done;
    const std::uint32_t step = std::min(rem, 128u);
    const __nv_bfloat16* a_sub = a + static_cast<std::size_t>(done) * K;
    __nv_bfloat16* out_sub = out + static_cast<std::size_t>(done) * N;
    if (step <= 16u) {
      launch_pdl(fp8_gemv_m16, dim3((N + 15u) / 16u, 1u, 1u), dim3(128u, 1u, 1u), 0u, s, a_sub, w8,
                 rs, out_sub, static_cast<int>(step), static_cast<int>(N), static_cast<int>(K));
    } else if (step <= 32u) {
      launch_pdl(fp8_gemv_m32, dim3((N + 15u) / 16u, 1u, 1u), dim3(128u, 1u, 1u), 0u, s, a_sub, w8,
                 rs, out_sub, static_cast<int>(step), static_cast<int>(N), static_cast<int>(K));
    } else if (step <= 64u) {
      launch_pdl(fp8_gemv_m64, dim3((N + 15u) / 16u, 1u, 1u), dim3(128u, 1u, 1u), 0u, s, a_sub, w8,
                 rs, out_sub, static_cast<int>(step), static_cast<int>(N), static_cast<int>(K));
    } else {
      launch_pdl(fp8_gemv_m128, dim3((N + 7u) / 8u, 1u, 1u), dim3(128u, 1u, 1u), 0u, s, a_sub, w8,
                 rs, out_sub, static_cast<int>(step), static_cast<int>(N), static_cast<int>(K));
    }
    done += step;
  }
}

void launch_lm_head(const void* a_bf16, const void* w_ptr, const float* row_scale_f32, bool is_fp8,
                    void* logits_bf16, std::uint32_t M, std::uint32_t vocab_size,
                    std::uint32_t hidden_size, void* stream) {
  if (M == 0 || vocab_size == 0 || hidden_size == 0) return;
  if (!is_fp8) {
    launch_bf16_linear(a_bf16, w_ptr, logits_bf16, M, vocab_size, hidden_size, stream);
    return;
  }
  launch_fp8_linear_bf16(a_bf16, w_ptr, row_scale_f32, logits_bf16, M, vocab_size, hidden_size,
                         stream);
}

void launch_lm_head_q2_quantize(const void* w_ptr, const float* row_scale_f32, bool is_fp8,
                                std::uint32_t* codes_u32, void* scales_h2, std::uint32_t vocab_size,
                                std::uint32_t hidden_size, void* stream) {
  if (vocab_size == 0 || hidden_size == 0 || (hidden_size % 32u) != 0u) return;
  auto s = static_cast<cudaStream_t>(stream);
  const std::uint32_t ntiles = (vocab_size + 15u) >> 4;
  const std::uint32_t G = hidden_size >> 5;
  dim3 grid(ntiles, G, 1u);
  if (is_fp8) {
    lm_head_q2_quantize_fp8<<<grid, 32u, 0, s>>>(static_cast<const unsigned char*>(w_ptr),
                                                 row_scale_f32, codes_u32,
                                                 static_cast<__half2*>(scales_h2), vocab_size,
                                                 hidden_size);
  } else {
    lm_head_q2_quantize<<<grid, 32u, 0, s>>>(static_cast<const __nv_bfloat16*>(w_ptr), codes_u32,
                                             static_cast<__half2*>(scales_h2), vocab_size,
                                             hidden_size);
  }
}

void launch_lm_head_q2_exact(const void* a_bf16, const void* w_ptr, const float* row_scale_f32,
                             bool is_fp8, const std::uint32_t* q2_codes, const void* q2_scales_h2,
                             int* row_max_i32, std::uint32_t* cand_count_u32,
                             std::uint32_t* cand_ids_u32, void* logits_bf16, std::uint32_t M,
                             std::uint32_t vocab_size, std::uint32_t hidden_size, void* stream) {
  if (M == 0 || vocab_size == 0 || hidden_size == 0) return;
  if (M > 16u || (hidden_size % 512u) != 0u || hidden_size > 2560u || q2_codes == nullptr ||
      q2_scales_h2 == nullptr) {
    launch_lm_head(a_bf16, w_ptr, row_scale_f32, is_fp8, logits_bf16, M, vocab_size, hidden_size,
                   stream);
    return;
  }
  auto s = static_cast<cudaStream_t>(stream);
  const std::uint32_t ntiles = (vocab_size + 15u) >> 4;
  const std::uint32_t screen_blocks = (ntiles + 7u) >> 3;
  const std::uint32_t filter_blocks = (vocab_size + 2047u) >> 11;

  launch_pdl(lm_head_q2_init, dim3(1u, 1u, 1u), dim3(64u, 1u, 1u), 0u, s, row_max_i32,
             cand_count_u32, M);
  launch_pdl(lm_head_q2_screen, dim3(screen_blocks, 1u, 1u), dim3(256u, 1u, 1u), 0u, s,
             static_cast<const __nv_bfloat16*>(a_bf16), q2_codes,
             static_cast<const __half2*>(q2_scales_h2), static_cast<__nv_bfloat16*>(logits_bf16),
             row_max_i32, M, vocab_size, hidden_size, vocab_size);
  launch_pdl(lm_head_q2_filter, dim3(filter_blocks, M, 1u), dim3(256u, 1u, 1u), 0u, s,
             static_cast<const __nv_bfloat16*>(logits_bf16), row_max_i32, cand_count_u32,
             cand_ids_u32, vocab_size, vocab_size);
  if (is_fp8) {
    launch_pdl(lm_head_q2_refine_fp8, dim3(64u, M, 1u), dim3(256u, 1u, 1u), 0u, s,
               static_cast<const __nv_bfloat16*>(a_bf16), static_cast<const unsigned char*>(w_ptr),
               row_scale_f32, cand_count_u32, cand_ids_u32,
               static_cast<__nv_bfloat16*>(logits_bf16), hidden_size, vocab_size);
  } else {
    launch_pdl(lm_head_q2_refine_bf16, dim3(64u, M, 1u), dim3(256u, 1u, 1u), 0u, s,
               static_cast<const __nv_bfloat16*>(a_bf16), static_cast<const __nv_bfloat16*>(w_ptr),
               cand_count_u32, cand_ids_u32, static_cast<__nv_bfloat16*>(logits_bf16), hidden_size,
               vocab_size);
  }
}

}  // namespace glitter::sparkqwen
