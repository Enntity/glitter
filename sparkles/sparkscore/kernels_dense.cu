// SPDX-License-Identifier: Apache-2.0
#include "kernels_sparkscore.hpp"

#include <cublasLt.h>
#include <cuda_bf16.h>
#include <cuda_fp8.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cstdio>
#include <limits>
#include <mutex>
#include <utility>
#include <vector>

#include "kernels/pdl_launch.cuh"
#include "kernels/dense_bf16mma_prefill.cu"

namespace glitter::sparkscore {

namespace {

constexpr std::uint32_t kLowpRows = 128;
constexpr std::uint32_t kWsTileRows = 144;
constexpr std::uint32_t kGateUpFeat = 128;
constexpr std::uint32_t kDenseFeat = 256;
constexpr std::uint32_t kCtaFixed = 4;

constexpr std::uint32_t kSmemW4A4 = kLowpRows * (256 + 8) * 2;                    // 67,584 B
constexpr std::uint32_t kSmemW4A4Wsl = 4 * (kWsTileRows * 64 + 2 * (4096 + 512)); // 73,728 B
constexpr std::uint32_t kSmemW4A4Ws = 6 * (kWsTileRows * 36 + 2 * (4096 + 512));  // 86,400 B
constexpr std::uint32_t kSmemW4A8 =
    static_cast<std::uint32_t>(DL_W4A8_WST * (sizeof(DbTok8) + sizeof(DbW<DB_NVFP4, 2>)));
constexpr std::uint32_t kSmemW4A8Ws =
    static_cast<std::uint32_t>(DW_RT * sizeof(DwTok) + DW_RA * sizeof(DpA) +
                               DW_RW * sizeof(DbW<DB_NVFP4, 2>));
constexpr std::uint32_t kSmemW8A8 = 4 * (8192 + 2 * 8192);                        // 98,304 B

constexpr std::uint32_t kZRows = 96;
constexpr std::uint32_t kZLongRows = 384;

constexpr std::size_t kCublasLtWsBytes = 32ull * 1024ull * 1024ull;
constexpr int kMaxHeur = 24;

inline std::uint32_t div_ceil(std::uint32_t a, std::uint32_t b) { return (a + b - 1u) / b; }
inline std::size_t align256(std::size_t x) { return (x + 255ull) & ~255ull; }

std::uint32_t choose_chunks(std::uint32_t m, std::uint32_t tiles, std::uint32_t slots,
                            std::uint32_t rows, std::uint32_t fixed) {
  const std::uint32_t c_lo = std::max(1u, div_ceil(m, rows));
  const std::uint32_t c_hi = std::max(c_lo, div_ceil(m, 16));
  std::uint32_t best_c = c_lo;
  std::uint64_t best_cost = std::numeric_limits<std::uint64_t>::max();
  const std::uint32_t eff_slots = std::max(1u, slots);
  for (std::uint32_t c = c_lo; c <= c_hi; ++c) {
    const std::uint64_t waves = div_ceil(tiles * c, eff_slots);
    const std::uint64_t work = fixed + div_ceil(div_ceil(m, c), 8);
    const std::uint64_t cost = waves * work;
    if (cost < best_cost) {
      best_cost = cost;
      best_c = c;
    }
  }
  return best_c;
}

void ensure_dense_smem_attrs() {
  static std::once_flag once;
  std::call_once(once, []() {
    cudaFuncSetAttribute(dense_w4a4_gate_up_silu, cudaFuncAttributeMaxDynamicSharedMemorySize,
                         static_cast<int>(kSmemW4A4));
    cudaFuncSetAttribute(dense_w4a4_nvfp4, cudaFuncAttributeMaxDynamicSharedMemorySize,
                         static_cast<int>(kSmemW4A4));
    cudaFuncSetAttribute(dense_w4a4wsl_gate_up_silu, cudaFuncAttributeMaxDynamicSharedMemorySize,
                         static_cast<int>(kSmemW4A4Wsl));
    cudaFuncSetAttribute(dense_w4a4wsl_nvfp4, cudaFuncAttributeMaxDynamicSharedMemorySize,
                         static_cast<int>(kSmemW4A4Wsl));
    cudaFuncSetAttribute(dense_w4a4ws_gate_up_silu, cudaFuncAttributeMaxDynamicSharedMemorySize,
                         static_cast<int>(kSmemW4A4Ws));
    cudaFuncSetAttribute(dense_w4a4ws_nvfp4, cudaFuncAttributeMaxDynamicSharedMemorySize,
                         static_cast<int>(kSmemW4A4Ws));
    cudaFuncSetAttribute(dense_w4a8_gate_up_silu, cudaFuncAttributeMaxDynamicSharedMemorySize,
                         static_cast<int>(kSmemW4A8));
    cudaFuncSetAttribute(dense_w4a8_nvfp4, cudaFuncAttributeMaxDynamicSharedMemorySize,
                         static_cast<int>(kSmemW4A8));
    cudaFuncSetAttribute(dense_w4a8ws_gate_up_silu, cudaFuncAttributeMaxDynamicSharedMemorySize,
                         static_cast<int>(kSmemW4A8Ws));
    cudaFuncSetAttribute(dense_w4a8ws_nvfp4, cudaFuncAttributeMaxDynamicSharedMemorySize,
                         static_cast<int>(kSmemW4A8Ws));
    cudaFuncSetAttribute(dense_w8a8_fp8t, cudaFuncAttributeMaxDynamicSharedMemorySize,
                         static_cast<int>(kSmemW8A8));
  });
}

float* token_scale_ptr(void* scratch_scales, std::size_t block_scale_bytes) {
  const std::size_t aligned = (block_scale_bytes + 15u) & ~std::size_t(15u);
  return reinterpret_cast<float*>(static_cast<unsigned char*>(scratch_scales) + aligned);
}

// ── 100%-coalesced warp-row NVFP4 quantizers (zero multi-row L1/DRAM scatter!) ────
// Each thread owns 8 contiguous BF16s = 1 uint4 = 16 bytes -> 512B coalesced warp burst!
// Adjacent pairs `(2*kb, 2*kb+1)` share 1 NVFP4 block-16 via 1-cycle warp shuffle;
// every 8th lane packs 4 consecutive UE4M3 scales into 1 aligned uint32_t store!

__device__ __forceinline__ std::size_t dense_sf_swz(unsigned int r, unsigned int kb,
                                                    unsigned int k_pad) {
  return (static_cast<std::size_t>(r >> 7) * (k_pad >> 2) + (kb >> 2)) * 512u +
         (r & 31u) * 16u + ((r >> 5) & 3u) * 4u + (kb & 3u);
}

__global__ void __launch_bounds__(64) quant_fp4_swz_tiled_kernel(
    const __nv_bfloat16* __restrict__ x, unsigned char* __restrict__ q_out,
    unsigned char* __restrict__ s_swz_out, std::uint32_t rows, std::uint32_t K, float inv_g_a) {
  glitter_pdl_enter();
  const std::uint32_t r = blockIdx.y;
  const std::uint32_t t = blockIdx.x * 64u + threadIdx.x;
  const std::uint32_t kb = t >> 1;
  const std::uint32_t k_blks = K >> 4;
  const std::uint32_t k_pad = (k_blks + 3u) & ~3u;
  const std::uint32_t lane = threadIdx.x & 31u;

  unsigned int s0 = 0u;
  if (r < rows && kb < k_blks) {
    const __nv_bfloat16* p = x + static_cast<std::size_t>(r) * K + static_cast<std::size_t>(t) * 8u;
    const uint4 wv = *reinterpret_cast<const uint4*>(p);
    const unsigned int w[4] = {wv.x, wv.y, wv.z, wv.w};
    float v[8];
    float amax = 0.0f;
#pragma unroll
    for (int k = 0; k < 4; ++k) {
      v[2 * k] = __uint_as_float(w[k] << 16);
      v[2 * k + 1] = __uint_as_float(w[k] & 0xFFFF0000u);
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
    (void)__shfl_xor_sync(0xffffffffu, 0.0f, 1);
  }
  const unsigned int s1 = __shfl_down_sync(0xffffffffu, s0, 2);
  const unsigned int s2 = __shfl_down_sync(0xffffffffu, s0, 4);
  const unsigned int s3 = __shfl_down_sync(0xffffffffu, s0, 6);
  if ((lane & 7u) == 0u && kb < k_pad) {
    const std::uint32_t sw = s0 | (s1 << 8) | (s2 << 16) | (s3 << 24);
    *reinterpret_cast<std::uint32_t*>(s_swz_out + dense_sf_swz(r, kb, k_pad)) = sw;
  }
}

__global__ void __launch_bounds__(64) silu_mul_quant_fp4_swz_tiled_kernel(
    const __nv_bfloat16* __restrict__ gu, unsigned char* __restrict__ q_out,
    unsigned char* __restrict__ s_swz_out, std::uint32_t rows, std::uint32_t I, float up_ratio,
    float inv_g_a) {
  glitter_pdl_enter();
  const std::uint32_t r = blockIdx.y;
  const std::uint32_t t = blockIdx.x * 64u + threadIdx.x;
  const std::uint32_t kb = t >> 1;
  const std::uint32_t k_blks = I >> 4;
  const std::uint32_t k_pad = (k_blks + 3u) & ~3u;
  const std::uint32_t lane = threadIdx.x & 31u;

  unsigned int s0 = 0u;
  if (r < rows && kb < k_blks) {
    const __nv_bfloat16* pg =
        gu + static_cast<std::size_t>(r) * (2u * I) + static_cast<std::size_t>(t) * 8u;
    const __nv_bfloat16* pu = pg + I;
    const uint4 gv = *reinterpret_cast<const uint4*>(pg);
    const uint4 uv = *reinterpret_cast<const uint4*>(pu);
    const unsigned int gw[4] = {gv.x, gv.y, gv.z, gv.w};
    const unsigned int uw[4] = {uv.x, uv.y, uv.z, uv.w};
    float v[8];
    float amax = 0.0f;
#pragma unroll
    for (int k = 0; k < 4; ++k) {
      const float gv0 = __uint_as_float(gw[k] << 16);
      const float gv1 = __uint_as_float(gw[k] & 0xFFFF0000u);
      const float uv0 = __uint_as_float(uw[k] << 16) * up_ratio;
      const float uv1 = __uint_as_float(uw[k] & 0xFFFF0000u) * up_ratio;
      v[2 * k] = gv0 * __frcp_rn(1.0f + __expf(-gv0)) * uv0;
      v[2 * k + 1] = gv1 * __frcp_rn(1.0f + __expf(-gv1)) * uv1;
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
    reinterpret_cast<std::uint32_t*>(q_out + static_cast<std::size_t>(r) * (I >> 1))[t] = packed;
  } else {
    (void)__shfl_xor_sync(0xffffffffu, 0.0f, 1);
  }
  const unsigned int s1 = __shfl_down_sync(0xffffffffu, s0, 2);
  const unsigned int s2 = __shfl_down_sync(0xffffffffu, s0, 4);
  const unsigned int s3 = __shfl_down_sync(0xffffffffu, s0, 6);
  if ((lane & 7u) == 0u && kb < k_pad) {
    const std::uint32_t sw = s0 | (s1 << 8) | (s2 << 16) | (s3 << 24);
    *reinterpret_cast<std::uint32_t*>(s_swz_out + dense_sf_swz(r, kb, k_pad)) = sw;
  }
}

__global__ void __launch_bounds__(256) quant_fp8_static_kernel(
    const __nv_bfloat16* __restrict__ x, unsigned char* __restrict__ q_out, std::size_t nvec16,
    float inv_scale) {
  glitter_pdl_enter();
  const std::size_t idx = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (idx >= nvec16) return;
  const uint4 w0 = reinterpret_cast<const uint4*>(x)[2 * idx];
  const uint4 w1 = reinterpret_cast<const uint4*>(x)[2 * idx + 1];
  const unsigned int w[8] = {w0.x, w0.y, w0.z, w0.w, w1.x, w1.y, w1.z, w1.w};
  unsigned int o[4] = {0u, 0u, 0u, 0u};
#pragma unroll
  for (int j = 0; j < 8; ++j) {
    const float2 f = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&w[j]));
    unsigned short pair;
    asm("cvt.rn.satfinite.e4m3x2.f32 %0, %1, %2;"
        : "=h"(pair)
        : "f"(f.y * inv_scale), "f"(f.x * inv_scale));
    o[j >> 1] |= static_cast<unsigned int>(pair) << (16 * (j & 1));
  }
  reinterpret_cast<uint4*>(q_out)[idx] = make_uint4(o[0], o[1], o[2], o[3]);
}

// ── cuBLASLt NVFP4 & FP8 deterministic (`splitK=1`, fixed algo per (N, K)) ──
// IMPORTANT: Keying ONLY by (kind, N, K) guarantees the EXACT SAME K-tile & reduction order
// for EVERY batch size M -> 100% bit-exact row-invariant determinism (max |dp| == 0.000000)!

struct LtAlgoKey {
  std::uint8_t kind;  // 0 = NVFP4, 1 = FP8
  std::uint32_t n;
  std::uint32_t k;
  bool operator==(const LtAlgoKey& o) const { return kind == o.kind && n == o.n && k == o.k; }
};

struct LtPlanKey {
  std::uint8_t kind;
  std::uint32_t m;
  std::uint32_t n;
  std::uint32_t k;
  bool operator==(const LtPlanKey& o) const {
    return kind == o.kind && m == o.m && n == o.n && k == o.k;
  }
};

struct LtPlan {
  LtPlanKey key{};
  cublasLtMatmulDesc_t desc{nullptr};
  cublasLtMatrixLayout_t la{nullptr};
  cublasLtMatrixLayout_t lb{nullptr};
  cublasLtMatrixLayout_t ld{nullptr};
  cublasLtMatmulAlgo_t algo{};
};

struct LtCtx {
  std::mutex mu;
  bool initialized{false};
  bool ok{false};
  cublasLtHandle_t handle{nullptr};
  void* workspace{nullptr};
  std::vector<std::pair<LtAlgoKey, cublasLtMatmulAlgo_t>> cache;
  std::vector<LtPlan> plans;

  void clear_plans() {
    for (auto& p : plans) {
      if (p.ld) cublasLtMatrixLayoutDestroy(p.ld);
      if (p.lb) cublasLtMatrixLayoutDestroy(p.lb);
      if (p.la) cublasLtMatrixLayoutDestroy(p.la);
      if (p.desc) cublasLtMatmulDescDestroy(p.desc);
    }
    plans.clear();
  }

  bool ensure_init() {
    std::lock_guard<std::mutex> lk(mu);
    if (initialized) return ok;
    initialized = true;
    if (cublasLtCreate(&handle) != CUBLAS_STATUS_SUCCESS) {
      handle = nullptr;
      return false;
    }
    if (cudaMalloc(&workspace, kCublasLtWsBytes) != cudaSuccess) {
      cublasLtDestroy(handle);
      handle = nullptr;
      workspace = nullptr;
      return false;
    }
    ok = true;
    return true;
  }

  ~LtCtx() {
    clear_plans();
    if (workspace) cudaFree(workspace);
    if (handle) cublasLtDestroy(handle);
  }
};

LtCtx& lt_ctx() {
  static LtCtx ctx;
  return ctx;
}

bool pick_best_lt_algo(LtCtx& ctx, LtAlgoKey key, cublasLtMatmulDesc_t desc,
                       cublasLtMatrixLayout_t la, cublasLtMatrixLayout_t lb,
                       cublasLtMatrixLayout_t ld, const void* a, const void* b, void* out,
                       float alpha, cudaStream_t s, cublasLtMatmulAlgo_t& out_algo) {
  {
    std::lock_guard<std::mutex> lk(ctx.mu);
    for (const auto& e : ctx.cache) {
      if (e.first == key) {
        out_algo = e.second;
        return true;
      }
    }
  }
  cublasLtMatmulPreference_t pref = nullptr;
  if (cublasLtMatmulPreferenceCreate(&pref) != CUBLAS_STATUS_SUCCESS) return false;
  const std::size_t ws = kCublasLtWsBytes;
  (void)cublasLtMatmulPreferenceSetAttribute(pref, CUBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES, &ws,
                                             sizeof(ws));
  cublasLtMatmulHeuristicResult_t cands[kMaxHeur]{};
  int ret = 0;
  const cublasStatus_t hst = cublasLtMatmulAlgoGetHeuristic(
      ctx.handle, desc, la, lb, ld, ld, pref, kMaxHeur, cands, &ret);
  cublasLtMatmulPreferenceDestroy(pref);
  if (hst != CUBLAS_STATUS_SUCCESS || ret <= 0) return false;

  const float beta = 0.0f;
  cublasLtMatmulAlgo_t best = cands[0].algo;
  float best_ms = std::numeric_limits<float>::infinity();
  bool any_ok = false;

  cudaEvent_t e0 = nullptr, e1 = nullptr;
  const bool have_ev = (cudaEventCreate(&e0) == cudaSuccess && cudaEventCreate(&e1) == cudaSuccess);
  for (int i = 0; i < ret; ++i) {
    cublasLtMatmulAlgo_t cand = cands[i].algo;
    // Force splitK = 1 for strict row-invariant determinism across all M!
    int one = 1;
    (void)cublasLtMatmulAlgoConfigSetAttribute(&cand, CUBLASLT_ALGO_CONFIG_SPLITK_NUM, &one,
                                               sizeof(one));
    if (cublasLtMatmul(ctx.handle, desc, &alpha, a, la, b, lb, &beta, out, ld, out, ld, &cand,
                       ctx.workspace, kCublasLtWsBytes, s) != CUBLAS_STATUS_SUCCESS) {
      continue;
    }
    any_ok = true;
    if (!have_ev) {
      best = cand;
      break;
    }
    (void)cublasLtMatmul(ctx.handle, desc, &alpha, a, la, b, lb, &beta, out, ld, out, ld, &cand,
                         ctx.workspace, kCublasLtWsBytes, s);
    (void)cudaEventRecord(e0, s);
    for (int t = 0; t < 4; ++t) {
      (void)cublasLtMatmul(ctx.handle, desc, &alpha, a, la, b, lb, &beta, out, ld, out, ld, &cand,
                           ctx.workspace, kCublasLtWsBytes, s);
    }
    (void)cudaEventRecord(e1, s);
    if (cudaEventSynchronize(e1) == cudaSuccess) {
      float ms = 0.0f;
      if (cudaEventElapsedTime(&ms, e0, e1) == cudaSuccess && ms < best_ms) {
        best_ms = ms;
        best = cand;
      }
    }
  }
  if (e0) cudaEventDestroy(e0);
  if (e1) cudaEventDestroy(e1);
  if (!any_ok) return false;

  {
    std::lock_guard<std::mutex> lk(ctx.mu);
    for (const auto& e : ctx.cache) {
      if (e.first == key) {
        out_algo = e.second;
        return true;
      }
    }
    ctx.cache.emplace_back(key, best);
  }
  out_algo = best;
  return true;
}

}  // namespace

void launch_quant_fp4_swz_tiled(const void* x_bf16, void* q_out, void* s_swz_out,
                                std::uint32_t M, std::uint32_t K, float inv_g_a, void* stream) {
  if (M == 0) return;
  auto s = static_cast<cudaStream_t>(stream);
  const std::uint32_t m_pad = (M + 127u) & ~127u;
  dim3 grid((K + 511u) / 512u, m_pad, 1u);
  pdl_launch(quant_fp4_swz_tiled_kernel, grid, dim3(64), 0, s,
             static_cast<const __nv_bfloat16*>(x_bf16), static_cast<unsigned char*>(q_out),
             static_cast<unsigned char*>(s_swz_out), M, K, inv_g_a);
}

void launch_silu_mul_quant_fp4_swz_tiled(const void* gu_bf16, void* q_out, void* s_swz_out,
                                         std::uint32_t M, std::uint32_t I, float up_ratio,
                                         float inv_g_a, void* stream) {
  if (M == 0) return;
  auto s = static_cast<cudaStream_t>(stream);
  const std::uint32_t m_pad = (M + 127u) & ~127u;
  dim3 grid((I + 511u) / 512u, m_pad, 1u);
  pdl_launch(silu_mul_quant_fp4_swz_tiled_kernel, grid, dim3(64), 0, s,
             static_cast<const __nv_bfloat16*>(gu_bf16), static_cast<unsigned char*>(q_out),
             static_cast<unsigned char*>(s_swz_out), M, I, up_ratio, inv_g_a);
}

void launch_quant_fp8_static(const void* x_bf16, void* q_out, std::uint32_t M, std::uint32_t K,
                             float inv_scale, void* stream) {
  if (M == 0) return;
  auto s = static_cast<cudaStream_t>(stream);
  const std::size_t nvec16 = (static_cast<std::size_t>(M) * K) >> 4;
  pdl_launch(quant_fp8_static_kernel, dim3(static_cast<unsigned>((nvec16 + 255u) / 256u)),
             dim3(256), 0, s, static_cast<const __nv_bfloat16*>(x_bf16),
             static_cast<unsigned char*>(q_out), nvec16, inv_scale);
}

bool launch_cublaslt_nvfp4_gemm(const void* act_fp4, const void* act_sf, const void* w_fp4,
                                const void* w_sf, float alpha, void* out_bf16, std::uint32_t M,
                                std::uint32_t N, std::uint32_t K, void* stream) {
  auto& ctx = lt_ctx();
  if (!ctx.ensure_init() || M == 0 || N == 0 || K == 0 || (N % 16u) != 0 || (K % 32u) != 0) {
    return false;
  }
  auto s = static_cast<cudaStream_t>(stream);
  const LtPlanKey pkey{0, M, N, K};
  const float beta = 0.0f;

  // Fast path: reuse cached cuBLASLt descriptors + algo (zero Create/Destroy overhead!)
  {
    std::lock_guard<std::mutex> lk(ctx.mu);
    for (auto& pl : ctx.plans) {
      if (pl.key == pkey) {
        (void)cublasLtMatmulDescSetAttribute(pl.desc, CUBLASLT_MATMUL_DESC_A_SCALE_POINTER, &w_sf,
                                             sizeof(w_sf));
        (void)cublasLtMatmulDescSetAttribute(pl.desc, CUBLASLT_MATMUL_DESC_B_SCALE_POINTER, &act_sf,
                                             sizeof(act_sf));
        return cublasLtMatmul(ctx.handle, pl.desc, &alpha, w_fp4, pl.la, act_fp4, pl.lb, &beta,
                              out_bf16, pl.ld, out_bf16, pl.ld, &pl.algo, ctx.workspace,
                              kCublasLtWsBytes, s) == CUBLAS_STATUS_SUCCESS;
      }
    }
  }

  LtPlan pl{};
  pl.key = pkey;
  const cublasOperation_t ta = CUBLAS_OP_T;
  const cublasOperation_t tb = CUBLAS_OP_N;
  const cublasLtMatmulMatrixScale_t mode = CUBLASLT_MATMUL_MATRIX_SCALE_VEC16_UE4M3;
  auto destroy_pl = [&]() {
    if (pl.ld) cublasLtMatrixLayoutDestroy(pl.ld);
    if (pl.lb) cublasLtMatrixLayoutDestroy(pl.lb);
    if (pl.la) cublasLtMatrixLayoutDestroy(pl.la);
    if (pl.desc) cublasLtMatmulDescDestroy(pl.desc);
  };
  if (cublasLtMatmulDescCreate(&pl.desc, CUBLAS_COMPUTE_32F, CUDA_R_32F) != CUBLAS_STATUS_SUCCESS ||
      cublasLtMatmulDescSetAttribute(pl.desc, CUBLASLT_MATMUL_DESC_TRANSA, &ta, sizeof(ta)) !=
          CUBLAS_STATUS_SUCCESS ||
      cublasLtMatmulDescSetAttribute(pl.desc, CUBLASLT_MATMUL_DESC_TRANSB, &tb, sizeof(tb)) !=
          CUBLAS_STATUS_SUCCESS ||
      cublasLtMatmulDescSetAttribute(pl.desc, CUBLASLT_MATMUL_DESC_A_SCALE_MODE, &mode,
                                     sizeof(mode)) != CUBLAS_STATUS_SUCCESS ||
      cublasLtMatmulDescSetAttribute(pl.desc, CUBLASLT_MATMUL_DESC_B_SCALE_MODE, &mode,
                                     sizeof(mode)) != CUBLAS_STATUS_SUCCESS ||
      cublasLtMatmulDescSetAttribute(pl.desc, CUBLASLT_MATMUL_DESC_A_SCALE_POINTER, &w_sf,
                                     sizeof(w_sf)) != CUBLAS_STATUS_SUCCESS ||
      cublasLtMatmulDescSetAttribute(pl.desc, CUBLASLT_MATMUL_DESC_B_SCALE_POINTER, &act_sf,
                                     sizeof(act_sf)) != CUBLAS_STATUS_SUCCESS ||
      cublasLtMatrixLayoutCreate(&pl.la, CUDA_R_4F_E2M1, K, N, K) != CUBLAS_STATUS_SUCCESS ||
      cublasLtMatrixLayoutCreate(&pl.lb, CUDA_R_4F_E2M1, K, M, K) != CUBLAS_STATUS_SUCCESS ||
      cublasLtMatrixLayoutCreate(&pl.ld, CUDA_R_16BF, N, M, N) != CUBLAS_STATUS_SUCCESS) {
    destroy_pl();
    return false;
  }
  if (!pick_best_lt_algo(ctx, LtAlgoKey{0, N, K}, pl.desc, pl.la, pl.lb, pl.ld, w_fp4, act_fp4,
                         out_bf16, alpha, s, pl.algo)) {
    destroy_pl();
    return false;
  }
  const bool ok =
      (cublasLtMatmul(ctx.handle, pl.desc, &alpha, w_fp4, pl.la, act_fp4, pl.lb, &beta, out_bf16,
                      pl.ld, out_bf16, pl.ld, &pl.algo, ctx.workspace, kCublasLtWsBytes,
                      s) == CUBLAS_STATUS_SUCCESS);
  if (ok) {
    std::lock_guard<std::mutex> lk(ctx.mu);
    if (ctx.plans.size() >= 128) ctx.clear_plans();
    ctx.plans.push_back(pl);
  } else {
    destroy_pl();
  }
  return ok;
}

bool launch_cublaslt_fp8_gemm(const void* act_fp8, const void* w_fp8, const float* d_w_scale,
                              const float* d_a_scale, float alpha, void* out_bf16, std::uint32_t M,
                              std::uint32_t N, std::uint32_t K, void* stream) {
  auto& ctx = lt_ctx();
  if (!ctx.ensure_init() || M == 0 || N == 0 || K == 0 || (N % 16u) != 0 || (K % 16u) != 0) {
    return false;
  }
  cublasLtMatmulDesc_t desc = nullptr;
  cublasLtMatrixLayout_t la = nullptr, lb = nullptr, ld = nullptr;
  bool ok = false;
  auto cleanup = [&]() {
    if (ld) cublasLtMatrixLayoutDestroy(ld);
    if (lb) cublasLtMatrixLayoutDestroy(lb);
    if (la) cublasLtMatrixLayoutDestroy(la);
    if (desc) cublasLtMatmulDescDestroy(desc);
  };
  const cublasOperation_t ta = CUBLAS_OP_T;
  const cublasOperation_t tb = CUBLAS_OP_N;
  const cublasLtMatmulMatrixScale_t mode = CUBLASLT_MATMUL_MATRIX_SCALE_SCALAR_32F;
  if (cublasLtMatmulDescCreate(&desc, CUBLAS_COMPUTE_32F, CUDA_R_32F) != CUBLAS_STATUS_SUCCESS ||
      cublasLtMatmulDescSetAttribute(desc, CUBLASLT_MATMUL_DESC_TRANSA, &ta, sizeof(ta)) !=
          CUBLAS_STATUS_SUCCESS ||
      cublasLtMatmulDescSetAttribute(desc, CUBLASLT_MATMUL_DESC_TRANSB, &tb, sizeof(tb)) !=
          CUBLAS_STATUS_SUCCESS ||
      cublasLtMatmulDescSetAttribute(desc, CUBLASLT_MATMUL_DESC_A_SCALE_MODE, &mode,
                                     sizeof(mode)) != CUBLAS_STATUS_SUCCESS ||
      cublasLtMatmulDescSetAttribute(desc, CUBLASLT_MATMUL_DESC_B_SCALE_MODE, &mode,
                                     sizeof(mode)) != CUBLAS_STATUS_SUCCESS ||
      cublasLtMatmulDescSetAttribute(desc, CUBLASLT_MATMUL_DESC_A_SCALE_POINTER, &d_w_scale,
                                     sizeof(d_w_scale)) != CUBLAS_STATUS_SUCCESS ||
      cublasLtMatmulDescSetAttribute(desc, CUBLASLT_MATMUL_DESC_B_SCALE_POINTER, &d_a_scale,
                                     sizeof(d_a_scale)) != CUBLAS_STATUS_SUCCESS ||
      cublasLtMatrixLayoutCreate(&la, CUDA_R_8F_E4M3, K, N, K) != CUBLAS_STATUS_SUCCESS ||
      cublasLtMatrixLayoutCreate(&lb, CUDA_R_8F_E4M3, K, M, K) != CUBLAS_STATUS_SUCCESS ||
      cublasLtMatrixLayoutCreate(&ld, CUDA_R_16BF, N, M, N) != CUBLAS_STATUS_SUCCESS) {
    cleanup();
    return false;
  }
  auto s = static_cast<cudaStream_t>(stream);
  cublasLtMatmulAlgo_t algo{};
  if (pick_best_lt_algo(ctx, LtAlgoKey{1, N, K}, desc, la, lb, ld, w_fp8, act_fp8, out_bf16, alpha,
                        s, algo)) {
    const float beta = 0.0f;
    ok = (cublasLtMatmul(ctx.handle, desc, &alpha, w_fp8, la, act_fp8, lb, &beta, out_bf16, ld,
                         out_bf16, ld, &algo, ctx.workspace, kCublasLtWsBytes,
                         s) == CUBLAS_STATUS_SUCCESS);
  }
  cleanup();
  return ok;
}

void cublaslt_prewarm_sparkscore(std::uint32_t hidden, std::uint32_t inter,
                                 std::uint32_t qkvz_dim, std::uint32_t attn_qkv_dim,
                                 std::uint32_t out_k, void* stream) {
  auto& ctx = lt_ctx();
  if (!ctx.ensure_init()) return;
  const std::uint32_t M = 256u;
  const std::uint32_t max_n = std::max({2u * inter, qkvz_dim, attn_qkv_dim, hidden});
  const std::uint32_t max_k = std::max({inter, out_k, hidden});
  const std::size_t act_b = align256(static_cast<std::size_t>(M) * max_k / 2u);
  const std::size_t asf_b = align256(static_cast<std::size_t>(M) * (max_k / 16u + 4u));
  const std::size_t w_b = align256(static_cast<std::size_t>(max_n) * max_k / 2u);
  const std::size_t wsf_b =
      align256(static_cast<std::size_t>((max_n + 127u) & ~127u) * (max_k / 16u + 4u));
  const std::size_t out_b = align256(static_cast<std::size_t>(M) * max_n * 2u);
  unsigned char* buf = nullptr;
  if (cudaMalloc(&buf, act_b + asf_b + w_b + wsf_b + out_b) != cudaSuccess) return;
  auto s = static_cast<cudaStream_t>(stream);
  (void)cudaMemsetAsync(buf, 0, act_b + asf_b + w_b + wsf_b + out_b, s);
  const void* act = buf;
  const void* asf = buf + act_b;
  const void* w = buf + act_b + asf_b;
  const void* wsf = buf + act_b + asf_b + w_b;
  void* out = buf + act_b + asf_b + w_b + wsf_b;

  const std::pair<std::uint32_t, std::uint32_t> fp4_shapes[] = {
      {2u * inter, hidden}, {hidden, inter}, {attn_qkv_dim, hidden},
      {qkvz_dim, hidden},   {hidden, out_k},
  };
  for (auto [n, k] : fp4_shapes) {
    (void)launch_cublaslt_nvfp4_gemm(act, asf, w, wsf, 1.0f, out, M, n, k, stream);
  }
  (void)cudaStreamSynchronize(s);
  cudaFree(buf);
}

void launch_w4a4_gate_up_silu(const void* x_bf16, const void* gate_w, const void* gate_s,
                              float gate_s2, const void* up_w, const void* up_s, float up_s2,
                              void* out_bf16, void* scratch_codes, void* scratch_scales,
                              std::uint32_t M, std::uint32_t N, std::uint32_t K, int num_sms,
                              PrecisionMode prec, void* stream) {
  if (M == 0) return;
  ensure_dense_smem_attrs();
  auto s = static_cast<cudaStream_t>(stream);
  auto* aq = static_cast<unsigned char*>(scratch_codes);
  auto* as = static_cast<unsigned char*>(scratch_scales);
  const std::uint32_t slots = static_cast<std::uint32_t>(std::max(1, num_sms));
  const std::uint32_t tiles = N / kGateUpFeat;

  if (prec == PrecisionMode::W4A8) {
    auto* ag = static_cast<float*>(scratch_scales);
    pdl_launch(dl_quant_fp8, dim3(M), dim3(256), 0, s,
               static_cast<const __nv_bfloat16*>(x_bf16), aq, ag, K);
    if (M >= kZRows) {
      const std::uint32_t c = choose_chunks(M, tiles, slots, kWsTileRows, kCtaFixed);
      const std::uint32_t ctas = std::min(tiles * c, slots);
      pdl_launch(dense_w4a8ws_gate_up_silu, dim3(ctas), dim3(DW_THREADS), kSmemW4A8Ws, s, aq, ag,
                 static_cast<const unsigned char*>(gate_w),
                 static_cast<const unsigned char*>(gate_s), gate_s2,
                 static_cast<const unsigned char*>(up_w), static_cast<const unsigned char*>(up_s),
                 up_s2, static_cast<__nv_bfloat16*>(out_bf16), M, N, K, c);
    } else {
      const std::uint32_t c = choose_chunks(M, tiles, slots, kLowpRows, kCtaFixed);
      pdl_launch(dense_w4a8_gate_up_silu, dim3(tiles * c), dim3(256), kSmemW4A8, s, aq, ag,
                 static_cast<const unsigned char*>(gate_w),
                 static_cast<const unsigned char*>(gate_s), gate_s2,
                 static_cast<const unsigned char*>(up_w), static_cast<const unsigned char*>(up_s),
                 up_s2, static_cast<__nv_bfloat16*>(out_bf16), M, N, K, c);
    }
    return;
  }

  float* ag = token_scale_ptr(scratch_scales, static_cast<std::size_t>(M) * (K / 16));
  if (M < kZRows) {
    pdl_launch(dl_quant_nvfp4, dim3(M), dim3(256), 0, s,
               static_cast<const __nv_bfloat16*>(x_bf16), aq, as, ag, K);
    const std::uint32_t c = choose_chunks(M, tiles, slots, kLowpRows, kCtaFixed);
    pdl_launch(dense_w4a4_gate_up_silu, dim3(tiles * c), dim3(256), kSmemW4A4, s, aq, as, ag,
               static_cast<const unsigned char*>(gate_w),
               static_cast<const unsigned char*>(gate_s), gate_s2,
               static_cast<const unsigned char*>(up_w), static_cast<const unsigned char*>(up_s),
               up_s2, static_cast<__nv_bfloat16*>(out_bf16), M, N, K, c);
  } else {
    pdl_launch(dl_quant_nvfp4_kt, dim3(M), dim3(256), 0, s,
               static_cast<const __nv_bfloat16*>(x_bf16), aq, as, ag, K, M);
    const std::uint32_t c = choose_chunks(M, tiles, slots, kWsTileRows, kCtaFixed);
    const std::uint32_t ctas = std::min(tiles * c, slots);
    if (M >= kZLongRows) {
      pdl_launch(dense_w4a4ws_gate_up_silu, dim3(ctas), dim3(384), kSmemW4A4Ws, s, aq, as, ag,
                 static_cast<const unsigned char*>(gate_w),
                 static_cast<const unsigned char*>(gate_s), gate_s2,
                 static_cast<const unsigned char*>(up_w), static_cast<const unsigned char*>(up_s),
                 up_s2, static_cast<__nv_bfloat16*>(out_bf16), M, N, K, c);
    } else {
      pdl_launch(dense_w4a4wsl_gate_up_silu, dim3(ctas), dim3(384), kSmemW4A4Wsl, s, aq, as, ag,
                 static_cast<const unsigned char*>(gate_w),
                 static_cast<const unsigned char*>(gate_s), gate_s2,
                 static_cast<const unsigned char*>(up_w), static_cast<const unsigned char*>(up_s),
                 up_s2, static_cast<__nv_bfloat16*>(out_bf16), M, N, K, c);
    }
  }
}

void launch_w4a4_nvfp4(const void* x_bf16, const void* w, const void* s_w, float s2, void* out_bf16,
                       void* scratch_codes, void* scratch_scales, std::uint32_t M, std::uint32_t N,
                       std::uint32_t K, int num_sms, PrecisionMode prec, void* stream) {
  if (M == 0) return;
  ensure_dense_smem_attrs();
  auto s = static_cast<cudaStream_t>(stream);
  auto* aq = static_cast<unsigned char*>(scratch_codes);
  auto* as = static_cast<unsigned char*>(scratch_scales);
  const std::uint32_t slots = static_cast<std::uint32_t>(std::max(1, num_sms));
  const std::uint32_t tiles = N / kDenseFeat;

  if (prec == PrecisionMode::W4A8) {
    auto* ag = static_cast<float*>(scratch_scales);
    pdl_launch(dl_quant_fp8, dim3(M), dim3(256), 0, s,
               static_cast<const __nv_bfloat16*>(x_bf16), aq, ag, K);
    if (M >= kZRows) {
      const std::uint32_t c = choose_chunks(M, tiles, slots, kWsTileRows, kCtaFixed);
      const std::uint32_t ctas = std::min(tiles * c, slots);
      pdl_launch(dense_w4a8ws_nvfp4, dim3(ctas), dim3(DW_THREADS), kSmemW4A8Ws, s, aq, ag,
                 static_cast<const unsigned char*>(w), static_cast<const unsigned char*>(s_w), s2,
                 static_cast<__nv_bfloat16*>(out_bf16), M, N, K, N, c);
    } else {
      const std::uint32_t c = choose_chunks(M, tiles, slots, kLowpRows, kCtaFixed);
      pdl_launch(dense_w4a8_nvfp4, dim3(tiles * c), dim3(256), kSmemW4A8, s, aq, ag,
                 static_cast<const unsigned char*>(w), static_cast<const unsigned char*>(s_w), s2,
                 static_cast<__nv_bfloat16*>(out_bf16), M, N, K, N, c);
    }
    return;
  }

  float* ag = token_scale_ptr(scratch_scales, static_cast<std::size_t>(M) * (K / 16));
  if (M < kZRows) {
    pdl_launch(dl_quant_nvfp4, dim3(M), dim3(256), 0, s,
               static_cast<const __nv_bfloat16*>(x_bf16), aq, as, ag, K);
    const std::uint32_t c = choose_chunks(M, tiles, slots, kLowpRows, kCtaFixed);
    pdl_launch(dense_w4a4_nvfp4, dim3(tiles * c), dim3(256), kSmemW4A4, s, aq, as, ag,
               static_cast<const unsigned char*>(w), static_cast<const unsigned char*>(s_w), s2,
               static_cast<__nv_bfloat16*>(out_bf16), M, N, K, N, c);
  } else {
    pdl_launch(dl_quant_nvfp4_kt, dim3(M), dim3(256), 0, s,
               static_cast<const __nv_bfloat16*>(x_bf16), aq, as, ag, K, M);
    const std::uint32_t c = choose_chunks(M, tiles, slots, kWsTileRows, kCtaFixed);
    const std::uint32_t ctas = std::min(tiles * c, slots);
    if (M >= kZLongRows) {
      pdl_launch(dense_w4a4ws_nvfp4, dim3(ctas), dim3(384), kSmemW4A4Ws, s, aq, as, ag,
                 static_cast<const unsigned char*>(w), static_cast<const unsigned char*>(s_w), s2,
                 static_cast<__nv_bfloat16*>(out_bf16), M, N, K, N, c);
    } else {
      pdl_launch(dense_w4a4wsl_nvfp4, dim3(ctas), dim3(384), kSmemW4A4Wsl, s, aq, as, ag,
                 static_cast<const unsigned char*>(w), static_cast<const unsigned char*>(s_w), s2,
                 static_cast<__nv_bfloat16*>(out_bf16), M, N, K, N, c);
    }
  }
}

void launch_w8a8_fp8t_prequant(const void* aq_fp8, const float* ag_f32, const void* w_t,
                               const void* scale_t, void* out_bf16, std::uint32_t M,
                               std::uint32_t N, std::uint32_t K, int num_sms, void* stream) {
  if (M == 0) return;
  ensure_dense_smem_attrs();
  auto s = static_cast<cudaStream_t>(stream);
  const std::uint32_t slots = static_cast<std::uint32_t>(std::max(1, num_sms));
  const std::uint32_t tiles = N / kDenseFeat;
  const std::uint32_t c = choose_chunks(M, tiles, slots, kLowpRows, kCtaFixed);
  pdl_launch(dense_w8a8_fp8t, dim3(tiles * c), dim3(256), kSmemW8A8, s,
             static_cast<const unsigned char*>(aq_fp8), ag_f32,
             static_cast<const unsigned char*>(w_t), static_cast<const float*>(scale_t),
             static_cast<__nv_bfloat16*>(out_bf16), M, N, K, N, c);
}

void launch_w8a8_fp8t(const void* x_bf16, const void* w_t, const void* scale_t, void* out_bf16,
                      void* scratch_codes, void* scratch_scales, std::uint32_t M, std::uint32_t N,
                      std::uint32_t K, int num_sms, void* stream) {
  if (M == 0) return;
  ensure_dense_smem_attrs();
  auto s = static_cast<cudaStream_t>(stream);
  auto* aq = static_cast<unsigned char*>(scratch_codes);
  auto* ag = static_cast<float*>(scratch_scales);
  pdl_launch(dl_quant_fp8, dim3(M), dim3(256), 0, s,
             static_cast<const __nv_bfloat16*>(x_bf16), aq, ag, K);
  launch_w8a8_fp8t_prequant(aq, ag, w_t, scale_t, out_bf16, M, N, K, num_sms, stream);
}

}  // namespace glitter::sparkscore
