#include "kernels_inkling.hpp"

#include <cublasLt.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <limits>
#include <mutex>
#include <utility>
#include <vector>

#include "kernels/inkling2_moe_bm256.cu"

namespace glitter::inkling {

namespace {

constexpr std::size_t kCublasLtWorkspaceBytes = 32ull * 1024ull * 1024ull;
constexpr int kMaxHeuristicAlgos = 8;
constexpr std::uint32_t kBm256DynSmem = 55'808u;
constexpr float kMoeBm256Outer = 0.5f;

inline std::uint32_t row_bucket(std::uint32_t m) {
  if (m <= 512u) return 512u;
  if (m <= 2048u) return 2048u;
  return 8192u;
}

struct Nvfp4Problem {
  cublasLtMatmulDesc_t desc{nullptr};
  cublasLtMatrixLayout_t la{nullptr};
  cublasLtMatrixLayout_t lb{nullptr};
  cublasLtMatrixLayout_t ld{nullptr};

  ~Nvfp4Problem() {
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

struct AlgoKey {
  std::uint32_t n;
  std::uint32_t k;
  std::uint32_t bucket;
  bool operator==(const AlgoKey& o) const { return n == o.n && k == o.k && bucket == o.bucket; }
};

struct CublasLtCtx {
  std::mutex mu;
  bool initialized{false};
  bool ok{false};
  cublasLtHandle_t handle{nullptr};
  void* workspace{nullptr};
  std::vector<std::pair<AlgoKey, cublasLtMatmulAlgo_t>> cache;

  bool ensure_init() {
    std::lock_guard<std::mutex> lk(mu);
    if (initialized) return ok;
    initialized = true;
    if (cublasLtCreate(&handle) != CUBLAS_STATUS_SUCCESS) {
      handle = nullptr;
      return false;
    }
    if (cudaMalloc(&workspace, kCublasLtWorkspaceBytes) != cudaSuccess) {
      cublasLtDestroy(handle);
      handle = nullptr;
      workspace = nullptr;
      return false;
    }
    ok = true;
    return true;
  }

  ~CublasLtCtx() {
    if (workspace) cudaFree(workspace);
    if (handle) cublasLtDestroy(handle);
  }
};

CublasLtCtx& lt_ctx() {
  static CublasLtCtx ctx;
  return ctx;
}

cublasStatus_t run_matmul(CublasLtCtx& ctx, const Nvfp4Problem& p, const cublasLtMatmulAlgo_t& algo,
                          float alpha, const void* w_fp4, const void* act_fp4, void* out_bf16,
                          cudaStream_t s) {
  const float beta = 0.0f;
  return cublasLtMatmul(ctx.handle, p.desc, &alpha, w_fp4, p.la, act_fp4, p.lb, &beta, out_bf16,
                        p.ld, out_bf16, p.ld, &algo, ctx.workspace, kCublasLtWorkspaceBytes, s);
}

int get_heuristics(CublasLtCtx& ctx, const Nvfp4Problem& p,
                   cublasLtMatmulHeuristicResult_t out[kMaxHeuristicAlgos]) {
  cublasLtMatmulPreference_t pref = nullptr;
  if (cublasLtMatmulPreferenceCreate(&pref) != CUBLAS_STATUS_SUCCESS) return 0;
  const std::size_t ws = kCublasLtWorkspaceBytes;
  (void)cublasLtMatmulPreferenceSetAttribute(pref, CUBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES, &ws,
                                             sizeof(ws));
  int returned = 0;
  const cublasStatus_t st = cublasLtMatmulAlgoGetHeuristic(
      ctx.handle, p.desc, p.la, p.lb, p.ld, p.ld, pref, kMaxHeuristicAlgos, out, &returned);
  cublasLtMatmulPreferenceDestroy(pref);
  if (st != CUBLAS_STATUS_SUCCESS || returned <= 0) return 0;
  return std::min(returned, kMaxHeuristicAlgos);
}

bool select_best_algo(CublasLtCtx& ctx, const Nvfp4Problem& p, AlgoKey key, float alpha,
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

  cublasLtMatmulHeuristicResult_t cands[kMaxHeuristicAlgos]{};
  const int n_cands = get_heuristics(ctx, p, cands);
  if (n_cands <= 0) return false;

  cublasLtMatmulAlgo_t best = cands[0].algo;
  float best_ms = std::numeric_limits<float>::infinity();
  bool any_ok = false;

  cudaEvent_t e0 = nullptr, e1 = nullptr;
  if (cudaEventCreate(&e0) == cudaSuccess && cudaEventCreate(&e1) == cudaSuccess) {
    for (int i = 0; i < n_cands; ++i) {
      if (run_matmul(ctx, p, cands[i].algo, alpha, w_fp4, act_fp4, out_bf16, s) !=
          CUBLAS_STATUS_SUCCESS) {
        continue;
      }
      any_ok = true;
      (void)run_matmul(ctx, p, cands[i].algo, alpha, w_fp4, act_fp4, out_bf16, s);
      (void)cudaEventRecord(e0, s);
      for (int t = 0; t < 4; ++t) {
        (void)run_matmul(ctx, p, cands[i].algo, alpha, w_fp4, act_fp4, out_bf16, s);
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

inline std::size_t align256(std::size_t x) { return (x + 255ull) & ~255ull; }

}  // namespace

void launch_swizzle_sf_nvfp4(const void* src, void* dst, std::uint32_t R, std::uint32_t K_blks,
                             void* stream) {
  auto s = static_cast<cudaStream_t>(stream);
  const std::uint32_t r_pad = (R + 127u) & ~127u;
  const std::uint32_t k_pad = (K_blks + 3u) & ~3u;
  const std::size_t total = static_cast<std::size_t>(r_pad) * k_pad;
  const std::uint32_t grid = static_cast<std::uint32_t>((total + 255ull) / 256ull);
  inkling2_swizzle_sf_nvfp4<<<grid, 256, 0, s>>>(static_cast<const unsigned char*>(src),
                                                 static_cast<unsigned char*>(dst), R, K_blks);
}

void launch_quant_fp4_swizzled(const void* x_bf16, void* q_out, void* s_swz_out,
                               std::uint32_t rows, std::uint32_t K, float inv_g_a, void* stream) {
  auto s = static_cast<cudaStream_t>(stream);
  const std::uint32_t m_pad = (rows + 127u) & ~127u;
  const std::uint32_t k_pad = ((K >> 4) + 3u) & ~3u;
  const std::size_t total = static_cast<std::size_t>(m_pad) * k_pad;
  const std::uint32_t grid = static_cast<std::uint32_t>((total + 255ull) / 256ull);
  inkling2_quant_fp4_swizzled<<<grid, 256, 0, s>>>(
      static_cast<const __nv_bfloat16*>(x_bf16), static_cast<unsigned char*>(q_out),
      static_cast<unsigned char*>(s_swz_out), rows, K, inv_g_a);
}

bool cublaslt_nvfp4_available() { return lt_ctx().ensure_init(); }

void cublaslt_nvfp4_prewarm(const std::pair<std::uint32_t, std::uint32_t>* shapes,
                            std::size_t n_shapes, std::uint32_t max_chunk, void* stream) {
  auto& ctx = lt_ctx();
  if (!ctx.ensure_init() || !shapes || n_shapes == 0) return;

  std::uint32_t buckets[2] = {512u, 2048u};
  std::size_t n_buckets = (max_chunk > 512u) ? 2u : 1u;
  std::uint32_t max_m = buckets[n_buckets - 1];
  std::uint32_t max_n = 0, max_k = 0;
  for (std::size_t i = 0; i < n_shapes; ++i) {
    max_n = std::max(max_n, shapes[i].first);
    max_k = std::max(max_k, shapes[i].second);
  }
  if (max_n == 0 || max_k == 0) return;

  const std::size_t act_b = align256(static_cast<std::size_t>(max_m) * (max_k / 2));
  const std::size_t asf_b =
      align256(static_cast<std::size_t>((max_m + 127u) & ~127u) * (((max_k / 16u) + 3u) & ~3u));
  const std::size_t w_b = align256(static_cast<std::size_t>(max_n) * (max_k / 2));
  const std::size_t wsf_b =
      align256(static_cast<std::size_t>((max_n + 127u) & ~127u) * (((max_k / 16u) + 3u) & ~3u));
  const std::size_t out_b = align256(static_cast<std::size_t>(max_m) * max_n * 2);
  const std::size_t total = act_b + asf_b + w_b + wsf_b + out_b;

  unsigned char* buf = nullptr;
  if (cudaMalloc(&buf, total) != cudaSuccess) return;
  auto s = static_cast<cudaStream_t>(stream);
  (void)cudaMemsetAsync(buf, 0, total, s);

  const void* act = buf;
  const void* asf = buf + act_b;
  const void* w = buf + act_b + asf_b;
  const void* wsf = buf + act_b + asf_b + w_b;
  void* out = buf + act_b + asf_b + w_b + wsf_b;

  int tuned = 0;
  for (std::size_t i = 0; i < n_shapes; ++i) {
    const std::uint32_t n = shapes[i].first;
    const std::uint32_t k = shapes[i].second;
    if ((n % 16u) != 0 || (k % 32u) != 0) continue;
    for (std::size_t b = 0; b < n_buckets; ++b) {
      const std::uint32_t m = buckets[b];
      Nvfp4Problem p;
      cublasLtMatmulAlgo_t algo{};
      if (p.init(m, n, k, wsf, asf) &&
          select_best_algo(ctx, p, AlgoKey{n, k, m}, 1.0f, w, act, out, s, algo)) {
        ++tuned;
      }
    }
  }
  (void)cudaStreamSynchronize(s);
  cudaFree(buf);
  std::fprintf(stderr, "[glitter-inkling] cuBLASLt NVFP4 pre-warmed (%d shape/bucket entries)\n",
               tuned);
}

bool cublaslt_nvfp4_gemm(const void* act_fp4, const void* act_sf, const void* w_fp4,
                         const void* w_sf, float alpha, void* out_bf16, std::uint32_t M,
                         std::uint32_t N, std::uint32_t K, void* stream) {
  auto& ctx = lt_ctx();
  if (!ctx.ensure_init() || M == 0 || N == 0 || K == 0 || (N % 16u) != 0 || (K % 32u) != 0) {
    return false;
  }
  Nvfp4Problem p;
  if (!p.init(M, N, K, w_sf, act_sf)) return false;

  auto s = static_cast<cudaStream_t>(stream);
  cublasLtMatmulAlgo_t algo{};
  if (!select_best_algo(ctx, p, AlgoKey{N, K, row_bucket(M)}, alpha, w_fp4, act_fp4, out_bf16, s,
                        algo)) {
    return false;
  }
  if (run_matmul(ctx, p, algo, alpha, w_fp4, act_fp4, out_bf16, s) == CUBLAS_STATUS_SUCCESS) {
    return true;
  }
  // Fallback to fresh heuristic[0] if cached bucket algo rejects an unaligned M
  cublasLtMatmulHeuristicResult_t cands[kMaxHeuristicAlgos]{};
  if (get_heuristics(ctx, p, cands) > 0 &&
      run_matmul(ctx, p, cands[0].algo, alpha, w_fp4, act_fp4, out_bf16, s) ==
          CUBLAS_STATUS_SUCCESS) {
    return true;
  }
  return false;
}

void detail_launch_moe_bm256(const void* xq, const void* xs, const float* xo, const void* w13,
                             const void* w13_s, const float* w13_s2, const void* w2,
                             const void* w2_s, const float* w2_s2, void* aq, void* as_,
                             void* y_bf16, const int* offsets, const std::uint32_t* tiles,
                             const int* sorted_rows, std::uint32_t hidden, std::uint32_t inter,
                             std::uint32_t m_tiles, float gate_softcap, float up_softcap,
                             void* stream) {
  static std::once_flag smem_once;
  std::call_once(smem_once, []() {
    (void)cudaFuncSetAttribute(inkling2_moe_fused_gate_up_fp4_bm256,
                               cudaFuncAttributeMaxDynamicSharedMemorySize,
                               static_cast<int>(kBm256DynSmem));
    (void)cudaFuncSetAttribute(inkling2_moe_gemm_w4a4_bm256,
                               cudaFuncAttributeMaxDynamicSharedMemorySize,
                               static_cast<int>(kBm256DynSmem));
  });

  auto s = static_cast<cudaStream_t>(stream);
  dim3 g_gu((2u * inter) / 256u, m_tiles, 1u);
  inkling2_moe_fused_gate_up_fp4_bm256<<<g_gu, 512, kBm256DynSmem, s>>>(
      static_cast<const unsigned char*>(xq), static_cast<const unsigned char*>(xs), xo,
      static_cast<const unsigned char*>(w13), static_cast<const unsigned char*>(w13_s), w13_s2,
      static_cast<unsigned char*>(aq), static_cast<unsigned char*>(as_), offsets,
      reinterpret_cast<const int*>(tiles), sorted_rows, 2u * inter, hidden, gate_softcap,
      up_softcap, kMoeBm256Outer);

  dim3 g_dn(hidden / 256u, m_tiles, 1u);
  inkling2_moe_gemm_w4a4_bm256<<<g_dn, 512, kBm256DynSmem, s>>>(
      static_cast<const unsigned char*>(aq), static_cast<const unsigned char*>(as_), kMoeBm256Outer,
      static_cast<const unsigned char*>(w2), static_cast<const unsigned char*>(w2_s), w2_s2,
      static_cast<__nv_bfloat16*>(y_bf16), offsets, reinterpret_cast<const int*>(tiles), hidden,
      inter);
}

}  // namespace glitter::inkling
