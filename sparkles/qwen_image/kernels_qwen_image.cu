#include "kernels_qwen_image.hpp"

#include <cublasLt.h>
#include <cublas_v2.h>
#include <cuda_bf16.h>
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

namespace glitter::kernels::qwen_image {

namespace {

constexpr std::size_t kLtWorkspaceBytes = 64ull * 1024ull * 1024ull;
constexpr int kMaxHeuristics = 16;

struct Nvfp4Problem {
  cublasLtMatmulDesc_t desc{nullptr};
  cublasLtMatrixLayout_t la{nullptr};
  cublasLtMatrixLayout_t lb{nullptr};
  cublasLtMatrixLayout_t lc{nullptr};
  cublasLtMatrixLayout_t ld{nullptr};

  ~Nvfp4Problem() {
    if (ld) cublasLtMatrixLayoutDestroy(ld);
    if (lb) cublasLtMatrixLayoutDestroy(lb);
    if (la) cublasLtMatrixLayoutDestroy(la);
    if (desc) cublasLtMatmulDescDestroy(desc);
  }

  bool init(std::uint32_t m, std::uint32_t n, std::uint32_t k, const void* w_sf,
            const void* act_sf, const void* bias_bf16) {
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
    if (bias_bf16 != nullptr) {
      const cublasLtEpilogue_t ep = CUBLASLT_EPILOGUE_BIAS;
      const cudaDataType_t bt = CUDA_R_16BF;
      if (cublasLtMatmulDescSetAttribute(desc, CUBLASLT_MATMUL_DESC_EPILOGUE, &ep, sizeof(ep)) !=
              CUBLAS_STATUS_SUCCESS ||
          cublasLtMatmulDescSetAttribute(desc, CUBLASLT_MATMUL_DESC_BIAS_POINTER, &bias_bf16,
                                         sizeof(bias_bf16)) != CUBLAS_STATUS_SUCCESS ||
          cublasLtMatmulDescSetAttribute(desc, CUBLASLT_MATMUL_DESC_BIAS_DATA_TYPE, &bt,
                                         sizeof(bt)) != CUBLAS_STATUS_SUCCESS) {
        return false;
      }
    }
    if (cublasLtMatrixLayoutCreate(&la, CUDA_R_4F_E2M1, k, n, k) != CUBLAS_STATUS_SUCCESS ||
        cublasLtMatrixLayoutCreate(&lb, CUDA_R_4F_E2M1, k, m, k) != CUBLAS_STATUS_SUCCESS ||
        cublasLtMatrixLayoutCreate(&ld, CUDA_R_16BF, n, m, n) != CUBLAS_STATUS_SUCCESS) {
      return false;
    }
    lc = ld;
    return true;
  }
};

struct AlgoKey {
  std::uint32_t m;
  std::uint32_t n;
  std::uint32_t k;
  bool has_bias;
  bool operator==(const AlgoKey& o) const {
    return m == o.m && n == o.n && k == o.k && has_bias == o.has_bias;
  }
};

struct QiCublasCtx {
  std::mutex mu;
  bool init_done{false};
  bool ok{false};
  cublasHandle_t blas{nullptr};
  cublasLtHandle_t lt{nullptr};
  void* workspace{nullptr};
  std::vector<std::pair<AlgoKey, cublasLtMatmulAlgo_t>> algo_cache;

  bool ensure() {
    std::lock_guard<std::mutex> lk(mu);
    if (init_done && ok) {
      if (!workspace) {
        if (cudaMalloc(&workspace, kLtWorkspaceBytes) != cudaSuccess) return false;
      }
      return true;
    }
    init_done = true;
    if (cublasCreate(&blas) != CUBLAS_STATUS_SUCCESS ||
        cublasLtCreate(&lt) != CUBLAS_STATUS_SUCCESS) {
      return false;
    }
    cublasSetMathMode(blas, CUBLAS_DEFAULT_MATH);
    if (cudaMalloc(&workspace, kLtWorkspaceBytes) != cudaSuccess) {
      return false;
    }
    ok = true;
    return true;
  }

  void release_workspace() noexcept {
    std::lock_guard<std::mutex> lk(mu);
    if (workspace) {
      cudaFree(workspace);
      workspace = nullptr;
    }
  }

  ~QiCublasCtx() {
    if (workspace) cudaFree(workspace);
    if (lt) cublasLtDestroy(lt);
    if (blas) cublasDestroy(blas);
  }
};

QiCublasCtx& qi_ctx() {
  static QiCublasCtx ctx;
  return ctx;
}

__device__ __forceinline__ float b2f(__nv_bfloat16 v) { return __bfloat162float(v); }
__device__ __forceinline__ __nv_bfloat16 f2b(float v) { return __float2bfloat16(v); }

__device__ __forceinline__ size_t sf_swz_idx(unsigned int r, unsigned int kb, unsigned int k_pad) {
  return ((static_cast<size_t>(r >> 7) * (k_pad >> 2) + (kb >> 2)) << 9) + ((r & 31u) << 4) +
         (((r >> 5) & 3u) << 2) + (kb & 3u);
}

#if !defined(__CUDA_ARCH__) || __CUDA_ARCH__ < 1200
__device__ __forceinline__ uint8_t float_to_e2m1_fallback(float x) {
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

__device__ __forceinline__ void quant16_pack(const float v[16], float amax, uint8_t& sf_out,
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
    // ComfyUI / comfy_kitchen TensorCoreNVFP4Layout packs weights hi_first=True
    // (even index in high nibble [7:4], odd index in low nibble [3:0]).
    // PTX `cvt.rn.satfinite.e2m1x2.f32 q, a, b` places `a` in [7:4] and `b` in [3:0].
    asm("{ .reg .b8 q; cvt.rn.satfinite.e2m1x2.f32 q, %1, %2; cvt.u32.u8 %0, q; }"
        : "=r"(b)
        : "f"(__fmul_rn(v[2 * k], inv)), "f"(__fmul_rn(v[2 * k + 1], inv)));
    p0 |= b << (8 * k);
  }
#pragma unroll
  for (int k = 0; k < 4; ++k) {
    unsigned int b;
    asm("{ .reg .b8 q; cvt.rn.satfinite.e2m1x2.f32 q, %1, %2; cvt.u32.u8 %0, q; }"
        : "=r"(b)
        : "f"(__fmul_rn(v[8 + 2 * k], inv)), "f"(__fmul_rn(v[8 + 2 * k + 1], inv)));
    p1 |= b << (8 * k);
  }
#else
#pragma unroll
  for (int k = 0; k < 4; ++k) {
    const unsigned int b = (float_to_e2m1_fallback(v[2 * k] * inv) << 4) |
                           float_to_e2m1_fallback(v[2 * k + 1] * inv);
    p0 |= b << (8 * k);
  }
#pragma unroll
  for (int k = 0; k < 4; ++k) {
    const unsigned int b = (float_to_e2m1_fallback(v[8 + 2 * k] * inv) << 4) |
                           float_to_e2m1_fallback(v[8 + 2 * k + 1] * inv);
    p1 |= b << (8 * k);
  }
#endif
  packed_out = make_uint2(p0, p1);
}

__global__ void k_quant_bf16_nvfp4_swz(const __nv_bfloat16* __restrict__ in,
                                       uint8_t* __restrict__ out_fp4,
                                       uint8_t* __restrict__ out_sf, int m, int k, int m_pad,
                                       int k_sf_pad) {
  const int kb = blockIdx.x * blockDim.x + threadIdx.x;
  const int r = blockIdx.y;
  const int k_sf = k >> 4;
  if (kb >= k_sf_pad || r >= m_pad) return;
  if (r >= m || kb >= k_sf) {
    out_sf[sf_swz_idx(static_cast<unsigned int>(r), static_cast<unsigned int>(kb),
                      static_cast<unsigned int>(k_sf_pad))] = 0;
    return;
  }
  const __nv_bfloat16* row = in + static_cast<size_t>(r) * k + kb * 16;
  float vals[16];
  float amax = 0.0f;
#pragma unroll
  for (int i = 0; i < 16; ++i) {
    const float v = b2f(row[i]);
    vals[i] = v;
    amax = fmaxf(amax, fabsf(v));
  }
  uint8_t sf = 0;
  uint2 pk{};
  quant16_pack(vals, amax, sf, pk);
  reinterpret_cast<uint2*>(out_fp4 + static_cast<size_t>(r) * (k >> 1))[kb] = pk;
  out_sf[sf_swz_idx(static_cast<unsigned int>(r), static_cast<unsigned int>(kb),
                    static_cast<unsigned int>(k_sf_pad))] = sf;
}

__global__ void k_add_bias_bf16(__nv_bfloat16* __restrict__ out,
                                const __nv_bfloat16* __restrict__ bias, int m, int n) {
  const int idx = blockIdx.x * blockDim.x + threadIdx.x;
  const int tot = m * n;
  if (idx >= tot) return;
  const int c = idx % n;
  out[idx] = f2b(b2f(out[idx]) + b2f(bias[c]));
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
  return smem[0];
}

__global__ void k_rmsnorm_bf16(const __nv_bfloat16* __restrict__ x,
                               const __nv_bfloat16* __restrict__ w, __nv_bfloat16* __restrict__ out,
                               int dim, float eps, bool zero_centered) {
  __shared__ float smem[32];
  const int r = blockIdx.x;
  const __nv_bfloat16* xr = x + static_cast<size_t>(r) * dim;
  __nv_bfloat16* yr = out + static_cast<size_t>(r) * dim;
  float ss = 0.0f;
  for (int i = threadIdx.x; i < dim; i += blockDim.x) {
    const float v = b2f(xr[i]);
    ss += v * v;
  }
  const float inv = rsqrtf(block_sum(ss, smem) / static_cast<float>(dim) + eps);
  for (int i = threadIdx.x; i < dim; i += blockDim.x) {
    const float wt = w ? (zero_centered ? (b2f(w[i]) + 1.0f) : b2f(w[i])) : 1.0f;
    yr[i] = f2b(b2f(xr[i]) * inv * wt);
  }
}

__global__ void k_layernorm_bf16(const __nv_bfloat16* __restrict__ x,
                                 const __nv_bfloat16* __restrict__ w,
                                 const __nv_bfloat16* __restrict__ b,
                                 __nv_bfloat16* __restrict__ out, int dim, float eps) {
  __shared__ float smem[32];
  const int r = blockIdx.x;
  const __nv_bfloat16* xr = x + static_cast<size_t>(r) * dim;
  __nv_bfloat16* yr = out + static_cast<size_t>(r) * dim;
  float s1 = 0.0f;
  for (int i = threadIdx.x; i < dim; i += blockDim.x) s1 += b2f(xr[i]);
  const float mean = block_sum(s1, smem) / static_cast<float>(dim);
  float s2 = 0.0f;
  for (int i = threadIdx.x; i < dim; i += blockDim.x) {
    const float d = b2f(xr[i]) - mean;
    s2 += d * d;
  }
  const float inv = rsqrtf(block_sum(s2, smem) / static_cast<float>(dim) + eps);
  for (int i = threadIdx.x; i < dim; i += blockDim.x) {
    float v = (b2f(xr[i]) - mean) * inv;
    if (w) v *= b2f(w[i]);
    if (b) v += b2f(b[i]);
    yr[i] = f2b(v);
  }
}

__global__ void k_dit_adaln_scale_bf16(const __nv_bfloat16* __restrict__ x,
                                       const __nv_bfloat16* __restrict__ sc_pref,
                                       const __nv_bfloat16* __restrict__ sc_tgt,
                                       __nv_bfloat16* __restrict__ out, int prefix_len, int dim,
                                       float eps) {
  __shared__ float smem[32];
  const int r = blockIdx.x;
  const __nv_bfloat16* xr = x + static_cast<size_t>(r) * dim;
  __nv_bfloat16* yr = out + static_cast<size_t>(r) * dim;
  const __nv_bfloat16* sc = (r < prefix_len && sc_pref) ? sc_pref : sc_tgt;
  float s1 = 0.0f;
  for (int i = threadIdx.x; i < dim; i += blockDim.x) s1 += b2f(xr[i]);
  const float mean = block_sum(s1, smem) / static_cast<float>(dim);
  float s2 = 0.0f;
  for (int i = threadIdx.x; i < dim; i += blockDim.x) {
    const float d = b2f(xr[i]) - mean;
    s2 += d * d;
  }
  const float inv = rsqrtf(block_sum(s2, smem) / static_cast<float>(dim) + eps);
  for (int i = threadIdx.x; i < dim; i += blockDim.x) {
    yr[i] = f2b((b2f(xr[i]) - mean) * inv * (1.0f + b2f(sc[i])));
  }
}

__global__ void k_dit_gated_res_bf16(const __nv_bfloat16* __restrict__ x,
                                     const __nv_bfloat16* __restrict__ y,
                                     const __nv_bfloat16* __restrict__ g_pref,
                                     const __nv_bfloat16* __restrict__ g_tgt,
                                     __nv_bfloat16* __restrict__ out, int rows, int prefix_len,
                                     int dim) {
  const int idx = blockIdx.x * blockDim.x + threadIdx.x;
  const int tot = rows * dim;
  if (idx >= tot) return;
  const int r = idx / dim;
  const int c = idx % dim;
  const __nv_bfloat16* g = (r < prefix_len && g_pref) ? g_pref : g_tgt;
  out[idx] = f2b(b2f(x[idx]) + b2f(y[idx]) * b2f(g[c]));
}

__global__ void k_tanh_inplace_bf16(__nv_bfloat16* __restrict__ x, int n) {
  const int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i < n) x[i] = f2b(tanhf(b2f(x[i])));
}

__global__ void k_silu_bf16(const __nv_bfloat16* __restrict__ x, __nv_bfloat16* __restrict__ out,
                            int n) {
  const int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i < n) {
    const float v = b2f(x[i]);
    out[i] = f2b(v / (1.0f + expf(-v)));
  }
}

__global__ void k_gelu_tanh_bf16(const __nv_bfloat16* __restrict__ x,
                                 __nv_bfloat16* __restrict__ out, int n) {
  const int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i < n) {
    const float v = b2f(x[i]);
    const float c = 0.7978845608f * (v + 0.044715f * v * v * v);
    out[i] = f2b(0.5f * v * (1.0f + tanhf(c)));
  }
}

__global__ void k_gelu_exact_bf16(const __nv_bfloat16* __restrict__ x,
                                  __nv_bfloat16* __restrict__ out, int n) {
  const int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i < n) {
    const float v = b2f(x[i]);
    out[i] = f2b(0.5f * v * (1.0f + erff(v * 0.7071067811865475f)));
  }
}

__global__ void k_swiglu_fused_bf16(const __nv_bfloat16* __restrict__ gu,
                                    __nv_bfloat16* __restrict__ out, int rows, int hidden) {
  const int idx = blockIdx.x * blockDim.x + threadIdx.x;
  const int tot = rows * hidden;
  if (idx >= tot) return;
  const int r = idx / hidden;
  const int c = idx % hidden;
  const __nv_bfloat16* row = gu + static_cast<size_t>(r) * (2 * hidden);
  const float g = b2f(row[c]);
  const float u = b2f(row[hidden + c]);
  out[idx] = f2b((g / (1.0f + expf(-g))) * u);
}

__global__ void k_swiglu_split_bf16(const __nv_bfloat16* __restrict__ g,
                                    const __nv_bfloat16* __restrict__ u,
                                    __nv_bfloat16* __restrict__ out, int n) {
  const int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i < n) {
    const float gv = b2f(g[i]);
    out[i] = f2b((gv / (1.0f + expf(-gv))) * b2f(u[i]));
  }
}

__global__ void k_add_inplace_bf16(__nv_bfloat16* __restrict__ dst,
                                   const __nv_bfloat16* __restrict__ src, int n) {
  const int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i < n) dst[i] = f2b(b2f(dst[i]) + b2f(src[i]));
}

__global__ void k_add_indexed_bf16(__nv_bfloat16* __restrict__ hidden,
                                   const __nv_bfloat16* __restrict__ ds,
                                   const int32_t* __restrict__ idxs, int n_vis, int dim) {
  const int t = blockIdx.x;
  if (t >= n_vis) return;
  const int dst_row = idxs[t];
  __nv_bfloat16* hr = hidden + static_cast<size_t>(dst_row) * dim;
  const __nv_bfloat16* dr = ds + static_cast<size_t>(t) * dim;
  for (int i = threadIdx.x; i < dim; i += blockDim.x) {
    hr[i] = f2b(b2f(hr[i]) + b2f(dr[i]));
  }
}

__global__ void k_embed_gather_bf16(const __nv_bfloat16* __restrict__ table,
                                    const int32_t* __restrict__ ids,
                                    __nv_bfloat16* __restrict__ out, int n_toks, int dim) {
  const int t = blockIdx.x;
  if (t >= n_toks) return;
  const int id = ids[t];
  const __nv_bfloat16* src = table + static_cast<size_t>(id) * dim;
  __nv_bfloat16* dst = out + static_cast<size_t>(t) * dim;
  for (int i = threadIdx.x; i < dim; i += blockDim.x) dst[i] = src[i];
}

// ViT: QKV [N, 3, H, D] -> Q, K, V [N, H, D] + split-half 2D RoPE on Q, K.
__global__ void k_vit_split_qkv_rope(const __nv_bfloat16* __restrict__ qkv,
                                     const float* __restrict__ cos_h,
                                     const float* __restrict__ sin_h,
                                     __nv_bfloat16* __restrict__ q_out,
                                     __nv_bfloat16* __restrict__ k_out,
                                     __nv_bfloat16* __restrict__ v_out, int n_toks, int num_heads,
                                     int head_dim) {
  const int t = blockIdx.x;
  const int h = blockIdx.y;
  if (t >= n_toks || h >= num_heads) return;
  const int half = head_dim >> 1;
  const int d = threadIdx.x;
  if (d >= half) return;

  const size_t dim = static_cast<size_t>(num_heads) * head_dim;
  const __nv_bfloat16* base = qkv + static_cast<size_t>(t) * (3 * dim);
  const size_t ho = static_cast<size_t>(h) * head_dim;
  const __nv_bfloat16* qp = base + ho;
  const __nv_bfloat16* kp = base + dim + ho;
  const __nv_bfloat16* vp = base + 2 * dim + ho;

  const float c = cos_h[static_cast<size_t>(t) * half + d];
  const float s = sin_h[static_cast<size_t>(t) * half + d];

  const float q0 = b2f(qp[d]);
  const float q1 = b2f(qp[d + half]);
  const float k0 = b2f(kp[d]);
  const float k1 = b2f(kp[d + half]);

  const size_t dst_off = (static_cast<size_t>(t) * num_heads + h) * head_dim;
  q_out[dst_off + d] = f2b(q0 * c - q1 * s);
  q_out[dst_off + d + half] = f2b(q1 * c + q0 * s);
  k_out[dst_off + d] = f2b(k0 * c - k1 * s);
  k_out[dst_off + d + half] = f2b(k1 * c + k0 * s);
  v_out[dst_off + d] = vp[d];
  v_out[dst_off + d + half] = vp[d + half];
}

// Per-head RMSNorm + split-half MRoPE (Qwen3-VL-8B LLM) OR interleaved pair RoPE (DiT).
template <bool kInterleavedPair>
__global__ void k_qk_norm_rope(__nv_bfloat16* __restrict__ q, __nv_bfloat16* __restrict__ k,
                               const __nv_bfloat16* __restrict__ qw,
                               const __nv_bfloat16* __restrict__ kw,
                               const float* __restrict__ cos_h, const float* __restrict__ sin_h,
                               int n_toks, int h_q, int h_kv, int head_dim, float eps) {
  const int t = blockIdx.x;
  const int bh = blockIdx.y;  // [0..h_q-1] -> Q, [h_q..h_q+h_kv-1] -> K
  if (t >= n_toks || bh >= h_q + h_kv) return;
  const bool is_k = (bh >= h_q);
  const int h = is_k ? (bh - h_q) : bh;
  const int total_h = is_k ? h_kv : h_q;
  __nv_bfloat16* vec = (is_k ? k : q) + (static_cast<size_t>(t) * total_h + h) * head_dim;
  const __nv_bfloat16* nw = is_k ? kw : qw;

  const int half = head_dim >> 1;
  const int tid = threadIdx.x;  // 0 .. half-1 (64 threads for D=128)
  __shared__ float smem[32];

  float x0 = 0.0f, x1 = 0.0f;
  if (tid < half) {
    if constexpr (kInterleavedPair) {
      x0 = b2f(vec[2 * tid]);
      x1 = b2f(vec[2 * tid + 1]);
    } else {
      x0 = b2f(vec[tid]);
      x1 = b2f(vec[tid + half]);
    }
  }
  const float ss = x0 * x0 + x1 * x1;
  const float inv = rsqrtf(block_sum(ss, smem) / static_cast<float>(head_dim) + eps);
  if (tid < half) {
    const float c = cos_h[static_cast<size_t>(t) * half + tid];
    const float s = sin_h[static_cast<size_t>(t) * half + tid];
    if constexpr (kInterleavedPair) {
      const float w0 = nw ? b2f(nw[2 * tid]) : 1.0f;
      const float w1 = nw ? b2f(nw[2 * tid + 1]) : 1.0f;
      const float a = x0 * inv * w0;
      const float b = x1 * inv * w1;
      vec[2 * tid] = f2b(a * c - b * s);
      vec[2 * tid + 1] = f2b(a * s + b * c);
    } else {
      const float w0 = nw ? b2f(nw[tid]) : 1.0f;
      const float w1 = nw ? b2f(nw[tid + half]) : 1.0f;
      const float a = x0 * inv * w0;
      const float b = x1 * inv * w1;
      vec[tid] = f2b(a * c - b * s);
      vec[tid + half] = f2b(b * c + a * s);
    }
  }
}

// SM121 BF16 Tensor Core FlashAttention (`mma.sync.aligned.m16n8k16`, D=128, BC=64, BQ=64).
// Supports GQA (h_q / h_kv), full attention, causal attention, and Qwen-Image block-causal masks!
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
__device__ __forceinline__ void qi_fa_cp16(unsigned int s, const void* gmem, bool pred) {
  const int n = pred ? 16 : 0;
  asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;\n" ::"r"(s), "l"(gmem), "r"(n));
}

__device__ __forceinline__ void qi_fa_mma(float* c, const unsigned int* a, unsigned int b0,
                                          unsigned int b1) {
  asm volatile(
      "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
      "{%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%0,%1,%2,%3};\n"
      : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
      : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}

__device__ __forceinline__ unsigned int qi_fa_pack(float lo, float hi) {
  const __nv_bfloat162 v = __floats2bfloat162_rn(lo, hi);
  return *reinterpret_cast<const unsigned int*>(&v);
}

__device__ __forceinline__ float qi_fa_ex2(float x) {
  float y;
  asm("ex2.approx.ftz.f32 %0, %1;\n" : "=f"(y) : "f"(x));
  return y;
}

__device__ __forceinline__ unsigned int qi_fa128_at(unsigned int base, unsigned int row,
                                                    unsigned int chunk) {
  return base + (row * 128u + ((chunk ^ (row & 7u)) * 8u)) * 2u;
}
#endif

__global__ void __launch_bounds__(128, 2)
    k_flash_attn_d128_tc(const __nv_bfloat16* __restrict__ Q,
                         const __nv_bfloat16* __restrict__ K,
                         const __nv_bfloat16* __restrict__ V, __nv_bfloat16* __restrict__ O, int sq,
                         int sk, int h_q, int h_kv, bool causal,
                         const int32_t* __restrict__ seg_end,
                         const uint8_t* __restrict__ seg_is_causal) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
  constexpr unsigned int BQ = 64u;
  constexpr unsigned int BC = 64u;
  constexpr unsigned int HD = 128u;
  constexpr unsigned int N_TILES = BC / 8u;   // 8
  constexpr unsigned int NP = N_TILES / 2u;   // 4
  constexpr unsigned int KK = BC / 16u;       // 4
  constexpr unsigned int ISSUE_ITERS = BC / 8u;  // 8
  constexpr float kScaleLog2E = 0.08838834764831843f * 1.4426950408889634f;

  __shared__ __align__(128) __nv_bfloat16 Ks[BC * HD];
  __shared__ __align__(128) __nv_bfloat16 Vs[BC * HD];

  const unsigned int q0 = blockIdx.x * BQ;
  const unsigned int head = blockIdx.y;
  const unsigned int tid = threadIdx.x;
  const unsigned int warp = tid >> 5;
  const unsigned int lane = tid & 31u;
  if (q0 >= static_cast<unsigned int>(sq)) return;

  const unsigned int hk = head / static_cast<unsigned int>(h_q / h_kv);
  const unsigned int g8 = lane >> 2;
  const unsigned int t2 = (lane & 3u) * 2u;
  const unsigned int r_base = q0 + warp * 16u;
  const unsigned int r0 = r_base + g8;
  const unsigned int r1 = r0 + 8u;
  const bool warp_rows = r_base < static_cast<unsigned int>(sq);

  auto row_j_end = [&](unsigned int r) -> unsigned int {
    if (r >= static_cast<unsigned int>(sq)) return 0u;
    unsigned int je = static_cast<unsigned int>(sk);
    if (seg_end != nullptr && seg_is_causal != nullptr) {
      je = seg_is_causal[r] ? (r + 1u) : static_cast<unsigned int>(seg_end[r]);
    } else if (causal) {
      je = r + 1u;
    }
    return min(je, static_cast<unsigned int>(sk));
  };
  const unsigned int je0 = row_j_end(r0);
  const unsigned int je1 = row_j_end(r1);
  // Compute upper bound of KV rows needed by any row in this 64-row block
  unsigned int blk_max_je = static_cast<unsigned int>(sk);
  if (seg_end != nullptr && seg_is_causal != nullptr) {
    const unsigned int last_r = min(q0 + BQ - 1u, static_cast<unsigned int>(sq - 1));
    blk_max_je = min(static_cast<unsigned int>(seg_end[last_r]), static_cast<unsigned int>(sk));
  } else if (causal) {
    blk_max_je = min(q0 + BQ, static_cast<unsigned int>(sk));
  }

  const size_t q_stride = static_cast<size_t>(h_q) * HD;
  const size_t kv_stride = static_cast<size_t>(h_kv) * HD;

  unsigned int qf[8][4];
  {
    const unsigned int cr0 = min(r0, static_cast<unsigned int>(sq - 1));
    const unsigned int cr1 = min(r1, static_cast<unsigned int>(sq - 1));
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

  auto issue = [&](unsigned int dst, const __nv_bfloat16* src, int t) {
    const unsigned int chunk = tid & 15u;
#pragma unroll
    for (unsigned int i = 0; i < ISSUE_ITERS; ++i) {
      const unsigned int row = (tid >> 4) + i * 8u;
      const unsigned int pos = static_cast<unsigned int>(t) * BC + row;
      const bool ok = pos < static_cast<unsigned int>(sk);
      const size_t off = ok ? (static_cast<size_t>(pos) * kv_stride + hk * HD + chunk * 8u) : 0u;
      qi_fa_cp16(qi_fa128_at(dst, row, chunk), src + off, ok);
    }
    asm volatile("cp.async.commit_group;\n" ::);
  };

  float acc[16][4];
#pragma unroll
  for (int i = 0; i < 16; ++i) acc[i][0] = acc[i][1] = acc[i][2] = acc[i][3] = 0.0f;
  float m0 = -INFINITY, m1 = -INFINITY, l0 = 0.0f, l1 = 0.0f;

  const int num_tiles = static_cast<int>((blk_max_je + BC - 1u) / BC);
  if (num_tiles > 0) issue(ks, K, 0);

  for (int t = 0; t < num_tiles; ++t) {
    const unsigned int kt = static_cast<unsigned int>(t) * BC;
    asm volatile("cp.async.wait_group 0;\n" ::);
    __syncthreads();
    issue(vs, V, t);

    float s[N_TILES][4];
    const bool lane_active = warp_rows && (kt < max(je0, je1));
    const bool warp_active = (__any_sync(0xffffffffu, lane_active) != 0);
    if (warp_active) {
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
                       : "r"(qi_fa128_at(ks, key, chunk)));
          qi_fa_mma(s[2 * np], qf[k], b0, b1);
          qi_fa_mma(s[2 * np + 1], qf[k], b2, b3);
        }
      }
#pragma unroll
      for (unsigned int n = 0; n < N_TILES; ++n) {
#pragma unroll
        for (int j = 0; j < 4; ++j) s[n][j] *= kScaleLog2E;
      }
      if (kt + BC > je0 || kt + BC > je1) {
#pragma unroll
        for (unsigned int n = 0; n < N_TILES; ++n) {
          const unsigned int k_lo = kt + n * 8u + t2;
          const unsigned int k_hi = k_lo + 1u;
          if (k_lo >= je0) s[n][0] = -INFINITY;
          if (k_hi >= je0) s[n][1] = -INFINITY;
          if (k_lo >= je1) s[n][2] = -INFINITY;
          if (k_hi >= je1) s[n][3] = -INFINITY;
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
      const float e0 = (m0 == -INFINITY) ? 0.0f : qi_fa_ex2(m0 - u0);
      const float e1 = (m1 == -INFINITY) ? 0.0f : qi_fa_ex2(m1 - u1);
      m0 = nm0;
      m1 = nm1;
      float ps0 = 0.0f, ps1 = 0.0f;
#pragma unroll
      for (unsigned int n = 0; n < N_TILES; ++n) {
        s[n][0] = (s[n][0] == -INFINITY) ? 0.0f : qi_fa_ex2(s[n][0] - u0);
        s[n][1] = (s[n][1] == -INFINITY) ? 0.0f : qi_fa_ex2(s[n][1] - u0);
        s[n][2] = (s[n][2] == -INFINITY) ? 0.0f : qi_fa_ex2(s[n][2] - u1);
        s[n][3] = (s[n][3] == -INFINITY) ? 0.0f : qi_fa_ex2(s[n][3] - u1);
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

    if (warp_active) {
#pragma unroll
      for (unsigned int kk = 0; kk < KK; ++kk) {
        const unsigned int pa[4] = {
            qi_fa_pack(s[2 * kk][0], s[2 * kk][1]),
            qi_fa_pack(s[2 * kk][2], s[2 * kk][3]),
            qi_fa_pack(s[2 * kk + 1][0], s[2 * kk + 1][1]),
            qi_fa_pack(s[2 * kk + 1][2], s[2 * kk + 1][3]),
        };
#pragma unroll
        for (int dp = 0; dp < 8; ++dp) {
          const unsigned int i4 = lane >> 3;
          const unsigned int key = 16u * kk + 8u * (i4 & 1u) + (lane & 7u);
          const unsigned int chunk = 2u * dp + (i4 >> 1);
          unsigned int v0, v1, v2, v3;
          asm volatile("ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0,%1,%2,%3}, [%4];\n"
                       : "=r"(v0), "=r"(v1), "=r"(v2), "=r"(v3)
                       : "r"(qi_fa128_at(vs, key, chunk)));
          qi_fa_mma(acc[2 * dp], pa, v0, v1);
          qi_fa_mma(acc[2 * dp + 1], pa, v2, v3);
        }
      }
    }
  }
  asm volatile("cp.async.wait_group 0;\n" ::);

  if (!warp_rows) return;
  const float inv0 = (l0 > 0.0f) ? (1.0f / l0) : 0.0f;
  const float inv1 = (l1 > 0.0f) ? (1.0f / l1) : 0.0f;
#pragma unroll
  for (int d = 0; d < 16; ++d) {
    const unsigned int col = head * HD + d * 8u + t2;
    if (r0 < static_cast<unsigned int>(sq)) {
      *reinterpret_cast<__nv_bfloat162*>(O + static_cast<size_t>(r0) * q_stride + col) =
          __floats2bfloat162_rn(acc[d][0] * inv0, acc[d][1] * inv0);
    }
    if (r1 < static_cast<unsigned int>(sq)) {
      *reinterpret_cast<__nv_bfloat162*>(O + static_cast<size_t>(r1) * q_stride + col) =
          __floats2bfloat162_rn(acc[d][2] * inv1, acc[d][3] * inv1);
    }
  }
#endif
}

// Fast Online-Softmax FlashAttention for D <= 128 (fallback for ViT D=72).
// One warp (32 threads) per query row & head, tiling KV in 32-row chunks.
template <int kHeadDim>
__global__ void k_flash_attn_warp(const __nv_bfloat16* __restrict__ q,
                                  const __nv_bfloat16* __restrict__ k,
                                  const __nv_bfloat16* __restrict__ v,
                                  __nv_bfloat16* __restrict__ out, int sq, int sk, int h_q,
                                  int h_kv, bool causal, const int32_t* __restrict__ seg_end,
                                  const uint8_t* __restrict__ seg_is_causal) {
  constexpr int kWarpsPerBlock = 4;
  constexpr int kElemsPerLane = (kHeadDim + 31) / 32;  // 4 for D=128, 3 for D=72

  const int wid = threadIdx.x >> 5;
  const int lane = threadIdx.x & 31;
  const int qi = blockIdx.x * kWarpsPerBlock + wid;
  const int h = blockIdx.y;
  if (qi >= sq || h >= h_q) return;

  const int gqa_div = h_q / h_kv;
  const int hk = h / gqa_div;
  const float scale = rsqrtf(static_cast<float>(kHeadDim));

  int j_end = sk;
  if (seg_end != nullptr && seg_is_causal != nullptr) {
    j_end = seg_is_causal[qi] ? (qi + 1) : seg_end[qi];
    if (j_end > sk) j_end = sk;
  } else if (causal) {
    j_end = qi + 1;
    if (j_end > sk) j_end = sk;
  }

  const __nv_bfloat16* q_row = q + (static_cast<size_t>(qi) * h_q + h) * kHeadDim;
  float q_reg[kElemsPerLane];
  float acc[kElemsPerLane];
#pragma unroll
  for (int e = 0; e < kElemsPerLane; ++e) {
    const int d = lane + e * 32;
    q_reg[e] = (d < kHeadDim) ? (b2f(q_row[d]) * scale) : 0.0f;
    acc[e] = 0.0f;
  }

  float m_i = -1e30f;
  float l_i = 0.0f;
  const size_t kv_stride = static_cast<size_t>(h_kv) * kHeadDim;
  const __nv_bfloat16* k_base = k + static_cast<size_t>(hk) * kHeadDim;
  const __nv_bfloat16* v_base = v + static_cast<size_t>(hk) * kHeadDim;

  for (int j = 0; j < j_end; ++j) {
    const __nv_bfloat16* kr = k_base + static_cast<size_t>(j) * kv_stride;
    float dot = 0.0f;
#pragma unroll
    for (int e = 0; e < kElemsPerLane; ++e) {
      const int d = lane + e * 32;
      if (d < kHeadDim) dot += q_reg[e] * b2f(kr[d]);
    }
    // Warp all-reduce dot
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) dot += __shfl_xor_sync(0xffffffffu, dot, o);

    const float m_new = fmaxf(m_i, dot);
    const float alpha = __expf(m_i - m_new);
    const float p = __expf(dot - m_new);
    l_i = l_i * alpha + p;
    m_i = m_new;

    const __nv_bfloat16* vr = v_base + static_cast<size_t>(j) * kv_stride;
#pragma unroll
    for (int e = 0; e < kElemsPerLane; ++e) {
      const int d = lane + e * 32;
      if (d < kHeadDim) acc[e] = acc[e] * alpha + p * b2f(vr[d]);
    }
  }

  const float inv_l = (l_i > 0.0f) ? __frcp_rn(l_i) : 0.0f;
  __nv_bfloat16* o_row = out + (static_cast<size_t>(qi) * h_q + h) * kHeadDim;
#pragma unroll
  for (int e = 0; e < kElemsPerLane; ++e) {
    const int d = lane + e * 32;
    if (d < kHeadDim) o_row[d] = f2b(acc[e] * inv_l);
  }
}

__global__ void k_euler_step(float* __restrict__ x_f32, const __nv_bfloat16* __restrict__ vel_bf16,
                             __nv_bfloat16* __restrict__ x_bf16, int n, float dt) {
  const int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i < n) {
    const float v = x_f32[i] + dt * b2f(vel_bf16[i]);
    x_f32[i] = v;
    if (x_bf16) x_bf16[i] = f2b(v);
  }
}

__global__ void k_vae_in_to_tokens(const float* __restrict__ z_chw, const float* __restrict__ mean,
                                   const float* __restrict__ stdd, __nv_bfloat16* __restrict__ tok,
                                   int hw) {
  const int idx = blockIdx.x * blockDim.x + threadIdx.x;
  const int tot = hw * 64;
  if (idx >= tot) return;
  const int pos = idx >> 6;
  const int c = idx & 63;
  const float v = (z_chw[static_cast<size_t>(c) * hw + pos] - mean[c]) / stdd[c];
  tok[idx] = f2b(v);
}

__global__ void k_tokens_to_vae_out(const float* __restrict__ tok_f32,
                                    const float* __restrict__ mean, const float* __restrict__ stdd,
                                    float* __restrict__ z_chw, int hw) {
  const int idx = blockIdx.x * blockDim.x + threadIdx.x;
  const int tot = hw * 64;
  if (idx >= tot) return;
  const int pos = idx >> 6;
  const int c = idx & 63;
  z_chw[static_cast<size_t>(c) * hw + pos] = tok_f32[idx] * stdd[c] + mean[c];
}

__global__ void k_rgba_u8_to_nchw(const uint8_t* __restrict__ rgba, float* __restrict__ nchw,
                                  int hw) {
  const int idx = blockIdx.x * blockDim.x + threadIdx.x;
  if (idx >= hw) return;
  const uint8_t* p = rgba + idx * 4;
  nchw[0 * hw + idx] = static_cast<float>(p[0]) * (2.0f / 255.0f) - 1.0f;
  nchw[1 * hw + idx] = static_cast<float>(p[1]) * (2.0f / 255.0f) - 1.0f;
  nchw[2 * hw + idx] = static_cast<float>(p[2]) * (2.0f / 255.0f) - 1.0f;
  nchw[3 * hw + idx] = static_cast<float>(p[3]) * (2.0f / 255.0f) - 1.0f;
}

__global__ void k_nchw_to_rgba_u8(const float* __restrict__ nchw, uint8_t* __restrict__ rgba,
                                  int hw) {
  const int idx = blockIdx.x * blockDim.x + threadIdx.x;
  if (idx >= hw) return;
  auto clamp_u8 = [](float x) -> uint8_t {
    float v = (x * 0.5f + 0.5f) * 255.0f;
    v = fminf(fmaxf(v, 0.0f), 255.0f);
    return static_cast<uint8_t>(lrintf(v));
  };
  uint8_t* p = rgba + idx * 4;
  p[0] = clamp_u8(nchw[0 * hw + idx]);
  p[1] = clamp_u8(nchw[1 * hw + idx]);
  p[2] = clamp_u8(nchw[2 * hw + idx]);
  p[3] = clamp_u8(nchw[3 * hw + idx]);
}

}  // namespace

bool nvfp4_cublaslt_available() { return qi_ctx().ensure(); }
void release_cublas_workspace() noexcept { qi_ctx().release_workspace(); }

bool gemm_bf16_tn(const void* in_bf16, const void* w_bf16, void* out_bf16, int m, int n, int k,
                  cudaStream_t stream, const void* bias_bf16) {
  auto& ctx = qi_ctx();
  if (!ctx.ensure()) return false;
  cublasSetStream(ctx.blas, stream);
  const float alpha = 1.0f, beta = 0.0f;
  // Row-major out[M,N] = in[M,K] @ w[N,K]^T  <=>  Col-major out^T[N,M] = w^T[N,K] @ in^T[K,M]
  const cublasStatus_t st =
      cublasGemmEx(ctx.blas, CUBLAS_OP_T, CUBLAS_OP_N, n, m, k, &alpha, w_bf16, CUDA_R_16BF, k,
                   in_bf16, CUDA_R_16BF, k, &beta, out_bf16, CUDA_R_16BF, n, CUBLAS_COMPUTE_32F,
                   CUBLAS_GEMM_DEFAULT_TENSOR_OP);
  if (st != CUBLAS_STATUS_SUCCESS) return false;
  if (bias_bf16 != nullptr) {
    const int tot = m * n;
    k_add_bias_bf16<<<(tot + 255) / 256, 256, 0, stream>>>(
        static_cast<__nv_bfloat16*>(out_bf16), static_cast<const __nv_bfloat16*>(bias_bf16), m, n);
  }
  return true;
}

void launch_quantize_bf16_to_nvfp4_swizzled(const void* in_bf16, std::uint8_t* out_fp4,
                                            std::uint8_t* out_sf_swz, int m, int k,
                                            cudaStream_t stream) {
  const int m_pad = (m + 127) & ~127;
  const int k_sf = k >> 4;
  const int k_sf_pad = (k_sf + 3) & ~3;
  dim3 block(128);
  dim3 grid((k_sf_pad + 127) / 128, m_pad);
  k_quant_bf16_nvfp4_swz<<<grid, block, 0, stream>>>(static_cast<const __nv_bfloat16*>(in_bf16),
                                                     out_fp4, out_sf_swz, m, k, m_pad, k_sf_pad);
}

bool gemm_nvfp4_tn_prequant(const std::uint8_t* act_fp4, const std::uint8_t* act_sf_swz,
                            const void* w_fp4, const std::uint8_t* w_sf_swz, float w_scale2,
                            void* out_bf16, int m, int n, int k, cudaStream_t stream,
                            const void* bias_bf16) {
  auto& ctx = qi_ctx();
  if (!ctx.ensure()) return false;
  Nvfp4Problem prob;
  if (!prob.init(static_cast<std::uint32_t>(m), static_cast<std::uint32_t>(n),
                 static_cast<std::uint32_t>(k), w_sf_swz, act_sf_swz, bias_bf16)) {
    return false;
  }
  const AlgoKey key{static_cast<std::uint32_t>(m), static_cast<std::uint32_t>(n),
                    static_cast<std::uint32_t>(k), bias_bf16 != nullptr};
  cublasLtMatmulAlgo_t algo{};
  bool found = false;
  {
    std::lock_guard<std::mutex> lk(ctx.mu);
    for (const auto& kv : ctx.algo_cache) {
      if (kv.first == key) {
        algo = kv.second;
        found = true;
        break;
      }
    }
  }
  const float alpha = w_scale2;
  const float beta = 0.0f;
  if (!found) {
    cublasLtMatmulPreference_t pref = nullptr;
    if (cublasLtMatmulPreferenceCreate(&pref) != CUBLAS_STATUS_SUCCESS) return false;
    const std::size_t ws = kLtWorkspaceBytes;
    (void)cublasLtMatmulPreferenceSetAttribute(pref, CUBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES, &ws,
                                               sizeof(ws));
    cublasLtMatmulHeuristicResult_t cands[kMaxHeuristics]{};
    int returned = 0;
    const cublasStatus_t hst = cublasLtMatmulAlgoGetHeuristic(
        ctx.lt, prob.desc, prob.la, prob.lb, prob.lc, prob.ld, pref, kMaxHeuristics, cands,
        &returned);
    cublasLtMatmulPreferenceDestroy(pref);
    if (hst != CUBLAS_STATUS_SUCCESS || returned <= 0) return false;
    bool any_ok = false;
    for (int i = 0; i < std::min(returned, kMaxHeuristics); ++i) {
      if (cublasLtMatmul(ctx.lt, prob.desc, &alpha, w_fp4, prob.la, act_fp4, prob.lb, &beta,
                         out_bf16, prob.lc, out_bf16, prob.ld, &cands[i].algo, ctx.workspace,
                         kLtWorkspaceBytes, stream) == CUBLAS_STATUS_SUCCESS) {
        algo = cands[i].algo;
        any_ok = true;
        break;
      }
    }
    if (!any_ok) return false;
    {
      std::lock_guard<std::mutex> lk(ctx.mu);
      ctx.algo_cache.emplace_back(key, algo);
    }
    return true;
  }
  return cublasLtMatmul(ctx.lt, prob.desc, &alpha, w_fp4, prob.la, act_fp4, prob.lb, &beta,
                        out_bf16, prob.lc, out_bf16, prob.ld, &algo, ctx.workspace,
                        kLtWorkspaceBytes, stream) == CUBLAS_STATUS_SUCCESS;
}

void launch_rmsnorm_bf16(const void* x, const void* w, void* out, int rows, int dim, float eps,
                         bool zero_centered, cudaStream_t stream) {
  k_rmsnorm_bf16<<<rows, 256, 0, stream>>>(
      static_cast<const __nv_bfloat16*>(x), static_cast<const __nv_bfloat16*>(w),
      static_cast<__nv_bfloat16*>(out), dim, eps, zero_centered);
}

void launch_layernorm_bf16(const void* x, const void* w, const void* b, void* out, int rows,
                           int dim, float eps, cudaStream_t stream) {
  k_layernorm_bf16<<<rows, 256, 0, stream>>>(
      static_cast<const __nv_bfloat16*>(x), static_cast<const __nv_bfloat16*>(w),
      static_cast<const __nv_bfloat16*>(b), static_cast<__nv_bfloat16*>(out), dim, eps);
}

void launch_dit_adaln_scale_bf16(const void* x, const void* scale_prefix, const void* scale_target,
                                 void* out, int rows, int prefix_len, int dim, float eps,
                                 cudaStream_t stream) {
  k_dit_adaln_scale_bf16<<<rows, 256, 0, stream>>>(
      static_cast<const __nv_bfloat16*>(x), static_cast<const __nv_bfloat16*>(scale_prefix),
      static_cast<const __nv_bfloat16*>(scale_target), static_cast<__nv_bfloat16*>(out), prefix_len,
      dim, eps);
}

void launch_dit_gated_residual_bf16(const void* x, const void* y, const void* gate_prefix,
                                    const void* gate_target, void* out, int rows, int prefix_len,
                                    int dim, cudaStream_t stream) {
  const int tot = rows * dim;
  k_dit_gated_res_bf16<<<(tot + 255) / 256, 256, 0, stream>>>(
      static_cast<const __nv_bfloat16*>(x), static_cast<const __nv_bfloat16*>(y),
      static_cast<const __nv_bfloat16*>(gate_prefix),
      static_cast<const __nv_bfloat16*>(gate_target), static_cast<__nv_bfloat16*>(out), rows,
      prefix_len, dim);
}

void launch_tanh_inplace_bf16(void* x, int n, cudaStream_t stream) {
  k_tanh_inplace_bf16<<<(n + 255) / 256, 256, 0, stream>>>(static_cast<__nv_bfloat16*>(x), n);
}

void launch_silu_bf16(const void* x, void* out, int n, cudaStream_t stream) {
  k_silu_bf16<<<(n + 255) / 256, 256, 0, stream>>>(static_cast<const __nv_bfloat16*>(x),
                                                   static_cast<__nv_bfloat16*>(out), n);
}

void launch_gelu_tanh_bf16(const void* x, void* out, int n, cudaStream_t stream) {
  k_gelu_tanh_bf16<<<(n + 255) / 256, 256, 0, stream>>>(static_cast<const __nv_bfloat16*>(x),
                                                        static_cast<__nv_bfloat16*>(out), n);
}

void launch_gelu_exact_bf16(const void* x, void* out, int n, cudaStream_t stream) {
  k_gelu_exact_bf16<<<(n + 255) / 256, 256, 0, stream>>>(static_cast<const __nv_bfloat16*>(x),
                                                         static_cast<__nv_bfloat16*>(out), n);
}

void launch_swiglu_fused_bf16(const void* gate_up, void* out, int rows, int hidden,
                              cudaStream_t stream) {
  const int tot = rows * hidden;
  k_swiglu_fused_bf16<<<(tot + 255) / 256, 256, 0, stream>>>(
      static_cast<const __nv_bfloat16*>(gate_up), static_cast<__nv_bfloat16*>(out), rows, hidden);
}

void launch_swiglu_split_bf16(const void* gate, const void* up, void* out, int n,
                              cudaStream_t stream) {
  k_swiglu_split_bf16<<<(n + 255) / 256, 256, 0, stream>>>(
      static_cast<const __nv_bfloat16*>(gate), static_cast<const __nv_bfloat16*>(up),
      static_cast<__nv_bfloat16*>(out), n);
}

void launch_add_inplace_bf16(void* dst, const void* addend, int n, cudaStream_t stream) {
  k_add_inplace_bf16<<<(n + 255) / 256, 256, 0, stream>>>(
      static_cast<__nv_bfloat16*>(dst), static_cast<const __nv_bfloat16*>(addend), n);
}

void launch_add_indexed_bf16(void* hidden, const void* ds_feats, const std::int32_t* tok_indices,
                             int n_vis_toks, int dim, cudaStream_t stream) {
  if (n_vis_toks <= 0) return;
  k_add_indexed_bf16<<<n_vis_toks, 256, 0, stream>>>(
      static_cast<__nv_bfloat16*>(hidden), static_cast<const __nv_bfloat16*>(ds_feats),
      tok_indices, n_vis_toks, dim);
}

void launch_embed_gather_bf16(const void* table_bf16, const std::int32_t* ids, void* out_bf16,
                              int n_toks, int dim, cudaStream_t stream) {
  if (n_toks <= 0) return;
  k_embed_gather_bf16<<<n_toks, 256, 0, stream>>>(static_cast<const __nv_bfloat16*>(table_bf16),
                                                  ids, static_cast<__nv_bfloat16*>(out_bf16),
                                                  n_toks, dim);
}

void launch_vit_split_qkv_rope_bf16(const void* qkv, const float* cos_half, const float* sin_half,
                                    void* q_out, void* k_out, void* v_out, int n_toks,
                                    int num_heads, int head_dim, cudaStream_t stream) {
  dim3 grid(n_toks, num_heads);
  dim3 block((head_dim / 2 + 31) & ~31);
  k_vit_split_qkv_rope<<<grid, block, 0, stream>>>(
      static_cast<const __nv_bfloat16*>(qkv), cos_half, sin_half,
      static_cast<__nv_bfloat16*>(q_out), static_cast<__nv_bfloat16*>(k_out),
      static_cast<__nv_bfloat16*>(v_out), n_toks, num_heads, head_dim);
}

void launch_qwen3_qk_norm_mrope_bf16(void* q, void* k, const void* q_norm_w, const void* k_norm_w,
                                     const float* cos_half, const float* sin_half, int n_toks,
                                     int h_q, int h_kv, int head_dim, float eps,
                                     cudaStream_t stream) {
  dim3 grid(n_toks, h_q + h_kv);
  dim3 block(std::max(64, (head_dim / 2 + 31) & ~31));
  k_qk_norm_rope<false><<<grid, block, 0, stream>>>(
      static_cast<__nv_bfloat16*>(q), static_cast<__nv_bfloat16*>(k),
      static_cast<const __nv_bfloat16*>(q_norm_w), static_cast<const __nv_bfloat16*>(k_norm_w),
      cos_half, sin_half, n_toks, h_q, h_kv, head_dim, eps);
}

void launch_dit_qk_norm_rope_interleaved_bf16(void* q, void* k, const void* q_norm_w,
                                              const void* k_norm_w, const float* cos_half,
                                              const float* sin_half, int n_toks, int num_heads,
                                              int head_dim, float eps, cudaStream_t stream) {
  dim3 grid(n_toks, 2 * num_heads);
  dim3 block(std::max(64, (head_dim / 2 + 31) & ~31));
  k_qk_norm_rope<true><<<grid, block, 0, stream>>>(
      static_cast<__nv_bfloat16*>(q), static_cast<__nv_bfloat16*>(k),
      static_cast<const __nv_bfloat16*>(q_norm_w), static_cast<const __nv_bfloat16*>(k_norm_w),
      cos_half, sin_half, n_toks, num_heads, num_heads, head_dim, eps);
}

void launch_flash_attn_bf16(const void* q, const void* k, const void* v, void* out, int sq, int sk,
                            int h_q, int h_kv, int head_dim, bool causal,
                            const std::int32_t* seg_end, const std::uint8_t* seg_is_causal,
                            cudaStream_t stream) {
  if (head_dim == 128) {
    dim3 grid((sq + 63) / 64, h_q);
    dim3 block(128);
    k_flash_attn_d128_tc<<<grid, block, 0, stream>>>(
        static_cast<const __nv_bfloat16*>(q), static_cast<const __nv_bfloat16*>(k),
        static_cast<const __nv_bfloat16*>(v), static_cast<__nv_bfloat16*>(out), sq, sk, h_q, h_kv,
        causal, seg_end, seg_is_causal);
    return;
  }
  constexpr int kWarpsPerBlock = 4;
  dim3 grid((sq + kWarpsPerBlock - 1) / kWarpsPerBlock, h_q);
  dim3 block(kWarpsPerBlock * 32);
  k_flash_attn_warp<72><<<grid, block, 0, stream>>>(
      static_cast<const __nv_bfloat16*>(q), static_cast<const __nv_bfloat16*>(k),
      static_cast<const __nv_bfloat16*>(v), static_cast<__nv_bfloat16*>(out), sq, sk, h_q, h_kv,
      causal, seg_end, seg_is_causal);
}

void launch_euler_step_f32_vel_bf16(float* x_f32, const void* vel_bf16, void* x_bf16_out, int n,
                                    float dt, cudaStream_t stream) {
  k_euler_step<<<(n + 255) / 256, 256, 0, stream>>>(
      x_f32, static_cast<const __nv_bfloat16*>(vel_bf16),
      static_cast<__nv_bfloat16*>(x_bf16_out), n, dt);
}

__global__ void k_cut_tile(const float* whole, float* tile, int channels, Tile y, Tile x, int width, int height) {
  const int h = y.to - y.from, w = x.to - x.from;
  const long i = static_cast<long>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (i >= static_cast<long>(channels) * h * w) return;
  const int c = static_cast<int>(i / (h * w)), row = static_cast<int>(i / w % h), col = static_cast<int>(i % w);
  tile[i] = whole[(static_cast<long>(c) * height + y.from + row) * width + x.from + col];
}

__global__ void k_lay_tile(const float* tile, float* whole, int channels, Tile y, Tile x, int width, int height, int fade) {
  const int h = y.to - y.from, w = x.to - x.from;
  const long i = static_cast<long>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (i >= static_cast<long>(channels) * h * w) return;
  const int c = static_cast<int>(i / (h * w)), row = y.from + static_cast<int>(i / w % h), col = x.from + static_cast<int>(i % w);
  whole[(static_cast<long>(c) * height + row) * width + col] +=
      y.weight(row, height, fade) * x.weight(col, width, fade) * tile[i];
}

void launch_cut_tile_f32(const float* whole, float* tile, int channels, const Tile& y, const Tile& x, int width,
                         int height, cudaStream_t stream) {
  const long n = static_cast<long>(channels) * (y.to - y.from) * (x.to - x.from);
  k_cut_tile<<<static_cast<unsigned>((n + 255) / 256), 256, 0, stream>>>(whole, tile, channels, y, x, width, height);
}

void launch_lay_tile_f32(const float* tile, float* whole, int channels, const Tile& y, const Tile& x, int width,
                         int height, int fade, cudaStream_t stream) {
  const long n = static_cast<long>(channels) * (y.to - y.from) * (x.to - x.from);
  k_lay_tile<<<static_cast<unsigned>((n + 255) / 256), 256, 0, stream>>>(tile, whole, channels, y, x, width, height, fade);
}

void launch_vae_latent_in_f32_to_tokens_bf16(const float* z_chw, const float* mean_64,
                                             const float* std_64, void* tok_bf16, int h_lat,
                                             int w_lat, cudaStream_t stream) {
  const int hw = h_lat * w_lat;
  const int tot = hw * 64;
  k_vae_in_to_tokens<<<(tot + 255) / 256, 256, 0, stream>>>(
      z_chw, mean_64, std_64, static_cast<__nv_bfloat16*>(tok_bf16), hw);
}

void launch_vae_latent_out_f32_to_chw_f32(const float* tok_f32, const float* mean_64,
                                          const float* std_64, float* z_chw, int h_lat, int w_lat,
                                          cudaStream_t stream) {
  const int hw = h_lat * w_lat;
  const int tot = hw * 64;
  k_tokens_to_vae_out<<<(tot + 255) / 256, 256, 0, stream>>>(tok_f32, mean_64, std_64, z_chw, hw);
}

void launch_rgba_u8_to_nchw_f32(const std::uint8_t* rgba_u8, float* nchw_f32, int h, int w,
                                cudaStream_t stream) {
  const int hw = h * w;
  k_rgba_u8_to_nchw<<<(hw + 255) / 256, 256, 0, stream>>>(rgba_u8, nchw_f32, hw);
}

void launch_nchw_f32_to_rgba_u8(const float* nchw_f32, std::uint8_t* rgba_u8, int h, int w,
                                cudaStream_t stream) {
  const int hw = h * w;
  k_nchw_to_rgba_u8<<<(hw + 255) / 256, 256, 0, stream>>>(nchw_f32, rgba_u8, hw);
}

}  // namespace glitter::kernels::qwen_image
