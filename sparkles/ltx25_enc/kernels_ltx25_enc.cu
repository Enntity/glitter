#include "kernels_ltx25_enc.hpp"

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

namespace glitter::kernels::ltx25_enc {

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

struct EncCublasCtx {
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
    if (cudaMalloc(&workspace, kLtWorkspaceBytes) != cudaSuccess) return false;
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

  ~EncCublasCtx() {
    if (workspace) cudaFree(workspace);
    if (lt) cublasLtDestroy(lt);
    if (blas) cublasDestroy(blas);
  }
};

EncCublasCtx& enc_ctx() {
  static EncCublasCtx ctx;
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

__device__ __forceinline__ void quant16_pack_lo_even(const float v[16], float amax, uint8_t& sf_out,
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
    // Matches pack_avatarlive.py / kernels_ltx23.cu: even in low nibble [3:0], odd in high [7:4]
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
    const unsigned int b = float_to_e2m1_fallback(v[2 * k] * inv) |
                           (float_to_e2m1_fallback(v[2 * k + 1] * inv) << 4);
    p0 |= b << (8 * k);
  }
#pragma unroll
  for (int k = 0; k < 4; ++k) {
    const unsigned int b = float_to_e2m1_fallback(v[8 + 2 * k] * inv) |
                           (float_to_e2m1_fallback(v[8 + 2 * k + 1] * inv) << 4);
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
    if (r < m_pad && kb < k_sf) {
      reinterpret_cast<uint2*>(out_fp4 + static_cast<size_t>(r) * (k >> 1))[kb] = make_uint2(0u, 0u);
    }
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
  quant16_pack_lo_even(vals, amax, sf, pk);
  reinterpret_cast<uint2*>(out_fp4 + static_cast<size_t>(r) * (k >> 1))[kb] = pk;
  out_sf[sf_swz_idx(static_cast<unsigned int>(r), static_cast<unsigned int>(kb),
                    static_cast<unsigned int>(k_sf_pad))] = sf;
}

__global__ void k_add_bias_bf16(__nv_bfloat16* __restrict__ out,
                                const __nv_bfloat16* __restrict__ bias, int m, int n) {
  const int idx = blockIdx.x * blockDim.x + threadIdx.x;
  const int tot = m * n;
  if (idx >= tot) return;
  out[idx] = f2b(b2f(out[idx]) + b2f(bias[idx % n]));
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
  const float out = smem[0];
  __syncthreads();
  return out;
}

__device__ __forceinline__ float gelu_tanh_f(float x) {
  constexpr float kC = 0.7978845608028654f;  // sqrt(2 / pi)
  const float u = kC * (x + 0.044715f * x * x * x);
  return 0.5f * x * (1.0f + tanhf(u));
}

__global__ void k_rmsnorm_bf16(const __nv_bfloat16* __restrict__ x,
                               const __nv_bfloat16* __restrict__ w, __nv_bfloat16* __restrict__ out,
                               int dim, float eps) {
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
    const float wt = w ? b2f(w[i]) : 1.0f;
    yr[i] = f2b(b2f(xr[i]) * inv * wt);
  }
}

__global__ void k_gemma4_rope_bf16(__nv_bfloat16* __restrict__ x,
                                   const float* __restrict__ cos_half,
                                   const float* __restrict__ sin_half, int seq, int num_heads,
                                   int head_dim) {
  const int half = head_dim >> 1;
  const int idx = blockIdx.x * blockDim.x + threadIdx.x;
  const int tot = seq * num_heads * half;
  if (idx >= tot) return;
  const int j = idx % half;
  const int tmp = idx / half;
  const int h = tmp % num_heads;
  const int t = tmp / num_heads;
  const float c = cos_half[static_cast<size_t>(t) * half + j];
  const float s = sin_half[static_cast<size_t>(t) * half + j];
  __nv_bfloat16* base = x + (static_cast<size_t>(t) * num_heads + h) * head_dim;
  const float x0 = b2f(base[j]);
  const float x1 = b2f(base[j + half]);
  base[j] = f2b(x0 * c - x1 * s);
  base[j + half] = f2b(x1 * c + x0 * s);
}

// One block per (q_row, q_head) — handles head_dim up to 512 cleanly with online FP32 softmax!
__global__ void k_gemma4_causal_attn_bf16(const __nv_bfloat16* __restrict__ q,
                                          const __nv_bfloat16* __restrict__ k,
                                          const __nv_bfloat16* __restrict__ v,
                                          __nv_bfloat16* __restrict__ out, int seq, int h_q,
                                          int h_kv, int head_dim, float scale) {
  __shared__ float smem[32];
  const int qh = blockIdx.x;
  const int qi = blockIdx.y;
  const int kvh = (qh * h_kv) / h_q;
  const int tid = threadIdx.x;
  const int stride_q = h_q * head_dim;
  const int stride_kv = h_kv * head_dim;
  const __nv_bfloat16* qp = q + static_cast<size_t>(qi) * stride_q + qh * head_dim;
  __nv_bfloat16* op = out + static_cast<size_t>(qi) * stride_q + qh * head_dim;

  // Each thread owns up to 2 elements of head_dim (256 threads cover head_dim <= 512!)
  float qv[2]{0.0f, 0.0f};
  float acc[2]{0.0f, 0.0f};
  const int d0 = tid;
  const int d1 = tid + blockDim.x;
  if (d0 < head_dim) qv[0] = b2f(qp[d0]) * scale;
  if (d1 < head_dim) qv[1] = b2f(qp[d1]) * scale;

  float m_max = -1e30f;
  float l_sum = 0.0f;
  for (int ki = 0; ki <= qi; ++ki) {
    const __nv_bfloat16* kp = k + static_cast<size_t>(ki) * stride_kv + kvh * head_dim;
    const __nv_bfloat16* vp = v + static_cast<size_t>(ki) * stride_kv + kvh * head_dim;
    float dot = 0.0f;
    if (d0 < head_dim) dot += qv[0] * b2f(kp[d0]);
    if (d1 < head_dim) dot += qv[1] * b2f(kp[d1]);
    const float score = block_sum(dot, smem);
    const float new_m = fmaxf(m_max, score);
    const float alpha = expf(m_max - new_m);
    const float w = expf(score - new_m);
    l_sum = l_sum * alpha + w;
    if (d0 < head_dim) acc[0] = acc[0] * alpha + w * b2f(vp[d0]);
    if (d1 < head_dim) acc[1] = acc[1] * alpha + w * b2f(vp[d1]);
    m_max = new_m;
  }
  const float inv_l = (l_sum > 0.0f) ? (1.0f / l_sum) : 0.0f;
  if (d0 < head_dim) op[d0] = f2b(acc[0] * inv_l);
  if (d1 < head_dim) op[d1] = f2b(acc[1] * inv_l);
}

__global__ void k_gemma4_geglu_bf16(const __nv_bfloat16* __restrict__ gate,
                                    const __nv_bfloat16* __restrict__ up,
                                    __nv_bfloat16* __restrict__ out, int n) {
  const int idx = blockIdx.x * blockDim.x + threadIdx.x;
  if (idx >= n) return;
  out[idx] = f2b(gelu_tanh_f(b2f(gate[idx])) * b2f(up[idx]));
}

__global__ void k_resid_scale_bf16(__nv_bfloat16* __restrict__ dst,
                                   const __nv_bfloat16* __restrict__ add_opt,
                                   const __nv_bfloat16* __restrict__ scalar_opt, int n) {
  const int idx = blockIdx.x * blockDim.x + threadIdx.x;
  if (idx >= n) return;
  float v = b2f(dst[idx]);
  if (add_opt) v += b2f(add_opt[idx]);
  if (scalar_opt) v *= b2f(scalar_opt[0]);
  dst[idx] = f2b(v);
}

__global__ void k_pack_normed_layer_bf16(const __nv_bfloat16* __restrict__ h,
                                         __nv_bfloat16* __restrict__ dst_concat, int dim,
                                         int layer_idx, int num_layers, float eps) {
  __shared__ float smem[32];
  const int t = blockIdx.x;
  const __nv_bfloat16* hr = h + static_cast<size_t>(t) * dim;
  __nv_bfloat16* dr = dst_concat +
                      (static_cast<size_t>(t) * num_layers + static_cast<size_t>(layer_idx)) * dim;
  float ss = 0.0f;
  for (int i = threadIdx.x; i < dim; i += blockDim.x) {
    const float v = b2f(hr[i]);
    ss += v * v;
  }
  const float inv = rsqrtf(block_sum(ss, smem) / static_cast<float>(dim) + eps);
  for (int i = threadIdx.x; i < dim; i += blockDim.x) {
    dr[i] = f2b(b2f(hr[i]) * inv);
  }
}

__global__ void k_conn_rmsnorm_splitrope_bf16(__nv_bfloat16* __restrict__ x,
                                              const __nv_bfloat16* __restrict__ norm_w,
                                              const float2* __restrict__ rope_cs, int dim,
                                              int head_dim, float eps) {
  __shared__ float smem[32];
  const int r = blockIdx.x;
  const int half_dim = dim >> 1;
  const int half_hd = head_dim >> 1;
  __nv_bfloat16* xr = x + static_cast<size_t>(r) * dim;

  float ss = 0.0f;
  for (int i = threadIdx.x; i < dim; i += blockDim.x) {
    const float v = b2f(xr[i]);
    ss += v * v;
  }
  const float inv = rsqrtf(block_sum(ss, smem) / static_cast<float>(dim) + eps);

  const float2* cs_row = rope_cs + static_cast<size_t>(r) * half_dim;
  for (int p = threadIdx.x; p < half_dim; p += blockDim.x) {
    const int head = p / half_hd;
    const int j = p - head * half_hd;
    const int c0 = head * head_dim + j;
    const int c1 = c0 + half_hd;
    const float vx = b2f(xr[c0]) * inv * b2f(norm_w[c0]);
    const float vy = b2f(xr[c1]) * inv * b2f(norm_w[c1]);
    const float2 cs = __ldg(cs_row + p);
    xr[c0] = f2b(vx * cs.x - vy * cs.y);
    xr[c1] = f2b(vy * cs.x + vx * cs.y);
  }
}

// Fast tiled bidirectional multi-head attention for seq=1024, d=64 or d=128 (one warp per query row!)
__global__ void k_conn_bidir_attn_bf16(const __nv_bfloat16* __restrict__ q,
                                       const __nv_bfloat16* __restrict__ k,
                                       const __nv_bfloat16* __restrict__ v,
                                       __nv_bfloat16* __restrict__ out, int seq, int num_heads,
                                       int head_dim, float scale) {
  const int h = blockIdx.x;
  const int qi = blockIdx.y * blockDim.y + threadIdx.y;
  const int lane = threadIdx.x;  // 0..31
  if (qi >= seq) return;
  const int stride = num_heads * head_dim;
  const __nv_bfloat16* qp = q + static_cast<size_t>(qi) * stride + h * head_dim;
  __nv_bfloat16* op = out + static_cast<size_t>(qi) * stride + h * head_dim;

  // head_dim is 64 (2 elems/lane) or 128 (4 elems/lane)
  float qv[4]{0.0f, 0.0f, 0.0f, 0.0f};
  float acc[4]{0.0f, 0.0f, 0.0f, 0.0f};
  const int n_el = head_dim >> 5;  // 2 or 4
#pragma unroll
  for (int e = 0; e < 4; ++e) {
    if (e < n_el) qv[e] = b2f(qp[e * 32 + lane]) * scale;
  }

  float m_max = -1e30f;
  float l_sum = 0.0f;
  for (int ki = 0; ki < seq; ++ki) {
    const __nv_bfloat16* kp = k + static_cast<size_t>(ki) * stride + h * head_dim;
    const __nv_bfloat16* vp = v + static_cast<size_t>(ki) * stride + h * head_dim;
    float dot = 0.0f;
#pragma unroll
    for (int e = 0; e < 4; ++e) {
      if (e < n_el) dot += qv[e] * b2f(__ldg(kp + e * 32 + lane));
    }
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) dot += __shfl_xor_sync(0xffffffffu, dot, o);
    const float new_m = fmaxf(m_max, dot);
    const float alpha = expf(m_max - new_m);
    const float w = expf(dot - new_m);
    l_sum = l_sum * alpha + w;
#pragma unroll
    for (int e = 0; e < 4; ++e) {
      if (e < n_el) acc[e] = acc[e] * alpha + w * b2f(__ldg(vp + e * 32 + lane));
    }
    m_max = new_m;
  }
  const float inv_l = (l_sum > 0.0f) ? (1.0f / l_sum) : 0.0f;
#pragma unroll
  for (int e = 0; e < 4; ++e) {
    if (e < n_el) op[e * 32 + lane] = f2b(acc[e] * inv_l);
  }
}

__global__ void k_conn_head_gate_bf16(const __nv_bfloat16* __restrict__ attn_out,
                                      const __nv_bfloat16* __restrict__ gate_logits,
                                      __nv_bfloat16* __restrict__ out, int seq, int num_heads,
                                      int head_dim) {
  const int idx = blockIdx.x * blockDim.x + threadIdx.x;
  const int tot = seq * num_heads * head_dim;
  if (idx >= tot) return;
  const int th = idx / head_dim;  // t * num_heads + h
  const float gl = b2f(gate_logits[th]);
  const float gate = 2.0f / (1.0f + expf(-gl));
  out[idx] = f2b(b2f(attn_out[idx]) * gate);
}

__global__ void k_gelu_tanh_bf16(const __nv_bfloat16* __restrict__ x,
                                 __nv_bfloat16* __restrict__ out, int n) {
  const int idx = blockIdx.x * blockDim.x + threadIdx.x;
  if (idx >= n) return;
  out[idx] = f2b(gelu_tanh_f(b2f(x[idx])));
}

}  // namespace

bool nvfp4_cublaslt_available() {
  int dev = 0;
  if (cudaGetDevice(&dev) != cudaSuccess) return false;
  cudaDeviceProp prop{};
  if (cudaGetDeviceProperties(&prop, dev) != cudaSuccess) return false;
  return prop.major >= 12;
}

void release_cublas_workspace() noexcept { enc_ctx().release_workspace(); }

bool gemm_bf16_tn(const void* in_bf16, const void* w_bf16, void* out_bf16, int m, int n, int k,
                  cudaStream_t stream, const void* bias_bf16) {
  auto& ctx = enc_ctx();
  if (!ctx.ensure()) return false;
  cublasSetStream(ctx.blas, stream);
  const float alpha = 1.0f;
  const float beta = 0.0f;
  const cublasStatus_t st = cublasGemmEx(ctx.blas, CUBLAS_OP_T, CUBLAS_OP_N, n, m, k, &alpha,
                                         w_bf16, CUDA_R_16BF, k, in_bf16, CUDA_R_16BF, k, &beta,
                                         out_bf16, CUDA_R_16BF, n, CUBLAS_COMPUTE_32F,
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
  const dim3 block(256);
  const dim3 grid((k_sf_pad + 255) / 256, m_pad);
  k_quant_bf16_nvfp4_swz<<<grid, block, 0, stream>>>(
      static_cast<const __nv_bfloat16*>(in_bf16), out_fp4, out_sf_swz, m, k, m_pad, k_sf_pad);
}

bool gemm_nvfp4_tn_prequant(const std::uint8_t* act_fp4, const std::uint8_t* act_sf_swz,
                            const void* w_fp4, const std::uint8_t* w_sf_swz, float alpha_scale,
                            void* out_bf16, int m, int n, int k, cudaStream_t stream,
                            const void* bias_bf16) {
  auto& ctx = enc_ctx();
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
  const float alpha = alpha_scale;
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

void launch_rmsnorm_bf16(const void* x, const void* w_opt, void* out, int rows, int dim, float eps,
                         cudaStream_t stream) {
  k_rmsnorm_bf16<<<rows, 256, 0, stream>>>(
      static_cast<const __nv_bfloat16*>(x), static_cast<const __nv_bfloat16*>(w_opt),
      static_cast<__nv_bfloat16*>(out), dim, eps);
}

void launch_gemma4_rope_bf16(void* x, const float* cos_half, const float* sin_half, int seq,
                             int num_heads, int head_dim, cudaStream_t stream) {
  const int tot = seq * num_heads * (head_dim >> 1);
  k_gemma4_rope_bf16<<<(tot + 255) / 256, 256, 0, stream>>>(
      static_cast<__nv_bfloat16*>(x), cos_half, sin_half, seq, num_heads, head_dim);
}

void launch_gemma4_causal_attn_bf16(const void* q, const void* k, const void* v, void* out, int seq,
                                    int h_q, int h_kv, int head_dim, float scale,
                                    cudaStream_t stream) {
  const dim3 grid(h_q, seq);
  k_gemma4_causal_attn_bf16<<<grid, 256, 0, stream>>>(
      static_cast<const __nv_bfloat16*>(q), static_cast<const __nv_bfloat16*>(k),
      static_cast<const __nv_bfloat16*>(v), static_cast<__nv_bfloat16*>(out), seq, h_q, h_kv,
      head_dim, scale);
}

void launch_gemma4_geglu_bf16(const void* gate, const void* up, void* out, int n,
                              cudaStream_t stream) {
  k_gemma4_geglu_bf16<<<(n + 255) / 256, 256, 0, stream>>>(
      static_cast<const __nv_bfloat16*>(gate), static_cast<const __nv_bfloat16*>(up),
      static_cast<__nv_bfloat16*>(out), n);
}

void launch_resid_scale_bf16(void* dst, const void* add_opt, const void* scalar_opt, int n,
                             cudaStream_t stream) {
  k_resid_scale_bf16<<<(n + 255) / 256, 256, 0, stream>>>(
      static_cast<__nv_bfloat16*>(dst), static_cast<const __nv_bfloat16*>(add_opt),
      static_cast<const __nv_bfloat16*>(scalar_opt), n);
}

void launch_pack_normed_layer_bf16(const void* h_bf16, void* dst_concat, int seq, int dim,
                                   int layer_idx, int num_layers, float eps, cudaStream_t stream) {
  k_pack_normed_layer_bf16<<<seq, 256, 0, stream>>>(
      static_cast<const __nv_bfloat16*>(h_bf16), static_cast<__nv_bfloat16*>(dst_concat), dim,
      layer_idx, num_layers, eps);
}

void launch_conn_rmsnorm_splitrope_bf16(void* x, const void* norm_w, const float* rope_cs, int seq,
                                        int dim, int num_heads, int head_dim, float eps,
                                        cudaStream_t stream) {
  (void)num_heads;
  k_conn_rmsnorm_splitrope_bf16<<<seq, 256, 0, stream>>>(
      static_cast<__nv_bfloat16*>(x), static_cast<const __nv_bfloat16*>(norm_w),
      reinterpret_cast<const float2*>(rope_cs), dim, head_dim, eps);
}

void launch_conn_bidir_attn_bf16(const void* q, const void* k, const void* v, void* out, int seq,
                                 int num_heads, int head_dim, cudaStream_t stream) {
  const float scale = 1.0f / std::sqrt(static_cast<float>(head_dim));
  const dim3 block(32, 4);  // 4 warps = 4 query rows per block
  const dim3 grid(num_heads, (seq + 3) / 4);
  k_conn_bidir_attn_bf16<<<grid, block, 0, stream>>>(
      static_cast<const __nv_bfloat16*>(q), static_cast<const __nv_bfloat16*>(k),
      static_cast<const __nv_bfloat16*>(v), static_cast<__nv_bfloat16*>(out), seq, num_heads,
      head_dim, scale);
}

void launch_conn_head_gate_bf16(const void* attn_out, const void* gate_logits, void* out, int seq,
                                int num_heads, int head_dim, cudaStream_t stream) {
  const int tot = seq * num_heads * head_dim;
  k_conn_head_gate_bf16<<<(tot + 255) / 256, 256, 0, stream>>>(
      static_cast<const __nv_bfloat16*>(attn_out), static_cast<const __nv_bfloat16*>(gate_logits),
      static_cast<__nv_bfloat16*>(out), seq, num_heads, head_dim);
}

void launch_gelu_tanh_bf16(const void* x, void* out, int n, cudaStream_t stream) {
  k_gelu_tanh_bf16<<<(n + 255) / 256, 256, 0, stream>>>(
      static_cast<const __nv_bfloat16*>(x), static_cast<__nv_bfloat16*>(out), n);
}

}  // namespace glitter::kernels::ltx25_enc
