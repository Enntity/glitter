#include "kernels_drama3.hpp"

#include <cublas_v2.h>
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_fp8.h>
#include <cuda_runtime.h>
#include <math.h>
#include <stdint.h>

namespace glitter::kernels::drama3 {

namespace {

cublasHandle_t g_d3_cublas = nullptr;

bool ensure_d3_cublas() {
  if (g_d3_cublas != nullptr) return true;
  if (cublasCreate(&g_d3_cublas) != CUBLAS_STATUS_SUCCESS) {
    g_d3_cublas = nullptr;
    return false;
  }
  cublasSetMathMode(g_d3_cublas, CUBLAS_DEFAULT_MATH);
  return true;
}

#if !defined(__CUDA_ARCH__) || __CUDA_ARCH__ < 1200
__device__ __constant__ float kE2M1[16] = {
    0.0f,  0.5f,  1.0f,  1.5f,  2.0f,  3.0f,  4.0f,  6.0f,
    -0.0f, -0.5f, -1.0f, -1.5f, -2.0f, -3.0f, -4.0f, -6.0f,
};
#endif

__device__ __forceinline__ float dot8_e2m1_f32(uint32_t packed, float2 a0, float2 a1, float2 a2,
                                               float2 a3) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1200
  uint32_t h0, h1, h2, h3;
  asm volatile(
      "{\n"
      ".reg .b8 b0, b1, b2, b3;\n"
      "mov.b32 {b0, b1, b2, b3}, %4;\n"
      "cvt.rn.f16x2.e2m1x2 %0, b0;\n"
      "cvt.rn.f16x2.e2m1x2 %1, b1;\n"
      "cvt.rn.f16x2.e2m1x2 %2, b2;\n"
      "cvt.rn.f16x2.e2m1x2 %3, b3;\n"
      "}\n"
      : "=r"(h0), "=r"(h1), "=r"(h2), "=r"(h3)
      : "r"(packed));
  const float2 w0 = __half22float2(*reinterpret_cast<const __half2*>(&h0));
  const float2 w1 = __half22float2(*reinterpret_cast<const __half2*>(&h1));
  const float2 w2 = __half22float2(*reinterpret_cast<const __half2*>(&h2));
  const float2 w3 = __half22float2(*reinterpret_cast<const __half2*>(&h3));
  float d = fmaf(w0.x, a0.x, 0.0f);
  d = fmaf(w0.y, a0.y, d);
  d = fmaf(w1.x, a1.x, d);
  d = fmaf(w1.y, a1.y, d);
  d = fmaf(w2.x, a2.x, d);
  d = fmaf(w2.y, a2.y, d);
  d = fmaf(w3.x, a3.x, d);
  return fmaf(w3.y, a3.y, d);
#else
  float d = fmaf(kE2M1[packed & 0xFu], a0.x, 0.0f);
  d = fmaf(kE2M1[(packed >> 4) & 0xFu], a0.y, d);
  d = fmaf(kE2M1[(packed >> 8) & 0xFu], a1.x, d);
  d = fmaf(kE2M1[(packed >> 12) & 0xFu], a1.y, d);
  d = fmaf(kE2M1[(packed >> 16) & 0xFu], a2.x, d);
  d = fmaf(kE2M1[(packed >> 20) & 0xFu], a2.y, d);
  d = fmaf(kE2M1[(packed >> 24) & 0xFu], a3.x, d);
  return fmaf(kE2M1[(packed >> 28) & 0xFu], a3.y, d);
#endif
}

__device__ __forceinline__ float b2f(__nv_bfloat16 v) { return __bfloat162float(v); }
__device__ __forceinline__ __nv_bfloat16 f2b(float v) { return __float2bfloat16(v); }

__device__ __forceinline__ float warp_sum(float v) {
#pragma unroll
  for (int o = 16; o > 0; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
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

__device__ __forceinline__ float dec_fp8(uint8_t b) {
  __nv_fp8_e4m3 f;
  *reinterpret_cast<uint8_t*>(&f) = b;
  return static_cast<float>(f);
}

// 1. Register-resident uint4 Zero-centered RMSNorm with optional fused residual add & writeback.
__global__ void zero_rmsnorm_bf16_kernel(const __nv_bfloat16* __restrict__ x,
                                         const __nv_bfloat16* __restrict__ res_in,
                                         const __nv_bfloat16* __restrict__ w,
                                         __nv_bfloat16* __restrict__ norm_out,
                                         __nv_bfloat16* __restrict__ res_out, int hidden,
                                         float eps) {
  __shared__ float smem[32];
  const int row = blockIdx.x;
  const int tid = threadIdx.x;
  const __nv_bfloat16* xr = x + static_cast<size_t>(row) * hidden;
  const __nv_bfloat16* rr = res_in ? (res_in + static_cast<size_t>(row) * hidden) : nullptr;
  __nv_bfloat16* nr = norm_out + static_cast<size_t>(row) * hidden;
  __nv_bfloat16* ro = res_out ? (res_out + static_cast<size_t>(row) * hidden) : nullptr;

  // Fast 1-pass register-resident uint4 path for hidden <= 2048 (8 BF16/thread x 256 threads!).
  if ((hidden & 7) == 0 && (hidden >> 3) <= blockDim.x) {
    const int vec_n = hidden >> 3;
    float v[8];
    float sq = 0.0f;
    if (tid < vec_n) {
      const uint4 xu = __ldg(reinterpret_cast<const uint4*>(xr) + tid);
      const auto* xb = reinterpret_cast<const __nv_bfloat162*>(&xu);
      if (rr) {
        const uint4 ru = __ldg(reinterpret_cast<const uint4*>(rr) + tid);
        const auto* rb = reinterpret_cast<const __nv_bfloat162*>(&ru);
        uint4 ro_u{};
        auto* rob = reinterpret_cast<__nv_bfloat162*>(&ro_u);
#pragma unroll
        for (int i = 0; i < 4; ++i) {
          const float2 xf = __bfloat1622float2(xb[i]);
          const float2 rf = __bfloat1622float2(rb[i]);
          const float a = xf.x + rf.x;
          const float b = xf.y + rf.y;
          v[2 * i] = a;
          v[2 * i + 1] = b;
          sq = fmaf(a, a, sq);
          sq = fmaf(b, b, sq);
          if (ro) rob[i] = __floats2bfloat162_rn(a, b);
        }
        if (ro) reinterpret_cast<uint4*>(ro)[tid] = ro_u;
      } else {
        if (ro) reinterpret_cast<uint4*>(ro)[tid] = xu;
#pragma unroll
        for (int i = 0; i < 4; ++i) {
          const float2 xf = __bfloat1622float2(xb[i]);
          v[2 * i] = xf.x;
          v[2 * i + 1] = xf.y;
          sq = fmaf(xf.x, xf.x, sq);
          sq = fmaf(xf.y, xf.y, sq);
        }
      }
    }
    const float inv_rms = rsqrtf(block_sum(sq, smem) / static_cast<float>(hidden) + eps);
    if (tid < vec_n) {
      const uint4 wu = __ldg(reinterpret_cast<const uint4*>(w) + tid);
      const auto* wb = reinterpret_cast<const __nv_bfloat162*>(&wu);
      uint4 out_u{};
      auto* ob = reinterpret_cast<__nv_bfloat162*>(&out_u);
#pragma unroll
      for (int i = 0; i < 4; ++i) {
        const float2 wf = __bfloat1622float2(wb[i]);
        ob[i] = __floats2bfloat162_rn(v[2 * i] * inv_rms * (1.0f + wf.x),
                                      v[2 * i + 1] * inv_rms * (1.0f + wf.y));
      }
      reinterpret_cast<uint4*>(nr)[tid] = out_u;
    }
    return;
  }

  float sq = 0.0f;
  for (int c = tid; c < hidden; c += blockDim.x) {
    const float v = b2f(xr[c]) + (rr ? b2f(rr[c]) : 0.0f);
    if (ro) ro[c] = f2b(v);
    sq += v * v;
  }
  const float inv_rms = rsqrtf(block_sum(sq, smem) / static_cast<float>(hidden) + eps);
  for (int c = tid; c < hidden; c += blockDim.x) {
    const float v = ro ? b2f(ro[c]) : (b2f(xr[c]) + (rr ? b2f(rr[c]) : 0.0f));
    nr[c] = f2b(v * inv_rms * (1.0f + b2f(w[c])));
  }
}

// 2. Fused GDN causal conv1d (d_conv=4) + SiLU + per-head L2-norm on Q & K.
// Grid: (total_heads = (2*nk + nv), 1, 1), Block: (head_dim=128, 1, 1).
__global__ void gdn_conv1d_silu_l2norm_kernel(float* __restrict__ conv_state,
                                              const __nv_bfloat16* __restrict__ qkv_in,
                                              const __nv_bfloat16* __restrict__ conv_w,
                                              __nv_bfloat16* __restrict__ qkv_out, int seq_len,
                                              int total_dim, int qk_heads, int head_dim) {
  __shared__ float smem[32];
  const int head = blockIdx.x;
  const int d = threadIdx.x;
  if (d >= head_dim) return;
  const int ch = head * head_dim + d;
  const bool do_l2 = (head < qk_heads);

  float4* st4 = reinterpret_cast<float4*>(conv_state + static_cast<size_t>(ch) * 4);
  const uint2 w_u = __ldg(reinterpret_cast<const uint2*>(conv_w + static_cast<size_t>(ch) * 4));
  const auto* wb = reinterpret_cast<const __nv_bfloat162*>(&w_u);
  const float2 w01 = __bfloat1622float2(wb[0]);
  const float2 w23 = __bfloat1622float2(wb[1]);
  float4 st = *st4;

  for (int t = 0; t < seq_len; ++t) {
    const float x = b2f(qkv_in[static_cast<size_t>(t) * total_dim + ch]);
    st.x = st.y;
    st.y = st.z;
    st.z = st.w;
    st.w = x;
    const float acc = st.x * w01.x + st.y * w01.y + st.z * w23.x + st.w * w23.y;
    float v = acc / (1.0f + __expf(-acc));  // SiLU
    if (do_l2) {
      const float sq_sum = block_sum(v * v, smem);
      v *= rsqrtf(sq_sum + 1e-6f);
    }
    qkv_out[static_cast<size_t>(t) * total_dim + ch] = f2b(v);
  }
  *st4 = st;
}

// 3. Fused GDN in_proj_a + in_proj_b BF16 GEMV + gate & beta computation in ONE launch.
// Grid: (ceil(num_v_heads / 8), rows, 1), Block: (256, 1, 1) (8 warps = 8 v-heads/CTA).
__global__ void gdn_ab_gate_beta_kernel(const __nv_bfloat16* __restrict__ x,
                                        const __nv_bfloat16* __restrict__ w_a,
                                        const __nv_bfloat16* __restrict__ w_b,
                                        const float* __restrict__ a_log,
                                        const float* __restrict__ dt_bias,
                                        float* __restrict__ gate, float* __restrict__ beta,
                                        int num_v_heads, int hidden) {
  const int wid = threadIdx.x >> 5;
  const int lane = threadIdx.x & 31;
  const int vh = blockIdx.x * 8 + wid;
  const int row = blockIdx.y;
  if (vh >= num_v_heads) return;

  const int k8 = hidden >> 3;
  const auto* xv = reinterpret_cast<const uint4*>(x + static_cast<size_t>(row) * hidden);
  const auto* wav = reinterpret_cast<const uint4*>(w_a + static_cast<size_t>(vh) * hidden);
  const auto* wbv = reinterpret_cast<const uint4*>(w_b + static_cast<size_t>(vh) * hidden);

  float acc_a = 0.0f;
  float acc_b = 0.0f;
  for (int i = lane; i < k8; i += 32) {
    const uint4 xu = __ldg(&xv[i]);
    const uint4 au = __ldg(&wav[i]);
    const uint4 bu = __ldg(&wbv[i]);
    const auto* xb = reinterpret_cast<const __nv_bfloat162*>(&xu);
    const auto* ab = reinterpret_cast<const __nv_bfloat162*>(&au);
    const auto* bb = reinterpret_cast<const __nv_bfloat162*>(&bu);
#pragma unroll
    for (int j = 0; j < 4; ++j) {
      const float2 xf = __bfloat1622float2(xb[j]);
      const float2 af = __bfloat1622float2(ab[j]);
      const float2 bf = __bfloat1622float2(bb[j]);
      acc_a = fmaf(xf.x, af.x, acc_a);
      acc_a = fmaf(xf.y, af.y, acc_a);
      acc_b = fmaf(xf.x, bf.x, acc_b);
      acc_b = fmaf(xf.y, bf.y, acc_b);
    }
  }
  acc_a = warp_sum(acc_a);
  acc_b = warp_sum(acc_b);
  if (lane == 0) {
    const size_t idx = static_cast<size_t>(row) * num_v_heads + vh;
    const float xv_a = acc_a + dt_bias[vh];
    const float sp = (xv_a > 20.0f) ? xv_a : log1pf(expf(xv_a));
    gate[idx] = expf(-expf(a_log[vh]) * sp);
    beta[idx] = 1.0f / (1.0f + expf(-acc_b));
  }
}

// 4. Register-resident COALESCED float4 GDN recurrence (k_dim = v_dim = 128, 4 warps/CTA).
// Private state H is stored transposed as [num_v_heads, v_dim (col), k_dim] so all 32 lanes
// issue ONE 100% coalesced 128-bit float4 load + store per v-column (~6x faster LPDDR5X BW!).
// Grid: (num_v_heads, v_dim / 4, 1), Block: (128, 1, 1).
__global__ void __launch_bounds__(128, 4) gdn_recurrence_regresident_kernel(
    float* __restrict__ h_state, const __nv_bfloat16* __restrict__ qkv_smooth,
    const float* __restrict__ gate, const float* __restrict__ beta,
    __nv_bfloat16* __restrict__ output, int seq_len, int num_k_heads, int num_v_heads,
    int head_dim) {
  const int vh = blockIdx.x;
  const int wid = threadIdx.x >> 5;
  const int lane = threadIdx.x & 31;
  const int col = blockIdx.y * 4 + wid;
  if (vh >= num_v_heads || col >= head_dim) return;

  const int kh = vh / (num_v_heads / num_k_heads);
  const int qk_dim = num_k_heads * head_dim;
  const int v_dim_tot = num_v_heads * head_dim;
  const int qkv_stride = 2 * qk_dim + v_dim_tot;

  float4* H_col = reinterpret_cast<float4*>(
      h_state + (static_cast<size_t>(vh) * head_dim + col) * head_dim);
  float4 s = H_col[lane];  // 100% coalesced 128-bit load across all 32 lanes!
  const float inv_sqrt_d = rsqrtf(static_cast<float>(head_dim));

  for (int t = 0; t < seq_len; ++t) {
    const __nv_bfloat16* row = qkv_smooth + static_cast<size_t>(t) * qkv_stride;
    const uint2 q_u = __ldg(reinterpret_cast<const uint2*>(row + kh * head_dim) + lane);
    const uint2 k_u = __ldg(reinterpret_cast<const uint2*>(row + qk_dim + kh * head_dim) + lane);
    const auto* qb = reinterpret_cast<const __nv_bfloat162*>(&q_u);
    const auto* kb = reinterpret_cast<const __nv_bfloat162*>(&k_u);
    const float2 q01 = __bfloat1622float2(qb[0]);
    const float2 q23 = __bfloat1622float2(qb[1]);
    const float2 k01 = __bfloat1622float2(kb[0]);
    const float2 k23 = __bfloat1622float2(kb[1]);

    const float g = fminf(fmaxf(gate[static_cast<size_t>(t) * num_v_heads + vh], 1e-6f), 1.0f - 1e-6f);
    const float bt = beta[static_cast<size_t>(t) * num_v_heads + vh];
    const float v_col = b2f(row[2 * qk_dim + vh * head_dim + col]);

    const float kv = warp_sum(s.x * k01.x + s.y * k01.y + s.z * k23.x + s.w * k23.y);
    const float v_new = (v_col - g * kv) * bt;
    s.x = fmaf(k01.x, v_new, g * s.x);
    s.y = fmaf(k01.y, v_new, g * s.y);
    s.z = fmaf(k23.x, v_new, g * s.z);
    s.w = fmaf(k23.y, v_new, g * s.w);

    const float q_dot = warp_sum(s.x * q01.x + s.y * q01.y + s.z * q23.x + s.w * q23.y);
    if (lane == 0) {
      output[(static_cast<size_t>(t) * num_v_heads + vh) * head_dim + col] = f2b(q_dot * inv_sqrt_d);
    }
  }
  H_col[lane] = s;  // 100% coalesced 128-bit store!
}

// 5. Plain-weight per-head RMSNorm * SiLU(z).
// Grid: (seq_len * num_v_heads, 1, 1), Block: (128, 1, 1).
__global__ void gdn_gated_rmsnorm_kernel(const __nv_bfloat16* __restrict__ y,
                                         const __nv_bfloat16* __restrict__ z,
                                         const __nv_bfloat16* __restrict__ w,
                                         __nv_bfloat16* __restrict__ out, int head_dim, float eps) {
  __shared__ float smem[32];
  const int row = blockIdx.x;
  const int d = threadIdx.x;
  if (d >= head_dim) return;
  const size_t off = static_cast<size_t>(row) * head_dim + d;
  const float yv = b2f(y[off]);
  const float inv_rms = rsqrtf(block_sum(yv * yv, smem) / static_cast<float>(head_dim) + eps);
  const float zv = b2f(z[off]);
  const float silu_z = zv / (1.0f + __expf(-zv));
  out[off] = f2b(yv * inv_rms * b2f(w[d]) * silu_z);
}

// 6. FullAttn Q/Gate split + zero-centered Q/K norm + partial rotate-half RoPE + Paged KV append.
// Grid: (rows, num_q_heads + num_kv_heads, 1), Block: (head_dim=256, 1, 1).
__global__ void fullattn_qkv_rope_paged_kernel(
    const __nv_bfloat16* __restrict__ q_gate, const __nv_bfloat16* __restrict__ k_in,
    const __nv_bfloat16* __restrict__ v_in, const __nv_bfloat16* __restrict__ qn_w,
    const __nv_bfloat16* __restrict__ kn_w, __nv_bfloat16* __restrict__ q_out,
    __nv_bfloat16* __restrict__ gate_out, std::byte* __restrict__ kv_pool_base,
    size_t page_bytes, size_t v_off_bytes, const uint32_t* __restrict__ block_table,
    int tokens_per_page, int pos_start, const int* __restrict__ pos_dev, int nq, int nkv,
    int head_dim, int rotary_dim, float rope_theta, float eps) {
  __shared__ float smem[32];
  __shared__ float s_vec[256];
  const int row = blockIdx.x;
  const int h_idx = blockIdx.y;
  const int d = threadIdx.x;
  if (d >= head_dim) return;

  const int pos = (pos_dev ? pos_dev[0] : pos_start) + row;
  const int half_rot = rotary_dim >> 1;

  if (h_idx < nq) {
    const __nv_bfloat16* q_src = q_gate + (static_cast<size_t>(row) * nq + h_idx) * (2 * head_dim);
    const __nv_bfloat16* g_src = q_src + head_dim;
    const size_t dst_off = (static_cast<size_t>(row) * nq + h_idx) * head_dim;
    gate_out[dst_off + d] = g_src[d];

    const float val = b2f(q_src[d]);
    const float inv_rms = rsqrtf(block_sum(val * val, smem) / static_cast<float>(head_dim) + eps);
    s_vec[d] = val * inv_rms * (1.0f + b2f(qn_w[d]));
    __syncthreads();

    float out_v = s_vec[d];
    if (d < rotary_dim) {
      const int pair = (d < half_rot) ? d : (d - half_rot);
      const double fe = static_cast<double>(2 * pair) / static_cast<double>(rotary_dim);
      const float freq = static_cast<float>(1.0 / pow(static_cast<double>(rope_theta), fe));
      const float ang = static_cast<float>(pos) * freq;
      const float c = cosf(ang), s = sinf(ang);
      const float x0 = s_vec[pair], x1 = s_vec[pair + half_rot];
      out_v = (d < half_rot) ? (x0 * c - x1 * s) : (x1 * c + x0 * s);
    }
    q_out[dst_off + d] = f2b(out_v);
  } else {
    const int kvh = h_idx - nq;
    const size_t src_off = (static_cast<size_t>(row) * nkv + kvh) * head_dim;
    const int page_idx = pos / tokens_per_page;
    const int slot = pos % tokens_per_page;
    const uint32_t phys = block_table[page_idx];
    std::byte* page_ptr = kv_pool_base + static_cast<size_t>(phys) * page_bytes;
    const int kv_elems = nkv * head_dim;
    auto* k_dst = reinterpret_cast<__nv_bfloat16*>(page_ptr) + static_cast<size_t>(slot) * kv_elems +
                  kvh * head_dim;
    auto* v_dst = reinterpret_cast<__nv_bfloat16*>(page_ptr + v_off_bytes) +
                  static_cast<size_t>(slot) * kv_elems + kvh * head_dim;
    v_dst[d] = v_in[src_off + d];

    const float val = b2f(k_in[src_off + d]);
    const float inv_rms = rsqrtf(block_sum(val * val, smem) / static_cast<float>(head_dim) + eps);
    s_vec[d] = val * inv_rms * (1.0f + b2f(kn_w[d]));
    __syncthreads();

    float out_v = s_vec[d];
    if (d < rotary_dim) {
      const int pair = (d < half_rot) ? d : (d - half_rot);
      const double fe = static_cast<double>(2 * pair) / static_cast<double>(rotary_dim);
      const float freq = static_cast<float>(1.0 / pow(static_cast<double>(rope_theta), fe));
      const float ang = static_cast<float>(pos) * freq;
      const float c = cosf(ang), s = sinf(ang);
      const float x0 = s_vec[pair], x1 = s_vec[pair + half_rot];
      out_v = (d < half_rot) ? (x0 * c - x1 * s) : (x1 * c + x0 * s);
    }
    k_dst[d] = f2b(out_v);
  }
}

// 7. FullAttn Paged Causal GQA + fused sigmoid(gate): 1 WARP PER HEAD (32 lanes x 8 elems = 256),
//    128-bit uint4 KV loads, ZERO __syncthreads() barriers!
// Grid: (rows, (nq + 3) / 4, 1), Block: (128, 1, 1) (4 heads per CTA).
__global__ void fullattn_paged_gqa_gated_kernel(
    const __nv_bfloat16* __restrict__ q, const __nv_bfloat16* __restrict__ gate,
    const std::byte* __restrict__ kv_pool_base, size_t page_bytes, size_t v_off_bytes,
    const uint32_t* __restrict__ block_table, int tokens_per_page,
    __nv_bfloat16* __restrict__ out, int pos_start, const int* __restrict__ pos_dev, int nq,
    int nkv, int head_dim) {
  const int row = blockIdx.x;
  const int wid = threadIdx.x >> 5;
  const int lane = threadIdx.x & 31;
  const int qh = blockIdx.y * 4 + wid;
  if (qh >= nq) return;

  const int kvh = qh / (nq / nkv);
  const int max_pos = (pos_dev ? pos_dev[0] : pos_start) + row;
  const int kv_elems = nkv * head_dim;
  const float scale = rsqrtf(static_cast<float>(head_dim));
  const size_t q_off = (static_cast<size_t>(row) * nq + qh) * head_dim;

  // head_dim == 256 -> 8 contiguous BF16 elements per lane = 1 uint4 128-bit load!
  const uint4 qv4 = __ldg(reinterpret_cast<const uint4*>(q + q_off + lane * 8));
  const auto* qb = reinterpret_cast<const __nv_bfloat162*>(&qv4);
  float qf[8];
#pragma unroll
  for (int i = 0; i < 4; ++i) {
    const float2 f = __bfloat1622float2(qb[i]);
    qf[2 * i] = f.x;
    qf[2 * i + 1] = f.y;
  }

  float m_max = -1e30f;
  float l_sum = 0.0f;
  float acc[8] = {0, 0, 0, 0, 0, 0, 0, 0};

  for (int t = 0; t <= max_pos; ++t) {
    const uint32_t phys = block_table[t / tokens_per_page];
    const int slot = t % tokens_per_page;
    const std::byte* page_ptr = kv_pool_base + static_cast<size_t>(phys) * page_bytes;
    const auto* k_row = reinterpret_cast<const __nv_bfloat16*>(page_ptr) +
                        static_cast<size_t>(slot) * kv_elems + kvh * head_dim;
    const auto* v_row = reinterpret_cast<const __nv_bfloat16*>(page_ptr + v_off_bytes) +
                        static_cast<size_t>(slot) * kv_elems + kvh * head_dim;

    const uint4 kv4 = __ldg(reinterpret_cast<const uint4*>(k_row + lane * 8));
    const auto* kb = reinterpret_cast<const __nv_bfloat162*>(&kv4);
    float dot = 0.0f;
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      const float2 kf = __bfloat1622float2(kb[i]);
      dot = fmaf(qf[2 * i], kf.x, dot);
      dot = fmaf(qf[2 * i + 1], kf.y, dot);
    }
    dot = warp_sum(dot) * scale;

    const float new_max = fmaxf(m_max, dot);
    const float alpha = __expf(m_max - new_max);
    const float p = __expf(dot - new_max);

    const uint4 vv4 = __ldg(reinterpret_cast<const uint4*>(v_row + lane * 8));
    const auto* vb = reinterpret_cast<const __nv_bfloat162*>(&vv4);
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      const float2 vf = __bfloat1622float2(vb[i]);
      acc[2 * i] = acc[2 * i] * alpha + p * vf.x;
      acc[2 * i + 1] = acc[2 * i + 1] * alpha + p * vf.y;
    }
    l_sum = l_sum * alpha + p;
    m_max = new_max;
  }

  const float inv_l = 1.0f / fmaxf(l_sum, 1e-12f);
  const uint4 gv4 = __ldg(reinterpret_cast<const uint4*>(gate + q_off + lane * 8));
  const auto* gb = reinterpret_cast<const __nv_bfloat162*>(&gv4);
  uint4 ov4{};
  auto* ob = reinterpret_cast<__nv_bfloat162*>(&ov4);
#pragma unroll
  for (int i = 0; i < 4; ++i) {
    const float2 gf = __bfloat1622float2(gb[i]);
    const float s0 = (acc[2 * i] * inv_l) / (1.0f + __expf(-gf.x));
    const float s1 = (acc[2 * i + 1] * inv_l) / (1.0f + __expf(-gf.y));
    ob[i] = __floats2bfloat162_rn(s0, s1);
  }
  *reinterpret_cast<uint4*>(out + q_off + lane * 8) = ov4;
}

constexpr int kGqaSplits = 24;  // 24 splits x 2 KV heads = 48 CTAs -> 100% of GB10's 48 SMs!

// 7b. FlashDecoding Split-KV Paged GQA Stage 1 (rows == 1):
//     1 CTA per (split, kv_head), 8 warps = all 8 GQA query heads sharing L1-cached K/V!
//     Grid: (kGqaSplits, nkv, 1), Block: (gqa_ratio * 32, 1, 1).
__global__ void fullattn_paged_gqa_splitkv_kernel(
    const __nv_bfloat16* __restrict__ q, const std::byte* __restrict__ kv_pool_base,
    size_t page_bytes, size_t v_off_bytes, const uint32_t* __restrict__ block_table,
    int tokens_per_page, float* __restrict__ part_m, float* __restrict__ part_l,
    float* __restrict__ part_o, int pos_start, const int* __restrict__ pos_dev, int nq, int nkv,
    int head_dim) {
  const int gqa_ratio = nq / nkv;
  const int split = blockIdx.x;
  const int kvh = blockIdx.y;
  const int wid = threadIdx.x >> 5;
  const int lane = threadIdx.x & 31;
  if (wid >= gqa_ratio) return;
  const int qh = kvh * gqa_ratio + wid;

  const int total_t = (pos_dev ? pos_dev[0] : pos_start) + 1;
  const int chunk = (total_t + kGqaSplits - 1) / kGqaSplits;
  const int t0 = split * chunk;
  const int t1 = (t0 + chunk < total_t) ? (t0 + chunk) : total_t;
  const int slot_idx = qh * kGqaSplits + split;

  if (t0 >= t1) {
    if (lane == 0) {
      part_m[slot_idx] = -1e30f;
      part_l[slot_idx] = 0.0f;
    }
    return;
  }

  const int kv_elems = nkv * head_dim;
  const float scale = rsqrtf(static_cast<float>(head_dim));
  const uint4 qv4 = __ldg(reinterpret_cast<const uint4*>(q + static_cast<size_t>(qh) * head_dim +
                                                         lane * 8));
  const auto* qb = reinterpret_cast<const __nv_bfloat162*>(&qv4);
  float qf[8];
#pragma unroll
  for (int i = 0; i < 4; ++i) {
    const float2 f = __bfloat1622float2(qb[i]);
    qf[2 * i] = f.x;
    qf[2 * i + 1] = f.y;
  }

  float m_max = -1e30f;
  float l_sum = 0.0f;
  float acc[8] = {0, 0, 0, 0, 0, 0, 0, 0};

  for (int t = t0; t < t1; ++t) {
    const uint32_t phys = block_table[t / tokens_per_page];
    const int slot = t % tokens_per_page;
    const std::byte* page_ptr = kv_pool_base + static_cast<size_t>(phys) * page_bytes;
    const auto* k_row = reinterpret_cast<const __nv_bfloat16*>(page_ptr) +
                        static_cast<size_t>(slot) * kv_elems + kvh * head_dim;
    const auto* v_row = reinterpret_cast<const __nv_bfloat16*>(page_ptr + v_off_bytes) +
                        static_cast<size_t>(slot) * kv_elems + kvh * head_dim;

    const uint4 kv4 = __ldg(reinterpret_cast<const uint4*>(k_row + lane * 8));
    const auto* kb = reinterpret_cast<const __nv_bfloat162*>(&kv4);
    float dot = 0.0f;
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      const float2 kf = __bfloat1622float2(kb[i]);
      dot = fmaf(qf[2 * i], kf.x, dot);
      dot = fmaf(qf[2 * i + 1], kf.y, dot);
    }
    dot = warp_sum(dot) * scale;

    const float new_max = fmaxf(m_max, dot);
    const float alpha = __expf(m_max - new_max);
    const float p = __expf(dot - new_max);

    const uint4 vv4 = __ldg(reinterpret_cast<const uint4*>(v_row + lane * 8));
    const auto* vb = reinterpret_cast<const __nv_bfloat162*>(&vv4);
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      const float2 vf = __bfloat1622float2(vb[i]);
      acc[2 * i] = acc[2 * i] * alpha + p * vf.x;
      acc[2 * i + 1] = acc[2 * i + 1] * alpha + p * vf.y;
    }
    l_sum = l_sum * alpha + p;
    m_max = new_max;
  }

  if (lane == 0) {
    part_m[slot_idx] = m_max;
    part_l[slot_idx] = l_sum;
  }
  float* o_dst = part_o + static_cast<size_t>(slot_idx) * head_dim + lane * 8;
  *reinterpret_cast<float4*>(o_dst) = make_float4(acc[0], acc[1], acc[2], acc[3]);
  *reinterpret_cast<float4*>(o_dst + 4) = make_float4(acc[4], acc[5], acc[6], acc[7]);
}

// 7c. FlashDecoding Split-KV Tower GQA Stage 1 (rows == 1, contiguous KV cache):
//     Grid: (kGqaSplits, nkv, 1), Block: (gqa_ratio * 32, 1, 1).
__global__ void tower_gqa_splitkv_kernel(const __nv_bfloat16* __restrict__ q,
                                         const __nv_bfloat16* __restrict__ k_cache,
                                         const __nv_bfloat16* __restrict__ v_cache,
                                         float* __restrict__ part_m, float* __restrict__ part_l,
                                         float* __restrict__ part_o, int pos_start,
                                         const int* __restrict__ pos_dev, int nq, int nkv,
                                         int head_dim) {
  const int gqa_ratio = nq / nkv;
  const int split = blockIdx.x;
  const int kvh = blockIdx.y;
  const int wid = threadIdx.x >> 5;
  const int lane = threadIdx.x & 31;
  if (wid >= gqa_ratio) return;
  const int qh = kvh * gqa_ratio + wid;

  const int total_t = (pos_dev ? pos_dev[0] : pos_start) + 1;
  const int chunk = (total_t + kGqaSplits - 1) / kGqaSplits;
  const int t0 = split * chunk;
  const int t1 = (t0 + chunk < total_t) ? (t0 + chunk) : total_t;
  const int slot_idx = qh * kGqaSplits + split;

  if (t0 >= t1) {
    if (lane == 0) {
      part_m[slot_idx] = -1e30f;
      part_l[slot_idx] = 0.0f;
    }
    return;
  }

  const float scale = rsqrtf(static_cast<float>(head_dim));
  const uint4 qv4 = __ldg(reinterpret_cast<const uint4*>(q + static_cast<size_t>(qh) * head_dim +
                                                         lane * 8));
  const auto* qb = reinterpret_cast<const __nv_bfloat162*>(&qv4);
  float qf[8];
#pragma unroll
  for (int i = 0; i < 4; ++i) {
    const float2 f = __bfloat1622float2(qb[i]);
    qf[2 * i] = f.x;
    qf[2 * i + 1] = f.y;
  }

  float m_max = -1e30f;
  float l_sum = 0.0f;
  float acc[8] = {0, 0, 0, 0, 0, 0, 0, 0};

  for (int t = t0; t < t1; ++t) {
    const size_t kv_off = (static_cast<size_t>(t) * nkv + kvh) * head_dim + lane * 8;
    const uint4 kv4 = __ldg(reinterpret_cast<const uint4*>(k_cache + kv_off));
    const auto* kb = reinterpret_cast<const __nv_bfloat162*>(&kv4);
    float dot = 0.0f;
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      const float2 kf = __bfloat1622float2(kb[i]);
      dot = fmaf(qf[2 * i], kf.x, dot);
      dot = fmaf(qf[2 * i + 1], kf.y, dot);
    }
    dot = warp_sum(dot) * scale;

    const float new_max = fmaxf(m_max, dot);
    const float alpha = __expf(m_max - new_max);
    const float p = __expf(dot - new_max);

    const uint4 vv4 = __ldg(reinterpret_cast<const uint4*>(v_cache + kv_off));
    const auto* vb = reinterpret_cast<const __nv_bfloat162*>(&vv4);
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      const float2 vf = __bfloat1622float2(vb[i]);
      acc[2 * i] = acc[2 * i] * alpha + p * vf.x;
      acc[2 * i + 1] = acc[2 * i + 1] * alpha + p * vf.y;
    }
    l_sum = l_sum * alpha + p;
    m_max = new_max;
  }

  if (lane == 0) {
    part_m[slot_idx] = m_max;
    part_l[slot_idx] = l_sum;
  }
  float* o_dst = part_o + static_cast<size_t>(slot_idx) * head_dim + lane * 8;
  *reinterpret_cast<float4*>(o_dst) = make_float4(acc[0], acc[1], acc[2], acc[3]);
  *reinterpret_cast<float4*>(o_dst + 4) = make_float4(acc[4], acc[5], acc[6], acc[7]);
}

// 7d. Shared FlashDecoding Split-KV Stage 2 Merge + fused sigmoid(gate) (< 3 us!).
//     Grid: (nq, 1, 1), Block: (head_dim=256, 1, 1).
__global__ void gqa_splitkv_merge_gated_kernel(
    const float* __restrict__ part_m, const float* __restrict__ part_l,
    const float* __restrict__ part_o, const __nv_bfloat16* __restrict__ gate,
    __nv_bfloat16* __restrict__ out, int head_dim) {
  __shared__ float sm[kGqaSplits];
  __shared__ float sl[kGqaSplits];
  const int qh = blockIdx.x;
  const int d = threadIdx.x;
  if (d >= head_dim) return;

  if (d < kGqaSplits) {
    sm[d] = part_m[qh * kGqaSplits + d];
    sl[d] = part_l[qh * kGqaSplits + d];
  }
  __syncthreads();

  float m_glob = -1e30f;
#pragma unroll
  for (int s = 0; s < kGqaSplits; ++s) {
    if (sl[s] > 0.0f) m_glob = fmaxf(m_glob, sm[s]);
  }
  float l_tot = 0.0f;
  float o_tot = 0.0f;
  const float* o_base = part_o + static_cast<size_t>(qh * kGqaSplits) * head_dim + d;
#pragma unroll
  for (int s = 0; s < kGqaSplits; ++s) {
    const float ls = sl[s];
    if (ls > 0.0f) {
      const float ws = __expf(sm[s] - m_glob);
      l_tot = fmaf(ws, ls, l_tot);
      o_tot = fmaf(ws, o_base[static_cast<size_t>(s) * head_dim], o_tot);
    }
  }
  const float gv = b2f(gate[static_cast<size_t>(qh) * head_dim + d]);
  const float val = (o_tot / fmaxf(l_tot, 1e-12f)) / (1.0f + __expf(-gv));
  out[static_cast<size_t>(qh) * head_dim + d] = f2b(val);
}

// 8a. Parallel 48-SM coalesced BF16 Router GEMV + shared_expert_gate scalar sigmoid.
// Grid: (ceil(num_experts/8) + 1, rows, 1), Block: (256, 1, 1) (8 warps = 8 experts/CTA).
__global__ void moe_router_gemv_bf16_kernel(const __nv_bfloat16* __restrict__ x,
                                            const __nv_bfloat16* __restrict__ router_w,
                                            const __nv_bfloat16* __restrict__ sh_gate_w,
                                            float* __restrict__ router_logits,
                                            float* __restrict__ sh_scale_out, int num_experts,
                                            int hidden) {
  const int wid = threadIdx.x >> 5;
  const int lane = threadIdx.x & 31;
  const int row = blockIdx.y;
  const int exp_blocks = (num_experts + 7) >> 3;
  const int k8 = hidden >> 3;
  const auto* xv = reinterpret_cast<const uint4*>(x + static_cast<size_t>(row) * hidden);

  if (blockIdx.x == exp_blocks) {
    if (wid != 0) return;
    const auto* wv = reinterpret_cast<const uint4*>(sh_gate_w);
    float acc = 0.0f;
    for (int i = lane; i < k8; i += 32) {
      const uint4 xu = __ldg(&xv[i]);
      const uint4 wu = __ldg(&wv[i]);
      const auto* xb = reinterpret_cast<const __nv_bfloat162*>(&xu);
      const auto* wb = reinterpret_cast<const __nv_bfloat162*>(&wu);
#pragma unroll
      for (int j = 0; j < 4; ++j) {
        const float2 xf = __bfloat1622float2(xb[j]);
        const float2 wf = __bfloat1622float2(wb[j]);
        acc = fmaf(xf.x, wf.x, acc);
        acc = fmaf(xf.y, wf.y, acc);
      }
    }
    acc = warp_sum(acc);
    if (lane == 0) sh_scale_out[row] = 1.0f / (1.0f + __expf(-acc));
    return;
  }

  const int eid = blockIdx.x * 8 + wid;
  if (eid >= num_experts) return;
  const auto* wv = reinterpret_cast<const uint4*>(router_w + static_cast<size_t>(eid) * hidden);
  float acc = 0.0f;
  for (int i = lane; i < k8; i += 32) {
    const uint4 xu = __ldg(&xv[i]);
    const uint4 wu = __ldg(&wv[i]);
    const auto* xb = reinterpret_cast<const __nv_bfloat162*>(&xu);
    const auto* wb = reinterpret_cast<const __nv_bfloat162*>(&wu);
#pragma unroll
    for (int j = 0; j < 4; ++j) {
      const float2 xf = __bfloat1622float2(xb[j]);
      const float2 wf = __bfloat1622float2(wb[j]);
      acc = fmaf(xf.x, wf.x, acc);
      acc = fmaf(xf.y, wf.y, acc);
    }
  }
  acc = warp_sum(acc);
  if (lane == 0) router_logits[static_cast<size_t>(row) * num_experts + eid] = acc;
}

// 8b. Tiny top-K normalized softmax over 256 router logits (L2-hot, < 2 us).
// Masks pruned experts (`expert_remap[e] < 0`) BEFORE top-K selection so all `top_k` chosen
// experts are live kept experts whose weights sum to 1.0 (matches TensorFold compact routing).
__global__ void moe_topk_softmax_kernel(const float* __restrict__ router_logits,
                                        const int32_t* __restrict__ expert_remap,
                                        uint32_t* __restrict__ expert_ids,
                                        float* __restrict__ expert_weights, int num_experts,
                                        int top_k) {
  __shared__ float s_vals[256];
  __shared__ float s_top_vals[16];
  __shared__ uint32_t s_top_ids[16];
  __shared__ float s_warp_v[8];
  __shared__ uint32_t s_warp_i[8];

  const int row = blockIdx.x;
  const int tid = threadIdx.x;
  const int wid = tid >> 5;
  const int lane = tid & 31;

  const bool keep = (tid < num_experts) && (!expert_remap || expert_remap[tid] >= 0);
  s_vals[tid] = keep ? router_logits[static_cast<size_t>(row) * num_experts + tid] : -1e30f;
  __syncthreads();

  for (int t = 0; t < top_k; ++t) {
    float lv = (tid < num_experts) ? s_vals[tid] : -1e30f;
    uint32_t li = static_cast<uint32_t>(tid);
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) {
      const float ov = __shfl_down_sync(0xffffffffu, lv, o);
      const uint32_t oi = __shfl_down_sync(0xffffffffu, li, o);
      if (ov > lv || (ov == lv && oi < li)) {
        lv = ov;
        li = oi;
      }
    }
    if (lane == 0) {
      s_warp_v[wid] = lv;
      s_warp_i[wid] = li;
    }
    __syncthreads();
    if (tid == 0) {
      float bv = s_warp_v[0];
      uint32_t bi = s_warp_i[0];
      for (int w = 1; w < 8; ++w) {
        if (s_warp_v[w] > bv || (s_warp_v[w] == bv && s_warp_i[w] < bi)) {
          bv = s_warp_v[w];
          bi = s_warp_i[w];
        }
      }
      s_top_vals[t] = bv;
      s_top_ids[t] = bi;
      s_vals[bi] = -1e30f;
    }
    __syncthreads();
  }

  if (tid == 0) {
    const float mv = s_top_vals[0];
    float sum = 0.0f;
    for (int t = 0; t < top_k; ++t) {
      s_top_vals[t] = __expf(s_top_vals[t] - mv);
      sum += s_top_vals[t];
    }
    const float inv = 1.0f / fmaxf(sum, 1e-12f);
    uint32_t* id_out = expert_ids + static_cast<size_t>(row) * top_k;
    float* w_out = expert_weights + static_cast<size_t>(row) * top_k;
    for (int t = 0; t < top_k; ++t) {
      id_out[t] = s_top_ids[t];
      w_out[t] = s_top_vals[t] * inv;
    }
  }
}

// 9. FUSED Contiguous-strided 2x-tiled NVFP4 Gate+Up+SwiGLU GEMV (routed + shared in 1 launch).
// 4 warps/CTA x 2 rows/warp x (gate + up) -> reads x ONCE, hardware e2m1x2 unpack, writes
// silu(gate)*up directly (eliminates up buffer + 40 SwiGLU kernel launches/frame!).
// Grid: (ceil(inter/8), top_k + 1, rows), Block: (128, 1, 1).
__global__ void moe_gate_up_swiglu_shared_nvfp4_kernel(
    const __nv_bfloat16* __restrict__ x, const uint8_t* __restrict__ gate_w_slab,
    const uint8_t* __restrict__ gate_s_slab, const float* __restrict__ gate_s2,
    const uint8_t* __restrict__ up_w_slab, const uint8_t* __restrict__ up_s_slab,
    const float* __restrict__ up_s2, __nv_bfloat16* __restrict__ routed_act_out,
    const uint32_t* __restrict__ expert_ids, const int32_t* __restrict__ expert_remap,
    const uint8_t* __restrict__ sh_gate_w, const uint8_t* __restrict__ sh_gate_s, float sh_gate_s2,
    const uint8_t* __restrict__ sh_up_w, const uint8_t* __restrict__ sh_up_s, float sh_up_s2,
    __nv_bfloat16* __restrict__ sh_act_out, int N, int K, int top_k) {
  const int slot = blockIdx.y;
  const int row = blockIdx.z;
  const bool is_shared = (slot == top_k);

  const int wid = threadIdx.x >> 5;
  const int lane = threadIdx.x & 31;
  const int r0 = blockIdx.x * 8 + wid * 2;
  if (r0 >= N) return;
  const int r1 = r0 + 1;
  const bool has_r1 = (r1 < N);

  const int half_K = K >> 1;
  const int num_g = K >> 4;
  const size_t expert_w_stride = static_cast<size_t>(N) * half_K;
  const size_t expert_s_stride = static_cast<size_t>(N) * num_g;

  const uint8_t *Gw, *Gs, *Uw, *Us;
  float gs2, us2;
  __nv_bfloat16* C;
  if (is_shared) {
    Gw = sh_gate_w;
    Gs = sh_gate_s;
    gs2 = sh_gate_s2;
    Uw = sh_up_w;
    Us = sh_up_s;
    us2 = sh_up_s2;
    C = sh_act_out + static_cast<size_t>(row) * N;
  } else {
    const uint32_t raw_eid = expert_ids[static_cast<size_t>(row) * top_k + slot];
    const int32_t phys = expert_remap ? expert_remap[raw_eid] : static_cast<int32_t>(raw_eid);
    C = routed_act_out + (static_cast<size_t>(row) * top_k + slot) * N;
    if (phys < 0) {
      if (lane == 0) {
        C[r0] = f2b(0.0f);
        if (has_r1) C[r1] = f2b(0.0f);
      }
      return;
    }
    const uint32_t eid = static_cast<uint32_t>(phys);
    Gw = gate_w_slab + static_cast<size_t>(eid) * expert_w_stride;
    Gs = gate_s_slab + static_cast<size_t>(eid) * expert_s_stride;
    gs2 = gate_s2[eid];
    Uw = up_w_slab + static_cast<size_t>(eid) * expert_w_stride;
    Us = up_s_slab + static_cast<size_t>(eid) * expert_s_stride;
    us2 = up_s2[eid];
  }

  const auto* A_vec = reinterpret_cast<const uint4*>(x + static_cast<size_t>(row) * K);
  float ag0 = 0.0f, au0 = 0.0f, ag1 = 0.0f, au1 = 0.0f;

  for (int k16 = lane; k16 < num_g; k16 += 32) {
    const uint4 a_lo = __ldg(&A_vec[k16 * 2]);
    const uint4 a_hi = __ldg(&A_vec[k16 * 2 + 1]);
    const auto* ab0 = reinterpret_cast<const __nv_bfloat162*>(&a_lo);
    const auto* ab1 = reinterpret_cast<const __nv_bfloat162*>(&a_hi);
    const float2 a0 = __bfloat1622float2(ab0[0]);
    const float2 a1 = __bfloat1622float2(ab0[1]);
    const float2 a2 = __bfloat1622float2(ab0[2]);
    const float2 a3 = __bfloat1622float2(ab0[3]);
    const float2 a4 = __bfloat1622float2(ab1[0]);
    const float2 a5 = __bfloat1622float2(ab1[1]);
    const float2 a6 = __bfloat1622float2(ab1[2]);
    const float2 a7 = __bfloat1622float2(ab1[3]);

    const uint2 pg0 = __ldg(reinterpret_cast<const uint2*>(
        Gw + static_cast<size_t>(r0) * half_K + static_cast<size_t>(k16) * 8));
    const uint2 pu0 = __ldg(reinterpret_cast<const uint2*>(
        Uw + static_cast<size_t>(r0) * half_K + static_cast<size_t>(k16) * 8));
    const float scg0 = dec_fp8(Gs[static_cast<size_t>(r0) * num_g + k16]);
    const float scu0 = dec_fp8(Us[static_cast<size_t>(r0) * num_g + k16]);
    ag0 = fmaf(dot8_e2m1_f32(pg0.x, a0, a1, a2, a3) + dot8_e2m1_f32(pg0.y, a4, a5, a6, a7), scg0,
               ag0);
    au0 = fmaf(dot8_e2m1_f32(pu0.x, a0, a1, a2, a3) + dot8_e2m1_f32(pu0.y, a4, a5, a6, a7), scu0,
               au0);

    if (has_r1) {
      const uint2 pg1 = __ldg(reinterpret_cast<const uint2*>(
          Gw + static_cast<size_t>(r1) * half_K + static_cast<size_t>(k16) * 8));
      const uint2 pu1 = __ldg(reinterpret_cast<const uint2*>(
          Uw + static_cast<size_t>(r1) * half_K + static_cast<size_t>(k16) * 8));
      const float scg1 = dec_fp8(Gs[static_cast<size_t>(r1) * num_g + k16]);
      const float scu1 = dec_fp8(Us[static_cast<size_t>(r1) * num_g + k16]);
      ag1 = fmaf(dot8_e2m1_f32(pg1.x, a0, a1, a2, a3) + dot8_e2m1_f32(pg1.y, a4, a5, a6, a7), scg1,
                 ag1);
      au1 = fmaf(dot8_e2m1_f32(pu1.x, a0, a1, a2, a3) + dot8_e2m1_f32(pu1.y, a4, a5, a6, a7), scu1,
                 au1);
    }
  }

  ag0 = warp_sum(ag0);
  au0 = warp_sum(au0);
  if (lane == 0) {
    const float g = ag0 * gs2;
    C[r0] = f2b((g / (1.0f + __expf(-g))) * (au0 * us2));
  }
  if (has_r1) {
    ag1 = warp_sum(ag1);
    au1 = warp_sum(au1);
    if (lane == 0) {
      const float g = ag1 * gs2;
      C[r1] = f2b((g / (1.0f + __expf(-g))) * (au1 * us2));
    }
  }
}

// 10. Contiguous-strided 4x-tiled NVFP4 Down GEMV with hardware e2m1x2 unpack (zero smem!).
// 4 warps/CTA x 4 output rows/warp = 16 rows/CTA; for K=512 (num_g=32), 1 exact full-warp iter!
// Grid: (ceil(hidden/16), top_k + 1, rows), Block: (128, 1, 1).
__global__ void moe_down_shared_nvfp4_kernel(
    const __nv_bfloat16* __restrict__ routed_act, const uint8_t* __restrict__ down_w_slab,
    const uint8_t* __restrict__ down_s_slab, const float* __restrict__ down_s2,
    __nv_bfloat16* __restrict__ routed_down_out, const uint32_t* __restrict__ expert_ids,
    const int32_t* __restrict__ expert_remap, const __nv_bfloat16* __restrict__ sh_act,
    const uint8_t* __restrict__ sh_down_w, const uint8_t* __restrict__ sh_down_s, float sh_down_s2,
    __nv_bfloat16* __restrict__ sh_down_out, int N, int K, int top_k) {
  const int slot = blockIdx.y;
  const int row = blockIdx.z;
  const bool is_shared = (slot == top_k);

  const int local_out = threadIdx.x >> 5;
  const int lane = threadIdx.x & 31;
  const int n0 = blockIdx.x * 16 + local_out * 4;
  if (n0 >= N) return;

  const int half_K = K >> 1;
  const int num_g = K >> 4;
  const size_t expert_w_stride = static_cast<size_t>(N) * half_K;
  const size_t expert_s_stride = static_cast<size_t>(N) * num_g;

  const __nv_bfloat16* act_ptr;
  const uint8_t* Bp;
  const uint8_t* Bs;
  float s2;
  __nv_bfloat16* C;
  if (is_shared) {
    act_ptr = sh_act + static_cast<size_t>(row) * K;
    Bp = sh_down_w;
    Bs = sh_down_s;
    s2 = sh_down_s2;
    C = sh_down_out + static_cast<size_t>(row) * N;
  } else {
    const uint32_t raw_eid = expert_ids[static_cast<size_t>(row) * top_k + slot];
    const int32_t phys = expert_remap ? expert_remap[raw_eid] : static_cast<int32_t>(raw_eid);
    C = routed_down_out + (static_cast<size_t>(row) * top_k + slot) * N;
    if (phys < 0) {
      if (lane == 0) {
        for (int r = 0; r < 4; ++r) {
          if (n0 + r < N) C[n0 + r] = f2b(0.0f);
        }
      }
      return;
    }
    const uint32_t eid = static_cast<uint32_t>(phys);
    act_ptr = routed_act + (static_cast<size_t>(row) * top_k + slot) * K;
    Bp = down_w_slab + static_cast<size_t>(eid) * expert_w_stride;
    Bs = down_s_slab + static_cast<size_t>(eid) * expert_s_stride;
    s2 = down_s2[eid];
  }

  const auto* A_vec = reinterpret_cast<const uint4*>(act_ptr);
  float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};

  for (int k16 = lane; k16 < num_g; k16 += 32) {
    const uint4 a_lo = __ldg(&A_vec[k16 * 2]);
    const uint4 a_hi = __ldg(&A_vec[k16 * 2 + 1]);
    const auto* ab0 = reinterpret_cast<const __nv_bfloat162*>(&a_lo);
    const auto* ab1 = reinterpret_cast<const __nv_bfloat162*>(&a_hi);
    const float2 a0 = __bfloat1622float2(ab0[0]);
    const float2 a1 = __bfloat1622float2(ab0[1]);
    const float2 a2 = __bfloat1622float2(ab0[2]);
    const float2 a3 = __bfloat1622float2(ab0[3]);
    const float2 a4 = __bfloat1622float2(ab1[0]);
    const float2 a5 = __bfloat1622float2(ab1[1]);
    const float2 a6 = __bfloat1622float2(ab1[2]);
    const float2 a7 = __bfloat1622float2(ab1[3]);

#pragma unroll
    for (int r = 0; r < 4; ++r) {
      const int nr = n0 + r;
      if (nr >= N) break;
      const uint2 p = __ldg(reinterpret_cast<const uint2*>(
          Bp + static_cast<size_t>(nr) * half_K + static_cast<size_t>(k16) * 8));
      const float sc = dec_fp8(Bs[static_cast<size_t>(nr) * num_g + k16]);
      acc[r] = fmaf(dot8_e2m1_f32(p.x, a0, a1, a2, a3) + dot8_e2m1_f32(p.y, a4, a5, a6, a7), sc,
                    acc[r]);
    }
  }

#pragma unroll
  for (int r = 0; r < 4; ++r) {
    if (n0 + r < N) {
      const float v = warp_sum(acc[r]) * s2;
      if (lane == 0) C[n0 + r] = f2b(v);
    }
  }
}

// 11. Vectorized uint4 fused residual + weighted top-K routed sum + gated shared expert sum.
__global__ void moe_blend_resid_kernel(const __nv_bfloat16* __restrict__ resid_in,
                                       const __nv_bfloat16* __restrict__ routed_down,
                                       const float* __restrict__ expert_weights,
                                       const __nv_bfloat16* __restrict__ sh_down,
                                       const float* __restrict__ sh_scale,
                                       __nv_bfloat16* __restrict__ x_out, int hidden, int top_k) {
  const int row = blockIdx.y;
  const int v_idx = blockIdx.x * blockDim.x + threadIdx.x;
  const int vec_n = hidden >> 3;
  if (v_idx >= vec_n) return;

  const auto* rv = reinterpret_cast<const uint4*>(resid_in + static_cast<size_t>(row) * hidden);
  const auto* sv = reinterpret_cast<const uint4*>(sh_down + static_cast<size_t>(row) * hidden);
  auto* ov = reinterpret_cast<uint4*>(x_out + static_cast<size_t>(row) * hidden);

  const uint4 ru = __ldg(&rv[v_idx]);
  const auto* rb = reinterpret_cast<const __nv_bfloat162*>(&ru);
  float acc[8];
#pragma unroll
  for (int i = 0; i < 4; ++i) {
    const float2 f = __bfloat1622float2(rb[i]);
    acc[2 * i] = f.x;
    acc[2 * i + 1] = f.y;
  }

  const float* w = expert_weights + static_cast<size_t>(row) * top_k;
  const __nv_bfloat16* rd_base = routed_down + static_cast<size_t>(row) * top_k * hidden;
  for (int k = 0; k < top_k; ++k) {
    const float wk = w[k];
    const auto* kv = reinterpret_cast<const uint4*>(rd_base + static_cast<size_t>(k) * hidden);
    const uint4 ku = __ldg(&kv[v_idx]);
    const auto* kb = reinterpret_cast<const __nv_bfloat162*>(&ku);
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      const float2 f = __bfloat1622float2(kb[i]);
      acc[2 * i] = fmaf(wk, f.x, acc[2 * i]);
      acc[2 * i + 1] = fmaf(wk, f.y, acc[2 * i + 1]);
    }
  }

  const float ss = sh_scale[row];
  const uint4 su = __ldg(&sv[v_idx]);
  const auto* sb = reinterpret_cast<const __nv_bfloat162*>(&su);
  uint4 out_u{};
  auto* ob = reinterpret_cast<__nv_bfloat162*>(&out_u);
#pragma unroll
  for (int i = 0; i < 4; ++i) {
    const float2 f = __bfloat1622float2(sb[i]);
    ob[i] = __floats2bfloat162_rn(fmaf(ss, f.x, acc[2 * i]), fmaf(ss, f.y, acc[2 * i + 1]));
  }
  ov[v_idx] = out_u;
}

// 12. Drama 3 backbone & AudioDecoder tower kernels.
__global__ void embed_backbone_kernel(const uint32_t* __restrict__ frames,
                                      const __nv_bfloat16* __restrict__ embed_tokens,
                                      const __nv_bfloat16* __restrict__ cb_embeds,
                                      __nv_bfloat16* __restrict__ out, int hidden, int frame_width,
                                      int cb_vocab, uint32_t sem_start, uint32_t sem_end,
                                      int backbone_cb_count) {
  const int row = blockIdx.x;
  const uint32_t* f = frames + static_cast<size_t>(row) * frame_width;
  const uint32_t tok = f[0];
  const bool is_sem = (tok >= sem_start) && (tok <= sem_end);
  const float inv_scale = is_sem ? rsqrtf(1.0f + static_cast<float>(backbone_cb_count)) : 1.0f;
  const __nv_bfloat16* tr = embed_tokens + static_cast<size_t>(tok) * hidden;
  __nv_bfloat16* dst = out + static_cast<size_t>(row) * hidden;

  for (int c = threadIdx.x; c < hidden; c += blockDim.x) {
    float acc = b2f(tr[c]);
    if (is_sem) {
      for (int b = 1; b < 1 + backbone_cb_count; ++b) {
        uint32_t code = f[1 + b];
        if (code >= static_cast<uint32_t>(cb_vocab)) code = static_cast<uint32_t>(cb_vocab - 1);
        acc += b2f(cb_embeds[(static_cast<size_t>(b) * cb_vocab + code) * hidden + c]);
      }
      acc *= inv_scale;
    }
    dst[c] = f2b(acc);
  }
}

__global__ void shared_input_kernel(const uint32_t* __restrict__ frames,
                                    const __nv_bfloat16* __restrict__ cb_embeds,
                                    __nv_bfloat16* __restrict__ out, int hidden, int frame_width,
                                    int cb_vocab, uint32_t sem_start, uint32_t sem_end,
                                    int first_cb, int end_cb) {
  const int row = blockIdx.x;
  const uint32_t* f = frames + static_cast<size_t>(row) * frame_width;
  const bool is_sem = (f[0] >= sem_start) && (f[0] <= sem_end);
  __nv_bfloat16* dst = out + static_cast<size_t>(row) * hidden;
  for (int c = threadIdx.x; c < hidden; c += blockDim.x) {
    float acc = 0.0f;
    if (is_sem) {
      for (int b = first_cb; b < end_cb; ++b) {
        uint32_t code = f[1 + b];
        if (code >= static_cast<uint32_t>(cb_vocab)) code = static_cast<uint32_t>(cb_vocab - 1);
        acc += b2f(cb_embeds[(static_cast<size_t>(b) * cb_vocab + code) * hidden + c]);
      }
    }
    dst[c] = f2b(acc);
  }
}

__global__ void eh_prep_kernel(const __nv_bfloat16* __restrict__ hidden_in,
                               const __nv_bfloat16* __restrict__ tok_emb,
                               const uint32_t* __restrict__ code_ids,
                               const uint32_t* __restrict__ is_sem,
                               const __nv_bfloat16* __restrict__ shared_in,
                               const __nv_bfloat16* __restrict__ enorm_w,
                               const __nv_bfloat16* __restrict__ hnorm_w,
                               __nv_bfloat16* __restrict__ eh_out, int hidden, int vocab_size,
                               int has_shared, float eps) {
  __shared__ float smem[32];
  const int row = blockIdx.x;
  const int half_id = blockIdx.y;
  __nv_bfloat16* dst =
      eh_out + static_cast<size_t>(row) * (2 * hidden) + static_cast<size_t>(half_id) * hidden;

  if (half_id == 0) {
    const bool sem = is_sem[row] != 0;
    uint32_t cid = code_ids[row];
    if (cid >= static_cast<uint32_t>(vocab_size)) cid = static_cast<uint32_t>(vocab_size - 1);
    const __nv_bfloat16* te = tok_emb + static_cast<size_t>(cid) * hidden;
    const __nv_bfloat16* sh = has_shared ? (shared_in + static_cast<size_t>(row) * hidden) : nullptr;
    float sq = 0.0f;
    for (int c = threadIdx.x; c < hidden; c += blockDim.x) {
      float v = sem ? b2f(te[c]) : 0.0f;
      if (sh) v += b2f(sh[c]);
      sq += v * v;
    }
    const float inv_rms = rsqrtf(block_sum(sq, smem) / static_cast<float>(hidden) + eps);
    for (int c = threadIdx.x; c < hidden; c += blockDim.x) {
      float v = sem ? b2f(te[c]) : 0.0f;
      if (sh) v += b2f(sh[c]);
      dst[c] = f2b(v * inv_rms * (1.0f + b2f(enorm_w[c])));
    }
  } else {
    const __nv_bfloat16* hr = hidden_in + static_cast<size_t>(row) * hidden;
    float sq = 0.0f;
    for (int c = threadIdx.x; c < hidden; c += blockDim.x) {
      const float v = b2f(hr[c]);
      sq += v * v;
    }
    const float inv_rms = rsqrtf(block_sum(sq, smem) / static_cast<float>(hidden) + eps);
    for (int c = threadIdx.x; c < hidden; c += blockDim.x) {
      dst[c] = f2b(b2f(hr[c]) * inv_rms * (1.0f + b2f(hnorm_w[c])));
    }
  }
}

__global__ void tower_qkv_rope_cache_kernel(
    const __nv_bfloat16* __restrict__ qkv_in, const __nv_bfloat16* __restrict__ qn_w,
    const __nv_bfloat16* __restrict__ kn_w, __nv_bfloat16* __restrict__ q_out,
    __nv_bfloat16* __restrict__ gate_out, __nv_bfloat16* __restrict__ k_cache,
    __nv_bfloat16* __restrict__ v_cache, int pos_start, const int* __restrict__ pos_dev, int nq,
    int nkv, int head_dim, int rotary_dim, float rope_base, float eps) {
  __shared__ float smem[32];
  __shared__ float s_vec[256];
  const int row = blockIdx.x;
  const int h_idx = blockIdx.y;
  const int d = threadIdx.x;
  if (d >= head_dim) return;

  const int q_w = nq * head_dim;
  const int kv_w = nkv * head_dim;
  const __nv_bfloat16* row_in = qkv_in + static_cast<size_t>(row) * (2 * q_w + 2 * kv_w);
  const int pos = (pos_dev ? pos_dev[0] : pos_start) + row;

  if (h_idx < nq) {
    const __nv_bfloat16* q_src = row_in + static_cast<size_t>(h_idx) * (2 * head_dim);
    const size_t dst_off = (static_cast<size_t>(row) * nq + h_idx) * head_dim;
    gate_out[dst_off + d] = q_src[head_dim + d];
    const float val = b2f(q_src[d]);
    const float inv_rms = rsqrtf(block_sum(val * val, smem) / static_cast<float>(head_dim) + eps);
    s_vec[d] = val * inv_rms * (1.0f + b2f(qn_w[d]));
    __syncthreads();

    float out_v = s_vec[d];
    if (d < rotary_dim) {
      const int pair = d & ~1;
      const float freq = 1.0f / powf(rope_base, static_cast<float>(pair) / static_cast<float>(rotary_dim));
      const float ang = static_cast<float>(pos) * freq;
      const float c = cosf(ang), s = sinf(ang);
      const float ev = s_vec[pair], od = s_vec[pair + 1];
      out_v = ((d & 1) == 0) ? (ev * c - od * s) : (od * c + ev * s);
    }
    q_out[dst_off + d] = f2b(out_v);
  } else {
    const int kvh = h_idx - nq;
    const __nv_bfloat16* k_src = row_in + 2 * q_w + static_cast<size_t>(kvh) * head_dim;
    const __nv_bfloat16* v_src = row_in + 2 * q_w + kv_w + static_cast<size_t>(kvh) * head_dim;
    const size_t cache_off = (static_cast<size_t>(pos) * nkv + kvh) * head_dim;
    v_cache[cache_off + d] = v_src[d];
    const float val = b2f(k_src[d]);
    const float inv_rms = rsqrtf(block_sum(val * val, smem) / static_cast<float>(head_dim) + eps);
    s_vec[d] = val * inv_rms * (1.0f + b2f(kn_w[d]));
    __syncthreads();

    float out_v = s_vec[d];
    if (d < rotary_dim) {
      const int pair = d & ~1;
      const float freq = 1.0f / powf(rope_base, static_cast<float>(pair) / static_cast<float>(rotary_dim));
      const float ang = static_cast<float>(pos) * freq;
      const float c = cosf(ang), s = sinf(ang);
      const float ev = s_vec[pair], od = s_vec[pair + 1];
      out_v = ((d & 1) == 0) ? (ev * c - od * s) : (od * c + ev * s);
    }
    k_cache[cache_off + d] = f2b(out_v);
  }
}

// 1-warp-per-head tower GQA + sigmoid(gate): uint4 128-bit KV loads, ZERO __syncthreads()!
// Grid: (rows, (nq + 3) / 4, 1), Block: (128, 1, 1).
__global__ void tower_gqa_gated_kernel(const __nv_bfloat16* __restrict__ q,
                                       const __nv_bfloat16* __restrict__ gate,
                                       const __nv_bfloat16* __restrict__ k_cache,
                                       const __nv_bfloat16* __restrict__ v_cache,
                                       __nv_bfloat16* __restrict__ out, int pos_start,
                                       const int* __restrict__ pos_dev, int nq, int nkv,
                                       int head_dim) {
  const int row = blockIdx.x;
  const int wid = threadIdx.x >> 5;
  const int lane = threadIdx.x & 31;
  const int qh = blockIdx.y * 4 + wid;
  if (qh >= nq) return;

  const int kvh = qh / (nq / nkv);
  const int max_pos = (pos_dev ? pos_dev[0] : pos_start) + row;
  const float scale = rsqrtf(static_cast<float>(head_dim));
  const size_t q_off = (static_cast<size_t>(row) * nq + qh) * head_dim;

  const uint4 qv4 = __ldg(reinterpret_cast<const uint4*>(q + q_off + lane * 8));
  const auto* qb = reinterpret_cast<const __nv_bfloat162*>(&qv4);
  float qf[8];
#pragma unroll
  for (int i = 0; i < 4; ++i) {
    const float2 f = __bfloat1622float2(qb[i]);
    qf[2 * i] = f.x;
    qf[2 * i + 1] = f.y;
  }

  float m_max = -1e30f;
  float l_sum = 0.0f;
  float acc[8] = {0, 0, 0, 0, 0, 0, 0, 0};

  for (int t = 0; t <= max_pos; ++t) {
    const size_t kv_off = (static_cast<size_t>(t) * nkv + kvh) * head_dim + lane * 8;
    const uint4 kv4 = __ldg(reinterpret_cast<const uint4*>(k_cache + kv_off));
    const auto* kb = reinterpret_cast<const __nv_bfloat162*>(&kv4);
    float dot = 0.0f;
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      const float2 kf = __bfloat1622float2(kb[i]);
      dot = fmaf(qf[2 * i], kf.x, dot);
      dot = fmaf(qf[2 * i + 1], kf.y, dot);
    }
    dot = warp_sum(dot) * scale;

    const float new_max = fmaxf(m_max, dot);
    const float alpha = __expf(m_max - new_max);
    const float p = __expf(dot - new_max);

    const uint4 vv4 = __ldg(reinterpret_cast<const uint4*>(v_cache + kv_off));
    const auto* vb = reinterpret_cast<const __nv_bfloat162*>(&vv4);
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      const float2 vf = __bfloat1622float2(vb[i]);
      acc[2 * i] = acc[2 * i] * alpha + p * vf.x;
      acc[2 * i + 1] = acc[2 * i + 1] * alpha + p * vf.y;
    }
    l_sum = l_sum * alpha + p;
    m_max = new_max;
  }

  const float inv_l = 1.0f / fmaxf(l_sum, 1e-12f);
  const uint4 gv4 = __ldg(reinterpret_cast<const uint4*>(gate + q_off + lane * 8));
  const auto* gb = reinterpret_cast<const __nv_bfloat162*>(&gv4);
  uint4 ov4{};
  auto* ob = reinterpret_cast<__nv_bfloat162*>(&ov4);
#pragma unroll
  for (int i = 0; i < 4; ++i) {
    const float2 gf = __bfloat1622float2(gb[i]);
    ob[i] = __floats2bfloat162_rn((acc[2 * i] * inv_l) / (1.0f + __expf(-gf.x)),
                                  (acc[2 * i + 1] * inv_l) / (1.0f + __expf(-gf.y)));
  }
  *reinterpret_cast<uint4*>(out + q_off + lane * 8) = ov4;
}

// Register-resident 1-CTA GPU top-K / top-P sampler for vocab <= 4096 (~2 us, 100% graphable!).
__global__ void tower_sample_topk_topp_bf16_kernel(
    const __nv_bfloat16* __restrict__ logits, const float* __restrict__ inv_temp_dev,
    const float* __restrict__ top_p_dev, const float* __restrict__ rand_u_dev,
    uint32_t* __restrict__ next_code_id_dev, uint32_t* __restrict__ out_code_slot_dev,
    int vocab_size, int top_k) {
  __shared__ float s_warp_v[8];
  __shared__ uint32_t s_warp_i[8];
  __shared__ float s_top_v[64];
  __shared__ uint32_t s_top_i[64];
  __shared__ float s_smem[32];
  __shared__ float s_full_sum;
  __shared__ uint32_t s_picked;

  const int tid = threadIdx.x;
  const int wid = tid >> 5;
  const int lane = tid & 31;

  // Each of 256 threads holds 16 elements in registers (covers up to vocab_size = 4096).
  float v[16];
  float local_max = -1e30f;
#pragma unroll
  for (int j = 0; j < 16; ++j) {
    const int idx = tid + j * 256;
    const float val = (idx < vocab_size) ? b2f(logits[idx]) : -1e30f;
    v[j] = val;
    if (val > local_max) local_max = val;
  }

  // Full-vocab softmax denominator before top-K selection (matches official Fish Audio S2 / TensorFold).
  float wm = local_max;
#pragma unroll
  for (int o = 16; o > 0; o >>= 1) wm = fmaxf(wm, __shfl_xor_sync(0xffffffffu, wm, o));
  if (lane == 0) s_warp_v[wid] = wm;
  __syncthreads();
  float gmax = (tid < 8) ? s_warp_v[tid] : -1e30f;
  if (wid == 0) {
#pragma unroll
    for (int o = 4; o > 0; o >>= 1) gmax = fmaxf(gmax, __shfl_xor_sync(0xffffffffu, gmax, o));
    if (lane == 0) s_warp_v[0] = gmax;
  }
  __syncthreads();
  const float inv_t_all = inv_temp_dev[0];
  const float global_max_s = s_warp_v[0] * inv_t_all;
  float local_exp = 0.0f;
  if (inv_t_all > 0.0f) {
#pragma unroll
    for (int j = 0; j < 16; ++j) {
      const int idx = tid + j * 256;
      if (idx < vocab_size) local_exp += __expf(v[j] * inv_t_all - global_max_s);
    }
  }
  const float total_exp = block_sum(local_exp, s_smem);
  if (tid == 0) s_full_sum = total_exp;
  __syncthreads();

  const int k_eff = (top_k < 64) ? ((top_k < vocab_size) ? top_k : vocab_size) : 64;
  for (int t = 0; t < k_eff; ++t) {
    float lv = -1e30f;
    uint32_t li = 0xFFFFFFFFu;
#pragma unroll
    for (int j = 0; j < 16; ++j) {
      const uint32_t idx = static_cast<uint32_t>(tid + j * 256);
      if (v[j] > lv || (v[j] == lv && idx < li)) {
        lv = v[j];
        li = idx;
      }
    }
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) {
      const float ov = __shfl_down_sync(0xffffffffu, lv, o);
      const uint32_t oi = __shfl_down_sync(0xffffffffu, li, o);
      if (ov > lv || (ov == lv && oi < li)) {
        lv = ov;
        li = oi;
      }
    }
    if (lane == 0) {
      s_warp_v[wid] = lv;
      s_warp_i[wid] = li;
    }
    __syncthreads();
    if (tid == 0) {
      float bv = s_warp_v[0];
      uint32_t bi = s_warp_i[0];
      for (int w = 1; w < 8; ++w) {
        if (s_warp_v[w] > bv || (s_warp_v[w] == bv && s_warp_i[w] < bi)) {
          bv = s_warp_v[w];
          bi = s_warp_i[w];
        }
      }
      s_top_v[t] = bv;
      s_top_i[t] = bi;
      s_picked = bi;
    }
    __syncthreads();
    const uint32_t pk = s_picked;
    if ((pk & 255u) == static_cast<uint32_t>(tid)) {
      v[pk >> 8] = -1e30f;
    }
  }

  if (tid == 0) {
    const float inv_t = inv_temp_dev[0];
    uint32_t chosen = s_top_i[0];
    if (inv_t > 0.0f && k_eff > 1) {
      const float top_p = top_p_dev[0];
      const float u = fminf(fmaxf(rand_u_dev[0], 0.0f), 0.999999f);
      const float max_s = s_top_v[0] * inv_t;
      const float inv_full = 1.0f / fmaxf(s_full_sum, 1e-12f);
      float probs[64];
      float cum = 0.0f;
      int keep = k_eff;
      for (int t = 0; t < k_eff; ++t) {
        probs[t] = __expf(s_top_v[t] * inv_t - max_s) * inv_full;
        cum += probs[t];
        if (cum > top_p) {
          keep = (t == 0) ? 1 : t;  // match official Drama 3 codebook sampling (`keep_top_p_crossing_token=False`)
          break;
        }
      }
      float renorm = 0.0f;
      for (int t = 0; t < keep; ++t) renorm += probs[t];
      const float target = u * renorm;
      float acc = 0.0f;
      for (int t = 0; t < keep; ++t) {
        acc += probs[t];
        if (acc >= target) {
          chosen = s_top_i[t];
          break;
        }
      }
    }
    *next_code_id_dev = chosen;
    *out_code_slot_dev = chosen;
  }
}

// ---------------------------------------------------------------------------
// 13. Hardware SM121 FP8 E4M3 Tower GEMV + Prefill Dequant + CFG2 MoE Dedup
// ---------------------------------------------------------------------------

__device__ __forceinline__ void unpack8_e2m1_f32(uint32_t packed, float2& w0, float2& w1,
                                                 float2& w2, float2& w3) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1200
  uint32_t h0, h1, h2, h3;
  asm volatile(
      "{\n"
      ".reg .b8 b0, b1, b2, b3;\n"
      "mov.b32 {b0, b1, b2, b3}, %4;\n"
      "cvt.rn.f16x2.e2m1x2 %0, b0;\n"
      "cvt.rn.f16x2.e2m1x2 %1, b1;\n"
      "cvt.rn.f16x2.e2m1x2 %2, b2;\n"
      "cvt.rn.f16x2.e2m1x2 %3, b3;\n"
      "}\n"
      : "=r"(h0), "=r"(h1), "=r"(h2), "=r"(h3)
      : "r"(packed));
  w0 = __half22float2(*reinterpret_cast<const __half2*>(&h0));
  w1 = __half22float2(*reinterpret_cast<const __half2*>(&h1));
  w2 = __half22float2(*reinterpret_cast<const __half2*>(&h2));
  w3 = __half22float2(*reinterpret_cast<const __half2*>(&h3));
#else
  w0 = make_float2(kE2M1[packed & 0xFu], kE2M1[(packed >> 4) & 0xFu]);
  w1 = make_float2(kE2M1[(packed >> 8) & 0xFu], kE2M1[(packed >> 12) & 0xFu]);
  w2 = make_float2(kE2M1[(packed >> 16) & 0xFu], kE2M1[(packed >> 20) & 0xFu]);
  w3 = make_float2(kE2M1[(packed >> 24) & 0xFu], kE2M1[(packed >> 28) & 0xFu]);
#endif
}

__device__ __forceinline__ void unpack4_fp8_f32(uint32_t packed, float2& w0, float2& w1) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 890
  uint32_t h0, h1;
  asm("cvt.rn.f16x2.e4m3x2 %0, %1;" : "=r"(h0) : "h"(static_cast<uint16_t>(packed & 0xFFFFu)));
  asm("cvt.rn.f16x2.e4m3x2 %0, %1;" : "=r"(h1) : "h"(static_cast<uint16_t>(packed >> 16)));
  w0 = __half22float2(*reinterpret_cast<const __half2*>(&h0));
  w1 = __half22float2(*reinterpret_cast<const __half2*>(&h1));
#else
  w0 = make_float2(dec_fp8(packed & 0xFFu), dec_fp8((packed >> 8) & 0xFFu));
  w1 = make_float2(dec_fp8((packed >> 16) & 0xFFu), dec_fp8((packed >> 24) & 0xFFu));
#endif
}

__device__ __forceinline__ float dot4_fp8_f32(uint32_t packed, float2 a0, float2 a1) {
  float2 w0, w1;
  unpack4_fp8_f32(packed, w0, w1);
  return fmaf(w1.y, a1.y, fmaf(w1.x, a1.x, fmaf(w0.y, a0.y, w0.x * a0.x)));
}

__device__ __forceinline__ float dot16_fp8_f32(uint4 wp, float2 a0, float2 a1, float2 a2, float2 a3,
                                               float2 a4, float2 a5, float2 a6, float2 a7) {
  return dot4_fp8_f32(wp.x, a0, a1) + dot4_fp8_f32(wp.y, a2, a3) + dot4_fp8_f32(wp.z, a4, a5) +
         dot4_fp8_f32(wp.w, a6, a7);
}

__global__ void quant_bf16_to_fp8_rowscale_kernel(const __nv_bfloat16* __restrict__ w_bf16,
                                                  uint8_t* __restrict__ w_fp8,
                                                  float* __restrict__ row_scales, int K) {
  __shared__ float smem[32];
  const int row = blockIdx.x;
  const int tid = threadIdx.x;
  const int wid = tid >> 5;
  const int lane = tid & 31;
  const int vec8 = K >> 3;
  const auto* src8 = reinterpret_cast<const uint4*>(w_bf16 + static_cast<size_t>(row) * K);

  float lmax = 0.0f;
  for (int i = tid; i < vec8; i += blockDim.x) {
    const uint4 u = src8[i];
    const auto* b = reinterpret_cast<const __nv_bfloat162*>(&u);
#pragma unroll
    for (int j = 0; j < 4; ++j) {
      const float2 f = __bfloat1622float2(b[j]);
      lmax = fmaxf(lmax, fmaxf(fabsf(f.x), fabsf(f.y)));
    }
  }
#pragma unroll
  for (int o = 16; o > 0; o >>= 1) lmax = fmaxf(lmax, __shfl_xor_sync(0xffffffffu, lmax, o));
  if (lane == 0) smem[wid] = lmax;
  __syncthreads();
  const int nw = (blockDim.x + 31) >> 5;
  float rmax = (tid < nw) ? smem[tid] : 0.0f;
  if (wid == 0) {
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) rmax = fmaxf(rmax, __shfl_xor_sync(0xffffffffu, rmax, o));
    if (lane == 0) smem[0] = rmax;
  }
  __syncthreads();
  const float scale = (smem[0] > 0.0f) ? (smem[0] * (1.0f / 448.0f)) : 1.0f;
  const float inv = 1.0f / scale;
  if (tid == 0) row_scales[row] = scale;

  auto* dst8 = reinterpret_cast<uint2*>(w_fp8 + static_cast<size_t>(row) * K);
  for (int i = tid; i < vec8; i += blockDim.x) {
    const uint4 u = src8[i];
    const auto* b = reinterpret_cast<const __nv_bfloat162*>(&u);
    uint8_t out_b[8];
#pragma unroll
    for (int j = 0; j < 4; ++j) {
      const float2 f = __bfloat1622float2(b[j]);
      const __nv_fp8_e4m3 f0(fminf(fmaxf(f.x * inv, -448.0f), 448.0f));
      const __nv_fp8_e4m3 f1(fminf(fmaxf(f.y * inv, -448.0f), 448.0f));
      out_b[2 * j + 0] = f0.__x;
      out_b[2 * j + 1] = f1.__x;
    }
    dst8[i] = *reinterpret_cast<const uint2*>(out_b);
  }
}

// Single-token FP8 E4M3 GEMV: 8 warps/CTA x 2 rows/warp = 16 rows/CTA, 128-bit coalesced uint4!
__global__ void fp8_gemv_bf16_kernel(__nv_bfloat16* __restrict__ out,
                                     const __nv_bfloat16* __restrict__ x,
                                     const uint8_t* __restrict__ w_fp8,
                                     const float* __restrict__ row_scales, int M, int K) {
  const int wid = threadIdx.x >> 5;
  const int lane = threadIdx.x & 31;
  const int r0 = (blockIdx.x * 8 + wid) * 2;
  if (r0 >= M) return;
  const int r1 = r0 + 1;
  const bool has_r1 = (r1 < M);

  const int vec16 = K >> 4;
  const auto* w0 = reinterpret_cast<const uint4*>(w_fp8 + static_cast<size_t>(r0) * K);
  const auto* w1 = has_r1 ? reinterpret_cast<const uint4*>(w_fp8 + static_cast<size_t>(r1) * K)
                          : nullptr;
  const auto* xv = reinterpret_cast<const uint4*>(x);

  float acc0 = 0.0f, acc1 = 0.0f;
  for (int i = lane; i < vec16; i += 32) {
    const uint4 x0 = __ldg(&xv[2 * i + 0]);
    const uint4 x1 = __ldg(&xv[2 * i + 1]);
    const auto* xb0 = reinterpret_cast<const __nv_bfloat162*>(&x0);
    const auto* xb1 = reinterpret_cast<const __nv_bfloat162*>(&x1);
    const float2 a0 = __bfloat1622float2(xb0[0]);
    const float2 a1 = __bfloat1622float2(xb0[1]);
    const float2 a2 = __bfloat1622float2(xb0[2]);
    const float2 a3 = __bfloat1622float2(xb0[3]);
    const float2 a4 = __bfloat1622float2(xb1[0]);
    const float2 a5 = __bfloat1622float2(xb1[1]);
    const float2 a6 = __bfloat1622float2(xb1[2]);
    const float2 a7 = __bfloat1622float2(xb1[3]);

    acc0 += dot16_fp8_f32(__ldg(&w0[i]), a0, a1, a2, a3, a4, a5, a6, a7);
    if (has_r1) {
      acc1 += dot16_fp8_f32(__ldg(&w1[i]), a0, a1, a2, a3, a4, a5, a6, a7);
    }
  }
  acc0 = warp_sum(acc0);
  if (lane == 0) out[r0] = f2b(acc0 * row_scales[r0]);
  if (has_r1) {
    acc1 = warp_sum(acc1);
    if (lane == 0) out[r1] = f2b(acc1 * row_scales[r1]);
  }
}

// Fused single-token FP8 E4M3 Gate+Up SwiGLU GEMV (reads x ONCE for both w1 & w3!)
__global__ void fp8_gemv_swiglu_bf16_kernel(__nv_bfloat16* __restrict__ out,
                                            const __nv_bfloat16* __restrict__ x,
                                            const uint8_t* __restrict__ gw_fp8,
                                            const float* __restrict__ g_scales,
                                            const uint8_t* __restrict__ uw_fp8,
                                            const float* __restrict__ u_scales, int M, int K) {
  const int wid = threadIdx.x >> 5;
  const int lane = threadIdx.x & 31;
  const int r0 = (blockIdx.x * 8 + wid) * 2;
  if (r0 >= M) return;
  const int r1 = r0 + 1;
  const bool has_r1 = (r1 < M);

  const int vec16 = K >> 4;
  const auto* wg0 = reinterpret_cast<const uint4*>(gw_fp8 + static_cast<size_t>(r0) * K);
  const auto* wu0 = reinterpret_cast<const uint4*>(uw_fp8 + static_cast<size_t>(r0) * K);
  const auto* wg1 = has_r1 ? reinterpret_cast<const uint4*>(gw_fp8 + static_cast<size_t>(r1) * K)
                           : nullptr;
  const auto* wu1 = has_r1 ? reinterpret_cast<const uint4*>(uw_fp8 + static_cast<size_t>(r1) * K)
                           : nullptr;
  const auto* xv = reinterpret_cast<const uint4*>(x);

  float ag0 = 0.0f, au0 = 0.0f, ag1 = 0.0f, au1 = 0.0f;
  for (int i = lane; i < vec16; i += 32) {
    const uint4 x0 = __ldg(&xv[2 * i + 0]);
    const uint4 x1 = __ldg(&xv[2 * i + 1]);
    const auto* xb0 = reinterpret_cast<const __nv_bfloat162*>(&x0);
    const auto* xb1 = reinterpret_cast<const __nv_bfloat162*>(&x1);
    const float2 a0 = __bfloat1622float2(xb0[0]);
    const float2 a1 = __bfloat1622float2(xb0[1]);
    const float2 a2 = __bfloat1622float2(xb0[2]);
    const float2 a3 = __bfloat1622float2(xb0[3]);
    const float2 a4 = __bfloat1622float2(xb1[0]);
    const float2 a5 = __bfloat1622float2(xb1[1]);
    const float2 a6 = __bfloat1622float2(xb1[2]);
    const float2 a7 = __bfloat1622float2(xb1[3]);

    ag0 += dot16_fp8_f32(__ldg(&wg0[i]), a0, a1, a2, a3, a4, a5, a6, a7);
    au0 += dot16_fp8_f32(__ldg(&wu0[i]), a0, a1, a2, a3, a4, a5, a6, a7);
    if (has_r1) {
      ag1 += dot16_fp8_f32(__ldg(&wg1[i]), a0, a1, a2, a3, a4, a5, a6, a7);
      au1 += dot16_fp8_f32(__ldg(&wu1[i]), a0, a1, a2, a3, a4, a5, a6, a7);
    }
  }
  ag0 = warp_sum(ag0);
  au0 = warp_sum(au0);
  if (lane == 0) {
    const float g = ag0 * g_scales[r0];
    out[r0] = f2b((g / (1.0f + __expf(-g))) * (au0 * u_scales[r0]));
  }
  if (has_r1) {
    ag1 = warp_sum(ag1);
    au1 = warp_sum(au1);
    if (lane == 0) {
      const float g = ag1 * g_scales[r1];
      out[r1] = f2b((g / (1.0f + __expf(-g))) * (au1 * u_scales[r1]));
    }
  }
}

template <int B>
__global__ void fp8_gemv_batch_bf16_kernel(__nv_bfloat16* __restrict__ out,
                                           const __nv_bfloat16* __restrict__ x,
                                           const uint8_t* __restrict__ w_fp8,
                                           const float* __restrict__ row_scales, int M, int K) {
  const int wid = threadIdx.x >> 5;
  const int lane = threadIdx.x & 31;
  const int row = blockIdx.x * 8 + wid;
  if (row >= M) return;

  const int vec16 = K >> 4;
  const auto* wr = reinterpret_cast<const uint4*>(w_fp8 + static_cast<size_t>(row) * K);
  float acc[B];
#pragma unroll
  for (int b = 0; b < B; ++b) acc[b] = 0.0f;

  for (int i = lane; i < vec16; i += 32) {
    const uint4 wp = __ldg(&wr[i]);
    float2 w0, w1, w2, w3, w4, w5, w6, w7;
    unpack4_fp8_f32(wp.x, w0, w1);
    unpack4_fp8_f32(wp.y, w2, w3);
    unpack4_fp8_f32(wp.z, w4, w5);
    unpack4_fp8_f32(wp.w, w6, w7);
#pragma unroll
    for (int b = 0; b < B; ++b) {
      const auto* xv = reinterpret_cast<const uint4*>(x + static_cast<size_t>(b) * K);
      const uint4 x0 = __ldg(&xv[2 * i + 0]);
      const uint4 x1 = __ldg(&xv[2 * i + 1]);
      const auto* xb0 = reinterpret_cast<const __nv_bfloat162*>(&x0);
      const auto* xb1 = reinterpret_cast<const __nv_bfloat162*>(&x1);
      const float2 a0 = __bfloat1622float2(xb0[0]);
      const float2 a1 = __bfloat1622float2(xb0[1]);
      const float2 a2 = __bfloat1622float2(xb0[2]);
      const float2 a3 = __bfloat1622float2(xb0[3]);
      const float2 a4 = __bfloat1622float2(xb1[0]);
      const float2 a5 = __bfloat1622float2(xb1[1]);
      const float2 a6 = __bfloat1622float2(xb1[2]);
      const float2 a7 = __bfloat1622float2(xb1[3]);
      float d = acc[b];
      d = fmaf(w0.x, a0.x, d); d = fmaf(w0.y, a0.y, d);
      d = fmaf(w1.x, a1.x, d); d = fmaf(w1.y, a1.y, d);
      d = fmaf(w2.x, a2.x, d); d = fmaf(w2.y, a2.y, d);
      d = fmaf(w3.x, a3.x, d); d = fmaf(w3.y, a3.y, d);
      d = fmaf(w4.x, a4.x, d); d = fmaf(w4.y, a4.y, d);
      d = fmaf(w5.x, a5.x, d); d = fmaf(w5.y, a5.y, d);
      d = fmaf(w6.x, a6.x, d); d = fmaf(w6.y, a6.y, d);
      d = fmaf(w7.x, a7.x, d); d = fmaf(w7.y, a7.y, d);
      acc[b] = d;
    }
  }
  const float sc = row_scales[row];
#pragma unroll
  for (int b = 0; b < B; ++b) {
    const float v = warp_sum(acc[b]);
    if (lane == 0) out[static_cast<size_t>(b) * M + row] = f2b(v * sc);
  }
}

__global__ void dequant_fp8_to_bf16_kernel(const uint8_t* __restrict__ w_fp8,
                                           const float* __restrict__ row_scales,
                                           __nv_bfloat16* __restrict__ dst_bf16, int M, int K) {
  const int vec16 = K >> 4;
  const size_t total = static_cast<size_t>(M) * vec16;
  const size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (idx >= total) return;
  const int row = static_cast<int>(idx / vec16);
  const float sc = __ldg(&row_scales[row]);
  const uint4 wp = reinterpret_cast<const uint4*>(w_fp8)[idx];
  float2 w0, w1, w2, w3, w4, w5, w6, w7;
  unpack4_fp8_f32(wp.x, w0, w1);
  unpack4_fp8_f32(wp.y, w2, w3);
  unpack4_fp8_f32(wp.z, w4, w5);
  unpack4_fp8_f32(wp.w, w6, w7);
  uint4 o0{}, o1{};
  auto* ob0 = reinterpret_cast<__nv_bfloat162*>(&o0);
  auto* ob1 = reinterpret_cast<__nv_bfloat162*>(&o1);
  ob0[0] = __floats2bfloat162_rn(w0.x * sc, w0.y * sc);
  ob0[1] = __floats2bfloat162_rn(w1.x * sc, w1.y * sc);
  ob0[2] = __floats2bfloat162_rn(w2.x * sc, w2.y * sc);
  ob0[3] = __floats2bfloat162_rn(w3.x * sc, w3.y * sc);
  ob1[0] = __floats2bfloat162_rn(w4.x * sc, w4.y * sc);
  ob1[1] = __floats2bfloat162_rn(w5.x * sc, w5.y * sc);
  ob1[2] = __floats2bfloat162_rn(w6.x * sc, w6.y * sc);
  ob1[3] = __floats2bfloat162_rn(w7.x * sc, w7.y * sc);
  auto* dst = reinterpret_cast<uint4*>(dst_bf16);
  dst[2 * idx + 0] = o0;
  dst[2 * idx + 1] = o1;
}

__global__ void dequant_nvfp4_to_bf16_kernel(const uint8_t* __restrict__ w_packed,
                                             const uint8_t* __restrict__ w_scales, float s2,
                                             __nv_bfloat16* __restrict__ dst_bf16, int M, int K) {
  const int num_g = K >> 4;
  const size_t total = static_cast<size_t>(M) * num_g;
  const size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (idx >= total) return;
  const uint2 p = reinterpret_cast<const uint2*>(w_packed)[idx];
  const float sc = dec_fp8(w_scales[idx]) * s2;
  float2 w0, w1, w2, w3, w4, w5, w6, w7;
  unpack8_e2m1_f32(p.x, w0, w1, w2, w3);
  unpack8_e2m1_f32(p.y, w4, w5, w6, w7);
  uint4 o0{}, o1{};
  auto* ob0 = reinterpret_cast<__nv_bfloat162*>(&o0);
  auto* ob1 = reinterpret_cast<__nv_bfloat162*>(&o1);
  ob0[0] = __floats2bfloat162_rn(w0.x * sc, w0.y * sc);
  ob0[1] = __floats2bfloat162_rn(w1.x * sc, w1.y * sc);
  ob0[2] = __floats2bfloat162_rn(w2.x * sc, w2.y * sc);
  ob0[3] = __floats2bfloat162_rn(w3.x * sc, w3.y * sc);
  ob1[0] = __floats2bfloat162_rn(w4.x * sc, w4.y * sc);
  ob1[1] = __floats2bfloat162_rn(w5.x * sc, w5.y * sc);
  ob1[2] = __floats2bfloat162_rn(w6.x * sc, w6.y * sc);
  ob1[3] = __floats2bfloat162_rn(w7.x * sc, w7.y * sc);
  auto* dst = reinterpret_cast<uint4*>(dst_bf16);
  dst[2 * idx + 0] = o0;
  dst[2 * idx + 1] = o1;
}

// 1-warp CFG rows=2 expert deduplicator (< 1 us, 100% CUDA-graphable!).
__global__ void moe_dedup_cfg2_kernel(const uint32_t* __restrict__ expert_ids_2k,
                                      const int32_t* __restrict__ expert_remap,
                                      Cfg2MoeEntry* __restrict__ entries, int top_k) {
  if (threadIdx.x != 0) return;
  int n = 0;
  for (int s0 = 0; s0 < top_k; ++s0) {
    const uint32_t raw = expert_ids_2k[s0];
    const int32_t phys = expert_remap ? expert_remap[raw] : static_cast<int32_t>(raw);
    entries[n].phys_eid = phys;
    entries[n].mask = 1u;
    entries[n].slot0 = static_cast<uint8_t>(s0);
    entries[n].slot1 = 0u;
    entries[n].pad = 0u;
    ++n;
  }
  for (int s1 = 0; s1 < top_k; ++s1) {
    const uint32_t raw = expert_ids_2k[top_k + s1];
    const int32_t phys = expert_remap ? expert_remap[raw] : static_cast<int32_t>(raw);
    int merged = -1;
    if (phys >= 0) {
      for (int j = 0; j < top_k; ++j) {
        if (entries[j].phys_eid == phys && (entries[j].mask & 2u) == 0u) {
          merged = j;
          break;
        }
      }
    }
    if (merged >= 0) {
      entries[merged].mask |= 2u;
      entries[merged].slot1 = static_cast<uint8_t>(s1);
    } else {
      entries[n].phys_eid = phys;
      entries[n].mask = 2u;
      entries[n].slot0 = 0u;
      entries[n].slot1 = static_cast<uint8_t>(s1);
      entries[n].pad = 0u;
      ++n;
    }
  }
  while (n < 2 * top_k) {
    entries[n].phys_eid = -1;
    entries[n].mask = 0u;
    entries[n].slot0 = 0u;
    entries[n].slot1 = 0u;
    entries[n].pad = 0u;
    ++n;
  }
}

// Weight-sharing CFG2 NVFP4 Gate+Up+SwiGLU: reads each unique expert & shared expert ONCE across rows 0 & 1!
__global__ void moe_gate_up_cfg2_nvfp4_kernel(
    const __nv_bfloat16* __restrict__ x, const uint8_t* __restrict__ gate_w_slab,
    const uint8_t* __restrict__ gate_s_slab, const float* __restrict__ gate_s2,
    const uint8_t* __restrict__ up_w_slab, const uint8_t* __restrict__ up_s_slab,
    const float* __restrict__ up_s2, __nv_bfloat16* __restrict__ routed_act_out,
    const Cfg2MoeEntry* __restrict__ entries, const uint8_t* __restrict__ sh_gate_w,
    const uint8_t* __restrict__ sh_gate_s, float sh_gate_s2, const uint8_t* __restrict__ sh_up_w,
    const uint8_t* __restrict__ sh_up_s, float sh_up_s2, __nv_bfloat16* __restrict__ sh_act_out,
    int N, int K, int top_k) {
  const int entry_idx = blockIdx.y;
  const bool is_shared = (entry_idx == 2 * top_k);

  const int wid = threadIdx.x >> 5;
  const int lane = threadIdx.x & 31;
  const int r0 = blockIdx.x * 8 + wid * 2;
  if (r0 >= N) return;
  const int r1 = r0 + 1;
  const bool has_r1 = (r1 < N);

  uint8_t mask = 3u;
  int32_t phys = 0;
  uint8_t slot0 = 0, slot1 = 0;
  if (!is_shared) {
    const Cfg2MoeEntry e = entries[entry_idx];
    mask = e.mask;
    if (mask == 0u) return;
    phys = e.phys_eid;
    slot0 = e.slot0;
    slot1 = e.slot1;
  }

  __nv_bfloat16* C0 =
      is_shared ? sh_act_out : (routed_act_out + static_cast<size_t>(slot0) * N);
  __nv_bfloat16* C1 =
      is_shared ? (sh_act_out + N) : (routed_act_out + static_cast<size_t>(top_k + slot1) * N);

  if (!is_shared && phys < 0) {
    if (lane == 0) {
      if (mask & 1u) {
        C0[r0] = f2b(0.0f);
        if (has_r1) C0[r1] = f2b(0.0f);
      }
      if (mask & 2u) {
        C1[r0] = f2b(0.0f);
        if (has_r1) C1[r1] = f2b(0.0f);
      }
    }
    return;
  }

  const int half_K = K >> 1;
  const int num_g = K >> 4;
  const size_t expert_w_stride = static_cast<size_t>(N) * half_K;
  const size_t expert_s_stride = static_cast<size_t>(N) * num_g;
  const uint8_t *Gw, *Gs, *Uw, *Us;
  float gs2, us2;
  if (is_shared) {
    Gw = sh_gate_w; Gs = sh_gate_s; gs2 = sh_gate_s2;
    Uw = sh_up_w;   Us = sh_up_s;   us2 = sh_up_s2;
  } else {
    const uint32_t eid = static_cast<uint32_t>(phys);
    Gw = gate_w_slab + static_cast<size_t>(eid) * expert_w_stride;
    Gs = gate_s_slab + static_cast<size_t>(eid) * expert_s_stride;
    gs2 = gate_s2[eid];
    Uw = up_w_slab + static_cast<size_t>(eid) * expert_w_stride;
    Us = up_s_slab + static_cast<size_t>(eid) * expert_s_stride;
    us2 = up_s2[eid];
  }

  if (mask == 3u) {
    const auto* A0_vec = reinterpret_cast<const uint4*>(x);
    const auto* A1_vec = reinterpret_cast<const uint4*>(x + K);
    float ag0_0 = 0.0f, au0_0 = 0.0f, ag1_0 = 0.0f, au1_0 = 0.0f;
    float ag0_1 = 0.0f, au0_1 = 0.0f, ag1_1 = 0.0f, au1_1 = 0.0f;

    auto dot_unpacked = [](float2 w0, float2 w1, float2 w2, float2 w3, float2 w4, float2 w5,
                           float2 w6, float2 w7, float2 a0, float2 a1, float2 a2, float2 a3,
                           float2 a4, float2 a5, float2 a6, float2 a7) -> float {
      float d = fmaf(w0.x, a0.x, 0.0f); d = fmaf(w0.y, a0.y, d);
      d = fmaf(w1.x, a1.x, d); d = fmaf(w1.y, a1.y, d);
      d = fmaf(w2.x, a2.x, d); d = fmaf(w2.y, a2.y, d);
      d = fmaf(w3.x, a3.x, d); d = fmaf(w3.y, a3.y, d);
      d = fmaf(w4.x, a4.x, d); d = fmaf(w4.y, a4.y, d);
      d = fmaf(w5.x, a5.x, d); d = fmaf(w5.y, a5.y, d);
      d = fmaf(w6.x, a6.x, d); d = fmaf(w6.y, a6.y, d);
      d = fmaf(w7.x, a7.x, d); return fmaf(w7.y, a7.y, d);
    };

    for (int k16 = lane; k16 < num_g; k16 += 32) {
      const uint4 x00 = __ldg(&A0_vec[k16 * 2]);
      const uint4 x01 = __ldg(&A0_vec[k16 * 2 + 1]);
      const auto* ab00 = reinterpret_cast<const __nv_bfloat162*>(&x00);
      const auto* ab01 = reinterpret_cast<const __nv_bfloat162*>(&x01);
      const float2 a0 = __bfloat1622float2(ab00[0]), a1 = __bfloat1622float2(ab00[1]);
      const float2 a2 = __bfloat1622float2(ab00[2]), a3 = __bfloat1622float2(ab00[3]);
      const float2 a4 = __bfloat1622float2(ab01[0]), a5 = __bfloat1622float2(ab01[1]);
      const float2 a6 = __bfloat1622float2(ab01[2]), a7 = __bfloat1622float2(ab01[3]);

      const uint4 x10 = __ldg(&A1_vec[k16 * 2]);
      const uint4 x11 = __ldg(&A1_vec[k16 * 2 + 1]);
      const auto* ab10 = reinterpret_cast<const __nv_bfloat162*>(&x10);
      const auto* ab11 = reinterpret_cast<const __nv_bfloat162*>(&x11);
      const float2 b0 = __bfloat1622float2(ab10[0]), b1 = __bfloat1622float2(ab10[1]);
      const float2 b2 = __bfloat1622float2(ab10[2]), b3 = __bfloat1622float2(ab10[3]);
      const float2 b4 = __bfloat1622float2(ab11[0]), b5 = __bfloat1622float2(ab11[1]);
      const float2 b6 = __bfloat1622float2(ab11[2]), b7 = __bfloat1622float2(ab11[3]);

      float2 w0, w1, w2, w3, w4, w5, w6, w7;
      const uint2 pg0 = __ldg(reinterpret_cast<const uint2*>(
          Gw + static_cast<size_t>(r0) * half_K + static_cast<size_t>(k16) * 8));
      const float scg0 = dec_fp8(Gs[static_cast<size_t>(r0) * num_g + k16]);
      unpack8_e2m1_f32(pg0.x, w0, w1, w2, w3);
      unpack8_e2m1_f32(pg0.y, w4, w5, w6, w7);
      ag0_0 = fmaf(dot_unpacked(w0, w1, w2, w3, w4, w5, w6, w7, a0, a1, a2, a3, a4, a5, a6, a7), scg0, ag0_0);
      ag0_1 = fmaf(dot_unpacked(w0, w1, w2, w3, w4, w5, w6, w7, b0, b1, b2, b3, b4, b5, b6, b7), scg0, ag0_1);

      const uint2 pu0 = __ldg(reinterpret_cast<const uint2*>(
          Uw + static_cast<size_t>(r0) * half_K + static_cast<size_t>(k16) * 8));
      const float scu0 = dec_fp8(Us[static_cast<size_t>(r0) * num_g + k16]);
      unpack8_e2m1_f32(pu0.x, w0, w1, w2, w3);
      unpack8_e2m1_f32(pu0.y, w4, w5, w6, w7);
      au0_0 = fmaf(dot_unpacked(w0, w1, w2, w3, w4, w5, w6, w7, a0, a1, a2, a3, a4, a5, a6, a7), scu0, au0_0);
      au0_1 = fmaf(dot_unpacked(w0, w1, w2, w3, w4, w5, w6, w7, b0, b1, b2, b3, b4, b5, b6, b7), scu0, au0_1);

      if (has_r1) {
        const uint2 pg1 = __ldg(reinterpret_cast<const uint2*>(
            Gw + static_cast<size_t>(r1) * half_K + static_cast<size_t>(k16) * 8));
        const float scg1 = dec_fp8(Gs[static_cast<size_t>(r1) * num_g + k16]);
        unpack8_e2m1_f32(pg1.x, w0, w1, w2, w3);
        unpack8_e2m1_f32(pg1.y, w4, w5, w6, w7);
        ag1_0 = fmaf(dot_unpacked(w0, w1, w2, w3, w4, w5, w6, w7, a0, a1, a2, a3, a4, a5, a6, a7), scg1, ag1_0);
        ag1_1 = fmaf(dot_unpacked(w0, w1, w2, w3, w4, w5, w6, w7, b0, b1, b2, b3, b4, b5, b6, b7), scg1, ag1_1);

        const uint2 pu1 = __ldg(reinterpret_cast<const uint2*>(
            Uw + static_cast<size_t>(r1) * half_K + static_cast<size_t>(k16) * 8));
        const float scu1 = dec_fp8(Us[static_cast<size_t>(r1) * num_g + k16]);
        unpack8_e2m1_f32(pu1.x, w0, w1, w2, w3);
        unpack8_e2m1_f32(pu1.y, w4, w5, w6, w7);
        au1_0 = fmaf(dot_unpacked(w0, w1, w2, w3, w4, w5, w6, w7, a0, a1, a2, a3, a4, a5, a6, a7), scu1, au1_0);
        au1_1 = fmaf(dot_unpacked(w0, w1, w2, w3, w4, w5, w6, w7, b0, b1, b2, b3, b4, b5, b6, b7), scu1, au1_1);
      }
    }
    ag0_0 = warp_sum(ag0_0); au0_0 = warp_sum(au0_0);
    ag0_1 = warp_sum(ag0_1); au0_1 = warp_sum(au0_1);
    if (lane == 0) {
      const float g0 = ag0_0 * gs2;
      C0[r0] = f2b((g0 / (1.0f + __expf(-g0))) * (au0_0 * us2));
      const float g1 = ag0_1 * gs2;
      C1[r0] = f2b((g1 / (1.0f + __expf(-g1))) * (au0_1 * us2));
    }
    if (has_r1) {
      ag1_0 = warp_sum(ag1_0); au1_0 = warp_sum(au1_0);
      ag1_1 = warp_sum(ag1_1); au1_1 = warp_sum(au1_1);
      if (lane == 0) {
        const float g0 = ag1_0 * gs2;
        C0[r1] = f2b((g0 / (1.0f + __expf(-g0))) * (au1_0 * us2));
        const float g1 = ag1_1 * gs2;
        C1[r1] = f2b((g1 / (1.0f + __expf(-g1))) * (au1_1 * us2));
      }
    }
    return;
  }

  // Single-row fast path (mask == 1 or mask == 2)
  const int row = (mask & 1u) ? 0 : 1;
  __nv_bfloat16* C = (row == 0) ? C0 : C1;
  const auto* A_vec = reinterpret_cast<const uint4*>(x + static_cast<size_t>(row) * K);
  float ag0 = 0.0f, au0 = 0.0f, ag1 = 0.0f, au1 = 0.0f;
  for (int k16 = lane; k16 < num_g; k16 += 32) {
    const uint4 a_lo = __ldg(&A_vec[k16 * 2]);
    const uint4 a_hi = __ldg(&A_vec[k16 * 2 + 1]);
    const auto* ab0 = reinterpret_cast<const __nv_bfloat162*>(&a_lo);
    const auto* ab1 = reinterpret_cast<const __nv_bfloat162*>(&a_hi);
    const float2 a0 = __bfloat1622float2(ab0[0]), a1 = __bfloat1622float2(ab0[1]);
    const float2 a2 = __bfloat1622float2(ab0[2]), a3 = __bfloat1622float2(ab0[3]);
    const float2 a4 = __bfloat1622float2(ab1[0]), a5 = __bfloat1622float2(ab1[1]);
    const float2 a6 = __bfloat1622float2(ab1[2]), a7 = __bfloat1622float2(ab1[3]);

    const uint2 pg0 = __ldg(reinterpret_cast<const uint2*>(
        Gw + static_cast<size_t>(r0) * half_K + static_cast<size_t>(k16) * 8));
    const uint2 pu0 = __ldg(reinterpret_cast<const uint2*>(
        Uw + static_cast<size_t>(r0) * half_K + static_cast<size_t>(k16) * 8));
    const float scg0 = dec_fp8(Gs[static_cast<size_t>(r0) * num_g + k16]);
    const float scu0 = dec_fp8(Us[static_cast<size_t>(r0) * num_g + k16]);
    ag0 = fmaf(dot8_e2m1_f32(pg0.x, a0, a1, a2, a3) + dot8_e2m1_f32(pg0.y, a4, a5, a6, a7), scg0, ag0);
    au0 = fmaf(dot8_e2m1_f32(pu0.x, a0, a1, a2, a3) + dot8_e2m1_f32(pu0.y, a4, a5, a6, a7), scu0, au0);

    if (has_r1) {
      const uint2 pg1 = __ldg(reinterpret_cast<const uint2*>(
          Gw + static_cast<size_t>(r1) * half_K + static_cast<size_t>(k16) * 8));
      const uint2 pu1 = __ldg(reinterpret_cast<const uint2*>(
          Uw + static_cast<size_t>(r1) * half_K + static_cast<size_t>(k16) * 8));
      const float scg1 = dec_fp8(Gs[static_cast<size_t>(r1) * num_g + k16]);
      const float scu1 = dec_fp8(Us[static_cast<size_t>(r1) * num_g + k16]);
      ag1 = fmaf(dot8_e2m1_f32(pg1.x, a0, a1, a2, a3) + dot8_e2m1_f32(pg1.y, a4, a5, a6, a7), scg1, ag1);
      au1 = fmaf(dot8_e2m1_f32(pu1.x, a0, a1, a2, a3) + dot8_e2m1_f32(pu1.y, a4, a5, a6, a7), scu1, au1);
    }
  }
  ag0 = warp_sum(ag0); au0 = warp_sum(au0);
  if (lane == 0) {
    const float g = ag0 * gs2;
    C[r0] = f2b((g / (1.0f + __expf(-g))) * (au0 * us2));
  }
  if (has_r1) {
    ag1 = warp_sum(ag1); au1 = warp_sum(au1);
    if (lane == 0) {
      const float g = ag1 * gs2;
      C[r1] = f2b((g / (1.0f + __expf(-g))) * (au1 * us2));
    }
  }
}

// Weight-sharing CFG2 NVFP4 Down GEMV: reads each unique expert & shared expert ONCE across rows 0 & 1!
__global__ void moe_down_cfg2_nvfp4_kernel(
    const __nv_bfloat16* __restrict__ routed_act, const uint8_t* __restrict__ down_w_slab,
    const uint8_t* __restrict__ down_s_slab, const float* __restrict__ down_s2,
    __nv_bfloat16* __restrict__ routed_down_out, const Cfg2MoeEntry* __restrict__ entries,
    const __nv_bfloat16* __restrict__ sh_act, const uint8_t* __restrict__ sh_down_w,
    const uint8_t* __restrict__ sh_down_s, float sh_down_s2,
    __nv_bfloat16* __restrict__ sh_down_out, int N, int K, int top_k) {
  const int entry_idx = blockIdx.y;
  const bool is_shared = (entry_idx == 2 * top_k);

  const int local_out = threadIdx.x >> 5;
  const int lane = threadIdx.x & 31;
  const int n0 = blockIdx.x * 16 + local_out * 4;
  if (n0 >= N) return;

  uint8_t mask = 3u;
  int32_t phys = 0;
  uint8_t slot0 = 0, slot1 = 0;
  if (!is_shared) {
    const Cfg2MoeEntry e = entries[entry_idx];
    mask = e.mask;
    if (mask == 0u) return;
    phys = e.phys_eid;
    slot0 = e.slot0;
    slot1 = e.slot1;
  }

  __nv_bfloat16* C0 =
      is_shared ? sh_down_out : (routed_down_out + static_cast<size_t>(slot0) * N);
  __nv_bfloat16* C1 =
      is_shared ? (sh_down_out + N) : (routed_down_out + static_cast<size_t>(top_k + slot1) * N);

  if (!is_shared && phys < 0) {
    if (lane == 0) {
      for (int r = 0; r < 4; ++r) {
        if (n0 + r < N) {
          if (mask & 1u) C0[n0 + r] = f2b(0.0f);
          if (mask & 2u) C1[n0 + r] = f2b(0.0f);
        }
      }
    }
    return;
  }

  const int half_K = K >> 1;
  const int num_g = K >> 4;
  const size_t expert_w_stride = static_cast<size_t>(N) * half_K;
  const size_t expert_s_stride = static_cast<size_t>(N) * num_g;
  const uint8_t *Bp, *Bs;
  float s2;
  const __nv_bfloat16 *act0, *act1;
  if (is_shared) {
    Bp = sh_down_w; Bs = sh_down_s; s2 = sh_down_s2;
    act0 = sh_act;
    act1 = sh_act + K;
  } else {
    const uint32_t eid = static_cast<uint32_t>(phys);
    Bp = down_w_slab + static_cast<size_t>(eid) * expert_w_stride;
    Bs = down_s_slab + static_cast<size_t>(eid) * expert_s_stride;
    s2 = down_s2[eid];
    act0 = routed_act + static_cast<size_t>(slot0) * K;
    act1 = routed_act + static_cast<size_t>(top_k + slot1) * K;
  }

  if (mask == 3u) {
    const auto* A0_vec = reinterpret_cast<const uint4*>(act0);
    const auto* A1_vec = reinterpret_cast<const uint4*>(act1);
    float acc0[4] = {0, 0, 0, 0};
    float acc1[4] = {0, 0, 0, 0};

    for (int k16 = lane; k16 < num_g; k16 += 32) {
      const uint4 x00 = __ldg(&A0_vec[k16 * 2]);
      const uint4 x01 = __ldg(&A0_vec[k16 * 2 + 1]);
      const auto* ab00 = reinterpret_cast<const __nv_bfloat162*>(&x00);
      const auto* ab01 = reinterpret_cast<const __nv_bfloat162*>(&x01);
      const float2 a0 = __bfloat1622float2(ab00[0]), a1 = __bfloat1622float2(ab00[1]);
      const float2 a2 = __bfloat1622float2(ab00[2]), a3 = __bfloat1622float2(ab00[3]);
      const float2 a4 = __bfloat1622float2(ab01[0]), a5 = __bfloat1622float2(ab01[1]);
      const float2 a6 = __bfloat1622float2(ab01[2]), a7 = __bfloat1622float2(ab01[3]);

      const uint4 x10 = __ldg(&A1_vec[k16 * 2]);
      const uint4 x11 = __ldg(&A1_vec[k16 * 2 + 1]);
      const auto* ab10 = reinterpret_cast<const __nv_bfloat162*>(&x10);
      const auto* ab11 = reinterpret_cast<const __nv_bfloat162*>(&x11);
      const float2 b0 = __bfloat1622float2(ab10[0]), b1 = __bfloat1622float2(ab10[1]);
      const float2 b2 = __bfloat1622float2(ab10[2]), b3 = __bfloat1622float2(ab10[3]);
      const float2 b4 = __bfloat1622float2(ab11[0]), b5 = __bfloat1622float2(ab11[1]);
      const float2 b6 = __bfloat1622float2(ab11[2]), b7 = __bfloat1622float2(ab11[3]);

#pragma unroll
      for (int r = 0; r < 4; ++r) {
        const int nr = n0 + r;
        if (nr >= N) break;
        const uint2 p = __ldg(reinterpret_cast<const uint2*>(
            Bp + static_cast<size_t>(nr) * half_K + static_cast<size_t>(k16) * 8));
        const float sc = dec_fp8(Bs[static_cast<size_t>(nr) * num_g + k16]);
        float2 w0, w1, w2, w3, w4, w5, w6, w7;
        unpack8_e2m1_f32(p.x, w0, w1, w2, w3);
        unpack8_e2m1_f32(p.y, w4, w5, w6, w7);
        float d0 = fmaf(w0.x, a0.x, 0.0f); d0 = fmaf(w0.y, a0.y, d0);
        d0 = fmaf(w1.x, a1.x, d0); d0 = fmaf(w1.y, a1.y, d0);
        d0 = fmaf(w2.x, a2.x, d0); d0 = fmaf(w2.y, a2.y, d0);
        d0 = fmaf(w3.x, a3.x, d0); d0 = fmaf(w3.y, a3.y, d0);
        d0 = fmaf(w4.x, a4.x, d0); d0 = fmaf(w4.y, a4.y, d0);
        d0 = fmaf(w5.x, a5.x, d0); d0 = fmaf(w5.y, a5.y, d0);
        d0 = fmaf(w6.x, a6.x, d0); d0 = fmaf(w6.y, a6.y, d0);
        d0 = fmaf(w7.x, a7.x, d0); d0 = fmaf(w7.y, a7.y, d0);
        acc0[r] = fmaf(d0, sc, acc0[r]);

        float d1 = fmaf(w0.x, b0.x, 0.0f); d1 = fmaf(w0.y, b0.y, d1);
        d1 = fmaf(w1.x, b1.x, d1); d1 = fmaf(w1.y, b1.y, d1);
        d1 = fmaf(w2.x, b2.x, d1); d1 = fmaf(w2.y, b2.y, d1);
        d1 = fmaf(w3.x, b3.x, d1); d1 = fmaf(w3.y, b3.y, d1);
        d1 = fmaf(w4.x, b4.x, d1); d1 = fmaf(w4.y, b4.y, d1);
        d1 = fmaf(w5.x, b5.x, d1); d1 = fmaf(w5.y, b5.y, d1);
        d1 = fmaf(w6.x, b6.x, d1); d1 = fmaf(w6.y, b6.y, d1);
        d1 = fmaf(w7.x, b7.x, d1); d1 = fmaf(w7.y, b7.y, d1);
        acc1[r] = fmaf(d1, sc, acc1[r]);
      }
    }
#pragma unroll
    for (int r = 0; r < 4; ++r) {
      if (n0 + r < N) {
        const float v0 = warp_sum(acc0[r]) * s2;
        const float v1 = warp_sum(acc1[r]) * s2;
        if (lane == 0) {
          C0[n0 + r] = f2b(v0);
          C1[n0 + r] = f2b(v1);
        }
      }
    }
    return;
  }

  // Single-row fast path (mask == 1 or mask == 2)
  const __nv_bfloat16* act_ptr = (mask & 1u) ? act0 : act1;
  __nv_bfloat16* C = (mask & 1u) ? C0 : C1;
  const auto* A_vec = reinterpret_cast<const uint4*>(act_ptr);
  float acc[4] = {0, 0, 0, 0};
  for (int k16 = lane; k16 < num_g; k16 += 32) {
    const uint4 a_lo = __ldg(&A_vec[k16 * 2]);
    const uint4 a_hi = __ldg(&A_vec[k16 * 2 + 1]);
    const auto* ab0 = reinterpret_cast<const __nv_bfloat162*>(&a_lo);
    const auto* ab1 = reinterpret_cast<const __nv_bfloat162*>(&a_hi);
    const float2 a0 = __bfloat1622float2(ab0[0]), a1 = __bfloat1622float2(ab0[1]);
    const float2 a2 = __bfloat1622float2(ab0[2]), a3 = __bfloat1622float2(ab0[3]);
    const float2 a4 = __bfloat1622float2(ab1[0]), a5 = __bfloat1622float2(ab1[1]);
    const float2 a6 = __bfloat1622float2(ab1[2]), a7 = __bfloat1622float2(ab1[3]);
#pragma unroll
    for (int r = 0; r < 4; ++r) {
      const int nr = n0 + r;
      if (nr >= N) break;
      const uint2 p = __ldg(reinterpret_cast<const uint2*>(
          Bp + static_cast<size_t>(nr) * half_K + static_cast<size_t>(k16) * 8));
      const float sc = dec_fp8(Bs[static_cast<size_t>(nr) * num_g + k16]);
      acc[r] = fmaf(dot8_e2m1_f32(p.x, a0, a1, a2, a3) + dot8_e2m1_f32(p.y, a4, a5, a6, a7), sc, acc[r]);
    }
  }
#pragma unroll
  for (int r = 0; r < 4; ++r) {
    if (n0 + r < N) {
      const float v = warp_sum(acc[r]) * s2;
      if (lane == 0) C[n0 + r] = f2b(v);
    }
  }
}

// Grouped-by-expert prefill bucketing (< 5 us, handles up to 256 experts).
__global__ void moe_group_prefill_kernel(const uint32_t* __restrict__ expert_ids,
                                         uint32_t* __restrict__ offsets_out,
                                         uint32_t* __restrict__ sorted_idx_out, int total_pairs,
                                         int num_experts) {
  __shared__ uint32_t s_counts[256];
  __shared__ uint32_t s_cursors[256];
  const int tid = threadIdx.x;
  if (tid < 256) s_counts[tid] = 0u;
  __syncthreads();
  for (int idx = tid; idx < total_pairs; idx += blockDim.x) {
    const uint32_t e = expert_ids[idx];
    if (e < static_cast<uint32_t>(num_experts)) atomicAdd(&s_counts[e], 1u);
  }
  __syncthreads();
  if (tid == 0) {
    uint32_t acc = 0u;
    for (int e = 0; e < num_experts; ++e) {
      offsets_out[e] = acc;
      s_cursors[e] = acc;
      acc += s_counts[e];
    }
    offsets_out[num_experts] = acc;
  }
  __syncthreads();
  for (int idx = tid; idx < total_pairs; idx += blockDim.x) {
    const uint32_t e = expert_ids[idx];
    if (e < static_cast<uint32_t>(num_experts)) {
      const uint32_t pos = atomicAdd(&s_cursors[e], 1u);
      sorted_idx_out[pos] = static_cast<uint32_t>(idx);
    }
  }
}

// Grouped prefill Gate+Up+SwiGLU: reads each expert's NVFP4 weights ONCE per 4 routed tokens!
// Grid: (ceil(inter/4), num_experts, 1), Block: (128, 1, 1) (4 warps x 1 row/warp for low regs).
__global__ void moe_gate_up_grouped_nvfp4_kernel(
    const __nv_bfloat16* __restrict__ x, const uint8_t* __restrict__ gate_w_slab,
    const uint8_t* __restrict__ gate_s_slab, const float* __restrict__ gate_s2,
    const uint8_t* __restrict__ up_w_slab, const uint8_t* __restrict__ up_s_slab,
    const float* __restrict__ up_s2, __nv_bfloat16* __restrict__ routed_act_out,
    const uint32_t* __restrict__ offsets, const uint32_t* __restrict__ sorted_idx,
    const int32_t* __restrict__ expert_remap, int N, int K, int top_k) {
  const int raw_eid = blockIdx.y;
  const uint32_t begin = offsets[raw_eid];
  const uint32_t end = offsets[raw_eid + 1];
  if (begin >= end) return;

  const int wid = threadIdx.x >> 5;
  const int lane = threadIdx.x & 31;
  const int r = blockIdx.x * 4 + wid;
  if (r >= N) return;

  const int32_t phys = expert_remap ? expert_remap[raw_eid] : raw_eid;
  if (phys < 0) {
    if (lane == 0) {
      for (uint32_t p = begin; p < end; ++p) {
        routed_act_out[static_cast<size_t>(sorted_idx[p]) * N + r] = f2b(0.0f);
      }
    }
    return;
  }

  const int half_K = K >> 1;
  const int num_g = K >> 4;
  const uint32_t eid = static_cast<uint32_t>(phys);
  const auto* Gw = reinterpret_cast<const uint2*>(
      gate_w_slab + (static_cast<size_t>(eid) * N + r) * half_K);
  const uint8_t* Gs = gate_s_slab + (static_cast<size_t>(eid) * N + r) * num_g;
  const float gs2 = gate_s2[eid];
  const auto* Uw = reinterpret_cast<const uint2*>(
      up_w_slab + (static_cast<size_t>(eid) * N + r) * half_K);
  const uint8_t* Us = up_s_slab + (static_cast<size_t>(eid) * N + r) * num_g;
  const float us2 = up_s2[eid];

  for (uint32_t p0 = begin; p0 < end; p0 += 4u) {
    const int cnt = static_cast<int>(min(4u, end - p0));
    uint32_t idx_arr[4] = {0, 0, 0, 0};
    int row_arr[4] = {0, 0, 0, 0};
    for (int b = 0; b < cnt; ++b) {
      idx_arr[b] = sorted_idx[p0 + b];
      row_arr[b] = static_cast<int>(idx_arr[b]) / top_k;
    }
    float ag[4] = {0, 0, 0, 0};
    float au[4] = {0, 0, 0, 0};

    for (int k16 = lane; k16 < num_g; k16 += 32) {
      const uint2 pg = __ldg(&Gw[k16]);
      const float scg = dec_fp8(Gs[k16]);
      float2 g0, g1, g2, g3, g4, g5, g6, g7;
      unpack8_e2m1_f32(pg.x, g0, g1, g2, g3);
      unpack8_e2m1_f32(pg.y, g4, g5, g6, g7);

      const uint2 pu = __ldg(&Uw[k16]);
      const float scu = dec_fp8(Us[k16]);
      float2 u0, u1, u2, u3, u4, u5, u6, u7;
      unpack8_e2m1_f32(pu.x, u0, u1, u2, u3);
      unpack8_e2m1_f32(pu.y, u4, u5, u6, u7);

#pragma unroll
      for (int b = 0; b < 4; ++b) {
        if (b >= cnt) break;
        const auto* xv = reinterpret_cast<const uint4*>(x + static_cast<size_t>(row_arr[b]) * K);
        const uint4 x0 = __ldg(&xv[k16 * 2]);
        const uint4 x1 = __ldg(&xv[k16 * 2 + 1]);
        const auto* ab0 = reinterpret_cast<const __nv_bfloat162*>(&x0);
        const auto* ab1 = reinterpret_cast<const __nv_bfloat162*>(&x1);
        const float2 a0 = __bfloat1622float2(ab0[0]), a1 = __bfloat1622float2(ab0[1]);
        const float2 a2 = __bfloat1622float2(ab0[2]), a3 = __bfloat1622float2(ab0[3]);
        const float2 a4 = __bfloat1622float2(ab1[0]), a5 = __bfloat1622float2(ab1[1]);
        const float2 a6 = __bfloat1622float2(ab1[2]), a7 = __bfloat1622float2(ab1[3]);

        float dg = fmaf(g0.x, a0.x, 0.0f); dg = fmaf(g0.y, a0.y, dg);
        dg = fmaf(g1.x, a1.x, dg); dg = fmaf(g1.y, a1.y, dg);
        dg = fmaf(g2.x, a2.x, dg); dg = fmaf(g2.y, a2.y, dg);
        dg = fmaf(g3.x, a3.x, dg); dg = fmaf(g3.y, a3.y, dg);
        dg = fmaf(g4.x, a4.x, dg); dg = fmaf(g4.y, a4.y, dg);
        dg = fmaf(g5.x, a5.x, dg); dg = fmaf(g5.y, a5.y, dg);
        dg = fmaf(g6.x, a6.x, dg); dg = fmaf(g6.y, a6.y, dg);
        dg = fmaf(g7.x, a7.x, dg); dg = fmaf(g7.y, a7.y, dg);
        ag[b] = fmaf(dg, scg, ag[b]);

        float du = fmaf(u0.x, a0.x, 0.0f); du = fmaf(u0.y, a0.y, du);
        du = fmaf(u1.x, a1.x, du); du = fmaf(u1.y, a1.y, du);
        du = fmaf(u2.x, a2.x, du); du = fmaf(u2.y, a2.y, du);
        du = fmaf(u3.x, a3.x, du); du = fmaf(u3.y, a3.y, du);
        du = fmaf(u4.x, a4.x, du); du = fmaf(u4.y, a4.y, du);
        du = fmaf(u5.x, a5.x, du); du = fmaf(u5.y, a5.y, du);
        du = fmaf(u6.x, a6.x, du); du = fmaf(u6.y, a6.y, du);
        du = fmaf(u7.x, a7.x, du); du = fmaf(u7.y, a7.y, du);
        au[b] = fmaf(du, scu, au[b]);
      }
    }
#pragma unroll
    for (int b = 0; b < 4; ++b) {
      if (b >= cnt) break;
      const float vg = warp_sum(ag[b]) * gs2;
      const float vu = warp_sum(au[b]) * us2;
      if (lane == 0) {
        routed_act_out[static_cast<size_t>(idx_arr[b]) * N + r] =
            f2b((vg / (1.0f + __expf(-vg))) * vu);
      }
    }
  }
}

// Grouped prefill Down GEMV: reads each expert's NVFP4 weights ONCE per 4 routed tokens!
// Grid: (ceil(hidden/8), num_experts, 1), Block: (128, 1, 1) (4 warps x 2 rows/warp).
__global__ void moe_down_grouped_nvfp4_kernel(
    const __nv_bfloat16* __restrict__ routed_act, const uint8_t* __restrict__ down_w_slab,
    const uint8_t* __restrict__ down_s_slab, const float* __restrict__ down_s2,
    __nv_bfloat16* __restrict__ routed_down_out, const uint32_t* __restrict__ offsets,
    const uint32_t* __restrict__ sorted_idx, const int32_t* __restrict__ expert_remap, int N,
    int K) {
  const int raw_eid = blockIdx.y;
  const uint32_t begin = offsets[raw_eid];
  const uint32_t end = offsets[raw_eid + 1];
  if (begin >= end) return;

  const int wid = threadIdx.x >> 5;
  const int lane = threadIdx.x & 31;
  const int r0 = blockIdx.x * 8 + wid * 2;
  if (r0 >= N) return;
  const int r1 = r0 + 1;
  const bool has_r1 = (r1 < N);

  const int32_t phys = expert_remap ? expert_remap[raw_eid] : raw_eid;
  if (phys < 0) {
    if (lane == 0) {
      for (uint32_t p = begin; p < end; ++p) {
        __nv_bfloat16* C = routed_down_out + static_cast<size_t>(sorted_idx[p]) * N;
        C[r0] = f2b(0.0f);
        if (has_r1) C[r1] = f2b(0.0f);
      }
    }
    return;
  }

  const int half_K = K >> 1;
  const int num_g = K >> 4;
  const uint32_t eid = static_cast<uint32_t>(phys);
  const auto* W0 = reinterpret_cast<const uint2*>(
      down_w_slab + (static_cast<size_t>(eid) * N + r0) * half_K);
  const uint8_t* S0 = down_s_slab + (static_cast<size_t>(eid) * N + r0) * num_g;
  const auto* W1 = has_r1 ? reinterpret_cast<const uint2*>(
                                down_w_slab + (static_cast<size_t>(eid) * N + r1) * half_K)
                          : nullptr;
  const uint8_t* S1 = has_r1 ? (down_s_slab + (static_cast<size_t>(eid) * N + r1) * num_g) : nullptr;
  const float s2 = down_s2[eid];

  for (uint32_t p0 = begin; p0 < end; p0 += 4u) {
    const int cnt = static_cast<int>(min(4u, end - p0));
    uint32_t idx_arr[4] = {0, 0, 0, 0};
    for (int b = 0; b < cnt; ++b) idx_arr[b] = sorted_idx[p0 + b];
    float acc0[4] = {0, 0, 0, 0};
    float acc1[4] = {0, 0, 0, 0};

    for (int k16 = lane; k16 < num_g; k16 += 32) {
      const uint2 wp0 = __ldg(&W0[k16]);
      const float sc0 = dec_fp8(S0[k16]);
      float2 w0, w1, w2, w3, w4, w5, w6, w7;
      unpack8_e2m1_f32(wp0.x, w0, w1, w2, w3);
      unpack8_e2m1_f32(wp0.y, w4, w5, w6, w7);

      float2 v0{}, v1{}, v2{}, v3{}, v4{}, v5{}, v6{}, v7{};
      float sc1 = 0.0f;
      if (has_r1) {
        const uint2 wp1 = __ldg(&W1[k16]);
        sc1 = dec_fp8(S1[k16]);
        unpack8_e2m1_f32(wp1.x, v0, v1, v2, v3);
        unpack8_e2m1_f32(wp1.y, v4, v5, v6, v7);
      }

#pragma unroll
      for (int b = 0; b < 4; ++b) {
        if (b >= cnt) break;
        const auto* av =
            reinterpret_cast<const uint4*>(routed_act + static_cast<size_t>(idx_arr[b]) * K);
        const uint4 x0 = __ldg(&av[k16 * 2]);
        const uint4 x1 = __ldg(&av[k16 * 2 + 1]);
        const auto* ab0 = reinterpret_cast<const __nv_bfloat162*>(&x0);
        const auto* ab1 = reinterpret_cast<const __nv_bfloat162*>(&x1);
        const float2 a0 = __bfloat1622float2(ab0[0]), a1 = __bfloat1622float2(ab0[1]);
        const float2 a2 = __bfloat1622float2(ab0[2]), a3 = __bfloat1622float2(ab0[3]);
        const float2 a4 = __bfloat1622float2(ab1[0]), a5 = __bfloat1622float2(ab1[1]);
        const float2 a6 = __bfloat1622float2(ab1[2]), a7 = __bfloat1622float2(ab1[3]);

        float d0 = fmaf(w0.x, a0.x, 0.0f); d0 = fmaf(w0.y, a0.y, d0);
        d0 = fmaf(w1.x, a1.x, d0); d0 = fmaf(w1.y, a1.y, d0);
        d0 = fmaf(w2.x, a2.x, d0); d0 = fmaf(w2.y, a2.y, d0);
        d0 = fmaf(w3.x, a3.x, d0); d0 = fmaf(w3.y, a3.y, d0);
        d0 = fmaf(w4.x, a4.x, d0); d0 = fmaf(w4.y, a4.y, d0);
        d0 = fmaf(w5.x, a5.x, d0); d0 = fmaf(w5.y, a5.y, d0);
        d0 = fmaf(w6.x, a6.x, d0); d0 = fmaf(w6.y, a6.y, d0);
        d0 = fmaf(w7.x, a7.x, d0); d0 = fmaf(w7.y, a7.y, d0);
        acc0[b] = fmaf(d0, sc0, acc0[b]);

        if (has_r1) {
          float d1 = fmaf(v0.x, a0.x, 0.0f); d1 = fmaf(v0.y, a0.y, d1);
          d1 = fmaf(v1.x, a1.x, d1); d1 = fmaf(v1.y, a1.y, d1);
          d1 = fmaf(v2.x, a2.x, d1); d1 = fmaf(v2.y, a2.y, d1);
          d1 = fmaf(v3.x, a3.x, d1); d1 = fmaf(v3.y, a3.y, d1);
          d1 = fmaf(v4.x, a4.x, d1); d1 = fmaf(v4.y, a4.y, d1);
          d1 = fmaf(v5.x, a5.x, d1); d1 = fmaf(v5.y, a5.y, d1);
          d1 = fmaf(v6.x, a6.x, d1); d1 = fmaf(v6.y, a6.y, d1);
          d1 = fmaf(v7.x, a7.x, d1); d1 = fmaf(v7.y, a7.y, d1);
          acc1[b] = fmaf(d1, sc1, acc1[b]);
        }
      }
    }
#pragma unroll
    for (int b = 0; b < 4; ++b) {
      if (b >= cnt) break;
      const float y0 = warp_sum(acc0[b]) * s2;
      const float y1 = has_r1 ? (warp_sum(acc1[b]) * s2) : 0.0f;
      if (lane == 0) {
        __nv_bfloat16* C = routed_down_out + static_cast<size_t>(idx_arr[b]) * N;
        C[r0] = f2b(y0);
        if (has_r1) C[r1] = f2b(y1);
      }
    }
  }
}

}  // namespace

void launch_zero_rmsnorm_bf16(const void* x, const void* res_in, const void* weight, void* norm_out,
                              void* res_out, int rows, int hidden, float eps, cudaStream_t stream) {
  if (rows <= 0 || hidden <= 0) return;
  zero_rmsnorm_bf16_kernel<<<rows, 256, 0, stream>>>(
      static_cast<const __nv_bfloat16*>(x), static_cast<const __nv_bfloat16*>(res_in),
      static_cast<const __nv_bfloat16*>(weight), static_cast<__nv_bfloat16*>(norm_out),
      static_cast<__nv_bfloat16*>(res_out), hidden, eps);
}

void launch_gdn_conv1d_silu_l2norm_bf16(float* conv_state, const void* qkv_in, const void* conv_w,
                                        void* qkv_out, int seq_len, int num_k_heads, int num_v_heads,
                                        int head_dim, cudaStream_t stream) {
  const int qk_heads = 2 * num_k_heads;
  const int total_heads = qk_heads + num_v_heads;
  gdn_conv1d_silu_l2norm_kernel<<<total_heads, head_dim, 0, stream>>>(
      conv_state, static_cast<const __nv_bfloat16*>(qkv_in),
      static_cast<const __nv_bfloat16*>(conv_w), static_cast<__nv_bfloat16*>(qkv_out), seq_len,
      total_heads * head_dim, qk_heads, head_dim);
}

void launch_gdn_ab_gate_beta_bf16(const void* x_bf16, const void* w_a_bf16, const void* w_b_bf16,
                                  const float* a_log_f32, const float* dt_bias_f32, float* gate_out,
                                  float* beta_out, int rows, int num_v_heads, int hidden,
                                  cudaStream_t stream) {
  const dim3 grid((num_v_heads + 7) / 8, rows, 1);
  gdn_ab_gate_beta_kernel<<<grid, 256, 0, stream>>>(
      static_cast<const __nv_bfloat16*>(x_bf16), static_cast<const __nv_bfloat16*>(w_a_bf16),
      static_cast<const __nv_bfloat16*>(w_b_bf16), a_log_f32, dt_bias_f32, gate_out, beta_out,
      num_v_heads, hidden);
}

void launch_gdn_recurrence_bf16(float* h_state, const void* qkv_smooth, const float* gate_f32,
                                const float* beta_f32, void* y_out, int seq_len, int num_k_heads,
                                int num_v_heads, int head_dim, cudaStream_t stream) {
  const dim3 grid(num_v_heads, (head_dim + 3) / 4, 1);
  gdn_recurrence_regresident_kernel<<<grid, 128, 0, stream>>>(
      h_state, static_cast<const __nv_bfloat16*>(qkv_smooth), gate_f32, beta_f32,
      static_cast<__nv_bfloat16*>(y_out), seq_len, num_k_heads, num_v_heads, head_dim);
}

void launch_gdn_gated_rmsnorm_bf16(const void* y_bf16, const void* z_bf16, const void* norm_w_bf16,
                                   void* out_bf16, int seq_len, int num_v_heads, int head_dim,
                                   float eps, cudaStream_t stream) {
  gdn_gated_rmsnorm_kernel<<<seq_len * num_v_heads, head_dim, 0, stream>>>(
      static_cast<const __nv_bfloat16*>(y_bf16), static_cast<const __nv_bfloat16*>(z_bf16),
      static_cast<const __nv_bfloat16*>(norm_w_bf16), static_cast<__nv_bfloat16*>(out_bf16),
      head_dim, eps);
}

void launch_fullattn_qkv_rope_paged_bf16(
    const void* q_gate_interleaved, const void* k_in, const void* v_in, const void* q_norm_w,
    const void* k_norm_w, void* q_out, void* gate_out, std::byte* kv_pool_base,
    std::size_t page_bytes, std::size_t v_offset_in_page, const std::uint32_t* block_table_dev,
    int tokens_per_page, int rows, int pos_start, const int* pos_dev, int num_q_heads,
    int num_kv_heads, int head_dim, int rotary_dim, float rope_theta, float eps,
    cudaStream_t stream) {
  const dim3 grid(rows, num_q_heads + num_kv_heads, 1);
  fullattn_qkv_rope_paged_kernel<<<grid, head_dim, 0, stream>>>(
      static_cast<const __nv_bfloat16*>(q_gate_interleaved),
      static_cast<const __nv_bfloat16*>(k_in), static_cast<const __nv_bfloat16*>(v_in),
      static_cast<const __nv_bfloat16*>(q_norm_w), static_cast<const __nv_bfloat16*>(k_norm_w),
      static_cast<__nv_bfloat16*>(q_out), static_cast<__nv_bfloat16*>(gate_out), kv_pool_base,
      page_bytes, v_offset_in_page, block_table_dev, tokens_per_page, pos_start, pos_dev,
      num_q_heads, num_kv_heads, head_dim, rotary_dim, rope_theta, eps);
}

void launch_fullattn_paged_gqa_gated_bf16(const void* q_in, const void* gate_in,
                                          const std::byte* kv_pool_base, std::size_t page_bytes,
                                          std::size_t v_offset_in_page,
                                          const std::uint32_t* block_table_dev, int tokens_per_page,
                                          void* attn_out, float* split_scratch, int rows,
                                          int pos_start, const int* pos_dev, int num_q_heads,
                                          int num_kv_heads, int head_dim, cudaStream_t stream) {
  if (rows == 1 && split_scratch != nullptr) {
    const int gqa_ratio = num_q_heads / num_kv_heads;
    float* part_m = split_scratch;
    float* part_l = part_m + static_cast<size_t>(num_q_heads) * kGqaSplits;
    float* part_o = part_l + static_cast<size_t>(num_q_heads) * kGqaSplits;
    const dim3 grid(kGqaSplits, num_kv_heads, 1);
    fullattn_paged_gqa_splitkv_kernel<<<grid, gqa_ratio * 32, 0, stream>>>(
        static_cast<const __nv_bfloat16*>(q_in), kv_pool_base, page_bytes, v_offset_in_page,
        block_table_dev, tokens_per_page, part_m, part_l, part_o, pos_start, pos_dev, num_q_heads,
        num_kv_heads, head_dim);
    gqa_splitkv_merge_gated_kernel<<<num_q_heads, head_dim, 0, stream>>>(
        part_m, part_l, part_o, static_cast<const __nv_bfloat16*>(gate_in),
        static_cast<__nv_bfloat16*>(attn_out), head_dim);
    return;
  }
  const dim3 grid(rows, (num_q_heads + 3) / 4, 1);
  fullattn_paged_gqa_gated_kernel<<<grid, 128, 0, stream>>>(
      static_cast<const __nv_bfloat16*>(q_in), static_cast<const __nv_bfloat16*>(gate_in),
      kv_pool_base, page_bytes, v_offset_in_page, block_table_dev, tokens_per_page,
      static_cast<__nv_bfloat16*>(attn_out), pos_start, pos_dev, num_q_heads, num_kv_heads,
      head_dim);
}

void launch_moe_router_topk_bf16(const void* x_bf16, const void* router_w_bf16,
                                 const void* sh_gate_w_bf16, float* router_logits_buf,
                                 std::uint32_t* expert_ids_out, float* expert_weights_out,
                                 float* sh_scale_out, int rows, int num_experts, int hidden,
                                 int top_k, cudaStream_t stream,
                                 const std::int32_t* expert_remap) {
  const dim3 gemv_grid((num_experts + 7) / 8 + 1, rows, 1);
  moe_router_gemv_bf16_kernel<<<gemv_grid, 256, 0, stream>>>(
      static_cast<const __nv_bfloat16*>(x_bf16), static_cast<const __nv_bfloat16*>(router_w_bf16),
      static_cast<const __nv_bfloat16*>(sh_gate_w_bf16), router_logits_buf, sh_scale_out,
      num_experts, hidden);
  moe_topk_softmax_kernel<<<rows, 256, 0, stream>>>(router_logits_buf, expert_remap, expert_ids_out,
                                                    expert_weights_out, num_experts, top_k);
}

void launch_moe_gate_up_swiglu_shared_nvfp4(
    const void* x_bf16, const std::uint8_t* gate_w_slab, const std::uint8_t* gate_s_slab,
    const float* gate_s2, const std::uint8_t* up_w_slab, const std::uint8_t* up_s_slab,
    const float* up_s2, void* routed_act_out, const std::uint32_t* expert_ids,
    const std::uint8_t* sh_gate_w, const std::uint8_t* sh_gate_s, float sh_gate_s2,
    const std::uint8_t* sh_up_w, const std::uint8_t* sh_up_s, float sh_up_s2, void* sh_act_out,
    int rows, int inter, int hidden, int top_k, cudaStream_t stream,
    const std::int32_t* expert_remap) {
  const int y_slots = (sh_gate_w != nullptr) ? (top_k + 1) : top_k;
  const dim3 grid((inter + 7) / 8, y_slots, rows);
  moe_gate_up_swiglu_shared_nvfp4_kernel<<<grid, 128, 0, stream>>>(
      static_cast<const __nv_bfloat16*>(x_bf16), gate_w_slab, gate_s_slab, gate_s2, up_w_slab,
      up_s_slab, up_s2, static_cast<__nv_bfloat16*>(routed_act_out), expert_ids, expert_remap,
      sh_gate_w, sh_gate_s, sh_gate_s2, sh_up_w, sh_up_s, sh_up_s2,
      static_cast<__nv_bfloat16*>(sh_act_out), inter, hidden, top_k);
}

void launch_moe_down_shared_nvfp4(
    const void* routed_act, const std::uint8_t* down_w_slab, const std::uint8_t* down_s_slab,
    const float* down_s2, void* routed_down_out, const std::uint32_t* expert_ids,
    const void* sh_act, const std::uint8_t* sh_down_w, const std::uint8_t* sh_down_s,
    float sh_down_s2, void* sh_down_out, int rows, int hidden, int inter, int top_k,
    cudaStream_t stream, const std::int32_t* expert_remap) {
  const int y_slots = (sh_down_w != nullptr) ? (top_k + 1) : top_k;
  const dim3 grid((hidden + 15) / 16, y_slots, rows);
  moe_down_shared_nvfp4_kernel<<<grid, 128, 0, stream>>>(
      static_cast<const __nv_bfloat16*>(routed_act), down_w_slab, down_s_slab, down_s2,
      static_cast<__nv_bfloat16*>(routed_down_out), expert_ids, expert_remap,
      static_cast<const __nv_bfloat16*>(sh_act), sh_down_w, sh_down_s, sh_down_s2,
      static_cast<__nv_bfloat16*>(sh_down_out), hidden, inter, top_k);
}

void launch_moe_blend_resid_bf16(const void* resid_in, const void* routed_down,
                                 const float* expert_weights, const void* sh_down,
                                 const float* sh_scale, void* x_out, int rows, int hidden,
                                 int top_k, cudaStream_t stream) {
  const int vec_n = hidden >> 3;
  const dim3 grid((vec_n + 255) / 256, rows, 1);
  moe_blend_resid_kernel<<<grid, 256, 0, stream>>>(
      static_cast<const __nv_bfloat16*>(resid_in), static_cast<const __nv_bfloat16*>(routed_down),
      expert_weights, static_cast<const __nv_bfloat16*>(sh_down), sh_scale,
      static_cast<__nv_bfloat16*>(x_out), hidden, top_k);
}

void launch_embed_backbone_bf16(const std::uint32_t* frames, const void* embed_tokens,
                                const void* cb_embeds, void* out, int rows, int hidden,
                                int frame_width, int cb_vocab, std::uint32_t sem_start,
                                std::uint32_t sem_end, int backbone_cb_count, cudaStream_t stream) {
  embed_backbone_kernel<<<rows, 256, 0, stream>>>(
      frames, static_cast<const __nv_bfloat16*>(embed_tokens),
      static_cast<const __nv_bfloat16*>(cb_embeds), static_cast<__nv_bfloat16*>(out), hidden,
      frame_width, cb_vocab, sem_start, sem_end, backbone_cb_count);
}

void launch_shared_input_bf16(const std::uint32_t* frames, const void* cb_embeds, void* out,
                              int rows, int hidden, int frame_width, int cb_vocab,
                              std::uint32_t sem_start, std::uint32_t sem_end, int first_cb,
                              int end_cb, cudaStream_t stream) {
  shared_input_kernel<<<rows, 256, 0, stream>>>(
      frames, static_cast<const __nv_bfloat16*>(cb_embeds), static_cast<__nv_bfloat16*>(out),
      hidden, frame_width, cb_vocab, sem_start, sem_end, first_cb, end_cb);
}

void launch_eh_prep_bf16(const void* hidden_in, const void* tok_emb, const std::uint32_t* code_ids,
                         const std::uint32_t* is_sem, const void* shared_in, const void* enorm_w,
                         const void* hnorm_w, void* eh_out, int rows, int hidden, int vocab_size,
                         int has_shared, float eps, cudaStream_t stream) {
  const dim3 grid(rows, 2, 1);
  eh_prep_kernel<<<grid, 256, 0, stream>>>(
      static_cast<const __nv_bfloat16*>(hidden_in), static_cast<const __nv_bfloat16*>(tok_emb),
      code_ids, is_sem, static_cast<const __nv_bfloat16*>(shared_in),
      static_cast<const __nv_bfloat16*>(enorm_w), static_cast<const __nv_bfloat16*>(hnorm_w),
      static_cast<__nv_bfloat16*>(eh_out), hidden, vocab_size, has_shared, eps);
}

void launch_tower_qkv_rope_cache_bf16(const void* qkv_in, const void* q_norm_w,
                                      const void* k_norm_w, void* q_out, void* gate_out,
                                      void* k_cache, void* v_cache, int rows, int pos_start,
                                      const int* pos_dev, int nq, int nkv, int head_dim,
                                      int rotary_dim, float rope_base, float eps,
                                      cudaStream_t stream) {
  const dim3 grid(rows, nq + nkv, 1);
  tower_qkv_rope_cache_kernel<<<grid, head_dim, 0, stream>>>(
      static_cast<const __nv_bfloat16*>(qkv_in), static_cast<const __nv_bfloat16*>(q_norm_w),
      static_cast<const __nv_bfloat16*>(k_norm_w), static_cast<__nv_bfloat16*>(q_out),
      static_cast<__nv_bfloat16*>(gate_out), static_cast<__nv_bfloat16*>(k_cache),
      static_cast<__nv_bfloat16*>(v_cache), pos_start, pos_dev, nq, nkv, head_dim, rotary_dim,
      rope_base, eps);
}

void launch_tower_gqa_gated_bf16(const void* q_in, const void* gate_in, const void* k_cache,
                                 const void* v_cache, void* out, float* split_scratch, int rows,
                                 int pos_start, const int* pos_dev, int nq, int nkv, int head_dim,
                                 cudaStream_t stream) {
  if (rows == 1 && split_scratch != nullptr) {
    const int gqa_ratio = nq / nkv;
    float* part_m = split_scratch;
    float* part_l = part_m + static_cast<size_t>(nq) * kGqaSplits;
    float* part_o = part_l + static_cast<size_t>(nq) * kGqaSplits;
    const dim3 grid(kGqaSplits, nkv, 1);
    tower_gqa_splitkv_kernel<<<grid, gqa_ratio * 32, 0, stream>>>(
        static_cast<const __nv_bfloat16*>(q_in), static_cast<const __nv_bfloat16*>(k_cache),
        static_cast<const __nv_bfloat16*>(v_cache), part_m, part_l, part_o, pos_start, pos_dev, nq,
        nkv, head_dim);
    gqa_splitkv_merge_gated_kernel<<<nq, head_dim, 0, stream>>>(
        part_m, part_l, part_o, static_cast<const __nv_bfloat16*>(gate_in),
        static_cast<__nv_bfloat16*>(out), head_dim);
    return;
  }
  const dim3 grid(rows, (nq + 3) / 4, 1);
  tower_gqa_gated_kernel<<<grid, 128, 0, stream>>>(
      static_cast<const __nv_bfloat16*>(q_in), static_cast<const __nv_bfloat16*>(gate_in),
      static_cast<const __nv_bfloat16*>(k_cache), static_cast<const __nv_bfloat16*>(v_cache),
      static_cast<__nv_bfloat16*>(out), pos_start, pos_dev, nq, nkv, head_dim);
}

void launch_tower_sample_topk_topp_bf16(const void* logits_bf16, const float* inv_temp_dev,
                                        const float* top_p_dev, const float* rand_u_dev,
                                        std::uint32_t* next_code_id_dev,
                                        std::uint32_t* out_code_slot_dev, int vocab_size, int top_k,
                                        cudaStream_t stream) {
  tower_sample_topk_topp_bf16_kernel<<<1, 256, 0, stream>>>(
      static_cast<const __nv_bfloat16*>(logits_bf16), inv_temp_dev, top_p_dev, rand_u_dev,
      next_code_id_dev, out_code_slot_dev, vocab_size, top_k);
}

void launch_quant_bf16_to_fp8_rowscale(const void* w_bf16, std::uint8_t* w_fp8_out,
                                       float* row_scales_out, int M, int K, cudaStream_t stream) {
  if (M <= 0 || K <= 0 || (K & 7) != 0) return;
  quant_bf16_to_fp8_rowscale_kernel<<<M, 256, 0, stream>>>(
      static_cast<const __nv_bfloat16*>(w_bf16), w_fp8_out, row_scales_out, K);
}

void launch_fp8_gemv_rows_bf16(void* out_bf16, const void* x_bf16, const std::uint8_t* w_fp8,
                               const float* row_scales, int rows, int M, int K,
                               cudaStream_t stream) {
  if (rows <= 0 || M <= 0 || K <= 0 || (K & 15) != 0) return;
  if (rows == 1) {
    const int blocks = (M + 15) / 16;
    fp8_gemv_bf16_kernel<<<blocks, 256, 0, stream>>>(
        static_cast<__nv_bfloat16*>(out_bf16), static_cast<const __nv_bfloat16*>(x_bf16), w_fp8,
        row_scales, M, K);
    return;
  }
  const int blocks = (M + 7) / 8;
  auto* ob = static_cast<__nv_bfloat16*>(out_bf16);
  const auto* xb = static_cast<const __nv_bfloat16*>(x_bf16);
  int r = 0;
  while (r + 4 <= rows) {
    fp8_gemv_batch_bf16_kernel<4><<<blocks, 256, 0, stream>>>(
        ob + static_cast<size_t>(r) * M, xb + static_cast<size_t>(r) * K, w_fp8, row_scales, M, K);
    r += 4;
  }
  const int rem = rows - r;
  if (rem == 3) {
    fp8_gemv_batch_bf16_kernel<3><<<blocks, 256, 0, stream>>>(
        ob + static_cast<size_t>(r) * M, xb + static_cast<size_t>(r) * K, w_fp8, row_scales, M, K);
  } else if (rem == 2) {
    fp8_gemv_batch_bf16_kernel<2><<<blocks, 256, 0, stream>>>(
        ob + static_cast<size_t>(r) * M, xb + static_cast<size_t>(r) * K, w_fp8, row_scales, M, K);
  } else if (rem == 1) {
    const int b1 = (M + 15) / 16;
    fp8_gemv_bf16_kernel<<<b1, 256, 0, stream>>>(
        ob + static_cast<size_t>(r) * M, xb + static_cast<size_t>(r) * K, w_fp8, row_scales, M, K);
  }
}

void launch_fp8_gemv_swiglu_bf16(void* out_bf16, const void* x_bf16, const std::uint8_t* gate_w_fp8,
                                 const float* gate_scales, const std::uint8_t* up_w_fp8,
                                 const float* up_scales, int M, int K, cudaStream_t stream) {
  if (M <= 0 || K <= 0 || (K & 15) != 0) return;
  const int blocks = (M + 15) / 16;
  fp8_gemv_swiglu_bf16_kernel<<<blocks, 256, 0, stream>>>(
      static_cast<__nv_bfloat16*>(out_bf16), static_cast<const __nv_bfloat16*>(x_bf16), gate_w_fp8,
      gate_scales, up_w_fp8, up_scales, M, K);
}

void launch_dequant_fp8_to_bf16(const std::uint8_t* w_fp8, const float* row_scales,
                                void* w_bf16_out, int M, int K, cudaStream_t stream) {
  if (M <= 0 || K <= 0 || (K & 15) != 0) return;
  const size_t total = static_cast<size_t>(M) * (K >> 4);
  const int blocks = static_cast<int>((total + 255) / 256);
  dequant_fp8_to_bf16_kernel<<<blocks, 256, 0, stream>>>(
      w_fp8, row_scales, static_cast<__nv_bfloat16*>(w_bf16_out), M, K);
}

void launch_dequant_nvfp4_to_bf16(const std::uint8_t* w_packed, const std::uint8_t* w_scales,
                                  float s2, void* w_bf16_out, int M, int K, cudaStream_t stream) {
  if (M <= 0 || K <= 0 || (K & 15) != 0) return;
  const size_t total = static_cast<size_t>(M) * (K >> 4);
  const int blocks = static_cast<int>((total + 255) / 256);
  dequant_nvfp4_to_bf16_kernel<<<blocks, 256, 0, stream>>>(
      w_packed, w_scales, s2, static_cast<__nv_bfloat16*>(w_bf16_out), M, K);
}

bool gemm_bf16_tn(const void* x_bf16, const void* w_bf16, void* out_bf16, int rows, int M, int K,
                  cudaStream_t stream) {
  if (!ensure_d3_cublas()) return false;
  cublasSetStream(g_d3_cublas, stream);
  const float alpha = 1.0f, beta = 0.0f;
  return cublasGemmEx(g_d3_cublas, CUBLAS_OP_T, CUBLAS_OP_N, M, rows, K, &alpha, w_bf16,
                      CUDA_R_16BF, K, x_bf16, CUDA_R_16BF, K, &beta, out_bf16, CUDA_R_16BF, M,
                      CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP) == CUBLAS_STATUS_SUCCESS;
}

void launch_moe_dedup_cfg2(const std::uint32_t* expert_ids_2k, const std::int32_t* expert_remap,
                           Cfg2MoeEntry* entries_out, int top_k, cudaStream_t stream) {
  moe_dedup_cfg2_kernel<<<1, 32, 0, stream>>>(expert_ids_2k, expert_remap, entries_out, top_k);
}

void launch_moe_gate_up_cfg2_nvfp4(
    const void* x_bf16, const std::uint8_t* gate_w_slab, const std::uint8_t* gate_s_slab,
    const float* gate_s2, const std::uint8_t* up_w_slab, const std::uint8_t* up_s_slab,
    const float* up_s2, void* routed_act_out, const Cfg2MoeEntry* entries,
    const std::uint8_t* sh_gate_w, const std::uint8_t* sh_gate_s, float sh_gate_s2,
    const std::uint8_t* sh_up_w, const std::uint8_t* sh_up_s, float sh_up_s2, void* sh_act_out,
    int inter, int hidden, int top_k, cudaStream_t stream) {
  const int y_slots = (sh_gate_w != nullptr) ? (2 * top_k + 1) : (2 * top_k);
  const dim3 grid((inter + 7) / 8, y_slots, 1);
  moe_gate_up_cfg2_nvfp4_kernel<<<grid, 128, 0, stream>>>(
      static_cast<const __nv_bfloat16*>(x_bf16), gate_w_slab, gate_s_slab, gate_s2, up_w_slab,
      up_s_slab, up_s2, static_cast<__nv_bfloat16*>(routed_act_out), entries, sh_gate_w, sh_gate_s,
      sh_gate_s2, sh_up_w, sh_up_s, sh_up_s2, static_cast<__nv_bfloat16*>(sh_act_out), inter,
      hidden, top_k);
}

void launch_moe_down_cfg2_nvfp4(
    const void* routed_act, const std::uint8_t* down_w_slab, const std::uint8_t* down_s_slab,
    const float* down_s2, void* routed_down_out, const Cfg2MoeEntry* entries, const void* sh_act,
    const std::uint8_t* sh_down_w, const std::uint8_t* sh_down_s, float sh_down_s2,
    void* sh_down_out, int hidden, int inter, int top_k, cudaStream_t stream) {
  const int y_slots = (sh_down_w != nullptr) ? (2 * top_k + 1) : (2 * top_k);
  const dim3 grid((hidden + 15) / 16, y_slots, 1);
  moe_down_cfg2_nvfp4_kernel<<<grid, 128, 0, stream>>>(
      static_cast<const __nv_bfloat16*>(routed_act), down_w_slab, down_s_slab, down_s2,
      static_cast<__nv_bfloat16*>(routed_down_out), entries,
      static_cast<const __nv_bfloat16*>(sh_act), sh_down_w, sh_down_s, sh_down_s2,
      static_cast<__nv_bfloat16*>(sh_down_out), hidden, inter, top_k);
}

void launch_moe_group_prefill(const std::uint32_t* expert_ids, std::uint32_t* offsets_out,
                              std::uint32_t* sorted_idx_out, int rows, int top_k, int num_experts,
                              cudaStream_t stream) {
  moe_group_prefill_kernel<<<1, 256, 0, stream>>>(expert_ids, offsets_out, sorted_idx_out,
                                                  rows * top_k, num_experts);
}

void launch_moe_gate_up_grouped_nvfp4(
    const void* x_bf16, const std::uint8_t* gate_w_slab, const std::uint8_t* gate_s_slab,
    const float* gate_s2, const std::uint8_t* up_w_slab, const std::uint8_t* up_s_slab,
    const float* up_s2, void* routed_act_out, const std::uint32_t* offsets,
    const std::uint32_t* sorted_idx, int num_experts, int inter, int hidden, int top_k,
    cudaStream_t stream, const std::int32_t* expert_remap) {
  const dim3 grid((inter + 3) / 4, num_experts, 1);
  moe_gate_up_grouped_nvfp4_kernel<<<grid, 128, 0, stream>>>(
      static_cast<const __nv_bfloat16*>(x_bf16), gate_w_slab, gate_s_slab, gate_s2, up_w_slab,
      up_s_slab, up_s2, static_cast<__nv_bfloat16*>(routed_act_out), offsets, sorted_idx,
      expert_remap, inter, hidden, top_k);
}

void launch_moe_down_grouped_nvfp4(
    const void* routed_act, const std::uint8_t* down_w_slab, const std::uint8_t* down_s_slab,
    const float* down_s2, void* routed_down_out, const std::uint32_t* offsets,
    const std::uint32_t* sorted_idx, int num_experts, int hidden, int inter, cudaStream_t stream,
    const std::int32_t* expert_remap) {
  const dim3 grid((hidden + 7) / 8, num_experts, 1);
  moe_down_grouped_nvfp4_kernel<<<grid, 128, 0, stream>>>(
      static_cast<const __nv_bfloat16*>(routed_act), down_w_slab, down_s_slab, down_s2,
      static_cast<__nv_bfloat16*>(routed_down_out), offsets, sorted_idx, expert_remap, hidden,
      inter);
}

}  // namespace glitter::kernels::drama3
