// SPDX-License-Identifier: Apache-2.0
#include "kernels_sparkqwen.hpp"

#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <mutex>

#include "pdl_launch.cuh"
#include "kernels/atlas_pdl.cuh"

#include "kernels/mxfp8_fused_epilogue.cu"
#include "kernels/qsa_attn_fp8.cu"
#include "kernels/qsa_attn_gqa8.cu"
#include "kernels/qsa_decode_rows.cu"
#include "kernels/qsa_indexer.cu"
#include "kernels/qsa_prefill_fast.cu"
#include "kernels/qsa_score_tc.cu"

namespace glitter::sparkqwen {

// Helper called from `kernels_gdn.cu` so `mxfp8_fused_epilogue.cu` lives in one TU only.
void launch_gdn_gated_rms_sigmoid_mx_impl(const void* gdn_raw_bf16, const void* z_gate_bf16,
                                          const void* norm_w_bf16, std::uint8_t* out_mx_q,
                                          std::uint8_t* out_mx_sf, std::uint32_t num_tokens,
                                          std::uint32_t num_v_heads, std::uint32_t head_dim,
                                          float norm_eps, void* stream) {
  auto s = static_cast<cudaStream_t>(stream);
  const std::uint32_t stride = num_v_heads * head_dim;
  const std::uint32_t inner_pad = ((stride / 32u) + 3u) & ~3u;
  const std::uint32_t total_heads = num_tokens * num_v_heads;
  const std::uint32_t grid = (total_heads + 7u) / 8u;
  gated_rms_norm_prefill_warp_sigmoid_mx<<<grid, 256, 0, s>>>(
      static_cast<const __nv_bfloat16*>(gdn_raw_bf16),
      static_cast<const __nv_bfloat16*>(z_gate_bf16),
      static_cast<const __nv_bfloat16*>(norm_w_bf16), out_mx_q, out_mx_sf, head_dim, norm_eps,
      stride, stride, num_v_heads, num_tokens, inner_pad);
}

namespace {

void ensure_qsa_smem_attrs() {
  static std::once_flag once;
  std::call_once(once, []() {
    cudaFuncSetAttribute(qsa_score_rows_exact_v4, cudaFuncAttributeMaxDynamicSharedMemorySize,
                         65536);
    cudaFuncSetAttribute(qsa_score_rows_dec, cudaFuncAttributeMaxDynamicSharedMemorySize, 65536);
    cudaFuncSetAttribute(qsa_score_rows_tc, cudaFuncAttributeMaxDynamicSharedMemorySize, 65536);
    cudaFuncSetAttribute(qsa_score_rows_tc_fast, cudaFuncAttributeMaxDynamicSharedMemorySize,
                         65536);
  });
}

// Interleaved 3D MRoPE rotate-half store (`mrope_section = [11, 11, 10]`, `pair_idx % 3`:
// 0 -> pos_t, 1 -> pos_h, 2 -> pos_w). Bit-identical to 1D RoPE when pos_t == pos_h == pos_w.
__device__ __forceinline__ void qsa_mrope_store(const float* stage, __nv_bfloat16* out,
                                                std::uint32_t d, std::uint32_t rotary_dim,
                                                std::uint32_t pos_t, std::uint32_t pos_h,
                                                std::uint32_t pos_w, float theta) {
  const std::uint32_t half = rotary_dim >> 1;
  float val = stage[d];
  if (d < rotary_dim) {
    const std::uint32_t pair_idx = (d < half) ? d : (d - half);
    const std::uint32_t sec = pair_idx % 3u;
    const std::uint32_t pos = (sec == 0u) ? pos_t : ((sec == 1u) ? pos_h : pos_w);
    const double exp_d =
        static_cast<double>(2u * pair_idx) / static_cast<double>(rotary_dim);
    const float freq = static_cast<float>(1.0 / pow(static_cast<double>(theta), exp_d));
    const float angle = static_cast<float>(pos) * freq;
    float s = 0.0f, c = 1.0f;
    __sincosf(angle, &s, &c);
    if (d < half) {
      val = stage[d] * c - stage[d + half] * s;
    } else {
      val = stage[d] * c + stage[d - half] * s;
    }
  }
  out[d] = __float2bfloat16_rn(val);
}

// 256-thread block exclusive scan using warp shuffles + 8-warp shared prefix (only 2 syncs).
__device__ __forceinline__ int qsa_block_exclusive_scan_256(int v, int* warp_totals) {
  const int tid = threadIdx.x;
  const int warp = tid >> 5;
  const int lane = tid & 31;
  int x = v;
#pragma unroll
  for (int off = 1; off < 32; off <<= 1) {
    const int up = __shfl_up_sync(0xFFFFFFFFu, x, off);
    if (lane >= off) x += up;
  }
  if (lane == 31) warp_totals[warp] = x;
  __syncthreads();
  if (tid == 0) {
    int acc = 0;
#pragma unroll
    for (int w = 0; w < 8; ++w) {
      const int cur = warp_totals[w];
      warp_totals[w] = acc;
      acc += cur;
    }
  }
  __syncthreads();
  return (x - v) + warp_totals[warp];
}

// Linear-time 4-pass MSD radix block selector for QSA prefill (`[rows, topk]` ascending block IDs).
// Bit-exact with `qsa_topk_rows` (including NaN, -0.0, and lower-index tie-break) while replacing
// O(complete * log^2(topk)) bitonic sorts with 4 warp-aggregated linear histogram passes!
__global__ void __launch_bounds__(256) qsa_topk_rows_radix_kernel(
    const float* __restrict__ scores, int* __restrict__ lists, std::uint32_t first_pos,
    std::uint32_t score_stride, std::uint32_t ratio, std::uint32_t topk) {
  __shared__ unsigned int hist[256];
  __shared__ int warp_totals[8];
  __shared__ unsigned int s_prefix, s_mask;
  __shared__ int s_need;

  const std::uint32_t r = blockIdx.x;
  const int tid = static_cast<int>(threadIdx.x);
  const int lane = tid & 31;
  const int complete = static_cast<int>((first_pos + r + 1u) / ratio);
  const int k_want = static_cast<int>(topk);
  const float* row = scores + static_cast<std::size_t>(r) * score_stride;
  int* out_list = lists + static_cast<std::size_t>(r) * topk;

  if (complete <= k_want) {
    for (int b = tid; b < complete; b += 256) out_list[b] = b;
    return;
  }

  if (tid == 0) {
    s_prefix = 0u;
    s_mask = 0u;
    s_need = k_want;
  }
  __syncthreads();

#pragma unroll
  for (int pass = 0; pass < 4; ++pass) {
    const int shift = 24 - 8 * pass;
    hist[tid] = 0u;
    __syncthreads();

    const unsigned int prefix = s_prefix;
    const unsigned int mask = s_mask;
    for (int b = tid; b < complete; b += 256) {
      const unsigned int k = qsa_rank_key_u32(row[b]);
      if ((k & mask) == prefix) {
        const unsigned int bkt = (k >> shift) & 0xFFu;
        const unsigned int match = __match_any_sync(__activemask(), bkt);
        if ((__ffs(match) - 1) == lane) {
          atomicAdd(&hist[bkt], static_cast<unsigned int>(__popc(match)));
        }
      }
    }
    __syncthreads();

    if (tid == 0) {
      int need = s_need;
      int bucket = 255;
      for (; bucket > 0; --bucket) {
        const int c = static_cast<int>(hist[bucket]);
        if (c >= need) break;
        need -= c;
      }
      s_need = need;
      s_prefix = prefix | (static_cast<unsigned int>(bucket) << shift);
      s_mask = mask | (0xFFu << shift);
    }
    __syncthreads();
  }

  const unsigned int T = s_prefix;
  const int need_eq = s_need;

  const int chunk = (complete + 255) / 256;
  const int lo = min(tid * chunk, complete);
  const int hi = min(lo + chunk, complete);
  int n_gt = 0;
  int n_eq = 0;
  for (int b = lo; b < hi; ++b) {
    const unsigned int k = qsa_rank_key_u32(row[b]);
    if (k > T) {
      ++n_gt;
    } else if (k == T) {
      ++n_eq;
    }
  }
  const int eq_before = qsa_block_exclusive_scan_256(n_eq, warp_totals);
  const int take_eq = min(n_eq, max(0, need_eq - eq_before));
  const int sel_before = qsa_block_exclusive_scan_256(n_gt + take_eq, warp_totals);

  int eq_rank = eq_before;
  int pos = sel_before;
  for (int b = lo; b < hi; ++b) {
    const unsigned int k = qsa_rank_key_u32(row[b]);
    if (k > T || (k == T && eq_rank++ < need_eq)) {
      if (pos < k_want) out_list[pos++] = b;
    }
  }
}

// Host-pos QSA QKV prep (supports both 1D RoPE at `first_rope_pos + t` and 3D interleaved MRoPE).
__global__ void qsa_qkv_prep_kernel(
    const __nv_bfloat16* __restrict__ qg_in, const __nv_bfloat16* __restrict__ k_in,
    const __nv_bfloat16* __restrict__ v_in, const __nv_bfloat16* __restrict__ q_norm_w,
    const __nv_bfloat16* __restrict__ k_norm_w, __nv_bfloat16* __restrict__ q_out,
    __nv_bfloat16* __restrict__ gate_out, __nv_bfloat16* __restrict__ k_cache,
    __nv_bfloat16* __restrict__ v_cache, std::uint32_t first_kv_pos, std::uint32_t first_rope_pos,
    const std::uint32_t* __restrict__ pos_t, const std::uint32_t* __restrict__ pos_h,
    const std::uint32_t* __restrict__ pos_w, std::uint32_t num_q_heads, std::uint32_t num_kv_heads,
    std::uint32_t head_dim, std::uint32_t rotary_dim, float rope_theta, float rms_eps) {
  const std::uint32_t t = blockIdx.x;
  const std::uint32_t hb = blockIdx.y;
  const std::uint32_t d = threadIdx.x;
  const std::uint32_t kv_pos = first_kv_pos + t;
  const bool use_mrope = (pos_t != nullptr && pos_h != nullptr && pos_w != nullptr);
  const std::uint32_t pt = use_mrope ? pos_t[t] : (first_rope_pos + t);
  const std::uint32_t ph = use_mrope ? pos_h[t] : pt;
  const std::uint32_t pw = use_mrope ? pos_w[t] : pt;

  extern __shared__ float smem[];
  float* stage = smem;
  float* red = smem + head_dim;

  if (hb < num_q_heads) {
    const std::uint32_t h = hb;
    const std::size_t qg_base = (static_cast<std::size_t>(t) * num_q_heads + h) * 2u * head_dim;
    const std::size_t out_base = (static_cast<std::size_t>(t) * num_q_heads + h) * head_dim;
    gate_out[out_base + d] = qg_in[qg_base + head_dim + d];
    const float x = __bfloat162float(qg_in[qg_base + d]);
    const float sq = qsa_block_reduce_sum(x * x, red);
    const float rms = rsqrtf(sq / static_cast<float>(head_dim) + rms_eps);
    stage[d] = x * rms * (1.0f + __bfloat162float(q_norm_w[d]));
    __syncthreads();
    if (use_mrope) {
      qsa_mrope_store(stage, q_out + out_base, d, rotary_dim, pt, ph, pw, rope_theta);
    } else {
      qsa_rope_store(stage, q_out + out_base, d, rotary_dim, pt, rope_theta);
    }
  } else {
    const std::uint32_t h = hb - num_q_heads;
    const std::size_t in_base = (static_cast<std::size_t>(t) * num_kv_heads + h) * head_dim;
    const std::size_t cache_base = (static_cast<std::size_t>(kv_pos) * num_kv_heads + h) * head_dim;
    v_cache[cache_base + d] = v_in[in_base + d];
    const float x = __bfloat162float(k_in[in_base + d]);
    const float sq = qsa_block_reduce_sum(x * x, red);
    const float rms = rsqrtf(sq / static_cast<float>(head_dim) + rms_eps);
    stage[d] = x * rms * (1.0f + __bfloat162float(k_norm_w[d]));
    __syncthreads();
    if (use_mrope) {
      qsa_mrope_store(stage, k_cache + cache_base, d, rotary_dim, pt, ph, pw, rope_theta);
    } else {
      qsa_rope_store(stage, k_cache + cache_base, d, rotary_dim, pt, rope_theta);
    }
  }
}

// Device-pos QSA QKV prep (CUDA-graph-safe): reads kv_pos = d_step_pos[0], rope_pos = d_step_pos[1].
__global__ void qsa_qkv_prep_devpos_kernel(
    const __nv_bfloat16* __restrict__ qg_in, const __nv_bfloat16* __restrict__ k_in,
    const __nv_bfloat16* __restrict__ v_in, const __nv_bfloat16* __restrict__ q_norm_w,
    const __nv_bfloat16* __restrict__ k_norm_w, __nv_bfloat16* __restrict__ q_out,
    __nv_bfloat16* __restrict__ gate_out, __nv_bfloat16* __restrict__ k_cache,
    __nv_bfloat16* __restrict__ v_cache, const std::uint32_t* __restrict__ d_step_pos,
    std::uint32_t num_q_heads, std::uint32_t num_kv_heads, std::uint32_t head_dim,
    std::uint32_t rotary_dim, float rope_theta, float rms_eps) {
  atlas_pdl_enter();
  const std::uint32_t t = blockIdx.x;
  const std::uint32_t hb = blockIdx.y;
  const std::uint32_t d = threadIdx.x;
  const std::uint32_t kv_pos = d_step_pos[0] + t;
  const std::uint32_t rope_pos = d_step_pos[1] + t;

  extern __shared__ float smem[];
  float* stage = smem;
  float* red = smem + head_dim;

  if (hb < num_q_heads) {
    const std::uint32_t h = hb;
    const std::size_t qg_base = (static_cast<std::size_t>(t) * num_q_heads + h) * 2u * head_dim;
    const std::size_t out_base = (static_cast<std::size_t>(t) * num_q_heads + h) * head_dim;
    gate_out[out_base + d] = qg_in[qg_base + head_dim + d];
    const float x = __bfloat162float(qg_in[qg_base + d]);
    const float sq = qsa_block_reduce_sum(x * x, red);
    const float rms = rsqrtf(sq / static_cast<float>(head_dim) + rms_eps);
    stage[d] = x * rms * (1.0f + __bfloat162float(q_norm_w[d]));
    __syncthreads();
    qsa_rope_store(stage, q_out + out_base, d, rotary_dim, rope_pos, rope_theta);
  } else {
    const std::uint32_t h = hb - num_q_heads;
    const std::size_t in_base = (static_cast<std::size_t>(t) * num_kv_heads + h) * head_dim;
    const std::size_t cache_base = (static_cast<std::size_t>(kv_pos) * num_kv_heads + h) * head_dim;
    v_cache[cache_base + d] = v_in[in_base + d];
    const float x = __bfloat162float(k_in[in_base + d]);
    const float sq = qsa_block_reduce_sum(x * x, red);
    const float rms = rsqrtf(sq / static_cast<float>(head_dim) + rms_eps);
    stage[d] = x * rms * (1.0f + __bfloat162float(k_norm_w[d]));
    __syncthreads();
    qsa_rope_store(stage, k_cache + cache_base, d, rotary_dim, rope_pos, rope_theta);
  }
}

__global__ void qsa_copy_raw_k_kernel(const __nv_bfloat16* __restrict__ idx_qk,
                                      __nv_bfloat16* __restrict__ raw_k_cache,
                                      std::uint32_t first_pos, std::uint32_t idx_heads,
                                      std::uint32_t idx_hd) {
  const std::uint32_t t = blockIdx.x;
  const std::uint32_t d = threadIdx.x;
  const std::uint32_t qkw = (idx_heads + 1u) * idx_hd;
  raw_k_cache[static_cast<std::size_t>(first_pos + t) * idx_hd + d] =
      idx_qk[static_cast<std::size_t>(t) * qkw + static_cast<std::size_t>(idx_heads) * idx_hd + d];
}

__global__ void qsa_copy_raw_k_devpos_kernel(const __nv_bfloat16* __restrict__ idx_qk,
                                             __nv_bfloat16* __restrict__ raw_k_cache,
                                             const std::uint32_t* __restrict__ d_step_pos,
                                             std::uint32_t idx_heads, std::uint32_t idx_hd) {
  atlas_pdl_enter();
  const std::uint32_t t = blockIdx.x;
  const std::uint32_t d = threadIdx.x;
  const std::uint32_t first_pos = d_step_pos[0];
  const std::uint32_t qkw = (idx_heads + 1u) * idx_hd;
  raw_k_cache[static_cast<std::size_t>(first_pos + t) * idx_hd + d] =
      idx_qk[static_cast<std::size_t>(t) * qkw + static_cast<std::size_t>(idx_heads) * idx_hd + d];
}

// Single-block conditional device-pos block pooler for K==1 CUDA graph decode.
__global__ void qsa_block_pool_devpos_kernel(const __nv_bfloat16* __restrict__ raw_k_cache,
                                             const __nv_bfloat16* __restrict__ k_norm_w,
                                             __nv_bfloat16* __restrict__ block_keys_cache,
                                             const std::uint32_t* __restrict__ d_step_pos,
                                             std::uint32_t ratio, std::uint32_t idx_hd,
                                             std::uint32_t idx_rot, float rope_theta,
                                             float rms_eps) {
  atlas_pdl_enter();
  const std::uint32_t pos = d_step_pos[0];
  if (((pos + 1u) % ratio) != 0u) return;
  const std::uint32_t b = pos / ratio;
  const std::uint32_t d = threadIdx.x;
  const std::uint32_t first_tok = b * ratio;

  extern __shared__ float smem[];
  float* stage = smem;
  float* red = smem + idx_hd;

  float acc = 0.0f;
  for (std::uint32_t i = 0; i < ratio; ++i) {
    acc += __bfloat162float(raw_k_cache[static_cast<std::size_t>(first_tok + i) * idx_hd + d]);
  }
  const float mean_v = __bfloat162float(__float2bfloat16_rn(acc / static_cast<float>(ratio)));
  const float sq = qsa_block_reduce_sum(mean_v * mean_v, red);
  const float rms = rsqrtf(sq / static_cast<float>(idx_hd) + rms_eps);
  stage[d] = mean_v * rms * (1.0f + __bfloat162float(k_norm_w[d]));
  __syncthreads();
  qsa_rope_store(stage, block_keys_cache + static_cast<std::size_t>(b) * idx_hd, d, idx_rot,
                 first_tok, rope_theta);
}

// Tensor-Core GQA-8 dense causal prefill attention for inert QSA rows (`pos < 2051`).
// Uses the same 100%-utilized transposed m16n8k16 `K@Q^T` + `V^T@P^T` schedule as
// `qsa_prefill_attn_gqa8` directly over contiguous KV cache `[0..first_pos + r]` (~8x faster than
// scalar `qsa_dense_causal_attn_kernel`, saving ~150 ms on every prompt's first 2K chunk!).
__global__ void __launch_bounds__(QG8_THREADS, 2) qsa_dense_causal_attn_gqa8_kernel(
    const __nv_bfloat16* __restrict__ Q, const __nv_bfloat16* __restrict__ K,
    const __nv_bfloat16* __restrict__ V, __nv_bfloat16* __restrict__ O, unsigned int first_pos,
    unsigned int num_q_heads, unsigned int num_kv_heads, unsigned int head_dim, float inv_sqrt_d) {
  if (head_dim != QG8_HDIM || num_kv_heads == 0u || num_q_heads != num_kv_heads * 8u) return;

  const unsigned int r = blockIdx.x;
  const unsigned int kvh = blockIdx.y;
  const unsigned int tid = threadIdx.x;
  const unsigned int warp_id = tid >> 5;
  const unsigned int lane = tid & 31u;
  const unsigned int g = lane >> 2;
  const unsigned int t4 = lane & 3u;

  const unsigned int seq_len = first_pos + r + 1u;
  const unsigned int num_kv_blocks = (seq_len + QG8_BC - 1u) / QG8_BC;
  const unsigned int row_elems = num_kv_heads * QG8_HDIM;
  const unsigned int kvh_off = kvh * QG8_HDIM;

  __shared__ __align__(16) __nv_bfloat16 smem_K[QG8_BC][QG8_HDIM_PAD];
  __shared__ __align__(16) __nv_bfloat16 smem_V[QG8_BC][QG8_HDIM_PAD];
  __shared__ float smem_S[QG8_SPLIT_K][QG8_BC][8];
  __shared__ __align__(16) __nv_bfloat16 smem_P[8][QG8_BC + 8];
  __shared__ float smem_m[8];
  __shared__ float smem_l[8];
  __shared__ float smem_exp_old[8];

  const unsigned int k_w_base = warp_id * QG8_K_PER_WARP;
  const __nv_bfloat16* Q_h = Q + ((size_t)r * num_q_heads + (size_t)kvh * 8u) * QG8_HDIM;

  unsigned int qf[QG8_KS_PER_WARP][2];
#pragma unroll
  for (int ks = 0; ks < QG8_KS_PER_WARP; ++ks) {
    const unsigned int kb = k_w_base + (unsigned int)ks * 16u;
    qf[ks][0] = *(const unsigned int*)&Q_h[(size_t)g * QG8_HDIM + kb + t4 * 2u];
    qf[ks][1] = *(const unsigned int*)&Q_h[(size_t)g * QG8_HDIM + kb + t4 * 2u + 8u];
  }

  float acc_o[QG8_PV_MTILES][4];
#pragma unroll
  for (int mt = 0; mt < QG8_PV_MTILES; ++mt) {
    acc_o[mt][0] = 0.0f;
    acc_o[mt][1] = 0.0f;
    acc_o[mt][2] = 0.0f;
    acc_o[mt][3] = 0.0f;
  }
  if (tid < 8u) {
    smem_m[tid] = -1e30f;
    smem_l[tid] = 0.0f;
  }

  constexpr int CHUNKS = QG8_BC * (QG8_HDIM / 8);

  if (num_kv_blocks > 0u) {
#pragma unroll
    for (int idx = (int)tid; idx < CHUNKS; idx += QG8_THREADS) {
      const int row = idx >> 5;
      const int col = (idx & 31) << 3;
      if ((unsigned int)row < seq_len) {
        qg8_cp16_ca(&smem_K[row][col], &K[(size_t)row * row_elems + kvh_off + col]);
      } else {
        *reinterpret_cast<uint4*>(&smem_K[row][col]) = make_uint4(0u, 0u, 0u, 0u);
      }
    }
    asm volatile("cp.async.commit_group;");
    asm volatile("cp.async.wait_group 0;");
  }
  __syncthreads();

  const unsigned int pv_m_base = warp_id * (QG8_PV_MTILES * 16u);

  for (unsigned int kv_block = 0u; kv_block < num_kv_blocks; ++kv_block) {
    const unsigned int kv_start = kv_block * QG8_BC;
    const unsigned int kv_len = min((unsigned int)QG8_BC, seq_len - kv_start);
    const bool has_next = (kv_block + 1u < num_kv_blocks);

    // 1. Issue async V[kv_block] load (overlaps QK^T + softmax).
#pragma unroll
    for (int idx = (int)tid; idx < CHUNKS; idx += QG8_THREADS) {
      const int row = idx >> 5;
      const int col = (idx & 31) << 3;
      if ((unsigned int)row < kv_len) {
        qg8_cp16_ca(&smem_V[row][col], &V[(size_t)(kv_start + row) * row_elems + kvh_off + col]);
      } else {
        *reinterpret_cast<uint4*>(&smem_V[row][col]) = make_uint4(0u, 0u, 0u, 0u);
      }
    }
    asm volatile("cp.async.commit_group;");

    // 2. QK^T: S^T[16, 8] = K[16, 256] @ Q^T[256, 8].
    float acc_s[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    const unsigned short* sK = (const unsigned short*)smem_K;
    const unsigned int mr0 = g;
    const unsigned int mr1 = g + 8u;
#pragma unroll
    for (int ks = 0; ks < QG8_KS_PER_WARP; ++ks) {
      const unsigned int kc0 = k_w_base + (unsigned int)ks * 16u + t4 * 2u;
      const unsigned int kc1 = kc0 + 8u;
      const unsigned int a0 = *(const unsigned int*)&sK[mr0 * QG8_HDIM_PAD + kc0];
      const unsigned int a1 = *(const unsigned int*)&sK[mr1 * QG8_HDIM_PAD + kc0];
      const unsigned int a2 = *(const unsigned int*)&sK[mr0 * QG8_HDIM_PAD + kc1];
      const unsigned int a3 = *(const unsigned int*)&sK[mr1 * QG8_HDIM_PAD + kc1];
      asm volatile(
          "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
          "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
          : "+f"(acc_s[0]), "+f"(acc_s[1]), "+f"(acc_s[2]), "+f"(acc_s[3])
          : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(qf[ks][0]), "r"(qf[ks][1]));
    }

    smem_S[warp_id][mr0][t4 * 2u] = acc_s[0];
    smem_S[warp_id][mr0][t4 * 2u + 1u] = acc_s[1];
    smem_S[warp_id][mr1][t4 * 2u] = acc_s[2];
    smem_S[warp_id][mr1][t4 * 2u + 1u] = acc_s[3];
    __syncthreads();

    // 3. Early K[kv_block + 1] prefetch into now-free smem_K.
    if (has_next) {
      const unsigned int next_start = (kv_block + 1u) * QG8_BC;
      const unsigned int next_len = min((unsigned int)QG8_BC, seq_len - next_start);
#pragma unroll
      for (int idx = (int)tid; idx < CHUNKS; idx += QG8_THREADS) {
        const int row = idx >> 5;
        const int col = (idx & 31) << 3;
        if ((unsigned int)row < next_len) {
          qg8_cp16_ca(&smem_K[row][col],
                      &K[(size_t)(next_start + row) * row_elems + kvh_off + col]);
        } else {
          *reinterpret_cast<uint4*>(&smem_K[row][col]) = make_uint4(0u, 0u, 0u, 0u);
        }
      }
      asm volatile("cp.async.commit_group;");
    }

    // 4. Online softmax.
    {
      const unsigned int h = tid >> 3;
      const unsigned int kl = tid & 7u;
      float s0 = smem_S[0][kl][h] + smem_S[1][kl][h];
      float s1 = smem_S[0][kl + 8u][h] + smem_S[1][kl + 8u][h];
      s0 = (kl < kv_len) ? (s0 * inv_sqrt_d) : -1e30f;
      s1 = (kl + 8u < kv_len) ? (s1 * inv_sqrt_d) : -1e30f;
      float rmax = fmaxf(s0, s1);
      rmax = fmaxf(rmax, __shfl_xor_sync(0xFFFFFFFFu, rmax, 1));
      rmax = fmaxf(rmax, __shfl_xor_sync(0xFFFFFFFFu, rmax, 2));
      rmax = fmaxf(rmax, __shfl_xor_sync(0xFFFFFFFFu, rmax, 4));
      const float m_old = smem_m[h];
      const float m_new = fmaxf(m_old, rmax);
      const float exp_old = __expf(m_old - m_new);
      const float p0 = __expf(s0 - m_new);
      const float p1 = __expf(s1 - m_new);
      smem_P[h][kl] = __float2bfloat16(p0);
      smem_P[h][kl + 8u] = __float2bfloat16(p1);
      float rsum = p0 + p1;
      rsum += __shfl_xor_sync(0xFFFFFFFFu, rsum, 1);
      rsum += __shfl_xor_sync(0xFFFFFFFFu, rsum, 2);
      rsum += __shfl_xor_sync(0xFFFFFFFFu, rsum, 4);
      if (kl == 0u) {
        smem_m[h] = m_new;
        smem_l[h] = smem_l[h] * exp_old + rsum;
        smem_exp_old[h] = exp_old;
      }
    }

    if (has_next) {
      asm volatile("cp.async.wait_group 1;");
    } else {
      asm volatile("cp.async.wait_group 0;");
    }
    __syncthreads();

    const float eo0 = smem_exp_old[t4 * 2u];
    const float eo1 = smem_exp_old[t4 * 2u + 1u];
#pragma unroll
    for (int mt = 0; mt < QG8_PV_MTILES; ++mt) {
      acc_o[mt][0] *= eo0;
      acc_o[mt][1] *= eo1;
      acc_o[mt][2] *= eo0;
      acc_o[mt][3] *= eo1;
    }

    // 5. PV: O^T[256, 8] += V^T[256, 16] @ P^T[16, 8].
    const unsigned short* sV = (const unsigned short*)smem_V;
    const unsigned short* sP = (const unsigned short*)smem_P;
    const unsigned int k0 = t4 * 2u;
    const unsigned int k1 = k0 + 8u;
    const unsigned int b0 = *(const unsigned int*)&sP[g * (QG8_BC + 8u) + k0];
    const unsigned int b1 = *(const unsigned int*)&sP[g * (QG8_BC + 8u) + k1];
#pragma unroll
    for (int mt = 0; mt < QG8_PV_MTILES; ++mt) {
      const unsigned int hd0 = pv_m_base + (unsigned int)mt * 16u + g;
      const unsigned int hd1 = hd0 + 8u;
      const unsigned int a0 = ((unsigned int)sV[(k0 + 1u) * QG8_HDIM_PAD + hd0] << 16) |
                              (unsigned int)sV[k0 * QG8_HDIM_PAD + hd0];
      const unsigned int a1 = ((unsigned int)sV[(k0 + 1u) * QG8_HDIM_PAD + hd1] << 16) |
                              (unsigned int)sV[k0 * QG8_HDIM_PAD + hd1];
      const unsigned int a2 = ((unsigned int)sV[(k1 + 1u) * QG8_HDIM_PAD + hd0] << 16) |
                              (unsigned int)sV[k1 * QG8_HDIM_PAD + hd0];
      const unsigned int a3 = ((unsigned int)sV[(k1 + 1u) * QG8_HDIM_PAD + hd1] << 16) |
                              (unsigned int)sV[k1 * QG8_HDIM_PAD + hd1];
      asm volatile(
          "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
          "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
          : "+f"(acc_o[mt][0]), "+f"(acc_o[mt][1]), "+f"(acc_o[mt][2]), "+f"(acc_o[mt][3])
          : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
    }

    if (has_next) {
      asm volatile("cp.async.wait_group 0;");
    }
    __syncthreads();
  }

  const float il0 = (smem_l[t4 * 2u] > 0.0f) ? (1.0f / smem_l[t4 * 2u]) : 0.0f;
  const float il1 = (smem_l[t4 * 2u + 1u] > 0.0f) ? (1.0f / smem_l[t4 * 2u + 1u]) : 0.0f;
  __nv_bfloat16* O_h = O + ((size_t)r * num_q_heads + (size_t)kvh * 8u) * QG8_HDIM;
#pragma unroll
  for (int mt = 0; mt < QG8_PV_MTILES; ++mt) {
    const unsigned int hd0 = pv_m_base + (unsigned int)mt * 16u + g;
    const unsigned int hd1 = hd0 + 8u;
    O_h[(size_t)(t4 * 2u) * QG8_HDIM + hd0] = __float2bfloat16(acc_o[mt][0] * il0);
    O_h[(size_t)(t4 * 2u + 1u) * QG8_HDIM + hd0] = __float2bfloat16(acc_o[mt][1] * il1);
    O_h[(size_t)(t4 * 2u) * QG8_HDIM + hd1] = __float2bfloat16(acc_o[mt][2] * il0);
    O_h[(size_t)(t4 * 2u + 1u) * QG8_HDIM + hd1] = __float2bfloat16(acc_o[mt][3] * il1);
  }
}

__global__ void qsa_dense_causal_attn_kernel(const __nv_bfloat16* __restrict__ Q,
                                             const __nv_bfloat16* __restrict__ K_cache,
                                             const __nv_bfloat16* __restrict__ V_cache,
                                             __nv_bfloat16* __restrict__ O, std::uint32_t first_pos,
                                             std::uint32_t num_q_heads, std::uint32_t num_kv_heads,
                                             std::uint32_t head_dim, float inv_sqrt_d) {
  const std::uint32_t qh = blockIdx.x;
  const std::uint32_t row = blockIdx.y;
  const std::uint32_t tid = threadIdx.x;
  const std::uint32_t warp = tid >> 5;
  const std::uint32_t lane = tid & 31u;
  if (qh >= num_q_heads || head_dim != 256u) return;

  const std::uint32_t gqa = num_q_heads / num_kv_heads;
  const std::uint32_t kvh = qh / gqa;
  const std::uint32_t visible = first_pos + row + 1u;
  const std::size_t kv_row_stride = static_cast<std::size_t>(num_kv_heads) * 256u;

  const std::uint32_t vec_off = lane * 8u;
  const unsigned int* q32 = reinterpret_cast<const unsigned int*>(
      Q + (static_cast<std::size_t>(row) * num_q_heads + qh) * 256u + vec_off);
  float q_reg[8];
#pragma unroll
  for (int i = 0; i < 4; ++i) {
    const float2 f = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&q32[i]));
    q_reg[2 * i] = f.x;
    q_reg[2 * i + 1] = f.y;
  }

  float m = -1e30f;
  float l = 0.0f;
  float o_reg[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};

  for (std::uint32_t t = warp; t < visible; t += 8u) {
    const std::size_t base = static_cast<std::size_t>(t) * kv_row_stride +
                             static_cast<std::size_t>(kvh) * 256u + vec_off;
    const unsigned int* k32 = reinterpret_cast<const unsigned int*>(K_cache + base);
    const unsigned int* v32 = reinterpret_cast<const unsigned int*>(V_cache + base);
    float dot = 0.0f;
    float v_reg[8];
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      const float2 kf = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&k32[i]));
      dot += q_reg[2 * i] * kf.x + q_reg[2 * i + 1] * kf.y;
      const float2 vf = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&v32[i]));
      v_reg[2 * i] = vf.x;
      v_reg[2 * i + 1] = vf.y;
    }
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
      dot += __shfl_xor_sync(0xFFFFFFFFu, dot, off);
    }
    const float score = dot * inv_sqrt_d;
    const float m_new = fmaxf(m, score);
    const float exp_old = __expf(m - m_new);
    const float p = __expf(score - m_new);
    l = l * exp_old + p;
    m = m_new;
#pragma unroll
    for (int i = 0; i < 8; ++i) {
      o_reg[i] = o_reg[i] * exp_old + p * v_reg[i];
    }
  }

  __shared__ float s_m[8];
  __shared__ float s_l[8];
  __shared__ float s_o[8][256];
  if (lane == 0u) {
    s_m[warp] = m;
    s_l[warp] = l;
  }
#pragma unroll
  for (int i = 0; i < 8; ++i) {
    s_o[warp][vec_off + i] = o_reg[i];
  }
  __syncthreads();

  float m_all = -1e30f;
#pragma unroll
  for (int w = 0; w < 8; ++w) m_all = fmaxf(m_all, s_m[w]);
  float l_all = 0.0f;
  float o_val = 0.0f;
#pragma unroll
  for (int w = 0; w < 8; ++w) {
    if (s_l[w] > 0.0f) {
      const float scale = __expf(s_m[w] - m_all);
      l_all += s_l[w] * scale;
      o_val += s_o[w][tid] * scale;
    }
  }
  const float inv_l = (l_all > 0.0f) ? (1.0f / l_all) : 0.0f;
  O[(static_cast<std::size_t>(row) * num_q_heads + qh) * 256u + tid] =
      __float2bfloat16_rn(o_val * inv_l);
}

// Device-pos dense causal GQA attention (CUDA-graph-safe for inert QSA, pos < 2051).
__global__ void qsa_dense_causal_attn_devpos_kernel(
    const __nv_bfloat16* __restrict__ Q, const __nv_bfloat16* __restrict__ K_cache,
    const __nv_bfloat16* __restrict__ V_cache, __nv_bfloat16* __restrict__ O,
    const std::uint32_t* __restrict__ d_step_pos, std::uint32_t num_q_heads,
    std::uint32_t num_kv_heads, std::uint32_t head_dim, float inv_sqrt_d) {
  const std::uint32_t qh = blockIdx.x;
  const std::uint32_t row = blockIdx.y;
  const std::uint32_t tid = threadIdx.x;
  const std::uint32_t warp = tid >> 5;
  const std::uint32_t lane = tid & 31u;
  if (qh >= num_q_heads || head_dim != 256u) return;

  const std::uint32_t gqa = num_q_heads / num_kv_heads;
  const std::uint32_t kvh = qh / gqa;
  const std::uint32_t visible = d_step_pos[0] + row + 1u;
  const std::size_t kv_row_stride = static_cast<std::size_t>(num_kv_heads) * 256u;

  const std::uint32_t vec_off = lane * 8u;
  const unsigned int* q32 = reinterpret_cast<const unsigned int*>(
      Q + (static_cast<std::size_t>(row) * num_q_heads + qh) * 256u + vec_off);
  float q_reg[8];
#pragma unroll
  for (int i = 0; i < 4; ++i) {
    const float2 f = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&q32[i]));
    q_reg[2 * i] = f.x;
    q_reg[2 * i + 1] = f.y;
  }

  float m = -1e30f;
  float l = 0.0f;
  float o_reg[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};

  for (std::uint32_t t = warp; t < visible; t += 8u) {
    const std::size_t base = static_cast<std::size_t>(t) * kv_row_stride +
                             static_cast<std::size_t>(kvh) * 256u + vec_off;
    const unsigned int* k32 = reinterpret_cast<const unsigned int*>(K_cache + base);
    const unsigned int* v32 = reinterpret_cast<const unsigned int*>(V_cache + base);
    float dot = 0.0f;
    float v_reg[8];
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      const float2 kf = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&k32[i]));
      dot += q_reg[2 * i] * kf.x + q_reg[2 * i + 1] * kf.y;
      const float2 vf = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&v32[i]));
      v_reg[2 * i] = vf.x;
      v_reg[2 * i + 1] = vf.y;
    }
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) dot += __shfl_xor_sync(0xFFFFFFFFu, dot, off);
    const float score = dot * inv_sqrt_d;
    const float m_new = fmaxf(m, score);
    const float exp_old = __expf(m - m_new);
    const float p = __expf(score - m_new);
    l = l * exp_old + p;
    m = m_new;
#pragma unroll
    for (int i = 0; i < 8; ++i) o_reg[i] = o_reg[i] * exp_old + p * v_reg[i];
  }

  __shared__ float s_m[8];
  __shared__ float s_l[8];
  __shared__ float s_o[8][256];
  if (lane == 0u) {
    s_m[warp] = m;
    s_l[warp] = l;
  }
#pragma unroll
  for (int i = 0; i < 8; ++i) s_o[warp][vec_off + i] = o_reg[i];
  __syncthreads();

  float m_all = -1e30f;
#pragma unroll
  for (int w = 0; w < 8; ++w) m_all = fmaxf(m_all, s_m[w]);
  float l_all = 0.0f;
  float o_val = 0.0f;
#pragma unroll
  for (int w = 0; w < 8; ++w) {
    if (s_l[w] > 0.0f) {
      const float scale = __expf(s_m[w] - m_all);
      l_all += s_l[w] * scale;
      o_val += s_o[w][tid] * scale;
    }
  }
  const float inv_l = (l_all > 0.0f) ? (1.0f / l_all) : 0.0f;
  O[(static_cast<std::size_t>(row) * num_q_heads + qh) * 256u + tid] =
      __float2bfloat16_rn(o_val * inv_l);
}

struct QsaPoolBatchArgs {
  static constexpr std::uint32_t kMaxLayers = 16u;
  QsaPoolLayerDesc layers[kMaxLayers];
};

// Single-launch batched QSA block pooler across all QSA layers after verify commit.
__global__ void qsa_block_pool_batch_kernel(QsaPoolBatchArgs args, std::uint32_t first_block,
                                            std::uint32_t ratio, std::uint32_t idx_hd,
                                            std::uint32_t idx_rot, float rope_theta,
                                            float rms_eps) {
  const std::uint32_t b = first_block + blockIdx.x;
  const std::uint32_t l = blockIdx.y;
  const std::uint32_t d = threadIdx.x;
  const std::uint32_t first_tok = b * ratio;
  const auto* raw_k_cache = static_cast<const __nv_bfloat16*>(args.layers[l].raw_k_cache);
  const auto* k_norm_w = static_cast<const __nv_bfloat16*>(args.layers[l].k_norm_w);
  auto* block_keys_cache = static_cast<__nv_bfloat16*>(args.layers[l].block_keys_cache);

  extern __shared__ float smem[];
  float* stage = smem;
  float* red = smem + idx_hd;

  float acc = 0.0f;
  for (std::uint32_t i = 0; i < ratio; ++i) {
    acc += __bfloat162float(raw_k_cache[static_cast<std::size_t>(first_tok + i) * idx_hd + d]);
  }
  const float mean_v = __bfloat162float(__float2bfloat16_rn(acc / static_cast<float>(ratio)));
  const float sq = qsa_block_reduce_sum(mean_v * mean_v, red);
  const float rms = rsqrtf(sq / static_cast<float>(idx_hd) + rms_eps);
  stage[d] = mean_v * rms * (1.0f + __bfloat162float(k_norm_w[d]));
  __syncthreads();
  qsa_rope_store(stage, block_keys_cache + static_cast<std::size_t>(b) * idx_hd, d, idx_rot,
                 first_tok, rope_theta);
}

// Tensor-Core GQA-8 Split-K decode/verify QSA attention (`hd == 256, gqa == 8`):
// Transposes both contractions to 100%-utilized `m16n8k16` Tensor Core MMAs (zero padding!):
//   S^T[16, 8]  = K[16, 256]   @ Q^T[256, 8]
//   O^T[256, 8] = V^T[256, 16] @ P^T[16, 8]
// 2 warps (64 threads), `BC = 16`, double-buffered `cp.async.ca` prefetching `K[next]` over
// `V[curr]` + softmax + `PV`, flat contiguous KV cache (zero page-table indirection), and
// Split-K across `gridDim.z` targeting all 48 GB10 SMs. Combined + sigmoid-gated in one launch.
static constexpr std::uint32_t kQsaSplitKStride = 260u;  // 256 O + m + l + 2 pad (16B aligned)

template <bool SPARSE>
__global__ void __launch_bounds__(QG8_THREADS, 2) qsa_gqa8_splitk_devpos_kernel(
    const __nv_bfloat16* __restrict__ Q, const __nv_bfloat16* __restrict__ K_cache,
    const __nv_bfloat16* __restrict__ V_cache, const int* __restrict__ sel,
    std::uint32_t sel_stride, const std::uint32_t* __restrict__ d_step_pos, int ratio,
    int block_topk, std::uint32_t num_q_heads, std::uint32_t num_kv_heads, float inv_sqrt_d,
    float* __restrict__ partials) {
  atlas_pdl_enter();
  const unsigned int row = blockIdx.x;
  const unsigned int kvh = blockIdx.y;
  const unsigned int sk = blockIdx.z;
  const unsigned int num_splits = gridDim.z;
  const unsigned int tid = threadIdx.x;
  const unsigned int warp_id = tid >> 5;
  const unsigned int lane = tid & 31u;
  const unsigned int g = lane >> 2;
  const unsigned int t4 = lane & 3u;

  const unsigned int pos = d_step_pos[0] + row;
  unsigned int seq_len = pos + 1u;
  const int* my_sel = nullptr;
  if constexpr (SPARSE) {
    const QsaRowGeo geo = qsa_row_geo(pos, ratio, block_topk);
    seq_len = static_cast<unsigned int>(geo.n_sel);
    my_sel = sel + static_cast<std::size_t>(row) * sel_stride;
  }

  const unsigned int total_blks = (seq_len + QG8_BC - 1u) / QG8_BC;
  const unsigned int base_b = total_blks / num_splits;
  const unsigned int rem_b = total_blks % num_splits;
  const unsigned int blk_start = sk * base_b + (sk < rem_b ? sk : rem_b);
  const unsigned int blk_end = blk_start + base_b + (sk < rem_b ? 1u : 0u);

  if (blk_start >= blk_end) {
    if (tid < 8u) {
      const std::size_t qh = static_cast<std::size_t>(kvh) * 8u + tid;
      float* dst = partials +
                   ((static_cast<std::size_t>(row) * num_q_heads + qh) * num_splits + sk) *
                       kQsaSplitKStride;
      dst[256] = -1e30f;
      dst[257] = 0.0f;
    }
    return;
  }

  const unsigned int row_elems = num_kv_heads * QG8_HDIM;
  const unsigned int kvh_off = kvh * QG8_HDIM;

  __shared__ __align__(16) __nv_bfloat16 smem_K[QG8_BC][QG8_HDIM_PAD];
  __shared__ __align__(16) __nv_bfloat16 smem_V[QG8_BC][QG8_HDIM_PAD];
  __shared__ unsigned long long smem_off[2][QG8_BC];
  __shared__ float smem_S[QG8_WARPS][QG8_BC][8];
  __shared__ __align__(16) __nv_bfloat16 smem_P[8][QG8_BC + 8];
  __shared__ float smem_m[8];
  __shared__ float smem_l[8];
  __shared__ float smem_exp_old[8];

  const unsigned int k_w_base = warp_id * QG8_K_PER_WARP;
  const __nv_bfloat16* Q_h =
      Q + (static_cast<std::size_t>(row) * num_q_heads + static_cast<std::size_t>(kvh) * 8u) *
              QG8_HDIM;

  unsigned int qf[QG8_KS_PER_WARP][2];
#pragma unroll
  for (int ks = 0; ks < QG8_KS_PER_WARP; ++ks) {
    const unsigned int kb = k_w_base + static_cast<unsigned int>(ks) * 16u;
    qf[ks][0] = *reinterpret_cast<const unsigned int*>(
        &Q_h[static_cast<std::size_t>(g) * QG8_HDIM + kb + t4 * 2u]);
    qf[ks][1] = *reinterpret_cast<const unsigned int*>(
        &Q_h[static_cast<std::size_t>(g) * QG8_HDIM + kb + t4 * 2u + 8u]);
  }

  float acc_o[QG8_PV_MTILES][4];
#pragma unroll
  for (int mt = 0; mt < QG8_PV_MTILES; ++mt) {
    acc_o[mt][0] = 0.0f;
    acc_o[mt][1] = 0.0f;
    acc_o[mt][2] = 0.0f;
    acc_o[mt][3] = 0.0f;
  }
  if (tid < 8u) {
    smem_m[tid] = -1e30f;
    smem_l[tid] = 0.0f;
  }

  constexpr int CHUNKS = QG8_BC * (QG8_HDIM / 8);

  // Preload first K tile.
  {
    const unsigned int first_start = blk_start * QG8_BC;
    const unsigned int first_len = min(static_cast<unsigned int>(QG8_BC), seq_len - first_start);
    const unsigned int ob0 = blk_start & 1u;
    if (tid < static_cast<unsigned int>(QG8_BC)) {
      if (tid < first_len) {
        const unsigned int tok =
            SPARSE ? static_cast<unsigned int>(my_sel[first_start + tid]) : (first_start + tid);
        smem_off[ob0][tid] = static_cast<unsigned long long>(tok) * row_elems + kvh_off;
      } else {
        smem_off[ob0][tid] = 0ULL;
      }
    }
    __syncthreads();
#pragma unroll
    for (int idx = static_cast<int>(tid); idx < CHUNKS; idx += QG8_THREADS) {
      const int r = idx >> 5;
      const int col = (idx & 31) << 3;
      if (static_cast<unsigned int>(r) < first_len) {
        qg8_cp16_ca(&smem_K[r][col], &K_cache[smem_off[ob0][r] + col]);
      } else {
        *reinterpret_cast<uint4*>(&smem_K[r][col]) = make_uint4(0u, 0u, 0u, 0u);
      }
    }
    asm volatile("cp.async.commit_group;");
    asm volatile("cp.async.wait_group 0;");
  }
  __syncthreads();

  const unsigned int pv_m_base = warp_id * (QG8_PV_MTILES * 16u);

  for (unsigned int kv_block = blk_start; kv_block < blk_end; ++kv_block) {
    const unsigned int kv_start = kv_block * QG8_BC;
    const unsigned int kv_len = min(static_cast<unsigned int>(QG8_BC), seq_len - kv_start);
    const unsigned int ob = kv_block & 1u;
    const bool has_next = (kv_block + 1u < blk_end);

    // 1. Issue async V[kv_block] load (overlaps QK^T + softmax).
#pragma unroll
    for (int idx = static_cast<int>(tid); idx < CHUNKS; idx += QG8_THREADS) {
      const int r = idx >> 5;
      const int col = (idx & 31) << 3;
      if (static_cast<unsigned int>(r) < kv_len) {
        qg8_cp16_ca(&smem_V[r][col], &V_cache[smem_off[ob][r] + col]);
      } else {
        *reinterpret_cast<uint4*>(&smem_V[r][col]) = make_uint4(0u, 0u, 0u, 0u);
      }
    }
    asm volatile("cp.async.commit_group;");

    if (has_next && tid < static_cast<unsigned int>(QG8_BC)) {
      const unsigned int nk = (kv_block + 1u) * QG8_BC + tid;
      if (nk < seq_len) {
        const unsigned int tok = SPARSE ? static_cast<unsigned int>(my_sel[nk]) : nk;
        smem_off[1u - ob][tid] = static_cast<unsigned long long>(tok) * row_elems + kvh_off;
      } else {
        smem_off[1u - ob][tid] = 0ULL;
      }
    }

    // 2. QK^T: S^T[16, 8] = K[16, 256] @ Q^T[256, 8].
    float acc_s[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    const unsigned short* sK = reinterpret_cast<const unsigned short*>(smem_K);
    const unsigned int mr0 = g;
    const unsigned int mr1 = g + 8u;
#pragma unroll
    for (int ks = 0; ks < QG8_KS_PER_WARP; ++ks) {
      const unsigned int kc0 = k_w_base + static_cast<unsigned int>(ks) * 16u + t4 * 2u;
      const unsigned int kc1 = kc0 + 8u;
      const unsigned int a0 = *reinterpret_cast<const unsigned int*>(&sK[mr0 * QG8_HDIM_PAD + kc0]);
      const unsigned int a1 = *reinterpret_cast<const unsigned int*>(&sK[mr1 * QG8_HDIM_PAD + kc0]);
      const unsigned int a2 = *reinterpret_cast<const unsigned int*>(&sK[mr0 * QG8_HDIM_PAD + kc1]);
      const unsigned int a3 = *reinterpret_cast<const unsigned int*>(&sK[mr1 * QG8_HDIM_PAD + kc1]);
      asm volatile(
          "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
          "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
          : "+f"(acc_s[0]), "+f"(acc_s[1]), "+f"(acc_s[2]), "+f"(acc_s[3])
          : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(qf[ks][0]), "r"(qf[ks][1]));
    }

    smem_S[warp_id][mr0][t4 * 2u] = acc_s[0];
    smem_S[warp_id][mr0][t4 * 2u + 1u] = acc_s[1];
    smem_S[warp_id][mr1][t4 * 2u] = acc_s[2];
    smem_S[warp_id][mr1][t4 * 2u + 1u] = acc_s[3];
    __syncthreads();

    // 3. Early K[kv_block + 1] prefetch into now-free smem_K.
    if (has_next) {
      const unsigned int next_start = (kv_block + 1u) * QG8_BC;
      const unsigned int next_len = min(static_cast<unsigned int>(QG8_BC), seq_len - next_start);
#pragma unroll
      for (int idx = static_cast<int>(tid); idx < CHUNKS; idx += QG8_THREADS) {
        const int r = idx >> 5;
        const int col = (idx & 31) << 3;
        if (static_cast<unsigned int>(r) < next_len) {
          qg8_cp16_ca(&smem_K[r][col], &K_cache[smem_off[1u - ob][r] + col]);
        } else {
          *reinterpret_cast<uint4*>(&smem_K[r][col]) = make_uint4(0u, 0u, 0u, 0u);
        }
      }
      asm volatile("cp.async.commit_group;");
    }

    // 4. Online softmax across 8 heads x 8 lanes.
    {
      const unsigned int h = tid >> 3;
      const unsigned int kl = tid & 7u;
      float s0 = smem_S[0][kl][h] + smem_S[1][kl][h];
      float s1 = smem_S[0][kl + 8u][h] + smem_S[1][kl + 8u][h];
      s0 = (kl < kv_len) ? (s0 * inv_sqrt_d) : -1e30f;
      s1 = (kl + 8u < kv_len) ? (s1 * inv_sqrt_d) : -1e30f;
      float rmax = fmaxf(s0, s1);
      rmax = fmaxf(rmax, __shfl_xor_sync(0xFFFFFFFFu, rmax, 1));
      rmax = fmaxf(rmax, __shfl_xor_sync(0xFFFFFFFFu, rmax, 2));
      rmax = fmaxf(rmax, __shfl_xor_sync(0xFFFFFFFFu, rmax, 4));
      const float m_old = smem_m[h];
      const float l_old = smem_l[h];
      const float m_new = fmaxf(m_old, rmax);
      const float exp_old = (l_old > 0.0f) ? __expf(m_old - m_new) : 0.0f;
      const float p0 = (kl < kv_len) ? __expf(s0 - m_new) : 0.0f;
      const float p1 = (kl + 8u < kv_len) ? __expf(s1 - m_new) : 0.0f;
      smem_P[h][kl] = __float2bfloat16(p0);
      smem_P[h][kl + 8u] = __float2bfloat16(p1);
      float rsum = p0 + p1;
      rsum += __shfl_xor_sync(0xFFFFFFFFu, rsum, 1);
      rsum += __shfl_xor_sync(0xFFFFFFFFu, rsum, 2);
      rsum += __shfl_xor_sync(0xFFFFFFFFu, rsum, 4);
      if (kl == 0u) {
        smem_m[h] = m_new;
        smem_l[h] = l_old * exp_old + rsum;
        smem_exp_old[h] = exp_old;
      }
    }

    if (has_next) {
      asm volatile("cp.async.wait_group 1;");
    } else {
      asm volatile("cp.async.wait_group 0;");
    }
    __syncthreads();

    const float eo0 = smem_exp_old[t4 * 2u];
    const float eo1 = smem_exp_old[t4 * 2u + 1u];
#pragma unroll
    for (int mt = 0; mt < QG8_PV_MTILES; ++mt) {
      acc_o[mt][0] *= eo0;
      acc_o[mt][1] *= eo1;
      acc_o[mt][2] *= eo0;
      acc_o[mt][3] *= eo1;
    }

    // 5. PV: O^T[256, 8] += V^T[256, 16] @ P^T[16, 8].
    const unsigned short* sV = reinterpret_cast<const unsigned short*>(smem_V);
    const unsigned short* sP = reinterpret_cast<const unsigned short*>(smem_P);
    const unsigned int k0 = t4 * 2u;
    const unsigned int k1 = k0 + 8u;
    const unsigned int b0 = *reinterpret_cast<const unsigned int*>(&sP[g * (QG8_BC + 8u) + k0]);
    const unsigned int b1 = *reinterpret_cast<const unsigned int*>(&sP[g * (QG8_BC + 8u) + k1]);
#pragma unroll
    for (int mt = 0; mt < QG8_PV_MTILES; ++mt) {
      const unsigned int hd0 = pv_m_base + static_cast<unsigned int>(mt) * 16u + g;
      const unsigned int hd1 = hd0 + 8u;
      const unsigned int a0 = (static_cast<unsigned int>(sV[(k0 + 1u) * QG8_HDIM_PAD + hd0]) << 16) |
                              static_cast<unsigned int>(sV[k0 * QG8_HDIM_PAD + hd0]);
      const unsigned int a1 = (static_cast<unsigned int>(sV[(k0 + 1u) * QG8_HDIM_PAD + hd1]) << 16) |
                              static_cast<unsigned int>(sV[k0 * QG8_HDIM_PAD + hd1]);
      const unsigned int a2 = (static_cast<unsigned int>(sV[(k1 + 1u) * QG8_HDIM_PAD + hd0]) << 16) |
                              static_cast<unsigned int>(sV[k1 * QG8_HDIM_PAD + hd0]);
      const unsigned int a3 = (static_cast<unsigned int>(sV[(k1 + 1u) * QG8_HDIM_PAD + hd1]) << 16) |
                              static_cast<unsigned int>(sV[k1 * QG8_HDIM_PAD + hd1]);
      asm volatile(
          "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
          "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
          : "+f"(acc_o[mt][0]), "+f"(acc_o[mt][1]), "+f"(acc_o[mt][2]), "+f"(acc_o[mt][3])
          : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
    }

    if (has_next) {
      asm volatile("cp.async.wait_group 0;");
    }
    __syncthreads();
  }

  // Write unnormalized partial O, m, l to `partials` for `qsa_gqa8_splitk_combine_gate_kernel`.
  if (tid < 8u) {
    const std::size_t qh = static_cast<std::size_t>(kvh) * 8u + tid;
    float* dst = partials +
                 ((static_cast<std::size_t>(row) * num_q_heads + qh) * num_splits + sk) *
                     kQsaSplitKStride;
    dst[256] = smem_m[tid];
    dst[257] = smem_l[tid];
  }
  const std::size_t qh0 = static_cast<std::size_t>(kvh) * 8u + t4 * 2u;
  const std::size_t qh1 = qh0 + 1u;
  float* dst0 = partials +
                ((static_cast<std::size_t>(row) * num_q_heads + qh0) * num_splits + sk) *
                    kQsaSplitKStride;
  float* dst1 = partials +
                ((static_cast<std::size_t>(row) * num_q_heads + qh1) * num_splits + sk) *
                    kQsaSplitKStride;
#pragma unroll
  for (int mt = 0; mt < QG8_PV_MTILES; ++mt) {
    const unsigned int hd0 = pv_m_base + static_cast<unsigned int>(mt) * 16u + g;
    const unsigned int hd1 = hd0 + 8u;
    dst0[hd0] = acc_o[mt][0];
    dst1[hd0] = acc_o[mt][1];
    dst0[hd1] = acc_o[mt][2];
    dst1[hd1] = acc_o[mt][3];
  }
}

// Combine split-K partials + fuse `O * sigmoid(gate)` in one launch!
// Grid: (num_q_heads, K, 1), Block: (256, 1, 1).
__global__ void __launch_bounds__(256, 4) qsa_gqa8_splitk_combine_gate_kernel(
    const float* __restrict__ partials, const __nv_bfloat16* __restrict__ gate,
    __nv_bfloat16* __restrict__ O, std::uint32_t num_q_heads, std::uint32_t num_splits) {
  atlas_pdl_enter();
  const std::uint32_t qh = blockIdx.x;
  const std::uint32_t row = blockIdx.y;
  const std::uint32_t d = threadIdx.x;

  const float* base =
      partials + (static_cast<std::size_t>(row) * num_q_heads + qh) * num_splits * kQsaSplitKStride;
  float m_all = -1e30f;
  for (std::uint32_t s = 0; s < num_splits; ++s) {
    const float ls = base[static_cast<std::size_t>(s) * kQsaSplitKStride + 257u];
    if (ls > 0.0f) {
      m_all = fmaxf(m_all, base[static_cast<std::size_t>(s) * kQsaSplitKStride + 256u]);
    }
  }
  float l_all = 0.0f;
  float o_val = 0.0f;
  for (std::uint32_t s = 0; s < num_splits; ++s) {
    const float ls = base[static_cast<std::size_t>(s) * kQsaSplitKStride + 257u];
    if (ls > 0.0f) {
      const float ms = base[static_cast<std::size_t>(s) * kQsaSplitKStride + 256u];
      const float sc = __expf(ms - m_all);
      l_all += ls * sc;
      o_val += base[static_cast<std::size_t>(s) * kQsaSplitKStride + d] * sc;
    }
  }
  const float inv_l = (l_all > 0.0f) ? (1.0f / l_all) : 0.0f;
  const std::size_t out_off = (static_cast<std::size_t>(row) * num_q_heads + qh) * 256u + d;
  const float gv = __bfloat162float(gate[out_off]);
  const float gated = (o_val * inv_l) / (1.0f + expf(-gv));
  O[out_off] = __float2bfloat16_rn(gated);
}

// Device-pos active QSA kernels (CUDA-graph-safe for pos >= 2051 up to max_ctx!).
__global__ void qsa_qprep_rows_devpos_kernel(const __nv_bfloat16* __restrict__ qk,
                                             const __nv_bfloat16* __restrict__ q_norm_w,
                                             float* __restrict__ q_out,
                                             const std::uint32_t* __restrict__ d_step_pos,
                                             std::uint32_t qkw, std::uint32_t n_heads,
                                             std::uint32_t hd, std::uint32_t rot, float theta,
                                             float eps) {
  atlas_pdl_enter();
  const std::uint32_t r = blockIdx.x;
  const std::uint32_t h = blockIdx.y;
  const std::uint32_t d = threadIdx.x;
  const std::uint32_t pos = d_step_pos[0] + r;

  extern __shared__ float smem[];
  float* stage = smem;
  float* red = smem + hd;
  const __nv_bfloat16* src = qk + static_cast<std::size_t>(r) * qkw + static_cast<std::size_t>(h) * hd;
  const float x = __bfloat162float(src[d]);
  const float sq = qsa_block_reduce_sum(x * x, red);
  const float rms = rsqrtf(sq / static_cast<float>(hd) + eps);
  stage[d] = x * rms * (1.0f + __bfloat162float(q_norm_w[d]));
  __syncthreads();

  float val = stage[d];
  const std::uint32_t half = rot >> 1;
  if (d < rot) {
    const std::uint32_t pair_idx = (d < half) ? d : (d - half);
    const double exp_d = static_cast<double>(2u * pair_idx) / static_cast<double>(rot);
    const float freq = static_cast<float>(1.0 / pow(static_cast<double>(theta), exp_d));
    const float angle = static_cast<float>(pos) * freq;
    const float c = cosf(angle);
    const float s = sinf(angle);
    val = (d < half) ? (stage[d] * c - stage[d + half] * s) : (stage[d] * c + stage[d - half] * s);
  }
  q_out[(static_cast<std::size_t>(r) * n_heads + h) * hd + d] = val;
}

__global__ void __launch_bounds__(QSA_SD_THREADS) qsa_score_rows_dec_devpos_kernel(
    const float* __restrict__ q, const __nv_bfloat16* __restrict__ block_keys,
    float* __restrict__ scores, const std::uint32_t* __restrict__ d_step_pos,
    std::uint32_t score_stride, std::uint32_t ratio, std::uint32_t n_heads, std::uint32_t hd,
    std::uint32_t rows) {
  atlas_pdl_enter();
  const std::uint32_t first_pos = d_step_pos[0];
  const std::uint32_t n_blocks_max = (first_pos + rows) / ratio;
  const std::uint32_t b0 = blockIdx.x * QSA_SD_THREADS;
  if (b0 >= n_blocks_max) return;

  extern __shared__ float4 qsd_smem[];
  const float* qs = reinterpret_cast<const float*>(qsd_smem);
  {
    float* w = reinterpret_cast<float*>(qsd_smem);
    const std::uint32_t qn = rows * n_heads * hd;
    for (std::uint32_t i = threadIdx.x; i < qn; i += blockDim.x) w[i] = q[i];
  }
  __syncthreads();

  const std::uint32_t b = b0 + threadIdx.x;
  if (b >= n_blocks_max) return;
  const __nv_bfloat16* krow = block_keys + static_cast<std::size_t>(b) * hd;
  const std::uint32_t groups = hd >> 5;

  float dot[QSA_SD_MAXR][QSA_SD_MAXH];
#pragma unroll
  for (int r = 0; r < QSA_SD_MAXR; ++r) {
#pragma unroll
    for (int h = 0; h < QSA_SD_MAXH; ++h) dot[r][h] = 0.0f;
  }
  for (std::uint32_t g = 0; g < groups; ++g) {
    float kg[32];
    const uint4* k4 = reinterpret_cast<const uint4*>(krow + g * 32u);
#pragma unroll
    for (int v = 0; v < 4; ++v) {
      const uint4 u = k4[v];
      const unsigned int w[4] = {u.x, u.y, u.z, u.w};
#pragma unroll
      for (int j = 0; j < 4; ++j) {
        kg[v * 8 + 2 * j] = __uint_as_float(w[j] << 16);
        kg[v * 8 + 2 * j + 1] = __uint_as_float(w[j] & 0xFFFF0000u);
      }
    }
#pragma unroll
    for (int r = 0; r < QSA_SD_MAXR; ++r) {
      if (static_cast<std::uint32_t>(r) >= rows) break;
#pragma unroll
      for (int h = 0; h < QSA_SD_MAXH; ++h) {
        if (static_cast<std::uint32_t>(h) >= n_heads) break;
        const float4* q4 =
            reinterpret_cast<const float4*>(qs + ((static_cast<std::size_t>(r) * n_heads + h) * hd +
                                                  g * 32u));
        float qg[32];
#pragma unroll
        for (int v = 0; v < 8; ++v) {
          const float4 x = q4[v];
          qg[4 * v] = x.x;
          qg[4 * v + 1] = x.y;
          qg[4 * v + 2] = x.z;
          qg[4 * v + 3] = x.w;
        }
        float t[8];
#pragma unroll
        for (int i = 0; i < 8; ++i) {
          t[i] = __fadd_rn(__fadd_rn(__fmul_rn(qg[i], kg[i]), __fmul_rn(qg[i + 16], kg[i + 16])),
                           __fadd_rn(__fmul_rn(qg[i + 8], kg[i + 8]),
                                     __fmul_rn(qg[i + 24], kg[i + 24])));
        }
#pragma unroll
        for (int i = 0; i < 4; ++i) t[i] = __fadd_rn(t[i], t[i + 4]);
#pragma unroll
        for (int i = 0; i < 2; ++i) t[i] = __fadd_rn(t[i], t[i + 2]);
        dot[r][h] = __fadd_rn(dot[r][h], __fadd_rn(t[0], t[1]));
      }
    }
  }
#pragma unroll
  for (int r = 0; r < QSA_SD_MAXR; ++r) {
    if (static_cast<std::uint32_t>(r) >= rows) break;
    const std::uint32_t complete = (first_pos + r + 1u) / ratio;
    float acc = 0.0f;
#pragma unroll
    for (int h = 0; h < QSA_SD_MAXH; ++h) {
      if (static_cast<std::uint32_t>(h) >= n_heads) break;
      acc = __fadd_rn(acc, fmaxf(dot[r][h], 0.0f));
    }
    scores[static_cast<std::size_t>(r) * score_stride + b] =
        (b >= complete) ? -1e30f : (acc * rsqrtf(static_cast<float>(hd)));
  }
}

__global__ void __launch_bounds__(QSA_RADIX_THREADS) qsa_select_topk_radix_rows_devpos_kernel(
    const float* __restrict__ scores, int* __restrict__ sel, std::uint32_t score_stride,
    std::uint32_t sel_stride, const std::uint32_t* __restrict__ d_step_pos, int block_topk,
    int ratio) {
  atlas_pdl_enter();
  const std::uint32_t r = blockIdx.x;
  const QsaRowGeo g = qsa_row_geo(d_step_pos[0] + r, ratio, block_topk);
  qsa_radix_select(scores + static_cast<std::size_t>(r) * score_stride,
                   sel + static_cast<std::size_t>(r) * sel_stride, g.complete, block_topk, ratio,
                   g.tail_start, g.visible);
}

__global__ void qsa_sparse_decode_attn_devpos_kernel(
    const __nv_bfloat16* __restrict__ Q, const __nv_bfloat16* __restrict__ K_cache,
    const __nv_bfloat16* __restrict__ V_cache, __nv_bfloat16* __restrict__ O,
    const int* __restrict__ block_table, const int* __restrict__ sel, std::uint32_t sel_stride,
    const std::uint32_t* __restrict__ d_step_pos, int ratio, int block_topk,
    std::uint32_t num_q_heads, std::uint32_t num_kv_heads, std::uint32_t head_dim,
    std::uint32_t block_size, float inv_sqrt_d, std::uint32_t q_stride) {
  const std::uint32_t q_head = blockIdx.x;
  const std::uint32_t row = blockIdx.y;
  const std::uint32_t tid = threadIdx.x;
  const std::uint32_t warp = tid >> 5;
  const std::uint32_t lane = tid & 31u;
  if (q_head >= num_q_heads || head_dim != 256u) return;

  const QsaRowGeo g = qsa_row_geo(d_step_pos[0] + row, ratio, block_topk);
  const std::uint32_t seq_len = static_cast<std::uint32_t>(g.n_sel);
  if (seq_len > QSD_MAX_SEL) __trap();

  __shared__ int s_sel[QSD_MAX_SEL];
  const int* my_sel = sel + static_cast<std::size_t>(row) * sel_stride;
  for (std::uint32_t i = tid; i < seq_len; i += blockDim.x) s_sel[i] = my_sel[i];
  __syncthreads();

  const std::uint32_t gqa = num_q_heads / num_kv_heads;
  const std::uint32_t kvh = q_head / gqa;
  const std::uint32_t vec_off = lane * 8u;
  const std::uint64_t page_stride =
      static_cast<std::uint64_t>(block_size) * num_kv_heads * 256u;
  const std::uint64_t head_stride_kv = static_cast<std::uint64_t>(num_kv_heads) * 256u;

  const unsigned int* q32 = reinterpret_cast<const unsigned int*>(
      Q + static_cast<std::size_t>(row) * q_stride + static_cast<std::size_t>(q_head) * 256u +
      vec_off);
  float q_reg[8];
#pragma unroll
  for (int i = 0; i < 4; ++i) {
    const float2 f = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&q32[i]));
    q_reg[2 * i] = f.x;
    q_reg[2 * i + 1] = f.y;
  }

  float m = -1e30f;
  float l = 0.0f;
  float o_reg[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};

  for (std::uint32_t vi = warp; vi < seq_len; vi += 8u) {
    const std::uint32_t tok = static_cast<std::uint32_t>(s_sel[vi]);
    const __nv_bfloat16* kp =
        qsd_tok(K_cache, block_table, tok, block_size, page_stride, head_stride_kv, kvh, 256u) +
        vec_off;
    const __nv_bfloat16* vp =
        qsd_tok(V_cache, block_table, tok, block_size, page_stride, head_stride_kv, kvh, 256u) +
        vec_off;
    const unsigned int* k32 = reinterpret_cast<const unsigned int*>(kp);
    const unsigned int* v32 = reinterpret_cast<const unsigned int*>(vp);
    float dot = 0.0f;
    float v_reg[8];
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      const float2 kf = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&k32[i]));
      dot += q_reg[2 * i] * kf.x + q_reg[2 * i + 1] * kf.y;
      const float2 vf = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&v32[i]));
      v_reg[2 * i] = vf.x;
      v_reg[2 * i + 1] = vf.y;
    }
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) dot += __shfl_xor_sync(0xFFFFFFFFu, dot, off);
    const float score = dot * inv_sqrt_d;
    const float m_new = fmaxf(m, score);
    const float exp_old = __expf(m - m_new);
    const float p = __expf(score - m_new);
    l = l * exp_old + p;
    m = m_new;
#pragma unroll
    for (int i = 0; i < 8; ++i) o_reg[i] = o_reg[i] * exp_old + p * v_reg[i];
  }

  __shared__ float s_m[8];
  __shared__ float s_l[8];
  __shared__ float s_o[8][256];
  if (lane == 0u) {
    s_m[warp] = m;
    s_l[warp] = l;
  }
#pragma unroll
  for (int i = 0; i < 8; ++i) s_o[warp][vec_off + i] = o_reg[i];
  __syncthreads();

  float m_all = -1e30f;
#pragma unroll
  for (int w = 0; w < 8; ++w) m_all = fmaxf(m_all, s_m[w]);
  float l_all = 0.0f;
  float o_val = 0.0f;
#pragma unroll
  for (int w = 0; w < 8; ++w) {
    if (s_l[w] > 0.0f) {
      const float scale = __expf(s_m[w] - m_all);
      l_all += s_l[w] * scale;
      o_val += s_o[w][tid] * scale;
    }
  }
  const float inv_l = (l_all > 0.0f) ? (1.0f / l_all) : 0.0f;
  O[(static_cast<std::size_t>(row) * num_q_heads + q_head) * 256u + tid] =
      __float2bfloat16_rn(o_val * inv_l);
}

__global__ void __launch_bounds__(256)
    qsa_sigmoid_gate_inplace_vec8(const __nv_bfloat16* __restrict__ gate,
                                  __nv_bfloat16* __restrict__ inout, std::uint32_t M,
                                  std::uint32_t dim) {
  const std::uint64_t t = static_cast<std::uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  const std::uint32_t per_row = dim / 8u;
  if (t >= static_cast<std::uint64_t>(M) * per_row) return;
  const std::uint32_t r = static_cast<std::uint32_t>(t / per_row);
  const std::uint32_t c8 = static_cast<std::uint32_t>(t % per_row);
  const std::size_t off = static_cast<std::size_t>(r) * dim + static_cast<std::size_t>(c8) * 8u;

  const uint4 xr = *reinterpret_cast<const uint4*>(inout + off);
  const uint4 gr = *reinterpret_cast<const uint4*>(gate + off);
  const __nv_bfloat162* xh = reinterpret_cast<const __nv_bfloat162*>(&xr);
  const __nv_bfloat162* gh = reinterpret_cast<const __nv_bfloat162*>(&gr);
  uint4 out_r;
  __nv_bfloat162* oh = reinterpret_cast<__nv_bfloat162*>(&out_r);
#pragma unroll
  for (int j = 0; j < 4; ++j) {
    const float2 xf = __bfloat1622float2(xh[j]);
    const float2 gf = __bfloat1622float2(gh[j]);
    oh[j] = __floats2bfloat162_rn(xf.x / (1.0f + expf(-gf.x)), xf.y / (1.0f + expf(-gf.y)));
  }
  *reinterpret_cast<uint4*>(inout + off) = out_r;
}

__global__ void qsa_sigmoid_gate_gather_inplace_vec8(const __nv_bfloat16* __restrict__ gate,
                                                     const std::uint32_t* __restrict__ query_rows,
                                                     __nv_bfloat16* __restrict__ inout,
                                                     std::uint32_t M, std::uint32_t dim) {
  const std::uint64_t t = static_cast<std::uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  const std::uint32_t per_row = dim / 8u;
  if (t >= static_cast<std::uint64_t>(M) * per_row) return;
  const std::uint32_t r = static_cast<std::uint32_t>(t / per_row);
  const std::uint32_t c8 = static_cast<std::uint32_t>(t % per_row);
  const std::uint32_t src_r = query_rows[r];
  const std::size_t out_off = static_cast<std::size_t>(r) * dim + static_cast<std::size_t>(c8) * 8u;
  const std::size_t gate_off =
      static_cast<std::size_t>(src_r) * dim + static_cast<std::size_t>(c8) * 8u;

  const uint4 xr = *reinterpret_cast<const uint4*>(inout + out_off);
  const uint4 gr = *reinterpret_cast<const uint4*>(gate + gate_off);
  const __nv_bfloat162* xh = reinterpret_cast<const __nv_bfloat162*>(&xr);
  const __nv_bfloat162* gh = reinterpret_cast<const __nv_bfloat162*>(&gr);
  uint4 out_r;
  __nv_bfloat162* oh = reinterpret_cast<__nv_bfloat162*>(&out_r);
#pragma unroll
  for (int j = 0; j < 4; ++j) {
    const float2 xf = __bfloat1622float2(xh[j]);
    const float2 gf = __bfloat1622float2(gh[j]);
    oh[j] = __floats2bfloat162_rn(xf.x / (1.0f + expf(-gf.x)), xf.y / (1.0f + expf(-gf.y)));
  }
  *reinterpret_cast<uint4*>(inout + out_off) = out_r;
}

// Branch-isolated Tensor-Core GQA-8 dense causal attention for packed `/v1/systemone` branches.
// Query row `r` (either `blockIdx.x` or `d_query_rows[blockIdx.x]`) attends ONLY to shared prefix
// `[0..prefix_len)` and its own branch `[prefix_len + off_b .. prefix_len + off_b + local_t]`.
__global__ void __launch_bounds__(QG8_THREADS, 2) qsa_dense_causal_attn_gqa8_branch_kernel(
    const __nv_bfloat16* __restrict__ Q, const __nv_bfloat16* __restrict__ K,
    const __nv_bfloat16* __restrict__ V, __nv_bfloat16* __restrict__ O, unsigned int prefix_len,
    const unsigned int* __restrict__ d_row_branch_off,
    const unsigned int* __restrict__ d_row_local_t, const unsigned int* __restrict__ d_query_rows,
    unsigned int num_q_heads, unsigned int num_kv_heads, unsigned int head_dim, float inv_sqrt_d) {
  if (head_dim != QG8_HDIM || num_kv_heads == 0u || num_q_heads != num_kv_heads * 8u) return;

  const unsigned int out_r = blockIdx.x;
  const unsigned int r = (d_query_rows != nullptr) ? d_query_rows[out_r] : out_r;
  const unsigned int kvh = blockIdx.y;
  const unsigned int tid = threadIdx.x;
  const unsigned int warp_id = tid >> 5;
  const unsigned int lane = tid & 31u;
  const unsigned int g = lane >> 2;
  const unsigned int t4 = lane & 3u;

  const unsigned int off_b = d_row_branch_off[r];
  const unsigned int local_t = d_row_local_t[r];
  const unsigned int seq_len = prefix_len + local_t + 1u;
  const unsigned int num_kv_blocks = (seq_len + QG8_BC - 1u) / QG8_BC;
  const unsigned int row_elems = num_kv_heads * QG8_HDIM;
  const unsigned int kvh_off = kvh * QG8_HDIM;

  auto phys_kv = [&](unsigned int j) -> unsigned int {
    return (j < prefix_len) ? j : (prefix_len + off_b + (j - prefix_len));
  };

  __shared__ __align__(16) __nv_bfloat16 smem_K[QG8_BC][QG8_HDIM_PAD];
  __shared__ __align__(16) __nv_bfloat16 smem_V[QG8_BC][QG8_HDIM_PAD];
  __shared__ float smem_S[QG8_SPLIT_K][QG8_BC][8];
  __shared__ __align__(16) __nv_bfloat16 smem_P[8][QG8_BC + 8];
  __shared__ float smem_m[8];
  __shared__ float smem_l[8];
  __shared__ float smem_exp_old[8];

  const unsigned int k_w_base = warp_id * QG8_K_PER_WARP;
  const __nv_bfloat16* Q_h = Q + ((size_t)r * num_q_heads + (size_t)kvh * 8u) * QG8_HDIM;

  unsigned int qf[QG8_KS_PER_WARP][2];
#pragma unroll
  for (int ks = 0; ks < QG8_KS_PER_WARP; ++ks) {
    const unsigned int kb = k_w_base + (unsigned int)ks * 16u;
    qf[ks][0] = *(const unsigned int*)&Q_h[(size_t)g * QG8_HDIM + kb + t4 * 2u];
    qf[ks][1] = *(const unsigned int*)&Q_h[(size_t)g * QG8_HDIM + kb + t4 * 2u + 8u];
  }

  float acc_o[QG8_PV_MTILES][4];
#pragma unroll
  for (int mt = 0; mt < QG8_PV_MTILES; ++mt) {
    acc_o[mt][0] = 0.0f;
    acc_o[mt][1] = 0.0f;
    acc_o[mt][2] = 0.0f;
    acc_o[mt][3] = 0.0f;
  }
  if (tid < 8u) {
    smem_m[tid] = -1e30f;
    smem_l[tid] = 0.0f;
  }

  constexpr int CHUNKS = QG8_BC * (QG8_HDIM / 8);

  if (num_kv_blocks > 0u) {
#pragma unroll
    for (int idx = (int)tid; idx < CHUNKS; idx += QG8_THREADS) {
      const int row = idx >> 5;
      const int col = (idx & 31) << 3;
      if ((unsigned int)row < seq_len) {
        const unsigned int pj = phys_kv((unsigned int)row);
        qg8_cp16_ca(&smem_K[row][col], &K[(size_t)pj * row_elems + kvh_off + col]);
      } else {
        *reinterpret_cast<uint4*>(&smem_K[row][col]) = make_uint4(0u, 0u, 0u, 0u);
      }
    }
    asm volatile("cp.async.commit_group;");
    asm volatile("cp.async.wait_group 0;");
  }
  __syncthreads();

  const unsigned int pv_m_base = warp_id * (QG8_PV_MTILES * 16u);

  for (unsigned int kv_block = 0u; kv_block < num_kv_blocks; ++kv_block) {
    const unsigned int kv_start = kv_block * QG8_BC;
    const unsigned int kv_len = min((unsigned int)QG8_BC, seq_len - kv_start);
    const bool has_next = (kv_block + 1u < num_kv_blocks);

#pragma unroll
    for (int idx = (int)tid; idx < CHUNKS; idx += QG8_THREADS) {
      const int row = idx >> 5;
      const int col = (idx & 31) << 3;
      if ((unsigned int)row < kv_len) {
        const unsigned int pj = phys_kv(kv_start + (unsigned int)row);
        qg8_cp16_ca(&smem_V[row][col], &V[(size_t)pj * row_elems + kvh_off + col]);
      } else {
        *reinterpret_cast<uint4*>(&smem_V[row][col]) = make_uint4(0u, 0u, 0u, 0u);
      }
    }
    asm volatile("cp.async.commit_group;");

    float acc_s[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    const unsigned short* sK = (const unsigned short*)smem_K;
    const unsigned int mr0 = g;
    const unsigned int mr1 = g + 8u;
#pragma unroll
    for (int ks = 0; ks < QG8_KS_PER_WARP; ++ks) {
      const unsigned int kc0 = k_w_base + (unsigned int)ks * 16u + t4 * 2u;
      const unsigned int kc1 = kc0 + 8u;
      const unsigned int a0 = *(const unsigned int*)&sK[mr0 * QG8_HDIM_PAD + kc0];
      const unsigned int a1 = *(const unsigned int*)&sK[mr1 * QG8_HDIM_PAD + kc0];
      const unsigned int a2 = *(const unsigned int*)&sK[mr0 * QG8_HDIM_PAD + kc1];
      const unsigned int a3 = *(const unsigned int*)&sK[mr1 * QG8_HDIM_PAD + kc1];
      asm volatile(
          "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
          "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
          : "+f"(acc_s[0]), "+f"(acc_s[1]), "+f"(acc_s[2]), "+f"(acc_s[3])
          : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(qf[ks][0]), "r"(qf[ks][1]));
    }

    smem_S[warp_id][mr0][t4 * 2u] = acc_s[0];
    smem_S[warp_id][mr0][t4 * 2u + 1u] = acc_s[1];
    smem_S[warp_id][mr1][t4 * 2u] = acc_s[2];
    smem_S[warp_id][mr1][t4 * 2u + 1u] = acc_s[3];
    __syncthreads();

    if (has_next) {
      const unsigned int next_start = (kv_block + 1u) * QG8_BC;
      const unsigned int next_len = min((unsigned int)QG8_BC, seq_len - next_start);
#pragma unroll
      for (int idx = (int)tid; idx < CHUNKS; idx += QG8_THREADS) {
        const int row = idx >> 5;
        const int col = (idx & 31) << 3;
        if ((unsigned int)row < next_len) {
          const unsigned int pj = phys_kv(next_start + (unsigned int)row);
          qg8_cp16_ca(&smem_K[row][col], &K[(size_t)pj * row_elems + kvh_off + col]);
        } else {
          *reinterpret_cast<uint4*>(&smem_K[row][col]) = make_uint4(0u, 0u, 0u, 0u);
        }
      }
      asm volatile("cp.async.commit_group;");
    }

    {
      const unsigned int h = tid >> 3;
      const unsigned int kl = tid & 7u;
      float s0 = smem_S[0][kl][h] + smem_S[1][kl][h];
      float s1 = smem_S[0][kl + 8u][h] + smem_S[1][kl + 8u][h];
      s0 = (kl < kv_len) ? (s0 * inv_sqrt_d) : -1e30f;
      s1 = (kl + 8u < kv_len) ? (s1 * inv_sqrt_d) : -1e30f;
      float rmax = fmaxf(s0, s1);
      rmax = fmaxf(rmax, __shfl_xor_sync(0xFFFFFFFFu, rmax, 1));
      rmax = fmaxf(rmax, __shfl_xor_sync(0xFFFFFFFFu, rmax, 2));
      rmax = fmaxf(rmax, __shfl_xor_sync(0xFFFFFFFFu, rmax, 4));
      const float m_old = smem_m[h];
      const float m_new = fmaxf(m_old, rmax);
      const float exp_old = __expf(m_old - m_new);
      const float p0 = __expf(s0 - m_new);
      const float p1 = __expf(s1 - m_new);
      smem_P[h][kl] = __float2bfloat16(p0);
      smem_P[h][kl + 8u] = __float2bfloat16(p1);
      float rsum = p0 + p1;
      rsum += __shfl_xor_sync(0xFFFFFFFFu, rsum, 1);
      rsum += __shfl_xor_sync(0xFFFFFFFFu, rsum, 2);
      rsum += __shfl_xor_sync(0xFFFFFFFFu, rsum, 4);
      if (kl == 0u) {
        smem_m[h] = m_new;
        smem_l[h] = smem_l[h] * exp_old + rsum;
        smem_exp_old[h] = exp_old;
      }
    }

    if (has_next) {
      asm volatile("cp.async.wait_group 1;");
    } else {
      asm volatile("cp.async.wait_group 0;");
    }
    __syncthreads();

    const float eo0 = smem_exp_old[t4 * 2u];
    const float eo1 = smem_exp_old[t4 * 2u + 1u];
#pragma unroll
    for (int mt = 0; mt < QG8_PV_MTILES; ++mt) {
      acc_o[mt][0] *= eo0;
      acc_o[mt][1] *= eo1;
      acc_o[mt][2] *= eo0;
      acc_o[mt][3] *= eo1;
    }

    const unsigned short* sV = (const unsigned short*)smem_V;
    const unsigned short* sP = (const unsigned short*)smem_P;
    const unsigned int k0 = t4 * 2u;
    const unsigned int k1 = k0 + 8u;
    const unsigned int b0 = *(const unsigned int*)&sP[g * (QG8_BC + 8u) + k0];
    const unsigned int b1 = *(const unsigned int*)&sP[g * (QG8_BC + 8u) + k1];
#pragma unroll
    for (int mt = 0; mt < QG8_PV_MTILES; ++mt) {
      const unsigned int hd0 = pv_m_base + (unsigned int)mt * 16u + g;
      const unsigned int hd1 = hd0 + 8u;
      const unsigned int a0 = ((unsigned int)sV[(k0 + 1u) * QG8_HDIM_PAD + hd0] << 16) |
                              (unsigned int)sV[k0 * QG8_HDIM_PAD + hd0];
      const unsigned int a1 = ((unsigned int)sV[(k0 + 1u) * QG8_HDIM_PAD + hd1] << 16) |
                              (unsigned int)sV[k0 * QG8_HDIM_PAD + hd1];
      const unsigned int a2 = ((unsigned int)sV[(k1 + 1u) * QG8_HDIM_PAD + hd0] << 16) |
                              (unsigned int)sV[k1 * QG8_HDIM_PAD + hd0];
      const unsigned int a3 = ((unsigned int)sV[(k1 + 1u) * QG8_HDIM_PAD + hd1] << 16) |
                              (unsigned int)sV[k1 * QG8_HDIM_PAD + hd1];
      asm volatile(
          "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
          "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
          : "+f"(acc_o[mt][0]), "+f"(acc_o[mt][1]), "+f"(acc_o[mt][2]), "+f"(acc_o[mt][3])
          : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
    }

    if (has_next) {
      asm volatile("cp.async.wait_group 0;");
    }
    __syncthreads();
  }

  const float il0 = (smem_l[t4 * 2u] > 0.0f) ? (1.0f / smem_l[t4 * 2u]) : 0.0f;
  const float il1 = (smem_l[t4 * 2u + 1u] > 0.0f) ? (1.0f / smem_l[t4 * 2u + 1u]) : 0.0f;
  __nv_bfloat16* O_h = O + ((size_t)out_r * num_q_heads + (size_t)kvh * 8u) * QG8_HDIM;
#pragma unroll
  for (int mt = 0; mt < QG8_PV_MTILES; ++mt) {
    const unsigned int hd0 = pv_m_base + (unsigned int)mt * 16u + g;
    const unsigned int hd1 = hd0 + 8u;
    O_h[(size_t)(t4 * 2u) * QG8_HDIM + hd0] = __float2bfloat16(acc_o[mt][0] * il0);
    O_h[(size_t)(t4 * 2u + 1u) * QG8_HDIM + hd0] = __float2bfloat16(acc_o[mt][1] * il1);
    O_h[(size_t)(t4 * 2u) * QG8_HDIM + hd1] = __float2bfloat16(acc_o[mt][2] * il0);
    O_h[(size_t)(t4 * 2u + 1u) * QG8_HDIM + hd1] = __float2bfloat16(acc_o[mt][3] * il1);
  }
}

__global__ void qsa_dense_causal_attn_branch_kernel(
    const __nv_bfloat16* __restrict__ Q, const __nv_bfloat16* __restrict__ K_cache,
    const __nv_bfloat16* __restrict__ V_cache, __nv_bfloat16* __restrict__ O,
    std::uint32_t prefix_len, const std::uint32_t* __restrict__ d_row_branch_off,
    const std::uint32_t* __restrict__ d_row_local_t, const std::uint32_t* __restrict__ d_query_rows,
    std::uint32_t num_q_heads, std::uint32_t num_kv_heads, std::uint32_t head_dim,
    float inv_sqrt_d) {
  const std::uint32_t qh = blockIdx.x;
  const std::uint32_t out_row = blockIdx.y;
  const std::uint32_t row = (d_query_rows != nullptr) ? d_query_rows[out_row] : out_row;
  const std::uint32_t tid = threadIdx.x;
  const std::uint32_t warp = tid >> 5;
  const std::uint32_t lane = tid & 31u;
  if (qh >= num_q_heads || head_dim != 256u) return;

  const std::uint32_t gqa = num_q_heads / num_kv_heads;
  const std::uint32_t kvh = qh / gqa;
  const std::uint32_t off_b = d_row_branch_off[row];
  const std::uint32_t local_t = d_row_local_t[row];
  const std::uint32_t visible = prefix_len + local_t + 1u;
  const std::size_t kv_row_stride = static_cast<std::size_t>(num_kv_heads) * 256u;

  const std::uint32_t vec_off = lane * 8u;
  const unsigned int* q32 = reinterpret_cast<const unsigned int*>(
      Q + (static_cast<std::size_t>(row) * num_q_heads + qh) * 256u + vec_off);
  float q_reg[8];
#pragma unroll
  for (int i = 0; i < 4; ++i) {
    const float2 f = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&q32[i]));
    q_reg[2 * i] = f.x;
    q_reg[2 * i + 1] = f.y;
  }

  float m = -1e30f;
  float l = 0.0f;
  float o_reg[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};

  for (std::uint32_t p = warp; p < visible; p += 8u) {
    const std::uint32_t phys = (p < prefix_len) ? p : (prefix_len + off_b + (p - prefix_len));
    const std::size_t base = static_cast<std::size_t>(phys) * kv_row_stride +
                             static_cast<std::size_t>(kvh) * 256u + vec_off;
    const unsigned int* k32 = reinterpret_cast<const unsigned int*>(K_cache + base);
    const unsigned int* v32 = reinterpret_cast<const unsigned int*>(V_cache + base);
    float dot = 0.0f;
    float v_reg[8];
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      const float2 kf = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&k32[i]));
      dot += q_reg[2 * i] * kf.x + q_reg[2 * i + 1] * kf.y;
      const float2 vf = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&v32[i]));
      v_reg[2 * i] = vf.x;
      v_reg[2 * i + 1] = vf.y;
    }
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
      dot += __shfl_xor_sync(0xFFFFFFFFu, dot, off);
    }
    const float score = dot * inv_sqrt_d;
    const float m_new = fmaxf(m, score);
    const float exp_old = __expf(m - m_new);
    const float pv = __expf(score - m_new);
    l = l * exp_old + pv;
    m = m_new;
#pragma unroll
    for (int i = 0; i < 8; ++i) {
      o_reg[i] = o_reg[i] * exp_old + pv * v_reg[i];
    }
  }

  __shared__ float s_m[8];
  __shared__ float s_l[8];
  __shared__ float s_o[8][256];
  if (lane == 0u) {
    s_m[warp] = m;
    s_l[warp] = l;
  }
#pragma unroll
  for (int i = 0; i < 8; ++i) {
    s_o[warp][vec_off + i] = o_reg[i];
  }
  __syncthreads();

  float m_all = -1e30f;
#pragma unroll
  for (int w = 0; w < 8; ++w) m_all = fmaxf(m_all, s_m[w]);
  float l_all = 0.0f;
  float o_val = 0.0f;
#pragma unroll
  for (int w = 0; w < 8; ++w) {
    if (s_l[w] > 0.0f) {
      const float scale = __expf(s_m[w] - m_all);
      l_all += s_l[w] * scale;
      o_val += s_o[w][tid] * scale;
    }
  }
  const float inv_l = (l_all > 0.0f) ? (1.0f / l_all) : 0.0f;
  O[(static_cast<std::size_t>(out_row) * num_q_heads + qh) * 256u + tid] =
      __float2bfloat16_rn(o_val * inv_l);
}

}  // namespace

void launch_qsa_qkv_prep(const void* qg_in_bf16, const void* k_in_bf16, const void* v_in_bf16,
                         const void* q_norm_w_bf16, const void* k_norm_w_bf16, void* q_out_bf16,
                         void* gate_out_bf16, void* k_cache_bf16, void* v_cache_bf16,
                         std::uint32_t num_tokens, std::uint32_t first_kv_pos,
                         std::uint32_t first_rope_pos, std::uint32_t num_q_heads,
                         std::uint32_t num_kv_heads, std::uint32_t head_dim,
                         std::uint32_t rotary_dim, float rope_theta, float rms_eps, void* stream,
                         const std::uint32_t* d_pos_t, const std::uint32_t* d_pos_h,
                         const std::uint32_t* d_pos_w) {
  if (num_tokens == 0) return;
  auto s = static_cast<cudaStream_t>(stream);
  dim3 grid(num_tokens, num_q_heads + num_kv_heads, 1u);
  const std::size_t smem = static_cast<std::size_t>(head_dim + 32u) * sizeof(float);
  qsa_qkv_prep_kernel<<<grid, head_dim, smem, s>>>(
      static_cast<const __nv_bfloat16*>(qg_in_bf16), static_cast<const __nv_bfloat16*>(k_in_bf16),
      static_cast<const __nv_bfloat16*>(v_in_bf16), static_cast<const __nv_bfloat16*>(q_norm_w_bf16),
      static_cast<const __nv_bfloat16*>(k_norm_w_bf16), static_cast<__nv_bfloat16*>(q_out_bf16),
      static_cast<__nv_bfloat16*>(gate_out_bf16), static_cast<__nv_bfloat16*>(k_cache_bf16),
      static_cast<__nv_bfloat16*>(v_cache_bf16), first_kv_pos, first_rope_pos, d_pos_t, d_pos_h,
      d_pos_w, num_q_heads, num_kv_heads, head_dim, rotary_dim, rope_theta, rms_eps);
}

void launch_qsa_qkv_prep_devpos(const void* qg_in_bf16, const void* k_in_bf16,
                                const void* v_in_bf16, const void* q_norm_w_bf16,
                                const void* k_norm_w_bf16, void* q_out_bf16, void* gate_out_bf16,
                                void* k_cache_bf16, void* v_cache_bf16, std::uint32_t num_tokens,
                                const std::uint32_t* d_step_pos, std::uint32_t num_q_heads,
                                std::uint32_t num_kv_heads, std::uint32_t head_dim,
                                std::uint32_t rotary_dim, float rope_theta, float rms_eps,
                                void* stream) {
  if (num_tokens == 0) return;
  auto s = static_cast<cudaStream_t>(stream);
  dim3 grid(num_tokens, num_q_heads + num_kv_heads, 1u);
  const std::size_t smem = static_cast<std::size_t>(head_dim + 32u) * sizeof(float);
  launch_pdl(qsa_qkv_prep_devpos_kernel, grid, dim3(head_dim, 1u, 1u), smem, s,
             static_cast<const __nv_bfloat16*>(qg_in_bf16),
             static_cast<const __nv_bfloat16*>(k_in_bf16),
             static_cast<const __nv_bfloat16*>(v_in_bf16),
             static_cast<const __nv_bfloat16*>(q_norm_w_bf16),
             static_cast<const __nv_bfloat16*>(k_norm_w_bf16),
             static_cast<__nv_bfloat16*>(q_out_bf16), static_cast<__nv_bfloat16*>(gate_out_bf16),
             static_cast<__nv_bfloat16*>(k_cache_bf16), static_cast<__nv_bfloat16*>(v_cache_bf16),
             d_step_pos, num_q_heads, num_kv_heads, head_dim, rotary_dim, rope_theta, rms_eps);
}

void launch_qsa_indexer_ingest(const void* idx_qk_bf16, const void* idx_k_norm_w_bf16,
                               void* raw_k_cache_bf16, void* block_keys_cache_bf16,
                               std::uint32_t num_tokens, std::uint32_t first_pos,
                               std::uint32_t idx_heads, std::uint32_t idx_hd,
                               std::uint32_t idx_rot, std::uint32_t ratio, float rope_theta,
                               float rms_eps, void* stream) {
  if (num_tokens == 0) return;
  auto s = static_cast<cudaStream_t>(stream);
  qsa_copy_raw_k_kernel<<<num_tokens, idx_hd, 0, s>>>(
      static_cast<const __nv_bfloat16*>(idx_qk_bf16),
      static_cast<__nv_bfloat16*>(raw_k_cache_bf16), first_pos, idx_heads, idx_hd);

  const std::uint32_t old_blocks = first_pos / ratio;
  const std::uint32_t new_blocks = (first_pos + num_tokens) / ratio;
  if (new_blocks > old_blocks) {
    const std::size_t smem = static_cast<std::size_t>(idx_hd + 32u) * sizeof(float);
    qsa_block_pool<<<new_blocks - old_blocks, idx_hd, smem, s>>>(
        static_cast<const __nv_bfloat16*>(raw_k_cache_bf16),
        static_cast<const __nv_bfloat16*>(idx_k_norm_w_bf16),
        static_cast<__nv_bfloat16*>(block_keys_cache_bf16), old_blocks, ratio, idx_hd, idx_rot,
        rope_theta, rms_eps);
  }
}

void launch_qsa_indexer_ingest_devpos(const void* idx_qk_bf16, const void* idx_k_norm_w_bf16,
                                      void* raw_k_cache_bf16, void* block_keys_cache_bf16,
                                      std::uint32_t num_tokens, const std::uint32_t* d_step_pos,
                                      std::uint32_t idx_heads, std::uint32_t idx_hd,
                                      std::uint32_t idx_rot, std::uint32_t ratio, float rope_theta,
                                      float rms_eps, bool pool_if_complete, void* stream) {
  if (num_tokens == 0) return;
  auto s = static_cast<cudaStream_t>(stream);
  launch_pdl(qsa_copy_raw_k_devpos_kernel, dim3(num_tokens, 1u, 1u), dim3(idx_hd, 1u, 1u), 0u, s,
             static_cast<const __nv_bfloat16*>(idx_qk_bf16),
             static_cast<__nv_bfloat16*>(raw_k_cache_bf16), d_step_pos, idx_heads, idx_hd);
  if (pool_if_complete && num_tokens == 1u) {
    const std::size_t smem = static_cast<std::size_t>(idx_hd + 32u) * sizeof(float);
    launch_pdl(qsa_block_pool_devpos_kernel, dim3(1u, 1u, 1u), dim3(idx_hd, 1u, 1u), smem, s,
               static_cast<const __nv_bfloat16*>(raw_k_cache_bf16),
               static_cast<const __nv_bfloat16*>(idx_k_norm_w_bf16),
               static_cast<__nv_bfloat16*>(block_keys_cache_bf16), d_step_pos, ratio, idx_hd,
               idx_rot, rope_theta, rms_eps);
  }
}

void launch_qsa_indexer_pool_range(const void* idx_k_norm_w_bf16, const void* raw_k_cache_bf16,
                                   void* block_keys_cache_bf16, std::uint32_t first_pos,
                                   std::uint32_t accepted_tokens, std::uint32_t idx_hd,
                                   std::uint32_t idx_rot, std::uint32_t ratio, float rope_theta,
                                   float rms_eps, void* stream) {
  if (accepted_tokens == 0) return;
  const std::uint32_t old_blocks = first_pos / ratio;
  const std::uint32_t new_blocks = (first_pos + accepted_tokens) / ratio;
  if (new_blocks <= old_blocks) return;
  auto s = static_cast<cudaStream_t>(stream);
  const std::size_t smem = static_cast<std::size_t>(idx_hd + 32u) * sizeof(float);
  qsa_block_pool<<<new_blocks - old_blocks, idx_hd, smem, s>>>(
      static_cast<const __nv_bfloat16*>(raw_k_cache_bf16),
      static_cast<const __nv_bfloat16*>(idx_k_norm_w_bf16),
      static_cast<__nv_bfloat16*>(block_keys_cache_bf16), old_blocks, ratio, idx_hd, idx_rot,
      rope_theta, rms_eps);
}

void launch_qsa_indexer_pool_layers(const QsaPoolLayerDesc* layers, std::uint32_t num_layers,
                                    std::uint32_t first_pos, std::uint32_t accepted_tokens,
                                    std::uint32_t idx_hd, std::uint32_t idx_rot,
                                    std::uint32_t ratio, float rope_theta, float rms_eps,
                                    void* stream) {
  if (accepted_tokens == 0 || num_layers == 0 || layers == nullptr) return;
  const std::uint32_t old_blocks = first_pos / ratio;
  const std::uint32_t new_blocks = (first_pos + accepted_tokens) / ratio;
  if (new_blocks <= old_blocks) return;
  auto s = static_cast<cudaStream_t>(stream);
  const std::size_t smem = static_cast<std::size_t>(idx_hd + 32u) * sizeof(float);
  for (std::uint32_t base = 0u; base < num_layers; base += QsaPoolBatchArgs::kMaxLayers) {
    const std::uint32_t cnt =
        std::min<std::uint32_t>(QsaPoolBatchArgs::kMaxLayers, num_layers - base);
    QsaPoolBatchArgs args{};
    for (std::uint32_t i = 0; i < cnt; ++i) args.layers[i] = layers[base + i];
    qsa_block_pool_batch_kernel<<<dim3(new_blocks - old_blocks, cnt, 1u), idx_hd, smem, s>>>(
        args, old_blocks, ratio, idx_hd, idx_rot, rope_theta, rms_eps);
  }
}

void launch_qsa_attention_and_gate(
    const void* q_bf16, const void* gate_bf16, const void* k_cache_bf16, const void* v_cache_bf16,
    const int* identity_block_table, const void* idx_qk_bf16, const void* idx_q_norm_w_bf16,
    const void* block_keys_cache_bf16, float* scratch_idx_q_f32, float* scratch_scores_f32,
    int* scratch_sel_i32, void* attn_out_bf16, std::uint32_t num_tokens, std::uint32_t first_pos,
    std::uint32_t num_q_heads, std::uint32_t num_kv_heads, std::uint32_t head_dim,
    std::uint32_t idx_heads, std::uint32_t idx_hd, std::uint32_t idx_rot, std::uint32_t ratio,
    std::uint32_t block_topk, std::uint32_t kv_block_size, float rope_theta, float rms_eps,
    void* stream, std::uint8_t* out_mx_q, std::uint8_t* out_mx_sf, void* fp8_shadow_scratch) {
  if (num_tokens == 0) return;
  auto s = static_cast<cudaStream_t>(stream);
  const float inv_sqrt_d = 1.0f / std::sqrt(static_cast<float>(head_dim));
  const auto* Q = static_cast<const __nv_bfloat16*>(q_bf16);
  const auto* Kc = static_cast<const __nv_bfloat16*>(k_cache_bf16);
  const auto* Vc = static_cast<const __nv_bfloat16*>(v_cache_bf16);
  auto* O = static_cast<__nv_bfloat16*>(attn_out_bf16);

  const std::uint32_t inert_limit = (block_topk + 1u) * ratio - 1u;
  const std::uint32_t inert_rows =
      (first_pos < inert_limit) ? std::min(num_tokens, inert_limit - first_pos) : 0u;

  if (inert_rows > 0u) {
    if (head_dim == QG8_HDIM && num_kv_heads > 0u && num_q_heads == num_kv_heads * 8u &&
        inert_rows >= 8u) {
      qsa_dense_causal_attn_gqa8_kernel<<<dim3(inert_rows, num_kv_heads, 1u), QG8_THREADS, 0, s>>>(
          Q, Kc, Vc, O, first_pos, num_q_heads, num_kv_heads, head_dim, inv_sqrt_d);
    } else {
      dim3 dgrid(num_q_heads, inert_rows, 1u);
      qsa_dense_causal_attn_kernel<<<dgrid, 256, 0, s>>>(Q, Kc, Vc, O, first_pos, num_q_heads,
                                                         num_kv_heads, head_dim, inv_sqrt_d);
    }
  }

  const std::uint32_t sparse_rows = num_tokens - inert_rows;
  if (sparse_rows > 0u) {
    ensure_qsa_smem_attrs();
    const std::uint32_t sp_pos = first_pos + inert_rows;
    const std::uint32_t qkw = (idx_heads + 1u) * idx_hd;
    const auto* idx_qk_sp = static_cast<const __nv_bfloat16*>(idx_qk_bf16) +
                            static_cast<std::size_t>(inert_rows) * qkw;
    const __nv_bfloat16* Q_sp =
        Q + static_cast<std::size_t>(inert_rows) * num_q_heads * head_dim;
    __nv_bfloat16* O_sp = O + static_cast<std::size_t>(inert_rows) * num_q_heads * head_dim;
    const std::uint32_t max_complete = (first_pos + num_tokens) / ratio;
    const std::uint32_t score_stride = (max_complete + 31u) & ~31u;

    if (sparse_rows <= 8u) {
      const std::size_t qprep_smem = static_cast<std::size_t>(idx_hd + 32u) * sizeof(float);
      qsa_qprep_rows<<<dim3(sparse_rows, idx_heads, 1u), idx_hd, qprep_smem, s>>>(
          idx_qk_sp, static_cast<const __nv_bfloat16*>(idx_q_norm_w_bf16), scratch_idx_q_f32,
          sp_pos, qkw, idx_heads, idx_hd, idx_rot, rope_theta, rms_eps);

      const std::size_t dec_smem =
          static_cast<std::size_t>(sparse_rows) * idx_heads * idx_hd * sizeof(float);
      const std::uint32_t sgrid = (max_complete + QSA_SD_THREADS - 1u) / QSA_SD_THREADS;
      qsa_score_rows_dec<<<sgrid, QSA_SD_THREADS, dec_smem, s>>>(
          scratch_idx_q_f32, static_cast<const __nv_bfloat16*>(block_keys_cache_bf16),
          scratch_scores_f32, sp_pos, score_stride, ratio, idx_heads, idx_hd, sparse_rows,
          max_complete);

      const std::uint32_t sel_stride = block_topk * ratio + ratio;
      qsa_select_topk_radix_rows<<<sparse_rows, QSA_RADIX_THREADS, 0, s>>>(
          scratch_scores_f32, scratch_sel_i32, score_stride, sel_stride, sp_pos,
          static_cast<int>(block_topk), static_cast<int>(ratio));

      qsa_sparse_decode_attn<<<dim3(num_q_heads, sparse_rows, 1u), 256, 0, s>>>(
          Q_sp, Kc, Vc, O_sp, identity_block_table, scratch_sel_i32, sel_stride, sp_pos,
          static_cast<int>(ratio), static_cast<int>(block_topk), num_q_heads, num_kv_heads,
          head_dim, kv_block_size, inv_sqrt_d, num_q_heads * head_dim);
    } else {
      const std::size_t qprep_smem = static_cast<std::size_t>(idx_hd + 32u) * sizeof(float);
      qsa_qprep_rows<<<dim3(sparse_rows, idx_heads, 1u), idx_hd, qprep_smem, s>>>(
          idx_qk_sp, static_cast<const __nv_bfloat16*>(idx_q_norm_w_bf16), scratch_idx_q_f32,
          sp_pos, qkw, idx_heads, idx_hd, idx_rot, rope_theta, rms_eps);

      // Fast Tensor-Core QSA indexer scoring (`qsa_score_rows_tc_fast`: 256 K-blocks/CTA, 8x fewer Q reloads!).
      if (idx_heads <= 4u && (idx_hd % 16u == 0u)) {
        const std::uint32_t ldq = idx_hd + QSF_PAD;
        const std::size_t tc_smem =
            (static_cast<std::size_t>(idx_heads) * QSF_BM * ldq +
             static_cast<std::size_t>(QSF_BN) * ldq) *
                sizeof(__nv_bfloat16) +
            static_cast<std::size_t>(idx_heads) * QSF_BM * QSF_BN * sizeof(float);
        dim3 tc_grid((sparse_rows + QSF_BM - 1u) / QSF_BM,
                     (max_complete + QSF_B_CHUNK - 1u) / QSF_B_CHUNK, 1u);
        qsa_score_rows_tc_fast<<<tc_grid, 128, tc_smem, s>>>(
            scratch_idx_q_f32, static_cast<const __nv_bfloat16*>(block_keys_cache_bf16),
            scratch_scores_f32, sp_pos, score_stride, ratio, idx_heads, idx_hd, sparse_rows,
            max_complete);
      } else {
        constexpr std::uint32_t BM = QSA_SE_BM * QSA_V4_RPT;
        const std::size_t score_smem =
            (static_cast<std::size_t>(BM) * idx_heads * idx_hd +
             static_cast<std::size_t>(QSA_SE_BN) * (idx_hd + 4u)) *
            sizeof(float);
        dim3 sc_grid((sparse_rows + BM - 1u) / BM, (max_complete + QSA_SE_BN - 1u) / QSA_SE_BN,
                     1u);
        qsa_score_rows_exact_v4<<<sc_grid, QSA_SE_BM * QSA_SE_BN, score_smem, s>>>(
            scratch_idx_q_f32, static_cast<const __nv_bfloat16*>(block_keys_cache_bf16),
            scratch_scores_f32, sp_pos, score_stride, ratio, idx_heads, idx_hd, sparse_rows,
            max_complete);
      }

      // Fast 2-pass 11-bit MSB histogram radix top-k (`qsa_topk_rows_radix`, bit-exact).
      if (block_topk <= QSR_K) {
        qsa_topk_rows_radix<<<sparse_rows, 512, 0, s>>>(scratch_scores_f32, scratch_sel_i32, sp_pos,
                                                        score_stride, ratio, block_topk);
      } else {
        qsa_topk_rows_radix_kernel<<<sparse_rows, 256, 0, s>>>(
            scratch_scores_f32, scratch_sel_i32, sp_pos, score_stride, ratio, block_topk);
      }

      // Prefill-only FP8 E4M3 QSA attention shadow (`nkv=2`, 2x TC throughput, L2-resident KV!).
      const bool use_fp8_qsa =
          (fp8_shadow_scratch != nullptr && head_dim == 256u && ratio == 4u && num_kv_heads > 0u &&
           (num_q_heads % num_kv_heads == 0u) && (num_q_heads / num_kv_heads <= 16u) &&
           block_topk <= 512u);
      if (use_fp8_qsa) {
        const std::uint32_t total_kv = first_pos + num_tokens;
        const std::uint32_t n_blocks = (total_kv + 3u) / 4u;
        const std::size_t total_pad = static_cast<std::size_t>(n_blocks) * 4u;
        const std::size_t k_bytes =
            (static_cast<std::size_t>(num_kv_heads) * total_pad * 256u + 255u) &
            ~std::size_t(255u);
        const std::size_t v_bytes =
            (static_cast<std::size_t>(num_kv_heads) * n_blocks * 256u * sizeof(std::uint32_t) +
             255u) &
            ~std::size_t(255u);
        const std::size_t sc_bytes =
            (static_cast<std::size_t>(num_kv_heads) * total_pad * sizeof(float) + 255u) &
            ~std::size_t(255u);
        auto* base = static_cast<std::uint8_t*>(fp8_shadow_scratch);
        auto* k_fp8 = base;
        auto* v_fp8 = reinterpret_cast<unsigned int*>(base + k_bytes);
        auto* k_sc = reinterpret_cast<float*>(base + k_bytes + v_bytes);
        auto* v_sc = reinterpret_cast<float*>(base + k_bytes + v_bytes + sc_bytes);

        static const bool allow_fp8_q6 = []() {
          const char* e = std::getenv("GLITTER_SPARKQWEN_QSA_FP8_Q6");
          return (e && std::strcmp(e, "1") == 0);
        }();
        qsa_kv_to_fp8_contig_nkv<<<dim3(n_blocks, num_kv_heads, 1u), 128u, 0, s>>>(
            Kc, Vc, identity_block_table, k_fp8, v_fp8, k_sc, v_sc, total_kv, kv_block_size,
            num_kv_heads, n_blocks);
        if (allow_fp8_q6 && num_kv_heads > 1u && sparse_rows >= 6u && block_topk <= 512u &&
            (num_q_heads / num_kv_heads) <= 8u) {
          qsa_prefill_attn_fp8_nkv_q6<<<dim3((sparse_rows + 5u) / 6u, num_kv_heads, 1u), 192u, 0,
                                        s>>>(Q_sp, k_fp8, v_fp8, k_sc, v_sc, scratch_sel_i32, O_sp,
                                             sp_pos, block_topk, num_q_heads, inv_sqrt_d,
                                             num_kv_heads, n_blocks, sparse_rows);
        } else if (num_kv_heads > 1u && sparse_rows >= 2u && (num_q_heads / num_kv_heads) <= 8u) {
          qsa_prefill_attn_fp8_nkv_q2<<<dim3((sparse_rows + 1u) / 2u, num_kv_heads, 1u), 128u, 0,
                                        s>>>(Q_sp, k_fp8, v_fp8, k_sc, v_sc, scratch_sel_i32, O_sp,
                                             sp_pos, block_topk, num_q_heads, inv_sqrt_d,
                                             num_kv_heads, n_blocks, sparse_rows);
        } else {
          qsa_prefill_attn_fp8_nkv<<<dim3(sparse_rows, num_kv_heads, 1u), 128u, 0, s>>>(
              Q_sp, k_fp8, v_fp8, k_sc, v_sc, scratch_sel_i32, O_sp, sp_pos, block_topk,
              num_q_heads, inv_sqrt_d, num_kv_heads, n_blocks);
        }
      } else {
        qsa_prefill_attn_gqa8<<<dim3(sparse_rows, num_kv_heads, 1u), QG8_THREADS, 0, s>>>(
            Q_sp, Kc, Vc, O_sp, identity_block_table, scratch_sel_i32, sp_pos, block_topk, ratio,
            kv_block_size, num_q_heads, num_kv_heads, head_dim, inv_sqrt_d);
      }
    }
  }

  // Output sigmoid gate (+ optional fused MXFP8 quantization directly for W8A8 `qsa_o`!).
  const std::uint32_t dim = num_q_heads * head_dim;
  const std::uint64_t total_vec8 = static_cast<std::uint64_t>(num_tokens) * (dim / 8u);
  const std::uint32_t ggrid = static_cast<std::uint32_t>((total_vec8 + 255ull) / 256ull);
  if (out_mx_q != nullptr && out_mx_sf != nullptr && (dim % 32u == 0u)) {
    const std::uint32_t inner_pad = ((dim / 32u) + 3u) & ~3u;
    sigmoid_gate_mul_mx<<<ggrid, 256, 0, s>>>(O, static_cast<const __nv_bfloat16*>(gate_bf16),
                                              out_mx_q, out_mx_sf, num_tokens, dim, dim, inner_pad);
  } else {
    qsa_sigmoid_gate_inplace_vec8<<<ggrid, 256, 0, s>>>(
        static_cast<const __nv_bfloat16*>(gate_bf16), O, num_tokens, dim);
  }
}

void launch_qsa_dense_branch_attention_and_gate(
    const void* q_bf16, const void* gate_bf16, const void* k_cache_bf16, const void* v_cache_bf16,
    void* attn_out_bf16, std::uint32_t prefix_len, const std::uint32_t* d_row_branch_off,
    const std::uint32_t* d_row_local_t, const std::uint32_t* d_query_rows,
    std::uint32_t num_queries, std::uint32_t num_q_heads, std::uint32_t num_kv_heads,
    std::uint32_t head_dim, void* stream, std::uint8_t* out_mx_q, std::uint8_t* out_mx_sf) {
  if (num_queries == 0) return;
  auto s = static_cast<cudaStream_t>(stream);
  const float inv_sqrt_d = 1.0f / std::sqrt(static_cast<float>(head_dim));
  const auto* Q = static_cast<const __nv_bfloat16*>(q_bf16);
  const auto* Kc = static_cast<const __nv_bfloat16*>(k_cache_bf16);
  const auto* Vc = static_cast<const __nv_bfloat16*>(v_cache_bf16);
  auto* O = static_cast<__nv_bfloat16*>(attn_out_bf16);

  if (head_dim == QG8_HDIM && num_kv_heads > 0u && num_q_heads == num_kv_heads * 8u) {
    qsa_dense_causal_attn_gqa8_branch_kernel<<<dim3(num_queries, num_kv_heads, 1u), QG8_THREADS, 0,
                                               s>>>(
        Q, Kc, Vc, O, prefix_len, d_row_branch_off, d_row_local_t, d_query_rows, num_q_heads,
        num_kv_heads, head_dim, inv_sqrt_d);
  } else {
    dim3 dgrid(num_q_heads, num_queries, 1u);
    qsa_dense_causal_attn_branch_kernel<<<dgrid, 256, 0, s>>>(
        Q, Kc, Vc, O, prefix_len, d_row_branch_off, d_row_local_t, d_query_rows, num_q_heads,
        num_kv_heads, head_dim, inv_sqrt_d);
  }

  const std::uint32_t dim = num_q_heads * head_dim;
  const std::uint64_t total_vec8 = static_cast<std::uint64_t>(num_queries) * (dim / 8u);
  const std::uint32_t ggrid = static_cast<std::uint32_t>((total_vec8 + 255ull) / 256ull);
  if (d_query_rows != nullptr) {
    qsa_sigmoid_gate_gather_inplace_vec8<<<ggrid, 256, 0, s>>>(
        static_cast<const __nv_bfloat16*>(gate_bf16), d_query_rows, O, num_queries, dim);
  } else if (out_mx_q != nullptr && out_mx_sf != nullptr && (dim % 32u == 0u)) {
    const std::uint32_t inner_pad = ((dim / 32u) + 3u) & ~3u;
    sigmoid_gate_mul_mx<<<ggrid, 256, 0, s>>>(O, static_cast<const __nv_bfloat16*>(gate_bf16),
                                              out_mx_q, out_mx_sf, num_queries, dim, dim,
                                              inner_pad);
  } else {
    qsa_sigmoid_gate_inplace_vec8<<<ggrid, 256, 0, s>>>(
        static_cast<const __nv_bfloat16*>(gate_bf16), O, num_queries, dim);
  }
}

void launch_qsa_attention_and_gate_devpos(
    const void* q_bf16, const void* gate_bf16, const void* k_cache_bf16, const void* v_cache_bf16,
    const int* identity_block_table, const void* idx_qk_bf16, const void* idx_q_norm_w_bf16,
    const void* block_keys_cache_bf16, float* scratch_idx_q_f32, float* scratch_scores_f32,
    int* scratch_sel_i32, void* attn_out_bf16, std::uint32_t num_tokens,
    const std::uint32_t* d_step_pos, bool active_qsa, std::uint32_t max_blocks_cap,
    std::uint32_t num_q_heads, std::uint32_t num_kv_heads, std::uint32_t head_dim,
    std::uint32_t idx_heads, std::uint32_t idx_hd, std::uint32_t idx_rot, std::uint32_t ratio,
    std::uint32_t block_topk, std::uint32_t kv_block_size, float rope_theta, float rms_eps,
    void* stream) {
  if (num_tokens == 0) return;
  auto s = static_cast<cudaStream_t>(stream);
  const float inv_sqrt_d = 1.0f / std::sqrt(static_cast<float>(head_dim));
  const auto* Q = static_cast<const __nv_bfloat16*>(q_bf16);
  const auto* G = static_cast<const __nv_bfloat16*>(gate_bf16);
  const auto* Kc = static_cast<const __nv_bfloat16*>(k_cache_bf16);
  const auto* Vc = static_cast<const __nv_bfloat16*>(v_cache_bf16);
  auto* O = static_cast<__nv_bfloat16*>(attn_out_bf16);

  static const bool allow_dec_gqa8 = []() {
    const char* e = std::getenv("GLITTER_SPARKQWEN_QSA_DEC_GQA8");
    return !(e && std::strcmp(e, "0") == 0);
  }();
  const bool use_dec_gqa8 = allow_dec_gqa8 && (head_dim == 256u) && (num_kv_heads > 0u) &&
                            (num_q_heads == num_kv_heads * 8u) && (num_tokens <= 8u) &&
                            (scratch_scores_f32 != nullptr);
  const std::uint32_t num_splits = (num_tokens == 1u)   ? 24u
                                   : (num_tokens == 2u) ? 12u
                                   : (num_tokens == 3u) ? 8u
                                   : (num_tokens == 4u) ? 6u
                                   : (num_tokens <= 6u) ? 4u
                                                        : 3u;

  if (!active_qsa) {
    if (use_dec_gqa8) {
      launch_pdl(qsa_gqa8_splitk_devpos_kernel<false>, dim3(num_tokens, num_kv_heads, num_splits),
                 dim3(QG8_THREADS, 1u, 1u), 0u, s, Q, Kc, Vc, static_cast<const int*>(nullptr), 0u,
                 d_step_pos, static_cast<int>(ratio), static_cast<int>(block_topk), num_q_heads,
                 num_kv_heads, inv_sqrt_d, scratch_scores_f32);
      launch_pdl(qsa_gqa8_splitk_combine_gate_kernel, dim3(num_q_heads, num_tokens, 1u),
                 dim3(256u, 1u, 1u), 0u, s, scratch_scores_f32, G, O, num_q_heads, num_splits);
      return;
    }
    dim3 dgrid(num_q_heads, num_tokens, 1u);
    qsa_dense_causal_attn_devpos_kernel<<<dgrid, 256, 0, s>>>(
        Q, Kc, Vc, O, d_step_pos, num_q_heads, num_kv_heads, head_dim, inv_sqrt_d);
  } else {
    const std::uint32_t qkw = (idx_heads + 1u) * idx_hd;
    const std::size_t qprep_smem = static_cast<std::size_t>(idx_hd + 32u) * sizeof(float);
    launch_pdl(qsa_qprep_rows_devpos_kernel, dim3(num_tokens, idx_heads, 1u), dim3(idx_hd, 1u, 1u),
               qprep_smem, s, static_cast<const __nv_bfloat16*>(idx_qk_bf16),
               static_cast<const __nv_bfloat16*>(idx_q_norm_w_bf16), scratch_idx_q_f32, d_step_pos,
               qkw, idx_heads, idx_hd, idx_rot, rope_theta, rms_eps);

    const std::uint32_t score_stride = (max_blocks_cap + 31u) & ~31u;
    const std::size_t dec_smem =
        static_cast<std::size_t>(num_tokens) * idx_heads * idx_hd * sizeof(float);
    const std::uint32_t sgrid = (max_blocks_cap + QSA_SD_THREADS - 1u) / QSA_SD_THREADS;
    launch_pdl(qsa_score_rows_dec_devpos_kernel, dim3(sgrid, 1u, 1u), dim3(QSA_SD_THREADS, 1u, 1u),
               dec_smem, s, scratch_idx_q_f32,
               static_cast<const __nv_bfloat16*>(block_keys_cache_bf16), scratch_scores_f32,
               d_step_pos, score_stride, ratio, idx_heads, idx_hd, num_tokens);

    const std::uint32_t sel_stride = block_topk * ratio + ratio;
    launch_pdl(qsa_select_topk_radix_rows_devpos_kernel, dim3(num_tokens, 1u, 1u),
               dim3(QSA_RADIX_THREADS, 1u, 1u), 0u, s, scratch_scores_f32, scratch_sel_i32,
               score_stride, sel_stride, d_step_pos, static_cast<int>(block_topk),
               static_cast<int>(ratio));

    if (use_dec_gqa8) {
      launch_pdl(qsa_gqa8_splitk_devpos_kernel<true>, dim3(num_tokens, num_kv_heads, num_splits),
                 dim3(QG8_THREADS, 1u, 1u), 0u, s, Q, Kc, Vc, scratch_sel_i32, sel_stride,
                 d_step_pos, static_cast<int>(ratio), static_cast<int>(block_topk), num_q_heads,
                 num_kv_heads, inv_sqrt_d, scratch_scores_f32);
      launch_pdl(qsa_gqa8_splitk_combine_gate_kernel, dim3(num_q_heads, num_tokens, 1u),
                 dim3(256u, 1u, 1u), 0u, s, scratch_scores_f32, G, O, num_q_heads, num_splits);
      return;
    }

    qsa_sparse_decode_attn_devpos_kernel<<<dim3(num_q_heads, num_tokens, 1u), 256, 0, s>>>(
        Q, Kc, Vc, O, identity_block_table, scratch_sel_i32, sel_stride, d_step_pos,
        static_cast<int>(ratio), static_cast<int>(block_topk), num_q_heads, num_kv_heads,
        head_dim, kv_block_size, inv_sqrt_d, num_q_heads * head_dim);
  }

  const std::uint32_t dim = num_q_heads * head_dim;
  const std::uint64_t total_vec8 = static_cast<std::uint64_t>(num_tokens) * (dim / 8u);
  const std::uint32_t ggrid = static_cast<std::uint32_t>((total_vec8 + 255ull) / 256ull);
  qsa_sigmoid_gate_inplace_vec8<<<ggrid, 256, 0, s>>>(G, O, num_tokens, dim);
}

}  // namespace glitter::sparkqwen
