// SPDX-License-Identifier: Apache-2.0
#include "kernels_sparkqwen.hpp"

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_fp8.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cfloat>
#include <cmath>

#define HC_MT_MAX 8u
#ifndef HCM_FN_U
#define HCM_FN_U 4u
#endif

#include "pdl_launch.cuh"

#include "kernels/hc_post_stage_inject.cu"
#include "kernels/hyper_connection.cu"
#include "kernels/ple.cu"
#include "kernels/qwen4exp_hc_mma.cu"
#include "kernels/qwen4exp_hc_fp8_mma.cu"

namespace glitter::sparkqwen {
namespace {

inline std::uint32_t hc_stage_split_for_gb10(std::uint32_t num_tokens) noexcept {
  // Fit (T, split) of 1024-thread blocks into one 48-SM wave (matching hyper_connection_lowrank_mma.rs).
  std::uint32_t split = 8u;
  while (split > 1u && num_tokens * split > 48u) split >>= 1;
  return split;
}

inline std::size_t hc_mma_finish_smem_bytes(std::uint32_t rank, std::uint32_t num_tokens) noexcept {
  const std::uint32_t nt = (num_tokens + 7u) / 8u;
  const std::size_t frags = static_cast<std::size_t>(rank / 16u) * nt * 32u * 16u;
  const std::size_t mix = 4ull * nt * 8u * HCM_FN_DW * sizeof(float);
  const std::size_t partials =
      static_cast<std::size_t>(HCM_FN_WK - 1u) * 4u * (HCM_FN_DW / 16u) * nt * 4u * 32u *
      sizeof(float);
  return std::max({frags, mix, partials});
}

__global__ void embed_gather_kernel(const std::uint32_t* __restrict__ tok_ids,
                                    const __nv_bfloat16* __restrict__ embed_w,
                                    __nv_bfloat16* __restrict__ out, std::uint32_t hidden_size,
                                    std::uint32_t vocab_size) {
  const std::uint32_t t = blockIdx.x;
  std::uint32_t id = tok_ids[t];
  if (id >= vocab_size) id = 0u;
  const __nv_bfloat16* src = embed_w + static_cast<std::size_t>(id) * hidden_size;
  __nv_bfloat16* dst = out + static_cast<std::size_t>(t) * hidden_size;
  for (std::uint32_t d = threadIdx.x; d < hidden_size; d += blockDim.x) {
    dst[d] = src[d];
  }
}

__global__ void embed_gather_vision_kernel(const std::uint32_t* __restrict__ tok_ids,
                                           const __nv_bfloat16* __restrict__ embed_w,
                                           const __nv_bfloat16* __restrict__ vis_feats,
                                           const std::int32_t* __restrict__ vis_map,
                                           __nv_bfloat16* __restrict__ out,
                                           std::uint32_t hidden_size, std::uint32_t vocab_size) {
  const std::uint32_t t = blockIdx.x;
  const std::int32_t vidx = (vis_map != nullptr) ? vis_map[t] : -1;
  const __nv_bfloat16* src = nullptr;
  if (vidx >= 0 && vis_feats != nullptr) {
    src = vis_feats + static_cast<std::size_t>(vidx) * hidden_size;
  } else {
    std::uint32_t id = tok_ids[t];
    if (id >= vocab_size) id = 0u;
    src = embed_w + static_cast<std::size_t>(id) * hidden_size;
  }
  __nv_bfloat16* dst = out + static_cast<std::size_t>(t) * hidden_size;
  for (std::uint32_t d = threadIdx.x; d < hidden_size; d += blockDim.x) {
    dst[d] = src[d];
  }
}

__device__ __forceinline__ float ple_e4m3_to_f32(std::uint8_t b) {
  const unsigned int e = (b >> 3) & 0xFu;
  const unsigned int m = b & 0x7u;
  float r;
  if (e == 0u) {
    r = static_cast<float>(m) * 0.001953125f;
  } else if (e == 15u && m == 7u) {
    r = 0.0f;
  } else {
    r = __int_as_float(static_cast<int>(((e + 120u) << 23) | (m << 20)));
  }
  return (b & 0x80u) ? -r : r;
}

__global__ void ple_dequant_fp8_kernel(const std::uint8_t* __restrict__ src_fp8,
                                       __nv_bfloat16* __restrict__ dst_bf16, float weight_scale,
                                       std::uint32_t n) {
  const std::uint32_t i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i < n) {
    dst_bf16[i] = __float2bfloat16_rn(ple_e4m3_to_f32(src_fp8[i]) * weight_scale);
  }
}

__global__ void ple_gather_resident_kernel(const std::uint32_t* __restrict__ row_ids,
                                           const std::uint8_t* __restrict__ table_fp8,
                                           __nv_bfloat16* __restrict__ dst_bf16, float weight_scale,
                                           std::uint32_t num_heads, std::uint32_t head_dim,
                                           std::uint64_t total_rows) {
  const std::uint32_t t = blockIdx.x;
  const std::uint32_t h = blockIdx.y;
  const std::uint32_t d = threadIdx.x;
  if (d >= head_dim) return;
  std::uint64_t r = row_ids[static_cast<std::size_t>(t) * num_heads + h];
  if (r >= total_rows) r = 0ull;
  const std::uint8_t b = table_fp8[r * head_dim + d];
  dst_bf16[(static_cast<std::size_t>(t) * num_heads + h) * head_dim + d] =
      __float2bfloat16_rn(ple_e4m3_to_f32(b) * weight_scale);
}

// Vectorized 1-warp-per-head resident PLE gather for `head_dim == 128`:
// 4 warps/CTA (128 threads), 128B coalesced FP8 read (`uint32_t` x 32 lanes) ->
// 256B coalesced BF16 write (`uint2` = 4 BF16 x 32 lanes).
__global__ void ple_gather_resident_hd128_kernel(const std::uint32_t* __restrict__ row_ids,
                                                 const std::uint8_t* __restrict__ table_fp8,
                                                 __nv_bfloat16* __restrict__ dst_bf16,
                                                 float weight_scale, std::uint32_t total_slots,
                                                 std::uint64_t total_rows) {
  atlas_pdl_enter();
  const std::uint32_t warp = threadIdx.x >> 5;
  const std::uint32_t lane = threadIdx.x & 31u;
  const std::uint32_t slot = blockIdx.x * 4u + warp;
  if (slot >= total_slots) return;
  std::uint64_t r = row_ids[slot];
  if (r >= total_rows) r = 0ull;
  const std::uint32_t packed =
      reinterpret_cast<const std::uint32_t*>(table_fp8 + r * 128ull)[lane];
  const __nv_bfloat16 b0 =
      __float2bfloat16_rn(ple_e4m3_to_f32(static_cast<std::uint8_t>(packed & 0xFFu)) * weight_scale);
  const __nv_bfloat16 b1 = __float2bfloat16_rn(
      ple_e4m3_to_f32(static_cast<std::uint8_t>((packed >> 8) & 0xFFu)) * weight_scale);
  const __nv_bfloat16 b2 = __float2bfloat16_rn(
      ple_e4m3_to_f32(static_cast<std::uint8_t>((packed >> 16) & 0xFFu)) * weight_scale);
  const __nv_bfloat16 b3 = __float2bfloat16_rn(
      ple_e4m3_to_f32(static_cast<std::uint8_t>((packed >> 24) & 0xFFu)) * weight_scale);
  const __nv_bfloat162 lo = __halves2bfloat162(b0, b1);
  const __nv_bfloat162 hi = __halves2bfloat162(b2, b3);
  uint2 out_v;
  out_v.x = *reinterpret_cast<const unsigned int*>(&lo);
  out_v.y = *reinterpret_cast<const unsigned int*>(&hi);
  reinterpret_cast<uint2*>(dst_bf16 + static_cast<std::size_t>(slot) * 128ull)[lane] = out_v;
}

// Replay `accepted_tokens` rows of `normed` into `conv_state [channels, pad]` after restoring
// the pre-verify conv_state backup (`pad = (conv_k - 1) * dilation`, matching `kernels/ple.cu`).
__global__ void ple_conv_state_advance_kernel(float* __restrict__ conv_state,
                                              const float* __restrict__ saved_normed,
                                              std::uint32_t accepted_tokens,
                                              std::uint32_t channels, std::uint32_t pad) {
  const std::uint32_t c = blockIdx.x * blockDim.x + threadIdx.x;
  if (c >= channels) return;
  float* st = conv_state + static_cast<std::size_t>(c) * pad;
  if (accepted_tokens >= pad) {
    const std::uint32_t start = accepted_tokens - pad;
    for (std::uint32_t i = 0; i < pad; ++i) {
      st[i] = saved_normed[static_cast<std::size_t>(start + i) * channels + c];
    }
  } else {
    const std::uint32_t keep = pad - accepted_tokens;
    for (std::uint32_t i = 0; i < keep; ++i) {
      st[i] = st[i + accepted_tokens];
    }
    for (std::uint32_t i = 0; i < accepted_tokens; ++i) {
      st[keep + i] = saved_normed[static_cast<std::size_t>(i) * channels + c];
    }
  }
}

// Multi-branch read-only dilated causal PLE conv matching `kernels/ple.cu:ple_conv` (`state` layout
// `[state_len, channels]`), without mutating `state`. Grid `(ceil(channels / 256), num_branches)`.
__global__ void ple_conv_varlen_readonly_kernel(const float* __restrict__ x,
                                                const float* __restrict__ gated,
                                                const __nv_bfloat16* __restrict__ weight,
                                                const float* __restrict__ state,
                                                float* __restrict__ out,
                                                const int* __restrict__ cu_seqlens,
                                                std::uint32_t num_branches,
                                                std::uint32_t channels, std::uint32_t k_size,
                                                std::uint32_t dilation) {
  const std::uint32_t c = blockIdx.x * blockDim.x + threadIdx.x;
  const std::uint32_t b = blockIdx.y;
  if (c >= channels || b >= num_branches) return;
  const std::uint32_t tok0 = static_cast<std::uint32_t>(cu_seqlens[b]);
  const std::uint32_t len = static_cast<std::uint32_t>(cu_seqlens[b + 1]) - tok0;
  const std::uint32_t state_len = (k_size - 1u) * dilation;

  for (std::uint32_t t = 0u; t < len; ++t) {
    float acc = 0.0f;
    for (std::uint32_t j = 0u; j < k_size; ++j) {
      const int back = static_cast<int>((k_size - 1u - j) * dilation);
      const int src = static_cast<int>(t) - back;
      float xv = 0.0f;
      if (src >= 0) {
        xv = x[static_cast<std::size_t>(tok0 + static_cast<std::uint32_t>(src)) * channels + c];
      } else {
        const int si = static_cast<int>(state_len) + src;
        if (si >= 0) xv = state[static_cast<std::size_t>(si) * channels + c];
      }
      acc += xv * __bfloat162float(weight[static_cast<std::size_t>(c) * k_size + j]);
    }
    const std::size_t row_off = static_cast<std::size_t>(tok0 + t) * channels + c;
    const float sig = 1.0f / (1.0f + expf(-acc));
    out[row_off] = gated[row_off] + acc * sig;
  }
}

__global__ void gather_rows_f32_kernel(const float* __restrict__ src, float* __restrict__ dst,
                                       const std::uint32_t* __restrict__ row_indices,
                                       std::uint32_t num_rows, std::uint32_t row_elems) {
  const std::uint32_t r = blockIdx.y;
  const std::uint32_t col = blockIdx.x * blockDim.x + threadIdx.x;
  if (r >= num_rows || col >= row_elems) return;
  const std::uint32_t src_r = row_indices[r];
  dst[static_cast<std::size_t>(r) * row_elems + col] =
      src[static_cast<std::size_t>(src_r) * row_elems + col];
}

__global__ void gather_rows_bf16_to_f32_kernel(const __nv_bfloat16* __restrict__ src,
                                               float* __restrict__ dst,
                                               const std::uint32_t* __restrict__ row_indices,
                                               std::uint32_t num_rows, std::uint32_t row_elems) {
  const std::uint32_t r = blockIdx.y;
  const std::uint32_t col = blockIdx.x * blockDim.x + threadIdx.x;
  if (r >= num_rows || col >= row_elems) return;
  const std::uint32_t src_r = row_indices[r];
  dst[static_cast<std::size_t>(r) * row_elems + col] =
      __bfloat162float(src[static_cast<std::size_t>(src_r) * row_elems + col]);
}

// ── Exact Single-DRAM-Pass 2-Read Threshold Top-K (k <= 64, ~100x faster than 64-pass scan!) ──

constexpr int kTopKBlocks = 64;
constexpr int kTopKMax = 64;
constexpr std::uint32_t kTopKPoolCap = 512u;

__device__ __forceinline__ bool topk_before(float va, std::uint32_t ia, float vb,
                                            std::uint32_t ib) {
  return (va > vb) || (va == vb && ia < ib);
}

__device__ __forceinline__ void block_argmax_256(float val, std::uint32_t idx, float& out_val,
                                                 std::uint32_t& out_idx) {
  __shared__ float s_wval[8];
  __shared__ std::uint32_t s_widx[8];
  const int lane = threadIdx.x & 31;
  const int warp = threadIdx.x >> 5;
#pragma unroll
  for (int off = 16; off > 0; off >>= 1) {
    const float ov = __shfl_down_sync(0xFFFFFFFFu, val, off);
    const std::uint32_t oi = __shfl_down_sync(0xFFFFFFFFu, idx, off);
    if (topk_before(ov, oi, val, idx)) {
      val = ov;
      idx = oi;
    }
  }
  if (lane == 0) {
    s_wval[warp] = val;
    s_widx[warp] = idx;
  }
  __syncthreads();
  if (warp == 0) {
    float v = (lane < 8) ? s_wval[lane] : -FLT_MAX;
    std::uint32_t id = (lane < 8) ? s_widx[lane] : 0xFFFFFFFFu;
#pragma unroll
    for (int off = 4; off > 0; off >>= 1) {
      const float ov = __shfl_down_sync(0xFFFFFFFFu, v, off);
      const std::uint32_t oi = __shfl_down_sync(0xFFFFFFFFu, id, off);
      if (topk_before(ov, oi, v, id)) {
        v = ov;
        id = oi;
      }
    }
    if (lane == 0) {
      s_wval[0] = v;
      s_widx[0] = id;
    }
  }
  __syncthreads();
  out_val = s_wval[0];
  out_idx = s_widx[0];
}

// Parallel rank-sort of `n <= kTopKPoolCap` candidates in shared memory into sorted top-`k`.
__device__ __forceinline__ void topk_rank_merge(const float* s_v, const std::uint32_t* s_i,
                                                std::uint32_t n, TopKEntry* dst, std::uint32_t k) {
  for (std::uint32_t t = threadIdx.x; t < n; t += blockDim.x) {
    const float v = s_v[t];
    const std::uint32_t id = s_i[t];
    std::uint32_t rank = 0u;
    for (std::uint32_t s = 0u; s < n; ++s) {
      const float sv = s_v[s];
      const std::uint32_t si = s_i[s];
      if (topk_before(sv, si, v, id) || (s < t && sv == v && si == id)) {
        ++rank;
      }
    }
    if (rank < k) {
      dst[rank] = TopKEntry{v, id};
    }
  }
  for (std::uint32_t r = n + threadIdx.x; r < k; r += blockDim.x) {
    dst[r] = TopKEntry{-FLT_MAX, 0xFFFFFFFFu};
  }
}

__global__ void topk_multi_pass1_fast_kernel(const __nv_bfloat16* __restrict__ logits,
                                             TopKEntry* __restrict__ block_out,
                                             std::uint32_t vocab_size, std::uint32_t k,
                                             std::uint32_t host_suppress_tok,
                                             const std::uint32_t* __restrict__ d_suppress_tok) {
  atlas_pdl_enter();
  const std::uint32_t blk = blockIdx.x;
  const std::uint32_t row = blockIdx.y;
  const std::uint32_t suppress_tok =
      (row == 0u) ? ((d_suppress_tok != nullptr) ? *d_suppress_tok : host_suppress_tok)
                  : 0xFFFFFFFFu;
  const __nv_bfloat16* row_logits = logits + static_cast<std::size_t>(row) * vocab_size;
  TopKEntry* row_out = block_out + static_cast<std::size_t>(row) * kTopKBlocks * k;

  const std::uint32_t chunk = (vocab_size + kTopKBlocks - 1u) / kTopKBlocks;
  const std::uint32_t beg = blk * chunk;
  const std::uint32_t end = min(vocab_size, beg + chunk);

  __shared__ float s_cand_v[256];
  __shared__ std::uint32_t s_cand_i[256];
  __shared__ float s_pool_v[kTopKPoolCap];
  __shared__ std::uint32_t s_pool_i[kTopKPoolCap];
  __shared__ std::uint32_t s_pool_cnt;
  __shared__ float s_tau_v;
  __shared__ std::uint32_t s_tau_i;

  // Read 1: each of the 256 threads computes its local top-1 across disjoint indices (~15 elems).
  float best_v = -FLT_MAX;
  std::uint32_t best_i = 0xFFFFFFFFu;
  for (std::uint32_t i = beg + threadIdx.x; i < end; i += 256u) {
    if (i == suppress_tok) continue;
    const float v = __bfloat162float(row_logits[i]);
    if (!isnan(v) && topk_before(v, i, best_v, best_i)) {
      best_v = v;
      best_i = i;
    }
  }
  s_cand_v[threadIdx.x] = best_v;
  s_cand_i[threadIdx.x] = best_i;
  if (threadIdx.x == 0u) {
    s_tau_v = -FLT_MAX;
    s_tau_i = 0xFFFFFFFFu;
    s_pool_cnt = 0u;
  }
  __syncthreads();

  // Exact k-th largest among the 256 disjoint thread maxima -> guaranteed lower bound on top-k!
  std::uint32_t my_rank = 0u;
  for (std::uint32_t s = 0u; s < 256u; ++s) {
    const float sv = s_cand_v[s];
    const std::uint32_t si = s_cand_i[s];
    if (topk_before(sv, si, best_v, best_i) || (s < threadIdx.x && sv == best_v && si == best_i)) {
      ++my_rank;
    }
  }
  if (my_rank == k - 1u) {
    s_tau_v = best_v;
    s_tau_i = best_i;
  }
  __syncthreads();

  const float tau_v = s_tau_v;
  const std::uint32_t tau_i = s_tau_i;

  // Read 2 (7.7 KB slice -> 100% L1 hit!): collect every candidate >= tau into shared pool.
  for (std::uint32_t i = beg + threadIdx.x; i < end; i += 256u) {
    if (i == suppress_tok) continue;
    const float v = __bfloat162float(row_logits[i]);
    if (!isnan(v) && (topk_before(v, i, tau_v, tau_i) || (v == tau_v && i == tau_i))) {
      const std::uint32_t slot = atomicAdd(&s_pool_cnt, 1u);
      if (slot < kTopKPoolCap) {
        s_pool_v[slot] = v;
        s_pool_i[slot] = i;
      }
    }
  }
  __syncthreads();

  if (s_pool_cnt <= kTopKPoolCap) {
    topk_rank_merge(s_pool_v, s_pool_i, s_pool_cnt, row_out + blk * k, k);
    return;
  }

  // Degenerate tie-flood fallback (>512 elements tied at tau): exact k-pass extraction.
  __shared__ std::uint32_t s_picked[kTopKMax];
  for (std::uint32_t pass = 0u; pass < k; ++pass) {
    float bv = -FLT_MAX;
    std::uint32_t bi = 0xFFFFFFFFu;
    for (std::uint32_t i = beg + threadIdx.x; i < end; i += 256u) {
      if (i == suppress_tok) continue;
      bool used = false;
      for (std::uint32_t p = 0u; p < pass; ++p) {
        if (s_picked[p] == i) {
          used = true;
          break;
        }
      }
      if (used) continue;
      const float v = __bfloat162float(row_logits[i]);
      if (!isnan(v) && topk_before(v, i, bv, bi)) {
        bv = v;
        bi = i;
      }
    }
    float mv = -FLT_MAX;
    std::uint32_t mi = 0xFFFFFFFFu;
    block_argmax_256(bv, bi, mv, mi);
    if (threadIdx.x == 0u) {
      s_picked[pass] = mi;
      row_out[blk * k + pass] = TopKEntry{mv, mi};
    }
    __syncthreads();
  }
}

__global__ void topk_multi_pass2_fast_kernel(const TopKEntry* __restrict__ block_in,
                                             TopKEntry* __restrict__ out, std::uint32_t per_row_in,
                                             std::uint32_t k) {
  atlas_pdl_enter();
  const std::uint32_t row = blockIdx.x;
  const TopKEntry* row_in = block_in + static_cast<std::size_t>(row) * per_row_in;
  TopKEntry* row_out = out + static_cast<std::size_t>(row) * k;

  __shared__ float s_cand_v[256];
  __shared__ std::uint32_t s_cand_i[256];
  __shared__ float s_pool_v[kTopKPoolCap];
  __shared__ std::uint32_t s_pool_i[kTopKPoolCap];
  __shared__ std::uint32_t s_pool_cnt;
  __shared__ float s_tau_v;
  __shared__ std::uint32_t s_tau_i;

  float best_v = -FLT_MAX;
  std::uint32_t best_i = 0xFFFFFFFFu;
  for (std::uint32_t j = threadIdx.x; j < per_row_in; j += 256u) {
    const TopKEntry e = row_in[j];
    if (e.idx != 0xFFFFFFFFu && topk_before(e.val, e.idx, best_v, best_i)) {
      best_v = e.val;
      best_i = e.idx;
    }
  }
  s_cand_v[threadIdx.x] = best_v;
  s_cand_i[threadIdx.x] = best_i;
  if (threadIdx.x == 0u) {
    s_tau_v = -FLT_MAX;
    s_tau_i = 0xFFFFFFFFu;
    s_pool_cnt = 0u;
  }
  __syncthreads();

  std::uint32_t my_rank = 0u;
  for (std::uint32_t s = 0u; s < 256u; ++s) {
    const float sv = s_cand_v[s];
    const std::uint32_t si = s_cand_i[s];
    if (topk_before(sv, si, best_v, best_i) || (s < threadIdx.x && sv == best_v && si == best_i)) {
      ++my_rank;
    }
  }
  if (my_rank == k - 1u) {
    s_tau_v = best_v;
    s_tau_i = best_i;
  }
  __syncthreads();

  const float tau_v = s_tau_v;
  const std::uint32_t tau_i = s_tau_i;
  for (std::uint32_t j = threadIdx.x; j < per_row_in; j += 256u) {
    const TopKEntry e = row_in[j];
    if (e.idx != 0xFFFFFFFFu &&
        (topk_before(e.val, e.idx, tau_v, tau_i) || (e.val == tau_v && e.idx == tau_i))) {
      const std::uint32_t slot = atomicAdd(&s_pool_cnt, 1u);
      if (slot < kTopKPoolCap) {
        s_pool_v[slot] = e.val;
        s_pool_i[slot] = e.idx;
      }
    }
  }
  __syncthreads();

  if (s_pool_cnt <= kTopKPoolCap) {
    topk_rank_merge(s_pool_v, s_pool_i, s_pool_cnt, row_out, k);
    return;
  }

  __shared__ std::uint32_t s_picked[kTopKMax];
  for (std::uint32_t pass = 0u; pass < k; ++pass) {
    float bv = -FLT_MAX;
    std::uint32_t bi = 0xFFFFFFFFu;
    for (std::uint32_t j = threadIdx.x; j < per_row_in; j += 256u) {
      const TopKEntry e = row_in[j];
      if (e.idx == 0xFFFFFFFFu) continue;
      bool used = false;
      for (std::uint32_t p = 0u; p < pass; ++p) {
        if (s_picked[p] == e.idx) {
          used = true;
          break;
        }
      }
      if (used) continue;
      if (topk_before(e.val, e.idx, bv, bi)) {
        bv = e.val;
        bi = e.idx;
      }
    }
    float mv = -FLT_MAX;
    std::uint32_t mi = 0xFFFFFFFFu;
    block_argmax_256(bv, bi, mv, mi);
    if (threadIdx.x == 0u) {
      s_picked[pass] = mi;
      row_out[pass] = TopKEntry{mv, mi};
    }
    __syncthreads();
  }
}

__global__ void hc_post_inplace_kernel(const __nv_bfloat16* __restrict__ block_out,
                                       float* __restrict__ streams,
                                       const float* __restrict__ inj, std::uint32_t hidden_size,
                                       std::uint32_t hc_mult) {
  const std::uint32_t t = blockIdx.x;
  const std::uint32_t tid = threadIdx.x;
  const __nv_bfloat16* x = block_out + static_cast<std::size_t>(t) * hidden_size;
  float* st = streams + static_cast<std::size_t>(t) * hc_mult * hidden_size;
  const float* w = inj + static_cast<std::size_t>(t) * hc_mult;

  float wv[QHC_MAX_MULT];
  for (std::uint32_t s = 0; s < hc_mult; ++s) wv[s] = w[s];
  for (std::uint32_t d = tid; d < hidden_size; d += QHC_BLOCK) {
    const float xd = __bfloat162float(x[d]);
    for (std::uint32_t s = 0; s < hc_mult; ++s) {
      st[static_cast<std::size_t>(s) * hidden_size + d] += xd * wv[s];
    }
  }
}

}  // namespace

void launch_embed_gather(const std::uint32_t* d_tok_ids, const void* embed_w_bf16,
                         void* out_bf16, std::uint32_t num_tokens, std::uint32_t hidden_size,
                         std::uint32_t vocab_size, void* stream) {
  if (num_tokens == 0) return;
  auto s = static_cast<cudaStream_t>(stream);
  embed_gather_kernel<<<num_tokens, 256, 0, s>>>(
      d_tok_ids, static_cast<const __nv_bfloat16*>(embed_w_bf16),
      static_cast<__nv_bfloat16*>(out_bf16), hidden_size, vocab_size);
}

void launch_embed_gather_with_vision(const std::uint32_t* d_tok_ids, const void* embed_w_bf16,
                                     const void* vis_feats_bf16, const std::int32_t* d_vis_map,
                                     void* out_bf16, std::uint32_t num_tokens,
                                     std::uint32_t hidden_size, std::uint32_t vocab_size,
                                     void* stream) {
  if (num_tokens == 0) return;
  if (vis_feats_bf16 == nullptr || d_vis_map == nullptr) {
    launch_embed_gather(d_tok_ids, embed_w_bf16, out_bf16, num_tokens, hidden_size, vocab_size,
                        stream);
    return;
  }
  auto s = static_cast<cudaStream_t>(stream);
  embed_gather_vision_kernel<<<num_tokens, 256, 0, s>>>(
      d_tok_ids, static_cast<const __nv_bfloat16*>(embed_w_bf16),
      static_cast<const __nv_bfloat16*>(vis_feats_bf16), d_vis_map,
      static_cast<__nv_bfloat16*>(out_bf16), hidden_size, vocab_size);
}

void launch_hc_expand(const void* hidden_bf16, float* streams_f32, std::uint32_t num_tokens,
                      std::uint32_t hidden_size, std::uint32_t hc_mult, void* stream) {
  if (num_tokens == 0) return;
  auto s = static_cast<cudaStream_t>(stream);
  hc_expand<<<num_tokens, QHC_BLOCK, 0, s>>>(static_cast<const __nv_bfloat16*>(hidden_bf16),
                                             streams_f32, hidden_size, hc_mult);
}

void launch_hc_post_stage_vec(const void* block_out_bf16, float* streams_f32,
                              const float* inj_in_f32, const float* next_hc_norm_w_f32,
                              float* next_normed_f32, std::uint32_t num_tokens,
                              std::uint32_t hidden_size, std::uint32_t hc_mult, float eps,
                              void* stream) {
  if (num_tokens == 0) return;
  auto s = static_cast<cudaStream_t>(stream);
  const std::uint32_t hc_dim = hc_mult * hidden_size;
  if (hc_mult <= QHC_MAX_MULT && (hidden_size % 4u == 0u) &&
      (hc_dim % (4u * HC_V_STAGE_SPLIT) == 0u)) {
    if (num_tokens <= 2u) {
      launch_pdl(hc_post_stage_vec, dim3(num_tokens, HC_V_STAGE_SPLIT, 1u),
                 dim3(QHC_WBLOCK, 1u, 1u), 0u, s, static_cast<const __nv_bfloat16*>(block_out_bf16),
                 streams_f32, inj_in_f32, next_hc_norm_w_f32, next_normed_f32, hidden_size, hc_mult,
                 eps);
    } else if (num_tokens <= 12u) {
      hc_post_stage_vec_4blk<<<dim3(num_tokens, 4u, 1u), dim3(QHC_WBLOCK, 1u, 1u), 0u, s>>>(
          static_cast<const __nv_bfloat16*>(block_out_bf16), streams_f32, inj_in_f32,
          next_hc_norm_w_f32, next_normed_f32, hidden_size, hc_mult, eps);
    } else {
      launch_pdl(hc_post_stage_vec_1blk, dim3(num_tokens, 1u, 1u), dim3(QHC_WBLOCK, 1u, 1u), 0u, s,
                 static_cast<const __nv_bfloat16*>(block_out_bf16), streams_f32, inj_in_f32,
                 next_hc_norm_w_f32, next_normed_f32, hidden_size, hc_mult, eps);
    }
    return;
  }
  launch_hc_post(block_out_bf16, streams_f32, inj_in_f32, num_tokens, hidden_size, hc_mult, stream);
  hc_pre_stage<<<num_tokens, 256, 0, s>>>(streams_f32, next_hc_norm_w_f32, next_normed_f32,
                                          hidden_size, hc_mult, eps);
}

void launch_hc_transpose_bf16(const void* up_w_transposed_bf16, void* up_wt_bf16,
                              std::uint32_t rank, std::uint32_t hc_dim, void* stream) {
  if (rank == 0 || hc_dim == 0) return;
  auto s = static_cast<cudaStream_t>(stream);
  hc_transpose_bf16<<<dim3((hc_dim + 31u) / 32u, (rank + 31u) / 32u, 1u), dim3(32, 32, 1), 0, s>>>(
      static_cast<const __nv_bfloat16*>(up_w_transposed_bf16),
      static_cast<__nv_bfloat16*>(up_wt_bf16), rank, hc_dim);
}

void launch_hc_quant_decode_fp8(const void* down_w_bf16, const void* up_w_transposed_bf16,
                                std::uint8_t* down_fp8, std::uint16_t* down_s,
                                std::uint8_t* up_fp8, float* up_s, std::uint32_t hidden_size,
                                std::uint32_t hc_mult, std::uint32_t rank, void* stream) {
  if (hidden_size == 0 || hc_mult != 4u || rank == 0) return;
  auto s = static_cast<cudaStream_t>(stream);
  const std::uint32_t hc_dim = hc_mult * hidden_size;
  hc_quant_down_blk32_fp8<<<dim3(rank, hc_dim >> 5, 1u), 32u, 0, s>>>(
      static_cast<const __nv_bfloat16*>(down_w_bf16), down_fp8, down_s, rank, hc_dim);
  hc_quant_up_blk32x4_fp8<<<dim3(rank, hidden_size >> 5, 1u), 128u, 0, s>>>(
      static_cast<const __nv_bfloat16*>(up_w_transposed_bf16), up_fp8, up_s, rank, hidden_size);
}

void launch_hc_quant_prefill_mx8(const void* down_w_bf16, const void* up_w_transposed_bf16,
                                 void* tmp_up_wt_bf16, std::uint8_t* down_mx_w,
                                 std::uint8_t* down_mx_sf, std::uint8_t* up_wt_fp8,
                                 float* up_wt_scale, std::uint32_t hidden_size,
                                 std::uint32_t hc_mult, std::uint32_t rank, void* stream) {
  if (hidden_size == 0 || hc_mult == 0 || rank == 0) return;
  auto s = static_cast<cudaStream_t>(stream);
  const std::uint32_t hc_dim = hc_mult * hidden_size;
  launch_mxfp8_quant_act_bf16(down_w_bf16, down_mx_w, down_mx_sf, rank, hc_dim, stream);
  launch_hc_transpose_bf16(up_w_transposed_bf16, tmp_up_wt_bf16, rank, hc_dim, stream);
  hc_quant_up_row_fp8<<<hc_dim, 32u, 0, s>>>(static_cast<const __nv_bfloat16*>(tmp_up_wt_bf16),
                                             up_wt_fp8, up_wt_scale, hc_dim, rank);
}

void launch_hc_f32_to_bf16(const float* src_f32, void* dst_bf16, std::uint32_t num_elems,
                           void* stream) {
  if (num_elems == 0) return;
  auto s = static_cast<cudaStream_t>(stream);
  const std::uint32_t n_vec4 = num_elems / 4u;
  hc_f32_to_bf16<<<(n_vec4 + 255u) / 256u, 256u, 0, s>>>(
      src_f32, static_cast<__nv_bfloat16*>(dst_bf16), n_vec4);
}

void launch_hc_bf16_to_f32(const void* src_bf16, float* dst_f32, std::uint32_t num_elems,
                           void* stream) {
  if (num_elems == 0) return;
  auto s = static_cast<cudaStream_t>(stream);
  const std::uint32_t n_vec4 = num_elems / 4u;
  hc_bf16_to_f32<<<(n_vec4 + 255u) / 256u, 256u, 0, s>>>(
      static_cast<const __nv_bfloat16*>(src_bf16), dst_f32, n_vec4);
}

void launch_hc_post_bf16_hw(const void* block_out_bf16, void* streams_bf16, const float* inj_f32,
                            std::uint32_t num_tokens, std::uint32_t hidden_size,
                            std::uint32_t hc_mult, void* stream) {
  if (num_tokens == 0) return;
  auto s = static_cast<cudaStream_t>(stream);
  hc_post_bf16_hw_h2048<<<num_tokens, 256u, 0, s>>>(
      static_cast<const __nv_bfloat16*>(block_out_bf16),
      static_cast<const __nv_bfloat16*>(streams_bf16), inj_f32,
      static_cast<__nv_bfloat16*>(streams_bf16), hidden_size, hc_mult);
}

void launch_hc_post_stage_inject_mx8(const void* block_out_bf16, void* streams_ptr,
                                     bool streams_is_bf16, const float* inj_in_f32,
                                     const float* next_hc_norm_w_f32,
                                     const void* next_inject_w_bf16, std::uint8_t* normed_q,
                                     std::uint8_t* normed_sf, float* next_inj_out_f32,
                                     std::uint32_t num_tokens, std::uint32_t hidden_size,
                                     std::uint32_t hc_mult, float eps, void* stream) {
  if (num_tokens == 0) return;
  auto s = static_cast<cudaStream_t>(stream);
  if (streams_is_bf16) {
    hc_post_stage_inject_bf16_hw_h2048_mx<<<num_tokens, 256u, 0, s>>>(
        static_cast<const __nv_bfloat16*>(block_out_bf16),
        static_cast<__nv_bfloat16*>(streams_ptr), inj_in_f32, next_hc_norm_w_f32,
        static_cast<const __nv_bfloat16*>(next_inject_w_bf16), normed_q, normed_sf,
        next_inj_out_f32, hidden_size, hc_mult, eps);
  } else {
    hc_post_stage_inject_f32_h2048_mx<<<num_tokens, 256u, 0, s>>>(
        static_cast<const __nv_bfloat16*>(block_out_bf16), static_cast<float*>(streams_ptr),
        inj_in_f32, next_hc_norm_w_f32, static_cast<const __nv_bfloat16*>(next_inject_w_bf16),
        normed_q, normed_sf, next_inj_out_f32, hidden_size, hc_mult, eps);
  }
}

void launch_hc_pre_collapse(const void* streams_ptr, const float* hc_norm_w_f32,
                            const void* down_w_bf16, const void* up_w_transposed_bf16,
                            const void* inject_w_bf16, void* y_out_bf16, float* inj_out_f32,
                            float* hc_normed_f32, float* hc_low_f32, void* hc_up_wt_bf16,
                            void* hc_inj_pre_bf16, std::uint32_t num_tokens,
                            std::uint32_t hidden_size, std::uint32_t hc_mult, std::uint32_t rank,
                            float eps, void* stream, bool already_staged, std::uint8_t* y_mx_q,
                            std::uint8_t* y_mx_sf, const void* pretransposed_up_wt_bf16,
                            const HcFp8Views* fp8, bool streams_is_bf16, std::uint8_t* normed_q,
                            std::uint8_t* normed_sf) {
  if (num_tokens == 0) return;
  auto s = static_cast<cudaStream_t>(stream);
  const auto* streams_f32 = static_cast<const float*>(streams_ptr);
  const std::uint32_t hc_dim = hc_mult * hidden_size;
  const float inv_hc = 1.0f / static_cast<float>(hc_mult);

  // Fast decode/verify Tensor-Core mHC collapse (`hc_pre_stage_vec` + `hc_mma_down[_fp8]` + `hc_mma_finish[_fp8]`)!
  const bool mma_fits = !streams_is_bf16 && (num_tokens <= HCM_MAX_T) && (hc_mult == 4u) &&
                        ((hc_dim % (32u * HCM_DN_CL * HCM_DN_WK * HCM_DN_U)) == 0u) &&
                        ((rank % (16u * HCM_FN_WK * HCM_FN_U)) == 0u) &&
                        ((hidden_size % HCM_FN_DW) == 0u) &&
                        (y_mx_q == nullptr && y_mx_sf == nullptr);
  if (mma_fits) {
    if (!already_staged) {
      const std::uint32_t split = hc_stage_split_for_gb10(num_tokens);
      launch_pdl(hc_pre_stage_vec, dim3(num_tokens, split, 1u), dim3(QHC_WBLOCK, 1u, 1u), 0u, s,
                 streams_f32, hc_norm_w_f32, hc_normed_f32, hidden_size, hc_mult, eps);
    }
    const bool has_inj = (inject_w_bf16 != nullptr && inj_out_f32 != nullptr);
    const std::uint32_t rows = rank + (has_inj ? hc_mult : 0u);
    const std::uint32_t m16_tiles = (rows + 15u) / 16u;
    const std::uint32_t dn_gx = (m16_tiles + HCM_DN_WM - 1u) / HCM_DN_WM;
    const std::size_t fin_smem = hc_mma_finish_smem_bytes(rank, num_tokens);
    const bool use_fp8_mma = (fp8 != nullptr && fp8->down_fp8 != nullptr && fp8->down_s != nullptr &&
                              fp8->up_fp8 != nullptr && fp8->up_s != nullptr);
    static const bool allow_fin_cl3 = []() {
      const char* e = std::getenv("GLITTER_SPARKQWEN_HC_FIN_CL3");
      return !(e && std::strcmp(e, "0") == 0);
    }();
    if (use_fp8_mma) {
      launch_pdl(hc_mma_down_fp8, dim3(dn_gx, HCM_DN_CL, 1u),
                 dim3(32u * HCM_DN_WM * HCM_DN_WK, 1u, 1u), 0u, s, hc_normed_f32, fp8->down_fp8,
                 fp8->down_s, has_inj ? static_cast<const __nv_bfloat16*>(inject_w_bf16) : nullptr,
                 hc_low_f32, has_inj ? inj_out_f32 : nullptr, hidden_size, hc_mult, rank,
                 num_tokens);
      if (allow_fin_cl3 && hidden_size == 2048u && rank >= 48u) {
        const std::uint32_t nt = (num_tokens + 7u) / 8u;
        const std::uint32_t nks_max = ((rank / 16u) + 2u) / 3u;
        const std::size_t cl3_smem = std::max<std::size_t>(
            static_cast<std::size_t>(nks_max) * nt * 32u * 16u,
            static_cast<std::size_t>(4u) * nt * 8u * HCM_FN_DW * 4u);
        // Plain launch (NO PDL): launching a 3-CTA cluster kernel under PDL incurs a +24.8 us
        // hardware stall per collapse on GB10 (Wave 5E-1 finding: ~2 ms/step across 81 collapses).
        hc_mma_finish_fp8_cl3<<<dim3(hidden_size / HCM_FN_DW, 3u, 1u), dim3(128u, 1u, 1u), cl3_smem,
                                s>>>(hc_normed_f32, hc_low_f32, fp8->up_fp8, fp8->up_s,
                                     static_cast<__nv_bfloat16*>(y_out_bf16), hidden_size, rank,
                                     num_tokens);
      } else {
        launch_pdl(hc_mma_finish_fp8, dim3(hidden_size / HCM_FN_DW, 1u, 1u),
                   dim3(128u * HCM_FN_WK, 1u, 1u), fin_smem, s, hc_normed_f32, hc_low_f32,
                   fp8->up_fp8, fp8->up_s, static_cast<__nv_bfloat16*>(y_out_bf16), hidden_size,
                   rank, num_tokens);
      }
    } else {
      launch_pdl(hc_mma_down, dim3(dn_gx, HCM_DN_CL, 1u),
                 dim3(32u * HCM_DN_WM * HCM_DN_WK, 1u, 1u), 0u, s, hc_normed_f32,
                 static_cast<const __nv_bfloat16*>(down_w_bf16),
                 has_inj ? static_cast<const __nv_bfloat16*>(inject_w_bf16) : nullptr, hc_low_f32,
                 has_inj ? inj_out_f32 : nullptr, hidden_size, hc_mult, rank, num_tokens);
      launch_pdl(hc_mma_finish, dim3(hidden_size / HCM_FN_DW, 1u, 1u),
                 dim3(128u * HCM_FN_WK, 1u, 1u), fin_smem, s, hc_normed_f32, hc_low_f32,
                 static_cast<const __nv_bfloat16*>(up_w_transposed_bf16),
                 static_cast<__nv_bfloat16*>(y_out_bf16), hidden_size, rank, num_tokens);
    }
    return;
  }

  if (!streams_is_bf16 && num_tokens <= HC_MT_MAX && hc_mult == 4u && y_mx_q == nullptr) {
    // Fallback FP32 token-fused split collapse for small/non-2048 shapes (e.g. unit tests).
    if (!already_staged) {
      hc_pre_stage<<<num_tokens, 256, 0, s>>>(streams_f32, hc_norm_w_f32, hc_normed_f32, hidden_size,
                                              hc_mult, eps);
    }
    hc_pre_down_mt<<<(rank + 7u) / 8u, 256, 0, s>>>(
        hc_normed_f32, static_cast<const __nv_bfloat16*>(down_w_bf16), hc_low_f32, hidden_size,
        hc_mult, rank, num_tokens);
    const std::size_t smem = static_cast<std::size_t>(num_tokens) * rank * sizeof(float);
    hc_pre_finish_x4_mt<<<(hidden_size + 31u) / 32u, 128, smem, s>>>(
        hc_normed_f32, hc_low_f32, static_cast<const __nv_bfloat16*>(up_w_transposed_bf16),
        static_cast<const __nv_bfloat16*>(inject_w_bf16),
        static_cast<__nv_bfloat16*>(y_out_bf16), inj_out_f32, hidden_size, hc_mult, rank,
        num_tokens);
    return;
  }

  // Wave 2E MXFP8/FP8 prefill collapse path (200 TFLOPS W8A8 down + FP8 up_mix + MXFP8 normed).
  const bool use_mx8_pf =
      (fp8 != nullptr && fp8->down_mx_w != nullptr && fp8->down_mx_sf != nullptr &&
       fp8->up_wt_fp8 != nullptr && fp8->up_wt_scale != nullptr && normed_q != nullptr &&
       normed_sf != nullptr && hidden_size == 2048u && hc_mult == 4u &&
       (hidden_size % HUM_BD == 0u) && (rank % HUM8_BK == 0u));
  if (use_mx8_pf) {
    if (!already_staged) {
      if (streams_is_bf16) {
        hc_pre_stage_bf16_hw_h2048_mx<<<num_tokens, 256u, 0, s>>>(
            static_cast<const __nv_bfloat16*>(streams_ptr), hc_norm_w_f32,
            static_cast<const __nv_bfloat16*>(inject_w_bf16), normed_q, normed_sf, inj_out_f32,
            hidden_size, hc_mult, eps);
      } else {
        hc_pre_stage_f32_h2048_mx<<<num_tokens, 256u, 0, s>>>(
            streams_f32, hc_norm_w_f32, static_cast<const __nv_bfloat16*>(inject_w_bf16), normed_q,
            normed_sf, inj_out_f32, hidden_size, hc_mult, eps);
      }
    }
    auto* low_bytes = reinterpret_cast<std::uint8_t*>(hc_low_f32);
    auto* low_bf16 = reinterpret_cast<__nv_bfloat16*>(low_bytes);
    const std::size_t off_fp8 =
        (static_cast<std::size_t>(num_tokens) * rank * 2u + 255u) & ~std::size_t(255u);
    auto* low_fp8 = low_bytes + off_fp8;
    const std::size_t off_sc =
        (off_fp8 + static_cast<std::size_t>(num_tokens) * rank + 255u) & ~std::size_t(255u);
    auto* low_scale = reinterpret_cast<float*>(low_bytes + off_sc);

    if (launch_mxfp8_w8a8_gemm(normed_q, normed_sf, fp8->down_mx_w, fp8->down_mx_sf, low_bf16,
                               num_tokens, rank, hc_dim, stream)) {
      hc_silu_scale_fp8<<<num_tokens, 32u, 0, s>>>(low_bf16, low_fp8, low_scale, num_tokens, rank,
                                                   inv_hc);
      dim3 grid(hidden_size / HUM_BD, (num_tokens + HUM_BM - 1u) / HUM_BM, 1u);
      if (y_mx_q != nullptr && y_mx_sf != nullptr && (hidden_size % 32u == 0u)) {
        const std::uint32_t inner_pad = ((hidden_size / 32u) + 3u) & ~3u;
        hc_up_mix_fp8_nt_mx<<<grid, 256u, 0, s>>>(
            low_fp8, low_scale, fp8->up_wt_fp8, fp8->up_wt_scale, normed_q, normed_sf,
            static_cast<__nv_bfloat16*>(y_out_bf16), y_mx_q, y_mx_sf, num_tokens, hidden_size, rank,
            inv_hc, inner_pad);
      } else {
        hc_up_mix_fp8_nt<<<grid, 256u, 0, s>>>(
            low_fp8, low_scale, fp8->up_wt_fp8, fp8->up_wt_scale, normed_q, normed_sf,
            static_cast<__nv_bfloat16*>(y_out_bf16), num_tokens, hidden_size, rank, inv_hc);
      }
      return;
    }
  }

  // Prefill BF16 tensor-core GEMM collapse fallback.
  auto* normed_bf16 = reinterpret_cast<__nv_bfloat16*>(hc_normed_f32);
  auto* low_bf16 = reinterpret_cast<__nv_bfloat16*>(hc_low_f32);
  if (!already_staged) {
    hc_pre_stage_bf16<<<num_tokens, 256, 0, s>>>(streams_f32, hc_norm_w_f32, normed_bf16,
                                                 hidden_size, hc_mult, eps);
  }
  launch_bf16_linear(normed_bf16, down_w_bf16, low_bf16, num_tokens, rank, hc_dim, stream);
  const std::uint32_t low_elems = num_tokens * rank;
  hc_silu_scale<<<(low_elems + 255u) / 256u, 256, 0, s>>>(low_bf16, low_elems, inv_hc);

  const __nv_bfloat16* up_wt_src = static_cast<const __nv_bfloat16*>(pretransposed_up_wt_bf16);
  if (up_wt_src == nullptr) {
    hc_transpose_bf16<<<dim3((hc_dim + 31u) / 32u, (rank + 31u) / 32u, 1u), dim3(32, 32, 1), 0, s>>>(
        static_cast<const __nv_bfloat16*>(up_w_transposed_bf16),
        static_cast<__nv_bfloat16*>(hc_up_wt_bf16), rank, hc_dim);
    up_wt_src = static_cast<const __nv_bfloat16*>(hc_up_wt_bf16);
  }

  __nv_bfloat16* inj_pre = nullptr;
  if (!already_staged && inject_w_bf16 != nullptr) {
    inj_pre = static_cast<__nv_bfloat16*>(hc_inj_pre_bf16);
    launch_bf16_linear(normed_bf16, inject_w_bf16, inj_pre, num_tokens, hc_mult, hc_dim, stream);
  }

  if (hc_mult == 4u && (hidden_size % HUM_BD == 0u) && (rank % HUM_BK == 0u)) {
    dim3 grid(hidden_size / HUM_BD, (num_tokens + HUM_BM - 1u) / HUM_BM, 1u);
    if (y_mx_q != nullptr && y_mx_sf != nullptr && (hidden_size % 32u == 0u)) {
      const std::uint32_t inner_pad = ((hidden_size / 32u) + 3u) & ~3u;
      hc_up_mix_bf16_nt_mx<<<grid, 256, 0, s>>>(
          low_bf16, up_wt_src, normed_bf16, inj_pre,
          static_cast<__nv_bfloat16*>(y_out_bf16), already_staged ? nullptr : inj_out_f32, y_mx_q,
          y_mx_sf, num_tokens, hidden_size, rank, inv_hc, inner_pad);
    } else {
      hc_up_mix_bf16_nt<<<grid, 256, 0, s>>>(
          low_bf16, up_wt_src, normed_bf16, inj_pre,
          static_cast<__nv_bfloat16*>(y_out_bf16), already_staged ? nullptr : inj_out_f32,
          num_tokens, hidden_size, rank, inv_hc);
    }
  } else {
    hc_pre_stage<<<num_tokens, 256, 0, s>>>(streams_f32, hc_norm_w_f32, hc_normed_f32, hidden_size,
                                            hc_mult, eps);
    hc_pre_down<<<dim3(num_tokens, 1u, 1u), 256, static_cast<std::size_t>(hc_dim) * sizeof(float),
                  s>>>(hc_normed_f32, static_cast<const __nv_bfloat16*>(down_w_bf16), hc_low_f32,
                       hidden_size, hc_mult, rank, num_tokens);
    hc_pre_finish<<<dim3(num_tokens, 1u, 1u), 256, static_cast<std::size_t>(rank) * sizeof(float),
                    s>>>(hc_normed_f32, hc_low_f32,
                         static_cast<const __nv_bfloat16*>(up_w_transposed_bf16),
                         static_cast<const __nv_bfloat16*>(inject_w_bf16),
                         static_cast<__nv_bfloat16*>(y_out_bf16), inj_out_f32, hidden_size,
                         hc_mult, rank);
  }
}

void launch_hc_post(const void* block_out_bf16, float* streams_f32, const float* inj_f32,
                    std::uint32_t num_tokens, std::uint32_t hidden_size, std::uint32_t hc_mult,
                    void* stream) {
  if (num_tokens == 0) return;
  auto s = static_cast<cudaStream_t>(stream);
  if ((hidden_size % 4u) == 0u) {
    constexpr std::uint32_t kPostBlock = 64u;
    const std::uint32_t gy = (hidden_size + 4u * kPostBlock - 1u) / (4u * kPostBlock);
    launch_pdl(hc_post_vec, dim3(num_tokens, gy, 1u), dim3(kPostBlock, 1u, 1u), 0u, s,
               static_cast<const __nv_bfloat16*>(block_out_bf16), streams_f32, inj_f32, streams_f32,
               hidden_size, hc_mult);
    return;
  }
  hc_post_inplace_kernel<<<num_tokens, QHC_BLOCK, 0, s>>>(
      static_cast<const __nv_bfloat16*>(block_out_bf16), streams_f32, inj_f32, hidden_size,
      hc_mult);
}

void launch_hc_post_stage_inject_bf16(const void* block_out_bf16, float* streams_f32,
                                      const float* inj_in_f32, const float* next_hc_norm_w_f32,
                                      const void* next_inject_w_bf16, void* next_normed_bf16,
                                      float* next_inj_out_f32, std::uint32_t num_tokens,
                                      std::uint32_t hidden_size, std::uint32_t hc_mult, float eps,
                                      void* stream) {
  if (num_tokens == 0) return;
  auto s = static_cast<cudaStream_t>(stream);
  hc_post_stage_inject_bf16<<<num_tokens, 256, 0, s>>>(
      static_cast<const __nv_bfloat16*>(block_out_bf16), streams_f32, inj_in_f32,
      next_hc_norm_w_f32, static_cast<const __nv_bfloat16*>(next_inject_w_bf16),
      static_cast<__nv_bfloat16*>(next_normed_bf16), next_inj_out_f32, hidden_size, hc_mult, eps);
}

void launch_ple_dequant_fp8_to_bf16(const std::uint8_t* d_fp8, void* d_bf16, float weight_scale,
                                    std::uint32_t num_elems, void* stream) {
  if (num_elems == 0) return;
  auto s = static_cast<cudaStream_t>(stream);
  ple_dequant_fp8_kernel<<<(num_elems + 255u) / 256u, 256, 0, s>>>(
      d_fp8, static_cast<__nv_bfloat16*>(d_bf16), weight_scale, num_elems);
}

void launch_ple_gather_resident_bf16(const std::uint32_t* d_row_ids, const std::uint8_t* d_table,
                                     void* d_bf16, float weight_scale, std::uint32_t num_tokens,
                                     std::uint32_t num_heads, std::uint32_t head_dim,
                                     std::uint64_t total_rows, void* stream) {
  if (num_tokens == 0 || num_heads == 0 || head_dim == 0) return;
  auto s = static_cast<cudaStream_t>(stream);
  if (head_dim == 128u) {
    const std::uint32_t total_slots = num_tokens * num_heads;
    const std::uint32_t grid = (total_slots + 3u) / 4u;
    launch_pdl(ple_gather_resident_hd128_kernel, dim3(grid, 1u, 1u), dim3(128u, 1u, 1u), 0u, s,
               d_row_ids, d_table, static_cast<__nv_bfloat16*>(d_bf16), weight_scale, total_slots,
               total_rows);
    return;
  }
  dim3 grid(num_tokens, num_heads, 1u);
  ple_gather_resident_kernel<<<grid, head_dim, 0, s>>>(
      d_row_ids, d_table, static_cast<__nv_bfloat16*>(d_bf16), weight_scale, num_heads, head_dim,
      total_rows);
}

void launch_ple_gate_conv_add(float* hidden_f32, const void* key_bf16, const void* value_bf16,
                              const float* norm_query_w_f32, const float* norm_key_w_f32,
                              const float* norm_conv_w_f32, const void* conv_w_bf16,
                              float* conv_state_f32, float* scratch_gated_f32,
                              float* scratch_normed_f32, float* scratch_out_f32,
                              std::uint32_t num_tokens, std::uint32_t hidden_size,
                              std::uint32_t hc_mult, std::uint32_t conv_k, std::uint32_t dilation,
                              float eps, void* stream) {
  if (num_tokens == 0) return;
  auto s = static_cast<cudaStream_t>(stream);
  const std::uint32_t channels = hc_mult * hidden_size;
  ple_gate<<<num_tokens, PLE_BLOCK, 0, s>>>(
      hidden_f32, static_cast<const __nv_bfloat16*>(key_bf16),
      static_cast<const __nv_bfloat16*>(value_bf16), norm_query_w_f32, norm_key_w_f32,
      norm_conv_w_f32, scratch_gated_f32, scratch_normed_f32, hidden_size, hc_mult, eps);
  ple_conv<<<(channels + 255u) / 256u, 256, 0, s>>>(
      scratch_normed_f32, scratch_gated_f32, static_cast<const __nv_bfloat16*>(conv_w_bf16),
      conv_state_f32, scratch_out_f32, num_tokens, channels, conv_k, dilation);
  const std::uint32_t total = num_tokens * channels;
  ple_add_highway<<<(total + 255u) / 256u, 256, 0, s>>>(scratch_out_f32, hidden_f32, total);
}

void launch_ple_gate_conv_add_varlen_readonly(
    float* hidden_f32, const void* key_bf16, const void* value_bf16,
    const float* norm_query_w_f32, const float* norm_key_w_f32, const float* norm_conv_w_f32,
    const void* conv_w_bf16, const float* conv_state_f32, float* scratch_gated_f32,
    float* scratch_normed_f32, float* scratch_out_f32, const int* d_cu_seqlens,
    std::uint32_t num_branches, std::uint32_t total_tokens, std::uint32_t hidden_size,
    std::uint32_t hc_mult, std::uint32_t conv_k, std::uint32_t dilation, float eps, void* stream) {
  if (total_tokens == 0 || num_branches == 0) return;
  auto s = static_cast<cudaStream_t>(stream);
  const std::uint32_t channels = hc_mult * hidden_size;
  ple_gate<<<total_tokens, PLE_BLOCK, 0, s>>>(
      hidden_f32, static_cast<const __nv_bfloat16*>(key_bf16),
      static_cast<const __nv_bfloat16*>(value_bf16), norm_query_w_f32, norm_key_w_f32,
      norm_conv_w_f32, scratch_gated_f32, scratch_normed_f32, hidden_size, hc_mult, eps);
  dim3 cgrid((channels + 255u) / 256u, num_branches, 1u);
  ple_conv_varlen_readonly_kernel<<<cgrid, 256, 0, s>>>(
      scratch_normed_f32, scratch_gated_f32, static_cast<const __nv_bfloat16*>(conv_w_bf16),
      conv_state_f32, scratch_out_f32, d_cu_seqlens, num_branches, channels, conv_k, dilation);
  const std::uint32_t total = total_tokens * channels;
  ple_add_highway<<<(total + 255u) / 256u, 256, 0, s>>>(scratch_out_f32, hidden_f32, total);
}

void launch_gather_rows_f32(const float* src_f32, float* dst_f32,
                            const std::uint32_t* d_row_indices, std::uint32_t num_rows,
                            std::uint32_t row_elems, void* stream) {
  if (num_rows == 0 || row_elems == 0) return;
  auto s = static_cast<cudaStream_t>(stream);
  dim3 grid((row_elems + 255u) / 256u, num_rows, 1u);
  gather_rows_f32_kernel<<<grid, 256, 0, s>>>(src_f32, dst_f32, d_row_indices, num_rows, row_elems);
}

void launch_gather_rows_bf16_to_f32(const void* src_bf16, float* dst_f32,
                                    const std::uint32_t* d_row_indices, std::uint32_t num_rows,
                                    std::uint32_t row_elems, void* stream) {
  if (num_rows == 0 || row_elems == 0) return;
  auto s = static_cast<cudaStream_t>(stream);
  dim3 grid((row_elems + 255u) / 256u, num_rows, 1u);
  gather_rows_bf16_to_f32_kernel<<<grid, 256, 0, s>>>(static_cast<const __nv_bfloat16*>(src_bf16),
                                                      dst_f32, d_row_indices, num_rows, row_elems);
}

void launch_ple_conv_state_advance(float* conv_state_f32, const float* saved_normed_f32,
                                   std::uint32_t accepted_tokens, std::uint32_t channels,
                                   std::uint32_t conv_k, std::uint32_t dilation, void* stream) {
  if (accepted_tokens == 0 || channels == 0 || conv_k <= 1u) return;
  auto s = static_cast<cudaStream_t>(stream);
  const std::uint32_t pad = (conv_k - 1u) * dilation;
  ple_conv_state_advance_kernel<<<(channels + 255u) / 256u, 256, 0, s>>>(
      conv_state_f32, saved_normed_f32, accepted_tokens, channels, pad);
}

void launch_gpu_topk(const void* logits_bf16, TopKEntry* block_scratch, TopKEntry* topk_out,
                     std::uint32_t vocab_size, std::uint32_t k, std::uint32_t suppress_tok,
                     void* stream) {
  if (vocab_size == 0 || k == 0) return;
  k = std::min<std::uint32_t>(k, static_cast<std::uint32_t>(kTopKMax));
  auto s = static_cast<cudaStream_t>(stream);
  launch_pdl(topk_multi_pass1_fast_kernel, dim3(kTopKBlocks, 1u, 1u), dim3(256u, 1u, 1u), 0u, s,
             static_cast<const __nv_bfloat16*>(logits_bf16), block_scratch, vocab_size, k,
             suppress_tok, static_cast<const std::uint32_t*>(nullptr));
  launch_pdl(topk_multi_pass2_fast_kernel, dim3(1u, 1u, 1u), dim3(256u, 1u, 1u), 0u, s,
             block_scratch, topk_out, static_cast<std::uint32_t>(kTopKBlocks) * k, k);
}

void launch_gpu_topk_multi_devsuppress(const void* logits_bf16, TopKEntry* block_scratch,
                                       TopKEntry* topk_out, std::uint32_t num_rows,
                                       std::uint32_t vocab_size, std::uint32_t k,
                                       const std::uint32_t* d_suppress_tok, void* stream) {
  if (num_rows == 0 || vocab_size == 0 || k == 0) return;
  k = std::min<std::uint32_t>(k, static_cast<std::uint32_t>(kTopKMax));
  auto s = static_cast<cudaStream_t>(stream);
  launch_pdl(topk_multi_pass1_fast_kernel, dim3(kTopKBlocks, num_rows, 1u), dim3(256u, 1u, 1u), 0u,
             s, static_cast<const __nv_bfloat16*>(logits_bf16), block_scratch, vocab_size, k,
             0xFFFFFFFFu, d_suppress_tok);
  launch_pdl(topk_multi_pass2_fast_kernel, dim3(num_rows, 1u, 1u), dim3(256u, 1u, 1u), 0u, s,
             block_scratch, topk_out, static_cast<std::uint32_t>(kTopKBlocks) * k, k);
}

}  // namespace glitter::sparkqwen
