// SPDX-License-Identifier: Apache-2.0
#include "kernels_sparkqwen.hpp"

#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cfloat>

#include "pdl_launch.cuh"

#ifndef C8_H
#define C8_H 2048u
#endif
#ifndef C8_I
#define C8_I 512u
#endif

#include "kernels/moe_prefill_w4a4.cu"
#include "kernels/moe_q38_unpermute_blend.cu"
#include "kernels/qwen4exp_moe_c8_tc3.cu"
#undef TC3_RMAX
#undef TC3_WS_DONE
#undef TC3_UMAX
#include "kernels/qwen4_moe_tc3_plan128.cu"

namespace glitter::sparkqwen {
namespace {

// Exact Qwen4 router (`moe.rs`):
//   1. Softmax over ALL `num_experts` (256) FIRST.
//   2. Pick top-K (8) with lower expert index breaking ties.
//   3. Normalize top-K weights by their sum (`norm_topk_prob = true`).
// Grid: (num_tokens, 1, 1), Block: (256, 1, 1) (num_experts == 256).
__global__ void qwen4_router_softmax_topk_kernel(const float* __restrict__ logits,
                                                 std::uint32_t* __restrict__ topk_ids,
                                                 float* __restrict__ topk_weights,
                                                 std::uint32_t num_experts, std::uint32_t top_k) {
  atlas_pdl_enter();
  const std::uint32_t t = blockIdx.x;
  const std::uint32_t tid = threadIdx.x;
  const float* row = logits + static_cast<std::size_t>(t) * num_experts;

  __shared__ float s_probs[512];
  __shared__ float s_red[8];
  __shared__ float s_max;
  __shared__ float s_sum;
  __shared__ std::uint32_t s_pick_id[16];
  __shared__ float s_pick_val[16];
  __shared__ float s_best_v[8];
  __shared__ std::uint32_t s_best_i[8];

  const std::uint32_t lane = tid & 31u;
  const std::uint32_t warp = tid >> 5;

  // 1. Row max across all experts.
  float local_max = -FLT_MAX;
  for (std::uint32_t e = tid; e < num_experts; e += blockDim.x) {
    local_max = fmaxf(local_max, row[e]);
  }
#pragma unroll
  for (int off = 16; off > 0; off >>= 1) {
    local_max = fmaxf(local_max, __shfl_down_sync(0xFFFFFFFFu, local_max, off));
  }
  if (lane == 0u) s_red[warp] = local_max;
  __syncthreads();
  if (tid == 0u) {
    float mx = -FLT_MAX;
    for (int w = 0; w < 8; ++w) mx = fmaxf(mx, s_red[w]);
    s_max = mx;
  }
  __syncthreads();

  // 2. Exponentials and sum across all experts.
  const float mx = s_max;
  float local_sum = 0.0f;
  for (std::uint32_t e = tid; e < num_experts; e += blockDim.x) {
    const float p = expf(row[e] - mx);
    s_probs[e] = p;
    local_sum += p;
  }
#pragma unroll
  for (int off = 16; off > 0; off >>= 1) {
    local_sum += __shfl_down_sync(0xFFFFFFFFu, local_sum, off);
  }
  if (lane == 0u) s_red[warp] = local_sum;
  __syncthreads();
  if (tid == 0u) {
    float sm = 0.0f;
    for (int w = 0; w < 8; ++w) sm += s_red[w];
    s_sum = sm;
  }
  __syncthreads();

  const float inv_sum = (s_sum > 0.0f) ? (1.0f / s_sum) : 0.0f;
  for (std::uint32_t e = tid; e < num_experts; e += blockDim.x) {
    s_probs[e] *= inv_sum;
  }
  __syncthreads();

  // 3. Top-K selection (lower index wins ties) + renorm.
  for (std::uint32_t k = 0; k < top_k; ++k) {
    float bv = -FLT_MAX;
    std::uint32_t bi = 0xFFFFFFFFu;
    for (std::uint32_t e = tid; e < num_experts; e += blockDim.x) {
      const float v = s_probs[e];
      if (v > bv || (v == bv && e < bi)) {
        bv = v;
        bi = e;
      }
    }
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
      const float ov = __shfl_down_sync(0xFFFFFFFFu, bv, off);
      const std::uint32_t oi = __shfl_down_sync(0xFFFFFFFFu, bi, off);
      if (ov > bv || (ov == bv && oi < bi)) {
        bv = ov;
        bi = oi;
      }
    }
    if (lane == 0u) {
      s_best_v[warp] = bv;
      s_best_i[warp] = bi;
    }
    __syncthreads();
    if (tid == 0u) {
      float mv = -FLT_MAX;
      std::uint32_t mi = 0xFFFFFFFFu;
      for (int w = 0; w < 8; ++w) {
        if (s_best_v[w] > mv || (s_best_v[w] == mv && s_best_i[w] < mi)) {
          mv = s_best_v[w];
          mi = s_best_i[w];
        }
      }
      s_pick_id[k] = mi;
      s_pick_val[k] = mv;
      if (mi < num_experts) s_probs[mi] = -FLT_MAX;
    }
    __syncthreads();
  }

  if (tid == 0u) {
    float top_sum = 0.0f;
    for (std::uint32_t k = 0; k < top_k; ++k) top_sum += s_pick_val[k];
    const float inv = (top_sum > 0.0f) ? (1.0f / top_sum) : (1.0f / static_cast<float>(top_k));
    const std::size_t out_off = static_cast<std::size_t>(t) * top_k;
    for (std::uint32_t k = 0; k < top_k; ++k) {
      topk_ids[out_off + k] = s_pick_id[k];
      topk_weights[out_off + k] = s_pick_val[k] * inv;
    }
  }
}

__global__ void silu_mul_bf16_vec8_kernel(const __nv_bfloat16* __restrict__ gate,
                                          const __nv_bfloat16* __restrict__ up,
                                          __nv_bfloat16* __restrict__ out, std::uint32_t n_vec8) {
  atlas_pdl_enter();
  const std::uint32_t i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= n_vec8) return;
  const uint4 graw = reinterpret_cast<const uint4*>(gate)[i];
  const uint4 uraw = reinterpret_cast<const uint4*>(up)[i];
  const auto* gp = reinterpret_cast<const __nv_bfloat162*>(&graw);
  const auto* up2 = reinterpret_cast<const __nv_bfloat162*>(&uraw);
  uint4 out_v;
  auto* op = reinterpret_cast<__nv_bfloat162*>(&out_v);
#pragma unroll
  for (int j = 0; j < 4; ++j) {
    const float2 gf = __bfloat1622float2(gp[j]);
    const float2 uf = __bfloat1622float2(up2[j]);
    const float r0 = (gf.x / (1.0f + __expf(-gf.x))) * uf.x;
    const float r1 = (gf.y / (1.0f + __expf(-gf.y))) * uf.y;
    op[j] = __floats2bfloat162_rn(r0, r1);
  }
  reinterpret_cast<uint4*>(out)[i] = out_v;
}

__global__ void silu_mul_bf16_kernel(const __nv_bfloat16* __restrict__ gate,
                                     const __nv_bfloat16* __restrict__ up,
                                     __nv_bfloat16* __restrict__ out, std::uint32_t n) {
  atlas_pdl_enter();
  const std::uint32_t i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= n) return;
  const float g = __bfloat162float(gate[i]);
  const float u = __bfloat162float(up[i]);
  out[i] = __float2bfloat16_rn((g / (1.0f + __expf(-g))) * u);
}

// Counting sort of `slots = num_tokens * top_k` routed assignments into expert-contiguous order
// for `moe_w4a4_*` + `moe_q38_unpermute_blend`. Single CTA (1024 threads), supports up to 512
// experts and arbitrary slot count.
__global__ void qwen4_moe_count_sort_kernel(const std::uint32_t* __restrict__ topk_ids,
                                            int* __restrict__ expert_offsets,
                                            int* __restrict__ sorted_token_ids,
                                            int* __restrict__ token_to_perm,
                                            std::uint32_t num_tokens, std::uint32_t num_experts,
                                            std::uint32_t top_k) {
  __shared__ unsigned int s_cnt[512];
  __shared__ unsigned int s_cur[512];

  const std::uint32_t tid = threadIdx.x;
  const std::uint32_t slots = num_tokens * top_k;
  for (std::uint32_t e = tid; e < num_experts; e += blockDim.x) {
    s_cnt[e] = 0u;
  }
  __syncthreads();

  for (std::uint32_t s = tid; s < slots; s += blockDim.x) {
    const std::uint32_t e = topk_ids[s];
    if (e < num_experts) atomicAdd(&s_cnt[e], 1u);
  }
  __syncthreads();

  if (tid == 0u) {
    unsigned int acc = 0u;
    for (std::uint32_t e = 0; e < num_experts; ++e) {
      s_cur[e] = acc;
      expert_offsets[e] = static_cast<int>(acc);
      acc += s_cnt[e];
    }
    expert_offsets[num_experts] = static_cast<int>(acc);
  }
  __syncthreads();

  for (std::uint32_t s = tid; s < slots; s += blockDim.x) {
    const std::uint32_t e = topk_ids[s];
    if (e < num_experts) {
      const unsigned int pos = atomicAdd(&s_cur[e], 1u);
      sorted_token_ids[pos] = static_cast<int>(s / top_k);
      token_to_perm[s] = static_cast<int>(pos);
    } else {
      token_to_perm[s] = 0;
    }
  }
}

// Fused routed slot-reduce + gated shared-expert blend (+ optional fused `hc_post` highway inject
// and optional fused next-layer `hc_pre_stage` into `next_hc_normed`) for TC3 output `[T * top_k, H]`.
// Grid: (num_tokens, 1, 1), Block: (hidden / 8, 1, 1) (256 threads for H=2048).
__global__ void qwen4_moe_tc3_slot_blend_kernel(
    const __nv_bfloat16* __restrict__ routed_slots,  // [T * top_k, H]
    const float* __restrict__ topk_weights,          // [T, top_k]
    const __nv_bfloat16* __restrict__ shared_out,    // [T, H]
    const __nv_bfloat16* __restrict__ normed,        // [T, H]
    const __nv_bfloat16* __restrict__ shared_gate_w, // [H]
    __nv_bfloat16* __restrict__ output,              // [T, H]
    float* __restrict__ hc_streams,                  // [T, hc, H] F32 (nullable)
    const float* __restrict__ hc_inj,                // [T, hc] F32 (nullable)
    const float* __restrict__ next_hc_norm_w,        // [hc * H] F32 (nullable)
    float* __restrict__ next_hc_normed,              // [T, hc * H] F32 (nullable)
    std::uint32_t hidden, std::uint32_t top_k, std::uint32_t hc_mult, float rms_eps) {
  atlas_pdl_enter();
  const std::uint32_t token = blockIdx.x;
  const std::uint32_t tid = threadIdx.x;
  const std::uint32_t c = tid * 8u;
  if (c >= hidden) return;

  __shared__ float s_dot[32];
  __shared__ float s_scale;
  __shared__ float s_rms_red[4][32];
  __shared__ float s_rms[4];

  // 1. Shared expert sigmoid gate = sigmoid(dot(normed[t], shared_gate_w)).
  if (shared_gate_w != nullptr) {
    const uint4 nr = *reinterpret_cast<const uint4*>(normed + static_cast<std::size_t>(token) * hidden + c);
    const uint4 gr = *reinterpret_cast<const uint4*>(shared_gate_w + c);
    const unsigned int nw[4] = {nr.x, nr.y, nr.z, nr.w};
    const unsigned int gw[4] = {gr.x, gr.y, gr.z, gr.w};
    float dot = 0.0f;
#pragma unroll
    for (int j = 0; j < 4; ++j) {
      const float2 nf = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&nw[j]));
      const float2 gf = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&gw[j]));
      dot += nf.x * gf.x + nf.y * gf.y;
    }
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
      dot += __shfl_down_sync(0xFFFFFFFFu, dot, off);
    }
    if ((tid & 31u) == 0u) s_dot[tid >> 5] = dot;
    __syncthreads();
    if (tid == 0u) {
      float tot = 0.0f;
      const std::uint32_t nwarps = blockDim.x >> 5;
      for (std::uint32_t w = 0; w < nwarps; ++w) tot += s_dot[w];
      s_scale = 1.0f / (1.0f + expf(-tot));
    }
    __syncthreads();
  } else if (tid == 0u) {
    s_scale = 1.0f;
  }
  if (shared_gate_w == nullptr) __syncthreads();
  const float scale = s_scale;

  // 2. Weighted sum across this token's `top_k` slots in `routed_slots`.
  float acc[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
  for (std::uint32_t k = 0; k < top_k; ++k) {
    const std::size_t slot = static_cast<std::size_t>(token) * top_k + k;
    const float w = topk_weights[slot];
    const uint4 rr = *reinterpret_cast<const uint4*>(routed_slots + slot * hidden + c);
    const unsigned int rw[4] = {rr.x, rr.y, rr.z, rr.w};
#pragma unroll
    for (int j = 0; j < 4; ++j) {
      const float2 ef = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&rw[j]));
      acc[2 * j] += w * ef.x;
      acc[2 * j + 1] += w * ef.y;
    }
  }

  // 3. Blend with gated shared expert output (and optionally inject straight into mHC highway!).
  const uint4 sr = *reinterpret_cast<const uint4*>(shared_out + static_cast<std::size_t>(token) * hidden + c);
  const unsigned int sw[4] = {sr.x, sr.y, sr.z, sr.w};
  uint4 out_v;
  unsigned int* ow = reinterpret_cast<unsigned int*>(&out_v);
  float blended[8];
#pragma unroll
  for (int j = 0; j < 4; ++j) {
    const float r0 = __bfloat162float(__float2bfloat16(acc[2 * j]));
    const float r1 = __bfloat162float(__float2bfloat16(acc[2 * j + 1]));
    const float2 sf = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&sw[j]));
    const __nv_bfloat162 o2 = __floats2bfloat162_rn(r0 + scale * sf.x, r1 + scale * sf.y);
    ow[j] = *reinterpret_cast<const unsigned int*>(&o2);
    const float2 bf = __bfloat1622float2(o2);
    blended[2 * j] = bf.x;
    blended[2 * j + 1] = bf.y;
  }
  if (hc_streams != nullptr && hc_inj != nullptr) {
    float* res = hc_streams + static_cast<std::size_t>(token) * hc_mult * hidden;
    const bool do_stage =
        (next_hc_norm_w != nullptr && next_hc_normed != nullptr && hc_mult <= 4u);
    if (do_stage) {
      float4 sv0[4], sv1[4];
      const std::uint32_t lane = tid & 31u;
      const std::uint32_t warp = tid >> 5;
      const std::uint32_t nwarps = blockDim.x >> 5;
      for (std::uint32_t s = 0; s < hc_mult; ++s) {
        const float wv = hc_inj[static_cast<std::size_t>(token) * hc_mult + s];
        float4* p0 = reinterpret_cast<float4*>(res + static_cast<std::size_t>(s) * hidden + c);
        float4* p1 = p0 + 1;
        float4 r0 = *p0;
        float4 r1 = *p1;
        r0.x += blended[0] * wv;
        r0.y += blended[1] * wv;
        r0.z += blended[2] * wv;
        r0.w += blended[3] * wv;
        r1.x += blended[4] * wv;
        r1.y += blended[5] * wv;
        r1.z += blended[6] * wv;
        r1.w += blended[7] * wv;
        *p0 = r0;
        *p1 = r1;
        sv0[s] = r0;
        sv1[s] = r1;
        float sq = r0.x * r0.x + r0.y * r0.y + r0.z * r0.z + r0.w * r0.w +
                   r1.x * r1.x + r1.y * r1.y + r1.z * r1.z + r1.w * r1.w;
#pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
          sq += __shfl_down_sync(0xFFFFFFFFu, sq, off);
        }
        if (lane == 0u) s_rms_red[s][warp] = sq;
      }
      __syncthreads();
      if (tid < hc_mult) {
        float tot = 0.0f;
        for (std::uint32_t w = 0u; w < nwarps; ++w) tot += s_rms_red[tid][w];
        s_rms[tid] = rsqrtf(tot / static_cast<float>(hidden) + rms_eps);
      }
      __syncthreads();
      float* dst_n = next_hc_normed + static_cast<std::size_t>(token) * hc_mult * hidden;
      for (std::uint32_t s = 0; s < hc_mult; ++s) {
        const float rms = s_rms[s];
        const std::size_t off = static_cast<std::size_t>(s) * hidden + c;
        const float4 nw0 = *reinterpret_cast<const float4*>(next_hc_norm_w + off);
        const float4 nw1 = *reinterpret_cast<const float4*>(next_hc_norm_w + off + 4u);
        float4 o0, o1;
        o0.x = sv0[s].x * rms * (1.0f + nw0.x);
        o0.y = sv0[s].y * rms * (1.0f + nw0.y);
        o0.z = sv0[s].z * rms * (1.0f + nw0.z);
        o0.w = sv0[s].w * rms * (1.0f + nw0.w);
        o1.x = sv1[s].x * rms * (1.0f + nw1.x);
        o1.y = sv1[s].y * rms * (1.0f + nw1.y);
        o1.z = sv1[s].z * rms * (1.0f + nw1.z);
        o1.w = sv1[s].w * rms * (1.0f + nw1.w);
        *reinterpret_cast<float4*>(dst_n + off) = o0;
        *reinterpret_cast<float4*>(dst_n + off + 4u) = o1;
      }
    } else {
      for (std::uint32_t s = 0; s < hc_mult; ++s) {
        const float wv = hc_inj[static_cast<std::size_t>(token) * hc_mult + s];
        float4* p0 = reinterpret_cast<float4*>(res + static_cast<std::size_t>(s) * hidden + c);
        float4* p1 = p0 + 1;
        float4 r0 = *p0;
        float4 r1 = *p1;
        r0.x += blended[0] * wv;
        r0.y += blended[1] * wv;
        r0.z += blended[2] * wv;
        r0.w += blended[3] * wv;
        r1.x += blended[4] * wv;
        r1.y += blended[5] * wv;
        r1.z += blended[6] * wv;
        r1.w += blended[7] * wv;
        *p0 = r0;
        *p1 = r1;
      }
    }
  } else {
    *reinterpret_cast<uint4*>(output + static_cast<std::size_t>(token) * hidden + c) = out_v;
  }
}

}  // namespace

void launch_qwen4_router_softmax_topk(const float* router_logits_f32, std::uint32_t* topk_ids_u32,
                                      float* topk_weights_f32, std::uint32_t num_tokens,
                                      std::uint32_t num_experts, std::uint32_t top_k,
                                      void* stream) {
  if (num_tokens == 0) return;
  auto s = static_cast<cudaStream_t>(stream);
  launch_pdl(qwen4_router_softmax_topk_kernel, dim3(num_tokens, 1u, 1u), dim3(256u, 1u, 1u), 0u, s,
             router_logits_f32, topk_ids_u32, topk_weights_f32, num_experts, top_k);
}

void launch_silu_mul_bf16(const void* gate_bf16, const void* up_bf16, void* out_bf16,
                          std::uint32_t num_elems, void* stream) {
  if (num_elems == 0) return;
  auto s = static_cast<cudaStream_t>(stream);
  if ((num_elems & 7u) == 0u) {
    const std::uint32_t n_vec = num_elems >> 3;
    launch_pdl(silu_mul_bf16_vec8_kernel, dim3((n_vec + 255u) / 256u, 1u, 1u), dim3(256u, 1u, 1u),
               0u, s, static_cast<const __nv_bfloat16*>(gate_bf16),
               static_cast<const __nv_bfloat16*>(up_bf16),
               static_cast<__nv_bfloat16*>(out_bf16), n_vec);
    return;
  }
  launch_pdl(silu_mul_bf16_kernel, dim3((num_elems + 255u) / 256u, 1u, 1u), dim3(256u, 1u, 1u), 0u,
             s, static_cast<const __nv_bfloat16*>(gate_bf16),
             static_cast<const __nv_bfloat16*>(up_bf16), static_cast<__nv_bfloat16*>(out_bf16),
             num_elems);
}

void launch_qwen4_moe_routed_and_blend(
    const void* x_bf16, const Qwen4MoeRoutedLayerPtrs& ptrs, const std::uint32_t* topk_ids_u32,
    const float* topk_weights_f32, const void* shared_out_bf16, const void* shared_gate_w_bf16,
    void* out_bf16, std::uint32_t* scratch_ws_u32, void* scratch_act_buf,
    void* scratch_routed_bf16, void* scratch_a_nvfp4, int* scratch_offsets_i32,
    int* scratch_sorted_tok_i32, int* scratch_tok_to_perm_i32, std::uint32_t num_tokens,
    std::uint32_t hidden_size, std::uint32_t moe_inter, std::uint32_t num_experts,
    std::uint32_t top_k, void* stream, float* hc_streams_f32, const float* hc_inj_f32,
    std::uint32_t hc_mult, const float* next_hc_norm_w_f32, float* next_hc_normed_f32,
    float rms_eps) {
  if (num_tokens == 0) return;
  auto s = static_cast<cudaStream_t>(stream);

  // Use persistent BF16-activation TC3 for decode & short chunks (<=128 tokens) or uncalibrated fallback.
  if (num_tokens <= 128u || !ptrs.has_w4a4_scales || ptrs.input_g1 <= 0.0f) {
    const auto* x = static_cast<const __nv_bfloat16*>(x_bf16);
    const auto* sh = static_cast<const __nv_bfloat16*>(shared_out_bf16);
    auto* out = static_cast<__nv_bfloat16*>(out_bf16);
    constexpr std::uint32_t kTc3PersistentCtas = 96u;  // 2 CTAs/SM across GB10's 48 SMs

    std::uint32_t done = 0u;
    while (done < num_tokens) {
      const std::uint32_t slab = std::min(128u, num_tokens - done);
      const __nv_bfloat16* x_sub = x + static_cast<std::size_t>(done) * hidden_size;
      const __nv_bfloat16* sh_sub = sh + static_cast<std::size_t>(done) * hidden_size;
      __nv_bfloat16* out_sub = out + static_cast<std::size_t>(done) * hidden_size;
      const std::uint32_t* ids_sub = topk_ids_u32 + static_cast<std::size_t>(done) * top_k;
      const float* w_sub = topk_weights_f32 + static_cast<std::size_t>(done) * top_k;
      float* st_sub = (hc_streams_f32 != nullptr)
                          ? (hc_streams_f32 + static_cast<std::size_t>(done) * hc_mult * hidden_size)
                          : nullptr;
      const float* inj_sub =
          (hc_inj_f32 != nullptr) ? (hc_inj_f32 + static_cast<std::size_t>(done) * hc_mult) : nullptr;
      float* norm_sub =
          (next_hc_normed_f32 != nullptr)
              ? (next_hc_normed_f32 + static_cast<std::size_t>(done) * hc_mult * hidden_size)
              : nullptr;

      launch_pdl(qwen4_moe_c8_tc3_plan128, dim3(1u, 1u, 1u), dim3(1024u, 1u, 1u), 0u, s, ids_sub,
                 reinterpret_cast<const unsigned long long*>(ptrs.gate_q_ptrs), scratch_ws_u32,
                 top_k, slab, 0u);

      launch_pdl(qwen4exp_moe_c8_tc3_nc, dim3(kTc3PersistentCtas, 1u, 1u), dim3(256u, 1u, 1u), 0u, s,
                 x_sub, reinterpret_cast<const unsigned long long*>(ptrs.gate_q_ptrs),
                 reinterpret_cast<const unsigned long long*>(ptrs.gate_sc_ptrs), ptrs.gate_s2,
                 reinterpret_cast<const unsigned long long*>(ptrs.up_q_ptrs),
                 reinterpret_cast<const unsigned long long*>(ptrs.up_sc_ptrs), ptrs.up_s2,
                 reinterpret_cast<const unsigned long long*>(ptrs.down_q_ptrs),
                 reinterpret_cast<const unsigned long long*>(ptrs.down_sc_ptrs), ptrs.down_s2,
                 static_cast<const unsigned char*>(nullptr),
                 static_cast<const unsigned char*>(nullptr), 0.0f,
                 static_cast<const unsigned char*>(nullptr),
                 static_cast<const unsigned char*>(nullptr), 0.0f,
                 static_cast<const unsigned char*>(nullptr),
                 static_cast<const unsigned char*>(nullptr), 0.0f, scratch_ws_u32,
                 static_cast<__nv_bfloat16*>(scratch_act_buf),
                 static_cast<__nv_bfloat16*>(scratch_routed_bf16),
                 static_cast<__nv_bfloat16*>(nullptr), top_k, slab);

      launch_pdl(qwen4_moe_tc3_slot_blend_kernel, dim3(slab, 1u, 1u),
                 dim3(hidden_size / 8u, 1u, 1u), 0u, s,
                 static_cast<const __nv_bfloat16*>(scratch_routed_bf16), w_sub, sh_sub, x_sub,
                 static_cast<const __nv_bfloat16*>(shared_gate_w_bf16), out_sub, st_sub, inj_sub,
                 next_hc_norm_w_f32, norm_sub, hidden_size, top_k, hc_mult, rms_eps);
      done += slab;
    }
    return;
  }

  // Native SM121 W4A4 prefill path (T > 128).
  const std::uint32_t slots = num_tokens * top_k;

  // 1. Counting sort routed slots by expert ID.
  qwen4_moe_count_sort_kernel<<<1, 1024, 0, s>>>(topk_ids_u32, scratch_offsets_i32,
                                                 scratch_sorted_tok_i32, scratch_tok_to_perm_i32,
                                                 num_tokens, num_experts, top_k);

  // 2. Quantize token-major input A [T, H] BF16 -> NVFP4 packed + E4M3 scales under g1.
  auto* a_base = static_cast<unsigned char*>(scratch_a_nvfp4);
  const std::size_t a_pack_bytes =
      ((static_cast<std::size_t>(num_tokens) * (hidden_size / 2u)) + 255ull) & ~255ull;
  unsigned char* a_packed = a_base;
  unsigned char* a_scale = a_base + a_pack_bytes;
  const std::uint32_t a_groups = num_tokens * (hidden_size / 16u);
  moe_w4a4_quant_input<<<(a_groups + 255u) / 256u, 256, 0, s>>>(
      static_cast<const __nv_bfloat16*>(x_bf16), a_packed, a_scale, ptrs.input_g1, a_groups);

  // 3. Expert-sorted gate + up + SiLU -> NVFP4 intermediate [slots, I/2] + [slots, I/16].
  auto* act_base = static_cast<unsigned char*>(scratch_act_buf);
  const std::size_t act_pack_bytes =
      ((static_cast<std::size_t>(slots) * (moe_inter / 2u)) + 255ull) & ~255ull;
  unsigned char* act_packed = act_base;
  unsigned char* act_scale = act_base + act_pack_bytes;
  const std::uint32_t row_tiles = std::max(1u, std::min(8u, (num_tokens + 63u) / 64u));
  moe_w4a4_gate_up_silu<<<dim3(moe_inter / 64u, row_tiles, num_experts), 256, 0, s>>>(
      a_packed, a_scale, reinterpret_cast<const unsigned long long*>(ptrs.gate_q_ptrs),
      reinterpret_cast<const unsigned long long*>(ptrs.gate_sc_ptrs), ptrs.gate_alpha,
      reinterpret_cast<const unsigned long long*>(ptrs.up_q_ptrs),
      reinterpret_cast<const unsigned long long*>(ptrs.up_sc_ptrs), ptrs.up_alpha, ptrs.act_gscale,
      act_packed, act_scale, scratch_offsets_i32, scratch_sorted_tok_i32, num_experts, moe_inter,
      hidden_size);

  // 4-5. Optional direct-scatter W4A4 down projection via SM120 128-bit BF16 atomic reduction
  // (default OFF because global BF16 atomic contention regresses 32K prefill on GB10; set =1 to opt in).
  static const bool allow_w4a4_scatter = []() {
    const char* e = std::getenv("GLITTER_SPARKQWEN_W4A4_SCATTER");
    return (e && std::strcmp(e, "1") == 0);
  }();
  if (allow_w4a4_scatter && (hidden_size % 128u == 0u)) {
    if (shared_out_bf16 != nullptr) {
      moe_w4a4_init_shared_out<<<num_tokens, 256, 0, s>>>(
          static_cast<__nv_bfloat16*>(out_bf16),
          static_cast<const __nv_bfloat16*>(shared_out_bf16),
          static_cast<const __nv_bfloat16*>(x_bf16),
          static_cast<const __nv_bfloat16*>(shared_gate_w_bf16), hidden_size, num_tokens);
    } else {
      cudaMemsetAsync(out_bf16, 0, static_cast<std::size_t>(num_tokens) * hidden_size * 2u, s);
    }
    moe_w4a4_down_scatter<<<dim3(hidden_size / 128u, row_tiles, num_experts), 256, 0, s>>>(
        act_packed, act_scale, reinterpret_cast<const unsigned long long*>(ptrs.down_q_ptrs),
        reinterpret_cast<const unsigned long long*>(ptrs.down_sc_ptrs), ptrs.down_alpha,
        static_cast<__nv_bfloat16*>(out_bf16), scratch_offsets_i32, scratch_sorted_tok_i32,
        reinterpret_cast<const int*>(topk_ids_u32), topk_weights_f32, num_experts, top_k,
        hidden_size, moe_inter);
  } else {
    moe_w4a4_down<<<dim3(hidden_size / 128u, row_tiles, num_experts), 256, 0, s>>>(
        act_packed, act_scale, reinterpret_cast<const unsigned long long*>(ptrs.down_q_ptrs),
        reinterpret_cast<const unsigned long long*>(ptrs.down_sc_ptrs), ptrs.down_alpha,
        static_cast<__nv_bfloat16*>(scratch_routed_bf16), scratch_offsets_i32, num_experts,
        hidden_size, moe_inter);

    moe_q38_unpermute_blend<<<num_tokens, hidden_size / 8u, 0, s>>>(
        static_cast<const __nv_bfloat16*>(scratch_routed_bf16),
        static_cast<__nv_bfloat16*>(out_bf16), scratch_tok_to_perm_i32,
        reinterpret_cast<const int*>(topk_ids_u32), topk_weights_f32,
        static_cast<const __nv_bfloat16*>(shared_out_bf16),
        static_cast<const __nv_bfloat16*>(x_bf16),
        static_cast<const __nv_bfloat16*>(shared_gate_w_bf16), hidden_size, num_tokens, top_k, 0u,
        num_experts);
  }
}

}  // namespace glitter::sparkqwen
