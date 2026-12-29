// SPDX-License-Identifier: Apache-2.0
#include "kernels_sparkqwen.hpp"
#include "pdl_launch.cuh"

#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <cstring>
#include <mutex>

#ifndef QDF_REPEAT
#define QDF_REPEAT 2
#endif

#include "kernels/gdn_chunk_tc.cu"
#include "kernels/qwen4exp_decode_fuse.cu"

namespace glitter::sparkqwen {

// Defined in `kernels_qsa.cu` (sole translation unit compiling `mxfp8_fused_epilogue.cu`).
void launch_gdn_gated_rms_sigmoid_mx_impl(const void* gdn_raw_bf16, const void* z_gate_bf16,
                                          const void* norm_w_bf16, std::uint8_t* out_mx_q,
                                          std::uint8_t* out_mx_sf, std::uint32_t num_tokens,
                                          std::uint32_t num_v_heads, std::uint32_t head_dim,
                                          float norm_eps, void* stream);

namespace {

void ensure_gdn_smem_attr() {
  static std::once_flag once;
  std::call_once(once, []() {
    cudaFuncSetAttribute(gdn_chunk_tc_prefill, cudaFuncAttributeMaxDynamicSharedMemorySize,
                         gdn_chunk_tc::SMEM);
  });
}

// 2D-parallel causal depthwise conv1d + SiLU over `num_tokens` (replaces 32-CTA serial loop!).
// Tile height = 16 tokens -> 4,096 CTAs at T=2048, each reading `qkv_in` once per tile!
constexpr std::uint32_t kGdnConvTileT = 16u;

__global__ void gdn_prefill_conv1d_silu_2d_kernel(const __nv_bfloat16* __restrict__ qkv_in,
                                                  __nv_bfloat16* __restrict__ qkv_out,
                                                  const __nv_bfloat16* __restrict__ conv_w,
                                                  const float* __restrict__ conv_state,
                                                  std::uint32_t num_tokens,
                                                  std::uint32_t conv_dim) {
  const std::uint32_t c = blockIdx.x * blockDim.x + threadIdx.x;
  if (c >= conv_dim) return;
  const std::uint32_t t0 = blockIdx.y * kGdnConvTileT;
  if (t0 >= num_tokens) return;
  const std::uint32_t t1 = min(num_tokens, t0 + kGdnConvTileT);

  const float* st = conv_state + static_cast<std::size_t>(c) * 4u;
  const __nv_bfloat16* cw = conv_w + static_cast<std::size_t>(c) * 4u;
  const float w0 = __bfloat162float(cw[0]);
  const float w1 = __bfloat162float(cw[1]);
  const float w2 = __bfloat162float(cw[2]);
  const float w3 = __bfloat162float(cw[3]);

  auto fetch = [&](int idx) -> float {
    if (idx >= 0) {
      return __bfloat162float(qkv_in[static_cast<std::size_t>(idx) * conv_dim + c]);
    }
    return st[4 + idx];
  };

  float win1 = fetch(static_cast<int>(t0) - 3);
  float win2 = fetch(static_cast<int>(t0) - 2);
  float win3 = fetch(static_cast<int>(t0) - 1);

  for (std::uint32_t t = t0; t < t1; ++t) {
    const float win0 = win1;
    win1 = win2;
    win2 = win3;
    win3 = __bfloat162float(qkv_in[static_cast<std::size_t>(t) * conv_dim + c]);
    const float acc = win0 * w0 + win1 * w1 + win2 * w2 + win3 * w3;
    const float sig = 1.0f / (1.0f + __expf(-acc));
    qkv_out[static_cast<std::size_t>(t) * conv_dim + c] = __float2bfloat16_rn(acc * sig);
  }
}

__global__ void gdn_prefill_conv_state_update_kernel(const __nv_bfloat16* __restrict__ qkv_in,
                                                     float* __restrict__ conv_state,
                                                     std::uint32_t num_tokens,
                                                     std::uint32_t conv_dim) {
  const std::uint32_t c = blockIdx.x * blockDim.x + threadIdx.x;
  if (c >= conv_dim) return;
  float* st = conv_state + static_cast<std::size_t>(c) * 4u;
  const float old1 = st[1];
  const float old2 = st[2];
  const float old3 = st[3];
  auto fetch = [&](int idx) -> float {
    if (idx >= 0) {
      return __bfloat162float(qkv_in[static_cast<std::size_t>(idx) * conv_dim + c]);
    }
    if (idx == -3) return old1;
    if (idx == -2) return old2;
    return old3;
  };
  const int base = static_cast<int>(num_tokens) - 4;
  st[0] = fetch(base + 0);
  st[1] = fetch(base + 1);
  st[2] = fetch(base + 2);
  st[3] = fetch(base + 3);
}

// Causal depthwise conv1d + SiLU over `num_tokens`, maintaining exact `[conv_dim, 4]` FP32
// state layout matching `qwen4exp_gdn_decode_fused::qdf_conv_step`.
__global__ void gdn_prefill_conv1d_silu_kernel(const __nv_bfloat16* __restrict__ qkv_in,
                                               __nv_bfloat16* __restrict__ qkv_out,
                                               const __nv_bfloat16* __restrict__ conv_w,
                                               float* __restrict__ conv_state,
                                               std::uint32_t num_tokens, std::uint32_t conv_dim) {
  const std::uint32_t c = blockIdx.x * blockDim.x + threadIdx.x;
  if (c >= conv_dim) return;

  float* st = conv_state + static_cast<std::size_t>(c) * 4u;
  const __nv_bfloat16* cw = conv_w + static_cast<std::size_t>(c) * 4u;
  const float w0 = __bfloat162float(cw[0]);
  const float w1 = __bfloat162float(cw[1]);
  const float w2 = __bfloat162float(cw[2]);
  const float w3 = __bfloat162float(cw[3]);

  float win0 = st[0];
  float win1 = st[1];
  float win2 = st[2];
  float win3 = st[3];

  for (std::uint32_t t = 0; t < num_tokens; ++t) {
    win0 = win1;
    win1 = win2;
    win2 = win3;
    win3 = __bfloat162float(qkv_in[static_cast<std::size_t>(t) * conv_dim + c]);
    const float acc = win0 * w0 + win1 * w1 + win2 * w2 + win3 * w3;
    const float sig = 1.0f / (1.0f + __expf(-acc));
    qkv_out[static_cast<std::size_t>(t) * conv_dim + c] = __float2bfloat16_rn(acc * sig);
  }

  st[0] = win0;
  st[1] = win1;
  st[2] = win2;
  st[3] = win3;
}

__global__ void gdn_unpack_ba_gates_kernel(const float* __restrict__ ba_raw,
                                           const float* __restrict__ a_log,
                                           const float* __restrict__ dt_bias,
                                           float* __restrict__ gate_out,
                                           float* __restrict__ beta_out, std::uint32_t num_tokens,
                                           std::uint32_t num_k_heads, std::uint32_t num_v_heads) {
  const std::uint32_t idx = blockIdx.x * blockDim.x + threadIdx.x;
  const std::uint32_t total = num_tokens * num_v_heads;
  if (idx >= total) return;
  const std::uint32_t t = idx / num_v_heads;
  const std::uint32_t vh = idx % num_v_heads;
  const std::uint32_t vpg = num_v_heads / num_k_heads;
  const std::uint32_t group = vh / vpg;
  const std::uint32_t within = vh % vpg;

  const std::size_t base = static_cast<std::size_t>(t) * (2u * num_v_heads);
  const float b_raw = ba_raw[base + group * 2u * vpg + within];
  const float a_raw = ba_raw[base + group * 2u * vpg + vpg + within];

  const float b = 1.0f / (1.0f + __expf(-b_raw));
  const float a_val = __expf(fminf(a_log[vh], 20.0f));
  const float dt = __logf(1.0f + __expf(fminf(a_raw + dt_bias[vh], 20.0f)));
  const float g = __expf(-a_val * dt);

  beta_out[idx] = b;
  gate_out[idx] = g;
}

// Row-interleaved `[T, 2 * nv]` (gate[0..nv) | beta[0..nv)) for `qwen4exp_gdn_verify_defer_rows`.
__global__ void gdn_unpack_ba_gates_interleaved_kernel(
    const float* __restrict__ ba_raw, const float* __restrict__ a_log,
    const float* __restrict__ dt_bias, float* __restrict__ gates_interleaved,
    std::uint32_t num_tokens, std::uint32_t num_k_heads, std::uint32_t num_v_heads) {
  const std::uint32_t idx = blockIdx.x * blockDim.x + threadIdx.x;
  const std::uint32_t total = num_tokens * num_v_heads;
  if (idx >= total) return;
  const std::uint32_t t = idx / num_v_heads;
  const std::uint32_t vh = idx % num_v_heads;
  const std::uint32_t vpg = num_v_heads / num_k_heads;
  const std::uint32_t group = vh / vpg;
  const std::uint32_t within = vh % vpg;

  const std::size_t base = static_cast<std::size_t>(t) * (2u * num_v_heads);
  const float b_raw = ba_raw[base + group * 2u * vpg + within];
  const float a_raw = ba_raw[base + group * 2u * vpg + vpg + within];

  const float b = 1.0f / (1.0f + __expf(-b_raw));
  const float a_val = __expf(fminf(a_log[vh], 20.0f));
  const float dt = __logf(1.0f + __expf(fminf(a_raw + dt_bias[vh], 20.0f)));
  const float g = __expf(-a_val * dt);

  gates_interleaved[base + vh] = g;
  gates_interleaved[base + num_v_heads + vh] = b;
}

// Fused multi-row (`num_rows <= 8`) BA GEMV + interleaved `[K, 2 * nv]` (gate | beta) kernel!
// Reads each row of `ba_w` ONCE across all `K` tokens (saving 8x weight traffic + 30 launches/step).
__global__ void gdn_ba_gates_verify_kernel(const __nv_bfloat16* __restrict__ ba_in,
                                           const __nv_bfloat16* __restrict__ ba_w,
                                           const float* __restrict__ a_log,
                                           const float* __restrict__ dt_bias,
                                           float* __restrict__ gates_interleaved,
                                           std::uint32_t num_rows, std::uint32_t num_k_heads,
                                           std::uint32_t num_v_heads, std::uint32_t hidden_size) {
  atlas_pdl_enter();
  const std::uint32_t bid = blockIdx.x;
  const std::uint32_t vh = bid >> 1;
  const std::uint32_t is_alpha = bid & 1u;
  if (vh >= num_v_heads) return;

  const std::uint32_t vpg = num_v_heads / num_k_heads;
  const std::uint32_t group = vh / vpg;
  const std::uint32_t within = vh % vpg;
  const std::uint32_t w_row = group * 2u * vpg + (is_alpha ? vpg : 0u) + within;

  const std::uint32_t tid = threadIdx.x;
  const std::uint32_t lane = tid & 31u;
  const std::uint32_t warp = tid >> 5;
  const std::uint32_t k_vec = hidden_size / 8u;

  const auto* w_vec =
      reinterpret_cast<const uint4*>(ba_w + static_cast<std::size_t>(w_row) * hidden_size);
  const auto* a_vec = reinterpret_cast<const uint4*>(ba_in);

  float acc[8];
#pragma unroll
  for (std::uint32_t r = 0; r < 8u; ++r) acc[r] = 0.0f;

  for (std::uint32_t kv = tid; kv < k_vec; kv += 128u) {
    const uint4 wraw = w_vec[kv];
    const auto* wp = reinterpret_cast<const __nv_bfloat162*>(&wraw);
    float2 wf[4];
#pragma unroll
    for (int j = 0; j < 4; ++j) wf[j] = __bfloat1622float2(wp[j]);

    for (std::uint32_t r = 0; r < num_rows; ++r) {
      const uint4 araw = a_vec[static_cast<std::size_t>(r) * k_vec + kv];
      const auto* ap = reinterpret_cast<const __nv_bfloat162*>(&araw);
      float s = acc[r];
#pragma unroll
      for (int j = 0; j < 4; ++j) {
        const float2 af = __bfloat1622float2(ap[j]);
        s = fmaf(af.x, wf[j].x, s);
        s = fmaf(af.y, wf[j].y, s);
      }
      acc[r] = s;
    }
  }

  __shared__ float s_w[8][4];
  for (std::uint32_t r = 0; r < num_rows; ++r) {
    float v = acc[r];
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
      v += __shfl_down_sync(0xFFFFFFFFu, v, off);
    }
    if (lane == 0u) s_w[r][warp] = v;
  }
  __syncthreads();

  if (tid < num_rows) {
    const float raw = s_w[tid][0] + s_w[tid][1] + s_w[tid][2] + s_w[tid][3];
    const std::size_t base = static_cast<std::size_t>(tid) * (2u * num_v_heads);
    if (is_alpha == 0u) {
      gates_interleaved[base + num_v_heads + vh] = 1.0f / (1.0f + __expf(-raw));
    } else {
      const float a_val = __expf(fminf(a_log[vh], 20.0f));
      const float dt = __logf(1.0f + __expf(fminf(raw + dt_bias[vh], 20.0f)));
      gates_interleaved[base + vh] = __expf(-a_val * dt);
    }
  }
}

// Pack `[K, conv_dim]` QKV and `[K, val_dim]` Z into `[K, conv_dim + val_dim]` for verify kernel.
__global__ void gdn_pack_qkvz_kernel(const __nv_bfloat16* __restrict__ qkv,
                                     const __nv_bfloat16* __restrict__ z,
                                     __nv_bfloat16* __restrict__ qkvz, std::uint32_t conv_dim,
                                     std::uint32_t val_dim) {
  const std::uint32_t r = blockIdx.x;
  const std::uint32_t stride = conv_dim + val_dim;
  const std::uint32_t qkv_v = conv_dim / 8u;
  const std::uint32_t z_v = val_dim / 8u;
  const auto* qs = reinterpret_cast<const uint4*>(qkv + static_cast<std::size_t>(r) * conv_dim);
  const auto* zs = reinterpret_cast<const uint4*>(z + static_cast<std::size_t>(r) * val_dim);
  auto* dst = reinterpret_cast<uint4*>(qkvz + static_cast<std::size_t>(r) * stride);
  for (std::uint32_t i = threadIdx.x; i < qkv_v; i += blockDim.x) {
    dst[i] = qs[i];
  }
  for (std::uint32_t i = threadIdx.x; i < z_v; i += blockDim.x) {
    dst[qkv_v + i] = zs[i];
  }
}

__global__ void gdn_prefill_gated_rms_sigmoid_kernel(
    const __nv_bfloat16* __restrict__ input, const __nv_bfloat16* __restrict__ z_gate,
    const __nv_bfloat16* __restrict__ norm_w, __nv_bfloat16* __restrict__ output,
    std::uint32_t head_dim, float eps) {
  const std::uint32_t item = blockIdx.x;
  const std::uint32_t tid = threadIdx.x;
  const std::size_t off = static_cast<std::size_t>(item) * head_dim;

  const float x = (tid < head_dim) ? __bfloat162float(input[off + tid]) : 0.0f;
  float sq = x * x;
#pragma unroll
  for (int o = 16; o > 0; o >>= 1) {
    sq += __shfl_xor_sync(0xFFFFFFFFu, sq, o);
  }
  __shared__ float warp_sums[4];
  const std::uint32_t warp = tid >> 5;
  const std::uint32_t lane = tid & 31u;
  if (lane == 0u) warp_sums[warp] = sq;
  __syncthreads();
  float tot = warp_sums[0] + warp_sums[1] + warp_sums[2] + warp_sums[3];
  const float rms = rsqrtf(tot / static_cast<float>(head_dim) + eps);

  if (tid < head_dim) {
    const float w = __bfloat162float(norm_w[tid]);
    const float z = __bfloat162float(z_gate[off + tid]);
    const float sig = 1.0f / (1.0f + expf(-z));
    output[off + tid] = __float2bfloat16_rn(x * rms * w * sig);
  }
}

__global__ void gdn_h_bf16_to_f32_kernel(const __nv_bfloat16* __restrict__ src,
                                         float* __restrict__ dst, std::uint32_t n_vec4) {
  const std::uint32_t i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= n_vec4) return;
  const uint2 v = reinterpret_cast<const uint2*>(src)[i];
  const float2 f0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&v.x));
  const float2 f1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&v.y));
  reinterpret_cast<float4*>(dst)[i] = make_float4(f0.x, f0.y, f1.x, f1.y);
}

__global__ void gdn_h_f32_to_bf16_kernel(const float* __restrict__ src,
                                         __nv_bfloat16* __restrict__ dst, std::uint32_t n_vec4) {
  const std::uint32_t i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= n_vec4) return;
  const float4 v = reinterpret_cast<const float4*>(src)[i];
  const __nv_bfloat162 b0 = __floats2bfloat162_rn(v.x, v.y);
  const __nv_bfloat162 b1 = __floats2bfloat162_rn(v.z, v.w);
  uint2 out;
  out.x = *reinterpret_cast<const unsigned int*>(&b0);
  out.y = *reinterpret_cast<const unsigned int*>(&b1);
  reinterpret_cast<uint2*>(dst)[i] = out;
}

__global__ void gdn_fill_const_ptr_table_kernel(const float** __restrict__ dst,
                                                const float* ptr, std::uint32_t count) {
  const std::uint32_t i = threadIdx.x;
  if (i < count) dst[i] = ptr;
}

}  // namespace

void launch_gdn_decode_fused(void* h_state, bool h_is_bf16, float* conv_state, const void* qkv_bf16,
                             const void* conv_w_bf16, const void* ba_in_bf16,
                             const void* ba_w_bf16, const float* a_log_f32,
                             const float* dt_bias_f32, float* gate_scratch, float* beta_scratch,
                             const void* z_gate_bf16, const void* norm_w_bf16, void* out_bf16,
                             std::uint32_t num_k_heads, std::uint32_t num_v_heads,
                             std::uint32_t hidden_size, std::uint32_t head_dim, float l2_eps,
                             float norm_eps, void* stream) {
  auto s = static_cast<cudaStream_t>(stream);
  if (h_is_bf16) {
    launch_pdl(qwen4exp_gdn_decode_fused_bf16, dim3(num_v_heads, 1u, 1u), dim3(QDF_D, 1u, 1u), 0u,
               s, static_cast<__nv_bfloat16*>(h_state), conv_state,
               static_cast<const __nv_bfloat16*>(qkv_bf16),
               static_cast<const __nv_bfloat16*>(conv_w_bf16),
               static_cast<const __nv_bfloat16*>(ba_in_bf16),
               static_cast<const __nv_bfloat16*>(ba_w_bf16), a_log_f32, dt_bias_f32, gate_scratch,
               beta_scratch, static_cast<const __nv_bfloat16*>(z_gate_bf16),
               static_cast<const __nv_bfloat16*>(norm_w_bf16),
               static_cast<__nv_bfloat16*>(out_bf16), num_k_heads, num_v_heads, hidden_size,
               head_dim, l2_eps, norm_eps);
  } else {
    launch_pdl(qwen4exp_gdn_decode_fused, dim3(num_v_heads, 1u, 1u), dim3(QDF_D, 1u, 1u), 0u, s,
               static_cast<float*>(h_state), conv_state,
               static_cast<const __nv_bfloat16*>(qkv_bf16),
               static_cast<const __nv_bfloat16*>(conv_w_bf16),
               static_cast<const __nv_bfloat16*>(ba_in_bf16),
               static_cast<const __nv_bfloat16*>(ba_w_bf16), a_log_f32, dt_bias_f32, gate_scratch,
               beta_scratch, static_cast<const __nv_bfloat16*>(z_gate_bf16),
               static_cast<const __nv_bfloat16*>(norm_w_bf16),
               static_cast<__nv_bfloat16*>(out_bf16), num_k_heads, num_v_heads, hidden_size,
               head_dim, l2_eps, norm_eps);
  }
}

void launch_gdn_verify_defer(void* h_state, bool h_is_bf16, float* conv_state, void* stage_qkv_bf16,
                             float* stage_gb_f32, void* scratch_qkvz_bf16, const void* qkv_bf16,
                             const void* z_gate_bf16, const void* conv_w_bf16,
                             const void* ba_in_bf16, const void* ba_w_bf16, const float* a_log_f32,
                             const float* dt_bias_f32, float* ba_raw_f32, float* gates_f32,
                             const void* norm_w_bf16, void* out_bf16, std::uint32_t num_rows,
                             std::uint32_t num_k_heads, std::uint32_t num_v_heads,
                             std::uint32_t hidden_size, std::uint32_t head_dim, float l2_eps,
                             float norm_eps, void* stream, const std::uint32_t* d_fuse_commit_n) {
  if (num_rows == 0) return;
  auto s = static_cast<cudaStream_t>(stream);
  const std::uint32_t key_dim = num_k_heads * head_dim;
  const std::uint32_t val_dim = num_v_heads * head_dim;
  const std::uint32_t conv_dim = 2u * key_dim + val_dim;
  const std::uint32_t qkvz_stride = conv_dim + val_dim;

  // 1. Fused BA projection + gate/beta activation -> row-interleaved `[K, 2 * nv]` (gate | beta).
  if (num_rows <= 8u && (hidden_size % 8u == 0u)) {
    launch_pdl(gdn_ba_gates_verify_kernel, dim3(2u * num_v_heads, 1u, 1u), dim3(128u, 1u, 1u), 0u,
               s, static_cast<const __nv_bfloat16*>(ba_in_bf16),
               static_cast<const __nv_bfloat16*>(ba_w_bf16), a_log_f32, dt_bias_f32, gates_f32,
               num_rows, num_k_heads, num_v_heads, hidden_size);
  } else {
    launch_bf16_linear_f32(ba_in_bf16, ba_w_bf16, ba_raw_f32, num_rows, 2u * num_v_heads,
                           hidden_size, stream);
    const std::uint32_t total_heads = num_rows * num_v_heads;
    gdn_unpack_ba_gates_interleaved_kernel<<<(total_heads + 255u) / 256u, 256, 0, s>>>(
        ba_raw_f32, a_log_f32, dt_bias_f32, gates_f32, num_rows, num_k_heads, num_v_heads);
  }

  // 2. Pack QKV | Z into shared scratch `[K, conv_dim + val_dim]` (skipped if already strided!).
  auto* stage_qkv = static_cast<__nv_bfloat16*>(stage_qkv_bf16);
  auto* qkvz_packed = static_cast<__nv_bfloat16*>(scratch_qkvz_bf16);
  if (qkv_bf16 != nullptr && z_gate_bf16 != nullptr) {
    gdn_pack_qkvz_kernel<<<num_rows, 256, 0, s>>>(static_cast<const __nv_bfloat16*>(qkv_bf16),
                                                  static_cast<const __nv_bfloat16*>(z_gate_bf16),
                                                  qkvz_packed, conv_dim, val_dim);
  }

  // 3. Deferred verify in registers (+ fused prior-step commit when `d_fuse_commit_n != nullptr`!).
  QdfDeferRows rows{};
  rows.seq[0].h = h_state;
  rows.seq[0].conv = conv_state;
  rows.seq[0].stage_qkv = stage_qkv;
  rows.seq[0].stage_gb = stage_gb_f32;
  rows.seq[0].row0 = 0u;
  rows.seq[0].k = num_rows;
  rows.seq[0].fuse_n = d_fuse_commit_n;
  if (h_is_bf16) {
    launch_pdl(qwen4exp_gdn_verify_defer_rows_bf16, dim3(num_v_heads, 1u, 1u), dim3(QDF_D, 1u, 1u),
               0u, s, rows, qkvz_packed, static_cast<const __nv_bfloat16*>(conv_w_bf16), gates_f32,
               static_cast<const __nv_bfloat16*>(norm_w_bf16),
               static_cast<__nv_bfloat16*>(out_bf16), num_k_heads, num_v_heads, head_dim,
               qkvz_stride, l2_eps, norm_eps);
  } else {
    launch_pdl(qwen4exp_gdn_verify_defer_rows, dim3(num_v_heads, 1u, 1u), dim3(QDF_D, 1u, 1u), 0u,
               s, rows, qkvz_packed, static_cast<const __nv_bfloat16*>(conv_w_bf16), gates_f32,
               static_cast<const __nv_bfloat16*>(norm_w_bf16),
               static_cast<__nv_bfloat16*>(out_bf16), num_k_heads, num_v_heads, head_dim,
               qkvz_stride, l2_eps, norm_eps);
  }
}

void launch_gdn_commit_layers(const GdnCommitLayerDesc* layers, bool h_is_bf16,
                              std::uint32_t num_layers, std::uint32_t accepted_tokens,
                              std::uint32_t num_k_heads, std::uint32_t num_v_heads,
                              std::uint32_t head_dim, float l2_eps, void* stream) {
  if (num_layers == 0 || accepted_tokens == 0) return;
  auto s = static_cast<cudaStream_t>(stream);
  std::uint32_t done = 0u;
  while (done < num_layers) {
    const std::uint32_t batch =
        (num_layers - done < static_cast<std::uint32_t>(QDF_COMMIT_LAYERS))
            ? (num_layers - done)
            : static_cast<std::uint32_t>(QDF_COMMIT_LAYERS);
    QdfCommitLayers arg{};
    for (std::uint32_t i = 0; i < batch; ++i) {
      arg.layer[i].h = layers[done + i].h;
      arg.layer[i].conv = layers[done + i].conv;
      arg.layer[i].stage_qkv = static_cast<const __nv_bfloat16*>(layers[done + i].stage_qkv);
      arg.layer[i].stage_gb = layers[done + i].stage_gb;
      arg.layer[i].conv_w = static_cast<const __nv_bfloat16*>(layers[done + i].conv_w);
    }
    if (h_is_bf16) {
      launch_pdl(qwen4exp_gdn_commit_layers_bf16, dim3(num_v_heads, batch, 1u), dim3(QDF_D, 1u, 1u),
                 0u, s, arg, accepted_tokens, num_k_heads, num_v_heads, head_dim, l2_eps);
    } else {
      launch_pdl(qwen4exp_gdn_commit_layers, dim3(num_v_heads, batch, 1u), dim3(QDF_D, 1u, 1u), 0u,
                 s, arg, accepted_tokens, num_k_heads, num_v_heads, head_dim, l2_eps);
    }
    done += batch;
  }
}

void launch_gdn_prefill(void* h_state, bool h_is_bf16, float* h_f32_tmp, float* conv_state,
                        const void* qkv_in_bf16, void* qkv_conv_bf16, const void* conv_w_bf16,
                        const void* ba_in_bf16, const void* ba_w_bf16, float* ba_raw_f32,
                        const float* a_log_f32, const float* dt_bias_f32, float* gate_f32,
                        float* beta_f32, const void* z_gate_bf16, const void* norm_w_bf16,
                        void* gdn_raw_out_bf16, void* out_bf16, std::uint32_t num_tokens,
                        std::uint32_t num_k_heads, std::uint32_t num_v_heads,
                        std::uint32_t hidden_size, std::uint32_t head_dim, std::uint32_t /*conv_k*/,
                        float norm_eps, void* stream, std::uint8_t* out_mx_q,
                        std::uint8_t* out_mx_sf) {
  if (num_tokens == 0) return;
  auto s = static_cast<cudaStream_t>(stream);
  const std::uint32_t key_dim = num_k_heads * head_dim;
  const std::uint32_t val_dim = num_v_heads * head_dim;
  const std::uint32_t conv_dim = 2u * key_dim + val_dim;

  if (num_tokens >= 32u) {
    dim3 cgrid((conv_dim + 255u) / 256u, (num_tokens + kGdnConvTileT - 1u) / kGdnConvTileT, 1u);
    gdn_prefill_conv1d_silu_2d_kernel<<<cgrid, 256, 0, s>>>(
        static_cast<const __nv_bfloat16*>(qkv_in_bf16), static_cast<__nv_bfloat16*>(qkv_conv_bf16),
        static_cast<const __nv_bfloat16*>(conv_w_bf16), conv_state, num_tokens, conv_dim);
    gdn_prefill_conv_state_update_kernel<<<(conv_dim + 255u) / 256u, 256, 0, s>>>(
        static_cast<const __nv_bfloat16*>(qkv_in_bf16), conv_state, num_tokens, conv_dim);
  } else {
    gdn_prefill_conv1d_silu_kernel<<<(conv_dim + 255u) / 256u, 256, 0, s>>>(
        static_cast<const __nv_bfloat16*>(qkv_in_bf16), static_cast<__nv_bfloat16*>(qkv_conv_bf16),
        static_cast<const __nv_bfloat16*>(conv_w_bf16), conv_state, num_tokens, conv_dim);
  }

  launch_bf16_linear_f32(ba_in_bf16, ba_w_bf16, ba_raw_f32, num_tokens, 2u * num_v_heads,
                         hidden_size, stream);
  const std::uint32_t total_heads = num_tokens * num_v_heads;
  gdn_unpack_ba_gates_kernel<<<(total_heads + 255u) / 256u, 256, 0, s>>>(
      ba_raw_f32, a_log_f32, dt_bias_f32, gate_f32, beta_f32, num_tokens, num_k_heads, num_v_heads);

  ensure_gdn_smem_attr();
  const std::uint32_t h_vec4 = (num_v_heads * head_dim * head_dim) / 4u;
  float* h_work = static_cast<float*>(h_state);
  if (h_is_bf16 && h_f32_tmp != nullptr) {
    gdn_h_bf16_to_f32_kernel<<<(h_vec4 + 255u) / 256u, 256u, 0, s>>>(
        static_cast<const __nv_bfloat16*>(h_state), h_f32_tmp, h_vec4);
    h_work = h_f32_tmp;
  }

  const auto* qkv_c = static_cast<const __nv_bfloat16*>(qkv_conv_bf16);
  dim3 gdn_grid(head_dim / 64u, num_v_heads, 1u);
  gdn_chunk_tc_prefill<<<gdn_grid, 256, gdn_chunk_tc::SMEM, s>>>(
      h_work, qkv_c, qkv_c + key_dim, qkv_c + 2u * key_dim, gate_f32, beta_f32,
      static_cast<__nv_bfloat16*>(gdn_raw_out_bf16), 1u, num_tokens, num_k_heads, num_v_heads,
      conv_dim, conv_dim, num_v_heads, 0u, nullptr, 0u, nullptr);

  if (h_is_bf16 && h_f32_tmp != nullptr) {
    gdn_h_f32_to_bf16_kernel<<<(h_vec4 + 255u) / 256u, 256u, 0, s>>>(
        h_f32_tmp, static_cast<__nv_bfloat16*>(h_state), h_vec4);
  }

  if (out_mx_q != nullptr && out_mx_sf != nullptr && head_dim == 128u) {
    launch_gdn_gated_rms_sigmoid_mx_impl(gdn_raw_out_bf16, z_gate_bf16, norm_w_bf16, out_mx_q,
                                         out_mx_sf, num_tokens, num_v_heads, head_dim, norm_eps,
                                         stream);
  } else {
    gdn_prefill_gated_rms_sigmoid_kernel<<<total_heads, head_dim, 0, s>>>(
        static_cast<const __nv_bfloat16*>(gdn_raw_out_bf16),
        static_cast<const __nv_bfloat16*>(z_gate_bf16),
        static_cast<const __nv_bfloat16*>(norm_w_bf16), static_cast<__nv_bfloat16*>(out_bf16),
        head_dim, norm_eps);
  }
}

void launch_gdn_prefill_varlen_readonly(
    const void* h_state, bool h_is_bf16, float* h_f32_tmp, const float* conv_state,
    const float** d_h_init_ptrs, const float** d_conv_init_ptrs, const int* d_cu_seqlens,
    std::uint32_t num_branches, std::uint32_t max_branch_len, const void* qkv_in_bf16,
    void* qkv_conv_bf16, const void* conv_w_bf16, const void* ba_in_bf16, const void* ba_w_bf16,
    float* ba_raw_f32, const float* a_log_f32, const float* dt_bias_f32, float* gate_f32,
    float* beta_f32, const void* z_gate_bf16, const void* norm_w_bf16, void* gdn_raw_out_bf16,
    void* out_bf16, std::uint32_t total_tokens, std::uint32_t num_k_heads,
    std::uint32_t num_v_heads, std::uint32_t hidden_size, std::uint32_t head_dim,
    std::uint32_t conv_k, float norm_eps, void* stream, std::uint8_t* out_mx_q,
    std::uint8_t* out_mx_sf) {
  if (total_tokens == 0 || num_branches == 0 || max_branch_len == 0) return;
  auto s = static_cast<cudaStream_t>(stream);
  const std::uint32_t key_dim = num_k_heads * head_dim;
  const std::uint32_t val_dim = num_v_heads * head_dim;
  const std::uint32_t conv_dim = 2u * key_dim + val_dim;

  gdn_fill_const_ptr_table_kernel<<<1u, 32u, 0, s>>>(d_conv_init_ptrs, conv_state, num_branches);
  dim3 cgrid((conv_dim + 31u) / 32u, (max_branch_len + 63u) / 64u, num_branches);
  dim3 cblk(32u, 8u, 1u);
  gdn_chunk_tc_conv1d_varlen<<<cgrid, cblk, 0, s>>>(
      nullptr, d_conv_init_ptrs, static_cast<const __nv_bfloat16*>(qkv_in_bf16),
      static_cast<const __nv_bfloat16*>(conv_w_bf16), nullptr,
      static_cast<__nv_bfloat16*>(qkv_conv_bf16), d_cu_seqlens, conv_dim, conv_k, conv_dim,
      conv_dim, num_branches);

  launch_bf16_linear_f32(ba_in_bf16, ba_w_bf16, ba_raw_f32, total_tokens, 2u * num_v_heads,
                         hidden_size, stream);
  const std::uint32_t total_heads = total_tokens * num_v_heads;
  gdn_unpack_ba_gates_kernel<<<(total_heads + 255u) / 256u, 256, 0, s>>>(
      ba_raw_f32, a_log_f32, dt_bias_f32, gate_f32, beta_f32, total_tokens, num_k_heads,
      num_v_heads);

  ensure_gdn_smem_attr();
  const float* h_init_base = static_cast<const float*>(h_state);
  if (h_is_bf16 && h_f32_tmp != nullptr) {
    const std::uint32_t h_vec4 = (num_v_heads * head_dim * head_dim) / 4u;
    gdn_h_bf16_to_f32_kernel<<<(h_vec4 + 255u) / 256u, 256u, 0, s>>>(
        static_cast<const __nv_bfloat16*>(h_state), h_f32_tmp, h_vec4);
    h_init_base = h_f32_tmp;
  }
  gdn_fill_const_ptr_table_kernel<<<1u, 32u, 0, s>>>(d_h_init_ptrs, h_init_base, num_branches);

  const auto* qkv_c = static_cast<const __nv_bfloat16*>(qkv_conv_bf16);
  dim3 gdn_grid(head_dim / 64u, num_v_heads, num_branches);
  gdn_chunk_tc_prefill<<<gdn_grid, 256, gdn_chunk_tc::SMEM, s>>>(
      nullptr, qkv_c, qkv_c + key_dim, qkv_c + 2u * key_dim, gate_f32, beta_f32,
      static_cast<__nv_bfloat16*>(gdn_raw_out_bf16), num_branches, max_branch_len, num_k_heads,
      num_v_heads, conv_dim, conv_dim, num_v_heads, 0u, d_cu_seqlens, 1u, d_h_init_ptrs);

  if (out_mx_q != nullptr && out_mx_sf != nullptr && head_dim == 128u) {
    launch_gdn_gated_rms_sigmoid_mx_impl(gdn_raw_out_bf16, z_gate_bf16, norm_w_bf16, out_mx_q,
                                         out_mx_sf, total_tokens, num_v_heads, head_dim, norm_eps,
                                         stream);
  } else {
    gdn_prefill_gated_rms_sigmoid_kernel<<<total_heads, head_dim, 0, s>>>(
        static_cast<const __nv_bfloat16*>(gdn_raw_out_bf16),
        static_cast<const __nv_bfloat16*>(z_gate_bf16),
        static_cast<const __nv_bfloat16*>(norm_w_bf16), static_cast<__nv_bfloat16*>(out_bf16),
        head_dim, norm_eps);
  }
}

__global__ void gdn_fill_const_ptr_table_kernel(const float** __restrict__ dst,
                                                const float* ptr, std::uint32_t count) {
  const std::uint32_t i = threadIdx.x;
  if (i < count) dst[i] = ptr;
}

}  // namespace glitter::sparkqwen
