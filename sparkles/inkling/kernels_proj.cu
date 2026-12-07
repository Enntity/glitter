#include "kernels_inkling.hpp"

#include <cuda_runtime.h>

#include "kernels/inkling2_proj_gemv.cu"

namespace glitter::inkling {

// Forward declaration to kernels_moe_prefill.cu / kernels_moe_gemm.cu helpers
void detail_launch_quant_fp4(const void* x_bf16, void* xq, void* xs, float* xo, std::uint32_t rows,
                             std::uint32_t K, void* stream);
void detail_launch_dense_w4a16(const void* x_bf16, const void* w_u8, const void* s_u8, float scale2,
                               void* out_bf16, std::uint32_t rows, std::uint32_t N, std::uint32_t K,
                               void* stream);
void detail_launch_dense_w4a4(const void* xq, const void* xs, const float* xo, const void* w_u8,
                              const void* s_u8, float scale2, void* out_bf16, std::uint32_t rows,
                              std::uint32_t N, std::uint32_t K, void* stream);
void detail_launch_dense_gemv_bf16(const void* x_bf16, const void* w_bf16, void* y_bf16,
                                   std::uint32_t N, std::uint32_t K, void* stream);
void detail_launch_dense_gemv_bf16_f32(const void* x_bf16, const void* w_bf16, float* y_f32,
                                       std::uint32_t N, std::uint32_t K, void* stream);

void launch_nvfp4_linear(const void* x_bf16, const void* w_u8, const void* s_u8, float scale2,
                         void* out_bf16, void* quant_scratch, std::uint32_t rows, std::uint32_t N,
                         std::uint32_t K, void* stream) {
  if (rows == 0) return;
  auto s = static_cast<cudaStream_t>(stream);
  if (rows == 1) {
    w4a16_gemv<<<(N + 3) / 4, 256, 0, s>>>(
        static_cast<const __nv_bfloat16*>(x_bf16), static_cast<const unsigned char*>(w_u8),
        static_cast<const unsigned char*>(s_u8), scale2, static_cast<__nv_bfloat16*>(out_bf16), N,
        K);
    return;
  }
  if (rows <= 16 && (K % 64u == 0u)) {
    launch_skinny_w4a16(x_bf16, rows, K, N, w_u8, s_u8, scale2, out_bf16, N, nullptr, nullptr,
                        1.0f, nullptr, 0u, stream);
    return;
  }
  if (rows >= 32 && (N % 128 == 0) && (K % 128 == 0) && quant_scratch != nullptr) {
    auto* base = static_cast<unsigned char*>(quant_scratch);
    void* xq = base;
    void* xs = base + static_cast<std::size_t>(rows) * (K / 2);
    auto* xo = reinterpret_cast<float*>(static_cast<unsigned char*>(xs) +
                                        static_cast<std::size_t>(rows) * (K / 16));
    detail_launch_quant_fp4(x_bf16, xq, xs, xo, rows, K, stream);
    detail_launch_dense_w4a4(xq, xs, xo, w_u8, s_u8, scale2, out_bf16, rows, N, K, stream);
    return;
  }
  if ((N % 64 == 0) && (K % 64 == 0)) {
    detail_launch_dense_w4a16(x_bf16, w_u8, s_u8, scale2, out_bf16, rows, N, K, stream);
    return;
  }
  // Fallback loop per row (e.g. non-64-aligned N)
  for (std::uint32_t r = 0; r < rows; ++r) {
    w4a16_gemv<<<(N + 3) / 4, 256, 0, s>>>(
        static_cast<const __nv_bfloat16*>(x_bf16) + static_cast<std::size_t>(r) * K,
        static_cast<const unsigned char*>(w_u8), static_cast<const unsigned char*>(s_u8), scale2,
        static_cast<__nv_bfloat16*>(out_bf16) + static_cast<std::size_t>(r) * N, N, K);
  }
}

void launch_small_bf16_projs(const void* a0, const void* w0, void* c0, std::uint32_t n0,
                             const void* a1, const void* w1, void* c1, std::uint32_t n1,
                             const void* a2, const void* w2, void* c2, std::uint32_t n2,
                             std::uint32_t rows, std::uint32_t K, void* stream) {
  if (rows == 0) return;
  auto s = static_cast<cudaStream_t>(stream);
  if (rows == 1) {
    if (n0 > 0) detail_launch_dense_gemv_bf16(a0, w0, c0, n0, K, stream);
    if (n1 > 0) detail_launch_dense_gemv_bf16(a1, w1, c1, n1, K, stream);
    if (n2 > 0) detail_launch_dense_gemv_bf16(a2, w2, c2, n2, K, stream);
    return;
  }
  const std::uint32_t n_tiles = (n0 + 31) / 32 + (n1 + 31) / 32 + (n2 + 31) / 32;
  dim3 grid(n_tiles, (rows + 15) / 16, 1);
  inkling2_small_bf16_gemm_3<<<grid, 128, 0, s>>>(
      static_cast<const __nv_bfloat16*>(a0), static_cast<const __nv_bfloat16*>(w0),
      static_cast<__nv_bfloat16*>(c0), n0, static_cast<const __nv_bfloat16*>(a1),
      static_cast<const __nv_bfloat16*>(w1), static_cast<__nv_bfloat16*>(c1), n1,
      static_cast<const __nv_bfloat16*>(a2), static_cast<const __nv_bfloat16*>(w2),
      static_cast<__nv_bfloat16*>(c2), n2, rows, K);
}

void launch_router_logits(const void* x_bf16, const void* w_bf16, float* logits_f32,
                          std::uint32_t rows, std::uint32_t num_experts, std::uint32_t K,
                          void* stream) {
  if (rows == 0) return;
  auto s = static_cast<cudaStream_t>(stream);
  if (rows == 1) {
    detail_launch_dense_gemv_bf16_f32(x_bf16, w_bf16, logits_f32, num_experts, K, stream);
    return;
  }
  dim3 grid((num_experts + 31) / 32, (rows + 15) / 16, 1);
  inkling2_small_bf16_gemm_f32<<<grid, 128, 0, s>>>(
      static_cast<const __nv_bfloat16*>(x_bf16), static_cast<const __nv_bfloat16*>(w_bf16),
      logits_f32, rows, num_experts, K);
}

void launch_proj_gemv_mixed(const MixProjSeg* d_segs, std::uint32_t nseg,
                            std::uint32_t total_blocks, std::uint32_t K, void* stream) {
  if (nseg == 0 || total_blocks == 0) return;
  auto s = static_cast<cudaStream_t>(stream);
  inkling2_proj_gemv_mixed<<<total_blocks, 256, 0, s>>>(
      reinterpret_cast<const MixSeg*>(d_segs), nseg, K);
}

namespace {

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
    if (ov > val || (ov == val && oi < idx)) {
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
    val = (lane < 8) ? s_wval[lane] : -1e38f;
    idx = (lane < 8) ? s_widx[lane] : 0xFFFFFFFFu;
#pragma unroll
    for (int off = 4; off > 0; off >>= 1) {
      const float ov = __shfl_down_sync(0xFFu, val, off);
      const std::uint32_t oi = __shfl_down_sync(0xFFu, idx, off);
      if (ov > val || (ov == val && oi < idx)) {
        val = ov;
        idx = oi;
      }
    }
    if (lane == 0) {
      s_wval[0] = val;
      s_widx[0] = idx;
    }
  }
  __syncthreads();
  out_val = s_wval[0];
  out_idx = s_widx[0];
}

__global__ void topk_bf16_stage1(const __nv_bfloat16* __restrict__ logits, std::uint32_t valid_cols,
                                 std::uint32_t row_stride,
                                 const std::uint32_t* __restrict__ d_suppress,
                                 TopKEntry* __restrict__ block_out, std::uint32_t k) {
  const std::uint32_t row = blockIdx.y;
  const auto* row_logits = logits + static_cast<std::size_t>(row) * row_stride;
  const std::uint32_t suppress = d_suppress ? *d_suppress : 0xFFFFFFFFu;
  const std::uint32_t stride = gridDim.x * blockDim.x;
  const std::uint32_t tid = threadIdx.x;

  // Each thread keeps its top-4 candidates (exact for 200K vocab across 16,384 threads!).
  float tv[4] = {-1e38f, -1e38f, -1e38f, -1e38f};
  std::uint32_t ti[4] = {0xFFFFFFFFu, 0xFFFFFFFFu, 0xFFFFFFFFu, 0xFFFFFFFFu};
  for (std::uint32_t i = blockIdx.x * blockDim.x + tid; i < valid_cols; i += stride) {
    float v = (i == suppress) ? -1e30f : __bfloat162float(row_logits[i]);
    if (v > tv[3]) {
      tv[3] = v;
      ti[3] = i;
      if (tv[3] > tv[2]) {
        float bv = tv[2]; std::uint32_t bi = ti[2]; tv[2] = tv[3]; ti[2] = ti[3]; tv[3] = bv; ti[3] = bi;
      }
      if (tv[2] > tv[1]) {
        float bv = tv[1]; std::uint32_t bi = ti[1]; tv[1] = tv[2]; ti[1] = ti[2]; tv[2] = bv; ti[2] = bi;
      }
      if (tv[1] > tv[0]) {
        float bv = tv[0]; std::uint32_t bi = ti[0]; tv[0] = tv[1]; ti[0] = ti[1]; tv[1] = bv; ti[1] = bi;
      }
    }
  }

  // Extract this block's exact top-k from the 256 * 4 = 1,024 per-thread top candidates.
  TopKEntry* row_out = block_out + static_cast<std::size_t>(row) * gridDim.x * k;
  int head = 0;
  for (std::uint32_t r = 0; r < k; ++r) {
    const float cur_v = (head < 4) ? tv[head] : -1e38f;
    const std::uint32_t cur_i = (head < 4) ? ti[head] : 0xFFFFFFFFu;
    float best_v;
    std::uint32_t best_i;
    block_argmax_256(cur_v, cur_i, best_v, best_i);
    if (tid == 0) {
      row_out[blockIdx.x * k + r] = {best_v, best_i};
    }
    if (head < 4 && ti[head] == best_i) ++head;
  }
}

__global__ void topk_bf16_stage2(const TopKEntry* __restrict__ block_in, std::uint32_t total,
                                 TopKEntry* __restrict__ out, std::uint32_t k) {
  const std::uint32_t row = blockIdx.x;
  const TopKEntry* row_in = block_in + static_cast<std::size_t>(row) * total;
  TopKEntry* row_out = out + static_cast<std::size_t>(row) * k;
  const std::uint32_t tid = threadIdx.x;
  // total <= 64 * 64 = 4096 => at most 16 entries per thread!
  float lv[16];
  std::uint32_t li[16];
  int cnt = 0;
  for (std::uint32_t i = tid; i < total && cnt < 16; i += blockDim.x) {
    lv[cnt] = row_in[i].val;
    li[cnt] = row_in[i].id;
    ++cnt;
  }
  for (std::uint32_t r = 0; r < k; ++r) {
    float my_v = -1e38f;
    std::uint32_t my_i = 0xFFFFFFFFu;
    int my_slot = -1;
    for (int j = 0; j < cnt; ++j) {
      if (lv[j] > my_v || (lv[j] == my_v && li[j] < my_i)) {
        my_v = lv[j];
        my_i = li[j];
        my_slot = j;
      }
    }
    float best_v;
    std::uint32_t best_i;
    block_argmax_256(my_v, my_i, best_v, best_i);
    if (tid == 0) {
      row_out[r] = {best_v, best_i};
    }
    if (my_slot >= 0 && li[my_slot] == best_i) {
      lv[my_slot] = -1e38f;
      li[my_slot] = 0xFFFFFFFFu;
    }
  }
}

}  // namespace

void launch_topk_bf16(const void* logits_bf16, std::uint32_t n,
                      const std::uint32_t* d_suppress_tok, TopKEntry* d_tmp_block_topk,
                      TopKEntry* d_out_topk, std::uint32_t k, void* stream) {
  launch_topk_bf16_batch(logits_bf16, 1u, n, n, d_suppress_tok, d_tmp_block_topk, d_out_topk, k,
                         stream);
}

void launch_topk_bf16_batch(const void* logits_bf16, std::uint32_t rows, std::uint32_t valid_cols,
                            std::uint32_t row_stride, const std::uint32_t* d_suppress_tok,
                            TopKEntry* d_tmp_block_topk, TopKEntry* d_out_topk, std::uint32_t k,
                            void* stream) {
  if (rows == 0 || valid_cols == 0 || k == 0) return;
  if (k > kGpuTopKMax) k = kGpuTopKMax;
  auto s = static_cast<cudaStream_t>(stream);
  dim3 g1(kGpuTopKBlocks, rows, 1u);
  topk_bf16_stage1<<<g1, 256, 0, s>>>(static_cast<const __nv_bfloat16*>(logits_bf16), valid_cols,
                                      row_stride, d_suppress_tok, d_tmp_block_topk, k);
  topk_bf16_stage2<<<rows, 256, 0, s>>>(d_tmp_block_topk, kGpuTopKBlocks * k, d_out_topk, k);
}

}  // namespace glitter::inkling
