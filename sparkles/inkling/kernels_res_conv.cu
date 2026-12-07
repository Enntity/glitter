#include "kernels_inkling.hpp"

#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include "kernels/inkling2_block_res.cu"
#include "kernels/inkling2_sconv.cu"
#include "kernels/inkling2_misc.cu"
#include "kernels/logit_softcap.cu"

namespace glitter::inkling {

namespace {

__global__ void inkling_embed_gather_kernel(const __nv_bfloat16* __restrict__ table,
                                            const std::uint32_t* __restrict__ ids,
                                            __nv_bfloat16* __restrict__ out, std::uint32_t hidden) {
  const std::uint32_t tok = blockIdx.x;
  const std::uint32_t id = ids[tok];
  const auto* src =
      reinterpret_cast<const uint4*>(table + static_cast<unsigned long long>(id) * hidden);
  auto* dst = reinterpret_cast<uint4*>(out + static_cast<unsigned long long>(tok) * hidden);
  const std::uint32_t nvec = hidden / 8;
  for (std::uint32_t i = threadIdx.x; i < nvec; i += blockDim.x) {
    dst[i] = src[i];
  }
}

}  // namespace

void launch_embed_gather(const void* embed_bf16, const std::uint32_t* token_ids, void* out_bf16,
                         std::uint32_t rows, std::uint32_t hidden, void* stream) {
  if (rows == 0) return;
  auto s = static_cast<cudaStream_t>(stream);
  inkling_embed_gather_kernel<<<rows, 256, 0, s>>>(static_cast<const __nv_bfloat16*>(embed_bf16),
                                                   token_ids, static_cast<__nv_bfloat16*>(out_bf16),
                                                   hidden);
}

void launch_block_res(const void* blocks_bf16, const float* partial_f32, const void* partial_bf16,
                      const float* queries_f32, float* out_f32, float* sums_scratch,
                      std::uint32_t rows, std::uint32_t hidden, std::uint32_t num_blocks,
                      std::uint64_t block_stride, std::uint32_t num_queries, float eps,
                      void* stream) {
  if (rows == 0) return;
  auto s = static_cast<cudaStream_t>(stream);
  const auto* blk = static_cast<const __nv_bfloat16*>(blocks_bf16);
  const auto* pbf = static_cast<const __nv_bfloat16*>(partial_bf16);
  if (rows > 64 && (hidden % 256 == 0) && (hidden / 8 <= 512)) {
    const std::uint32_t threads = hidden / 8;
    if (num_queries == 1) {
      inkling2_block_res_row_q1<<<rows, threads, 0, s>>>(
          blk, partial_f32, pbf, queries_f32, out_f32, rows, hidden, num_blocks, hidden,
          block_stride, 1u, eps, nullptr, nullptr, nullptr, nullptr, nullptr, 0.0f, nullptr,
          nullptr);
    } else {
      inkling2_block_res_row<<<rows, threads, 0, s>>>(
          blk, partial_f32, pbf, queries_f32, out_f32, rows, hidden, num_blocks, hidden,
          block_stride, num_queries, eps, nullptr, nullptr, nullptr, nullptr, nullptr, 0.0f,
          nullptr, nullptr);
    }
    return;
  }
  const std::uint32_t chunks = (hidden + 255) / 256;
  dim3 grid(chunks, rows, 1);
  inkling2_block_res_sums<<<grid, 256, 0, s>>>(blk, partial_f32, pbf, queries_f32, sums_scratch,
                                               hidden, num_blocks, hidden, block_stride,
                                               num_queries);
  inkling2_block_res_out<<<grid, 256, 0, s>>>(blk, partial_f32, pbf, sums_scratch, out_f32, rows,
                                              hidden, num_blocks, hidden, block_stride, num_queries,
                                              eps);
}

void launch_rmsnorms(const float* x_f32, const void* x_bf16, const void* w0, const void* w1,
                     const void* w2, void* y_bf16, std::uint32_t rows, std::uint32_t hidden,
                     std::uint32_t num_streams, std::uint64_t in_plane, float eps, void* stream) {
  if (rows == 0 || num_streams == 0) return;
  auto s = static_cast<cudaStream_t>(stream);
  dim3 grid(rows, num_streams, 1);
  inkling2_rmsnorm<<<grid, 256, 0, s>>>(
      x_f32, static_cast<const __nv_bfloat16*>(x_bf16), static_cast<const __nv_bfloat16*>(w0),
      static_cast<const __nv_bfloat16*>(w1 ? w1 : w0),
      static_cast<const __nv_bfloat16*>(w2 ? w2 : w0), static_cast<__nv_bfloat16*>(y_bf16), hidden,
      hidden, hidden, in_plane, static_cast<unsigned long long>(rows) * hidden, eps);
}

void launch_gate_mul(const void* a_bf16, const void* g_bf16, void* out_bf16,
                     std::uint32_t total_elems, void* stream) {
  if (total_elems == 0) return;
  auto s = static_cast<cudaStream_t>(stream);
  inkling2_gate_mul<<<(total_elems + 255) / 256, 256, 0, s>>>(
      static_cast<const __nv_bfloat16*>(a_bf16), static_cast<const __nv_bfloat16*>(g_bf16),
      static_cast<__nv_bfloat16*>(out_bf16), total_elems);
}

void launch_f32_to_bf16(const float* x_f32, void* out_bf16, std::uint32_t total_elems,
                        void* stream) {
  if (total_elems == 0) return;
  auto s = static_cast<cudaStream_t>(stream);
  inkling2_f32_to_bf16<<<(total_elems + 255) / 256, 256, 0, s>>>(
      x_f32, static_cast<__nv_bfloat16*>(out_bf16), total_elems);
}

void launch_logit_softcap(void* logits_bf16, std::uint32_t n, float cap, void* stream) {
  if (n == 0) return;
  auto s = static_cast<cudaStream_t>(stream);
  const std::uint32_t threads_needed = (n + 7) / 8;
  logit_softcap_bf16<<<(threads_needed + 255) / 256, 256, 0, s>>>(
      static_cast<__nv_bfloat16*>(logits_bf16), n, 1.0f / cap, cap);
}

void launch_short_conv(const void* x_bf16, void* plain_out_bf16, const void* res_x_bf16,
                       const float* res_r_in, float* res_r_out, void* finish_out_bf16,
                       bool restart_resid, ConvMode mode, float* const* state_ptrs,
                       std::uint32_t state_offset, const void* weight_bf16,
                       const void* dyn_taps_bf16, std::uint32_t rows, std::uint32_t channels,
                       std::uint32_t k, std::uint32_t dyn_stride, std::uint32_t head_dim,
                       void* stream) {
  if (rows == 0) return;
  auto s = static_cast<cudaStream_t>(stream);
  const std::uint32_t cblocks = (channels + 255) / 256;
  const bool roll = (rows == 1);
  __nv_bfloat16* out_p = (mode == ConvMode::Plain) ? static_cast<__nv_bfloat16*>(plain_out_bf16) : nullptr;
  const __nv_bfloat16* rx_p = (mode == ConvMode::AddTo) ? static_cast<const __nv_bfloat16*>(res_x_bf16) : nullptr;
  const float* rr_p = (mode == ConvMode::Finish) ? res_r_in : nullptr;
  float* rf_p = (mode == ConvMode::AddTo) ? res_r_out : nullptr;
  __nv_bfloat16* rb_p = (mode == ConvMode::Finish) ? static_cast<__nv_bfloat16*>(finish_out_bf16) : nullptr;

  dim3 grid(cblocks, rows, 1);
  inkling2_sconv<<<grid, 256, 0, s>>>(
      static_cast<const __nv_bfloat16*>(x_bf16), out_p, state_ptrs, state_offset, rows,
      static_cast<const __nv_bfloat16*>(weight_bf16),
      static_cast<const __nv_bfloat16*>(dyn_taps_bf16), rows, channels, k, channels, channels,
      dyn_stride, head_dim, roll ? 1u : 0u, rx_p, rr_p, rf_p, rb_p, restart_resid ? 1u : 0u);
  if (!roll) {
    dim3 sgrid(cblocks, 1, 1);
    inkling2_sconv_state<<<sgrid, 256, 0, s>>>(static_cast<const __nv_bfloat16*>(x_bf16),
                                               state_ptrs, state_offset, rows, 1u, channels, k,
                                               channels);
  }
}

void launch_kv_conv_norm_cache(const void* k_lin_bf16, const void* v_lin_bf16,
                               float* const* state_ptrs, std::uint32_t k_state_off,
                               std::uint32_t v_state_off, const void* kw_bf16, const void* vw_bf16,
                               const void* dyn_k_bf16, const void* dyn_v_bf16, void* k_pool,
                               void* v_pool, const std::int64_t* slots, std::uint32_t rows,
                               std::uint32_t dyn_stride, std::uint32_t block_size, float qk_clip,
                               float eps, void* stream) {
  if (rows == 0) return;
  auto s = static_cast<cudaStream_t>(stream);
  const std::uint32_t strips = (rows + INK_SC_STRIP - 1u) / INK_SC_STRIP;
  const std::uint32_t roll = (rows <= INK_SC_STRIP) ? 1u : 0u;
  dim3 grid(strips, 1u, 1u);
  inkling2_kv_conv_norm_cache<<<grid, 128, 0, s>>>(
      static_cast<const __nv_bfloat16*>(k_lin_bf16),
      static_cast<const __nv_bfloat16*>(v_lin_bf16), state_ptrs, k_state_off, v_state_off,
      static_cast<const __nv_bfloat16*>(kw_bf16), static_cast<const __nv_bfloat16*>(vw_bf16),
      static_cast<const __nv_bfloat16*>(dyn_k_bf16), static_cast<const __nv_bfloat16*>(dyn_v_bf16),
      static_cast<__nv_bfloat16*>(k_pool), static_cast<__nv_bfloat16*>(v_pool),
      reinterpret_cast<const long long*>(slots), rows, 1u, dyn_stride, block_size, 0u, roll,
      qk_clip, eps);
}

void launch_journal_save(float* const* state_ptrs, float* const* journal_ptrs,
                         std::uint32_t conv_f32s, void* stream) {
  if (conv_f32s == 0) return;
  auto s = static_cast<cudaStream_t>(stream);
  dim3 grid((conv_f32s + 1023u) / 1024u, 1u, 1u);
  inkling2_journal_save_batch<<<grid, 256, 0, s>>>(state_ptrs, journal_ptrs, conv_f32s, 1u);
}

void launch_journal_inputs(const void* x_bf16, unsigned char* const* journal_ptrs,
                           std::uint32_t dst_byte_off, std::uint32_t elems, void* stream) {
  if (elems == 0) return;
  auto s = static_cast<cudaStream_t>(stream);
  dim3 grid((elems + 2047u) / 2048u, 1u, 1u);
  inkling2_journal_inputs_batch<<<grid, 256, 0, s>>>(static_cast<const __nv_bfloat16*>(x_bf16),
                                                     journal_ptrs, dst_byte_off, elems, 1u);
}

void launch_journal_rollback(float* const* state_ptrs, const unsigned char* const* journal_ptrs,
                             const std::uint32_t* d_accepted, std::uint32_t k_verify,
                             std::uint32_t conv_state_bytes, std::uint32_t kv_dim,
                             std::uint32_t hidden, std::uint32_t conv_k,
                             std::uint32_t max_verify_rows, void* stream) {
  auto s = static_cast<cudaStream_t>(stream);
  const std::uint32_t max_c = (hidden > kv_dim) ? hidden : kv_dim;
  dim3 grid((max_c + 255u) / 256u, 1u, 4u);
  inkling2_rollback_batch<<<grid, 256, 0, s>>>(state_ptrs, journal_ptrs, d_accepted, k_verify,
                                               conv_state_bytes, kv_dim, hidden, conv_k,
                                               max_verify_rows, 1u);
}

namespace {

__global__ void pack_tap_bf16_kernel(const __nv_bfloat16* __restrict__ src,
                                     __nv_bfloat16* __restrict__ dst, std::uint32_t rows,
                                     std::uint32_t H, std::uint32_t tap_idx) {
  const std::uint32_t r = blockIdx.y;
  const std::uint32_t c = (blockIdx.x * blockDim.x + threadIdx.x) * 8u;
  if (r >= rows || c >= H) return;
  const auto* sp = reinterpret_cast<const uint4*>(src + static_cast<std::size_t>(r) * H + c);
  auto* dp = reinterpret_cast<uint4*>(dst + (static_cast<std::size_t>(r) * 4u + tap_idx) * H + c);
  *dp = *sp;
}

__global__ void mask_pad_logits_kernel(__nv_bfloat16* __restrict__ logits, std::uint32_t rows,
                                       std::uint32_t valid_cols, std::uint32_t row_stride) {
  const std::uint32_t r = blockIdx.x;
  const std::uint32_t pad = row_stride - valid_cols;
  const std::uint32_t i = threadIdx.x;
  if (r < rows && i < pad) {
    logits[static_cast<std::size_t>(r) * row_stride + valid_cols + i] =
        __ushort_as_bfloat16(0xFF80u);  // -INFINITY in BF16
  }
}

}  // namespace

void launch_pack_tap_bf16(const void* src_bf16, void* dst_4h_bf16, std::uint32_t rows,
                          std::uint32_t H, std::uint32_t tap_idx, void* stream) {
  if (rows == 0 || H == 0) return;
  auto s = static_cast<cudaStream_t>(stream);
  const std::uint32_t nvec = H / 8u;
  dim3 grid((nvec + 255u) / 256u, rows, 1u);
  pack_tap_bf16_kernel<<<grid, 256, 0, s>>>(static_cast<const __nv_bfloat16*>(src_bf16),
                                            static_cast<__nv_bfloat16*>(dst_4h_bf16), rows, H,
                                            tap_idx);
}

void launch_mask_pad_logits(void* logits_bf16, std::uint32_t rows, std::uint32_t valid_cols,
                            std::uint32_t row_stride, void* stream) {
  if (rows == 0 || valid_cols >= row_stride) return;
  auto s = static_cast<cudaStream_t>(stream);
  const std::uint32_t pad = row_stride - valid_cols;
  const std::uint32_t threads = (pad < 32u) ? 32u : ((pad + 31u) & ~31u);
  mask_pad_logits_kernel<<<rows, threads, 0, s>>>(static_cast<__nv_bfloat16*>(logits_bf16), rows,
                                                  valid_cols, row_stride);
}

}  // namespace glitter::inkling
