#include "kernels_inkling.hpp"

#include <cmath>
#include <cuda_runtime.h>

#include "kernels/inkling2_head_ops.cu"
#include "kernels/inkling2_decode_attn.cu"
#include "kernels/inkling2_flash_prefill.cu"
#include "kernels/reshape_and_cache.cu"

namespace glitter::inkling {

void launch_msg_gates(const float* h_f32, const float* m_f32, const void* d0, const void* d1,
                      const void* d2, const void* f0, const void* f1, const void* f2,
                      const void* g0, const void* g1, const void* g2, float* z_scratch,
                      float* out_f32, std::uint32_t rows, std::uint32_t hidden, std::uint32_t rank,
                      std::uint32_t num_gates, std::uint64_t h_stride, std::uint64_t m_stride,
                      std::uint64_t out_stride, float eps, void* stream) {
  if (rows == 0 || num_gates == 0) return;
  auto s = static_cast<cudaStream_t>(stream);
  const auto* D0 = static_cast<const __nv_bfloat16*>(d0);
  const auto* D1 = static_cast<const __nv_bfloat16*>(d1 ? d1 : d0);
  const auto* D2 = static_cast<const __nv_bfloat16*>(d2 ? d2 : d0);
  const auto* F0 = static_cast<const __nv_bfloat16*>(f0);
  const auto* F1 = static_cast<const __nv_bfloat16*>(f1 ? f1 : f0);
  const auto* F2 = static_cast<const __nv_bfloat16*>(f2 ? f2 : f0);
  const auto* G0 = static_cast<const __nv_bfloat16*>(g0);
  const auto* G1 = static_cast<const __nv_bfloat16*>(g1 ? g1 : g0);
  const auto* G2 = static_cast<const __nv_bfloat16*>(g2 ? g2 : g0);

  dim3 zgrid((rank + 1) / 2, (rows + 7) / 8, num_gates);
  inkling2_msg_gate_z<<<zgrid, 64, 0, s>>>(h_f32, m_f32, D0, D1, D2, z_scratch, rows, hidden, rank,
                                           h_stride, m_stride, eps);
  dim3 ogrid((hidden + 31) / 32, (rows + 15) / 16, 1);
  inkling2_msg_gate_out<<<ogrid, 256, 0, s>>>(h_f32, m_f32, F0, F1, F2, G0, G1, G2, z_scratch,
                                              out_f32, rows, hidden, rank, num_gates, h_stride,
                                              m_stride, out_stride);
}

void launch_head_norm(const void* x_bf16, void* y_bf16, const void* scale_bf16,
                      const std::uint32_t* positions, std::uint32_t rows, std::uint32_t heads,
                      std::uint32_t head_dim, std::uint32_t mode, float value, float log_n_floor,
                      float log_alpha, void* stream) {
  if (rows == 0) return;
  auto s = static_cast<cudaStream_t>(stream);
  const std::uint32_t stride = heads * head_dim;
  const std::uint32_t grid_x =
      (head_dim == 16) ? ((rows * heads + 63) / 64) : ((rows * heads * 32 + 255) / 256);
  inkling2_head_norm<<<grid_x, 256, 0, s>>>(
      static_cast<const __nv_bfloat16*>(x_bf16), static_cast<__nv_bfloat16*>(y_bf16),
      static_cast<const __nv_bfloat16*>(scale_bf16), reinterpret_cast<const int*>(positions), rows,
      heads, head_dim, stride, stride, mode, value, log_n_floor, log_alpha);
}

void launch_kv_write(const void* k_bf16, const void* v_bf16, void* k_cache, void* v_cache,
                     const std::int64_t* slots, std::uint32_t rows, std::uint32_t nkv,
                     std::uint32_t hd, std::uint32_t block_size, void* stream) {
  if (rows == 0) return;
  auto s = static_cast<cudaStream_t>(stream);
  const std::uint32_t stride = nkv * hd;
  reshape_and_cache_flash<<<rows, 256, 0, s>>>(
      static_cast<const __nv_bfloat16*>(k_bf16), static_cast<const __nv_bfloat16*>(v_bf16),
      static_cast<__nv_bfloat16*>(k_cache), static_cast<__nv_bfloat16*>(v_cache),
      reinterpret_cast<const long long*>(slots), nkv, hd, block_size, stride, stride);
}

void launch_decode_attn(const void* q_bf16, const void* k_cache, const void* v_cache,
                        float* partials_f32, void* out_bf16, const int* block_table,
                        const std::uint32_t* positions, const void* rel_bf16,
                        const void* rel_proj_bf16, const void* sinks_bf16,
                        std::uint32_t max_blocks, std::uint32_t splits, std::uint32_t heads,
                        std::uint32_t kv_heads, std::uint32_t head_dim, std::uint32_t block_size,
                        std::uint32_t sliding_window, std::uint32_t d_rel,
                        std::uint32_t rel_extent, void* stream) {
  auto s = static_cast<cudaStream_t>(stream);
  const std::uint32_t eff_splits =
      (sliding_window > 0) ? std::max(1u, std::min(splits, (sliding_window + 63) / 64)) : splits;
  const float inv_sqrt_d = 1.0f / std::sqrt(static_cast<float>(head_dim));
  dim3 grid(kv_heads, eff_splits, 1);
  inkling2_decode_attn<<<grid, 256, 0, s>>>(
      static_cast<const __nv_bfloat16*>(q_bf16), static_cast<const __nv_bfloat16*>(k_cache),
      static_cast<const __nv_bfloat16*>(v_cache), partials_f32, block_table,
      reinterpret_cast<const int*>(positions), static_cast<const __nv_bfloat16*>(rel_bf16),
      static_cast<const __nv_bfloat16*>(rel_proj_bf16), max_blocks, heads, kv_heads, block_size,
      inv_sqrt_d, heads * head_dim, sliding_window, d_rel, rel_extent);
  dim3 cgrid(heads, 1, 1);
  inkling2_decode_attn_combine<<<cgrid, head_dim, 0, s>>>(
      partials_f32, static_cast<const __nv_bfloat16*>(sinks_bf16),
      static_cast<__nv_bfloat16*>(out_bf16), heads, eff_splits);
}

void launch_decode_attn_mr(const void* q_bf16, const void* k_cache, const void* v_cache,
                           float* partials_f32, void* out_bf16, const int* block_table,
                           const std::uint32_t* positions, const void* rel_bf16,
                           const void* rel_proj_bf16, const void* sinks_bf16,
                           std::uint32_t rows, std::uint32_t max_blocks, std::uint32_t splits,
                           std::uint32_t heads, std::uint32_t kv_heads, std::uint32_t head_dim,
                           std::uint32_t block_size, std::uint32_t sliding_window,
                           std::uint32_t d_rel, std::uint32_t rel_extent, void* stream) {
  if (rows == 0) return;
  if (rows == 1) {
    launch_decode_attn(q_bf16, k_cache, v_cache, partials_f32, out_bf16, block_table, positions,
                       rel_bf16, rel_proj_bf16, sinks_bf16, max_blocks, splits, heads, kv_heads,
                       head_dim, block_size, sliding_window, d_rel, rel_extent, stream);
    return;
  }
  auto s = static_cast<cudaStream_t>(stream);
  const std::uint32_t eff_splits =
      (sliding_window > 0) ? std::max(1u, std::min(splits, (sliding_window + 63) / 64)) : splits;
  const float inv_sqrt_d = 1.0f / std::sqrt(static_cast<float>(head_dim));
  const auto* Q = static_cast<const __nv_bfloat16*>(q_bf16);
  const auto* K = static_cast<const __nv_bfloat16*>(k_cache);
  const auto* V = static_cast<const __nv_bfloat16*>(v_cache);
  const auto* pos = reinterpret_cast<const int*>(positions);
  const auto* rel = static_cast<const __nv_bfloat16*>(rel_bf16);
  const auto* relp = static_cast<const __nv_bfloat16*>(rel_proj_bf16);
  const std::uint32_t q_stride = heads * head_dim;
  dim3 grid(kv_heads, eff_splits, 1);
  auto launch_mr_chunk = [&](std::uint32_t r0, std::uint32_t cnt) {
    const auto* Qc = Q + static_cast<std::size_t>(r0) * q_stride;
    float* Pc = partials_f32 +
                static_cast<std::size_t>(r0) * heads * eff_splits * (head_dim + 2u);
    const int* Posc = pos + r0;
    const auto* Relc = rel + static_cast<std::size_t>(r0) * heads * d_rel;
    switch (cnt) {
      case 1:
        inkling2_decode_attn<<<grid, 256, 0, s>>>(
            Qc, K, V, Pc, block_table, Posc, Relc, relp, 0u, heads, kv_heads, block_size,
            inv_sqrt_d, q_stride, sliding_window, d_rel, rel_extent);
        break;
      case 2:
        inkling2_decode_attn_mr2<<<grid, 256, 0, s>>>(
            Qc, K, V, Pc, block_table, Posc, Relc, relp, 0u, heads, kv_heads, block_size,
            inv_sqrt_d, q_stride, sliding_window, d_rel, rel_extent);
        break;
      case 3:
        inkling2_decode_attn_mr3<<<grid, 256, 0, s>>>(
            Qc, K, V, Pc, block_table, Posc, Relc, relp, 0u, heads, kv_heads, block_size,
            inv_sqrt_d, q_stride, sliding_window, d_rel, rel_extent);
        break;
      default:
        inkling2_decode_attn_mr4<<<grid, 256, 0, s>>>(
            Qc, K, V, Pc, block_table, Posc, Relc, relp, 0u, heads, kv_heads, block_size,
            inv_sqrt_d, q_stride, sliding_window, d_rel, rel_extent);
        break;
    }
  };
  // Keep MR <= 4 so o[MR][3][4] stays in registers with zero local-memory spilling!
  // For rows = 5..8, split into two zero-spill chunks (e.g. 4 + (rows - 4)).
  if (rows <= 4u) {
    launch_mr_chunk(0u, rows);
  } else {
    launch_mr_chunk(0u, 4u);
    launch_mr_chunk(4u, rows - 4u);
  }
  dim3 cgrid(heads, rows, 1);
  inkling2_decode_attn_combine<<<cgrid, head_dim, 0, s>>>(
      partials_f32, static_cast<const __nv_bfloat16*>(sinks_bf16),
      static_cast<__nv_bfloat16*>(out_bf16), heads, eff_splits);
}

void launch_flash_prefill_attn(const void* q_bf16, const void* k_cache, const void* v_cache,
                               void* gated_out_bf16, const void* gate_bf16, const int* block_table,
                               const void* rel_bf16, const void* rel_lanes_bf16,
                               const void* sinks_bf16, std::uint32_t q_len, std::uint32_t q_offset,
                               std::uint32_t heads, std::uint32_t kv_heads, std::uint32_t head_dim,
                               std::uint32_t block_size, std::uint32_t sliding_window,
                               std::uint32_t rel_extent, void* stream, void* wo_q_out,
                               void* wo_sf_out, float wo_inv_g_a) {
  if (q_len == 0) return;
  auto s = static_cast<cudaStream_t>(stream);
  constexpr std::uint32_t kFlashSmem = 4u * 16u * 88u * 2u;  // 11,264 B
  const std::uint32_t m_tiles = (q_len + 63) / 64;
  const float inv_sqrt_d = 1.0f / std::sqrt(static_cast<float>(head_dim));
  inkling2_flash_prefill<<<heads * m_tiles, 128, kFlashSmem, s>>>(
      static_cast<const __nv_bfloat16*>(q_bf16), static_cast<const __nv_bfloat16*>(k_cache),
      static_cast<const __nv_bfloat16*>(v_cache), static_cast<__nv_bfloat16*>(gated_out_bf16),
      static_cast<const __nv_bfloat16*>(gate_bf16), block_table,
      static_cast<const __nv_bfloat16*>(rel_bf16), static_cast<const uint2*>(rel_lanes_bf16),
      static_cast<const __nv_bfloat16*>(sinks_bf16), q_len, q_offset, heads, kv_heads, block_size,
      sliding_window, rel_extent, inv_sqrt_d, static_cast<unsigned char*>(wo_q_out),
      static_cast<unsigned char*>(wo_sf_out), wo_inv_g_a);
}

}  // namespace glitter::inkling
