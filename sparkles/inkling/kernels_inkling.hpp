#pragma once

#include <cstddef>
#include <cstdint>
#include <utility>

namespace glitter::inkling {

enum class ConvMode : std::uint32_t {
  Plain = 0,
  AddTo = 1,
  Finish = 2,
};

struct MixProjSeg {
  const void* a;
  const void* w;
  const void* scale;  // nullptr => BF16 weight
  void* c;
  std::uint32_t n;
  std::uint32_t block0;
  float scale2;
  std::uint32_t pad;
};
static_assert(sizeof(MixProjSeg) == 48, "MixProjSeg must match MixSeg layout");

struct alignas(8) TopKEntry {
  float val;
  std::uint32_t id;
};

static constexpr std::uint32_t kGpuTopKMax = 64u;
static constexpr std::uint32_t kGpuTopKBlocks = 64u;
static constexpr std::uint32_t kVerifyMaxRows = 8u;

void launch_embed_gather(const void* embed_bf16, const std::uint32_t* token_ids, void* out_bf16,
                         std::uint32_t rows, std::uint32_t hidden, void* stream);

void launch_block_res(const void* blocks_bf16, const float* partial_f32, const void* partial_bf16,
                      const float* queries_f32, float* out_f32, float* sums_scratch,
                      std::uint32_t rows, std::uint32_t hidden, std::uint32_t num_blocks,
                      std::uint64_t block_stride, std::uint32_t num_queries, float eps,
                      void* stream);

void launch_msg_gates(const float* h_f32, const float* m_f32, const void* d0, const void* d1,
                      const void* d2, const void* f0, const void* f1, const void* f2,
                      const void* g0, const void* g1, const void* g2, float* z_scratch,
                      float* out_f32, std::uint32_t rows, std::uint32_t hidden, std::uint32_t rank,
                      std::uint32_t num_gates, std::uint64_t h_stride, std::uint64_t m_stride,
                      std::uint64_t out_stride, float eps, void* stream);

void launch_rmsnorms(const float* x_f32, const void* x_bf16, const void* w0, const void* w1,
                     const void* w2, void* y_bf16, std::uint32_t rows, std::uint32_t hidden,
                     std::uint32_t num_streams, std::uint64_t in_plane, float eps, void* stream);

void launch_nvfp4_linear(const void* x_bf16, const void* w_u8, const void* s_u8, float scale2,
                         void* out_bf16, void* quant_scratch, std::uint32_t rows, std::uint32_t N,
                         std::uint32_t K, void* stream);

/// Tensor-core skinny W4A16 (M=1..16, K%64==0) supporting 1 or 2 fused output projections sharing x_bf16.
void launch_skinny_w4a16(const void* x_bf16, std::uint32_t rows, std::uint32_t K,
                         std::uint32_t c_stride, const void* w0, const void* s0, float s2_0,
                         void* out0, std::uint32_t n0, const void* w1, const void* s1, float s2_1,
                         void* out1, std::uint32_t n1, void* stream);

void launch_proj_gemv_mixed(const MixProjSeg* d_segs, std::uint32_t nseg,
                            std::uint32_t total_blocks, std::uint32_t K, void* stream);

void launch_small_bf16_projs(const void* a0, const void* w0, void* c0, std::uint32_t n0,
                             const void* a1, const void* w1, void* c1, std::uint32_t n1,
                             const void* a2, const void* w2, void* c2, std::uint32_t n2,
                             std::uint32_t rows, std::uint32_t K, void* stream);

void launch_router_logits(const void* x_bf16, const void* w_bf16, float* logits_f32,
                          std::uint32_t rows, std::uint32_t num_experts, std::uint32_t K,
                          void* stream);

void launch_head_norm(const void* x_bf16, void* y_bf16, const void* scale_bf16,
                      const std::uint32_t* positions, std::uint32_t rows, std::uint32_t heads,
                      std::uint32_t head_dim, std::uint32_t mode, float value, float log_n_floor,
                      float log_alpha, void* stream);

void launch_short_conv(const void* x_bf16, void* plain_out_bf16, const void* res_x_bf16,
                       const float* res_r_in, float* res_r_out, void* finish_out_bf16,
                       bool restart_resid, ConvMode mode, float* const* state_ptrs,
                       std::uint32_t state_offset, const void* weight_bf16,
                       const void* dyn_taps_bf16, std::uint32_t rows, std::uint32_t channels,
                       std::uint32_t k, std::uint32_t dyn_stride, std::uint32_t head_dim,
                       void* stream);

/// Fused 1-launch K+V sconv (k=4) + K L2-clip + V RMSNorm + paged BF16 KV cache write (rows <= 32).
void launch_kv_conv_norm_cache(const void* k_lin_bf16, const void* v_lin_bf16,
                               float* const* state_ptrs, std::uint32_t k_state_off,
                               std::uint32_t v_state_off, const void* kw_bf16, const void* vw_bf16,
                               const void* dyn_k_bf16, const void* dyn_v_bf16, void* k_pool,
                               void* v_pool, const std::int64_t* slots, std::uint32_t rows,
                               std::uint32_t dyn_stride, std::uint32_t block_size, float qk_clip,
                               float eps, void* stream);

/// Exact verify conv journal save / input capture / rollback for B=1 speculative verification.
void launch_journal_save(float* const* state_ptrs, float* const* journal_ptrs,
                         std::uint32_t conv_f32s, void* stream);
void launch_journal_inputs(const void* x_bf16, unsigned char* const* journal_ptrs,
                           std::uint32_t dst_byte_off, std::uint32_t elems, void* stream);
void launch_journal_rollback(float* const* state_ptrs, const unsigned char* const* journal_ptrs,
                             const std::uint32_t* d_accepted, std::uint32_t k_verify,
                             std::uint32_t conv_state_bytes, std::uint32_t kv_dim,
                             std::uint32_t hidden, std::uint32_t conv_k,
                             std::uint32_t max_verify_rows, void* stream);

void launch_kv_write(const void* k_bf16, const void* v_bf16, void* k_cache, void* v_cache,
                     const std::int64_t* slots, std::uint32_t rows, std::uint32_t nkv,
                     std::uint32_t hd, std::uint32_t block_size, void* stream);

void launch_decode_attn(const void* q_bf16, const void* k_cache, const void* v_cache,
                        float* partials_f32, void* out_bf16, const int* block_table,
                        const std::uint32_t* positions, const void* rel_bf16,
                        const void* rel_proj_bf16, const void* sinks_bf16,
                        std::uint32_t max_blocks, std::uint32_t splits, std::uint32_t heads,
                        std::uint32_t kv_heads, std::uint32_t head_dim, std::uint32_t block_size,
                        std::uint32_t sliding_window, std::uint32_t d_rel,
                        std::uint32_t rel_extent, void* stream);

/// Multi-row (rows=2..8) shared-KV verify attention + combine (reads KV cache ONCE across all rows!).
void launch_decode_attn_mr(const void* q_bf16, const void* k_cache, const void* v_cache,
                           float* partials_f32, void* out_bf16, const int* block_table,
                           const std::uint32_t* positions, const void* rel_bf16,
                           const void* rel_proj_bf16, const void* sinks_bf16,
                           std::uint32_t rows, std::uint32_t max_blocks, std::uint32_t splits,
                           std::uint32_t heads, std::uint32_t kv_heads, std::uint32_t head_dim,
                           std::uint32_t block_size, std::uint32_t sliding_window,
                           std::uint32_t d_rel, std::uint32_t rel_extent, void* stream);

void launch_flash_prefill_attn(const void* q_bf16, const void* k_cache, const void* v_cache,
                               void* gated_out_bf16, const void* gate_bf16, const int* block_table,
                               const void* rel_bf16, const void* rel_lanes_bf16,
                               const void* sinks_bf16, std::uint32_t q_len, std::uint32_t q_offset,
                               std::uint32_t heads, std::uint32_t kv_heads, std::uint32_t head_dim,
                               std::uint32_t block_size, std::uint32_t sliding_window,
                               std::uint32_t rel_extent, void* stream,
                               void* wo_q_out = nullptr, void* wo_sf_out = nullptr,
                               float wo_inv_g_a = 128.0f);

void launch_swizzle_sf_nvfp4(const void* src_u8, void* dst_u8, std::uint32_t R,
                             std::uint32_t K_blks, void* stream);

void launch_quant_fp4_swizzled(const void* x_bf16, void* q_out, void* s_swz_out,
                               std::uint32_t rows, std::uint32_t K, float inv_g_a, void* stream);

/// Native Blackwell cuBLASLt NVFP4 (`260-304 TFLOPS` on GB10) prefill GEMM support.
bool cublaslt_nvfp4_available();
void cublaslt_nvfp4_prewarm(const std::pair<std::uint32_t, std::uint32_t>* shapes,
                            std::size_t n_shapes, std::uint32_t max_chunk, void* stream);
bool cublaslt_nvfp4_gemm(const void* act_fp4, const void* act_sf, const void* w_fp4,
                         const void* w_sf, float alpha, void* out_bf16, std::uint32_t M,
                         std::uint32_t N, std::uint32_t K, void* stream);

void launch_gate_mul(const void* a_bf16, const void* g_bf16, void* out_bf16,
                     std::uint32_t total_elems, void* stream);

void launch_f32_to_bf16(const float* x_f32, void* out_bf16, std::uint32_t total_elems,
                        void* stream);

void launch_moe_route(const float* logits_f32, const float* bias_f32, std::uint32_t* ids_out,
                      float* weights_out, std::uint32_t rows, std::uint32_t num_experts,
                      std::uint32_t top_k, float route_scale, void* stream);

void launch_moe_nvfp4(const void* x_bf16, const void* w13_u8, const void* w13_s,
                      const float* w13_s2, const void* w2_u8, const void* w2_s, const float* w2_s2,
                      const std::uint32_t* expert_ids, const float* weights, void* out_bf16,
                      void* act_scratch, void* y_scratch, void* gu_scratch, void* sort_scratch,
                      std::uint32_t rows, std::uint32_t top_k, std::uint32_t hidden,
                      std::uint32_t inter, std::uint32_t num_experts, float gate_softcap,
                      float up_softcap, int num_sms, void* stream);

void launch_logit_softcap(void* logits_bf16, std::uint32_t n, float cap, void* stream);

void launch_topk_bf16(const void* logits_bf16, std::uint32_t n,
                      const std::uint32_t* d_suppress_tok, TopKEntry* d_tmp_block_topk,
                      TopKEntry* d_out_topk, std::uint32_t k, void* stream);

/// Batched GPU Top-K across `rows` rows of stride `row_stride` (`valid_cols <= row_stride`).
void launch_topk_bf16_batch(const void* logits_bf16, std::uint32_t rows, std::uint32_t valid_cols,
                            std::uint32_t row_stride, const std::uint32_t* d_suppress_tok,
                            TopKEntry* d_tmp_block_topk, TopKEntry* d_out_topk, std::uint32_t k,
                            void* stream);

/// Copy `[rows, H]` tap into interleaved `[rows, 4, H]` buffer at tap_idx (0..3).
void launch_pack_tap_bf16(const void* src_bf16, void* dst_4h_bf16, std::uint32_t rows,
                          std::uint32_t H, std::uint32_t tap_idx, void* stream);

/// Fill padded columns `[valid_cols, row_stride)` of `[rows, row_stride]` BF16 logits with -inf.
void launch_mask_pad_logits(void* logits_bf16, std::uint32_t rows, std::uint32_t valid_cols,
                            std::uint32_t row_stride, void* stream);

// ── DFlash2 Drafter Kernels (kernels_dflash2.cu) ──
void launch_fp8_quantize_rows(const void* w_bf16, void* w_fp8, float* row_scales,
                              std::uint32_t N, std::uint32_t K, void* stream);

void launch_fp8_linear_bf16(const void* x_bf16, const void* w_fp8, const float* row_scales,
                            void* out_bf16, std::uint32_t rows, std::uint32_t N, std::uint32_t K,
                            void* stream);

void launch_bf16_linear_small_m(const void* x_bf16, const void* w_bf16, void* out_bf16,
                                std::uint32_t rows, std::uint32_t N, std::uint32_t K,
                                void* stream);

void launch_dflash2_rms_norm(const void* x_bf16, const void* w_bf16, void* y_bf16,
                             std::uint32_t rows, std::uint32_t dim, float eps, void* stream);

void launch_dflash2_conv(const void* x_bf16, const void* delta_bf16, const void* base_bf16,
                         void* y_bf16, std::uint32_t gamma, std::uint32_t hidden,
                         std::uint32_t group_size, std::uint32_t num_groups, std::uint32_t taps,
                         void* stream);

void launch_dflash2_rope_neox(void* q_bf16, void* k_bf16, const std::uint32_t* d_pos,
                              std::uint32_t rows, std::uint32_t nq, std::uint32_t nkv,
                              std::uint32_t head_dim, float theta, void* stream);

void launch_dflash2_ring_kv_write(const void* k_bf16, const void* v_bf16, void* k_ring,
                                  void* v_ring, const std::uint32_t* d_slots, std::uint32_t rows,
                                  std::uint32_t kv_dim, void* stream);

void launch_dflash2_bidir_attn(const void* q_bf16, const void* k_ring, const void* v_ring,
                               const void* k_noise, const void* v_noise, float* partials_f32,
                               void* out_bf16, const std::uint32_t* d_ctx_ring_info,
                               std::uint32_t gamma, std::uint32_t ring_cap, std::uint32_t nq,
                               std::uint32_t nkv, std::uint32_t head_dim, void* stream);

void launch_dflash2_silu_mul(const void* gate_bf16, const void* up_bf16, void* out_bf16,
                             std::uint32_t total_elems, void* stream);

void launch_dflash2_res_add(void* dst_bf16, const void* add_bf16, std::uint32_t total_elems,
                            void* stream);

void launch_dflash2_candidate_selector(const void* logits_bf16, const void* proj_hidden_bf16,
                                       const void* pred_cb_bf16, const void* succ_cb_bf16,
                                       std::uint32_t* d_out_tokens, const std::uint32_t* d_anchor,
                                       std::uint32_t gamma, std::uint32_t vocab_stride,
                                       std::uint32_t rank, std::uint32_t top_k,
                                       std::uint32_t* d_scratch, void* stream);

}  // namespace glitter::inkling
