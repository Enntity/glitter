#pragma once

#include <cstddef>
#include <cstdint>

#if GLITTER_HAS_CUDA
#include <cuda_runtime.h>

namespace glitter::kernels::drama3 {

/// Zero-centered RMSNorm: `norm_out = (x + res_in) * rsqrt(mean(v^2) + eps) * (1 + w)`.
/// `res_in` and `res_out` may be nullptr. Supports `rows >= 1`.
void launch_zero_rmsnorm_bf16(const void* x, const void* res_in, const void* weight, void* norm_out,
                              void* res_out, int rows, int hidden, float eps, cudaStream_t stream);

/// Fused GDN causal conv1d (d_conv=4) + SiLU + per-head L2-norm on Q[0..2047] & K[2048..4095].
/// Works for both single-token decode (`seq_len=1`) and multi-token prefill (`seq_len=M`).
void launch_gdn_conv1d_silu_l2norm_bf16(float* conv_state, const void* qkv_in, const void* conv_w,
                                        void* qkv_out, int seq_len, int num_k_heads, int num_v_heads,
                                        int head_dim, cudaStream_t stream);

/// Fused GDN `in_proj_a` + `in_proj_b` BF16 GEMV + gate (`exp(-exp(A_log) * softplus(a+dt_bias))`)
/// and beta (`sigmoid(b)`) in ONE 32-warp launch (saves 60 launches/frame!).
void launch_gdn_ab_gate_beta_bf16(const void* x_bf16, const void* w_a_bf16, const void* w_b_bf16,
                                  const float* a_log_f32, const float* dt_bias_f32, float* gate_out,
                                  float* beta_out, int rows, int num_v_heads, int hidden,
                                  cudaStream_t stream);

/// Register-resident GDN recurrence (`k_dim = v_dim = 128`, 1 warp per v-column, 0 smem barriers).
/// Private `h_state` is stored coalesced as `[num_v_heads, v_dim, k_dim]` FP32 (`float4` load/store).
void launch_gdn_recurrence_bf16(float* h_state, const void* qkv_smooth, const float* gate_f32,
                                const float* beta_f32, void* y_out, int seq_len, int num_k_heads,
                                int num_v_heads, int head_dim, cudaStream_t stream);

/// Plain-weight per-head RMSNorm * SiLU(z): `out = (y * rsqrt(mean(y^2)+eps) * w) * silu(z)`.
/// NOTE: `linear_attn.norm` uses plain `w` (NOT zero-centered `1 + w`).
void launch_gdn_gated_rmsnorm_bf16(const void* y_bf16, const void* z_bf16, const void* norm_w_bf16,
                                   void* out_bf16, int seq_len, int num_v_heads, int head_dim,
                                   float eps, cudaStream_t stream);

/// FullAttn Q/Gate split + zero-centered Q/K norm + partial rotate-half RoPE + Paged KV append.
/// When `pos_dev != nullptr` (CUDA-graph decode), reads `pos = pos_dev[0]` with `rows = 1`.
void launch_fullattn_qkv_rope_paged_bf16(
    const void* q_gate_interleaved, const void* k_in, const void* v_in, const void* q_norm_w,
    const void* k_norm_w, void* q_out, void* gate_out, std::byte* kv_pool_base,
    std::size_t page_bytes, std::size_t v_offset_in_page, const std::uint32_t* block_table_dev,
    int tokens_per_page, int rows, int pos_start, const int* pos_dev, int num_q_heads,
    int num_kv_heads, int head_dim, int rotary_dim, float rope_theta, float eps,
    cudaStream_t stream);

/// FullAttn Paged Causal GQA + fused `sigmoid(gate)` multiply.
/// When `rows == 1` and `split_scratch != nullptr` (>= 400 KiB), uses 48-SM FlashDecoding Split-KV!
void launch_fullattn_paged_gqa_gated_bf16(const void* q_in, const void* gate_in,
                                          const std::byte* kv_pool_base, std::size_t page_bytes,
                                          std::size_t v_offset_in_page,
                                          const std::uint32_t* block_table_dev, int tokens_per_page,
                                          void* attn_out, float* split_scratch, int rows,
                                          int pos_start, const int* pos_dev, int num_q_heads,
                                          int num_kv_heads, int head_dim, cudaStream_t stream);

/// Parallel 48-SM coalesced MoE BF16 router GEMV + shared-gate sigmoid + top-K normalized softmax.
/// Uses `router_logits_buf` (`[rows, num_experts]` FP32) as scratch between the two launches.
void launch_moe_router_topk_bf16(const void* x_bf16, const void* router_w_bf16,
                                 const void* sh_gate_w_bf16, float* router_logits_buf,
                                 std::uint32_t* expert_ids_out, float* expert_weights_out,
                                 float* sh_scale_out, int rows, int num_experts, int hidden,
                                 int top_k, cudaStream_t stream,
                                 const std::int32_t* expert_remap = nullptr);

/// Fused contiguous-strided 2x-tiled NVFP4 Gate+Up+SwiGLU GEMV for top-K routed + optional 1 shared expert.
/// Reads `x` ONCE and writes `silu(gate)*up` directly (eliminates separate SwiGLU launch & up buf).
/// Pass `sh_gate_w == nullptr` when the shared expert runs separately in BF16.
/// Pass `expert_remap != nullptr` (`int32[num_experts]`, `-1` if pruned) for compact pruned slabs.
void launch_moe_gate_up_swiglu_shared_nvfp4(
    const void* x_bf16, const std::uint8_t* gate_w_slab, const std::uint8_t* gate_s_slab,
    const float* gate_s2, const std::uint8_t* up_w_slab, const std::uint8_t* up_s_slab,
    const float* up_s2, void* routed_act_out, const std::uint32_t* expert_ids,
    const std::uint8_t* sh_gate_w, const std::uint8_t* sh_gate_s, float sh_gate_s2,
    const std::uint8_t* sh_up_w, const std::uint8_t* sh_up_s, float sh_up_s2, void* sh_act_out,
    int rows, int inter, int hidden, int top_k, cudaStream_t stream,
    const std::int32_t* expert_remap = nullptr);

/// Contiguous-strided 4x-tiled NVFP4 Down GEMV (routed + optional shared) with hardware e2m1x2 unpack.
void launch_moe_down_shared_nvfp4(
    const void* routed_act, const std::uint8_t* down_w_slab, const std::uint8_t* down_s_slab,
    const float* down_s2, void* routed_down_out, const std::uint32_t* expert_ids,
    const void* sh_act, const std::uint8_t* sh_down_w, const std::uint8_t* sh_down_s,
    float sh_down_s2, void* sh_down_out, int rows, int hidden, int inter, int top_k,
    cudaStream_t stream, const std::int32_t* expert_remap = nullptr);

/// Fused residual + weighted top-K routed sum + gated shared expert sum.
void launch_moe_blend_resid_bf16(const void* resid_in, const void* routed_down,
                                 const float* expert_weights, const void* sh_down,
                                 const float* sh_scale, void* x_out, int rows, int hidden,
                                 int top_k, cudaStream_t stream);

/// Drama 3 AudioDecoder tower kernels.
void launch_embed_backbone_bf16(const std::uint32_t* frames, const void* embed_tokens,
                                const void* cb_embeds, void* out, int rows, int hidden,
                                int frame_width, int cb_vocab, std::uint32_t sem_start,
                                std::uint32_t sem_end, int backbone_cb_count, cudaStream_t stream);

void launch_shared_input_bf16(const std::uint32_t* frames, const void* cb_embeds, void* out,
                              int rows, int hidden, int frame_width, int cb_vocab,
                              std::uint32_t sem_start, std::uint32_t sem_end, int first_cb,
                              int end_cb, cudaStream_t stream);

void launch_eh_prep_bf16(const void* hidden_in, const void* tok_emb, const std::uint32_t* code_ids,
                         const std::uint32_t* is_sem, const void* shared_in, const void* enorm_w,
                         const void* hnorm_w, void* eh_out, int rows, int hidden, int vocab_size,
                         int has_shared, float eps, cudaStream_t stream);

void launch_tower_qkv_rope_cache_bf16(const void* qkv_in, const void* q_norm_w,
                                      const void* k_norm_w, void* q_out, void* gate_out,
                                      void* k_cache, void* v_cache, int rows, int pos_start,
                                      const int* pos_dev, int nq, int nkv, int head_dim,
                                      int rotary_dim, float rope_base, float eps,
                                      cudaStream_t stream);

void launch_tower_gqa_gated_bf16(const void* q_in, const void* gate_in, const void* k_cache,
                                 const void* v_cache, void* out, float* split_scratch, int rows,
                                 int pos_start, const int* pos_dev, int nq, int nkv, int head_dim,
                                 cudaStream_t stream);

/// Register-resident 1-CTA GPU top-K / top-P sampler for Drama 3 residual codebooks (`vocab<=4096`).
/// Reads `inv_temp_dev[0]`, `top_p_dev[0]`, and `rand_u_dev[0]` from device memory so the full
/// 13-layer AudioDecoder tower captures into ONE CUDA Graph with ZERO host syncs!
void launch_tower_sample_topk_topp_bf16(const void* logits_bf16, const float* inv_temp_dev,
                                        const float* top_p_dev, const float* rand_u_dev,
                                        std::uint32_t* next_code_id_dev,
                                        std::uint32_t* out_code_slot_dev, int vocab_size, int top_k,
                                        cudaStream_t stream);

/// Load-time BF16 -> FP8 E4M3 quantization with per-row FP32 scales (halves tower DRAM bandwidth!).
void launch_quant_bf16_to_fp8_rowscale(const void* w_bf16, std::uint8_t* w_fp8_out,
                                       float* row_scales_out, int M, int K, cudaStream_t stream);

/// Hardware SM121 FP8 E4M3 GEMV (`rows >= 1`, 2 rows/warp for `rows == 1`, batched `B <= 4`).
void launch_fp8_gemv_rows_bf16(void* out_bf16, const void* x_bf16, const std::uint8_t* w_fp8,
                               const float* row_scales, int rows, int M, int K,
                               cudaStream_t stream);

/// Fused single-token FP8 E4M3 Gate+Up SwiGLU GEMV (reads `x` ONCE for `w1` & `w3`!).
void launch_fp8_gemv_swiglu_bf16(void* out_bf16, const void* x_bf16, const std::uint8_t* gate_w_fp8,
                                 const float* gate_scales, const std::uint8_t* up_w_fp8,
                                 const float* up_scales, int M, int K, cudaStream_t stream);

/// Fast prefill dequant + cuBLAS BF16 Tensor-Core GEMM (`rows >= 16`).
void launch_dequant_fp8_to_bf16(const std::uint8_t* w_fp8, const float* row_scales,
                                void* w_bf16_out, int M, int K, cudaStream_t stream);
void launch_dequant_nvfp4_to_bf16(const std::uint8_t* w_packed, const std::uint8_t* w_scales,
                                  float s2, void* w_bf16_out, int M, int K, cudaStream_t stream);
bool gemm_bf16_tn(const void* x_bf16, const void* w_bf16, void* out_bf16, int rows, int M, int K,
                  cudaStream_t stream);

/// CFG `rows == 2` MoE expert deduplication entry (100% CUDA-graphable, zero accuracy change!).
struct Cfg2MoeEntry {
  std::int32_t phys_eid;  // -1 if unused or pruned
  std::uint8_t mask;      // bit 0 = cond row 0, bit 1 = uncond row 1 (0 = unused)
  std::uint8_t slot0;     // top-k slot index in row 0
  std::uint8_t slot1;     // top-k slot index in row 1
  std::uint8_t pad;
};

void launch_moe_dedup_cfg2(const std::uint32_t* expert_ids_2k, const std::int32_t* expert_remap,
                           Cfg2MoeEntry* entries_out, int top_k, cudaStream_t stream);

void launch_moe_gate_up_cfg2_nvfp4(
    const void* x_bf16, const std::uint8_t* gate_w_slab, const std::uint8_t* gate_s_slab,
    const float* gate_s2, const std::uint8_t* up_w_slab, const std::uint8_t* up_s_slab,
    const float* up_s2, void* routed_act_out, const Cfg2MoeEntry* entries,
    const std::uint8_t* sh_gate_w, const std::uint8_t* sh_gate_s, float sh_gate_s2,
    const std::uint8_t* sh_up_w, const std::uint8_t* sh_up_s, float sh_up_s2, void* sh_act_out,
    int inter, int hidden, int top_k, cudaStream_t stream);

void launch_moe_down_cfg2_nvfp4(
    const void* routed_act, const std::uint8_t* down_w_slab, const std::uint8_t* down_s_slab,
    const float* down_s2, void* routed_down_out, const Cfg2MoeEntry* entries, const void* sh_act,
    const std::uint8_t* sh_down_w, const std::uint8_t* sh_down_s, float sh_down_s2,
    void* sh_down_out, int hidden, int inter, int top_k, cudaStream_t stream);

/// Grouped-by-expert prefill MoE (`rows >= 4`): reads each active expert weight ONCE per 4 tokens!
void launch_moe_group_prefill(const std::uint32_t* expert_ids, std::uint32_t* offsets_out,
                              std::uint32_t* sorted_idx_out, int rows, int top_k, int num_experts,
                              cudaStream_t stream);
void launch_moe_gate_up_grouped_nvfp4(
    const void* x_bf16, const std::uint8_t* gate_w_slab, const std::uint8_t* gate_s_slab,
    const float* gate_s2, const std::uint8_t* up_w_slab, const std::uint8_t* up_s_slab,
    const float* up_s2, void* routed_act_out, const std::uint32_t* offsets,
    const std::uint32_t* sorted_idx, int num_experts, int inter, int hidden, int top_k,
    cudaStream_t stream, const std::int32_t* expert_remap = nullptr);
void launch_moe_down_grouped_nvfp4(
    const void* routed_act, const std::uint8_t* down_w_slab, const std::uint8_t* down_s_slab,
    const float* down_s2, void* routed_down_out, const std::uint32_t* offsets,
    const std::uint32_t* sorted_idx, int num_experts, int hidden, int inter, cudaStream_t stream,
    const std::int32_t* expert_remap = nullptr);

}  // namespace glitter::kernels::drama3

#endif  // GLITTER_HAS_CUDA
