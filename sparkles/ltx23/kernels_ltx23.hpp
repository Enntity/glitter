#pragma once

#include <cstddef>
#include <cstdint>

#if GLITTER_HAS_CUDA
#include <cuda_runtime.h>
#endif

namespace glitter::kernels::ltx23 {

#if GLITTER_HAS_CUDA

bool init_blas();
void shutdown_blas();

bool gemm_bf16_tn(const void* act_bf16, const void* weight_bf16, void* out_bf16, int m, int n,
                  int k, cudaStream_t stream);

// SM121 cuBLASLt NVFP4 (`CUDA_R_4F_E2M1` + `VEC16_UE4M3`) with load-time top-16 autotune cache.
bool nvfp4_cublaslt_available();
std::size_t nvfp4_swizzled_sf_bytes(int rows, int k);
void launch_swizzle_sf_nvfp4(const std::uint8_t* src_nk_fp8, std::uint8_t* dst_swz, int n, int k,
                             cudaStream_t stream);
void launch_quant_fp4_swizzled_bf16(const void* act_bf16, std::uint8_t* q_out,
                                    std::uint8_t* sf_swz_out, int m, int k, cudaStream_t stream);
// MXFP8: E4M3 with one power of two for each 32 values.
// `launch_swizzle_sf_nvfp4` places its scales too, when told half the columns. In `nvfp4_cublaslt_prewarm` a shape
// is MXFP8 with 0x80 in its fourth number.
void launch_quant_fp8_swizzled_bf16(const void* x_bf16, std::uint8_t* q_out, std::uint8_t* sf_swz_out,
                                    int rows, int k, cudaStream_t stream);
bool mxfp8_cublaslt_gemm_tn(const void* act_bf16, std::uint8_t* act_fp8_ws, std::uint8_t* act_sf_ws,
                            const std::uint8_t* weight_fp8, const std::uint8_t* weight_sf_swizzled,
                            void* out_bf16, int m, int n, int k, cudaStream_t stream);
/// For the self-test: how far an MXFP8 product is from the BF16 one, as a share of it. Below 0 is a failure.
float mxfp8_gemm_error();
// 2-level NVFP4 weight quantizer (matches tools/pack_ltx23.py scale2 convention; for load-time gate weights).
void launch_quant_fp4_weight_2level_bf16(const void* w_bf16, std::uint8_t* q_out,
                                         std::uint8_t* sf_swz_out, float inv_scale2, int n, int k,
                                         cudaStream_t stream);
void nvfp4_cublaslt_prewarm(const int (*shapes_mnkb)[4], std::size_t n_shapes, cudaStream_t stream);
bool nvfp4_cublaslt_gemm_prequant_bias_tn(const std::uint8_t* act_fp4, const std::uint8_t* act_sf,
                                          const std::uint8_t* weight_packed,
                                          const std::uint8_t* weight_sfb_swizzled, float scale2,
                                          const void* bias_bf16_opt, void* out_bf16, int m, int n,
                                          int k, cudaStream_t stream);
// SM121 hardware-fused NVFP4 GEMM + Bias + GELU -> direct NVFP4 E2M1 + swizzled VEC16_UE4M3 scales!
// Eliminates the intermediate [m, 16384] BF16 DRAM round-trip and bias_gelu_quant_fp4_kernel!
// NOTE: `out_fp4`/`out_sf` MUST NOT alias `act_fp4`/`act_sf`! `c_dummy_bf16` must be a valid device ptr.
bool nvfp4_cublaslt_gemm_prequant_gelu_bias_fp4out_tn(
    const std::uint8_t* act_fp4, const std::uint8_t* act_sf, const std::uint8_t* weight_packed,
    const std::uint8_t* weight_sfb_swizzled, float scale2, const void* bias_bf16,
    void* c_dummy_bf16, std::uint8_t* out_fp4, std::uint8_t* out_sf, int m, int n, int k,
    cudaStream_t stream);
bool nvfp4_cublaslt_gemm_prequant_tn(const std::uint8_t* act_fp4, const std::uint8_t* act_sf,
                                     const std::uint8_t* weight_packed,
                                     const std::uint8_t* weight_sfb_swizzled, float scale2,
                                     void* out_bf16, int m, int n, int k, cudaStream_t stream);
bool nvfp4_cublaslt_gemm_tn(const void* act_bf16, const std::uint8_t* weight_packed,
                            const std::uint8_t* weight_sfb_swizzled, float scale2, void* out_bf16,
                            int m, int n, int k, void* workspace, std::size_t workspace_bytes,
                            cudaStream_t stream);

// 1-pass RMSNorm (no affine weight) + AdaLN(shift, scale) -> NVFP4 (+ optional L2-hot BF16 for gates).
// Supports per-token timestep index: row < n_clean uses t_mod row 0; row >= n_clean uses t_mod row (k_ts > 1 ? 1 : 0).
// t_mod layout: [k_ts, num_slots, dim] BF16; block_sst layout: [sst_rows, dim] BF16.
void launch_rmsnorm_adaln_dual_bf16_fp4(
    const void* x_bf16, const void* block_sst, const void* t_mod, void* norm_bf16_opt,
    std::uint8_t* q_out, std::uint8_t* sf_swz_out, int rows, int dim, int n_clean, int k_ts,
    int num_slots, int shift_slot, int scale_slot, float eps, cudaStream_t stream);

// 1-pass Multi-Row (4 rows/block) RMSNorm + AdaLN -> NVFP4 + FUSED In-Register Exact BF16 Gate!
// Eliminates writing `norm_v_` to DRAM AND eliminates the separate cuBLAS BF16 gate GEMM!
// Requires (rows % 4) == 0, num_heads == 32, dim == 4096.
void launch_rmsnorm_adaln_fp4_gate(
    const void* x_bf16, const void* block_sst, const void* t_mod, const void* gate_w_bf16,
    void* gate_logits_out, std::uint8_t* q_out, std::uint8_t* sf_swz_out, int rows, int dim,
    int num_heads, int n_clean, int k_ts, int num_slots, int shift_slot, int scale_slot, float eps,
    cudaStream_t stream);

// 1-pass FUSED Gated Residual Update (vx += (gemm+b)*gate) + NEXT RMSNorm + AdaLN -> NVFP4 (+ opt BF16).
// Eliminates 1 full-sequence BF16 DRAM read of vx per sub-layer (4x/layer = 1.54 GB/step!).
// Pass norm_bf16_opt != nullptr when the next sub-layer needs exact BF16 attention gate logits.
void launch_resid_gate_rmsnorm_adaln_fp4(
    const void* gemm_out, const void* bias, const void* resid_sst, const void* resid_t_mod,
    void* vx_inout, int resid_mode, int resid_num_slots, int resid_gate_slot,
    const void* next_sst, const void* next_t_mod, int next_num_slots, int next_shift_slot,
    int next_scale_slot, void* norm_bf16_opt, std::uint8_t* q_out, std::uint8_t* sf_swz_out,
    int rows, int dim, int n_clean, int k_ts, float eps, cudaStream_t stream,
    std::uint8_t* q_aux_opt = nullptr, std::uint8_t* sf_aux_opt = nullptr,
    int aux_shift_slot = 0, int aux_scale_slot = 0);

// 1-pass Multi-Row (4 rows/block) FUSED Residual Update + NEXT RMSNorm + AdaLN -> NVFP4 + Exact BF16 Gate!
// Optionally emits a second AdaLN NVFP4 output (v2a_shift/scale -> q_v2a_opt/sf_v2a_opt) from the
// exact same normalized `vx_pre_av` in ONE DRAM pass (eliminating epilogue + 2 extra vx_ reads!).
void launch_resid_gate_rmsnorm_adaln_fp4_gate(
    const void* gemm_out, const void* bias, const void* resid_sst, const void* resid_t_mod,
    void* vx_inout, int resid_mode, int resid_num_slots, int resid_gate_slot,
    const void* next_sst, const void* next_t_mod, int next_num_slots, int next_shift_slot,
    int next_scale_slot, const void* gate_w_bf16, void* gate_logits_out, std::uint8_t* q_out,
    std::uint8_t* sf_swz_out, int rows, int dim, int num_heads, int n_clean, int k_ts, float eps,
    cudaStream_t stream, std::uint8_t* q_aux_opt = nullptr, std::uint8_t* sf_aux_opt = nullptr,
    int aux_shift_slot = 0, int aux_scale_slot = 0);

// Pure BF16 RMSNorm + AdaLN (for non-NVFP4 fallback or tiny sequences).
void launch_rmsnorm_adaln_bf16(const void* x_bf16, const void* block_sst, const void* t_mod,
                               void* out_bf16, int rows, int dim, int n_clean, int k_ts,
                               int num_slots, int shift_slot, int scale_slot, float eps,
                               cudaStream_t stream);

// Pure LayerNorm (no affine) + AdaLN for final output head (`norm_out` in LTXModel._process_output).
// embedded_t layout: [k_ts, dim] BF16 (broadcast onto both shift=0 and scale=1 slots!).
void launch_layernorm_out_adaln_bf16(const void* x_bf16, const void* out_sst,
                                     const void* embedded_t, void* out_bf16, int rows, int dim,
                                     int n_clean, int k_ts, float eps, cudaStream_t stream);

// Prompt context AdaLN modulation: out = ctx * (1 + psst[1] + p_t[1]) + (psst[0] + p_t[0]) -> NVFP4 + optional BF16.
void launch_prompt_adaln_quant_fp4_bf16(const void* ctx_bf16, const void* block_psst,
                                        const void* prompt_t_mod, void* out_bf16_opt,
                                        std::uint8_t* q_out, std::uint8_t* sf_swz_out, int rows,
                                        int dim, cudaStream_t stream);

// Fused Split-QKV + Bias + Full-Dim RMSNorm(Q,K) + Per-Head Split-RoPE(Q,K) in ONE kernel!
// rope_cs layout: [rows, dim/2] float2 (cos, sin) matching LTX-2.3 LTXRopeType.SPLIT.
void launch_qkv_split_rmsnorm_splitrope_bf16(const void* qkv_gemm, const void* bias,
                                             const void* qn_w, const void* kn_w,
                                             const float* rope_cs, void* q_out, void* k_out,
                                             void* v_out, int rows, int dim, int num_heads,
                                             int head_dim, float eps, cudaStream_t stream);

// In-place Q+K Full-Dim RMSNorm + Split-RoPE inside strided QKV buffer (row stride = 3*dim).
// Assumes bias was already fused into QKV GEMM via CUBLASLT_EPILOGUE_BIAS -> zero V read/write!
// Optional k_carry_dst/v_carry_dst fuses the clean-prefix KV copy for rows < n_clean_copy!
void launch_qk_rmsnorm_splitrope_strided_bf16(void* qkv_inout, const void* qn_w, const void* kn_w,
                                              const float* rope_cs, int rows, int dim,
                                              int num_heads, int head_dim, float eps,
                                              cudaStream_t stream, void* k_carry_dst = nullptr,
                                              void* v_carry_dst = nullptr, int n_clean_copy = 0);

// Fused Bias + Full-Dim RMSNorm (+ optional Split-RoPE when rope_cs != nullptr).
void launch_bias_rmsnorm_splitrope_bf16(const void* gemm_out, const void* bias, const void* norm_w,
                                        const float* rope_cs_opt, void* dst, int rows, int dim,
                                        int num_heads, int head_dim, float eps,
                                        cudaStream_t stream);

// Fused Per-Head Attention Gate (2 * sigmoid(gate_logits + gate_bias)) * attn_out -> NVFP4 (+ opt BF16).
void launch_head_gate_quant_fp4_bf16(const void* attn_out, const void* gate_logits,
                                     const void* gate_bias, void* out_bf16_opt, std::uint8_t* q_out,
                                     std::uint8_t* sf_swz_out, int rows, int dim, int num_heads,
                                     int head_dim, cudaStream_t stream);

// Fused Bias + GeLU(tanh-approx) -> NVFP4 packed + 128x4 swizzled scales (zero 16384-wide DRAM!).
void launch_bias_gelu_quant_fp4_bf16(const void* gemm_out, const void* bias, std::uint8_t* q_out,
                                     std::uint8_t* sf_swz_out, int rows, int cols,
                                     cudaStream_t stream);

// Vectorized Bias + optional Act (0=none, 1=gelu, 3=silu) + optional Residual/Gated Residual.
// resid_mode: 0=store, 1=dst+=v, 2=dst+=v*(sst[gate_slot]+t_mod[t_idx,gate_slot]),
//             3=dst+=v*(sst[gate_slot]+t_mod_broadcast[0]) (for A2V/V2A cross gate!).
void launch_epilogue_bf16(const void* gemm_out, const void* bias, const void* block_sst,
                          const void* t_mod, void* dst, int rows, int cols, int n_clean, int k_ts,
                          int num_slots, int act_mode, int resid_mode, int gate_slot,
                          cudaStream_t stream);

// Tensor-Core FlashAttention-2 BF16 (non-causal, SM80+/SM121!)
// Supports zero-copy prefix KV cache: when k_carry != nullptr && n_carry > 0,
// attends over [K_carry(n_carry), K(seq_kv_new)] without any concatenation copy!
void launch_flash_attn_d128_bf16(const void* q, const void* k, const void* v, void* out, int seq_q,
                                 int seq_kv_new, int num_heads, const void* k_carry,
                                 const void* v_carry, int n_carry, cudaStream_t stream,
                                 int reg_start = 0, float reg_log2_bias = 0.0f);

// Fused Tensor-Core FlashAttention-2 (d=128) + Per-Head Gate + NVFP4 Quant+Swizzle Epilogue!
// Eliminates attn_out BF16 DRAM round-trip + separate head_gate_quant kernel.
// Supports arbitrary row strides (e.g., 3*dim for in-place QKV self-attention!).
// Requires (seq_q & 127) == 0. gate_bias_opt may be nullptr if already fused into gate_logits.
void launch_flash_attn_d128_gated_fp4(const void* q, const void* k, const void* v, int q_stride,
                                      int kv_stride, const void* gate_logits,
                                      const void* gate_bias_opt, std::uint8_t* q_out,
                                      std::uint8_t* sf_swz_out, int seq_q, int seq_kv_new,
                                      int num_heads, const void* k_carry, const void* v_carry,
                                      int n_carry, cudaStream_t stream, int reg_start = 0,
                                      float reg_log2_bias = 0.0f, int gate_stride = 0,
                                      const void* k_ref = nullptr, const void* v_ref = nullptr,
                                      int n_ref = 0, float ref_log2_bias = 0.0f,
                                      int ref_q_start = 0, float ref_ramp_span = 0.0f);

// SM121 FULL-FP8 FlashAttention-2 (d=128, m16n8k32 Q*K^T + m16n8k32 P*V) + Gate + NVFP4 Epilogue!
// Helpers quantize Q/K during RMSNorm+RoPE (per-row-head) or once per prompt (per-BC64-tile-head),
// and transpose+quantize V into [H, ntiles, 128, 64] FP8 with online-rescaled per-tile V_sc!
void launch_qk_rmsnorm_splitrope_strided_to_fp8(
    const void* qkv_bf16, const void* qn_w, const void* kn_w, const float* rope_cs,
    std::uint8_t* q_fp8_out, float* q_sc_out, std::uint8_t* k_fp8_out, float* k_sc_out, int rows,
    int dim, int num_heads, int head_dim, float eps, cudaStream_t stream,
    std::uint8_t* k_carry_fp8_dst = nullptr, float* k_carry_sc_dst = nullptr, int n_clean_copy = 0);

void launch_bias_rmsnorm_splitrope_to_fp8(const void* gemm_out, const void* bias,
                                          const void* norm_w, const float* rope_cs_opt,
                                          std::uint8_t* q_fp8_out, float* q_sc_out, int rows,
                                          int dim, int num_heads, int head_dim, float eps,
                                          cudaStream_t stream);

void launch_quant_k_fp8_per_tile64(const void* k_bf16, std::uint8_t* k_fp8_out, float* k_sc_out,
                                   int seq_kv, int num_heads, cudaStream_t stream);

void launch_quant_transpose_v_fp8_tile64(const void* v_bf16, int kv_stride, int seq_kv,
                                         int num_heads, std::uint8_t* vt_fp8_out, float* v_sc_out,
                                         cudaStream_t stream,
                                         std::uint8_t* vt_carry_dst = nullptr,
                                         float* vsc_carry_dst = nullptr, int n_carry_tiles = 0);

void launch_flash_attn_d128_full_fp8_gated_fp4(
    const std::uint8_t* q_fp8, const float* q_sc, const std::uint8_t* k_fp8, const float* k_sc,
    const std::uint8_t* vt_fp8, const float* v_sc, const void* gate_logits,
    const void* gate_bias_opt, std::uint8_t* q_out, std::uint8_t* sf_swz_out, int seq_q,
    int seq_kv_new, int num_heads, bool per_tile_k_scale, const std::uint8_t* k_carry_fp8,
    const float* k_carry_sc, const std::uint8_t* vt_carry_fp8, const float* v_carry_sc, int n_carry,
    cudaStream_t stream, int reg_start = 0, float reg_log2_bias = 0.0f, int gate_stride = 0,
    const std::uint8_t* k_ref_fp8 = nullptr, const float* k_ref_sc = nullptr,
    const std::uint8_t* vt_ref_fp8 = nullptr, const float* v_ref_sc = nullptr, int n_ref = 0,
    float ref_log2_bias = 0.0f, int ref_q_start = 0, float ref_ramp_span = 0.0f);

void launch_flash_attn_d64_bf16(const void* q, const void* k, const void* v, void* out, int seq_q,
                                int seq_kv_new, int num_heads, const void* k_carry,
                                const void* v_carry, int n_carry, cudaStream_t stream,
                                int reg_start = 0, float reg_log2_bias = 0.0f);

// Fused Tensor-Core FlashAttention-2 (d=64) + Per-Head Gate + NVFP4 Quant+Swizzle Epilogue!
void launch_flash_attn_d64_gated_fp4(const void* q, const void* k, const void* v, int q_stride,
                                     int kv_stride, const void* gate_logits,
                                     const void* gate_bias_opt, std::uint8_t* q_out,
                                     std::uint8_t* sf_swz_out, int seq_q, int seq_kv_new,
                                     int num_heads, const void* k_carry, const void* v_carry,
                                     int n_carry, cudaStream_t stream, int gate_stride = 0);

// Copy leading `n_clean` rows of K (offset dim) and V (offset 2*dim) from strided [sv, 3*dim]
// QKV buffer into contiguous [n_clean, dim] clean-prefix KV cache slots.
void launch_copy_strided_kv_prefix_bf16(const void* qkv_strided, void* k_carry_dst,
                                        void* v_carry_dst, int n_clean, int dim,
                                        cudaStream_t stream);

// Patchify/Unpatchify + Euler Rectified Flow + Pixel conversion helpers
void launch_video_patchify_bf16(const void* cthw_bf16, void* seq_bf16, int c_ch, int seq_len,
                                cudaStream_t stream);
void launch_video_unpatchify_f32(const void* seq_bf16, float* cthw_f32, int c_ch, int seq_len,
                                 cudaStream_t stream);
void launch_audio_patchify_bf16(const float* ctf_f32, void* seq_bf16, int c_ch, int t_a, int f_bins,
                                cudaStream_t stream);
void launch_audio_patchify_slice_bf16(const float* ctf_f32, void* seq_bf16, int c_ch, int total_t_a,
                                      int t_offset, int out_t_a, int f_bins, cudaStream_t stream);
void launch_gaussian_noise_bf16(void* out_bf16, std::uint64_t seed, int total_elems,
                                cudaStream_t stream);
void launch_copy_clean_prefix_bf16(const void* clean_seq_bf16, void* latent_seq_bf16, int n_tokens,
                                   int channels, cudaStream_t stream);
/// `vel` becomes `scale` times as far from itself towards `wanted`.
void launch_guide_velocity_bf16(void* vel_bf16, const void* wanted_bf16, float scale, int n, cudaStream_t stream);
void launch_euler_rf_step_bf16(void* sample_seq_bf16, const void* vel_seq_bf16, float sigma,
                               float sigma_next, int n_clean_toks, int total_toks, int channels,
                               cudaStream_t stream);
void launch_euler_ancestral_rf_step_bf16(void* sample_seq_bf16, const void* vel_seq_bf16,
                                         float sigma, float sigma_next, float eta, float s_noise,
                                         std::uint64_t noise_seed, int n_clean_toks, int total_toks,
                                         int channels, cudaStream_t stream);
void launch_add_row_bias_bf16(void* seq_bf16, const void* bias_bf16, int n_rows, int dim,
                              cudaStream_t stream);
void launch_f32_to_bf16(const float* src, void* dst, int n, cudaStream_t stream);
void launch_bf16_to_f32(const void* src, float* dst, int n, cudaStream_t stream);
void launch_f32_cthw_to_rgb_u8(const float* src_cthw, std::uint8_t* dst_thwc, int frames,
                               int hw_len, cudaStream_t stream);
void launch_rgb_u8_thwc_to_f32_cthw(const std::uint8_t* src_thwc, float* dst_cthw, int frames,
                                   int hw_len, cudaStream_t stream);
void launch_extract_frame_f32_cthw(const float* src_cthw, float* dst_c1hw, int frames, int frame_idx,
                                   int hw_len, cudaStream_t stream);

// Autoregressive carry-latent drift anchor (<0.05 ms):
// 1. Capture per-channel spatial mean/std from fresh Chunk-0 temporal carry latents.
void launch_compute_latent_channel_stats_bf16(const void* seq_bf16, float* mu_out, float* std_out,
                                              int n_tokens, int channels, cudaStream_t stream);
// 2. Soft Huber-clamped per-channel AdaIN pull of each carry frame toward the scene anchor:
//    mean_alpha pulls exposure/color DC gently (clamped to +/-max_mu_shift_sigma * anchor_std),
//    while std_alpha gently guards against contrast collapse with tightly clamped gain.
void launch_anchor_carry_latent_bf16(void* carry_bf16, const float* anchor_mu,
                                     const float* anchor_std, int n_frames, int hw_lat,
                                     int channels, float mean_alpha, float std_alpha,
                                     float min_gain, float max_gain, float max_mu_shift_sigma,
                                     cudaStream_t stream);

#endif  // GLITTER_HAS_CUDA

}  // namespace glitter::kernels::ltx23
