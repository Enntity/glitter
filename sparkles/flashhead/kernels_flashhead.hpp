#pragma once

#include <cstddef>
#include <cstdint>

namespace glitter::kernels::flashhead {

/// Weight in the clean estimate of each new latent frame of the last visible one, or of that frame of the way
/// she is to go, if there is one.
struct PoseHold {
  float w[3]{};
#if defined(__CUDACC__)
  __host__ __device__
#endif
  constexpr float at(int f) const { return f >= 0 && f < 3 ? w[f] : 0.0f; }
  /// Nothing is left of what the model says.
  [[nodiscard]] constexpr bool whole() const { return w[0] == 1.0f && w[1] == 1.0f && w[2] == 1.0f; }
};

}  // namespace glitter::kernels::flashhead

#if GLITTER_HAS_CUDA
#include <cuda_runtime.h>

namespace glitter::kernels::flashhead {

/// Initialize cuBLAS / cuBLASLt handle for BF16 Tensor-Core GEMMs & grouped SDPA.
bool init_blas();
void shutdown_blas();

/// BF16 Tensor-Core GEMM: `out[m, n] = act[m, k] @ weight[n, k]^T`.
bool gemm_bf16_tn(const void* act_bf16, const void* weight_bf16, void* out_bf16, int m, int n,
                  int k, cudaStream_t stream);

/// Head-batched BF16 Tensor-Core GEMM for self-attention (`Q@K^T` and `P@V`):
/// `out[t*c_stride + h*n + j] = sum_k act[t*a_stride + h*k + i] * weight[h*n*k + j*k + i]`.
bool grouped_gemm_bf16_tn(const void* act_bf16, const void* weight_bf16, void* out_bf16, int m,
                          int g, int n, int k, int a_stride, int c_stride, cudaStream_t stream);

/// Pre-swizzle canonical `[N, K/16]` FP8 weight scales into SM121 `128x4` LayoutSFB ONCE at load!
/// Compatible with both cuBLASLt NVFP4 (`VEC16_UE4M3`) and CUTLASS `Sm1xxBlkScaledConfig`.
std::size_t nvfp4_cutlass_sfb_bytes(int n, int k);
bool nvfp4_cutlass_prepack_sfb(const std::uint8_t* scales_nk_fp8, std::uint8_t* sfb_out, int n,
                               int k, cudaStream_t stream);

/// SM121 CUTLASS 4.0 BlockScaled NVFP4 GEMM (fallback / reference).
bool nvfp4_cutlass_gemm_tn(const void* act_bf16, const std::uint8_t* weight_packed,
                           const std::uint8_t* weight_sfb_swizzled, float scale2, void* out_bf16,
                           int m, int n, int k, void* workspace, std::size_t workspace_bytes,
                           cudaStream_t stream);

/// SM121 cuBLASLt NVFP4 (`CUDA_R_4F_E2M1` + `VEC16_UE4M3`) fast path + vectorized quantizers.
bool nvfp4_cublaslt_available();
void nvfp4_cublaslt_prewarm(const int (*shapes_mnk)[3], std::size_t n_shapes, cudaStream_t stream);
std::size_t nvfp4_swizzled_sf_bytes(int rows, int k);
void launch_swizzle_sf_nvfp4(const std::uint8_t* src_nk_fp8, std::uint8_t* dst_swz, int n, int k,
                             cudaStream_t stream);
void launch_quant_fp4_swizzled_bf16(const void* act_bf16, std::uint8_t* q_out,
                                    std::uint8_t* sf_swz_out, int m, int k, cudaStream_t stream);
bool nvfp4_cublaslt_gemm_prequant_tn(const std::uint8_t* act_fp4, const std::uint8_t* act_sf,
                                     const std::uint8_t* weight_packed,
                                     const std::uint8_t* weight_sfb_swizzled, float scale2,
                                     void* out_bf16, int m, int n, int k, cudaStream_t stream);
bool nvfp4_cublaslt_gemm_tn(const void* act_bf16, const std::uint8_t* weight_packed,
                            const std::uint8_t* weight_sfb_swizzled, float scale2, void* out_bf16,
                            int m, int n, int k, void* workspace, std::size_t workspace_bytes,
                            cudaStream_t stream);

/// Fused FlashHead DiT kernels (eliminate intermediate BF16 DRAM traffic & kernel launches):
void launch_precompute_rope3d_cs(float* cs_out, int grid_f, int grid_h, int grid_w, int head_dim,
                                 cudaStream_t stream);
void launch_layernorm_adaln_quant_fp4_bf16(const void* x, const void* block_mod, const void* t_mod,
                                           std::uint8_t* q_out, std::uint8_t* sf_swz_out, int rows,
                                           int dim, int shift_slot, int scale_slot,
                                           int t_mod_broadcast, float eps, cudaStream_t stream);
void launch_layernorm_affine_quant_fp4_bf16(const void* x, const void* w, const void* b,
                                            std::uint8_t* q_out, std::uint8_t* sf_swz_out, int rows,
                                            int dim, float eps, cudaStream_t stream);
void launch_bias_gelu_quant_fp4_bf16(const void* gemm_out, const void* bias, std::uint8_t* q_out,
                                     std::uint8_t* sf_swz_out, int rows, int cols,
                                     cudaStream_t stream);
void launch_qkv_split_rmsnorm_rope3d_bf16(const void* qkv_gemm, const void* bias, const void* qn_w,
                                          const void* kn_w, const float* rope_cs, void* q_out,
                                          void* k_out, void* v_out, int rows, int dim,
                                          int num_heads, int head_dim, float eps,
                                          cudaStream_t stream);
void launch_bias_rmsnorm_bf16(const void* gemm_out, const void* bias, const void* norm_w, void* dst,
                              int rows, int dim, float eps, cudaStream_t stream);

/// Tensor-Core FlashAttention-2 `d=128` BF16 (non-causal, works for both self-attn & cross-attn).
void launch_flash_attn_d128_bf16(const void* q, const void* k, const void* v, void* out, int batch,
                                 int seq_q, int seq_kv, int num_heads, cudaStream_t stream);

/// Fused Lab match + FP16->RGB u8 + optional tail-9 FP16 slice in one DRAM pass!
void launch_lab_match_to_rgb_and_tail9_fp16(const void* cthw_in, const float* src_stats,
                                            const float ref_lab[6], float strength,
                                            std::uint8_t* rgb_u8_out, void* tail9_fp16_opt,
                                            int frames, int hw_len, cudaStream_t stream,
                                            const float* from_lab = nullptr);

void launch_patchify_cat_bf16(const void* x, const void* y, void* out, int c_ch, int spatial_len,
                              cudaStream_t stream);
void launch_unpatchify_bf16(const void* x, void* out, int c_ch, int spatial_len,
                            cudaStream_t stream);
void launch_layernorm_adaln_bf16(const void* x, const void* block_mod, const void* t_mod, void* out,
                                 int rows, int dim, int shift_slot, int scale_slot,
                                 int t_mod_broadcast, float eps, cudaStream_t stream);
void launch_layernorm_affine_bf16(const void* x, const void* w, const void* b, void* out, int rows,
                                  int dim, float eps, cudaStream_t stream);
void launch_rmsnorm_bf16(const void* x, const void* w, void* out, int rows, int dim, float eps,
                         cudaStream_t stream);
void launch_rope3d_apply_bf16(void* x, int grid_f, int grid_h, int grid_w, int num_heads,
                              int head_dim, cudaStream_t stream);
void launch_sdpa_d128_bf16(const void* q, const void* k, const void* v, void* out, int batch,
                           int seq_q, int seq_kv, int num_heads, cudaStream_t stream);
void launch_transpose_kv_bf16(const void* k_shd, const void* v_shd, void* k_hsd, void* v_hds,
                              int seq_len, int num_heads, int head_dim, cudaStream_t stream);
void launch_softmax_scale_bf16(void* scores, int rows, int cols, float scale, cudaStream_t stream);
void launch_split_qkv_bias_bf16(const void* qkv, const void* bias, void* q_out, void* k_out,
                                void* v_out, int rows, int dim, cudaStream_t stream);
void launch_epilogue_bf16(const void* gemm_out, const void* bias, const void* block_mod,
                          const void* t_mod, void* dst, int rows, int cols, int act_mode,
                          int residual_mode, int gate_slot, cudaStream_t stream);
void launch_euler_step_bf16(void* noise, const void* flow_pred, const void* next_eps,
                            const void* motion_prefix, float t_cur, float t_next, int grid_f,
                            int hw_len, int motion_f, int total_elems, cudaStream_t stream,
                            const void* way = nullptr, PoseHold hold = {});

/// GPU-native Wav2Vec2 window packer: `[50, 12, 768]` FP16 -> `first[46080]` + `latter[4*110592]` BF16.
/// Eliminates Atlas's 920 KB D2H + CPU repack + 980 KB H2D stall every video chunk!
void launch_pack_wav2vec_windows_bf16(const void* w2v_fp16, void* first_bf16, void* latter_bf16,
                                      cudaStream_t stream);

/// GPU-native Box-Muller Gaussian noise `[total_elems]` BF16 with optional `[C, 2, H, W]` prefix pin.
/// Eliminates Atlas's 4x CPU Box-Muller + H2D stalls per video chunk!
void launch_gaussian_noise_bf16(void* out_bf16, const void* motion_prefix_opt, std::uint64_t seed,
                                int grid_f, int hw_len, int motion_f, int total_elems,
                                cudaStream_t stream);

void launch_bf16_to_fp16(const void* src, void* dst, int total_elems, cudaStream_t stream);
void launch_fp16_to_bf16(const void* src, void* dst, int total_elems, cudaStream_t stream);
void launch_fp16_nchw_to_rgb_u8(const void* src_cthw, std::uint8_t* dst_thwc, int frames,
                                 int hw_len, cudaStream_t stream);
void launch_rgb_u8_thwc_to_fp16_cthw(const std::uint8_t* src_thwc, void* dst_cthw, int frames,
                                     int hw_len, cudaStream_t stream);
void launch_lab_stats_fp16(const void* cthw, float* stats_out, int frames, int hw_len,
                           cudaStream_t stream);
void launch_lab_match_fp16(void* cthw, const float* src_stats, const float ref_lab[6],
                           float strength, int frames, int hw_len, cudaStream_t stream);
void launch_slice_tail9_fp16(const void* src_24f, void* dst_9f, int src_frames, int hw_len,
                             cudaStream_t stream);

}  // namespace glitter::kernels::flashhead

#endif  // GLITTER_HAS_CUDA
