// SPDX-License-Identifier: Apache-2.0
#pragma once

#include <cstddef>
#include <cstdint>
#include <string>

namespace glitter::sparkqwen {

/// Native Glitter DFlash2 speculative drafter for Qwen4-35B-A3B (`RadixArk/Qwen4-35B-A3B-Dflash2`).
///
/// Architecture:
///   - 5 bidirectional Qwen3 layers + DFlash2 grouped dynamic causal convolutions
///     (H=2048, I=6144, 16 Q heads, 2 KV heads, hd=128, sliding_window=2048, theta=1e7).
///   - Conditions on 5 target hidden taps (next-layer `attn_hc` pre-collapse at layers
///     [20, 24, 28, 32, 36] corresponding to `target_layer_ids=[19, 23, 27, 31, 35]`):
///     `fc: [T, 5*2048] -> [T, 2048]`, `hidden_norm`, per-layer K/V into per-bank 2048-slot ring KV.
///   - Shares target `embed_tokens` and target `lm_head` (FP8 or BF16), and uses the learned
///     rank-256 bilinear candidate selector with confidence scoring (`gamma=8`, `mask_id=248077`).
///   - Captures a per-bank CUDA graph for the entire 8-token propose pass!
class Qwen4DFlash2Drafter {
 public:
  static constexpr std::uint32_t kNumLayers = 5;
  static constexpr std::uint32_t kNumTaps = 5;
  static constexpr std::uint32_t kHidden = 2048;
  static constexpr std::uint32_t kInter = 6144;
  static constexpr std::uint32_t kNumQHeads = 16;
  static constexpr std::uint32_t kNumKvHeads = 2;
  static constexpr std::uint32_t kHeadDim = 128;
  static constexpr std::uint32_t kQDim = kNumQHeads * kHeadDim;   // 2048
  static constexpr std::uint32_t kKvDim = kNumKvHeads * kHeadDim; // 256
  static constexpr std::uint32_t kSlidingWindow = 2048;
  static constexpr std::uint32_t kBlockSize = 8;
  static constexpr std::uint32_t kMaskTokenId = 248077;
  static constexpr std::uint32_t kVocabSize = 248320;
  static constexpr float kRopeTheta = 10000000.0f;
  static constexpr std::uint32_t kConvTaps = 2;
  static constexpr std::uint32_t kConvGroupSize = 16;
  static constexpr std::uint32_t kConvNumGroups = kHidden / kConvGroupSize;  // 128
  static constexpr std::uint32_t kConvDeltaDim = 2u * kConvTaps * kConvNumGroups;  // 512
  static constexpr std::uint32_t kSelectorRank = 256;
  static constexpr std::uint32_t kSelectorTopK = 16;
  static constexpr int kMaxBanks = 3;

  // Target layers whose `attn_hc` pre-collapse output (`y_out`) supplies the 5 taps
  // (layer_idx + 1 for target_layer_ids = [19, 23, 27, 31, 35]).
  static constexpr std::uint32_t kCaptureNextLayers[kNumTaps] = {20u, 24u, 28u, 32u, 36u};

  static constexpr int tap_slot_for_next_layer(std::uint32_t layer_idx) noexcept {
    for (std::uint32_t i = 0; i < kNumTaps; ++i) {
      if (kCaptureNextLayers[i] == layer_idx) return static_cast<int>(i);
    }
    return -1;
  }

  Qwen4DFlash2Drafter() = default;
  ~Qwen4DFlash2Drafter();

  Qwen4DFlash2Drafter(const Qwen4DFlash2Drafter&) = delete;
  Qwen4DFlash2Drafter& operator=(const Qwen4DFlash2Drafter&) = delete;

  /// Load drafter weights from a HuggingFace safetensors file (quantizes dense linear projections
  /// to per-row FP8 E4M3 on GPU at load; keeps norms, conv bases, and bilinear codebooks in BF16).
  [[nodiscard]] bool load(const std::string& safetensors_path, int num_banks,
                          std::uint32_t valid_vocab_size, std::string* err_out = nullptr);

  void release();

  [[nodiscard]] bool loaded() const noexcept { return loaded_; }
  [[nodiscard]] std::size_t total_bytes() const noexcept { return total_bytes_; }

  void reset_bank(int bank);
  void rewind_bank(int bank, std::uint32_t new_ctx_len);
  [[nodiscard]] std::uint32_t bank_ctx_len(int bank) const noexcept {
    return (bank >= 0 && bank < num_banks_) ? bank_ctx_end_[bank] : 0u;
  }

  /// Project & ingest `n_rows` newly committed target hidden taps (`[n_rows, 5 * 2048]` BF16)
  /// starting at KV position `pos0` into `bank`'s sliding ring KV cache.
  [[nodiscard]] bool append_context(int bank, const void* d_taps_5h, std::uint32_t n_rows,
                                    std::uint32_t pos0, void* stream,
                                    std::string* err_out = nullptr);

  /// Run the 5-layer bidirectional DFlash2 drafter + shared target `lm_head` + bilinear selector
  /// (CUDA-graphed per bank), producing `out_block[0..7]` (`out_block[0] == anchor_token`)
  /// and per-draft confidence `out_conf[0..7]`.
  [[nodiscard]] bool propose(int bank, std::uint32_t anchor_token, std::uint32_t position,
                             const void* d_target_embed, const void* d_lm_head_w,
                             const float* d_lm_head_row_scale, bool lm_head_is_fp8,
                             void* d_shared_logits, std::uint32_t out_block[kBlockSize],
                             float* out_conf, void* stream, std::string* err_out = nullptr);

 private:
  struct Fp8Weight {
    void* w{nullptr};
    float* scale{nullptr};
  };
  struct ConvWeights {
    void* base_kernel{nullptr};  // [2, 2, 2048] BF16
    Fp8Weight proj;              // [512, 2048] FP8
  };
  struct LayerWeights {
    void* input_norm{nullptr};
    void* post_attn_norm{nullptr};
    void* q_norm{nullptr};
    void* k_norm{nullptr};
    Fp8Weight qkv_proj;      // Fused [q_proj(2048); k_proj(256); v_proj(256)] -> [2560, 2048]
    Fp8Weight o_proj;
    Fp8Weight gate_up_proj;  // Fused [gate_proj(6144); up_proj(6144)] -> [12288, 2048]
    Fp8Weight down_proj;
    ConvWeights attn_conv, mlp_conv;
  };

  bool loaded_{false};
  int num_banks_{1};
  std::size_t total_bytes_{0};
  std::uint32_t bank_ctx_start_[kMaxBanks]{};
  std::uint32_t bank_ctx_end_[kMaxBanks]{};

#if GLITTER_HAS_CUDA
  std::uint32_t valid_vocab_size_{kVocabSize};

  void* d_weight_slab_{nullptr};
  void* d_kv_slab_{nullptr};
  void* d_scratch_slab_{nullptr};
  void* h_pinned_{nullptr};

  Fp8Weight fc_;
  Fp8Weight fused_ctx_kv_;  // All 5 layers' [k_proj; v_proj] stacked -> [2560, 2048] FP8
  void* d_hidden_norm_{nullptr};
  void* d_final_norm_{nullptr};
  void* d_sel_hproj_{nullptr};
  void* d_sel_pred_cb_{nullptr};
  void* d_sel_succ_cb_{nullptr};
  LayerWeights layers_[kNumLayers]{};

  void* d_k_ring_[kMaxBanks][kNumLayers]{};
  void* d_v_ring_[kMaxBanks][kNumLayers]{};

  // Scratch sub-pointers
  void* d_ctx_hidden_{nullptr};
  void* d_ctx_kv_{nullptr};
  void* d_stream_{nullptr};
  void* d_norm_{nullptr};
  void* d_conv_delta_{nullptr};
  void* d_conv_out_{nullptr};
  void* d_qkv_{nullptr};
  void* d_q_{nullptr};
  void* d_k_{nullptr};
  void* d_v_{nullptr};
  void* d_attn_out_{nullptr};
  float* d_attn_partials_{nullptr};
  void* d_acc_{nullptr};
  void* d_mlp_gu_{nullptr};
  void* d_mlp_act_{nullptr};
  void* d_proj_h_{nullptr};
  std::uint32_t* d_block_toks_{nullptr};
  std::uint32_t* d_block_pos_{nullptr};
  std::uint32_t* d_ctx_ring_info_{nullptr};
  std::uint32_t* d_anchor_{nullptr};
  std::uint32_t* d_draft_out_{nullptr};
  std::uint32_t* d_sel_scratch_{nullptr};

  // Per-bank CUDA graph exec for the entire 8-token propose body
  void* draft_graph_exec_[kMaxBanks]{};
  void* draft_graph_logits_[kMaxBanks]{};
  bool draft_graph_failed_[kMaxBanks]{};
#endif
};

#if GLITTER_HAS_CUDA
void launch_dflash2_fp8_quantize_rows(const void* w_bf16, void* w_fp8, float* row_scales,
                                      std::uint32_t N, std::uint32_t K, void* stream);

void launch_dflash2_fp8_linear_bf16(const void* x_bf16, const void* w_fp8, const float* row_scales,
                                    void* out_bf16, std::uint32_t rows, std::uint32_t N,
                                    std::uint32_t K, void* stream);

void launch_dflash2_bf16_linear_small_m(const void* x_bf16, const void* w_bf16, void* out_bf16,
                                        std::uint32_t rows, std::uint32_t N, std::uint32_t K,
                                        void* stream);

void launch_dflash2_rms_norm(const void* x_bf16, const void* w_bf16, void* y_bf16,
                             std::uint32_t rows, std::uint32_t dim, float eps, void* stream);

void launch_dflash2_conv(const void* x_bf16, const void* delta_bf16, const void* base_bf16,
                         void* y_bf16, std::uint32_t gamma, std::uint32_t hidden,
                         std::uint32_t group_size, std::uint32_t num_groups, std::uint32_t taps,
                         void* stream);

struct Df2CtxLayerPtrs {
  const void* k_norm[Qwen4DFlash2Drafter::kNumLayers]{};
  void* k_ring[Qwen4DFlash2Drafter::kNumLayers]{};
  void* v_ring[Qwen4DFlash2Drafter::kNumLayers]{};
};

void launch_dflash2_qkv_prep(const void* qkv_in_bf16, const void* q_norm_bf16,
                             const void* k_norm_bf16, void* q_out_bf16, void* k_out_bf16,
                             void* v_out_bf16, const std::uint32_t* d_pos, std::uint32_t rows,
                             std::uint32_t nq, std::uint32_t nkv, std::uint32_t head_dim,
                             float theta, float eps, void* stream);

void launch_dflash2_ctx_kv_scatter(const void* ctx_kv_bf16, const Df2CtxLayerPtrs& ptrs,
                                   std::uint32_t rows, std::uint32_t pos0, std::uint32_t ring_cap,
                                   std::uint32_t nkv, std::uint32_t head_dim, float theta,
                                   float eps, void* stream);

void launch_dflash2_silu_mul_packed(const void* gate_up_bf16, void* out_bf16, std::uint32_t rows,
                                    std::uint32_t inter, void* stream);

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

void launch_dflash2_tap_store(const void* src_bf16, void* dst_taps_bf16, std::uint32_t rows,
                              std::uint32_t hidden_size, std::uint32_t tap_slot,
                              std::uint32_t num_taps, void* stream);
#endif

}  // namespace glitter::sparkqwen
