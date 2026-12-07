#pragma once

#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

namespace glitter::inkling {

/// Enntity-specialized B=1 DFlash2 block-diffusion drafter for Inkling 2 Mini
/// (`incoai/Inkling-2-Mini-DFlash2`: 5 bidirectional Qwen3 + grouped dynamic causal conv layers,
/// block_size=8, sliding_window=2048, FP8 E4M3 quantized layer weights, shared target NVFP4 lm_head
/// & embeddings, on-device bilinear candidate selector, CUDA-graphed draft pass).
class DFlash2Drafter {
 public:
  static constexpr std::uint32_t kNumLayers = 5u;
  static constexpr std::uint32_t kBlockSize = 8u;
  static constexpr std::uint32_t kHidden = 2304u;
  static constexpr std::uint32_t kInter = 6912u;
  static constexpr std::uint32_t kNumQHeads = 32u;
  static constexpr std::uint32_t kNumKvHeads = 8u;
  static constexpr std::uint32_t kHeadDim = 128u;
  static constexpr std::uint32_t kQDim = kNumQHeads * kHeadDim;      // 4096
  static constexpr std::uint32_t kKvDim = kNumKvHeads * kHeadDim;    // 1024
  static constexpr std::uint32_t kSlidingWindow = 2048u;
  static constexpr std::uint32_t kMaskTokenId = 200056u;
  static constexpr std::uint32_t kConvGroupSize = 16u;
  static constexpr std::uint32_t kConvTaps = 2u;
  static constexpr std::uint32_t kConvNumGroups = kHidden / kConvGroupSize;  // 144
  static constexpr std::uint32_t kConvDeltaDim = 2u * kConvTaps * kConvNumGroups;  // 576
  static constexpr std::uint32_t kSelectorRank = 256u;
  static constexpr std::uint32_t kSelectorTopK = 16u;
  static constexpr std::uint32_t kVocabStride = 200064u;  // 16-aligned >= unpadded_vocab_size (200058)
  static constexpr int kMaxBanks = 3;

  DFlash2Drafter() = default;
  ~DFlash2Drafter();

  DFlash2Drafter(const DFlash2Drafter&) = delete;
  DFlash2Drafter& operator=(const DFlash2Drafter&) = delete;

  /// Load `model.safetensors`, quantize dense projections to FP8 E4M3 in-place, and allocate
  /// per-bank 2048-slot ring KV caches + scratch buffers.
  [[nodiscard]] bool load(const std::string& safetensors_path, int num_banks,
                          std::uint32_t valid_vocab_size, std::string* err_out = nullptr);

  void release();

  [[nodiscard]] bool loaded() const noexcept { return loaded_; }
  [[nodiscard]] std::size_t total_bytes() const noexcept { return total_bytes_; }

  /// Reset a KV bank's drafter context ring (e.g. on cache reset or full rewind).
  void reset_bank(int bank);

  /// Rewind a KV bank's drafter context ring back to `new_ctx_len` (when tokens were trimmed).
  void rewind_bank(int bank, std::uint32_t new_ctx_len);

  /// Append `n_rows` newly committed target tokens' concatenated 4-tap hidden states
  /// (`d_taps_4h`: `[n_rows, 4 * 2304]` BF16, at absolute positions `pos0 .. pos0 + n_rows - 1`)
  /// into `bank`'s 2048-slot ring KV cache.
  [[nodiscard]] bool append_context(int bank, const void* d_taps_4h, std::uint32_t n_rows,
                                    std::uint32_t pos0, void* stream,
                                    std::string* err_out = nullptr);

  /// Run the 5-layer CUDA-graphed DFlash2 draft block (`[anchor, mask x 7]`) at `position`,
  /// using target's `d_embed` and NVFP4 `lm_head`, and output `out_block[0..7]`
  /// (where `out_block[0] == anchor` and `out_block[1..7]` are the 7 draft tokens) plus optional
  /// per-draft log-softmax confidences `out_conf[0..7]` (for adaptive verify width!).
  [[nodiscard]] bool propose(int bank, std::uint32_t anchor_token, std::uint32_t position,
                             const void* d_target_embed, const void* d_lm_head_w,
                             const void* d_lm_head_s, float lm_head_s2, void* d_shared_logits,
                             std::uint32_t out_block[kBlockSize], float* out_conf, void* stream,
                             std::string* err_out = nullptr);

  /// Query how many context positions are currently valid in `bank`'s drafter ring.
  [[nodiscard]] std::uint32_t bank_ctx_end(int bank) const noexcept {
    return (bank >= 0 && bank < kMaxBanks) ? bank_ctx_end_[bank] : 0u;
  }

 private:
  struct Fp8Weight {
    void* w{nullptr};        // [N, K] FP8 E4M3
    float* scale{nullptr};   // [N] FP32 per-row scale
  };

  struct ConvWeights {
    void* base_kernel{nullptr};  // [2, 2, 2304] BF16
    Fp8Weight proj{};            // [576, 2304] FP8
  };

  struct LayerWeights {
    void* input_norm{nullptr};
    void* post_attn_norm{nullptr};
    void* q_norm{nullptr};
    void* k_norm{nullptr};
    Fp8Weight q_proj{};
    Fp8Weight k_proj{};
    Fp8Weight v_proj{};
    Fp8Weight o_proj{};
    Fp8Weight gate_proj{};
    Fp8Weight up_proj{};
    Fp8Weight down_proj{};
    ConvWeights attn_conv{};
    ConvWeights mlp_conv{};
  };

  bool loaded_{false};
  int num_banks_{1};
  std::uint32_t valid_vocab_size_{200058u};
  std::size_t total_bytes_{0};

  // Device allocations
  void* d_weight_slab_{nullptr};
  void* d_kv_slab_{nullptr};
  void* d_scratch_slab_{nullptr};

  Fp8Weight fc_{};                  // [2304, 9216] FP8
  void* d_hidden_norm_{nullptr};    // [2304] BF16
  void* d_final_norm_{nullptr};     // [2304] BF16
  void* d_sel_hproj_{nullptr};      // [256, 2304] BF16 (exact BF16)
  void* d_sel_pred_cb_{nullptr};    // [201024, 256] BF16
  void* d_sel_succ_cb_{nullptr};    // [201024, 256] BF16
  LayerWeights layers_[kNumLayers]{};

  // Per-bank ring KV caches: [bank][layer] -> [2048, 1024] BF16
  void* d_k_ring_[kMaxBanks][kNumLayers]{};
  void* d_v_ring_[kMaxBanks][kNumLayers]{};
  std::uint32_t bank_ctx_start_[kMaxBanks]{0u, 0u};  // oldest valid abs pos in ring
  std::uint32_t bank_ctx_end_[kMaxBanks]{0u, 0u};    // 1 past newest valid abs pos in ring

  // Scratch buffers
  void* d_ctx_hidden_{nullptr};     // [512, 2304] BF16
  void* d_ctx_k_{nullptr};          // [512, 1024] BF16
  void* d_ctx_v_{nullptr};          // [512, 1024] BF16
  std::uint32_t* d_ctx_pos_{nullptr};    // [512] u32
  std::uint32_t* d_ctx_slots_{nullptr};  // [512] u32

  void* d_stream_{nullptr};         // [8, 2304] BF16
  void* d_norm_{nullptr};           // [8, 2304] BF16
  void* d_conv_delta_{nullptr};     // [8, 576] BF16
  void* d_conv_out_{nullptr};       // [8, 2304] BF16
  void* d_q_{nullptr};              // [8, 4096] BF16
  void* d_k_{nullptr};              // [8, 1024] BF16
  void* d_v_{nullptr};              // [8, 1024] BF16
  void* d_attn_out_{nullptr};       // [8, 4096] BF16
  float* d_attn_partials_{nullptr}; // [8, 32, 8, 130] F32 split-K shared-KV partials
  void* d_acc_{nullptr};            // [8, 2304] BF16
  void* d_mlp_gate_{nullptr};       // [8, 6912] BF16
  void* d_mlp_up_{nullptr};         // [8, 6912] BF16
  void* d_proj_h_{nullptr};         // [8, 256] BF16
  std::uint32_t* d_block_toks_{nullptr};    // [8] u32
  std::uint32_t* d_block_pos_{nullptr};     // [8] u32
  std::uint32_t* d_ctx_ring_info_{nullptr}; // [2] u32: {ctx_start, ctx_count}
  std::uint32_t* d_anchor_{nullptr};        // [1] u32
  std::uint32_t* d_draft_out_{nullptr};     // [16] u32: [8 tokens | 8 f32 confidences]
  std::uint32_t* d_sel_scratch_{nullptr};   // ~17 KB zero-initialized
  void* h_pinned_{nullptr};                 // pinned host staging for args + draft readback
  void* draft_graph_exec_[kMaxBanks]{nullptr, nullptr};
  void* draft_graph_logits_[kMaxBanks]{nullptr, nullptr};
};

}  // namespace glitter::inkling
