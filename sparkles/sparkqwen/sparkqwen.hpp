// SPDX-License-Identifier: Apache-2.0
#pragma once

#include <cstddef>
#include <cstdint>
#include <functional>
#include <map>
#include <string>
#include <string_view>
#include <unordered_map>
#include <utility>
#include <vector>

#include "dflash2_qwen4.hpp"
#include "glitter/aside.hpp"
#include "glitter/memory.hpp"
#include "glitter/opening_shelf.hpp"
#include "glitter/sparkle.hpp"
#include "glitter/tool_choice_plan.hpp"
#include "kernels_sparkqwen.hpp"
#include "prediction.hpp"
#include "qwen4_chat.hpp"
#include "qwen4_ple.hpp"
#include "qwen4_tokenizer.hpp"
#include "vision_qwen4.hpp"

namespace glitter::sparkqwen {

struct SparkQwenConfig {
  std::uint32_t num_hidden_layers{40};
  std::uint32_t hidden_size{2048};
  std::uint32_t vocab_size{248320};
  std::uint32_t eos_token_id{248044};
  std::uint32_t im_end_token_id{248046};

  // Multi-HyperConnection (mHC)
  std::uint32_t hc_count{4};
  std::uint32_t hc_lowrank{256};

  // Per-Layer Embedding (PLE)
  std::uint32_t ple_layer_id{1};  // 0-indexed (checkpoint ple_layer_ids=[2] -> 1)
  std::uint32_t ple_ngram_size{3};
  std::uint32_t ple_heads_per_ngram{8};
  std::uint64_t ple_vocab_size_base{10000000};
  std::uint64_t ple_vocab_divisor{512};
  std::uint32_t ple_conv_kernel{4};
  std::uint32_t ple_conv_dilation{3};

  // Gated DeltaNet (30 layers: i % 4 != 3)
  std::uint32_t linear_num_key_heads{16};
  std::uint32_t linear_num_value_heads{32};
  std::uint32_t linear_head_dim{128};
  std::uint32_t linear_conv_kernel{4};

  // QSA Full Attention (10 layers: i % 4 == 3)
  std::uint32_t num_attention_heads{16};
  std::uint32_t num_key_value_heads{2};
  std::uint32_t attn_head_dim{256};
  std::uint32_t attn_rotary_dim{64};  // partial_rotary_factor=0.25 * 256
  float rope_theta{10000000.0f};
  std::uint32_t index_n_heads{4};
  std::uint32_t index_head_dim{128};
  std::uint32_t index_rotary_dim{32};  // 0.25 * 128
  std::uint32_t index_ratio{4};
  std::uint32_t index_topk{2048};  // token budget -> block_topk = 512

  // MoE (all 40 layers)
  std::uint32_t num_experts{256};
  std::uint32_t num_experts_per_tok{8};
  std::uint32_t moe_intermediate_size{512};
  std::uint32_t shared_expert_intermediate_size{512};

  // Vision (27L ViT-1152/16 -> 2048)
  Qwen4VisionConfig vision{};

  float rms_norm_eps{1e-6f};
  std::uint32_t max_ctx{65536};
  std::uint32_t prefill_chunk{2048};
  std::string default_reasoning_effort{"low"};
  std::string ple_mode{"auto"};  // "auto" | "resident" | "mmap"
};

struct GenerateParams {
  std::uint32_t max_tokens{512};
  std::uint32_t thinking_token_budget{0};  // 0 = unlimited unless skip_thinking=true
  bool skip_thinking{false};
  bool tool_first{false};  // Require a tool opener without choosing the function for the model.
  std::map<std::string, std::string, std::less<>> first_arguments;  // by tool: the one it has to write first
  bool last_message_open{false};  // More of the last message is still to come: read what is there, and go on from it.
  float temperature{0.6f};
  float top_p{0.95f};
  std::uint32_t top_k{20};
  float presence_penalty{0.0f};
  float frequency_penalty{0.0f};
  float repetition_penalty{1.0f};
  float opener_repetition_penalty{4.5f};
  std::unordered_map<std::uint32_t, float> logit_bias;
  std::vector<std::string> recent_reply_texts;
  std::string opens_with;  // the first sign of a reply that is spoken, like the bracket of a tag
  std::string prediction;  // how the reply began when it was last written, for fewer words
  std::uint64_t seed{0};
  std::string reasoning_effort;  // empty -> config default ("low")
  std::vector<std::string> tool_schema_jsons;
  inkling::ToolChoiceMode tool_choice_mode{inkling::ToolChoiceMode::Auto};
  std::string forced_tool_name;
  int kv_bank{0};  // 0 = FG live voice, 1 = BG presence, 2 = Aux synthesis (oversized 2->1 spill)
  std::uint32_t prefill_chunk_override{0};
  bool disable_dflash2{false};
  std::uint32_t dflash2_verify_rows{0};  // 0 = adaptive conf-width (2..8), else fixed 2..8
  std::function<bool(std::uint32_t token_id, std::string_view delta)> on_token;
  std::function<void()> on_quantum_yield;
  std::function<bool()> should_cancel;
  Aside* aside{nullptr};  // answered between two words, from the aux bank
};

struct GenerateResult {
  std::string raw_text;
  std::string thinking;
  std::string content;
  std::vector<ToolCall> tool_calls;
  std::vector<std::uint32_t> generated_ids;
  std::string finish_reason{"stop"};
  int kv_bank{0};
  std::uint32_t prompt_tokens{0};
  std::uint32_t cached_tokens{0};
  std::uint32_t completion_tokens{0};
  double vision_ms{0.0};
  double prefill_ms{0.0};
  double decode_ms{0.0};
  double tok_per_sec{0.0};
  std::uint32_t dflash2_steps{0};
  std::uint32_t dflash2_accepted_tokens{0};
  double dflash2_avg_accept{0.0};
  double dflash2_avg_verify_k{0.0};
  double dflash2_propose_ms{0.0};
  double dflash2_verify_ms{0.0};
  double dflash2_overhead_ms{0.0};
};

struct SystemOneQuestion {
  std::string name;
  std::string type;  // "choice" | "score" | "noul"
  std::string instructions;
  std::vector<std::string> option_keys;
  std::vector<std::string> option_texts;
  std::vector<std::string> score_legend_raw;
};

struct SystemOneRequest {
  std::string model;
  std::string state;
  std::string knowledge;
  bool state_is_empty{false};
  bool permutation_average{false};
  bool interactive{false};
  float temperature{1.5f};  // logit softmax temperature for calibrated confidences
  std::vector<std::string> image_urls;  // data:image/... base64 URLs
  std::vector<SystemOneQuestion> questions;
  std::function<bool()> should_cancel;
  std::function<void()> on_quantum_yield;
};

struct SystemOneAnswer {
  std::string name;
  std::string type;
  double noul{0.5};
  double score{0.0};
  std::string choice;
  double confidence{0.0};
  std::vector<std::pair<std::string, std::string>> legend;
  std::vector<std::pair<std::string, double>> probabilities;
};

struct SystemOneResult {
  std::string model;
  std::vector<SystemOneAnswer> answers;
  std::uint32_t input_tokens{0};
  std::uint32_t prefix_tokens{0};
  std::uint32_t cached_prefix_tokens{0};
  std::uint32_t pack_tokens{0};
  std::uint32_t passes{0};
  double vision_ms{0.0};
  double render_ms{0.0};
  double engine_ms{0.0};
  double answer_ms{0.0};
  double total_ms{0.0};
};

class SparkQwenEngine {
 public:
  SparkQwenEngine() = default;
  ~SparkQwenEngine();

  SparkQwenEngine(const SparkQwenEngine&) = delete;
  SparkQwenEngine& operator=(const SparkQwenEngine&) = delete;

  [[nodiscard]] bool load(const std::string& glit_path, const std::string& tokenizer_path,
                          const std::string& tokenizer_config_path,
                          const std::string& ple_bin_path, const std::string& ple_mode,
                          WeightArena& arena, std::uint32_t max_ctx, std::uint32_t prefill_chunk,
                          std::string default_reasoning_effort, std::string* err_out = nullptr,
                          const std::string& dflash2_path = {},
                          std::uint32_t bg_max_ctx = 16384u, std::uint32_t aux_max_ctx = 8192u);

  [[nodiscard]] bool generate_prompt(std::string_view prompt_text, const GenerateParams& params,
                                     GenerateResult& out, void* stream = nullptr,
                                     std::string* err_out = nullptr,
                                     const std::vector<std::uint32_t>* save_ckpt_lens = nullptr);

  [[nodiscard]] bool generate_tokens(const std::vector<std::uint32_t>& prompt_ids,
                                     const GenerateParams& params, GenerateResult& out,
                                     void* stream = nullptr, std::string* err_out = nullptr,
                                     const std::vector<std::uint32_t>* save_ckpt_lens = nullptr,
                                     bool prefilled_think_open = false);

  [[nodiscard]] bool chat(const std::vector<ChatMessage>& messages, const GenerateParams& params,
                          GenerateResult& out, void* stream = nullptr,
                          std::string* err_out = nullptr);

  /// One-forward-pass `/v1/systemone` choice/score/noul classifier on Bank 2 (`aux` KV bank),
  /// reusing Qwen4's native 27L ViT vision tower and shared prefix KV snapshot with 0 decode
  /// steps and 0 Bank-0 conversation cache interference.
  [[nodiscard]] bool score_systemone(const SystemOneRequest& req, SystemOneResult& out,
                                     void* stream = nullptr, std::string* err_out = nullptr);

  void reset_cache(void* stream = nullptr);

  /// Destroy cached per-bank decode/verify CUDA graphs (required when PLE storage pointer changes).
  void invalidate_decode_graphs(void* stream = nullptr) noexcept;

  /// Demote GPU-resident PLE table (~19.07 GiB) to zero-GPU-RAM mmap (< 5 ms) to create UMA
  /// headroom for dormant LTX-2.5 / Qwen-Image workloads while keeping SparkQwen 100% live.
  [[nodiscard]] bool demote_ple_to_mmap(void* stream = nullptr,
                                        std::size_t* freed_bytes_out = nullptr,
                                        std::string* err_out = nullptr);

  /// Phase 1 (read-only on `*this`, safe off-lock under `ScopedGpuIoSuspend`): stream external
  /// `ple_ngram.bin` into a detached GPU-resident table with fast chunk-level cancellation.
  [[nodiscard]] bool prepare_resident_ple(Qwen4PleTable& staged_out,
                                          bool (*cancel_fn)(void*) noexcept = nullptr,
                                          void* cancel_user = nullptr,
                                          std::string* err_out = nullptr) const;

  /// Phase 2 (< 1 ms, requires SparkQwen quiescent): atomically swap staged resident PLE in and
  /// invalidate cached decode graphs so subsequent decode steps re-capture with GPU gather.
  [[nodiscard]] bool adopt_resident_ple(Qwen4PleTable&& staged, void* stream = nullptr,
                                        std::string* err_out = nullptr);

  [[nodiscard]] bool can_toggle_ple() const noexcept {
    return loaded_ && !ple_bin_path_.empty() &&
           (ple_table_.mode() == Qwen4PleTable::Mode::Mmap || ple_table_.owns_resident());
  }
  [[nodiscard]] Qwen4PleTable::Mode ple_mode() const noexcept { return ple_table_.mode(); }

  [[nodiscard]] const SparkQwenConfig& config() const noexcept { return cfg_; }
  [[nodiscard]] const Qwen4Tokenizer& tokenizer() const noexcept { return tok_; }
  [[nodiscard]] std::size_t weight_bytes() const noexcept { return weight_bytes_; }
  [[nodiscard]] std::size_t kv_bytes() const noexcept { return kv_bytes_; }
  [[nodiscard]] std::size_t scratch_bytes() const noexcept { return scratch_bytes_; }
  [[nodiscard]] std::size_t ple_mmap_bytes() const noexcept {
    return ple_table_.mode() == Qwen4PleTable::Mode::Mmap ? ple_table_.byte_size() : 0;
  }
  [[nodiscard]] std::size_t ple_resident_bytes() const noexcept {
    return ple_table_.mode() == Qwen4PleTable::Mode::Resident ? ple_table_.byte_size() : 0;
  }
  [[nodiscard]] const char* ple_mode_str() const noexcept {
    switch (ple_table_.mode()) {
      case Qwen4PleTable::Mode::Mmap: return "mmap";
      case Qwen4PleTable::Mode::Resident: return "resident";
      default: return "none";
    }
  }
  [[nodiscard]] bool vision_loaded() const noexcept { return vision_.loaded(); }
  [[nodiscard]] bool dflash2_loaded() const noexcept { return dflash2_.loaded(); }
  [[nodiscard]] std::size_t dflash2_bytes() const noexcept { return dflash2_.total_bytes(); }
  [[nodiscard]] bool w8a8_prefill_enabled() const noexcept { return use_mxfp8_w8a8_; }
  [[nodiscard]] bool fp8_lm_head() const noexcept { return lm_head_is_fp8_; }
  // Only during load, before admission. No session or caller data.
  void prepare_live_graphs(void* stream);
  [[nodiscard]] bool cuda_graphs_enabled() const noexcept { return cuda_graphs_enabled_; }
  [[nodiscard]] int kv_bank_count() const noexcept {
    int n = 1;
    for (int b = 1; b < kMaxKvBanks; ++b) {
      if (has_bank(b)) ++n;
    }
    return n;
  }
  [[nodiscard]] std::uint32_t bg_kv_max_ctx() const noexcept { return banks_[1].max_ctx; }
  [[nodiscard]] std::uint32_t aux_kv_max_ctx() const noexcept { return banks_[2].max_ctx; }

  /// Online Bayesian confidence-width policy for adaptive DFlash2 verify width (K = 2..8).
  struct DFlashConfPolicy {
    static constexpr std::uint32_t kBins = 11u;
    static constexpr std::uint32_t kMaxDrafts = Qwen4DFlash2Drafter::kBlockSize - 1u;  // 7
    float verified[kMaxDrafts][kBins]{};
    float accepted[kMaxDrafts][kBins]{};
    std::uint64_t steps{0};

    static std::uint32_t conf_bin(float c) noexcept {
      // `dflash2_candidate_selector` (`DF2_SEL_CONF`) writes log-probability (`<= 0.0f`).
      // Exact Atlas `dflash_conf_width.rs` edges: bin = count(edge <= c) in 0..10.
      static constexpr float kEdges[kBins - 1u] = {
          -1.5f, -1.0f, -0.7f, -0.5f, -0.35f, -0.22f, -0.12f, -0.06f, -0.03f, -0.01f};
      std::uint32_t b = 0u;
      for (std::uint32_t i = 0u; i < kBins - 1u; ++i) {
        if (c >= kEdges[i]) ++b;
      }
      return b;
    }
    std::uint32_t choose_verify_k(const float conf[Qwen4DFlash2Drafter::kBlockSize],
                                  std::uint32_t max_k, std::uint32_t pos);
    void record(const float conf[Qwen4DFlash2Drafter::kBlockSize], std::uint32_t drafted,
                std::uint32_t accepted_drafts);
  };

 private:
  struct ImageSpan {
    std::uint32_t start_pos{0};
    std::uint32_t length{0};
    std::uint32_t feat_offset{0};
    std::uint64_t hash64{0};
  };

  struct VisualOverlay {
    const void* d_vis_bf16{nullptr};
    const std::vector<ImageSpan>* spans{nullptr};
    const std::vector<std::uint32_t>* pos_t{nullptr};
    const std::vector<std::uint32_t>* pos_h{nullptr};
    const std::vector<std::uint32_t>* pos_w{nullptr};
    std::int64_t rope_delta{0};
  };

  struct LinearWeight {
    void* w{nullptr};     // BF16 or E4M3 bytes
    void* s{nullptr};     // Row-major E8M0 scales (non-null => MXFP8, null => BF16)
    void* s_lt{nullptr};  // cuBLASLt 128x4 tiled E8M0 scales for W8A8 prefill (nullable)
    bool is_mxfp8() const noexcept { return s != nullptr; }
  };

  struct HcWeights {
    float* hc_norm{nullptr};  // [hc * H] F32
    void* down{nullptr};      // [rank, hc * H] BF16
    void* up_t{nullptr};      // [rank, hc * H] BF16 (transposed for decode)
    void* up_wt{nullptr};     // [hc * H, rank] BF16 (pre-transposed once at load for BF16 prefill)
    void* inject{nullptr};    // [hc, hc * H] BF16 (null for hc_head)
    HcFp8Views fp8{};         // Load-time FP8 decode + MXFP8/FP8 prefill views
  };

  struct PleWeights {
    LinearWeight key_proj;
    LinearWeight value_proj;
    void* conv1d{nullptr};     // [hc * H, 4] BF16
    float* norm_key{nullptr};  // [hc * H] F32
    float* norm_query{nullptr};
    float* norm_conv{nullptr};
    float weight_scale{1.0f};
  };

  struct LayerWeights {
    bool is_full_attn{false};
    std::uint32_t sub_idx{0};  // 0..29 for GDN, 0..9 for QSA

    HcWeights attn_hc;
    HcWeights mlp_hc;

    // GDN weights (is_full_attn == false)
    LinearWeight gdn_qkv;
    LinearWeight gdn_z;
    LinearWeight gdn_out;
    void* gdn_ba_w{nullptr};      // [2*nv, H] BF16 interleaved
    void* gdn_conv1d{nullptr};    // [conv_dim, 4] BF16
    float* gdn_a_log{nullptr};    // [nv] F32
    float* gdn_dt_bias{nullptr};  // [nv] F32
    void* gdn_norm{nullptr};      // [128] BF16 (plain multiplier)

    // QSA full-attention weights (is_full_attn == true)
    LinearWeight qsa_q;
    LinearWeight qsa_k;
    LinearWeight qsa_v;
    LinearWeight qsa_o;
    void* qsa_q_norm{nullptr};  // [256] BF16 (offset-from-1)
    void* qsa_k_norm{nullptr};  // [256] BF16 (offset-from-1)
    LinearWeight qsa_idx_qk;    // [640, H] BF16 or MXFP8
    void* qsa_idx_q_norm{nullptr};
    void* qsa_idx_k_norm{nullptr};

    // MoE weights (all 40 layers)
    void* moe_router{nullptr};  // [256, H] BF16
    Qwen4MoeRoutedLayerPtrs moe_routed;
    LinearWeight sh_gate;
    LinearWeight sh_up;
    LinearWeight sh_down;
    void* sh_gate_w{nullptr};  // [H] BF16
  };

  struct PrefixCkpt {
    std::vector<std::uint32_t> tokens;
    std::vector<ImageSpan> image_spans;
    std::int64_t rope_delta{0};
    void* d_snapshot{nullptr};  // copy of bank.d_recurrent_region (64.03 MiB)
    bool has_cached_topk{false};
    std::uint32_t cached_suppress_tok{0xFFFFFFFFu};
    TopKEntry cached_topk[64]{};
  };

  static constexpr int kMaxKvBanks = 3;
  static constexpr std::uint32_t kKvBlockSize = 16;

  struct KvBank {
    std::uint32_t max_ctx{0};
    std::vector<void*> d_k_cache;
    std::vector<void*> d_v_cache;
    std::vector<void*> d_idx_raw_k;
    std::vector<void*> d_idx_block_keys;
    void* d_recurrent_region{nullptr};
    std::size_t recurrent_region_bytes{0};
    std::vector<void*> d_gdn_h;
    std::vector<float*> d_gdn_conv;
    float* d_ple_conv{nullptr};
    std::size_t ple_conv_bytes{0};

    std::vector<GdnCommitLayerDesc> gdn_commit_descs;
    std::vector<QsaPoolLayerDesc> qsa_pool_descs;

    std::vector<PrefixCkpt> prefix_ckpts;
    std::vector<Prediction::Token> written;  // the last reply

    // Per-bank CUDA graphs: [regime: 0=inert, 1=active][K: 1..8]
    // K==1 is serial decode (in-place GDN + QSA block pool); K==2..8 is deferred verify.
    void* graph_exec[2][Qwen4DFlash2Drafter::kBlockSize + 1]{};
    bool graph_failed[2][Qwen4DFlash2Drafter::kBlockSize + 1]{};
  };

  [[nodiscard]] bool has_bank(int idx) const noexcept {
    return idx >= 0 && idx < kMaxKvBanks && banks_[idx].max_ctx > 0 &&
           banks_[idx].d_recurrent_region != nullptr;
  }
  [[nodiscard]] int select_bank(int requested, std::size_t needed_ctx) const noexcept;
  [[nodiscard]] bool alloc_bank(KvBank& bank, std::uint32_t max_ctx, std::size_t num_ckpts,
                                std::string* err_out);
  void free_bank(KvBank& bank);
  /// Every piece of a bank that holds its first `n` tokens. The last is the state at its first checkpoint.
  [[nodiscard]] std::vector<std::pair<void*, std::size_t>> opening_pieces(KvBank& bank, std::size_t n) const;
  /// Before a bank is given a prompt that begins otherwise: put its opening aside, and bring back that of this one.
  void change_opening(KvBank& bank, const std::vector<std::uint32_t>& prompt_ids, void* stream);
  [[nodiscard]] bool alloc_scratch(std::string* err_out);
  void free_all();

  void run_linear(const LinearWeight& lw, const void* a_bf16, void* c_bf16, std::uint32_t M,
                  std::uint32_t N, std::uint32_t K, void* stream,
                  const std::uint8_t* act_mx_q = nullptr,
                  const std::uint8_t* act_mx_sf = nullptr);

  [[nodiscard]] bool forward_chunk(const std::uint32_t* tok_ids, std::uint32_t count,
                                   std::uint32_t start_pos, const std::uint32_t* ple_carry,
                                   std::size_t ple_carry_len, bool compute_logits,
                                   std::uint32_t suppress_tok, void* stream, std::string* err_out,
                                   const VisualOverlay* vis = nullptr, bool capture_taps = false,
                                   bool force_full_lm_head = false);

  /// Packed multi-branch read-only scoring pass over `B` branches (`2..8`) sharing the frozen
  /// Bank-2 prefix `[0..prefix_len)` without mutating Bank-2 recurrent states. Writes `[B, vocab]`
  /// BF16 exact logits into `d_logits_bf16_`.
  [[nodiscard]] bool forward_branches_packed(
      const std::uint32_t* packed_toks, std::uint32_t count, std::uint32_t prefix_len,
      const std::vector<std::uint32_t>& ple_row_ids, const std::vector<int>& cu_seqlens,
      const std::vector<std::uint32_t>& end_rows,
      const std::vector<std::uint32_t>& row_branch_off,
      const std::vector<std::uint32_t>& row_local_t,
      const std::vector<std::uint32_t>& rope_pos, std::uint32_t max_branch_len, void* stream,
      std::string* err_out);

  void emit_decode_or_verify_body(int bank_idx, std::uint32_t K, bool active_qsa, bool verify_mode,
                                  void* stream);

  [[nodiscard]] bool decode_or_verify_fast(
      const std::uint32_t* tok_ids, std::uint32_t K, std::uint32_t kv_pos, std::uint32_t rope_pos,
      const std::uint32_t ple_carry[2], std::uint32_t suppress_tok, bool verify_mode,
      std::uint32_t gdn_pending_commit, std::vector<std::pair<float, std::uint32_t>>* out_topks,
      void* stream, std::string* err_out);

  [[nodiscard]] bool generate_tokens_impl(const std::vector<std::uint32_t>& prompt_ids,
                                          const GenerateParams& params, GenerateResult& out,
                                          void* stream, std::string* err_out,
                                          const std::vector<std::uint32_t>* save_ckpt_lens,
                                          bool prefilled_think_open, const VisualOverlay* vis);

  SparkQwenConfig cfg_{};
  Qwen4Tokenizer tok_;
  Qwen4PleGeometry ple_geom_;
  Qwen4PleTable ple_table_;
  std::string ple_bin_path_;
  Qwen4VisionEncoder vision_;
  Qwen4DFlash2Drafter dflash2_;
  DFlashConfPolicy conf_policy_{};
  bool loaded_{false};
  bool use_mxfp8_w8a8_{false};
  bool use_hc_fp8_{false};
  bool use_prefill_hc_mx8_{false};
  bool use_prefill_hc_bf16_hw_{false};
  bool use_qsa_prefill_fp8_{false};
  bool use_gdn_h_bf16_{false};
  bool use_q2_lm_head_{false};
  bool cuda_graphs_enabled_{false};

  std::size_t weight_bytes_{0};
  std::size_t kv_bytes_{0};
  std::size_t scratch_bytes_{0};

  // Model weights (resident in WeightArena)
  void* d_embed_w_{nullptr};
  HcWeights hc_head_{};
  void* d_lm_head_w_{nullptr};
  float* d_lm_head_row_scale_{nullptr};
  bool lm_head_is_fp8_{false};
  PleWeights ple_{};
  std::vector<LayerWeights> layers_;
  std::uint32_t num_gdn_layers_{0};
  std::uint32_t num_qsa_layers_{0};

  // Device-side MoE pointer & alpha tables + tiled MXFP8 cuBLASLt weight scales + pre-transposed mHC up_wt
  void* d_moe_meta_blob_{nullptr};
#if GLITTER_HAS_CUDA
  void* d_mx8_s_lt_slab_{nullptr};
  void* d_hc_up_wt_slab_{nullptr};
  void* d_hc_fp8_slab_{nullptr};
  void* d_lm_head_q2_slab_{nullptr};
  std::uint32_t* d_lm_head_q2_codes_{nullptr};
  void* d_lm_head_q2_scales_{nullptr};
  int* d_identity_block_table_{nullptr};
#endif

  // 3 isolated KV/state banks
  KvBank banks_[kMaxKvBanks]{};
  int active_bank_{0};
  /// What an opening left behind in a bank, in main memory.
  OpeningShelf<std::vector<std::uint8_t>> openings_;

#if GLITTER_HAS_CUDA
  // Reusable GPU scratch arena (one contiguous allocation carved into 256B-aligned regions)
  void* d_scratch_blob_{nullptr};
  void* d_decode_hdr_{nullptr};
  std::uint32_t* d_decode_tok_ids_{nullptr};
  std::uint32_t* d_decode_ple_row_ids_{nullptr};
  std::uint32_t* d_tok_ids_{nullptr};
  std::uint32_t* d_step_pos_{nullptr};           // [2] u32: {kv_pos, rope_pos}
  std::uint32_t* d_step_suppress_{nullptr};      // [1] u32
  std::uint32_t* d_gdn_pending_commit_{nullptr}; // [1] u32: prior step accepted prefix for fuse_n!
  std::int32_t* d_vis_map_{nullptr};         // [T] i32
  std::uint32_t* d_mrope_t_{nullptr};        // [T] u32
  std::uint32_t* d_mrope_h_{nullptr};        // [T] u32
  std::uint32_t* d_mrope_w_{nullptr};        // [T] u32

  void* d_embed_bf16_{nullptr};
  float* d_highway_f32_{nullptr};
  float* d_hc_normed_f32_{nullptr};
  std::uint8_t* d_hc_normed_mx_q_{nullptr};
  std::uint8_t* d_hc_normed_mx_sf_{nullptr};
  void* d_highway_bf16_{nullptr};
  float* d_hc_low_f32_{nullptr};
  void* d_hc_up_wt_bf16_{nullptr};
  void* d_hc_inj_pre_bf16_{nullptr};
  float* d_hc_inj_f32_{nullptr};
  void* d_hidden_bf16_{nullptr};
  void* d_block_out_bf16_{nullptr};
  void* d_mx8_w_bf16_{nullptr};
  std::uint8_t* d_act_mx_q_{nullptr};
  std::uint8_t* d_act_mx_sf_{nullptr};

  // PLE scratch + verify backup
  std::uint8_t* d_ple_fp8_{nullptr};
  std::uint32_t* d_ple_row_ids_{nullptr};
  void* d_ple_emb_bf16_{nullptr};
  void* d_ple_key_bf16_{nullptr};
  void* d_ple_val_bf16_{nullptr};
  float* d_ple_gated_f32_{nullptr};
  float* d_ple_normed_f32_{nullptr};
  float* d_ple_out_f32_{nullptr};
  float* d_ple_conv_backup_{nullptr};

  // GDN scratch + deferred verify staging (30 layers x 8 rows)
  void* d_gdn_qkv_bf16_{nullptr};
  void* d_gdn_qkv_conv_bf16_{nullptr};
  void* d_gdn_z_bf16_{nullptr};
  void* d_gdn_raw_out_bf16_{nullptr};
  void* d_gdn_out_bf16_{nullptr};
  float* d_gdn_ba_raw_f32_{nullptr};
  float* d_gdn_gate_f32_{nullptr};
  float* d_gdn_beta_f32_{nullptr};
  float* d_gdn_h_f32_tmp_{nullptr};
  std::vector<void*> d_gdn_verify_stage_qkv_;
  std::vector<float*> d_gdn_verify_stage_gb_;

  // QSA scratch
  void* d_qsa_qg_bf16_{nullptr};
  void* d_qsa_q_bf16_{nullptr};
  void* d_qsa_gate_bf16_{nullptr};
  void* d_qsa_k_bf16_{nullptr};
  void* d_qsa_v_bf16_{nullptr};
  void* d_qsa_attn_bf16_{nullptr};
  void* d_qsa_idx_qk_bf16_{nullptr};
  float* d_qsa_idx_q_f32_{nullptr};
  float* d_qsa_scores_f32_{nullptr};
  int* d_qsa_sel_i32_{nullptr};
  void* d_qsa_fp8_shadow_{nullptr};

  // MoE scratch
  float* d_router_logits_f32_{nullptr};
  std::uint32_t* d_topk_ids_u32_{nullptr};
  float* d_topk_weights_f32_{nullptr};
  void* d_sh_gate_bf16_{nullptr};
  void* d_sh_up_bf16_{nullptr};
  void* d_sh_out_bf16_{nullptr};
  std::uint32_t* d_moe_ws_u32_{nullptr};
  void* d_moe_act_buf_{nullptr};
  void* d_moe_routed_bf16_{nullptr};
  void* d_moe_a_nvfp4_{nullptr};
  int* d_moe_offsets_i32_{nullptr};
  int* d_moe_sorted_tok_i32_{nullptr};
  int* d_moe_tok_to_perm_i32_{nullptr};

  // DFlash2 5-tap accumulator `[T, 5 * H]` BF16
  void* d_dflash_taps_{nullptr};

  // Logits `[8, vocab]` + Q2 exact refine scratch + Multi-row Top-K
  void* d_logits_bf16_{nullptr};
  int* d_q2_row_max_{nullptr};
  std::uint32_t* d_q2_cand_count_{nullptr};
  std::uint32_t* d_q2_cand_ids_{nullptr};
  TopKEntry* d_topk_scratch_{nullptr};
  TopKEntry* d_topk_out_{nullptr};

  // Packed multi-branch `/v1/systemone` metadata scratch (~17 KiB inside d_scratch_blob_)
  static constexpr std::uint32_t kMaxPackedBranches = 8u;
  int* d_branch_cu_seqlens_{nullptr};
  std::uint32_t* d_branch_end_rows_{nullptr};
  std::uint32_t* d_branch_row_off_{nullptr};
  std::uint32_t* d_branch_row_local_t_{nullptr};
  const float** d_branch_h_init_ptrs_{nullptr};
  const float** d_branch_conv_init_ptrs_{nullptr};

  // Zero-copy mapped host PLE buffer (`cudaHostAllocMapped`) + pinned decode step I/O
  std::uint8_t* h_ple_mapped_{nullptr};
  std::uint8_t* d_ple_mapped_{nullptr};
  void* h_step_pinned_{nullptr};
#endif

  // Host staging buffer for prefill PLE mmap gather & Bank-2 SystemOne exact logit readout
  std::vector<std::uint8_t> h_ple_gather_;
  std::vector<std::uint16_t> h_score_logits_bf16_;
};

}  // namespace glitter::sparkqwen
