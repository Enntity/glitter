#pragma once

#include <cstdint>
#include <functional>
#include <string>
#include <string_view>
#include <unordered_map>
#include <vector>

#include "dflash2.hpp"
#include "vision_inkling.hpp"
#include "glitter/bpe_tokenizer.hpp"
#include "glitter/memory.hpp"
#include "glitter/sparkle.hpp"
#include "glitter/tool_choice_plan.hpp"

namespace glitter::inkling {

struct InklingConfig {
  std::uint32_t num_physical_layers{24};
  std::uint32_t num_visits{48};
  std::uint32_t core_start{6};
  std::uint32_t core_end{18};
  std::uint32_t num_passes{3};
  std::uint32_t hidden_size{2304};
  std::uint32_t vocab_size{201024};
  std::uint32_t unpadded_vocab_size{200058};
  std::uint32_t eos_token_id{200006};
  std::uint32_t num_attention_heads{24};
  std::uint32_t num_key_value_heads{8};
  std::uint32_t head_dim{128};
  std::uint32_t d_rel{16};
  std::uint32_t rel_extent{1024};
  std::uint32_t sliding_window_size{1024};
  std::uint32_t n_routed_experts{128};
  std::uint32_t num_experts_per_tok{8};
  std::uint32_t moe_intermediate_size{1152};
  std::uint32_t sconv_kernel_size{4};
  std::uint32_t gate_rank{64};
  float rms_norm_eps{1e-6f};
  float qk_l2_clip{22.627417f};
  float rel_l2_clip{8.0f};
  float log_scaling_n_floor{8192.0f};
  float log_scaling_alpha{0.1f};
  float final_logit_softcap{30.0f};
  float mlp_gate_softcap{4.0f};
  float mlp_up_softcap{25.0f};
  float route_scale{8.0f};
  std::uint32_t max_ctx{65536};
  std::uint32_t prefill_chunk{512};
  std::string default_reasoning_effort{"low"};
};

struct ToolCall {
  std::string id;
  std::string name;
  std::string arguments_json;
};

struct ContentPart {
  bool is_image{false};
  std::string text;
  std::string image_url;  // data:image/<jpeg|png>;base64,...
};

struct ChatMessage {
  std::string role;  // "system" | "user" | "assistant" | "tool"
  std::string content;
  std::string reasoning_content;
  std::string name;
  std::string tool_call_id;
  std::vector<ToolCall> tool_calls;
  std::vector<ContentPart> parts;  // non-empty when message contains multimodal content parts
};

struct GenerateParams {
  std::uint32_t max_tokens{512};
  std::uint32_t thinking_token_budget{0};  // 0 = unlimited unless skip_thinking=true; >0 caps <|content_thinking|> tokens
  bool skip_thinking{false};               // true => suppress <|content_thinking|> from step 0 (0 ms think!)
  float temperature{0.6f};
  float top_p{0.95f};
  std::uint32_t top_k{40};
  float presence_penalty{0.0f};
  float frequency_penalty{0.0f};
  float repetition_penalty{1.0f};
  // Automatic, language-agnostic turn-opener anti-repetition logit penalty (0 disables).
  float opener_repetition_penalty{4.5f};
  std::unordered_map<std::uint32_t, float> logit_bias;
  // Recent assistant reply texts (populated automatically by chat() from message history).
  std::vector<std::string> recent_reply_texts;
  std::uint64_t seed{0};
  std::string reasoning_effort;  // empty -> config default ("low")
  std::string tools_json;        // optional JSON array of tool specs
  ToolChoiceMode tool_choice_mode{ToolChoiceMode::Auto};
  std::string forced_tool_name;  // non-empty when tool_choice_mode == Named
  int kv_bank{0};                // 0 = foreground/live voice, 1 = background/presence thinking
  bool disable_dflash2{false};   // true => bypass DFlash2 speculative decode (for parity A/B testing)
  std::uint32_t dflash2_verify_rows{0};  // 0 = adaptive conf-gated 2..8; 2..8 = fixed target verify rows
  std::uint32_t prefill_chunk_override{0};  // 0 = cfg_.prefill_chunk; >0 caps chunk for fast cancel
  std::function<bool(std::uint32_t token_id, std::string_view delta)> on_token;
  /// Optional yield callback invoked between prefill chunks and decode steps for Hard-RT preemption.
  std::function<void()> on_quantum_yield;
  /// Optional cancellation predicate polled between prefill chunks and decode steps (<= 15-40 ms abort!).
  std::function<bool()> should_cancel;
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

class InklingEngine {
 public:
  InklingEngine() = default;
  ~InklingEngine();

  InklingEngine(const InklingEngine&) = delete;
  InklingEngine& operator=(const InklingEngine&) = delete;

  [[nodiscard]] bool load(const std::string& glit_path, const std::string& tokenizer_json_path,
                          WeightArena& arena, std::uint32_t max_ctx, std::uint32_t prefill_chunk,
                          std::string default_reasoning_effort, std::string* err_out = nullptr,
                          const std::string& dflash2_path = {});

  /// Render OpenAI-style chat messages + tools + reasoning_effort using Inkling 2 Mini's native chat template.
  [[nodiscard]] std::string format_chat_prompt(
      const std::vector<ChatMessage>& messages, std::string_view reasoning_effort = {},
      std::string_view tools_json = {}, std::vector<std::size_t>* ckpt_char_offsets = nullptr,
      const std::vector<std::uint32_t>* image_token_counts = nullptr) const;

  /// Parse Inkling 2 raw turn output into thinking, visible content, and native tool_calls.
  static void parse_inkling_turn(std::string_view raw, std::string& thinking_out,
                                 std::string& content_out, std::vector<ToolCall>& tool_calls_out);

  /// Run chunked prefill + autoregressive decode (reuses KV prefix across turns when prompt matches!).
  [[nodiscard]] bool generate_prompt(std::string_view prompt_text, const GenerateParams& params,
                                     GenerateResult& out, void* stream = nullptr,
                                     std::string* err_out = nullptr,
                                     const std::vector<std::uint32_t>* save_ckpt_lens = nullptr);

  [[nodiscard]] bool generate_tokens(const std::vector<std::uint32_t>& prompt_ids,
                                     const GenerateParams& params, GenerateResult& out,
                                     void* stream = nullptr, std::string* err_out = nullptr,
                                     const std::vector<std::uint32_t>* save_ckpt_lens = nullptr);

  [[nodiscard]] bool chat(const std::vector<ChatMessage>& messages, const GenerateParams& params,
                          GenerateResult& out, void* stream = nullptr,
                          std::string* err_out = nullptr);

  void reset_cache(void* stream = nullptr);

  [[nodiscard]] const InklingConfig& config() const noexcept { return cfg_; }
  [[nodiscard]] const BpeTokenizer& tokenizer() const noexcept { return tok_; }
  [[nodiscard]] std::size_t weight_bytes() const noexcept { return weight_bytes_; }
  [[nodiscard]] std::size_t kv_bytes() const noexcept { return kv_bytes_; }
  [[nodiscard]] std::size_t scratch_bytes() const noexcept { return scratch_bytes_; }
  [[nodiscard]] int kv_bank_count() const noexcept {
    int n = 1;
    for (int b = 1; b < kMaxKvBanks; ++b) {
      if (has_bank(b)) ++n;
    }
    return n;
  }
  [[nodiscard]] std::uint32_t bg_kv_max_ctx() const noexcept { return banks_[1].max_ctx; }
  [[nodiscard]] std::uint32_t aux_kv_max_ctx() const noexcept { return banks_[2].max_ctx; }
  [[nodiscard]] bool dflash2_loaded() const noexcept { return dflash2_.loaded(); }
  [[nodiscard]] std::size_t dflash2_bytes() const noexcept { return dflash2_.total_bytes(); }
  [[nodiscard]] bool vision_loaded() const noexcept { return vision_.loaded(); }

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
  };
  struct VisitSpec {
    std::uint32_t visit_idx{0};
    std::uint32_t phys_layer{0};
    std::uint32_t pass{0};
    int loop_layer{-1};
    bool is_full{false};
    bool boundary{false};
    bool save_prelude{false};
    bool restart{false};
    bool last{false};
    std::uint32_t blocks_before{0};
    std::uint32_t message_blocks{0};
  };

  struct Nvfp4Linear {
    void* w{nullptr};
    void* s{nullptr};
    void* s_swz{nullptr};  // 128x4 swizzled UE4M3 weight scales for cuBLASLt NVFP4 prefill
    float s2{1.0f};
  };

  struct MsgGateWeights {
    void* down{nullptr};
    void* forget{nullptr};
    void* gain{nullptr};
  };

  struct PhysLayerWeights {
    bool is_full{false};
    void* attn_norm{nullptr};
    void* q_norm{nullptr};
    void* k_norm{nullptr};
    void* v_norm{nullptr};
    void* mlp_norm{nullptr};

    Nvfp4Linear wq, wk, wv, wr, wgate, wo;
    void* sink_proj{nullptr};
    void* rel_bf16{nullptr};
    void* rel_lanes{nullptr};
    void* q_clip{nullptr};
    void* rel_clip{nullptr};

    // Short convs
    void* k_sconv_w{nullptr};   // static [1024,4] or dynamic static_w [4,1024]
    void* v_sconv_w{nullptr};
    void* k_sconv_wp{nullptr};  // dynamic weight_proj [32,2304] (full only)
    void* v_sconv_wp{nullptr};
    void* attn_sconv_w{nullptr};
    void* mlp_sconv_w{nullptr};

    // Loop controllers (physical layers 6..17): [0]=attn, [1]=k, [2]=v, [3]=mlp
    bool has_ctrl{false};
    MsgGateWeights ctrl[4]{};

    // AttnRes queries
    float* attn_query{nullptr};  // NULL on layer 0
    float* mlp_query{nullptr};

    // MoE
    void* router_w{nullptr};
    float* router_b{nullptr};
    void* w13_w{nullptr};
    void* w13_s{nullptr};
    float* w13_s2{nullptr};
    void* w2_w{nullptr};
    void* w2_s{nullptr};
    float* w2_s2{nullptr};
  };

  static constexpr int kMaxKvBanks = 3;
  static constexpr std::size_t kFgPrefixCkpts = 6;
  static constexpr std::size_t kBgPrefixCkpts = 4;
  static constexpr std::size_t kAuxPrefixCkpts = 2;

  struct PrefixCkpt {
    std::vector<std::uint32_t> tokens;
    std::vector<ImageSpan> image_spans;
    void* d_snapshot{nullptr};
  };

  struct KvBank {
    std::uint32_t max_ctx{0};
    std::size_t kv_bytes{0};
    // Special-token-bounded incremental BPE tokenization cache (isolated per bank!)
    std::string tok_cache_sys_str;
    std::vector<std::uint32_t> tok_cache_sys_ids;
    std::string tok_cache_hist_str;
    std::vector<std::uint32_t> tok_cache_hist_ids;
#if GLITTER_HAS_CUDA
    void* kv_slab{nullptr};
    std::vector<void*> d_k_pool;
    std::vector<void*> d_v_pool;
    std::vector<float*> d_conv_states;
    float** d_conv_state_ptrs{nullptr};
    void* d_swa_conv_region{nullptr};
    std::size_t swa_conv_region_bytes{0};
    std::vector<PrefixCkpt> prefix_ckpts;
    std::size_t next_ring_ckpt{2};
    int* d_global_bt{nullptr};
    int* d_swa_bt{nullptr};
    // Full 48-visit M=1 decode & M=2..8 verify CUDA Graphs bound to this bank's KV/conv pointers!
    void* decode_graph_exec{nullptr};
    void* verify_graph_exec[DFlash2Drafter::kBlockSize + 1]{};
#endif
  };

  [[nodiscard]] bool has_bank(int bank) const noexcept {
#if GLITTER_HAS_CUDA
    return bank >= 0 && bank < kMaxKvBanks && banks_[bank].kv_slab != nullptr && banks_[bank].max_ctx > 0;
#else
    (void)bank;
    return false;
#endif
  }
  [[nodiscard]] bool has_bg_bank() const noexcept { return has_bank(1); }
  [[nodiscard]] int select_bank(int requested_bank, std::size_t needed_ctx) const noexcept;
  [[nodiscard]] bool allocate_kv_bank(KvBank& bank, std::uint32_t bank_max_ctx,
                                      std::size_t num_ckpts, std::string* err_out);
  void free_kv_bank(KvBank& bank);
  [[nodiscard]] bool allocate_runtime_buffers(std::string* err_out);
  void free_runtime_buffers();
  [[nodiscard]] bool generate_tokens_impl(const std::vector<std::uint32_t>& prompt_ids,
                                          const GenerateParams& params, GenerateResult& out,
                                          void* stream, std::string* err_out,
                                          const std::vector<std::uint32_t>* save_ckpt_lens,
                                          const VisualOverlay* vis);
  [[nodiscard]] bool forward_chunk(const std::uint32_t* token_ids, std::uint32_t rows,
                                   std::uint32_t pos0, std::vector<std::pair<float, std::uint32_t>>& out_topk,
                                   std::uint32_t suppress_tok, void* stream, std::string* err_out,
                                   bool need_logits = true, bool capture_taps = false,
                                   bool verify_mode = false, const VisualOverlay* vis = nullptr);
  [[nodiscard]] bool decode_step_fast(std::uint32_t tok_id, std::uint32_t pos,
                                      std::uint32_t suppress_tok,
                                      std::vector<std::pair<float, std::uint32_t>>& out_topk,
                                      void* stream, std::string* err_out);
  [[nodiscard]] bool verify_step_fast(const std::uint32_t* block_ids, std::uint32_t k_rows,
                                      std::uint32_t pos0, std::uint32_t suppress_tok,
                                      std::vector<std::pair<float, std::uint32_t>> out_topks[DFlash2Drafter::kBlockSize],
                                      void* stream, std::string* err_out);
  void rollback_verify_conv(std::uint32_t accepted_rows, std::uint32_t k_verify, void* stream);
  std::uint32_t sample_topk(const std::vector<std::pair<float, std::uint32_t>>& topk,
                            const GenerateParams& params, std::uint64_t& rng_state) const;

  InklingConfig cfg_{};
  BpeTokenizer tok_{};
  DFlash2Drafter dflash2_;
  InklingVisionEncoder vision_;
  struct DFlashConfPolicy {
    static constexpr std::uint32_t kMaxDrafts = DFlash2Drafter::kBlockSize - 1u;  // 7
    static constexpr std::uint32_t kBins = 11u;
    float verified[kMaxDrafts][kBins]{};
    float accepted[kMaxDrafts][kBins]{};
    std::uint64_t steps{0};
    std::uint32_t choose_verify_k(const float conf[DFlash2Drafter::kBlockSize],
                                  std::uint32_t max_k, std::uint32_t pos);
    void record(const float conf[DFlash2Drafter::kBlockSize], std::uint32_t drafted,
                std::uint32_t accepted_drafts);
  };
  DFlashConfPolicy conf_policy_{};
  std::vector<VisitSpec> visits_;
  std::vector<PhysLayerWeights> phys_;
  std::vector<std::uint32_t> cached_tokens_;
  KvBank banks_[kMaxKvBanks]{};
  int active_bank_{0};

  // Global device weights (owned by WeightArena)
  void* d_embed_{nullptr};
  void* d_final_norm_{nullptr};
  Nvfp4Linear lm_head_{};
  float* d_output_query_{nullptr};
  float* d_msg_queries_{nullptr};  // [12, 4, 2304]
  std::size_t weight_bytes_{0};
  std::size_t kv_bytes_{0};
  std::size_t scratch_bytes_{0};

#if GLITTER_HAS_CUDA
  int num_sms_{48};
  bool use_cublaslt_nvfp4_{false};

  // Shared activation scratch + load-time swizzled weight SFB (bank-independent)
  void* scratch_slab_{nullptr};
  void* sfb_swz_slab_{nullptr};

  // Fused M=1 mixed NVFP4+BF16 input projection table (built once at load, 1 launch/visit)
  struct VisitMixDesc {
    std::uint32_t offset{0};
    std::uint32_t count{0};
    std::uint32_t blocks{0};
  };
  void* d_mix_segs_{nullptr};
  std::vector<VisitMixDesc> visit_mix_;

  // Shared M=1 decode top-k & pinned step staging buffers (bank-independent)
  void* d_topk_tmp_{nullptr};
  void* d_topk_out_{nullptr};
  std::uint32_t* d_suppress_tok_{nullptr};
  void* h_step_pinned_{nullptr};
  void* h_topk_pinned_{nullptr};
  void* h_verify_step_pinned_{nullptr};
  void* h_verify_topk_pinned_{nullptr};
  void* d_dflash_taps_{nullptr};          // [max_chunk, 4 * H] BF16
  void* d_verify_journal_slab_{nullptr};  // 48 visits * (conv_state + 8-row conv inputs)
  float** d_verify_journal_f32_ptrs_{nullptr};
  unsigned char** d_verify_journal_u8_ptrs_{nullptr};
  std::uint32_t* d_verify_accepted_{nullptr};
  std::uint32_t verify_conv_state_bytes_{0};

  // Scratch sub-pointers into scratch_slab_ (sized for max_chunk = cfg_.prefill_chunk)
  void* d_hidden_{nullptr};
  void* d_prelude_h_{nullptr};
  void* d_msg_h_{nullptr};
  void* d_blocks_{nullptr};       // [5, max_chunk, H] BF16
  void* d_msg_blocks_{nullptr};   // [2, max_chunk, H] BF16
  float* d_res3_{nullptr};        // [3, max_chunk, H] F32
  float* d_msg4_{nullptr};        // [4, max_chunk, H] F32
  void* d_normed3_{nullptr};      // [3, max_chunk, H] BF16
  float* d_resid_{nullptr};       // [max_chunk, H] F32
  float* d_mlp_in_{nullptr};      // [max_chunk, H] F32
  void* d_mlp_normed_{nullptr};   // [max_chunk, H] BF16
  float* d_final_out_{nullptr};   // [max_chunk, H] F32
  float* d_res_sums_{nullptr};
  float* d_gate_z_{nullptr};
  void* d_q_{nullptr};
  void* d_qn_{nullptr};
  void* d_k_lin_{nullptr};
  void* d_v_lin_{nullptr};
  void* d_kc_{nullptr};
  void* d_vc_{nullptr};
  void* d_kn_{nullptr};
  void* d_vn_{nullptr};
  void* d_r_{nullptr};
  void* d_rn_{nullptr};
  void* d_gate_{nullptr};
  void* d_sink_{nullptr};
  void* d_dyn_k_{nullptr};
  void* d_dyn_v_{nullptr};
  void* d_attn_{nullptr};
  void* d_gated_{nullptr};
  void* d_proj_{nullptr};
  float* d_attn_partials_{nullptr};
  float* d_router_logits_{nullptr};
  std::uint32_t* d_expert_ids_{nullptr};
  float* d_expert_weights_{nullptr};
  void* d_moe_act_{nullptr};
  void* d_moe_y_{nullptr};
  void* d_moe_out_{nullptr};
  void* d_moe_gu_{nullptr};
  void* d_moe_sort_{nullptr};
  void* d_quant_tmp_{nullptr};
  void* d_last_normed_{nullptr};
  void* d_logits_bf16_{nullptr};
  std::uint32_t* d_tok_ids_{nullptr};
  std::uint32_t* d_pos_ids_{nullptr};
  std::int64_t* d_global_slots_{nullptr};
  std::int64_t* d_swa_slots_{nullptr};
#endif
};

}  // namespace glitter::inkling
