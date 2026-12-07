// SPDX-License-Identifier: Apache-2.0
#pragma once

#include <atomic>
#include <condition_variable>
#include <cstdint>
#include <deque>
#include <memory>
#include <mutex>
#include <string>
#include <string_view>
#include <thread>
#include <unordered_map>
#include <vector>

#include "glitter/bpe_tokenizer.hpp"
#include "glitter/memory.hpp"
#include "glitter/sparkle.hpp"
#include "pack_store.hpp"
#include "vision.hpp"

namespace glitter::sparkscore {

struct SparkScoreConfig {
  std::uint32_t num_layers{64};
  std::uint32_t hidden_size{5120};
  std::uint32_t intermediate_size{17408};
  std::uint32_t vocab_size{248320};
  std::uint32_t num_attention_heads{24};
  std::uint32_t num_key_value_heads{4};
  std::uint32_t head_dim{256};
  std::uint32_t rotary_dim{64};
  float rope_theta{10000000.0f};
  float rms_norm_eps{1e-6f};
  std::uint32_t full_attention_interval{4};
  std::uint32_t linear_num_key_heads{16};
  std::uint32_t linear_key_head_dim{128};
  std::uint32_t linear_num_value_heads{48};
  std::uint32_t linear_value_head_dim{128};
  std::uint32_t linear_conv_kernel_dim{4};
  std::uint32_t max_tokens{16384};
  std::uint32_t max_branches{128};
  bool use_w4a8{false};
};

struct ScoreBatchRequest {
  std::vector<std::uint32_t> pack_tokens;  // Optional knowledge pack tokens
  std::string pack_id;                     // Optional explicit held pack_id lookup
  std::vector<std::uint32_t> prefix;       // Shared prefix after pack (or state block for images)
  std::vector<std::vector<std::uint32_t>> branches;
  std::vector<std::vector<std::uint32_t>> options_per_branch;
  bool prefix_bidir{true};
  std::vector<DecodedImage> images;  // Decoded RGB images for vision scoring
  bool remember{true};               // Cache image pack in PackStore (false for ephemeral frames)
};

struct ScoreBatchResult {
  std::vector<std::vector<float>> probs;   // [num_branches][num_options]
  std::vector<std::vector<float>> logits;  // raw FP32 readout logits before softmax
  double engine_ms{0.0};
  std::uint32_t total_tokens{0};
  std::uint32_t passes{1};
  std::uint32_t batched{1};
  std::string pack_status;  // "" | "built" | "held" | "off"
  std::string pack_id;
  std::uint32_t pack_tokens{0};
  bool pack_not_found{false};  // True when explicit pack_id was absent (HTTP 404)
};

/// Question specification for `/v1/systemone` (`d3-ultra` `header-v1` prompt layout).
struct SystemOneQuestion {
  std::string name;
  std::string type;  // "noul" | "choice" | "score"
  std::string instructions;
  std::vector<std::string> option_keys;
  std::vector<std::string> option_texts;
  std::vector<std::string> header_options;
  std::vector<std::string> score_legend_raw;  // Original criteria strings/JSON for legend
};

struct TemperatureConfig {
  double star{1.0};
  double noul{-1.0};    // < 0 -> inherit star
  double choice{-1.0};  // < 0 -> inherit star
  double score{-1.0};   // < 0 -> inherit star

  double for_type(std::string_view kind) const noexcept {
    if (kind == "noul" && noul > 0.0) return noul;
    if (kind == "choice" && choice > 0.0) return choice;
    if (kind == "score" && score > 0.0) return score;
    return star;
  }
};

struct SystemOneRequest {
  std::string model{"sparkscore-d3"};
  std::string state;
  bool state_is_empty{false};
  std::string knowledge;
  std::vector<DecodedImage> images;
  bool remember{true};
  bool permutation_average{false};
  TemperatureConfig temperature{};
  std::uint32_t per_question_context{32768};
  std::uint32_t per_request_context{65536};
  std::vector<SystemOneQuestion> questions;
};

struct SystemOneAnswer {
  std::string name;
  std::string type;
  double noul{0.0};
  std::string choice;
  double score{0.0};
  double confidence{0.0};
  std::vector<std::pair<std::string, double>> probabilities;
  std::vector<std::pair<std::string, std::string>> legend;
};

struct SystemOneResult {
  std::string model{"sparkscore-d3"};
  std::vector<SystemOneAnswer> answers;
  std::uint32_t input_tokens{0};
  std::uint32_t prefix_tokens{0};
  std::uint32_t pack_tokens{0};
  std::uint32_t passes{0};
  std::string pack_status;  // "" | "built" | "held" | "off"
  double render_ms{0.0};
  double engine_ms{0.0};
  double answer_ms{0.0};
  double total_ms{0.0};
  int error_status{0};      // 400 (max_tokens_exceeded) | 422 (unsupported)
  std::string error_type;   // "max_tokens_exceeded" | "unsupported"
};

class SparkScoreEngine {
 public:
  SparkScoreEngine() = default;
  ~SparkScoreEngine();

  SparkScoreEngine(const SparkScoreEngine&) = delete;
  SparkScoreEngine& operator=(const SparkScoreEngine&) = delete;

  [[nodiscard]] bool load(const std::string& glit_path, const std::string& tokenizer_json_path,
                          const std::string& decision_config_path, WeightArena& arena,
                          std::uint32_t max_tokens, std::uint32_t max_branches,
                          std::string* err_out = nullptr);

  void set_w4a8(bool enable) noexcept { cfg_.use_w4a8 = enable; }
  void configure_pack_store(const PackStoreConfig& cfg) { pack_store_.configure(cfg); }

  /// Start/stop the adaptive multi-request coalescing GPU worker thread.
  /// When started, concurrent calls to `score_tokens` / `score_systemone` automatically merge into
  /// a single GPU forward pass with bit-exact merged-vs-solo invariance (`max |dp| == 0.000000`).
  void start_scheduler(void* stream = nullptr);
  void stop_scheduler();

  [[nodiscard]] bool score_tokens(const ScoreBatchRequest& req, ScoreBatchResult& out,
                                  void* stream = nullptr, std::string* err_out = nullptr);

  [[nodiscard]] bool score_systemone(const SystemOneRequest& req, SystemOneResult& out,
                                     void* stream = nullptr, std::string* err_out = nullptr);

  [[nodiscard]] const SparkScoreConfig& config() const noexcept { return cfg_; }
  [[nodiscard]] const BpeTokenizer& tokenizer() const noexcept { return tok_; }
  [[nodiscard]] const VisionConfig& vision_config() const noexcept { return vision_.config(); }
  [[nodiscard]] bool has_vision() const noexcept { return vision_.loaded(); }
  [[nodiscard]] PackStore& pack_store() noexcept { return pack_store_; }
  [[nodiscard]] const PackStore& pack_store() const noexcept { return pack_store_; }
  [[nodiscard]] std::size_t weight_bytes() const noexcept { return weight_bytes_; }
  [[nodiscard]] std::size_t scratch_bytes() const noexcept { return scratch_bytes_; }
  [[nodiscard]] const std::vector<std::string>& codes() const noexcept { return codes_; }
  [[nodiscard]] const std::vector<std::uint32_t>& code_token_ids() const noexcept {
    return code_token_ids_;
  }
  [[nodiscard]] bool has_cublaslt_mlp() const noexcept { return use_cublaslt_mlp_; }
  [[nodiscard]] std::uint32_t image_pad_id() const noexcept { return image_pad_id_; }

 private:
  enum class ProjFormat : std::uint8_t {
    Fp8T = 0,     // Transposed [K, N] FP8 + [N/128] FP32 scales (`dense_w8a8_fp8t`)
    Nvfp4Lt = 1,  // Row-major [N, K/2] NVFP4 + 128x4 swizzled UE4M3 scales (`cublasLt`)
    Fp8Lt = 2,    // Row-major [N, K] FP8 + scalar weight_scale & input_scale (`cublasLt`)
  };

  struct LayerWeights {
    bool is_full{false};
    void* in_norm{nullptr};
    void* post_norm{nullptr};

    void* mlp_gu_w{nullptr};
    void* mlp_gu_s{nullptr};
    void* gate_w{nullptr};
    void* gate_s{nullptr};
    float gate_s2{1.0f};
    void* up_w{nullptr};
    void* up_s{nullptr};
    float up_s2{1.0f};
    void* down_w{nullptr};
    void* down_s{nullptr};
    float down_s2{1.0f};

    ProjFormat gdn_qkvz_fmt{ProjFormat::Fp8T};
    void* gdn_qkvz_w{nullptr};
    void* gdn_qkvz_s{nullptr};
    float gdn_qkvz_s2{1.0f};
    float gdn_qkvz_in_scale{0.0f};

    ProjFormat gdn_out_fmt{ProjFormat::Fp8T};
    void* gdn_out_w{nullptr};
    void* gdn_out_s{nullptr};
    float gdn_out_s2{1.0f};
    float gdn_out_in_scale{0.0f};

    void* gdn_ba_w{nullptr};
    void* gdn_conv_w{nullptr};
    float* gdn_a_log{nullptr};
    float* gdn_dt_bias{nullptr};
    void* gdn_norm{nullptr};

    ProjFormat attn_qkv_fmt{ProjFormat::Fp8T};
    void* attn_qkv_w{nullptr};
    void* attn_qkv_s{nullptr};
    float attn_qkv_s2{1.0f};
    float attn_qkv_in_scale{0.0f};

    ProjFormat attn_o_fmt{ProjFormat::Fp8T};
    void* attn_o_w{nullptr};
    void* attn_o_s{nullptr};
    float attn_o_s2{1.0f};
    float attn_o_in_scale{0.0f};

    void* attn_q_norm{nullptr};
    void* attn_k_norm{nullptr};
  };

  struct QueuedJob {
    const ScoreBatchRequest* req{nullptr};
    ScoreBatchResult* out{nullptr};
    std::shared_ptr<PackEntry> preloaded_pack;
    bool preloaded_checked{false};
    std::string err;
    bool ok{false};
    bool done{false};
    std::mutex mu;
    std::condition_variable cv;
  };

  struct KnowledgeHeadCache {
    std::string head;
    std::size_t knowledge_end{0};
    std::vector<std::uint32_t> pack_ids;
  };

  [[nodiscard]] bool ensure_workspace(std::uint32_t need_tokens, std::uint32_t need_heads,
                                      std::uint32_t need_branches, std::uint32_t need_kv_blocks,
                                      std::uint32_t need_ro_pairs, std::uint32_t need_kv_copies,
                                      std::uint32_t need_vis_rows, std::string* err_out);
  void free_workspace();

  [[nodiscard]] std::shared_ptr<PackEntry> build_pack_entry(
      const std::string& pid, const std::vector<std::uint32_t>& pack_tokens, bool prefix_bidir,
      void* stream, std::string* err_out);

  [[nodiscard]] bool run_merged_pass(const std::vector<const ScoreBatchRequest*>& reqs,
                                     const std::vector<std::shared_ptr<PackEntry>>& resolved_packs,
                                     const std::vector<std::string>& pack_statuses,
                                     std::vector<ScoreBatchResult*>& outs, void* stream,
                                     std::string* err_out);

  [[nodiscard]] bool execute_single_direct(
      const ScoreBatchRequest& req, ScoreBatchResult& out, void* stream, std::string* err_out,
      std::shared_ptr<PackEntry> preloaded_pack = nullptr, bool preloaded_checked = false);

  void scheduler_loop();

  [[nodiscard]] bool get_knowledge_head(const std::string& knowledge, KnowledgeHeadCache& out,
                                        std::string* err_out);

  SparkScoreConfig cfg_{};
  BpeTokenizer tok_{};
  VisionEncoder vision_{};
  PackStore pack_store_{};

  std::vector<std::string> codes_;
  std::vector<std::uint32_t> code_token_ids_;
  std::unordered_map<std::uint32_t, std::size_t> token_id_to_code_idx_;
  std::uint32_t image_pad_id_{248056};
  std::vector<float> readout_f32_;
  std::vector<std::pair<std::uint32_t, double>> temp_by_questions_;
  bool use_cublaslt_mlp_{false};

  std::mutex kn_mu_;
  std::unordered_map<std::string, KnowledgeHeadCache> kn_cache_;

  // Device weights (owned by WeightArena in one contiguous slab)
  void* d_embed_{nullptr};
  void* d_final_norm_{nullptr};
  float* d_readout_f32_{nullptr};
  std::vector<LayerWeights> layers_;
  std::size_t weight_bytes_{0};
  std::size_t scratch_bytes_{0};

  // Adaptive multi-request coalescing scheduler (1 GPU worker -> 1 primary stream)
  std::mutex exec_mu_;  // Serializes direct calls when scheduler is inactive
  std::mutex sched_mu_;
  std::condition_variable sched_cv_;
  std::deque<QueuedJob*> sched_queue_;
  std::thread sched_thread_;
  std::atomic<bool> sched_running_{false};
  bool sched_stop_{false};
  void* sched_stream_{nullptr};
  std::atomic<std::uint32_t> inflight_callers_{0};

#if GLITTER_HAS_CUDA
  int num_sms_{48};
  float inv_ga_norm_{2.0f};
  float inv_ga_down_{4.0f};

  void* ws_slab_{nullptr};
  std::uint32_t ws_tokens_{0};
  std::uint32_t ws_heads_{0};
  std::uint32_t ws_branches_{0};
  std::uint32_t ws_kv_blocks_{0};
  std::uint32_t ws_ro_pairs_{0};
  std::uint32_t ws_kv_copies_{0};
  std::uint32_t ws_vis_rows_{0};

  void* d_hidden_{nullptr};
  void* d_normed_{nullptr};
  void* d_proj_out_{nullptr};
  void* d_work_a_{nullptr};
  void* d_work_b_{nullptr};
  void* d_work_c_{nullptr};
  void* d_work_d_{nullptr};
  float* d_gate_beta_{nullptr};
  void* d_quant_codes_{nullptr};
  void* d_quant_scales_{nullptr};
  void* d_readout_bf16_{nullptr};
  float* d_h_heads_{nullptr};     // [ws_heads_, nv, vd, kd]
  float* d_conv_heads_{nullptr};  // [ws_heads_, conv_dim, 4]
  void* d_k_cache_{nullptr};
  void* d_v_cache_{nullptr};

  std::uint32_t* d_tok_ids_{nullptr};
  std::uint32_t* d_pos_t_{nullptr};
  std::uint32_t* d_pos_h_{nullptr};
  std::uint32_t* d_pos_w_{nullptr};
  std::int64_t* d_slots_{nullptr};
  int* d_cu_seqlens_{nullptr};
  int* d_kv_lens_{nullptr};
  int* d_state_end_{nullptr};
  int* d_block_tables_{nullptr};
  const int** d_bt_ptrs_{nullptr};
  std::uint32_t* d_readout_rows_{nullptr};
  float** d_h_state_ptrs_{nullptr};
  const float** d_h_init_ptrs_{nullptr};
  const unsigned char** d_h_init_fp8_ptrs_{nullptr};
  const float** d_h_init_scale_ptrs_{nullptr};
  float** d_conv_state_ptrs_{nullptr};
  const float** d_conv_init_ptrs_{nullptr};
  const void** d_conv_init_bf16_ptrs_{nullptr};
  int* d_kv_copy_src_{nullptr};
  int* d_kv_copy_dst_{nullptr};
  int* d_kv_copy_rows_{nullptr};
  std::uint32_t* d_ro_branch_of_{nullptr};
  std::uint32_t* d_ro_code_idx_{nullptr};
  float* d_ro_logits_{nullptr};
  std::uint32_t* d_vis_dst_rows_{nullptr};
  float* d_scalar_one_{nullptr};
#endif
};

}  // namespace glitter::sparkscore
