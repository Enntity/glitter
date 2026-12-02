// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 Enntity Labs
#pragma once

#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

#include "glitter/bpe_tokenizer.hpp"
#include "glitter/format.hpp"
#include "glitter/memory.hpp"
#include "glitter/model.hpp"
#include "glitter/sparkle.hpp"

namespace glitter {

struct QwenConfig {
  std::string model_type{"qwen2"};
  int hidden_size{0};
  int intermediate_size{0};
  int num_layers{0};
  int num_heads{0};
  int num_kv_heads{0};
  int head_dim{0};
  int vocab_size{0};
  float rms_norm_eps{1e-6f};
  float rope_theta{1000000.0f};
  std::uint32_t eos_token_id{151645};
  bool is_embedding{false};
};

struct QwenLinearRef {
  const std::uint8_t* w_packed{nullptr};
  const std::uint8_t* w_scales{nullptr};
  const void* bias{nullptr};
  float tensor_scale{1.0f};
};

struct QwenLayerWeights {
  const void* in_norm{nullptr};
  const void* post_norm{nullptr};
  QwenLinearRef q{};
  QwenLinearRef k{};
  QwenLinearRef v{};
  QwenLinearRef o{};
  const void* q_norm{nullptr};  // Qwen3 per-head QK-RMSNorm (nullptr on Qwen2.5)
  const void* k_norm{nullptr};
  QwenLinearRef gate{};
  QwenLinearRef up{};
  QwenLinearRef down{};
};

struct ScoringJob {
  std::string label;
  std::vector<std::uint32_t> tokens;
  std::int64_t release_us{0};
  std::int64_t sla_us{150'000};
};

struct ScoringResult {
  std::string label;
  std::int64_t started_us{0};
  std::int64_t finished_us{0};
  std::uint32_t gpu_us{0};
  std::vector<float> embedding;
};

/// Unified SM121 Transformer model slot supporting BOTH Qwen2.5 (chat LLM) and
/// Qwen3 (chat LLM or real-time semantic embedder/scorer) inside Glitter's shared
/// WeightArena, global KvPagePool, shared Scratchpad, and QuantumScheduler.
class QwenModelSlot final : public ModelSlot {
 public:
  QwenModelSlot(ModelId id, std::string name, ModelKind kind, PriorityClass priority);
  ~QwenModelSlot() override;

  /// Load a `.glit` pack into the shared `WeightArena` (256B-aligned GPU weights).
  [[nodiscard]] bool load(const std::string& glit_path, WeightArena& weight_arena,
                          std::string* err_out = nullptr);

  /// Configure a generative prompt + decode budget (for ModelKind::Llm).
  void start_generation(std::vector<std::uint32_t> prompt_tokens, int max_new_tokens,
                        std::uint32_t burst_quanta = 4);

  /// Enqueue a real-time semantic scoring/embedding job (for ModelKind::Scorer).
  void enqueue_scoring_job(ScoringJob job);

  /// Synchronously compute one L2-normalized last-token embedding (with optional Matryoshka dims).
  [[nodiscard]] bool embed_tokens(const std::vector<std::uint32_t>& tokens,
                                  std::vector<float>& out_embedding, int target_dims = 0,
                                  std::string* err_out = nullptr);

  [[nodiscard]] bool done() const noexcept;
  [[nodiscard]] const QwenConfig& config() const noexcept { return cfg_; }
  [[nodiscard]] std::size_t weight_bytes() const noexcept { return weight_bytes_; }
  [[nodiscard]] int tokens_per_kv_page(std::size_t page_bytes) const noexcept;
  [[nodiscard]] const std::vector<std::uint32_t>& generated_tokens() const noexcept {
    return generated_tokens_;
  }
  [[nodiscard]] const std::vector<ScoringResult>& scoring_results() const noexcept {
    return scoring_results_;
  }
  [[nodiscard]] std::uint64_t peak_kv_pages() const noexcept { return peak_kv_pages_; }
  [[nodiscard]] std::uint64_t total_kv_allocs() const noexcept { return total_kv_allocs_; }

  // ModelSlot interface
  [[nodiscard]] ModelId id() const noexcept override { return id_; }
  [[nodiscard]] std::string_view name() const noexcept override { return name_; }
  [[nodiscard]] ModelKind kind() const noexcept override { return kind_; }
  [[nodiscard]] QuantumWork peek_work(std::int64_t now_us) const noexcept override;
  [[nodiscard]] QuantumOutcome execute_quantum(ExecContext& ctx,
                                               const QuantumWork& work) override;
  [[nodiscard]] bool load_pack(const SparklePack& pack, SparkleRuntime& rt,
                               std::string* err_out) override;
  void unload(SparkleRuntime& rt) noexcept override;
  [[nodiscard]] bool command(std::string_view cmd, std::string_view json_args,
                             std::string* json_out, std::vector<std::byte>* bin_out,
                             std::string* err_out) override;
  [[nodiscard]] std::size_t resident_weight_bytes() const noexcept override {
    return weight_bytes_;
  }

 private:
  void release_active_kv(KvPagePool* pool, bool keep_warm);
  bool ensure_kv_slot(KvPagePool* pool, int pos);
  bool forward_one_token(ExecContext& ctx, std::uint32_t token_id, int pos, bool compute_logits,
                         bool compute_embedding, std::uint32_t* out_next_token,
                         std::vector<float>* out_embedding, bool sync = true);

  ModelId id_;
  std::string name_;
  ModelKind kind_;
  PriorityClass priority_;
  QwenConfig cfg_{};
  std::size_t weight_bytes_{0};
  SparkleRuntime rt_{};
  BpeTokenizer tok_{};
  bool tok_loaded_{false};
  bool append_eos_{true};
  int max_embed_tokens_{4096};

  // Resident device weight pointers inside shared WeightArena
  const void* embed_tokens_{nullptr};
  const void* final_norm_{nullptr};
  const void* lm_head_{nullptr};
  std::vector<QwenLayerWeights> layers_;

  // Per-layer physical page IDs drawn dynamically from Glitter's global KvPagePool
  static constexpr int kMaxPagesPerLayer = 256;
  std::vector<std::vector<std::uint32_t>> kv_pages_;
#if GLITTER_HAS_CUDA
  std::uint32_t* dev_block_tables_{nullptr};  // [num_layers * kMaxPagesPerLayer] on device
  std::uint32_t* dev_argmax_out_{nullptr};    // 4-byte argmax result on device
  float* dev_emb_out_{nullptr};               // [hidden_size] FP32 embedding output on device
#endif
  std::uint64_t peak_kv_pages_{0};
  std::uint64_t total_kv_allocs_{0};

  // Generation state (Llm mode)
  std::vector<std::uint32_t> prompt_tokens_;
  std::vector<std::uint32_t> generated_tokens_;
  std::size_t prompt_cursor_{0};
  int max_new_tokens_{0};
  int seq_pos_{0};
  std::uint32_t pending_decode_token_{0};
  std::uint32_t burst_quanta_{4};
  bool gen_finished_{true};

  // Scoring queue state (Scorer mode)
  std::vector<ScoringJob> scoring_jobs_;
  std::size_t scoring_job_idx_{0};
  std::size_t scoring_tok_idx_{0};
  std::int64_t scoring_cur_start_us_{0};
  std::uint32_t scoring_cur_gpu_us_{0};
  std::vector<ScoringResult> scoring_results_;
};

}  // namespace glitter
