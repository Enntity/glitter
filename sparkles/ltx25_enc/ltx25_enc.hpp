#pragma once

#include <cstddef>
#include <cstdint>
#include <string>
#include <string_view>
#include <unordered_map>
#include <vector>

#include "glitter/format.hpp"
#include "glitter/sparkle.hpp"

namespace glitter {

/// Zero-dependency SentencePiece-style BPE tokenizer for Gemma-4 (`tokenizer.json`).
/// Exact match to HuggingFace `LTXGemmaTokenizer`: Replace(' ' -> '▁'), BPE merges by rank,
/// `<0xXX>` byte fallback, leading BOS (`bos_token_id = 2`), max_length truncation.
class Gemma4BpeTokenizer {
 public:
  [[nodiscard]] bool load(const std::string& tokenizer_json_path, std::string* err_out = nullptr);
  [[nodiscard]] std::vector<std::uint32_t> encode(std::string_view text, int max_length = 1024,
                                                  bool add_bos = true) const;
  [[nodiscard]] std::size_t vocab_size() const noexcept { return vocab_.size(); }

 private:
  struct MergeEntry {
    std::uint32_t rank{0};
    std::uint32_t merged_id{0};
  };

  std::uint32_t bos_id_{2};
  std::uint32_t unk_id_{3};
  std::unordered_map<std::string, std::uint32_t> vocab_;
  std::unordered_map<std::uint64_t, MergeEntry> merge_ranks_;
  std::uint32_t byte_ids_[256]{};
};

struct Ltx25EncTimings {
  double load_ms{0.0};
  double gemma_ms{0.0};
  double agg_ms{0.0};
  double conn_ms{0.0};
  double total_ms{0.0};
  int num_tokens{0};
};

/// Staged-NVMe SM121 NVFP4 Gemma-4-12B + LTX-2.5 1D Connector prompt encoder (`arch = "ltx25_enc"`).
/// Steady-state GPU footprint: 0 GiB (weights streamed per call under `ScopedGpuIoSuspend`, freed
/// immediately after encoding, with cooperative RT/FG-LLM yield between every Gemma-4 layer).
class Ltx25TextEncoderSlot final : public ModelSlot {
 public:
  Ltx25TextEncoderSlot(ModelId id, std::string name);
  ~Ltx25TextEncoderSlot() override;

  [[nodiscard]] ModelId id() const noexcept override { return id_; }
  [[nodiscard]] std::string_view name() const noexcept override { return name_; }
  [[nodiscard]] ModelKind kind() const noexcept override { return ModelKind::Custom; }
  [[nodiscard]] QuantumWork peek_work(std::int64_t /*now_us*/) const noexcept override {
    return QuantumWork{};
  }
  [[nodiscard]] QuantumOutcome execute_quantum(ExecContext& /*ctx*/,
                                               const QuantumWork& /*work*/) override {
    return QuantumOutcome{};
  }

  [[nodiscard]] bool load_pack(const SparklePack& pack, SparkleRuntime& rt,
                               std::string* err_out) override;
  void unload(SparkleRuntime& rt) noexcept override;
  [[nodiscard]] bool command(std::string_view cmd, std::string_view json_args,
                             std::string* json_out, std::vector<std::byte>* bin_out,
                             std::string* err_out) override;
  [[nodiscard]] std::size_t resident_weight_bytes() const noexcept override {
    return weights_.size_bytes();
  }

  [[nodiscard]] bool encode_prompt(std::string_view text, std::vector<std::uint16_t>& v_out_bf16,
                                   std::vector<std::uint16_t>& a_out_bf16,
                                   Ltx25EncTimings* timings_out = nullptr,
                                   std::string* err_out = nullptr);

 private:
  void close_embed_mmap() noexcept;
  bool keep_weights();
  bool keep_{false};

  ModelId id_{kInvalidModelId};
  std::string name_;
  const CudaContext* cuda_ref_{nullptr};
  const GpuYieldHook* gpu_yield_{nullptr};

  GlitFile enc_glit_;
  MemorySlab weights_;  // all of them, when the pack asks for it and they fit; else streamed per prompt
  Gemma4BpeTokenizer tok_;
  std::string embed_path_;
  int embed_fd_{-1};
  const std::uint16_t* embed_mmap_{nullptr};
  std::size_t embed_bytes_{0};

  int num_layers_{48};
  int hidden_size_{3840};
  int inter_size_{15360};
  int vocab_size_{262144};
  int num_heads_{16};
  int sliding_kv_heads_{8};
  int sliding_head_dim_{256};
  int global_kv_heads_{1};
  int global_head_dim_{512};
  float rms_norm_eps_{1e-6f};
  float rope_theta_sliding_{10000.0f};
  float rope_theta_full_{1000000.0f};
  float partial_rotary_factor_{0.25f};
  int v_dim_{4096};
  int v_heads_{32};
  int v_head_dim_{128};
  int v_conn_layers_{8};
  int a_dim_{2048};
  int a_heads_{32};
  int a_head_dim_{64};
  int a_conn_layers_{8};
  int num_registers_{128};
  int connector_max_pos_{4096};
  std::vector<bool> is_full_attn_;

  std::uint64_t encodes_completed_{0};
  Ltx25EncTimings last_timings_{};
};

}  // namespace glitter
