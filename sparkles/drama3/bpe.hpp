#pragma once

#include <array>
#include <cstdint>
#include <string>
#include <string_view>
#include <unordered_map>
#include <utility>
#include <vector>

namespace glitter {

/// Pre-encoded Fish DAC voice reference entry from `voice_refs.json`.
struct VoiceRefSpec {
  std::string transcript;
  std::uint32_t sample_rate{44100};
  std::size_t num_frames{0};
  std::array<std::vector<std::uint32_t>, 10> codes;  // [10][num_frames]
};

/// One completed conversational turn `(text, audio_frames)` for multi-turn acoustic continuation.
struct Drama3ConvTurn {
  std::string text;
  std::vector<std::array<std::uint32_t, 11>> frames;
};

/// Zero-dependency GPT-2 / Qwen3 byte-level BPE tokenizer + Drama 3 `reference-bracket-v1` builder.
class Drama3PromptBuilder {
 public:
  [[nodiscard]] bool load(const std::string& tokenizer_json_path,
                          const std::string& voice_refs_json_path,
                          std::string* err_out = nullptr);

  /// Load a single entity voice ref JSON file (`{transcript, sample_rate, num_frames, codes}`).
  [[nodiscard]] bool load_entity_ref_file(const std::string& entity, const std::string& json_path,
                                          std::string* err_out = nullptr);

  [[nodiscard]] bool has_ref(const std::string& entity) const;
  [[nodiscard]] std::vector<std::string> entities() const;
  [[nodiscard]] std::uint32_t semantic_begin_id() const noexcept { return semantic_begin_id_; }

  /// Encode UTF-8 text (including `<|...|>` added special tokens) into token IDs.
  [[nodiscard]] std::vector<std::uint32_t> encode(std::string_view text) const;

  /// Build `[M, 11]` Drama 3 prompt frame rows matching `reference-bracket-v1` verbatim.
  /// If `prefix_len_out` is non-null, writes the largest invariant prefix length `p` such that
  /// `out_frames[0..p]` (inclusive, so both backbone row `p-1` and tower `next_f[p-1] = out_frames[p]`)
  /// are identical across all utterances for `entity`.
  [[nodiscard]] bool build_prompt(std::string_view entity, std::string_view text,
                                  std::vector<std::array<std::uint32_t, 11>>& out_frames,
                                  std::string* err_out = nullptr,
                                  std::size_t* prefix_len_out = nullptr) const;

  /// Extended prompt builder supporting multiple `[Reference K]` entries and multi-turn
  /// conversational audio continuation (`user -> assistant <|voice|> <frames>`) while keeping
  /// the entire system reference prefix cache-invariant!
  [[nodiscard]] bool build_prompt_ex(const std::vector<std::string>& ref_entities,
                                     const std::vector<Drama3ConvTurn>* history,
                                     std::string_view text,
                                     std::vector<std::array<std::uint32_t, 11>>& out_frames,
                                     std::string* err_out = nullptr,
                                     std::size_t* prefix_len_out = nullptr) const;

  /// Build plain unconditioned text-only prompt (no reference voice) for Classifier-Free Guidance.
  [[nodiscard]] bool build_unconditioned_prompt(
      std::string_view text, std::vector<std::array<std::uint32_t, 11>>& out_frames,
      std::string* err_out = nullptr) const;

 private:
  void encode_bpe_piece(std::string_view utf8_piece, std::vector<std::uint32_t>& out) const;
  void push_text_rows(std::string_view text,
                      std::vector<std::array<std::uint32_t, 11>>& rows) const;

  std::unordered_map<std::string, std::uint32_t> vocab_;
  std::unordered_map<std::string, std::uint32_t> merge_ranks_;  // key = "tokA\x01tokB"
  std::vector<std::pair<std::string, std::uint32_t>> added_tokens_;  // sorted longest-first
  std::array<std::string, 256> byte_to_utf8_;
  std::uint32_t semantic_begin_id_{248099};
  std::unordered_map<std::string, VoiceRefSpec> refs_;
};

}  // namespace glitter
