// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 Enntity Labs
#pragma once

#include <array>
#include <cstddef>
#include <cstdint>
#include <string>
#include <string_view>
#include <unordered_map>
#include <utility>
#include <vector>

namespace glitter {

/// Zero-dependency HuggingFace `tokenizer.json` byte-level BPE tokenizer.
/// Supports both Qwen3.5 (`\p{N}` single-digit) and o200k (`\p{N}{1,3}`,
/// case-split) pre-tokenizers, plus both string (`"a b"`) and pair (`["a","b"]`) merges.
class BpeTokenizer {
 public:
  enum class PreTokenizerMode : std::uint8_t {
    Qwen = 0,
    O200k = 1,
  };

  struct TokenSpan {
    std::uint32_t id{0};
    std::size_t byte_start{0};
    std::size_t byte_end{0};
  };

  [[nodiscard]] bool load(const std::string& tokenizer_json_path, std::string* err_out = nullptr);

  [[nodiscard]] std::vector<std::uint32_t> encode(std::string_view text,
                                                  bool parse_special = true) const;
  [[nodiscard]] std::vector<TokenSpan> encode_with_offsets(std::string_view text,
                                                           bool parse_special = true) const;

  [[nodiscard]] std::string decode(const std::vector<std::uint32_t>& ids,
                                   bool skip_special = true) const;
  [[nodiscard]] std::string decode_token(std::uint32_t id, bool skip_special = false) const;

  [[nodiscard]] bool id_for_token(std::string_view tok, std::uint32_t& out_id) const;
  [[nodiscard]] bool is_special_id(std::uint32_t id) const noexcept {
    return id < is_special_id_.size() && is_special_id_[id] != 0;
  }
  [[nodiscard]] const std::vector<std::string>& special_tokens() const noexcept {
    return special_tokens_;
  }
  [[nodiscard]] std::size_t vocab_size() const noexcept { return id_to_token_.size(); }
  [[nodiscard]] PreTokenizerMode mode() const noexcept { return mode_; }

 private:
  struct MergeEntry {
    std::uint32_t rank;
    std::uint32_t merged_id;
  };

  void pretokenize_qwen(std::string_view text, std::size_t base_off,
                        std::vector<TokenSpan>& out) const;
  void pretokenize_o200k(std::string_view text, std::size_t base_off,
                         std::vector<TokenSpan>& out) const;
  void encode_bpe_piece(std::string_view utf8_piece, std::size_t base_off,
                        std::vector<TokenSpan>& out) const;

  PreTokenizerMode mode_{PreTokenizerMode::Qwen};
  std::uint64_t cache_gen_{0};
  std::unordered_map<std::string, std::uint32_t> vocab_;
  std::vector<std::string> id_to_token_;
  std::vector<std::uint8_t> is_special_id_;
  std::vector<std::string> special_tokens_;
  std::unordered_map<std::uint64_t, MergeEntry> merge_pair_ranks_;
  std::array<std::uint32_t, 256> byte_to_id_{};
  std::vector<std::pair<std::string, std::uint32_t>> added_tokens_;  // sorted longest-first
  std::array<std::string, 256> byte_to_utf8_;
  std::unordered_map<std::string, std::uint8_t> utf8_to_byte_;
};

}  // namespace glitter
