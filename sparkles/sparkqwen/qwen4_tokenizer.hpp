#pragma once

#include <array>
#include <cstddef>
#include <cstdint>
#include <string>
#include <string_view>
#include <unordered_map>
#include <utility>
#include <vector>

#include "glitter/bpe_tokenizer.hpp"

namespace glitter::sparkqwen {

/// Zero-dependency Qwen4 BPE tokenizer supporting BOTH:
///   1. Native Qwen4 `tiktoken.model` + `tokenizer_config.json` (248,044 base ranks + 276 special/reserved
///      slots = 248,320 vocab, exact `_byte_pair_merge` + `Qwen4Tokenizer.pat_str`).
///   2. Fallback HuggingFace `tokenizer.json` via Glitter's shared `BpeTokenizer`.
class Qwen4Tokenizer {
 public:
  // Canonical Qwen4 special token IDs (from tokenizer_config.json / tokenization_qwen4.py)
  static constexpr std::uint32_t kDefaultEotId = 248044;          // <|endoftext|>
  static constexpr std::uint32_t kDefaultImStartId = 248045;      // <|im_start|>
  static constexpr std::uint32_t kDefaultImEndId = 248046;        // <|im_end|>
  static constexpr std::uint32_t kDefaultVisionStartId = 248053;  // <|vision_start|>
  static constexpr std::uint32_t kDefaultVisionEndId = 248054;    // <|vision_end|>
  static constexpr std::uint32_t kDefaultImagePadId = 248056;     // <|image_pad|>
  static constexpr std::uint32_t kDefaultVideoPadId = 248057;     // <|video_pad|>
  static constexpr std::uint32_t kDefaultToolCallOpenId = 248058; // <tool_call>
  static constexpr std::uint32_t kDefaultToolCallCloseId = 248059;// </tool_call>
  static constexpr std::uint32_t kDefaultToolRespOpenId = 248066; // <tool_response>
  static constexpr std::uint32_t kDefaultToolRespCloseId = 248067;// </tool_response>
  static constexpr std::uint32_t kDefaultThinkOpenId = 248068;    // <think>
  static constexpr std::uint32_t kDefaultThinkCloseId = 248069;   // </think>

  /// Load either a `tiktoken.model` file (with optional companion `tokenizer_config.json`)
  /// or a HuggingFace `tokenizer.json`.
  [[nodiscard]] bool load(const std::string& tokenizer_path,
                          const std::string& tokenizer_config_path = {},
                          std::string* err_out = nullptr);

  /// Encode `text`. When `allow_special == true`, recognized special tokens match directly;
  /// when `allow_special == false`, all text is encoded strictly as ordinary bytes (anti-injection).
  [[nodiscard]] std::vector<std::uint32_t> encode(std::string_view text,
                                                  bool allow_special = true) const;

  [[nodiscard]] std::string decode(const std::vector<std::uint32_t>& ids,
                                   bool skip_special = true) const;
  [[nodiscard]] std::string decode_token(std::uint32_t id, bool skip_special = false) const;

  [[nodiscard]] bool id_for_token(std::string_view tok, std::uint32_t& out_id) const;
  [[nodiscard]] bool is_special_id(std::uint32_t id) const noexcept;
  [[nodiscard]] std::size_t vocab_size() const noexcept;
  [[nodiscard]] bool is_tiktoken() const noexcept { return use_tiktoken_; }

  // Cached canonical Qwen4 control IDs
  [[nodiscard]] std::uint32_t eot_id() const noexcept { return eot_id_; }
  [[nodiscard]] std::uint32_t im_start_id() const noexcept { return im_start_id_; }
  [[nodiscard]] std::uint32_t im_end_id() const noexcept { return im_end_id_; }
  [[nodiscard]] std::uint32_t think_open_id() const noexcept { return think_open_id_; }
  [[nodiscard]] std::uint32_t think_close_id() const noexcept { return think_close_id_; }
  [[nodiscard]] std::uint32_t tool_call_open_id() const noexcept { return tool_call_open_id_; }
  [[nodiscard]] std::uint32_t tool_call_close_id() const noexcept { return tool_call_close_id_; }
  [[nodiscard]] std::uint32_t vision_start_id() const noexcept { return vision_start_id_; }
  [[nodiscard]] std::uint32_t vision_end_id() const noexcept { return vision_end_id_; }
  [[nodiscard]] std::uint32_t image_pad_id() const noexcept { return image_pad_id_; }

 private:
  [[nodiscard]] bool load_tiktoken(const std::string& model_path,
                                   const std::string& config_path,
                                   std::string* err_out);
  void refresh_control_ids() noexcept;
  void pretokenize_qwen(std::string_view text, std::vector<std::uint32_t>& out) const;
  void encode_tiktoken_piece(std::string_view piece, std::vector<std::uint32_t>& out) const;

  bool use_tiktoken_{false};
  BpeTokenizer hf_bpe_{};
  std::uint64_t cache_gen_{0};

  std::unordered_map<std::string, std::uint32_t> bytes_to_rank_;
  std::vector<std::string> id_to_bytes_;
  std::vector<std::uint8_t> is_special_id_;
  std::unordered_map<std::string, std::uint32_t> special_map_;
  std::vector<std::pair<std::string, std::uint32_t>> special_sorted_;  // longest-first
  std::array<std::uint32_t, 256> single_byte_id_{};

  std::uint32_t eot_id_{kDefaultEotId};
  std::uint32_t im_start_id_{kDefaultImStartId};
  std::uint32_t im_end_id_{kDefaultImEndId};
  std::uint32_t think_open_id_{kDefaultThinkOpenId};
  std::uint32_t think_close_id_{kDefaultThinkCloseId};
  std::uint32_t tool_call_open_id_{kDefaultToolCallOpenId};
  std::uint32_t tool_call_close_id_{kDefaultToolCallCloseId};
  std::uint32_t vision_start_id_{kDefaultVisionStartId};
  std::uint32_t vision_end_id_{kDefaultVisionEndId};
  std::uint32_t image_pad_id_{kDefaultImagePadId};
};

}  // namespace glitter::sparkqwen
