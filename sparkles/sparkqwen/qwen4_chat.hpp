#pragma once

#include <cstddef>
#include <cstdint>
#include <functional>
#include <map>
#include <optional>
#include <string>
#include <string_view>
#include <unordered_map>
#include <utility>
#include <vector>

#include "glitter/sparkle.hpp"
#include "glitter/tool_choice_plan.hpp"
#include "qwen4_tokenizer.hpp"

namespace glitter::sparkqwen {

struct ToolCall {
  std::string id;
  std::string name;
  std::string arguments_json;
};

struct ContentPart {
  bool is_image{false};
  std::string text;
  std::string image_url;
};

struct ChatMessage {
  std::string role;  // "system" | "developer" | "user" | "assistant" | "tool"
  std::string content;
  std::string reasoning_content;
  std::string name;
  std::string tool_call_id;
  std::vector<ToolCall> tool_calls;
  std::vector<ContentPart> parts;
};

struct EncodeSegment {
  std::string text;
  bool allow_special{false};
};

/// Normalize effort strings (`off`/`none`, `minimal`/`low`, `medium`/`high`, `xhigh`/`max`).
[[nodiscard]] std::string normalize_qwen4_effort(std::string_view effort,
                                                 std::string_view fallback = "low");

/// Render OpenAI messages + optional tool JSON strings into exact Qwen4 `EncodeSegment`s
/// matching `encoding_qwen4.py::Qwen4ChatEncoder.encode()`. Without a generation prompt the last
/// message stays open: more of it is still to come.
///
/// Also records up to two segment-boundary indices in `ckpt_seg_indices` (if non-null):
///   - `[0]` = end of system + tools prefix (Slot 0)
///   - `[1]` = end of stable conversation history before volatile continuity/user tail (Slot 1)
[[nodiscard]] std::vector<EncodeSegment> build_qwen4_chat_segments(
    const std::vector<ChatMessage>& messages,
    const std::vector<std::string>& tool_schema_jsons,
    std::string_view reasoning_effort,
    bool add_generation_prompt = true,
    const std::vector<std::uint32_t>* image_token_counts = nullptr,
    std::vector<std::size_t>* ckpt_seg_indices = nullptr);

/// Tokenize `segments` honoring each segment's `allow_special` flag and map `ckpt_seg_indices`
/// into exact token offsets `ckpt_tok_lens`.
[[nodiscard]] std::vector<std::uint32_t> tokenize_qwen4_segments(
    const Qwen4Tokenizer& tok, const std::vector<EncodeSegment>& segments,
    const std::vector<std::size_t>* ckpt_seg_indices = nullptr,
    std::vector<std::uint32_t>* ckpt_tok_lens = nullptr);

/// Parse Qwen4 assistant output (excluding `<|im_end|>`) into `thinking_out`, `content_out`,
/// and OpenAI-formatted `tool_calls_out`.
/// `prefilled_think_open`: true when the generation prompt ended with `<think>` (so generated
/// tokens begin inside thinking until `</think>`).
void parse_qwen4_turn(std::string_view raw, bool prefilled_think_open,
                      std::string& thinking_out, std::string& content_out,
                      std::vector<ToolCall>& tool_calls_out);

/// Decode-side `tool_choice` state machine for Qwen4 XML tool calling (100% KV-cache invariant).
/// Enforces `none`, `required`, and `named` (`<tool_call>\n<function=NAME>\n`) without changing
/// prompt prefixes!
class Qwen4ToolChoiceState {
 public:
  Qwen4ToolChoiceState(inkling::ToolChoiceMode mode, std::string_view forced_tool_name,
                       const Qwen4Tokenizer& tok, bool start_in_thinking, bool skip_thinking,
                       bool tool_first = false, std::string_view opens_with = {},
                       const std::map<std::string, std::string, std::less<>>& first_arguments = {});

  [[nodiscard]] inkling::ToolChoiceMode mode() const noexcept { return mode_; }
  [[nodiscard]] bool saw_tool_invoke() const noexcept { return saw_tool_invoke_; }

  void on_thinking_closed() noexcept;
  [[nodiscard]] bool next_forced_token(std::uint32_t& out_id) noexcept;
  /// Follows a call as it is written, forced or not, to begin its first argument.
  void picked(std::uint32_t id);
  void filter_candidates(std::vector<std::pair<float, std::uint32_t>>& topk,
                         bool in_thinking) const;
  [[nodiscard]] std::uint32_t step_suppress_token(bool in_thinking) const noexcept;
  [[nodiscard]] std::uint32_t intercept_sampled_token(std::uint32_t sampled_id,
                                                      bool in_thinking_before) noexcept;

 private:
  enum class State { Init, InThinking, PendingForce, Forcing, Done };

  std::uint32_t start_forcing() noexcept;

  inkling::ToolChoiceMode mode_{inkling::ToolChoiceMode::Auto};
  std::uint32_t think_close_id_{Qwen4Tokenizer::kDefaultThinkCloseId};
  std::uint32_t tool_open_id_{Qwen4Tokenizer::kDefaultToolCallOpenId};
  std::uint32_t im_end_id_{Qwen4Tokenizer::kDefaultImEndId};
  std::uint32_t eot_id_{Qwen4Tokenizer::kDefaultEotId};
  bool saw_tool_invoke_{false};
  State state_{State::Init};
  std::vector<std::uint32_t> force_seq_;
  std::size_t force_pos_{0};
  const Qwen4Tokenizer* tok_;
  std::map<std::string, std::string, std::less<>> first_arguments_;  // by tool: the one that has to be written first
  std::optional<std::string> calling_;  // a call up to the name of its tool
  std::optional<std::uint32_t> opening_;  // in place of whatever else the first word would have been
};

/// Real-time token-by-token OpenAI SSE streamer for Qwen4 (`<think>...</think>`, visible content,
/// and XML `<tool_call><function=...>...</function></tool_call>` -> OpenAI `tool_calls` JSON deltas).
class Qwen4SseStreamer {
 public:
  Qwen4SseStreamer(StreamSink sink, std::string model_id, bool start_in_thinking);

  bool on_token(std::uint32_t tok_id, std::string_view piece, const Qwen4Tokenizer& tok);
  bool emit_finish(std::string_view finish_reason, std::uint32_t prompt_tokens,
                   std::uint32_t completion_tokens, std::uint32_t cached_tokens,
                   std::string_view timing_json = {});
  bool emit_interrupted();
  [[nodiscard]] bool sent_role() const noexcept { return sent_role_; }

 private:
  enum class ToolStreamState : std::uint8_t {
    None = 0,
    WaitFn,
    WaitParam,
    ParamDecide,
    ParamStreamStr,
    ParamBufferVal,
    AfterFn
  };

  bool emit_sse(const std::string& data_json);
  bool emit_delta(const char* field, std::string_view text);
  bool emit_buffered_text(const char* field, std::string_view piece);
  bool flush_utf8_carry(const char* field);
  bool emit_tool_header(std::string_view fn_name);
  bool emit_tool_args(std::string_view frag);
  bool feed_tool_xml(std::string_view piece);
  bool finish_tool_call();
  static std::size_t utf8_safe_prefix_len(std::string_view s) noexcept;
  static bool is_forced_string_param(std::string_view fn_name, std::string_view key) noexcept;

  StreamSink sink_;
  std::string model_id_;
  bool sent_role_{false};
  bool in_thinking_{false};
  bool saying_{false};
  bool in_tool_call_{false};
  int tool_idx_{-1};
  ToolStreamState tool_state_{ToolStreamState::None};
  bool tool_header_emitted_{false};
  bool tool_closed_obj_{false};
  bool tool_first_param_{true};
  bool tool_skip_leading_nl_{false};
  std::string tool_fn_name_;
  std::string tool_param_key_;
  std::string tool_xml_buf_;
  std::string tool_param_buf_;
  std::string utf8_carry_;
};

}  // namespace glitter::sparkqwen
