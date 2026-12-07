#pragma once

#include <algorithm>
#include <cstdint>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

namespace glitter::inkling {

enum class ToolChoiceMode {
  Auto = 0,
  None = 1,
  Required = 2,
  Named = 3,
};

struct ToolChoiceTokens {
  std::uint32_t msg_model_id{200001};
  std::uint32_t think_open_id{200008};
  std::uint32_t text_open_id{200004};
  std::uint32_t tool_json_id{200049};
  std::uint32_t end_msg_id{200010};
  std::uint32_t stop_id{200006};
  std::uint32_t eot_id{199999};
  std::uint32_t eos_id{200006};
};

namespace detail {

inline std::string escape_json_string_minimal(std::string_view s) {
  std::string out;
  out.reserve(s.size() + 8);
  for (unsigned char c : s) {
    switch (c) {
      case '"': out += "\\\""; break;
      case '\\': out += "\\\\"; break;
      case '\b': out += "\\b"; break;
      case '\f': out += "\\f"; break;
      case '\n': out += "\\n"; break;
      case '\r': out += "\\r"; break;
      case '\t': out += "\\t"; break;
      default:
        if (c < 0x20) {
          static constexpr char kHex[] = "0123456789abcdef";
          out += "\\u00";
          out.push_back(kHex[(c >> 4) & 0xF]);
          out.push_back(kHex[c & 0xF]);
        } else {
          out.push_back(static_cast<char>(c));
        }
        break;
    }
  }
  return out;
}

}  // namespace detail

/// Decode-side state machine that enforces OpenAI `tool_choice` (`none`, `required`, or named
/// function) for Inkling 2 without altering the prompt prefix (100% KV-cache invariant).
///
/// For `Named` (e.g. `MeantFor`), lets the model emit its normal `<|message_model|>` and optional
/// `<|content_thinking|>...<|end_message|>` block, then forces the canonical native invocation
/// prefix:
///   `<|message_model|><name><|content_invoke_tool_json|>{"name":"<name>","args":{`
/// so the model completes the tool arguments directly and cannot fall back to plain text.
class ToolChoiceState {
 public:
  template <class EncodeFn>
  ToolChoiceState(ToolChoiceMode mode, std::string_view forced_tool_name, ToolChoiceTokens toks,
                  bool skip_thinking, EncodeFn&& encode_plain)
      : mode_(mode), toks_(toks), skip_thinking_(skip_thinking) {
    if (mode_ == ToolChoiceMode::Named && !forced_tool_name.empty()) {
      const auto name_ids = encode_plain(forced_tool_name);
      const std::string hdr =
          "{\"name\":\"" + detail::escape_json_string_minimal(forced_tool_name) + "\",\"args\":{";
      const auto hdr_ids = encode_plain(std::string_view(hdr));

      body_seq_.reserve(name_ids.size() + 1 + hdr_ids.size());
      body_seq_.insert(body_seq_.end(), name_ids.begin(), name_ids.end());
      body_seq_.push_back(toks_.tool_json_id);
      body_seq_.insert(body_seq_.end(), hdr_ids.begin(), hdr_ids.end());

      full_seq_.reserve(1 + body_seq_.size());
      full_seq_.push_back(toks_.msg_model_id);
      full_seq_.insert(full_seq_.end(), body_seq_.begin(), body_seq_.end());
    } else if (mode_ == ToolChoiceMode::Named) {
      mode_ = ToolChoiceMode::Auto;
    }
  }

  [[nodiscard]] ToolChoiceMode mode() const noexcept { return mode_; }
  [[nodiscard]] bool is_forcing() const noexcept {
    return state_ == State::PendingFullForce || state_ == State::Forcing;
  }
  [[nodiscard]] bool saw_tool_invoke() const noexcept { return saw_tool_invoke_; }

  /// Notify that `<|end_message|>` closed the `<|content_thinking|>` block (e.g. due to
  /// `thinking_token_budget` or `skip_thinking`).
  void on_thinking_closed() noexcept {
    if (mode_ == ToolChoiceMode::Named && state_ == State::InThinking) {
      state_ = State::PendingFullForce;
    } else if (state_ == State::InThinking) {
      state_ = State::AfterThinking;
    }
  }

  /// If a forced tool-call prefix token must be emitted on this decode step, writes it to `out_id`
  /// and returns `true` (caller skips sampling for this step).
  [[nodiscard]] bool next_forced_token(std::uint32_t& out_id) noexcept {
    if (mode_ != ToolChoiceMode::Named) return false;
    if (state_ == State::PendingFullForce) {
      if (full_seq_.empty()) {
        state_ = State::Done;
        return false;
      }
      active_seq_ = &full_seq_;
      forcing_pos_ = 0;
      state_ = State::Forcing;
    }
    if (state_ == State::Forcing && active_seq_ != nullptr && forcing_pos_ < active_seq_->size()) {
      out_id = (*active_seq_)[forcing_pos_++];
      if (out_id == toks_.tool_json_id) saw_tool_invoke_ = true;
      if (forcing_pos_ >= active_seq_->size()) {
        state_ = State::Done;
        active_seq_ = nullptr;
      }
      return true;
    }
    return false;
  }

  /// Filter top-k candidates in-place (preserving descending logit order) before `sample_topk`.
  void filter_candidates(std::vector<std::pair<float, std::uint32_t>>& topk, bool in_thinking,
                         bool thinking_closed) const {
    if (topk.size() <= 1) return;

    auto erase_if_remaining = [&](auto pred) {
      std::size_t keep = 0;
      for (const auto& kv : topk) {
        if (!pred(kv.second)) ++keep;
      }
      if (keep == 0) return;  // Never empty the candidate list.
      topk.erase(std::remove_if(topk.begin(), topk.end(),
                                [&](const auto& kv) { return pred(kv.second); }),
                 topk.end());
    };

    if (mode_ == ToolChoiceMode::None) {
      erase_if_remaining([&](std::uint32_t id) { return id == toks_.tool_json_id; });
      return;
    }

    if (mode_ == ToolChoiceMode::Required && !saw_tool_invoke_ && !in_thinking) {
      const bool block_think = thinking_closed || skip_thinking_;
      erase_if_remaining([&](std::uint32_t id) {
        if (id == toks_.text_open_id || id == toks_.stop_id || id == toks_.eot_id ||
            id == toks_.eos_id) {
          return true;
        }
        if (block_think && id == toks_.think_open_id) return true;
        return false;
      });
    }
  }

  /// Choose a single GPU-level suppressed token ID for the next `decode_step_fast` call.
  [[nodiscard]] std::uint32_t step_suppress_token(bool in_thinking, bool thinking_closed,
                                                  bool suppress_rethink) const noexcept {
    if (mode_ == ToolChoiceMode::Required && !saw_tool_invoke_ && !in_thinking) {
      // Prevent `<|content_text|>` from taking the #1 slot on GPU when a tool call is required.
      return toks_.text_open_id;
    }
    if (mode_ == ToolChoiceMode::None && !in_thinking) {
      if (thinking_closed && suppress_rethink) return toks_.think_open_id;
      return toks_.tool_json_id;
    }
    if (thinking_closed && suppress_rethink) return toks_.think_open_id;
    return 0xFFFFFFFFu;
  }

  /// Observe (and for `Named`, intercept when the model tries to skip into plain text or another
  /// tool) a freshly sampled token. Returns the actual token ID to emit on this step.
  [[nodiscard]] std::uint32_t intercept_sampled_token(std::uint32_t sampled_id,
                                                      bool in_thinking_before) noexcept {
    if (sampled_id == toks_.tool_json_id) saw_tool_invoke_ = true;

    if (mode_ != ToolChoiceMode::Named) {
      if (state_ == State::Init && sampled_id == toks_.msg_model_id) {
        state_ = State::AfterInitialModel;
      } else if (sampled_id == toks_.think_open_id) {
        state_ = State::InThinking;
      } else if (in_thinking_before && sampled_id == toks_.end_msg_id) {
        state_ = State::AfterThinking;
      }
      return sampled_id;
    }

    switch (state_) {
      case State::Init:
        if (sampled_id == toks_.msg_model_id) {
          state_ = State::AfterInitialModel;
          return sampled_id;
        }
        if (sampled_id == toks_.think_open_id && !skip_thinking_) {
          state_ = State::InThinking;
          return sampled_id;
        }
        return start_forcing(full_seq_);

      case State::AfterInitialModel:
        if (sampled_id == toks_.think_open_id && !skip_thinking_) {
          state_ = State::InThinking;
          return sampled_id;
        }
        return start_forcing(body_seq_);

      case State::InThinking:
        if (sampled_id == toks_.end_msg_id) {
          state_ = State::PendingFullForce;
          return sampled_id;
        }
        if (sampled_id == toks_.stop_id || sampled_id == toks_.eot_id ||
            sampled_id == toks_.eos_id) {
          // Rescue premature stop inside thinking by closing thinking and forcing the tool call next.
          state_ = State::PendingFullForce;
          return toks_.end_msg_id;
        }
        return sampled_id;

      case State::AfterThinking:
        return start_forcing(full_seq_);

      case State::PendingFullForce:
      case State::Forcing:
      case State::Done:
        return sampled_id;
    }
    return sampled_id;
  }

 private:
  enum class State {
    Init,
    AfterInitialModel,
    InThinking,
    AfterThinking,
    PendingFullForce,
    Forcing,
    Done,
  };

  std::uint32_t start_forcing(const std::vector<std::uint32_t>& seq) noexcept {
    if (seq.empty()) {
      state_ = State::Done;
      return toks_.tool_json_id;
    }
    active_seq_ = &seq;
    const std::uint32_t first = seq[0];
    if (first == toks_.tool_json_id) saw_tool_invoke_ = true;
    forcing_pos_ = 1;
    if (forcing_pos_ >= seq.size()) {
      state_ = State::Done;
      active_seq_ = nullptr;
    } else {
      state_ = State::Forcing;
    }
    return first;
  }

  ToolChoiceMode mode_{ToolChoiceMode::Auto};
  ToolChoiceTokens toks_{};
  bool skip_thinking_{false};
  bool saw_tool_invoke_{false};
  State state_{State::Init};
  std::vector<std::uint32_t> body_seq_;
  std::vector<std::uint32_t> full_seq_;
  const std::vector<std::uint32_t>* active_seq_{nullptr};
  std::size_t forcing_pos_{0};
};

}  // namespace glitter::inkling
