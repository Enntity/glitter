#pragma once

#include <algorithm>
#include <cctype>
#include <cmath>
#include <cstdint>
#include <string>
#include <string_view>
#include <unordered_map>
#include <utility>
#include <vector>

namespace glitter::inkling {

struct ReplyOpener {
  std::string norm_word;  // lowercased (ASCII) first UTF-8 word; empty if JSON/non-prose
  std::string raw_word;   // original casing first word (for tokenizer variant encoding)
  bool punctuated{false}; // true when immediately followed by clause-break punct + more text
};

namespace detail {

inline bool is_ascii_space(unsigned char c) noexcept {
  return c == ' ' || c == '\t' || c == '\n' || c == '\r';
}

inline bool is_ascii_opener_punct(unsigned char c) noexcept {
  return c == '?' || c == ',' || c == '!' || c == ':' || c == ';' || c == '-';
}

inline bool is_ascii_word_break(unsigned char c) noexcept {
  return is_ascii_space(c) || is_ascii_opener_punct(c) || c == '.' || c == '"' || c == '\'' ||
         c == '(' || c == ')' || c == '[' || c == ']' || c == '{' || c == '}' || c == '/' ||
         c == '\\';
}

/// Returns byte length (>0) if `s[pos..]` starts with a UTF-8 clause-break punctuation mark
/// (em-dash, en-dash, ellipsis, Arabic/CJK comma/question/exclamation, smart quotes, ASCII punct).
inline std::size_t utf8_clause_punct_len(std::string_view s, std::size_t pos) noexcept {
  if (pos >= s.size()) return 0;
  const unsigned char c0 = static_cast<unsigned char>(s[pos]);
  if (is_ascii_opener_punct(c0)) return 1;
  if (c0 == '.') {
    // Ellipsis `...` counts as clause-break lead-in punctuation; single `.` does not.
    if (pos + 2 < s.size() && s[pos + 1] == '.' && s[pos + 2] == '.') return 3;
    return 0;
  }
  // 2-byte UTF-8: Arabic comma `،` (D8 8C), Arabic question `؟` (D8 9F)
  if (pos + 1 < s.size() && c0 == 0xD8) {
    const unsigned char c1 = static_cast<unsigned char>(s[pos + 1]);
    if (c1 == 0x8C || c1 == 0x9F) return 2;
  }
  // 3-byte UTF-8 punctuation
  if (pos + 2 < s.size()) {
    const unsigned char c1 = static_cast<unsigned char>(s[pos + 1]);
    const unsigned char c2 = static_cast<unsigned char>(s[pos + 2]);
    // En-dash `–` (E2 80 93), Em-dash `—` (E2 80 94), Ellipsis `…` (E2 80 A6)
    if (c0 == 0xE2 && c1 == 0x80 && (c2 == 0x93 || c2 == 0x94 || c2 == 0xA6)) return 3;
    // CJK ideographic comma `、` (E3 80 81)
    if (c0 == 0xE3 && c1 == 0x80 && c2 == 0x81) return 3;
    // Fullwidth `,` (EF BC 8C), `!` (EF BC 81), `:` (EF BC 9A), `;` (EF BC 9B), `?` (EF BC 9F)
    if (c0 == 0xEF && c1 == 0xBC &&
        (c2 == 0x81 || c2 == 0x8C || c2 == 0x9A || c2 == 0x9B || c2 == 0x9F)) {
      return 3;
    }
  }
  return 0;
}

inline std::size_t utf8_nonword_punct_len(std::string_view s, std::size_t pos) noexcept {
  if (pos >= s.size()) return 0;
  const std::size_t cp = utf8_clause_punct_len(s, pos);
  if (cp > 0) return cp;
  const unsigned char c0 = static_cast<unsigned char>(s[pos]);
  if (is_ascii_word_break(c0)) return 1;
  // CJK fullstop `。` (E3 80 82) or curly quotes (E2 80 98..9D)
  if (pos + 2 < s.size()) {
    const unsigned char c1 = static_cast<unsigned char>(s[pos + 1]);
    const unsigned char c2 = static_cast<unsigned char>(s[pos + 2]);
    if (c0 == 0xE3 && c1 == 0x80 && c2 == 0x82) return 3;
    if (c0 == 0xE2 && c1 == 0x80 && c2 >= 0x98 && c2 <= 0x9D) return 3;
  }
  return 0;
}

inline std::string ascii_lower(std::string_view s) {
  std::string out;
  out.reserve(s.size());
  for (unsigned char c : s) {
    out.push_back(static_cast<char>((c >= 'A' && c <= 'Z') ? (c - 'A' + 'a') : c));
  }
  return out;
}

inline std::size_t skip_leading_delivery_tags(std::string_view s) noexcept {
  std::size_t i = 0;
  while (i < s.size()) {
    while (i < s.size() && is_ascii_space(static_cast<unsigned char>(s[i]))) ++i;
    if (i >= s.size()) break;
    if (s[i] == '[') {
      const std::size_t close = s.find(']', i + 1);
      if (close == std::string_view::npos || close - i - 1 > 40) break;
      const std::string_view inside = s.substr(i + 1, close - i - 1);
      // Do not treat JSON arrays like `[{"a":1}]` as vocal delivery tags.
      if (inside.find('{') != std::string_view::npos || inside.find('"') != std::string_view::npos ||
          inside.find(':') != std::string_view::npos) {
        break;
      }
      i = close + 1;
      continue;
    }
    if (s[i] == '<') {
      const std::size_t close = s.find('>', i + 1);
      if (close == std::string_view::npos || close - i - 1 > 16) break;
      bool valid_tag = (close > i + 1);
      for (std::size_t k = i + 1; k < close; ++k) {
        const unsigned char c = static_cast<unsigned char>(s[k]);
        if (!(std::isalpha(c) || (k == i + 1 && c == '/'))) {
          valid_tag = false;
          break;
        }
      }
      if (!valid_tag) break;
      i = close + 1;
      continue;
    }
    break;
  }
  return i;
}

}  // namespace detail

/// Extract the language-agnostic opening word and whether it was a punctuated
/// clause-break lead-in (e.g. "Honestly? ...", "Mira, ...", "Franchement — ...",
/// "えっと、..."). Skips structured JSON replies (`{...}` / `[...]`).
inline ReplyOpener extract_reply_opener(std::string_view text) {
  ReplyOpener out{};
  std::size_t i = detail::skip_leading_delivery_tags(text);
  if (i >= text.size()) return out;
  if (text[i] == '{' || text[i] == '[') return out;
  // Skip opening quotation mark if any
  while (i < text.size() && (text[i] == '"' || text[i] == '\'')) ++i;
  if (i >= text.size()) return out;

  const std::size_t start = i;
  while (i < text.size()) {
    const std::size_t brk = detail::utf8_nonword_punct_len(text, i);
    if (brk > 0) break;
    ++i;
  }
  if (i == start) return out;
  out.raw_word.assign(text.substr(start, i - start));
  out.norm_word = detail::ascii_lower(out.raw_word);

  // Check if immediately followed by clause-break punctuation + subsequent text.
  std::size_t p = i;
  while (p < text.size() && detail::is_ascii_space(static_cast<unsigned char>(text[p]))) ++p;
  const std::size_t plen = detail::utf8_clause_punct_len(text, p);
  if (plen > 0) {
    std::size_t after = p + plen;
    while (after < text.size() && detail::is_ascii_space(static_cast<unsigned char>(text[after]))) {
      ++after;
    }
    if (after < text.size()) {
      out.punctuated = true;
    }
  }
  return out;
}

struct OpenerPenaltyTable {
  std::unordered_map<std::string, float> word_penalties;       // norm_word -> additive subtraction (>0)
  std::unordered_map<std::uint32_t, float> first_tok_penalties;  // first BPE tok_id -> subtraction (>0)

  bool empty() const noexcept { return word_penalties.empty() && first_tok_penalties.empty(); }
};

/// Build a language-agnostic opener penalty table from the last `max_window` assistant replies.
/// - Any punctuated lead-in (`punct_count >= 1`, e.g. "Honestly?", "Actually,", "Mira,", "えっと、")
///   receives `scale * (1 + 0.6 * (total_count - 1))` so it does not repeat consecutively.
/// - Plain subject openings (`punct_count == 0`, e.g. "I think...", "It needs...") are allowed to
///   occur up to once without penalty and receive a gentle `0.55 * scale * (plain_count - 1)` when
///   repeated `>= 2` times so normal pronouns flow naturally while robotic loops still break.
template <typename EncodeFn, typename DecodeFn>
OpenerPenaltyTable build_opener_penalties(const std::vector<std::string>& recent_replies,
                                          float scale, EncodeFn&& encode_fn, DecodeFn&& decode_fn,
                                          std::size_t max_window = 8) {
  OpenerPenaltyTable tbl;
  if (scale <= 0.0f || recent_replies.empty()) return tbl;

  const std::size_t begin =
      (recent_replies.size() > max_window) ? (recent_replies.size() - max_window) : 0;
  struct Counts {
    int punct{0};
    int plain{0};
    std::vector<std::string> raw_variants;
  };
  std::unordered_map<std::string, Counts> stats;
  for (std::size_t i = begin; i < recent_replies.size(); ++i) {
    const ReplyOpener op = extract_reply_opener(recent_replies[i]);
    if (op.norm_word.empty()) continue;
    auto& st = stats[op.norm_word];
    if (op.punctuated) ++st.punct;
    else ++st.plain;
    if (std::find(st.raw_variants.begin(), st.raw_variants.end(), op.raw_word) ==
        st.raw_variants.end()) {
      st.raw_variants.push_back(op.raw_word);
    }
  }

  auto add_tok_pen = [&](const std::string& variant, float pen) {
    const auto ids = encode_fn(variant);
    if (ids.empty()) return;
    // Guard: never bind an opener penalty to a bare whitespace/punctuation token!
    const std::string first_piece = decode_fn(ids[0]);
    if (extract_reply_opener(first_piece).norm_word.empty()) return;
    auto& cur = tbl.first_tok_penalties[ids[0]];
    if (pen > cur) cur = pen;
  };

  for (const auto& [norm, st] : stats) {
    const int total = st.punct + st.plain;
    float pen = 0.0f;
    if (st.punct >= 1) {
      pen = scale * (1.0f + 0.6f * static_cast<float>(total - 1));
    } else if (st.plain >= 2) {
      pen = 0.55f * scale * static_cast<float>(st.plain - 1);
    }
    if (pen <= 0.0f) continue;
    tbl.word_penalties[norm] = pen;

    // Register exact first BPE token IDs for lowercase, original, and capitalized variants
    // (handles multi-token words like "Franch"+"ement" BEFORE committing to the broken prefix!).
    std::string cap = norm;
    if (!cap.empty() && cap[0] >= 'a' && cap[0] <= 'z') {
      cap[0] = static_cast<char>(cap[0] - 'a' + 'A');
    }
    add_tok_pen(norm, pen);
    add_tok_pen(cap, pen);
    add_tok_pen(" " + norm, pen);
    add_tok_pen(" " + cap, pen);
    for (const auto& rv : st.raw_variants) {
      if (rv != norm && rv != cap) {
        add_tok_pen(rv, pen);
        add_tok_pen(" " + rv, pen);
      }
    }
  }
  return tbl;
}

/// Lightweight streaming state machine tracking when the next decoded token is at
/// position 0 of a visible reply (`<|content_text|>` or `"text":"` inside a tool call).
class DecodeOpenerState {
 public:
  bool in_opener_window() const noexcept {
    return state_ == State::AtReplyOpen || state_ == State::AwaitTextQuote;
  }

  bool awaiting_quote() const noexcept { return state_ == State::AwaitTextQuote; }

  void observe_piece(std::string_view piece) {
    if (piece.empty()) return;
    if (piece == "<|content_thinking|>" || piece == "<|end_message|>" ||
        piece == "<|message_model|>" || piece == "<|content_model_end_sampling|>" ||
        piece == "<|endoftext|>") {
      state_ = State::Outside;
      json_tail_.clear();
      open_buf_.clear();
      return;
    }
    if (piece == "<|content_text|>") {
      state_ = State::AtReplyOpen;
      json_tail_.clear();
      open_buf_.clear();
      return;
    }
    if (piece == "<|content_invoke_tool_json|>") {
      state_ = State::InToolJson;
      json_tail_.clear();
      open_buf_.clear();
      return;
    }

    if (state_ == State::InToolJson) {
      json_tail_.append(piece);
      if (json_tail_.size() > 64) {
        json_tail_.erase(0, json_tail_.size() - 64);
      }
      // Detect `"text":` followed by optional whitespace and optional opening `"`.
      const std::size_t tpos = json_tail_.rfind("\"text\"");
      if (tpos != std::string::npos) {
        std::size_t p = tpos + 6;
        while (p < json_tail_.size() && detail::is_ascii_space(static_cast<unsigned char>(json_tail_[p]))) ++p;
        if (p < json_tail_.size() && json_tail_[p] == ':') {
          ++p;
          while (p < json_tail_.size() && detail::is_ascii_space(static_cast<unsigned char>(json_tail_[p]))) ++p;
          if (p == json_tail_.size()) {
            state_ = State::AwaitTextQuote;
            open_buf_.clear();
          } else if (json_tail_[p] == '"') {
            state_ = State::AtReplyOpen;
            open_buf_.clear();
            if (p + 1 < json_tail_.size()) {
              advance_reply_open(std::string_view(json_tail_).substr(p + 1));
            }
          }
        }
      }
      return;
    }

    if (state_ == State::AwaitTextQuote) {
      for (std::size_t i = 0; i < piece.size(); ++i) {
        const unsigned char c = static_cast<unsigned char>(piece[i]);
        if (detail::is_ascii_space(c)) continue;
        if (piece[i] == '"') {
          state_ = State::AtReplyOpen;
          open_buf_.clear();
          if (i + 1 < piece.size()) advance_reply_open(piece.substr(i + 1));
          return;
        }
        // Non-string "text" value -> leave opener window.
        state_ = State::InToolJson;
        return;
      }
      return;
    }

    if (state_ == State::AtReplyOpen) {
      advance_reply_open(piece);
    }
  }

 private:
  enum class State { Outside, InToolJson, AwaitTextQuote, AtReplyOpen, DoneOpening };

  void advance_reply_open(std::string_view piece) {
    open_buf_.append(piece);
    if (open_buf_.size() > 64) {
      state_ = State::DoneOpening;
      return;
    }
    const std::size_t after_tags = detail::skip_leading_delivery_tags(open_buf_);
    if (after_tags >= open_buf_.size()) return;  // Still only whitespace / complete delivery tags
    // Still inside an unclosed `[tag` or `<tag`? Stay in AtReplyOpen until tag closes!
    const char ch = open_buf_[after_tags];
    if (ch == '[' && open_buf_.find(']', after_tags + 1) == std::string::npos &&
        open_buf_.size() - after_tags <= 42) {
      return;
    }
    if (ch == '<' && open_buf_.find('>', after_tags + 1) == std::string::npos &&
        open_buf_.size() - after_tags <= 18) {
      return;
    }
    // We have emitted at least one real opening content token -> turn opener penalty OFF!
    state_ = State::DoneOpening;
  }

  State state_{State::Outside};
  std::string json_tail_;
  std::string open_buf_;
};

/// Apply OpenAI-standard repetition penalties, logit_bias, and scoped turn-opener
/// anti-repetition penalties directly to the top-K candidate logits (sorted descending).
template <typename DecodeTokenFn>
void apply_sampling_penalties(std::vector<std::pair<float, std::uint32_t>>& candidates,
                              const std::unordered_map<std::uint32_t, std::uint32_t>& gen_counts,
                              float presence_penalty, float frequency_penalty,
                              float repetition_penalty,
                              const std::unordered_map<std::uint32_t, float>& logit_bias,
                              const OpenerPenaltyTable& opener_penalties,
                              const DecodeOpenerState& opener_state,
                              DecodeTokenFn&& decode_token) {
  const bool has_gen_pen =
      (presence_penalty != 0.0f || frequency_penalty != 0.0f ||
       (repetition_penalty > 0.0f && std::abs(repetition_penalty - 1.0f) > 1e-4f));
  const bool has_bias = !logit_bias.empty();
  const bool has_opener = !opener_penalties.empty() && opener_state.in_opener_window();
  if (!has_gen_pen && !has_bias && !has_opener) return;

  bool modified = false;
  for (auto& [logit, tok_id] : candidates) {
    if (has_gen_pen) {
      const auto it = gen_counts.find(tok_id);
      if (it != gen_counts.end() && it->second > 0) {
        if (presence_penalty != 0.0f) {
          logit -= presence_penalty;
          modified = true;
        }
        if (frequency_penalty != 0.0f) {
          logit -= frequency_penalty * static_cast<float>(it->second);
          modified = true;
        }
        if (repetition_penalty > 0.0f && std::abs(repetition_penalty - 1.0f) > 1e-4f) {
          logit = (logit > 0.0f) ? (logit / repetition_penalty) : (logit * repetition_penalty);
          modified = true;
        }
      }
    }
    if (has_bias) {
      if (const auto bit = logit_bias.find(tok_id); bit != logit_bias.end()) {
        logit += bit->second;
        modified = true;
      }
    }
    if (has_opener) {
      float op_pen = 0.0f;
      if (!opener_state.awaiting_quote()) {
        if (const auto fit = opener_penalties.first_tok_penalties.find(tok_id);
            fit != opener_penalties.first_tok_penalties.end()) {
          op_pen = fit->second;
        }
      }
      const std::string piece = decode_token(tok_id);
      std::string_view sv(piece);
      if (opener_state.awaiting_quote()) {
        while (!sv.empty() && detail::is_ascii_space(static_cast<unsigned char>(sv.front()))) {
          sv.remove_prefix(1);
        }
        if (!sv.empty() && sv.front() == '"') {
          sv.remove_prefix(1);
        } else {
          sv = {};
        }
      }
      if (!sv.empty() && !sv.starts_with("<|")) {
        const ReplyOpener cand_op = extract_reply_opener(sv);
        if (!cand_op.norm_word.empty()) {
          if (const auto wit = opener_penalties.word_penalties.find(cand_op.norm_word);
              wit != opener_penalties.word_penalties.end()) {
            if (wit->second > op_pen) op_pen = wit->second;
          }
        }
      }
      if (op_pen > 0.0f) {
        logit -= op_pen;
        modified = true;
      }
    }
  }
  if (modified) {
    std::stable_sort(candidates.begin(), candidates.end(),
                     [](const auto& a, const auto& b) { return a.first > b.first; });
  }
}

}  // namespace glitter::inkling
