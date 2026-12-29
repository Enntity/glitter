#include "qwen4_chat.hpp"

#include <algorithm>
#include <cctype>
#include <sstream>

namespace glitter::sparkqwen {

namespace {

std::string trim_copy(std::string_view s) {
  while (!s.empty() && std::isspace(static_cast<unsigned char>(s.front()))) s.remove_prefix(1);
  while (!s.empty() && std::isspace(static_cast<unsigned char>(s.back()))) s.remove_suffix(1);
  return std::string(s);
}

std::string normalize_crlf(std::string_view s) {
  std::string out;
  out.reserve(s.size());
  for (std::size_t i = 0; i < s.size(); ++i) {
    if (s[i] == '\r' && i + 1 < s.size() && s[i + 1] == '\n') continue;
    out.push_back(s[i]);
  }
  return out;
}

// Parse flat JSON object `{"k": v, ...}` into ordered (key, raw_text_value) pairs for rendering
// historical assistant tool_calls into Qwen4 XML `<parameter=k>\nv\n</parameter>`.
std::vector<std::pair<std::string, std::string>> parse_flat_json_args(std::string_view json_args) {
  std::vector<std::pair<std::string, std::string>> out;
  std::unordered_map<std::string, std::string> flat;
  // Walk in-order so argument order is preserved deterministically.
  std::size_t p = 0;
  auto skip_ws = [&]() {
    while (p < json_args.size() && std::isspace(static_cast<unsigned char>(json_args[p]))) ++p;
  };
  auto parse_str = [&](std::string& s) -> bool {
    skip_ws();
    if (p >= json_args.size() || json_args[p] != '"') return false;
    ++p;
    s.clear();
    while (p < json_args.size()) {
      char c = json_args[p++];
      if (c == '"') return true;
      if (c == '\\' && p < json_args.size()) {
        char e = json_args[p++];
        switch (e) {
          case '"': s.push_back('"'); break;
          case '\\': s.push_back('\\'); break;
          case '/': s.push_back('/'); break;
          case 'b': s.push_back('\b'); break;
          case 'f': s.push_back('\f'); break;
          case 'n': s.push_back('\n'); break;
          case 'r': s.push_back('\r'); break;
          case 't': s.push_back('\t'); break;
          default: s.push_back(e); break;
        }
      } else {
        s.push_back(c);
      }
    }
    return false;
  };

  skip_ws();
  if (p >= json_args.size() || json_args[p] != '{') return out;
  ++p;
  while (p < json_args.size()) {
    skip_ws();
    if (p >= json_args.size() || json_args[p] == '}') break;
    std::string k;
    if (!parse_str(k)) break;
    skip_ws();
    if (p >= json_args.size() || json_args[p] != ':') break;
    ++p;
    skip_ws();
    if (p < json_args.size() && json_args[p] == '"') {
      std::string v;
      if (!parse_str(v)) break;
      out.emplace_back(std::move(k), std::move(v));
    } else {
      const std::size_t start = p;
      int depth = 0;
      bool in_str = false;
      while (p < json_args.size()) {
        char c = json_args[p];
        if (in_str) {
          if (c == '\\' && p + 1 < json_args.size()) {
            p += 2;
            continue;
          }
          if (c == '"') in_str = false;
          ++p;
        } else {
          if (c == '"') {
            in_str = true;
            ++p;
          } else if (c == '{' || c == '[') {
            ++depth;
            ++p;
          } else if (c == '}' || c == ']') {
            if (depth == 0) break;
            --depth;
            ++p;
          } else if (c == ',' && depth == 0) {
            break;
          } else {
            ++p;
          }
        }
      }
      out.emplace_back(std::move(k), trim_copy(json_args.substr(start, p - start)));
    }
    skip_ws();
    if (p < json_args.size() && json_args[p] == ',') ++p;
  }
  return out;
}

bool is_forced_string_tool_param(std::string_view fn_name, std::string_view key) noexcept {
  if (key == "text" || key == "say" || key == "message" || key == "query" || key == "content" ||
      key == "path" || key == "mood" || key == "gesture" || key == "voiceTone") {
    return true;
  }
  if (fn_name == "Say" && key == "to") return true;
  return false;
}

bool normalize_json_literal_or_container(std::string_view s, std::string& out) {
  if (s.empty()) return false;
  if (s == "true" || s == "True" || s == "TRUE") {
    out = "true";
    return true;
  }
  if (s == "false" || s == "False" || s == "FALSE") {
    out = "false";
    return true;
  }
  if (s == "null" || s == "None" || s == "NULL") {
    out = "null";
    return true;
  }
  if (s.front() == '{' && s.back() == '}') {
    out.assign(s.data(), s.size());
    return true;
  }
  if (s.front() == '[' && s.back() == ']') {
    out.assign(s.data(), s.size());
    return true;
  }
  // Strict JSON number check
  std::size_t i = 0;
  if (s[i] == '-') ++i;
  if (i >= s.size() || !std::isdigit(static_cast<unsigned char>(s[i]))) return false;
  if (s[i] == '0') {
    ++i;
  } else {
    while (i < s.size() && std::isdigit(static_cast<unsigned char>(s[i]))) ++i;
  }
  if (i < s.size() && s[i] == '.') {
    ++i;
    if (i >= s.size() || !std::isdigit(static_cast<unsigned char>(s[i]))) return false;
    while (i < s.size() && std::isdigit(static_cast<unsigned char>(s[i]))) ++i;
  }
  if (i < s.size() && (s[i] == 'e' || s[i] == 'E')) {
    ++i;
    if (i < s.size() && (s[i] == '+' || s[i] == '-')) ++i;
    if (i >= s.size() || !std::isdigit(static_cast<unsigned char>(s[i]))) return false;
    while (i < s.size() && std::isdigit(static_cast<unsigned char>(s[i]))) ++i;
  }
  if (i != s.size()) return false;
  out.assign(s.data(), s.size());
  return true;
}

// Parse `<function=NAME>\n(<parameter=KEY>\nVAL\n</parameter>\n)*</function>` into (name, args_json).
bool parse_xml_function_body(std::string_view body_raw, std::string& name_out,
                             std::string& args_json_out) {
  const std::string norm = normalize_crlf(body_raw);
  std::string_view sv(norm);
  const std::size_t fn_pos = sv.find("<function=");
  if (fn_pos == std::string_view::npos) return false;
  const std::size_t fn_gt = sv.find('>', fn_pos + 10);
  if (fn_gt == std::string_view::npos) return false;
  name_out = trim_copy(sv.substr(fn_pos + 10, fn_gt - (fn_pos + 10)));
  if (name_out.empty()) return false;

  const std::size_t fn_end = sv.find("</function>", fn_gt + 1);
  const std::string_view inner = (fn_end == std::string_view::npos)
                                     ? sv.substr(fn_gt + 1)
                                     : sv.substr(fn_gt + 1, fn_end - (fn_gt + 1));

  std::ostringstream args;
  args << "{";
  bool first = true;
  std::size_t cur = 0;
  while (cur < inner.size()) {
    const std::size_t p_open = inner.find("<parameter=", cur);
    if (p_open == std::string_view::npos) break;
    const std::size_t p_gt = inner.find('>', p_open + 11);
    if (p_gt == std::string_view::npos) break;
    const std::string key = trim_copy(inner.substr(p_open + 11, p_gt - (p_open + 11)));
    std::size_t val_start = p_gt + 1;
    if (val_start < inner.size() && inner[val_start] == '\n') ++val_start;
    const std::size_t p_close = inner.find("</parameter>", val_start);
    if (p_close == std::string_view::npos) break;
    std::size_t val_end = p_close;
    if (val_end > val_start && inner[val_end - 1] == '\n') --val_end;
    const std::string_view val = inner.substr(val_start, val_end - val_start);

    if (!key.empty()) {
      if (!first) args << ",";
      first = false;
      args << "\"" << json::escape(key) << "\":";
      const std::string trimmed_val = trim_copy(val);
      std::string json_lit;
      if (!is_forced_string_tool_param(name_out, key) &&
          normalize_json_literal_or_container(trimmed_val, json_lit)) {
        args << json_lit;
      } else {
        args << "\"" << json::escape(val) << "\"";
      }
    }
    cur = p_close + 12;
  }
  args << "}";
  args_json_out = args.str();
  return true;
}

}  // namespace

std::string normalize_qwen4_effort(std::string_view effort, std::string_view fallback) {
  std::string s(effort.empty() ? fallback : effort);
  for (char& c : s) c = static_cast<char>(std::tolower(static_cast<unsigned char>(c)));
  if (s == "off" || s == "none" || s == "0" || s == "false") return "off";
  if (s == "low" || s == "minimal") return "low";
  if (s == "high" || s == "medium") return "high";
  if (s == "xhigh" || s == "max") return "xhigh";
  return "low";
}

std::vector<EncodeSegment> build_qwen4_chat_segments(
    const std::vector<ChatMessage>& messages,
    const std::vector<std::string>& tool_schema_jsons,
    std::string_view reasoning_effort,
    bool add_generation_prompt,
    const std::vector<std::uint32_t>* image_token_counts,
    std::vector<std::size_t>* ckpt_seg_indices) {
  if (ckpt_seg_indices) ckpt_seg_indices->clear();

  const std::string eff = normalize_qwen4_effort(reasoning_effort, "low");

  // Copy & normalize roles (`developer` -> `system`).
  std::vector<ChatMessage> msgs;
  msgs.reserve(messages.size() + 2);
  // Qwen4 places the reasoning effort instruction in a leading system turn (encoding_qwen4.py).
  {
    ChatMessage eff_msg;
    eff_msg.role = "system";
    eff_msg.content = "Reasoning effort is set to " + eff + ".";
    msgs.push_back(std::move(eff_msg));
  }
  for (auto m : messages) {
    if (m.role == "developer") m.role = "system";
    msgs.push_back(std::move(m));
  }

  auto msg_contains = [](const ChatMessage& m, const char* needle) -> bool {
    if (m.content.find(needle) != std::string::npos) return true;
    for (const auto& p : m.parts) {
      if (!p.is_image && p.text.find(needle) != std::string::npos) return true;
    }
    return false;
  };
  auto msg_has_image = [](const ChatMessage& m) -> bool {
    for (const auto& p : m.parts) {
      if (p.is_image) return true;
    }
    return false;
  };

  // Identify stable history boundary before volatile orientation/continuity/user tail (same
  // heuristic as Inkling so Presence gets >95% prefix cache hits across turns!).
  std::size_t first_non_sys = 0;
  while (first_non_sys < msgs.size() && msgs[first_non_sys].role == "system") ++first_non_sys;

  std::size_t stable_hist_idx = 0;
  {
    std::size_t k = msgs.size();
    bool seen_assistant = false;
    for (std::size_t i = first_non_sys; i < msgs.size(); ++i) {
      if (msgs[i].role == "assistant") {
        seen_assistant = true;
        continue;
      }
      if (msgs[i].role == "user" || msg_has_image(msgs[i])) {
        const bool is_live_volatile =
            msg_has_image(msgs[i]) ||
            msg_contains(msgs[i], "[CONVERSATION RESUMPTION") ||
            msg_contains(msgs[i], "[CURRENT COMMUNICATION") ||
            msg_contains(msgs[i], "[LIVE ROOM PRESENCE") ||
            msg_contains(msgs[i], "[BODY STATE UPDATE");
        const bool is_tail_continuity =
            seen_assistant &&
            (msg_contains(msgs[i], "[CURRENT CONTINUITY") ||
             msg_contains(msgs[i], "This is my present orientation."));
        if (is_live_volatile || is_tail_continuity) {
          k = i;
          break;
        }
      }
    }
    if (k == msgs.size()) {
      while (k > first_non_sys && msgs[k - 1].role == "user") --k;
    }
    if (k > first_non_sys && k < msgs.size()) {
      stable_hist_idx = k;
    } else if (msgs.size() > first_non_sys + 1) {
      stable_hist_idx = msgs.size() - 1;
    }
  }

  std::vector<EncodeSegment> segs;
  segs.reserve(msgs.size() * 6 + tool_schema_jsons.size() * 2 + 16);
  auto sp = [&](std::string s) {
    if (!s.empty()) segs.push_back(EncodeSegment{std::move(s), true});
  };
  auto dt = [&](std::string s) {
    if (!s.empty()) segs.push_back(EncodeSegment{std::move(s), false});
  };

  std::size_t img_cursor = 0;
  auto emit_content = [&](const ChatMessage& m, bool trim_outer) {
    if (!m.parts.empty()) {
      for (const auto& p : m.parts) {
        if (p.is_image) {
          const std::uint32_t n_tok =
              (image_token_counts && img_cursor < image_token_counts->size())
                  ? (*image_token_counts)[img_cursor]
                  : 1u;
          ++img_cursor;
          std::string img_scaf = "<|vision_start|>";
          img_scaf.reserve(32 + static_cast<std::size_t>(n_tok) * 13);
          for (std::uint32_t ti = 0; ti < n_tok; ++ti) img_scaf += "<|image_pad|>";
          img_scaf += "<|vision_end|>";
          sp(std::move(img_scaf));
        } else {
          dt(p.text);
        }
      }
      return;
    }
    if (!m.content.empty()) {
      dt(trim_outer ? trim_copy(m.content) : m.content);
    }
  };

  std::size_t sys_end_seg = 0;
  std::size_t hist_end_seg = 0;
  bool recorded_sys = false;

  for (std::size_t i = 0; i < msgs.size(); ++i) {
    const auto& m = msgs[i];
    if (!recorded_sys && m.role != "system") {
      sys_end_seg = segs.size();
      recorded_sys = true;
    }
    if (stable_hist_idx > 0 && i == stable_hist_idx) {
      hist_end_seg = segs.size();
    }

    if (m.role == "system") {
      sp("<|im_start|>system\n");
      const std::size_t before_c = segs.size();
      emit_content(m, false);
      if (i == 0 && !tool_schema_jsons.empty()) {
        if (segs.size() > before_c) sp("\n\n");
        sp("# Tools\n\n"
           "You may call one or more functions to assist with the user query.\n\n"
           "You are provided with function signatures within <tools></tools> XML tags:\n"
           "<tools>\n");
        for (const auto& tjson : tool_schema_jsons) {
          dt(tjson);
          sp("\n");
        }
        sp("</tools>\n\nIf you choose to call a function, use exactly this format:\n<tool_call>\n");
        dt("<function={function-name}>\n"
           "<parameter={parameter-name}>\n"
           "{parameter-value}\n"
           "</parameter>\n"
           "</function>\n");
        sp("</tool_call>");
      }
      sp("<|im_end|>\n");
    } else if (m.role == "user") {
      sp("<|im_start|>user\n");
      emit_content(m, false);
      if (add_generation_prompt || i + 1 < msgs.size()) sp("<|im_end|>\n");
    } else if (m.role == "tool") {
      sp("<|im_start|>tool\n");
      emit_content(m, false);
      sp("\n<|im_end|>\n");
    } else if (m.role == "assistant") {
      sp("<|im_start|>assistant\n");
      sp("<think>");
      const std::string tr = trim_copy(m.reasoning_content);
      if (!tr.empty()) dt(tr);
      sp("</think>");
      const bool open = !add_generation_prompt && i + 1 == msgs.size();
      emit_content(m, !open);
      if (open) break;
      for (const auto& tc : m.tool_calls) {
        const auto pairs = parse_flat_json_args(tc.arguments_json);
        std::ostringstream body;
        body << "<function=" << tc.name << ">\n";
        for (const auto& [k, v] : pairs) {
          body << "<parameter=" << k << ">\n" << v << "\n</parameter>\n";
        }
        body << "</function>\n";
        sp("<tool_call>\n");
        dt(body.str());
        sp("</tool_call>");
      }
      sp("<|im_end|>");
      sp("\n");
    }
  }

  if (!recorded_sys) sys_end_seg = segs.size();

  if (add_generation_prompt) {
    sp("<|im_start|>assistant\n");
    sp("<think>");
    if (eff == "off") {
      sp("</think>");
    }
  }

  if (ckpt_seg_indices) {
    if (sys_end_seg > 0) ckpt_seg_indices->push_back(sys_end_seg);
    if (hist_end_seg > sys_end_seg) ckpt_seg_indices->push_back(hist_end_seg);
  }
  return segs;
}

std::vector<std::uint32_t> tokenize_qwen4_segments(
    const Qwen4Tokenizer& tok, const std::vector<EncodeSegment>& segments,
    const std::vector<std::size_t>* ckpt_seg_indices,
    std::vector<std::uint32_t>* ckpt_tok_lens) {
  std::vector<std::uint32_t> ids;
  if (ckpt_tok_lens) ckpt_tok_lens->clear();

  std::size_t next_ck = 0;
  for (std::size_t i = 0; i < segments.size(); ++i) {
    if (ckpt_seg_indices && ckpt_tok_lens) {
      while (next_ck < ckpt_seg_indices->size() && (*ckpt_seg_indices)[next_ck] == i) {
        ckpt_tok_lens->push_back(static_cast<std::uint32_t>(ids.size()));
        ++next_ck;
      }
    }
    const auto piece_ids = tok.encode(segments[i].text, segments[i].allow_special);
    ids.insert(ids.end(), piece_ids.begin(), piece_ids.end());
  }
  if (ckpt_seg_indices && ckpt_tok_lens) {
    while (next_ck < ckpt_seg_indices->size() && (*ckpt_seg_indices)[next_ck] == segments.size()) {
      ckpt_tok_lens->push_back(static_cast<std::uint32_t>(ids.size()));
      ++next_ck;
    }
  }
  return ids;
}

void parse_qwen4_turn(std::string_view raw, bool prefilled_think_open,
                      std::string& thinking_out, std::string& content_out,
                      std::vector<ToolCall>& tool_calls_out) {
  thinking_out.clear();
  content_out.clear();
  tool_calls_out.clear();

  // Strip trailing `<|im_end|>` or `<|endoftext|>` if present.
  if (const std::size_t p = raw.find("<|im_end|>"); p != std::string_view::npos) {
    raw = raw.substr(0, p);
  }
  if (const std::size_t p = raw.find("<|endoftext|>"); p != std::string_view::npos) {
    raw = raw.substr(0, p);
  }

  std::size_t pos = 0;
  constexpr std::string_view kThinkO = "<think>";
  constexpr std::string_view kThinkC = "</think>";
  constexpr std::string_view kToolO = "<tool_call>";
  constexpr std::string_view kToolC = "</tool_call>";

  if (prefilled_think_open) {
    const std::size_t close = raw.find(kThinkC);
    if (close != std::string_view::npos) {
      thinking_out = trim_copy(raw.substr(0, close));
      pos = close + kThinkC.size();
    } else {
      // Model hit max_tokens before closing `</think>`: treat all text as thinking.
      thinking_out = trim_copy(raw);
      return;
    }
  } else if (raw.starts_with(kThinkO)) {
    const std::size_t close = raw.find(kThinkC, kThinkO.size());
    if (close != std::string_view::npos) {
      thinking_out = trim_copy(raw.substr(kThinkO.size(), close - kThinkO.size()));
      pos = close + kThinkC.size();
    }
  }

  std::string_view rest = raw.substr(pos);
  int call_seq = 0;
  std::size_t cur = 0;
  while (cur < rest.size()) {
    const std::size_t tc_open = rest.find(kToolO, cur);
    if (tc_open == std::string_view::npos) {
      content_out.append(rest.substr(cur));
      break;
    }
    content_out.append(rest.substr(cur, tc_open - cur));
    const std::size_t body_start = tc_open + kToolO.size();
    const std::size_t tc_close = rest.find(kToolC, body_start);
    const std::size_t body_end = (tc_close == std::string_view::npos) ? rest.size() : tc_close;
    const std::string_view xml_body = rest.substr(body_start, body_end - body_start);
    std::string fn_name, args_json;
    if (parse_xml_function_body(xml_body, fn_name, args_json)) {
      tool_calls_out.push_back(ToolCall{
          "call_" + std::to_string(++call_seq),
          std::move(fn_name),
          std::move(args_json),
      });
    }
    cur = (tc_close == std::string_view::npos) ? rest.size() : (tc_close + kToolC.size());
  }
  // Trim leading/trailing whitespace introduced around `<think>` / `<tool_call>` boundaries.
  content_out = trim_copy(content_out);
}

// ── Qwen4ToolChoiceState ─────────────────────────────────────────────────────

Qwen4ToolChoiceState::Qwen4ToolChoiceState(inkling::ToolChoiceMode mode,
                                           std::string_view forced_tool_name,
                                           const Qwen4Tokenizer& tok, bool start_in_thinking,
                                           bool skip_thinking, bool tool_first,
                                           std::string_view opens_with,
                                           const std::map<std::string, std::string, std::less<>>& first_arguments)
    : mode_(mode),
      think_close_id_(tok.think_close_id()),
      tool_open_id_(tok.tool_call_open_id()),
      im_end_id_(tok.im_end_id()),
      eot_id_(tok.eot_id()),
      tok_(&tok),
      first_arguments_(first_arguments) {
  if (mode_ == inkling::ToolChoiceMode::Named && !forced_tool_name.empty()) {
    // Force canonical Qwen4 XML tool invocation prefix: `<tool_call>\n<function=NAME>\n`
    force_seq_.push_back(tool_open_id_);
    const std::string nl_fn = "\n<function=" + std::string(forced_tool_name) + ">\n";
    const auto fn_ids = tok.encode(nl_fn, false);
    force_seq_.insert(force_seq_.end(), fn_ids.begin(), fn_ids.end());
  } else if (mode_ == inkling::ToolChoiceMode::Named) {
    mode_ = inkling::ToolChoiceMode::Auto;
  }
  if (mode_ != inkling::ToolChoiceMode::Named && !opens_with.empty()) {
    opening_ = tok.encode(std::string(opens_with), false).front();
  }

  // For a low-latency action round, start the existing XML tool grammar
  // immediately. The name, arguments and any later calls are still sampled.
  if (tool_first && skip_thinking && mode_ == inkling::ToolChoiceMode::Required) {
    force_seq_.push_back(tool_open_id_);
    state_ = State::PendingForce;
  } else if (start_in_thinking && !skip_thinking) {
    state_ = State::InThinking;
  } else if (mode_ == inkling::ToolChoiceMode::Named) {
    state_ = State::PendingForce;
  } else {
    state_ = State::Init;
  }
}

void Qwen4ToolChoiceState::on_thinking_closed() noexcept {
  if (mode_ == inkling::ToolChoiceMode::Named && state_ == State::InThinking) {
    state_ = State::PendingForce;
  } else if (state_ == State::InThinking) {
    state_ = State::Init;
  }
}

bool Qwen4ToolChoiceState::next_forced_token(std::uint32_t& out_id) noexcept {
  if (state_ == State::PendingForce) {
    if (force_seq_.empty()) {
      state_ = State::Done;
      return false;
    }
    force_pos_ = 0;
    state_ = State::Forcing;
  }
  if (state_ == State::Forcing && force_pos_ < force_seq_.size()) {
    out_id = force_seq_[force_pos_++];
    if (out_id == tool_open_id_) saw_tool_invoke_ = true;
    if (force_pos_ >= force_seq_.size()) state_ = State::Done;
    return true;
  }
  return false;
}

void Qwen4ToolChoiceState::picked(std::uint32_t id) {
  if (first_arguments_.empty()) return;
  if (id == tool_open_id_) {
    calling_.emplace();
  } else if (calling_) {
    *calling_ += tok_->decode_token(id);
    if (!calling_->ends_with(">\n")) return;
    const std::string call = *std::exchange(calling_, std::nullopt);
    constexpr std::string_view kOpen = "<function=";
    const auto at = call.find(kOpen);
    if (at == std::string::npos) return;
    const auto name = std::string_view(call).substr(at + kOpen.size(), call.size() - at - kOpen.size() - 2);
    if (const auto it = first_arguments_.find(name); it != first_arguments_.end()) {
      force_seq_ = tok_->encode("<parameter=" + it->second + ">\n", false);
      state_ = State::PendingForce;
    }
  }
}

void Qwen4ToolChoiceState::filter_candidates(std::vector<std::pair<float, std::uint32_t>>& topk,
                                             bool in_thinking) const {
  if (topk.size() <= 1 || in_thinking) return;
  auto erase_if_remaining = [&](auto pred) {
    std::size_t keep = 0;
    for (const auto& kv : topk) {
      if (!pred(kv.second)) ++keep;
    }
    if (keep == 0) return;
    topk.erase(std::remove_if(topk.begin(), topk.end(),
                              [&](const auto& kv) { return pred(kv.second); }),
               topk.end());
  };
  if (mode_ == inkling::ToolChoiceMode::None) {
    erase_if_remaining([&](std::uint32_t id) { return id == tool_open_id_; });
  } else if (mode_ == inkling::ToolChoiceMode::Required && !saw_tool_invoke_) {
    erase_if_remaining([&](std::uint32_t id) { return id == im_end_id_ || id == eot_id_; });
  }
}

std::uint32_t Qwen4ToolChoiceState::step_suppress_token(bool in_thinking) const noexcept {
  if (mode_ == inkling::ToolChoiceMode::None && !in_thinking) return tool_open_id_;
  if (mode_ == inkling::ToolChoiceMode::Required && !in_thinking && !saw_tool_invoke_) {
    return im_end_id_;
  }
  return 0xFFFFFFFFu;
}

std::uint32_t Qwen4ToolChoiceState::start_forcing() noexcept {
  if (force_seq_.empty()) {
    state_ = State::Done;
    return tool_open_id_;
  }
  const std::uint32_t first = force_seq_[0];
  if (first == tool_open_id_) saw_tool_invoke_ = true;
  force_pos_ = 1;
  state_ = (force_pos_ >= force_seq_.size()) ? State::Done : State::Forcing;
  return first;
}

std::uint32_t Qwen4ToolChoiceState::intercept_sampled_token(std::uint32_t sampled_id,
                                                            bool in_thinking_before) noexcept {
  if (sampled_id == tool_open_id_) saw_tool_invoke_ = true;
  if (!in_thinking_before) {
    const auto opening = std::exchange(opening_, std::nullopt);
    if (opening && sampled_id != tool_open_id_ && sampled_id != im_end_id_ && sampled_id != eot_id_) return *opening;
  }

  if (mode_ == inkling::ToolChoiceMode::Required && !in_thinking_before && !saw_tool_invoke_) {
    if (sampled_id == im_end_id_ || sampled_id == eot_id_) {
      saw_tool_invoke_ = true;
      return tool_open_id_;
    }
  }

  if (mode_ != inkling::ToolChoiceMode::Named) {
    if (in_thinking_before && sampled_id == think_close_id_) state_ = State::Init;
    return sampled_id;
  }

  if (state_ == State::InThinking) {
    if (sampled_id == think_close_id_) {
      state_ = State::PendingForce;
      return sampled_id;
    }
    if (sampled_id == im_end_id_ || sampled_id == eot_id_) {
      state_ = State::PendingForce;
      return think_close_id_;
    }
    return sampled_id;
  }
  if (state_ == State::Init) {
    return start_forcing();
  }
  return sampled_id;
}

// ── Qwen4SseStreamer ─────────────────────────────────────────────────────────

Qwen4SseStreamer::Qwen4SseStreamer(StreamSink sink, std::string model_id, bool start_in_thinking)
    : sink_(sink), model_id_(std::move(model_id)), in_thinking_(start_in_thinking) {}

bool Qwen4SseStreamer::emit_sse(const std::string& data_json) {
  if (!sink_.emit) return true;
  std::string frame = "data: " + data_json + "\n\n";
  return sink_.emit(sink_.user, frame.data(), frame.size());
}

bool Qwen4SseStreamer::emit_delta(const char* field, std::string_view text) {
  if (text.empty()) return true;
  std::ostringstream oss;
  oss << "{\"id\":\"chatcmpl-glitter-sparkqwen\",\"object\":\"chat.completion.chunk\","
      << "\"model\":\"" << json::escape(model_id_) << "\",\"choices\":[{\"index\":0,\"delta\":{";
  if (!sent_role_) {
    oss << "\"role\":\"assistant\",";
    sent_role_ = true;
  }
  oss << "\"" << field << "\":\"" << json::escape(text) << "\"},\"finish_reason\":null}]}";
  return emit_sse(oss.str());
}

std::size_t Qwen4SseStreamer::utf8_safe_prefix_len(std::string_view s) noexcept {
  const std::size_t n = s.size();
  std::size_t keep = 0;
  for (std::size_t back = 1; back <= std::min<std::size_t>(3, n); ++back) {
    const unsigned char c = static_cast<unsigned char>(s[n - back]);
    if ((c & 0x80u) == 0u) {
      keep = 0;
      break;
    }
    if ((c & 0xC0u) == 0xC0u) {
      std::size_t seq_len = 1;
      if ((c & 0xE0u) == 0xC0u) seq_len = 2;
      else if ((c & 0xF0u) == 0xE0u) seq_len = 3;
      else if ((c & 0xF8u) == 0xF0u) seq_len = 4;
      if (back < seq_len) keep = back;
      break;
    }
  }
  return n - keep;
}

bool Qwen4SseStreamer::is_forced_string_param(std::string_view fn_name,
                                              std::string_view key) noexcept {
  return is_forced_string_tool_param(fn_name, key);
}

bool Qwen4SseStreamer::emit_buffered_text(const char* field, std::string_view piece) {
  if (piece.empty()) return true;
  utf8_carry_.append(piece.data(), piece.size());
  const std::size_t emit_len = utf8_safe_prefix_len(utf8_carry_);
  if (emit_len == 0) return true;
  std::string ready = utf8_carry_.substr(0, emit_len);
  utf8_carry_.erase(0, emit_len);
  return emit_delta(field, ready);
}

bool Qwen4SseStreamer::flush_utf8_carry(const char* field) {
  if (utf8_carry_.empty()) return true;
  std::string rem = std::move(utf8_carry_);
  utf8_carry_.clear();
  return emit_delta(field, rem);
}

bool Qwen4SseStreamer::emit_tool_header(std::string_view fn_name) {
  ++tool_idx_;
  tool_header_emitted_ = true;
  std::ostringstream oss;
  oss << "{\"id\":\"chatcmpl-glitter-sparkqwen\",\"object\":\"chat.completion.chunk\","
      << "\"model\":\"" << json::escape(model_id_) << "\",\"choices\":[{\"index\":0,\"delta\":{";
  if (!sent_role_) {
    oss << "\"role\":\"assistant\",";
    sent_role_ = true;
  }
  oss << "\"tool_calls\":[{\"index\":" << tool_idx_ << ",\"id\":\"call_" << (tool_idx_ + 1)
      << "\",\"type\":\"function\",\"function\":{\"name\":\"" << json::escape(fn_name)
      << "\",\"arguments\":\"\"}}]},\"finish_reason\":null}]}";
  return emit_sse(oss.str());
}

bool Qwen4SseStreamer::emit_tool_args(std::string_view frag) {
  if (frag.empty()) return true;
  std::ostringstream oss;
  oss << "{\"id\":\"chatcmpl-glitter-sparkqwen\",\"object\":\"chat.completion.chunk\","
      << "\"model\":\"" << json::escape(model_id_)
      << "\",\"choices\":[{\"index\":0,\"delta\":{\"tool_calls\":[{\"index\":" << tool_idx_
      << ",\"function\":{\"arguments\":\"" << json::escape(frag)
      << "\"}}]},\"finish_reason\":null}]}";
  return emit_sse(oss.str());
}

bool Qwen4SseStreamer::feed_tool_xml(std::string_view piece) {
  // Hold back enough bytes to never leak `\n</parameter>` (13 bytes) or a partial UTF-8 char.
  constexpr std::size_t kCloseTagGuard = 13;
  constexpr std::string_view kParamClose = "</parameter>";

  auto strip_trailing_cr = [](std::string_view sv) -> std::string_view {
    if (!sv.empty() && sv.back() == '\r') sv.remove_suffix(1);
    return sv;
  };

  if (tool_state_ == ToolStreamState::ParamDecide ||
      tool_state_ == ToolStreamState::ParamStreamStr ||
      tool_state_ == ToolStreamState::ParamBufferVal) {
    tool_param_buf_.append(piece.data(), piece.size());
  } else if (tool_state_ != ToolStreamState::AfterFn) {
    tool_xml_buf_.append(piece.data(), piece.size());
  }

  for (;;) {
    if (tool_state_ == ToolStreamState::WaitFn) {
      const std::size_t fn_pos = tool_xml_buf_.find("<function=");
      if (fn_pos == std::string::npos) return true;
      const std::size_t fn_gt = tool_xml_buf_.find('>', fn_pos + 10);
      if (fn_gt == std::string::npos) return true;
      tool_fn_name_ = trim_copy(std::string_view(tool_xml_buf_).substr(fn_pos + 10, fn_gt - (fn_pos + 10)));
      tool_xml_buf_.erase(0, fn_gt + 1);
      if (tool_fn_name_.empty()) return true;
      if (!emit_tool_header(tool_fn_name_)) return false;
      if (!emit_tool_args("{")) return false;
      tool_state_ = ToolStreamState::WaitParam;
      continue;
    }

    if (tool_state_ == ToolStreamState::WaitParam) {
      const std::size_t p_open = tool_xml_buf_.find("<parameter=");
      const std::size_t fn_close = tool_xml_buf_.find("</function>");
      if (fn_close != std::string::npos && (p_open == std::string::npos || fn_close < p_open)) {
        tool_xml_buf_.clear();
        tool_state_ = ToolStreamState::AfterFn;
        if (tool_header_emitted_ && !tool_closed_obj_) {
          tool_closed_obj_ = true;
          if (!emit_tool_args("}")) return false;
        }
        return true;
      }
      if (p_open == std::string::npos) return true;
      const std::size_t p_gt = tool_xml_buf_.find('>', p_open + 11);
      if (p_gt == std::string::npos) return true;
      tool_param_key_ = trim_copy(std::string_view(tool_xml_buf_).substr(p_open + 11, p_gt - (p_open + 11)));
      std::string rem = tool_xml_buf_.substr(p_gt + 1);
      tool_xml_buf_.clear();
      if (tool_param_key_.empty()) {
        tool_xml_buf_ = std::move(rem);
        continue;
      }
      std::string key_prefix;
      if (!tool_first_param_) key_prefix.push_back(',');
      tool_first_param_ = false;
      key_prefix.push_back('"');
      key_prefix.append(json::escape(tool_param_key_));
      key_prefix.append("\":");
      if (!emit_tool_args(key_prefix)) return false;

      tool_param_buf_ = std::move(rem);
      tool_skip_leading_nl_ = true;
      if (is_forced_string_param(tool_fn_name_, tool_param_key_)) {
        if (!emit_tool_args("\"")) return false;
        tool_state_ = ToolStreamState::ParamStreamStr;
      } else {
        tool_state_ = ToolStreamState::ParamDecide;
      }
      continue;
    }

    if (tool_state_ == ToolStreamState::ParamDecide) {
      if (tool_skip_leading_nl_ && !tool_param_buf_.empty()) {
        if (tool_param_buf_[0] == '\r' && tool_param_buf_.size() == 1) return true;
        if (tool_param_buf_[0] == '\r' && tool_param_buf_[1] == '\n') {
          tool_param_buf_.erase(0, 2);
        } else if (tool_param_buf_[0] == '\n') {
          tool_param_buf_.erase(0, 1);
        }
        tool_skip_leading_nl_ = false;
      }
      if (tool_param_buf_.find(kParamClose) != std::string::npos) {
        tool_state_ = ToolStreamState::ParamBufferVal;
        continue;
      }
      std::size_t first_non_ws = 0;
      while (first_non_ws < tool_param_buf_.size() &&
             std::isspace(static_cast<unsigned char>(tool_param_buf_[first_non_ws]))) {
        ++first_non_ws;
      }
      if (first_non_ws >= tool_param_buf_.size()) return true;
      const char ch = tool_param_buf_[first_non_ws];
      const bool maybe_json =
          (ch == '{' || ch == '[' || ch == 't' || ch == 'T' || ch == 'f' || ch == 'F' ||
           ch == 'n' || ch == 'N' || ch == '-' || std::isdigit(static_cast<unsigned char>(ch)));
      if (maybe_json) {
        tool_state_ = ToolStreamState::ParamBufferVal;
        continue;
      }
      // Definitely a plain string value -> stream incrementally from here on.
      if (!emit_tool_args("\"")) return false;
      tool_state_ = ToolStreamState::ParamStreamStr;
      continue;
    }

    if (tool_state_ == ToolStreamState::ParamStreamStr) {
      if (tool_skip_leading_nl_ && !tool_param_buf_.empty()) {
        if (tool_param_buf_[0] == '\r' && tool_param_buf_.size() == 1) return true;
        if (tool_param_buf_[0] == '\r' && tool_param_buf_[1] == '\n') {
          tool_param_buf_.erase(0, 2);
        } else if (tool_param_buf_[0] == '\n') {
          tool_param_buf_.erase(0, 1);
        }
        tool_skip_leading_nl_ = false;
      }
      const std::size_t p_close = tool_param_buf_.find(kParamClose);
      if (p_close != std::string::npos) {
        std::size_t val_end = p_close;
        if (val_end > 0 && tool_param_buf_[val_end - 1] == '\n') --val_end;
        const std::string_view val = strip_trailing_cr(std::string_view(tool_param_buf_.data(), val_end));
        std::string tail = json::escape(val);
        tail.push_back('"');
        if (!emit_tool_args(tail)) return false;
        tool_xml_buf_ = tool_param_buf_.substr(p_close + kParamClose.size());
        tool_param_buf_.clear();
        tool_state_ = ToolStreamState::WaitParam;
        continue;
      }
      if (tool_param_buf_.size() > kCloseTagGuard) {
        const std::size_t max_emit = tool_param_buf_.size() - kCloseTagGuard;
        std::size_t safe_len = utf8_safe_prefix_len(std::string_view(tool_param_buf_.data(), max_emit));
        // Avoid splitting `\r\n` across flush boundary.
        if (safe_len > 0 && tool_param_buf_[safe_len - 1] == '\r') --safe_len;
        if (safe_len > 0) {
          const std::string norm = normalize_crlf(std::string_view(tool_param_buf_.data(), safe_len));
          tool_param_buf_.erase(0, safe_len);
          if (!emit_tool_args(json::escape(norm))) return false;
        }
      }
      return true;
    }

    if (tool_state_ == ToolStreamState::ParamBufferVal) {
      const std::size_t p_close = tool_param_buf_.find(kParamClose);
      if (p_close == std::string::npos) return true;
      std::size_t val_end = p_close;
      if (val_end > 0 && tool_param_buf_[val_end - 1] == '\n') --val_end;
      const std::string norm = normalize_crlf(
          strip_trailing_cr(std::string_view(tool_param_buf_.data(), val_end)));
      const std::string trimmed = trim_copy(norm);
      std::string json_lit;
      if (normalize_json_literal_or_container(trimmed, json_lit)) {
        if (!emit_tool_args(json_lit)) return false;
      } else {
        std::string quoted;
        quoted.push_back('"');
        quoted.append(json::escape(norm));
        quoted.push_back('"');
        if (!emit_tool_args(quoted)) return false;
      }
      tool_xml_buf_ = tool_param_buf_.substr(p_close + kParamClose.size());
      tool_param_buf_.clear();
      tool_state_ = ToolStreamState::WaitParam;
      continue;
    }

    return true;
  }
}

bool Qwen4SseStreamer::finish_tool_call() {
  if (!in_tool_call_) return true;
  if (tool_state_ == ToolStreamState::ParamStreamStr) {
    std::string_view rem(tool_param_buf_);
    if (tool_skip_leading_nl_ && !rem.empty() && rem.front() == '\n') rem.remove_prefix(1);
    if (!rem.empty() && rem.back() == '\n') rem.remove_suffix(1);
    std::string tail = json::escape(normalize_crlf(rem));
    tail.push_back('"');
    if (!emit_tool_args(tail)) return false;
  } else if (tool_state_ == ToolStreamState::ParamDecide ||
             tool_state_ == ToolStreamState::ParamBufferVal) {
    std::string_view rem(tool_param_buf_);
    if (tool_skip_leading_nl_ && !rem.empty() && rem.front() == '\n') rem.remove_prefix(1);
    if (!rem.empty() && rem.back() == '\n') rem.remove_suffix(1);
    const std::string norm = normalize_crlf(rem);
    const std::string trimmed = trim_copy(norm);
    std::string json_lit;
    if (normalize_json_literal_or_container(trimmed, json_lit)) {
      if (!emit_tool_args(json_lit)) return false;
    } else {
      std::string quoted;
      quoted.push_back('"');
      quoted.append(json::escape(norm));
      quoted.push_back('"');
      if (!emit_tool_args(quoted)) return false;
    }
  }
  if (tool_header_emitted_ && !tool_closed_obj_) {
    tool_closed_obj_ = true;
    if (!emit_tool_args("}")) return false;
  }
  in_tool_call_ = false;
  tool_state_ = ToolStreamState::None;
  tool_header_emitted_ = false;
  tool_closed_obj_ = false;
  tool_first_param_ = true;
  tool_skip_leading_nl_ = false;
  tool_fn_name_.clear();
  tool_param_key_.clear();
  tool_xml_buf_.clear();
  tool_param_buf_.clear();
  return true;
}

bool Qwen4SseStreamer::on_token(std::uint32_t tok_id, std::string_view piece,
                                const Qwen4Tokenizer& tok) {
  if (tok_id == tok.im_end_id() || tok_id == tok.eot_id()) {
    if (in_tool_call_) {
      if (!finish_tool_call()) return false;
    }
    return flush_utf8_carry(in_thinking_ ? "reasoning_content" : "content");
  }
  if (tok_id == tok.think_open_id()) {
    if (!flush_utf8_carry("content")) return false;
    in_thinking_ = true;
    return true;
  }
  if (tok_id == tok.think_close_id()) {
    if (!flush_utf8_carry("reasoning_content")) return false;
    in_thinking_ = false;
    return true;
  }
  if (tok_id == tok.tool_call_open_id()) {
    if (!flush_utf8_carry(in_thinking_ ? "reasoning_content" : "content")) return false;
    // The name of the tool can take a while. What was said before it is complete now.
    if (std::exchange(saying_, false) && !emit_delta("content", "\n")) return false;
    in_tool_call_ = true;
    tool_state_ = ToolStreamState::WaitFn;
    tool_header_emitted_ = false;
    tool_closed_obj_ = false;
    tool_first_param_ = true;
    tool_skip_leading_nl_ = false;
    tool_fn_name_.clear();
    tool_param_key_.clear();
    tool_xml_buf_.clear();
    tool_param_buf_.clear();
    return true;
  }
  if (tok_id == tok.tool_call_close_id()) {
    return finish_tool_call();
  }
  if (in_tool_call_) {
    return feed_tool_xml(piece);
  }
  if (in_thinking_) {
    return emit_buffered_text("reasoning_content", piece);
  }
  saying_ = true;
  return emit_buffered_text("content", piece);
}

bool Qwen4SseStreamer::emit_finish(std::string_view finish_reason, std::uint32_t prompt_tokens,
                                   std::uint32_t completion_tokens, std::uint32_t cached_tokens,
                                   std::string_view timing_json) {
  if (!sink_.emit) return true;
  if (!flush_utf8_carry(in_thinking_ ? "reasoning_content" : "content")) return false;
  if (in_tool_call_) {
    if (!finish_tool_call()) return false;
  }
  std::ostringstream fin;
  fin << "{\"id\":\"chatcmpl-glitter-sparkqwen\",\"object\":\"chat.completion.chunk\","
      << "\"model\":\"" << json::escape(model_id_) << "\",\"choices\":[{\"index\":0,\"delta\":{},"
      << "\"finish_reason\":\"" << json::escape(finish_reason) << "\"}],"
      << "\"usage\":{\"prompt_tokens\":" << prompt_tokens
      << ",\"completion_tokens\":" << completion_tokens
      << ",\"total_tokens\":" << (prompt_tokens + completion_tokens)
      << ",\"prompt_tokens_details\":{\"cached_tokens\":" << cached_tokens << "}}";
  if (!timing_json.empty()) {
    fin << ",\"timing\":" << timing_json;
  }
  fin << "}";
  if (!emit_sse(fin.str())) return false;
  const char done_msg[] = "data: [DONE]\n\n";
  return sink_.emit(sink_.user, done_msg, sizeof(done_msg) - 1);
}

bool Qwen4SseStreamer::emit_interrupted() {
  if (!sink_.emit || !sent_role_) return true;
  return emit_sse(
      "{\"error\":{\"status\":503,\"code\":\"INTERACTIVE_PRIORITY\","
      "\"message\":\"Background inference preempted for live foreground conversation\","
      "\"retryAfterMs\":1000}}");
}

}  // namespace glitter::sparkqwen
