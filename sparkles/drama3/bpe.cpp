#include "bpe.hpp"

#include <algorithm>
#include <cctype>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <iterator>
#include <limits>
#include <sstream>

namespace glitter {

namespace {

std::string slurp_file(const std::string& path) {
  std::ifstream ifs(path, std::ios::binary);
  if (!ifs) return {};
  std::ostringstream oss;
  oss << ifs.rdbuf();
  return oss.str();
}

void append_utf8(std::string& s, std::uint32_t cp) {
  if (cp < 0x80) {
    s.push_back(static_cast<char>(cp));
  } else if (cp < 0x800) {
    s.push_back(static_cast<char>(0xC0 | (cp >> 6)));
    s.push_back(static_cast<char>(0x80 | (cp & 0x3F)));
  } else if (cp < 0x10000) {
    s.push_back(static_cast<char>(0xE0 | (cp >> 12)));
    s.push_back(static_cast<char>(0x80 | ((cp >> 6) & 0x3F)));
    s.push_back(static_cast<char>(0x80 | (cp & 0x3F)));
  } else {
    s.push_back(static_cast<char>(0xF0 | (cp >> 18)));
    s.push_back(static_cast<char>(0x80 | ((cp >> 12) & 0x3F)));
    s.push_back(static_cast<char>(0x80 | ((cp >> 6) & 0x3F)));
    s.push_back(static_cast<char>(0x80 | (cp & 0x3F)));
  }
}

std::array<std::string, 256> build_gpt2_byte_encoder() {
  bool printable[256]{};
  for (int b = 33; b <= 126; ++b) printable[b] = true;
  for (int b = 161; b <= 172; ++b) printable[b] = true;
  for (int b = 174; b <= 255; ++b) printable[b] = true;
  std::array<std::string, 256> out;
  int next_cp = 256;
  for (int b = 0; b < 256; ++b) {
    const std::uint32_t cp = printable[b] ? static_cast<std::uint32_t>(b)
                                          : static_cast<std::uint32_t>(next_cp++);
    append_utf8(out[b], cp);
  }
  return out;
}

// Minimal JSON cursor parser (handles strings with \uXXXX escapes, numbers, arrays, objects).
struct JsonCursor {
  const char* p;
  const char* end;

  void skip_ws() {
    while (p < end && (*p == ' ' || *p == '\t' || *p == '\n' || *p == '\r')) ++p;
  }

  bool consume(char ch) {
    skip_ws();
    if (p < end && *p == ch) {
      ++p;
      return true;
    }
    return false;
  }

  static int hex_val(char c) {
    if (c >= '0' && c <= '9') return c - '0';
    if (c >= 'a' && c <= 'f') return 10 + (c - 'a');
    if (c >= 'A' && c <= 'F') return 10 + (c - 'A');
    return -1;
  }

  bool parse_string(std::string& out) {
    skip_ws();
    if (p >= end || *p != '"') return false;
    ++p;
    out.clear();
    while (p < end) {
      char c = *p++;
      if (c == '"') return true;
      if (c == '\\') {
        if (p >= end) return false;
        char e = *p++;
        switch (e) {
          case '"': out.push_back('"'); break;
          case '\\': out.push_back('\\'); break;
          case '/': out.push_back('/'); break;
          case 'b': out.push_back('\b'); break;
          case 'f': out.push_back('\f'); break;
          case 'n': out.push_back('\n'); break;
          case 'r': out.push_back('\r'); break;
          case 't': out.push_back('\t'); break;
          case 'u': {
            if (p + 4 > end) return false;
            std::uint32_t cp = 0;
            for (int i = 0; i < 4; ++i) {
              int hv = hex_val(p[i]);
              if (hv < 0) return false;
              cp = (cp << 4) | static_cast<std::uint32_t>(hv);
            }
            p += 4;
            // Surrogate pair handling
            if (cp >= 0xD800 && cp <= 0xDBFF && p + 6 <= end && p[0] == '\\' && p[1] == 'u') {
              std::uint32_t lo = 0;
              bool ok = true;
              for (int i = 0; i < 4; ++i) {
                int hv = hex_val(p[2 + i]);
                if (hv < 0) ok = false;
                lo = (lo << 4) | static_cast<std::uint32_t>(hv);
              }
              if (ok && lo >= 0xDC00 && lo <= 0xDFFF) {
                p += 6;
                cp = 0x10000 + (((cp - 0xD800) << 10) | (lo - 0xDC00));
              }
            }
            append_utf8(out, cp);
            break;
          }
          default: out.push_back(e); break;
        }
      } else {
        out.push_back(c);
      }
    }
    return false;
  }

  bool parse_uint(std::uint64_t& out) {
    skip_ws();
    if (p >= end || !std::isdigit(static_cast<unsigned char>(*p))) return false;
    std::uint64_t v = 0;
    while (p < end && std::isdigit(static_cast<unsigned char>(*p))) {
      v = v * 10 + static_cast<std::uint64_t>(*p++ - '0');
    }
    out = v;
    return true;
  }

  void skip_value() {
    skip_ws();
    if (p >= end) return;
    if (*p == '"') {
      std::string dummy;
      parse_string(dummy);
    } else if (*p == '{') {
      ++p;
      if (consume('}')) return;
      while (p < end) {
        std::string k;
        if (!parse_string(k)) return;
        consume(':');
        skip_value();
        if (!consume(',')) {
          consume('}');
          return;
        }
      }
    } else if (*p == '[') {
      ++p;
      if (consume(']')) return;
      while (p < end) {
        skip_value();
        if (!consume(',')) {
          consume(']');
          return;
        }
      }
    } else {
      while (p < end && *p != ',' && *p != '}' && *p != ']' && *p != ' ' && *p != '\n' &&
             *p != '\r' && *p != '\t') {
        ++p;
      }
    }
  }
};

std::string to_lower_ascii(std::string_view s) {
  std::string out(s);
  for (char& c : out) c = static_cast<char>(std::tolower(static_cast<unsigned char>(c)));
  return out;
}

struct Utf8Step {
  std::uint32_t cp{0};
  std::size_t len{1};
};

Utf8Step decode_utf8_at(std::string_view s, std::size_t i) {
  const std::size_t n = s.size();
  const unsigned char b0 = static_cast<unsigned char>(s[i]);
  if (b0 < 0x80) return {b0, 1};
  if ((b0 & 0xE0) == 0xC0 && i + 1 < n) {
    const unsigned char b1 = static_cast<unsigned char>(s[i + 1]);
    if ((b1 & 0xC0) == 0x80) {
      return {((static_cast<std::uint32_t>(b0 & 0x1F) << 6) | (b1 & 0x3F)), 2};
    }
  } else if ((b0 & 0xF0) == 0xE0 && i + 2 < n) {
    const unsigned char b1 = static_cast<unsigned char>(s[i + 1]);
    const unsigned char b2 = static_cast<unsigned char>(s[i + 2]);
    if ((b1 & 0xC0) == 0x80 && (b2 & 0xC0) == 0x80) {
      return {((static_cast<std::uint32_t>(b0 & 0x0F) << 12) |
               (static_cast<std::uint32_t>(b1 & 0x3F) << 6) | (b2 & 0x3F)),
              3};
    }
  } else if ((b0 & 0xF8) == 0xF0 && i + 3 < n) {
    const unsigned char b1 = static_cast<unsigned char>(s[i + 1]);
    const unsigned char b2 = static_cast<unsigned char>(s[i + 2]);
    const unsigned char b3 = static_cast<unsigned char>(s[i + 3]);
    if ((b1 & 0xC0) == 0x80 && (b2 & 0xC0) == 0x80 && (b3 & 0xC0) == 0x80) {
      return {((static_cast<std::uint32_t>(b0 & 0x07) << 18) |
               (static_cast<std::uint32_t>(b1 & 0x3F) << 12) |
               (static_cast<std::uint32_t>(b2 & 0x3F) << 6) | (b3 & 0x3F)),
              4};
    }
  }
  return {b0, 1};
}

bool is_unicode_letter(std::uint32_t cp) {
  if ((cp >= 'a' && cp <= 'z') || (cp >= 'A' && cp <= 'Z')) return true;
  if (cp < 0x80) return false;
  // Latin-1 Supplement letters (excluding × 0xD7 and ÷ 0xF7) & Latin Extended-A/B
  if ((cp >= 0x00C0 && cp <= 0x024F) && cp != 0x00D7 && cp != 0x00F7) return true;
  if (cp >= 0x0370 && cp <= 0x052F) return true;  // Greek, Coptic, Cyrillic
  if (cp >= 0x1E00 && cp <= 0x1EFF) return true;  // Latin Extended Additional
  if (cp >= 0x3040 && cp <= 0x30FF) return true;  // Hiragana, Katakana
  if (cp >= 0x3400 && cp <= 0x9FFF) return true;  // CJK Unified Ideographs
  if (cp >= 0xAC00 && cp <= 0xD7AF) return true;  // Hangul Syllables
  return false;
}

bool is_unicode_digit(std::uint32_t cp) { return cp >= '0' && cp <= '9'; }

bool is_unicode_ws(std::uint32_t cp) {
  return cp == ' ' || cp == '\t' || cp == '\n' || cp == '\r' || cp == 0x00A0 ||
         (cp >= 0x2000 && cp <= 0x200A) || cp == 0x3000;
}

// Fast UTF-8 Qwen2/Qwen3 pre-tokenizer splitter matching HF regex for Unicode prose, symbols & digits.
std::vector<std::string_view> pretokenize_qwen(std::string_view s) {
  std::vector<std::string_view> pieces;
  const std::size_t n = s.size();
  std::size_t i = 0;

  while (i < n) {
    const Utf8Step st = decode_utf8_at(s, i);
    const std::uint32_t cp = st.cp;

    // 1. Contractions ('s, 't, 're, 've, 'm, 'll, 'd)
    if (cp == '\'' && i + 1 < n) {
      const char n1 = static_cast<char>(std::tolower(static_cast<unsigned char>(s[i + 1])));
      const char n2 = (i + 2 < n)
                          ? static_cast<char>(std::tolower(static_cast<unsigned char>(s[i + 2])))
                          : 0;
      if (n1 == 's' || n1 == 't' || n1 == 'm' || n1 == 'd') {
        pieces.push_back(s.substr(i, 2));
        i += 2;
        continue;
      }
      if ((n1 == 'r' && n2 == 'e') || (n1 == 'v' && n2 == 'e') || (n1 == 'l' && n2 == 'l')) {
        pieces.push_back(s.substr(i, 3));
        i += 3;
        continue;
      }
    }
    // 2. Single ASCII digit (\p{N})
    if (is_unicode_digit(cp)) {
      pieces.push_back(s.substr(i, st.len));
      i += st.len;
      continue;
    }
    // 3a. Word letters (\p{L}+)
    if (is_unicode_letter(cp)) {
      std::size_t j = i + st.len;
      while (j < n) {
        const Utf8Step nxt = decode_utf8_at(s, j);
        if (!is_unicode_letter(nxt.cp)) break;
        j += nxt.len;
      }
      pieces.push_back(s.substr(i, j - i));
      i = j;
      continue;
    }
    // 3b. Optional single non-newline non-letter non-digit prefix codepoint + word letters
    if (cp != '\r' && cp != '\n' && i + st.len < n) {
      const Utf8Step after = decode_utf8_at(s, i + st.len);
      if (is_unicode_letter(after.cp)) {
        std::size_t j = i + st.len + after.len;
        while (j < n) {
          const Utf8Step nxt = decode_utf8_at(s, j);
          if (!is_unicode_letter(nxt.cp)) break;
          j += nxt.len;
        }
        pieces.push_back(s.substr(i, j - i));
        i = j;
        continue;
      }
    }
    // 4. Optional single space + non-ws/non-letter/non-digit punctuation/symbols + trailing newlines
    bool start_punct = false;
    std::size_t p_start = i;
    if (cp == ' ' && i + 1 < n) {
      const Utf8Step nxt = decode_utf8_at(s, i + 1);
      if (!is_unicode_ws(nxt.cp) && !is_unicode_digit(nxt.cp) && !is_unicode_letter(nxt.cp)) {
        start_punct = true;
        p_start = i + 1;
      }
    } else if (!is_unicode_ws(cp) && !is_unicode_digit(cp) && !is_unicode_letter(cp)) {
      start_punct = true;
    }
    if (start_punct) {
      std::size_t j = p_start;
      while (j < n) {
        const Utf8Step nxt = decode_utf8_at(s, j);
        if (is_unicode_ws(nxt.cp) || is_unicode_digit(nxt.cp) || is_unicode_letter(nxt.cp)) break;
        j += nxt.len;
      }
      while (j < n && (s[j] == '\r' || s[j] == '\n')) ++j;
      pieces.push_back(s.substr(i, j - i));
      i = j;
      continue;
    }
    // 5. Whitespace / newlines
    if (cp == '\r' || cp == '\n') {
      std::size_t j = i + 1;
      while (j < n && (s[j] == '\r' || s[j] == '\n')) ++j;
      pieces.push_back(s.substr(i, j - i));
      i = j;
      continue;
    }
    std::size_t j = i + st.len;
    std::size_t last_ws_start = i;
    int ws_count = 1;
    while (j < n) {
      const Utf8Step nxt = decode_utf8_at(s, j);
      if (!is_unicode_ws(nxt.cp) || nxt.cp == '\r' || nxt.cp == '\n') break;
      last_ws_start = j;
      j += nxt.len;
      ++ws_count;
    }
    if (j < n && (s[j] == '\r' || s[j] == '\n')) {
      while (j < n && (s[j] == '\r' || s[j] == '\n')) ++j;
    } else if (ws_count > 1 && j < n) {
      j = last_ws_start;  // leave 1 space attached to following token
    }
    pieces.push_back(s.substr(i, j - i));
    i = j;
  }
  return pieces;
}

// `registers_out`: the file's per-mood takes (`"registers": {"curious": {...}, ...}`), when wanted.
bool parse_single_voice_ref(JsonCursor& cur, VoiceRefSpec& spec,
                            std::vector<std::pair<std::string, VoiceRefSpec>>* registers_out = nullptr) {
  if (!cur.consume('{')) return false;
  spec = VoiceRefSpec{};
  if (!cur.consume('}')) {
    while (cur.p < cur.end) {
      std::string key;
      if (!cur.parse_string(key)) return false;
      if (!cur.consume(':')) return false;
      if (key == "transcript") {
        if (!cur.parse_string(spec.transcript)) return false;
      } else if (key == "sample_rate") {
        std::uint64_t v = 44100;
        if (!cur.parse_uint(v)) return false;
        spec.sample_rate = static_cast<std::uint32_t>(v);
      } else if (key == "num_frames") {
        std::uint64_t v = 0;
        if (!cur.parse_uint(v)) return false;
        spec.num_frames = static_cast<std::size_t>(v);
      } else if (key == "codes") {
        if (!cur.consume('[')) return false;
        int cb = 0;
        if (!cur.consume(']')) {
          while (cur.p < cur.end) {
            if (!cur.consume('[')) return false;
            if (cb < 10) spec.codes[cb].clear();
            if (!cur.consume(']')) {
              while (cur.p < cur.end) {
                std::uint64_t code = 0;
                if (!cur.parse_uint(code)) return false;
                if (cb < 10) spec.codes[cb].push_back(static_cast<std::uint32_t>(code));
                if (!cur.consume(',')) {
                  if (!cur.consume(']')) return false;
                  break;
                }
              }
            }
            ++cb;
            if (!cur.consume(',')) {
              if (!cur.consume(']')) return false;
              break;
            }
          }
        }
      } else if (key == "registers" && registers_out) {
        if (!cur.consume('{')) {
          cur.skip_value();  // not an object: as if it were absent
        } else if (!cur.consume('}')) {
          while (cur.p < cur.end) {
            std::string name;
            VoiceRefSpec take{};
            if (!cur.parse_string(name) || !cur.consume(':')) return false;
            if (!parse_single_voice_ref(cur, take)) return false;
            registers_out->emplace_back(std::move(name), std::move(take));
            if (!cur.consume(',')) {
              if (!cur.consume('}')) return false;
              break;
            }
          }
        }
      } else {
        cur.skip_value();
      }
      if (!cur.consume(',')) {
        if (!cur.consume('}')) return false;
        break;
      }
    }
  }
  if (spec.num_frames == 0) spec.num_frames = spec.codes[0].size();
  return spec.num_frames > 0;
}

bool parse_voice_refs_json(const std::string& raw,
                           std::unordered_map<std::string, VoiceRefSpec>& out) {
  JsonCursor cur{raw.data(), raw.data() + raw.size()};
  if (!cur.consume('{')) return false;
  if (cur.consume('}')) return true;
  while (cur.p < cur.end) {
    std::string entity;
    if (!cur.parse_string(entity)) return false;
    if (!cur.consume(':')) return false;
    VoiceRefSpec spec{};
    if (!parse_single_voice_ref(cur, spec)) return false;
    out[to_lower_ascii(entity)] = std::move(spec);
    if (!cur.consume(',')) {
      cur.consume('}');
      break;
    }
  }
  return true;
}

}  // namespace

bool Drama3PromptBuilder::load(const std::string& tokenizer_json_path,
                               const std::string& voice_refs_json_path, std::string* err_out) {
  byte_to_utf8_ = build_gpt2_byte_encoder();
  vocab_.clear();
  merge_ranks_.clear();
  added_tokens_.clear();
  refs_.clear();

  const std::string raw = slurp_file(tokenizer_json_path);
  if (raw.empty()) {
    if (err_out) *err_out = "failed to read tokenizer.json: " + tokenizer_json_path;
    return false;
  }

  JsonCursor cur{raw.data(), raw.data() + raw.size()};
  if (!cur.consume('{')) {
    if (err_out) *err_out = "invalid JSON root in tokenizer.json";
    return false;
  }
  vocab_.reserve(260000);
  merge_ranks_.reserve(260000);

  if (!cur.consume('}')) {
    while (cur.p < cur.end) {
      std::string top_key;
      if (!cur.parse_string(top_key)) break;
      if (!cur.consume(':')) break;

      if (top_key == "added_tokens") {
        if (cur.consume('[') && !cur.consume(']')) {
          while (cur.p < cur.end) {
            if (!cur.consume('{')) break;
            std::uint32_t id = 0;
            std::string content;
            if (!cur.consume('}')) {
              while (cur.p < cur.end) {
                std::string k;
                if (!cur.parse_string(k)) break;
                cur.consume(':');
                if (k == "id") {
                  std::uint64_t v = 0;
                  cur.parse_uint(v);
                  id = static_cast<std::uint32_t>(v);
                } else if (k == "content") {
                  cur.parse_string(content);
                } else {
                  cur.skip_value();
                }
                if (!cur.consume(',')) {
                  cur.consume('}');
                  break;
                }
              }
            }
            if (!content.empty()) {
              if (content == "<|semantic:0|>") semantic_begin_id_ = id;
              // Only keep non-semantic control tokens in added_tokens_ scan (faster matching!).
              if (content.rfind("<|semantic:", 0) != 0) {
                added_tokens_.emplace_back(std::move(content), id);
              }
            }
            if (!cur.consume(',')) {
              cur.consume(']');
              break;
            }
          }
        }
      } else if (top_key == "model") {
        if (cur.consume('{') && !cur.consume('}')) {
          while (cur.p < cur.end) {
            std::string mk;
            if (!cur.parse_string(mk)) break;
            cur.consume(':');
            if (mk == "vocab") {
              if (cur.consume('{') && !cur.consume('}')) {
                while (cur.p < cur.end) {
                  std::string tok;
                  if (!cur.parse_string(tok)) break;
                  cur.consume(':');
                  std::uint64_t id = 0;
                  cur.parse_uint(id);
                  vocab_.emplace(std::move(tok), static_cast<std::uint32_t>(id));
                  if (!cur.consume(',')) {
                    cur.consume('}');
                    break;
                  }
                }
              }
            } else if (mk == "merges") {
              if (cur.consume('[') && !cur.consume(']')) {
                std::uint32_t rank = 0;
                while (cur.p < cur.end) {
                  cur.skip_ws();
                  std::string a, b;
                  if (cur.p < cur.end && *cur.p == '[') {
                    ++cur.p;
                    cur.parse_string(a);
                    cur.consume(',');
                    cur.parse_string(b);
                    cur.consume(']');
                  } else {
                    std::string pair;
                    cur.parse_string(pair);
                    const std::size_t sp = pair.find(' ');
                    if (sp != std::string::npos) {
                      a = pair.substr(0, sp);
                      b = pair.substr(sp + 1);
                    }
                  }
                  if (!a.empty() && !b.empty()) {
                    std::string key;
                    key.reserve(a.size() + 1 + b.size());
                    key.append(a);
                    key.push_back('\x01');
                    key.append(b);
                    merge_ranks_.emplace(std::move(key), rank);
                  }
                  ++rank;
                  if (!cur.consume(',')) {
                    cur.consume(']');
                    break;
                  }
                }
              }
            } else {
              cur.skip_value();
            }
            if (!cur.consume(',')) {
              cur.consume('}');
              break;
            }
          }
        }
      } else {
        cur.skip_value();
      }

      if (!cur.consume(',')) {
        cur.consume('}');
        break;
      }
    }
  }

  std::sort(added_tokens_.begin(), added_tokens_.end(),
            [](const auto& a, const auto& b) { return a.first.size() > b.first.size(); });

  if (vocab_.empty()) {
    if (err_out) *err_out = "tokenizer.json parsed 0 vocab entries";
    return false;
  }

  if (!voice_refs_json_path.empty()) {
    const std::string vr = slurp_file(voice_refs_json_path);
    if (!vr.empty() && !parse_voice_refs_json(vr, refs_)) {
      if (err_out) *err_out = "failed to parse voice_refs.json: " + voice_refs_json_path;
      return false;
    }
  }
  return true;
}

bool Drama3PromptBuilder::load_entity_ref_file(const std::string& entity,
                                               const std::string& json_path,
                                               std::string* err_out) {
  const std::string raw = slurp_file(json_path);
  if (raw.empty()) {
    if (err_out) *err_out = "failed to read entity voice ref: " + json_path;
    return false;
  }
  JsonCursor cur{raw.data(), raw.data() + raw.size()};
  VoiceRefSpec spec{};
  std::vector<std::pair<std::string, VoiceRefSpec>> takes;
  if (!parse_single_voice_ref(cur, spec, &takes)) {
    if (err_out) *err_out = "failed to parse entity voice ref: " + json_path;
    return false;
  }
  const std::string key = to_lower_ascii(entity);
  // Takes from an earlier registration that this file no longer has are not kept.
  const std::string takes_of = key + ":";
  for (auto it = refs_.begin(); it != refs_.end();) {
    it = it->first.rfind(takes_of, 0) == 0 ? refs_.erase(it) : std::next(it);
  }
  refs_[key] = std::move(spec);
  for (auto& [name, take] : takes) refs_[key + ":" + to_lower_ascii(name)] = std::move(take);
  return true;
}

bool Drama3PromptBuilder::has_ref(const std::string& entity) const {
  return refs_.find(to_lower_ascii(entity)) != refs_.end();
}

std::vector<std::string> Drama3PromptBuilder::entities() const {
  std::vector<std::string> out;
  out.reserve(refs_.size());
  for (const auto& [k, _] : refs_) out.push_back(k);
  std::sort(out.begin(), out.end());
  return out;
}

void Drama3PromptBuilder::encode_bpe_piece(std::string_view utf8_piece,
                                           std::vector<std::uint32_t>& out) const {
  std::vector<std::string> syms;
  syms.reserve(utf8_piece.size());
  for (unsigned char b : utf8_piece) {
    syms.push_back(byte_to_utf8_[b]);
  }
  std::string key;
  while (syms.size() >= 2) {
    std::uint32_t best_rank = std::numeric_limits<std::uint32_t>::max();
    std::size_t best_idx = std::string::npos;
    for (std::size_t i = 0; i + 1 < syms.size(); ++i) {
      key.clear();
      key.append(syms[i]);
      key.push_back('\x01');
      key.append(syms[i + 1]);
      auto it = merge_ranks_.find(key);
      if (it != merge_ranks_.end() && it->second < best_rank) {
        best_rank = it->second;
        best_idx = i;
      }
    }
    if (best_idx == std::string::npos) break;
    syms[best_idx].append(syms[best_idx + 1]);
    syms.erase(syms.begin() + static_cast<std::ptrdiff_t>(best_idx + 1));
  }
  for (const std::string& s : syms) {
    auto it = vocab_.find(s);
    if (it != vocab_.end()) out.push_back(it->second);
  }
}

std::vector<std::uint32_t> Drama3PromptBuilder::encode(std::string_view text) const {
  std::vector<std::uint32_t> ids;
  ids.reserve(text.size() / 2 + 16);
  std::size_t pos = 0;
  std::size_t plain_start = 0;

  auto flush_plain = [&](std::size_t end_pos) {
    if (end_pos <= plain_start) return;
    for (std::string_view piece : pretokenize_qwen(text.substr(plain_start, end_pos - plain_start))) {
      encode_bpe_piece(piece, ids);
    }
  };

  while (pos < text.size()) {
    if (text[pos] == '<') {
      bool matched = false;
      for (const auto& [tok, id] : added_tokens_) {
        if (text.substr(pos, tok.size()) == tok) {
          flush_plain(pos);
          ids.push_back(id);
          pos += tok.size();
          plain_start = pos;
          matched = true;
          break;
        }
      }
      if (matched) continue;
    }
    ++pos;
  }
  flush_plain(text.size());
  return ids;
}

void Drama3PromptBuilder::push_text_rows(std::string_view text,
                                         std::vector<std::array<std::uint32_t, 11>>& rows) const {
  for (std::uint32_t id : encode(text)) {
    std::array<std::uint32_t, 11> row{};
    row[0] = id;
    rows.push_back(row);
  }
}

bool Drama3PromptBuilder::build_prompt(std::string_view entity, std::string_view text,
                                       std::vector<std::array<std::uint32_t, 11>>& out_frames,
                                       std::string* err_out,
                                       std::size_t* prefix_len_out) const {
  std::vector<std::string> refs;
  if (!entity.empty()) refs.emplace_back(entity);
  return build_prompt_ex(refs, nullptr, text, out_frames, err_out, prefix_len_out);
}

bool Drama3PromptBuilder::build_prompt_ex(const std::vector<std::string>& ref_entities,
                                          const std::vector<Drama3ConvTurn>* history,
                                          std::string_view text,
                                          std::vector<std::array<std::uint32_t, 11>>& out_frames,
                                          std::string* err_out,
                                          std::size_t* prefix_len_out) const {
  if (prefix_len_out) *prefix_len_out = 0;
  while (!text.empty() && std::isspace(static_cast<unsigned char>(text.front())))
    text.remove_prefix(1);
  while (!text.empty() && std::isspace(static_cast<unsigned char>(text.back())))
    text.remove_suffix(1);
  if (text.empty()) {
    if (err_out) *err_out = "TTS text must not be empty";
    return false;
  }

  auto with_speaker = [](std::string_view t) -> std::string {
    while (!t.empty() && std::isspace(static_cast<unsigned char>(t.front()))) t.remove_prefix(1);
    if (t.rfind("<|speaker:", 0) == 0) return std::string(t);
    return "<|speaker:0|> " + std::string(t);
  };

  std::vector<const VoiceRefSpec*> resolved_refs;
  resolved_refs.reserve(ref_entities.size());
  for (const std::string& ent : ref_entities) {
    if (ent.empty()) continue;
    auto it = refs_.find(to_lower_ascii(ent));
    if (it != refs_.end()) resolved_refs.push_back(&it->second);
  }

  out_frames.clear();
  out_frames.reserve(512);
  push_text_rows("<|im_start|>system\n", out_frames);

  if (!resolved_refs.empty()) {
    push_text_rows("convert the provided text to speech reference to the following:", out_frames);
    for (std::size_t ri = 0; ri < resolved_refs.size(); ++ri) {
      const VoiceRefSpec& vr = *resolved_refs[ri];
      push_text_rows("\n\n[Reference " + std::to_string(ri + 1) + "]\nText: " +
                         with_speaker(vr.transcript) + "\nSpeech: ",
                     out_frames);
      for (std::size_t t = 0; t < vr.num_frames; ++t) {
        std::array<std::uint32_t, 11> row{};
        row[0] = semantic_begin_id_ + vr.codes[0][t];
        for (int cb = 0; cb < 10; ++cb) row[1 + cb] = vr.codes[cb][t];
        out_frames.push_back(row);
      }
    }
  } else {
    push_text_rows("convert the provided text to speech", out_frames);
  }

  push_text_rows("<|im_end|>\n<|im_start|>user\n", out_frames);
  // Every row up to `prefix_end - 1` (and `out_frames[prefix_end - 1]` itself, used as `next_f[prefix_end - 2]`)
  // is 100% invariant across all utterances and conversation turns for this reference set.
  if (prefix_len_out && out_frames.size() >= 3) {
    *prefix_len_out = out_frames.size() - 1;
  }

  // Multi-turn conversational audio continuation (native Drama 3 multi-turn VQ history):
  // preserves pitch floor, vocal tract posture, breath rhythm, and emotional trajectory across turns.
  if (history != nullptr) {
    for (const auto& turn : *history) {
      if (turn.text.empty() || turn.frames.empty()) continue;
      push_text_rows(with_speaker(turn.text), out_frames);
      push_text_rows("<|im_end|>\n<|im_start|>assistant\n<|voice|>", out_frames);
      out_frames.insert(out_frames.end(), turn.frames.begin(), turn.frames.end());
      push_text_rows("<|im_end|>\n<|im_start|>user\n", out_frames);
    }
  }

  push_text_rows(with_speaker(text), out_frames);
  push_text_rows("<|im_end|>\n<|im_start|>assistant\n<|voice|>", out_frames);
  return true;
}

bool Drama3PromptBuilder::build_unconditioned_prompt(
    std::string_view text, std::vector<std::array<std::uint32_t, 11>>& out_frames,
    std::string* err_out) const {
  return build_prompt("", text, out_frames, err_out, nullptr);
}

}  // namespace glitter
