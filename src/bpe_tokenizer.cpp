// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 Enntity Labs
#include "glitter/bpe_tokenizer.hpp"

#include <algorithm>
#include <atomic>
#include <cctype>
#include <fstream>
#include <limits>
#include <sstream>

namespace glitter {

namespace {

std::atomic<std::uint64_t> g_bpe_gen{1};

std::string slurp_file(const std::string& path) {
  std::ifstream ifs(path, std::ios::binary | std::ios::ate);
  if (!ifs) return {};
  const auto sz = ifs.tellg();
  if (sz <= 0) return {};
  std::string out(static_cast<std::size_t>(sz), '\0');
  ifs.seekg(0, std::ios::beg);
  if (!ifs.read(out.data(), sz)) return {};
  return out;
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

void build_gpt2_byte_maps(std::array<std::string, 256>& b2u,
                          std::unordered_map<std::string, std::uint8_t>& u2b) {
  bool printable[256]{};
  for (int b = 33; b <= 126; ++b) printable[b] = true;
  for (int b = 161; b <= 172; ++b) printable[b] = true;
  for (int b = 174; b <= 255; ++b) printable[b] = true;
  u2b.clear();
  u2b.reserve(512);
  int next_cp = 256;
  for (int b = 0; b < 256; ++b) {
    b2u[b].clear();
    const std::uint32_t cp =
        printable[b] ? static_cast<std::uint32_t>(b) : static_cast<std::uint32_t>(next_cp++);
    append_utf8(b2u[b], cp);
    u2b.emplace(b2u[b], static_cast<std::uint8_t>(b));
  }
}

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
      std::string tmp;
      parse_string(tmp);
    } else if (*p == '{') {
      ++p;
      int depth = 1;
      bool in_str = false;
      while (p < end && depth > 0) {
        char c = *p++;
        if (in_str) {
          if (c == '\\' && p < end) ++p;
          else if (c == '"') in_str = false;
        } else {
          if (c == '"') in_str = true;
          else if (c == '{') ++depth;
          else if (c == '}') --depth;
        }
      }
    } else if (*p == '[') {
      ++p;
      int depth = 1;
      bool in_str = false;
      while (p < end && depth > 0) {
        char c = *p++;
        if (in_str) {
          if (c == '\\' && p < end) ++p;
          else if (c == '"') in_str = false;
        } else {
          if (c == '"') in_str = true;
          else if (c == '[') ++depth;
          else if (c == ']') --depth;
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

struct CpSpan {
  std::uint32_t cp;
  std::size_t off;
  std::size_t len;
};

std::vector<CpSpan> decode_utf8(std::string_view s) {
  std::vector<CpSpan> out;
  out.reserve(s.size());
  std::size_t i = 0;
  while (i < s.size()) {
    const unsigned char c = static_cast<unsigned char>(s[i]);
    std::uint32_t cp = c;
    std::size_t n = 1;
    if ((c & 0xE0) == 0xC0 && i + 1 < s.size()) {
      cp = ((c & 0x1Fu) << 6) | (static_cast<unsigned char>(s[i + 1]) & 0x3Fu);
      n = 2;
    } else if ((c & 0xF0) == 0xE0 && i + 2 < s.size()) {
      cp = ((c & 0x0Fu) << 12) | ((static_cast<unsigned char>(s[i + 1]) & 0x3Fu) << 6) |
           (static_cast<unsigned char>(s[i + 2]) & 0x3Fu);
      n = 3;
    } else if ((c & 0xF8) == 0xF0 && i + 3 < s.size()) {
      cp = ((c & 0x07u) << 18) | ((static_cast<unsigned char>(s[i + 1]) & 0x3Fu) << 12) |
           ((static_cast<unsigned char>(s[i + 2]) & 0x3Fu) << 6) |
           (static_cast<unsigned char>(s[i + 3]) & 0x3Fu);
      n = 4;
    }
    out.push_back(CpSpan{cp, i, n});
    i += n;
  }
  return out;
}

bool is_nl(std::uint32_t cp) { return cp == '\n' || cp == '\r'; }

bool is_ws(std::uint32_t cp) {
  return cp == ' ' || cp == '\t' || cp == '\n' || cp == '\r' || cp == '\f' || cp == '\v' ||
         cp == 0xA0 || (cp >= 0x2000 && cp <= 0x200A) || cp == 0x3000;
}

bool is_digit(std::uint32_t cp) { return cp >= '0' && cp <= '9'; }

bool is_upper(std::uint32_t cp) {
  if (cp >= 'A' && cp <= 'Z') return true;
  if (cp >= 0xC0 && cp <= 0xD6) return true;
  if (cp >= 0xD8 && cp <= 0xDE) return true;
  return false;
}

bool is_lower(std::uint32_t cp) {
  if (cp >= 'a' && cp <= 'z') return true;
  if (cp >= 0xDF && cp <= 0xF6) return true;
  if (cp >= 0xF8 && cp <= 0xFF) return true;
  return false;
}

bool is_mark(std::uint32_t cp) {
  return (cp >= 0x0300 && cp <= 0x036F) || (cp >= 0xFE00 && cp <= 0xFE0F);
}

bool is_letter_or_other_alpha(std::uint32_t cp) {
  if (is_upper(cp) || is_lower(cp)) return true;
  if (cp >= 0x100 && cp <= 0x02AF) return true;
  if (cp >= 0x0370 && cp <= 0x1FFF) return true;
  if (cp >= 0x3040 && cp <= 0x9FFF) return true;
  if (cp >= 0xAC00 && cp <= 0xD7AF) return true;
  return false;
}

bool is_letter(std::uint32_t cp) { return is_letter_or_other_alpha(cp) || is_mark(cp); }

// Returns length in codepoints of an English contraction `'s|'t|'re|'ve|'m|'ll|'d` at `pos` (0 if none).
std::size_t match_contraction(const std::vector<CpSpan>& cps, std::size_t pos) {
  if (pos + 1 >= cps.size() || cps[pos].cp != '\'') return 0;
  auto lc = [](std::uint32_t c) -> std::uint32_t {
    return (c >= 'A' && c <= 'Z') ? (c - 'A' + 'a') : c;
  };
  const std::uint32_t c1 = lc(cps[pos + 1].cp);
  if (c1 == 's' || c1 == 't' || c1 == 'm' || c1 == 'd') return 2;
  if (pos + 2 < cps.size()) {
    const std::uint32_t c2 = lc(cps[pos + 2].cp);
    if ((c1 == 'r' && c2 == 'e') || (c1 == 'v' && c2 == 'e') || (c1 == 'l' && c2 == 'l')) return 3;
  }
  return 0;
}

}  // namespace

bool BpeTokenizer::load(const std::string& tokenizer_json_path, std::string* err_out) {
  const std::string raw = slurp_file(tokenizer_json_path);
  if (raw.empty()) {
    if (err_out) *err_out = "failed to read tokenizer.json: " + tokenizer_json_path;
    return false;
  }

  build_gpt2_byte_maps(byte_to_utf8_, utf8_to_byte_);
  vocab_.clear();
  id_to_token_.clear();
  is_special_id_.clear();
  special_tokens_.clear();
  merge_pair_ranks_.clear();
  added_tokens_.clear();
  byte_to_id_.fill(0xFFFFFFFFu);
  cache_gen_ = g_bpe_gen.fetch_add(1, std::memory_order_relaxed);
  mode_ = PreTokenizerMode::Qwen;

  // Detect o200k pretokenizer signature (`\p{N}{1,3}` / `[\p{Lu}\p{Lt}`)
  if (raw.find("\\p{N}{1,3}") != std::string::npos ||
      raw.find("\\\\p{N}{1,3}") != std::string::npos) {
    mode_ = PreTokenizerMode::O200k;
  }

  JsonCursor cur{raw.data(), raw.data() + raw.size()};
  if (!cur.consume('{')) {
    if (err_out) *err_out = "invalid tokenizer.json root object";
    return false;
  }

  std::uint32_t max_id = 0;
  std::vector<std::pair<std::uint32_t, std::string>> all_tokens;
  std::vector<std::uint32_t> special_ids;
  std::vector<std::pair<std::string, std::string>> deferred_merges;
  std::uint32_t next_rank = 0;
  std::string merged_tmp;
  merged_tmp.reserve(128);

  auto add_merge = [&](const std::string& a, const std::string& b, std::uint32_t rank) {
    auto ita = vocab_.find(a);
    if (ita == vocab_.end()) return;
    auto itb = vocab_.find(b);
    if (itb == vocab_.end()) return;
    merged_tmp.clear();
    merged_tmp.append(a);
    merged_tmp.append(b);
    auto itm = vocab_.find(merged_tmp);
    if (itm == vocab_.end()) return;
    const std::uint64_t pk =
        (static_cast<std::uint64_t>(ita->second) << 32) | static_cast<std::uint64_t>(itb->second);
    merge_pair_ranks_.emplace(pk, MergeEntry{rank, itm->second});
  };

  while (cur.p < cur.end) {
    cur.skip_ws();
    if (cur.consume('}')) break;
    std::string key;
    if (!cur.parse_string(key) || !cur.consume(':')) break;

    if (key == "added_tokens") {
      if (cur.consume('[')) {
        while (cur.p < cur.end) {
          cur.skip_ws();
          if (cur.consume(']')) break;
          if (cur.consume('{')) {
            std::string content;
            std::uint64_t id = 0;
            bool has_id = false;
            bool special = false;
            while (cur.p < cur.end) {
              cur.skip_ws();
              if (cur.consume('}')) break;
              std::string ak;
              if (!cur.parse_string(ak) || !cur.consume(':')) break;
              if (ak == "content") {
                cur.parse_string(content);
              } else if (ak == "id") {
                has_id = cur.parse_uint(id);
              } else if (ak == "special") {
                cur.skip_ws();
                if (cur.p + 4 <= cur.end && std::string_view(cur.p, 4) == "true") special = true;
                cur.skip_value();
              } else {
                cur.skip_value();
              }
              cur.consume(',');
            }
            if (has_id && !content.empty()) {
              const auto tid = static_cast<std::uint32_t>(id);
              added_tokens_.emplace_back(content, tid);
              vocab_[content] = tid;
              all_tokens.emplace_back(tid, content);
              if (special) {
                special_ids.push_back(tid);
                special_tokens_.push_back(content);
              }
              if (tid > max_id) max_id = tid;
            }
          } else {
            cur.skip_value();
          }
          cur.consume(',');
        }
      }
    } else if (key == "model") {
      if (cur.consume('{')) {
        while (cur.p < cur.end) {
          cur.skip_ws();
          if (cur.consume('}')) break;
          std::string mk;
          if (!cur.parse_string(mk) || !cur.consume(':')) break;
          if (mk == "vocab") {
            if (cur.consume('{')) {
              vocab_.reserve(260000);
              all_tokens.reserve(260000);
              while (cur.p < cur.end) {
                cur.skip_ws();
                if (cur.consume('}')) break;
                std::string tok;
                std::uint64_t id = 0;
                if (!cur.parse_string(tok) || !cur.consume(':') || !cur.parse_uint(id)) break;
                const auto tid = static_cast<std::uint32_t>(id);
                vocab_.emplace(tok, tid);
                all_tokens.emplace_back(tid, std::move(tok));
                if (tid > max_id) max_id = tid;
                cur.consume(',');
              }
            }
          } else if (mk == "merges") {
            if (cur.consume('[')) {
              merge_pair_ranks_.reserve(450000);
              std::string a, b;
              while (cur.p < cur.end) {
                cur.skip_ws();
                if (cur.consume(']')) break;
                if (cur.p < cur.end && *cur.p == '"') {
                  std::string m;
                  if (!cur.parse_string(m)) break;
                  const std::size_t sp = m.find(' ');
                  if (sp != std::string::npos) {
                    a.assign(m.data(), sp);
                    b.assign(m.data() + sp + 1, m.size() - sp - 1);
                    if (vocab_.size() > added_tokens_.size()) {
                      add_merge(a, b, next_rank++);
                    } else {
                      deferred_merges.emplace_back(a, b);
                      ++next_rank;
                    }
                  }
                } else if (cur.consume('[')) {
                  if (!cur.parse_string(a) || !cur.consume(',') || !cur.parse_string(b) ||
                      !cur.consume(']')) {
                    break;
                  }
                  if (vocab_.size() > added_tokens_.size()) {
                    add_merge(a, b, next_rank++);
                  } else {
                    deferred_merges.emplace_back(a, b);
                    ++next_rank;
                  }
                } else {
                  cur.skip_value();
                }
                cur.consume(',');
              }
            }
          } else {
            cur.skip_value();
          }
          cur.consume(',');
        }
      }
    } else {
      cur.skip_value();
    }
    cur.consume(',');
  }

  if (vocab_.empty()) {
    if (err_out) *err_out = "empty vocab in tokenizer.json: " + tokenizer_json_path;
    return false;
  }

  if (!deferred_merges.empty()) {
    merge_pair_ranks_.reserve(deferred_merges.size());
    for (std::uint32_t r = 0; r < static_cast<std::uint32_t>(deferred_merges.size()); ++r) {
      add_merge(deferred_merges[r].first, deferred_merges[r].second, r);
    }
  }

  for (int b = 0; b < 256; ++b) {
    auto it = vocab_.find(byte_to_utf8_[b]);
    if (it != vocab_.end()) byte_to_id_[b] = it->second;
  }

  id_to_token_.assign(static_cast<std::size_t>(max_id) + 1, {});
  is_special_id_.assign(static_cast<std::size_t>(max_id) + 1, 0);
  for (auto& [tid, tok] : all_tokens) {
    if (tid < id_to_token_.size() && id_to_token_[tid].empty()) {
      id_to_token_[tid] = std::move(tok);
    }
  }
  for (std::uint32_t sid : special_ids) {
    if (sid < is_special_id_.size()) is_special_id_[sid] = 1;
  }

  std::sort(added_tokens_.begin(), added_tokens_.end(),
            [](const auto& a, const auto& b) { return a.first.size() > b.first.size(); });
  std::sort(special_tokens_.begin(), special_tokens_.end());
  special_tokens_.erase(std::unique(special_tokens_.begin(), special_tokens_.end()),
                        special_tokens_.end());
  return true;
}

bool BpeTokenizer::id_for_token(std::string_view tok, std::uint32_t& out_id) const {
  auto it = vocab_.find(std::string(tok));
  if (it == vocab_.end()) return false;
  out_id = it->second;
  return true;
}

void BpeTokenizer::encode_bpe_piece(std::string_view utf8_piece, std::size_t base_off,
                                    std::vector<TokenSpan>& out) const {
  if (utf8_piece.empty()) return;

  // Lock-free per-thread BPE piece cache (short pieces <= 64 bytes)
  struct RelSpan {
    std::uint32_t id;
    std::uint16_t start;
    std::uint16_t end;
  };
  struct PieceCache {
    std::uint64_t gen{0};
    std::unordered_map<std::string, std::vector<RelSpan>> map;
  };
  thread_local PieceCache tls_cache;
  if (tls_cache.gen != cache_gen_) {
    tls_cache.map.clear();
    tls_cache.gen = cache_gen_;
  }
  const bool cacheable = (utf8_piece.size() <= 64u);
  if (cacheable) {
    // Small-string lookup
    auto it = tls_cache.map.find(std::string(utf8_piece));
    if (it != tls_cache.map.end()) {
      for (const auto& rs : it->second) {
        out.push_back(TokenSpan{rs.id, base_off + rs.start, base_off + rs.end});
      }
      return;
    }
  }

  struct Sym {
    std::uint32_t id;
    std::size_t byte_start;
    std::size_t byte_end;
  };
  std::vector<Sym> syms;
  syms.reserve(utf8_piece.size());
  for (std::size_t i = 0; i < utf8_piece.size(); ++i) {
    const unsigned char b = static_cast<unsigned char>(utf8_piece[i]);
    syms.push_back(Sym{byte_to_id_[b], i, i + 1});
  }

  while (syms.size() > 1) {
    std::uint32_t best_rank = std::numeric_limits<std::uint32_t>::max();
    std::uint32_t best_merged = 0;
    std::size_t best_idx = std::string::npos;
    for (std::size_t i = 0; i + 1 < syms.size(); ++i) {
      const std::uint64_t pk = (static_cast<std::uint64_t>(syms[i].id) << 32) |
                               static_cast<std::uint64_t>(syms[i + 1].id);
      auto it = merge_pair_ranks_.find(pk);
      if (it != merge_pair_ranks_.end() && it->second.rank < best_rank) {
        best_rank = it->second.rank;
        best_merged = it->second.merged_id;
        best_idx = i;
      }
    }
    if (best_idx == std::string::npos) break;

    const std::uint32_t left = syms[best_idx].id;
    const std::uint32_t right = syms[best_idx + 1].id;
    std::size_t w = 0;
    std::size_t i = 0;
    while (i < syms.size()) {
      if (i + 1 < syms.size() && syms[i].id == left && syms[i + 1].id == right) {
        syms[w++] = Sym{best_merged, syms[i].byte_start, syms[i + 1].byte_end};
        i += 2;
      } else {
        syms[w++] = syms[i++];
      }
    }
    syms.resize(w);
  }

  if (cacheable) {
    if (tls_cache.map.size() >= 32768u) tls_cache.map.clear();
    std::vector<RelSpan> cached;
    cached.reserve(syms.size());
    for (const auto& sym : syms) {
      if (sym.id != 0xFFFFFFFFu) {
        cached.push_back(RelSpan{sym.id, static_cast<std::uint16_t>(sym.byte_start),
                                 static_cast<std::uint16_t>(sym.byte_end)});
        out.push_back(TokenSpan{sym.id, base_off + sym.byte_start, base_off + sym.byte_end});
      }
    }
    tls_cache.map.emplace(std::string(utf8_piece), std::move(cached));
  } else {
    for (const auto& sym : syms) {
      if (sym.id != 0xFFFFFFFFu) {
        out.push_back(TokenSpan{sym.id, base_off + sym.byte_start, base_off + sym.byte_end});
      }
    }
  }
}

void BpeTokenizer::pretokenize_qwen(std::string_view text, std::size_t base_off,
                                    std::vector<TokenSpan>& out) const {
  const auto cps = decode_utf8(text);
  const std::size_t n = cps.size();
  std::size_t i = 0;
  auto emit = [&](std::size_t a, std::size_t b) {
    const std::size_t s = cps[a].off;
    const std::size_t e = cps[b - 1].off + cps[b - 1].len;
    encode_bpe_piece(text.substr(s, e - s), base_off + s, out);
  };

  while (i < n) {
    // 1. (?i:'s|'t|'re|'ve|'m|'ll|'d)
    if (std::size_t cl = match_contraction(cps, i); cl > 0) {
      emit(i, i + cl);
      i += cl;
      continue;
    }
    // 2. [^\r\n\p{L}\p{N}]?[\p{L}\p{M}]+
    if (is_letter(cps[i].cp)) {
      std::size_t j = i + 1;
      while (j < n && is_letter(cps[j].cp)) ++j;
      emit(i, j);
      i = j;
      continue;
    }
    if (!is_nl(cps[i].cp) && !is_digit(cps[i].cp) && i + 1 < n && is_letter(cps[i + 1].cp)) {
      std::size_t j = i + 2;
      while (j < n && is_letter(cps[j].cp)) ++j;
      emit(i, j);
      i = j;
      continue;
    }
    // 3. \p{N} (single digit)
    if (is_digit(cps[i].cp)) {
      emit(i, i + 1);
      ++i;
      continue;
    }
    // 4.  ?[^\s\p{L}\p{M}\p{N}]+[\r\n]*
    if (!is_ws(cps[i].cp) || (cps[i].cp == ' ' && i + 1 < n && !is_ws(cps[i + 1].cp) &&
                              !is_letter(cps[i + 1].cp) && !is_digit(cps[i + 1].cp))) {
      std::size_t j = (cps[i].cp == ' ') ? (i + 1) : i;
      while (j < n && !is_ws(cps[j].cp) && !is_letter(cps[j].cp) && !is_digit(cps[j].cp)) ++j;
      if (j > ((cps[i].cp == ' ') ? (i + 1) : i)) {
        while (j < n && is_nl(cps[j].cp)) ++j;
        emit(i, j);
        i = j;
        continue;
      }
    }
    // 5. \s*[\r\n]+ | \s+(?!\S) | \s+
    if (is_ws(cps[i].cp)) {
      std::size_t j = i;
      std::size_t last_nl = std::string::npos;
      while (j < n && is_ws(cps[j].cp)) {
        if (is_nl(cps[j].cp)) last_nl = j;
        ++j;
      }
      if (last_nl != std::string::npos) {
        emit(i, last_nl + 1);
        i = last_nl + 1;
      } else if (j < n && j > i + 1) {
        // \s+(?!\S) leaves final space for next non-ws token
        emit(i, j - 1);
        i = j - 1;
      } else {
        emit(i, j);
        i = j;
      }
      continue;
    }
    emit(i, i + 1);
    ++i;
  }
}

void BpeTokenizer::pretokenize_o200k(std::string_view text, std::size_t base_off,
                                     std::vector<TokenSpan>& out) const {
  const auto cps = decode_utf8(text);
  const std::size_t n = cps.size();
  std::size_t i = 0;
  auto emit = [&](std::size_t a, std::size_t b) {
    const std::size_t s = cps[a].off;
    const std::size_t e = cps[b - 1].off + cps[b - 1].len;
    encode_bpe_piece(text.substr(s, e - s), base_off + s, out);
  };

  auto is_upper_side = [](std::uint32_t cp) {
    return is_upper(cp) || is_mark(cp) || (is_letter_or_other_alpha(cp) && !is_lower(cp));
  };
  auto is_lower_side = [](std::uint32_t cp) {
    return is_lower(cp) || is_mark(cp) || (is_letter_or_other_alpha(cp) && !is_upper(cp));
  };

  while (i < n) {
    // 1 & 2. [^\r\n\p{L}\p{N}]? + (Upper* Lower+ | Upper+ Lower*) + optional contraction
    const bool has_prefix = (!is_nl(cps[i].cp) && !is_letter(cps[i].cp) && !is_digit(cps[i].cp));
    const std::size_t ls = has_prefix ? (i + 1) : i;
    if (ls < n && is_letter(cps[ls].cp)) {
      std::size_t j = ls;
      while (j < n && is_upper_side(cps[j].cp)) ++j;
      if (j < n && is_lower_side(cps[j].cp)) {
        // Branch 1: Upper* Lower+
        while (j < n && is_lower_side(cps[j].cp)) ++j;
      }
      if (j > ls) {
        if (std::size_t cl = match_contraction(cps, j); cl > 0) j += cl;
        emit(i, j);
        i = j;
        continue;
      }
    }
    // 3. \p{N}{1,3}
    if (is_digit(cps[i].cp)) {
      std::size_t j = i + 1;
      while (j < n && j < i + 3 && is_digit(cps[j].cp)) ++j;
      emit(i, j);
      i = j;
      continue;
    }
    // 4.  ?[^\s\p{L}\p{N}]+[\r\n/]*
    if (!is_ws(cps[i].cp) || (cps[i].cp == ' ' && i + 1 < n && !is_ws(cps[i + 1].cp) &&
                              !is_letter(cps[i + 1].cp) && !is_digit(cps[i + 1].cp))) {
      std::size_t j = (cps[i].cp == ' ') ? (i + 1) : i;
      while (j < n && !is_ws(cps[j].cp) && !is_letter(cps[j].cp) && !is_digit(cps[j].cp)) ++j;
      if (j > ((cps[i].cp == ' ') ? (i + 1) : i)) {
        while (j < n && (is_nl(cps[j].cp) || cps[j].cp == '/')) ++j;
        emit(i, j);
        i = j;
        continue;
      }
    }
    // 5. \s*[\r\n]+ | \s+(?!\S) | \s+
    if (is_ws(cps[i].cp)) {
      std::size_t j = i;
      std::size_t last_nl = std::string::npos;
      while (j < n && is_ws(cps[j].cp)) {
        if (is_nl(cps[j].cp)) last_nl = j;
        ++j;
      }
      if (last_nl != std::string::npos) {
        emit(i, last_nl + 1);
        i = last_nl + 1;
      } else if (j < n && j > i + 1) {
        emit(i, j - 1);
        i = j - 1;
      } else {
        emit(i, j);
        i = j;
      }
      continue;
    }
    emit(i, i + 1);
    ++i;
  }
}

std::vector<BpeTokenizer::TokenSpan> BpeTokenizer::encode_with_offsets(std::string_view text,
                                                                       bool parse_special) const {
  std::vector<TokenSpan> out;
  out.reserve(text.size() / 3 + 16);

  auto run_plain = [&](std::string_view chunk, std::size_t off) {
    if (chunk.empty()) return;
    if (mode_ == PreTokenizerMode::O200k) {
      pretokenize_o200k(chunk, off, out);
    } else {
      pretokenize_qwen(chunk, off, out);
    }
  };

  if (!parse_special || added_tokens_.empty()) {
    run_plain(text, 0);
    return out;
  }

  std::size_t pos = 0;
  std::size_t plain_start = 0;
  while (pos < text.size()) {
    bool matched = false;
    // Fast-path check: almost all special tokens start with '<' or '['
    const char ch = text[pos];
    if (ch == '<' || ch == '[') {
      for (const auto& [tok, tid] : added_tokens_) {
        if (pos + tok.size() <= text.size() && text.substr(pos, tok.size()) == tok) {
          if (pos > plain_start) {
            run_plain(text.substr(plain_start, pos - plain_start), plain_start);
          }
          out.push_back(TokenSpan{tid, pos, pos + tok.size()});
          pos += tok.size();
          plain_start = pos;
          matched = true;
          break;
        }
      }
    }
    if (!matched) ++pos;
  }
  if (plain_start < text.size()) {
    run_plain(text.substr(plain_start), plain_start);
  }
  return out;
}

std::vector<std::uint32_t> BpeTokenizer::encode(std::string_view text, bool parse_special) const {
  const auto spans = encode_with_offsets(text, parse_special);
  std::vector<std::uint32_t> ids;
  ids.reserve(spans.size());
  for (const auto& sp : spans) ids.push_back(sp.id);
  return ids;
}

std::string BpeTokenizer::decode_token(std::uint32_t id, bool skip_special) const {
  if (id >= id_to_token_.size()) return {};
  if (skip_special && is_special_id_[id]) return {};
  const std::string& tok = id_to_token_[id];
  if (is_special_id_[id]) return tok;

  std::string out;
  out.reserve(tok.size());
  const auto cps = decode_utf8(tok);
  for (const auto& c : cps) {
    const std::string sub = tok.substr(c.off, c.len);
    auto it = utf8_to_byte_.find(sub);
    if (it != utf8_to_byte_.end()) {
      out.push_back(static_cast<char>(it->second));
    } else {
      out.append(sub);
    }
  }
  return out;
}

std::string BpeTokenizer::decode(const std::vector<std::uint32_t>& ids, bool skip_special) const {
  std::string out;
  out.reserve(ids.size() * 4);
  for (std::uint32_t id : ids) {
    out.append(decode_token(id, skip_special));
  }
  return out;
}

}  // namespace glitter
