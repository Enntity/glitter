#include "qwen4_tokenizer.hpp"

#include <algorithm>
#include <atomic>
#include <cctype>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <limits>
#include <sstream>

namespace glitter::sparkqwen {

namespace {

std::atomic<std::uint64_t> g_qwen4_tok_gen{1};

bool base64_decode_line(std::string_view b64, std::string& out) {
  static constexpr int kDec[256] = {
      -1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,
      -1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,
      -1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,62,-1,-1,-1,63,
      52,53,54,55,56,57,58,59,60,61,-1,-1,-1,-2,-1,-1,
      -1, 0, 1, 2, 3, 4, 5, 6, 7, 8, 9,10,11,12,13,14,
      15,16,17,18,19,20,21,22,23,24,25,-1,-1,-1,-1,-1,
      -1,26,27,28,29,30,31,32,33,34,35,36,37,38,39,40,
      41,42,43,44,45,46,47,48,49,50,51,-1,-1,-1,-1,-1,
      -1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,
      -1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,
      -1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,
      -1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,
      -1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,
      -1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,
      -1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,
      -1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,
  };
  out.clear();
  out.reserve((b64.size() * 3) / 4 + 1);
  int val = 0;
  int bits = -8;
  for (unsigned char c : b64) {
    const int d = kDec[c];
    if (d == -2) break;  // '=' padding
    if (d < 0) return false;
    val = (val << 6) | d;
    bits += 6;
    if (bits >= 0) {
      out.push_back(static_cast<char>((val >> bits) & 0xFF));
      bits -= 8;
    }
  }
  return true;
}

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

bool is_mark(std::uint32_t cp) {
  return (cp >= 0x0300 && cp <= 0x036F) || (cp >= 0xFE00 && cp <= 0xFE0F);
}

bool is_letter_or_mark(std::uint32_t cp) {
  if ((cp >= 'A' && cp <= 'Z') || (cp >= 'a' && cp <= 'z')) return true;
  if (cp >= 0xC0 && cp <= 0x2AF && cp != 0xD7 && cp != 0xF7) return true;
  if (cp >= 0x0370 && cp <= 0x1FFF) return true;
  if (cp >= 0x3040 && cp <= 0x9FFF) return true;
  if (cp >= 0xAC00 && cp <= 0xD7AF) return true;
  return is_mark(cp);
}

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

// Parse `"added_tokens_decoder": { "248044": { "content": "<|endoftext|>", "special": true }, ... }`
void parse_added_tokens_decoder(std::string_view cfg_json,
                                std::vector<std::tuple<std::uint32_t, std::string, bool>>& out) {
  const std::size_t kpos = cfg_json.find("\"added_tokens_decoder\"");
  if (kpos == std::string_view::npos) return;
  const std::size_t lb = cfg_json.find('{', kpos + 22);
  if (lb == std::string_view::npos) return;

  std::size_t p = lb + 1;
  auto skip_ws = [&]() {
    while (p < cfg_json.size() && std::isspace(static_cast<unsigned char>(cfg_json[p]))) ++p;
  };
  auto parse_str = [&](std::string& s) -> bool {
    skip_ws();
    if (p >= cfg_json.size() || cfg_json[p] != '"') return false;
    ++p;
    s.clear();
    while (p < cfg_json.size()) {
      char c = cfg_json[p++];
      if (c == '"') return true;
      if (c == '\\' && p < cfg_json.size()) {
        char e = cfg_json[p++];
        switch (e) {
          case '"': s.push_back('"'); break;
          case '\\': s.push_back('\\'); break;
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

  while (p < cfg_json.size()) {
    skip_ws();
    if (p >= cfg_json.size() || cfg_json[p] == '}') break;
    std::string id_str;
    if (!parse_str(id_str)) break;
    skip_ws();
    if (p >= cfg_json.size() || cfg_json[p] != ':') break;
    ++p;
    skip_ws();
    if (p >= cfg_json.size() || cfg_json[p] != '{') break;
    ++p;
    std::string content;
    bool is_special = true;
    int depth = 1;
    while (p < cfg_json.size() && depth > 0) {
      skip_ws();
      if (p >= cfg_json.size()) break;
      if (cfg_json[p] == '}') {
        ++p;
        --depth;
        break;
      }
      std::string k;
      if (!parse_str(k)) break;
      skip_ws();
      if (p >= cfg_json.size() || cfg_json[p] != ':') break;
      ++p;
      skip_ws();
      if (k == "content") {
        (void)parse_str(content);
      } else if (k == "special") {
        if (cfg_json.substr(p, 4) == "true") {
          is_special = true;
          p += 4;
        } else if (cfg_json.substr(p, 5) == "false") {
          is_special = false;
          p += 5;
        }
      } else if (cfg_json[p] == '"') {
        std::string dummy;
        (void)parse_str(dummy);
      } else {
        while (p < cfg_json.size() && cfg_json[p] != ',' && cfg_json[p] != '}') ++p;
      }
      skip_ws();
      if (p < cfg_json.size() && cfg_json[p] == ',') ++p;
    }
    if (!id_str.empty() && !content.empty()) {
      const auto tid = static_cast<std::uint32_t>(std::strtoul(id_str.c_str(), nullptr, 10));
      out.emplace_back(tid, std::move(content), is_special);
    }
    skip_ws();
    if (p < cfg_json.size() && cfg_json[p] == ',') ++p;
  }
}

}  // namespace

bool Qwen4Tokenizer::load(const std::string& tokenizer_path,
                          const std::string& tokenizer_config_path,
                          std::string* err_out) {
  namespace fs = std::filesystem;
  const fs::path tp(tokenizer_path);
  const std::string ext = tp.extension().string();
  const bool looks_json = (ext == ".json");
  if (looks_json) {
    use_tiktoken_ = false;
    if (!hf_bpe_.load(tokenizer_path, err_out)) return false;
    refresh_control_ids();
    return true;
  }
  return load_tiktoken(tokenizer_path, tokenizer_config_path, err_out);
}

bool Qwen4Tokenizer::load_tiktoken(const std::string& model_path,
                                   const std::string& config_path,
                                   std::string* err_out) {
  std::ifstream ifs(model_path);
  if (!ifs) {
    if (err_out) *err_out = "Failed to open tiktoken.model: " + model_path;
    return false;
  }

  use_tiktoken_ = true;
  cache_gen_ = g_qwen4_tok_gen.fetch_add(1, std::memory_order_relaxed);
  bytes_to_rank_.clear();
  id_to_bytes_.clear();
  is_special_id_.clear();
  special_map_.clear();
  special_sorted_.clear();
  single_byte_id_.fill(0xFFFFFFFFu);

  bytes_to_rank_.reserve(260000);
  std::vector<std::pair<std::uint32_t, std::string>> entries;
  entries.reserve(260000);
  std::uint32_t max_id = 0;

  std::string line;
  std::string decoded;
  while (std::getline(ifs, line)) {
    while (!line.empty() && (line.back() == '\r' || line.back() == '\n' || line.back() == ' ')) {
      line.pop_back();
    }
    if (line.empty()) continue;
    const std::size_t sp = line.find(' ');
    if (sp == std::string::npos) continue;
    const std::string_view b64(line.data(), sp);
    const std::uint32_t rank =
        static_cast<std::uint32_t>(std::strtoul(line.c_str() + sp + 1, nullptr, 10));
    if (!base64_decode_line(b64, decoded)) continue;
    bytes_to_rank_.emplace(decoded, rank);
    if (decoded.size() == 1) {
      single_byte_id_[static_cast<unsigned char>(decoded[0])] = rank;
    }
    entries.emplace_back(rank, decoded);
    if (rank > max_id) max_id = rank;
  }

  if (entries.empty()) {
    if (err_out) *err_out = "Empty tiktoken.model: " + model_path;
    return false;
  }

  const std::uint32_t first_special = max_id + 1u;
  constexpr std::uint32_t kNumReserved = 276u;
  std::uint32_t final_vocab = first_special + kNumReserved;

  // Locate tokenizer_config.json (explicit path or sibling of tiktoken.model).
  std::string cfg_p = config_path;
  if (cfg_p.empty()) {
    const auto sib = std::filesystem::path(model_path).parent_path() / "tokenizer_config.json";
    std::error_code ec;
    if (std::filesystem::exists(sib, ec)) cfg_p = sib.string();
  }

  std::vector<std::tuple<std::uint32_t, std::string, bool>> added;
  if (!cfg_p.empty()) {
    const std::string cfg_raw = slurp_file(cfg_p);
    if (!cfg_raw.empty()) parse_added_tokens_decoder(cfg_raw, added);
  }
  // If no tokenizer_config.json was present, populate canonical Qwen4 specials.
  if (added.empty()) {
    added = {
        {kDefaultEotId, "<|endoftext|>", true},
        {kDefaultImStartId, "<|im_start|>", true},
        {kDefaultImEndId, "<|im_end|>", true},
        {kDefaultVisionStartId, "<|vision_start|>", true},
        {kDefaultVisionEndId, "<|vision_end|>", true},
        {kDefaultImagePadId, "<|image_pad|>", true},
        {kDefaultVideoPadId, "<|video_pad|>", true},
        {kDefaultToolCallOpenId, "<tool_call>", true},
        {kDefaultToolCallCloseId, "</tool_call>", true},
        {kDefaultToolRespOpenId, "<tool_response>", true},
        {kDefaultToolRespCloseId, "</tool_response>", true},
        {kDefaultThinkOpenId, "<think>", true},
        {kDefaultThinkCloseId, "</think>", true},
    };
  }

  for (const auto& [tid, content, is_sp] : added) {
    (void)is_sp;
    if (tid + 1u > final_vocab) final_vocab = tid + 1u;
  }

  id_to_bytes_.assign(final_vocab, {});
  is_special_id_.assign(final_vocab, 0);
  for (auto& [tid, bytes] : entries) {
    if (tid < id_to_bytes_.size()) id_to_bytes_[tid] = std::move(bytes);
  }
  for (const auto& [tid, content, is_sp] : added) {
    if (tid < id_to_bytes_.size()) {
      id_to_bytes_[tid] = content;
      is_special_id_[tid] = is_sp ? 1u : 0u;
    }
    special_map_[content] = tid;
    special_sorted_.emplace_back(content, tid);
  }
  std::sort(special_sorted_.begin(), special_sorted_.end(),
            [](const auto& a, const auto& b) { return a.first.size() > b.first.size(); });
  special_sorted_.erase(
      std::unique(special_sorted_.begin(), special_sorted_.end(),
                  [](const auto& a, const auto& b) { return a.first == b.first; }),
      special_sorted_.end());

  refresh_control_ids();
  return true;
}

void Qwen4Tokenizer::refresh_control_ids() noexcept {
  (void)id_for_token("<|endoftext|>", eot_id_);
  (void)id_for_token("<|im_start|>", im_start_id_);
  (void)id_for_token("<|im_end|>", im_end_id_);
  (void)id_for_token("<think>", think_open_id_);
  (void)id_for_token("</think>", think_close_id_);
  (void)id_for_token("<tool_call>", tool_call_open_id_);
  (void)id_for_token("</tool_call>", tool_call_close_id_);
  (void)id_for_token("<|vision_start|>", vision_start_id_);
  (void)id_for_token("<|vision_end|>", vision_end_id_);
  (void)id_for_token("<|image_pad|>", image_pad_id_);
}

bool Qwen4Tokenizer::id_for_token(std::string_view tok, std::uint32_t& out_id) const {
  if (!use_tiktoken_) return hf_bpe_.id_for_token(tok, out_id);
  const std::string key(tok);
  if (auto it = special_map_.find(key); it != special_map_.end()) {
    out_id = it->second;
    return true;
  }
  if (auto it = bytes_to_rank_.find(key); it != bytes_to_rank_.end()) {
    out_id = it->second;
    return true;
  }
  return false;
}

bool Qwen4Tokenizer::is_special_id(std::uint32_t id) const noexcept {
  if (!use_tiktoken_) return hf_bpe_.is_special_id(id);
  return id < is_special_id_.size() && is_special_id_[id] != 0;
}

std::size_t Qwen4Tokenizer::vocab_size() const noexcept {
  return use_tiktoken_ ? id_to_bytes_.size() : hf_bpe_.vocab_size();
}

void Qwen4Tokenizer::encode_tiktoken_piece(std::string_view piece,
                                           std::vector<std::uint32_t>& out) const {
  if (piece.empty()) return;

  // Per-thread piece cache for short tokens (<= 64 bytes)
  struct PieceCache {
    std::uint64_t gen{0};
    std::unordered_map<std::string, std::vector<std::uint32_t>> map;
  };
  thread_local PieceCache tls_cache;
  if (tls_cache.gen != cache_gen_) {
    tls_cache.map.clear();
    tls_cache.gen = cache_gen_;
  }
  const bool cacheable = (piece.size() <= 64u);
  if (cacheable) {
    if (auto it = tls_cache.map.find(std::string(piece)); it != tls_cache.map.end()) {
      out.insert(out.end(), it->second.begin(), it->second.end());
      return;
    }
  }

  // O(1) whole-piece hit (covers >80% of common English/code pieces!)
  if (auto it = bytes_to_rank_.find(std::string(piece)); it != bytes_to_rank_.end()) {
    out.push_back(it->second);
    if (cacheable) {
      if (tls_cache.map.size() >= 32768u) tls_cache.map.clear();
      tls_cache.map.emplace(std::string(piece), std::vector<std::uint32_t>{it->second});
    }
    return;
  }

  // Exact tiktoken `_byte_pair_merge` algorithm:
  // `parts[i]` = byte start offset of part i, with `parts.back() == piece.size()`.
  // `ranks[i]` = rank of merged span `piece[parts[i] .. parts[i+2])` (or UINT32_MAX).
  const std::size_t n = piece.size();
  std::vector<std::size_t> parts(n + 1);
  for (std::size_t i = 0; i <= n; ++i) parts[i] = i;

  constexpr std::uint32_t kInf = std::numeric_limits<std::uint32_t>::max();
  std::string key_buf;
  key_buf.reserve(64);
  auto pair_rank = [&](std::size_t idx) -> std::uint32_t {
    if (idx + 2 >= parts.size()) return kInf;
    key_buf.assign(piece.data() + parts[idx], parts[idx + 2] - parts[idx]);
    auto it = bytes_to_rank_.find(key_buf);
    return (it != bytes_to_rank_.end()) ? it->second : kInf;
  };

  std::vector<std::uint32_t> ranks(n + 1, kInf);
  for (std::size_t i = 0; i + 2 <= n; ++i) {
    ranks[i] = pair_rank(i);
  }

  while (parts.size() > 2) {
    std::uint32_t min_rank = kInf;
    std::size_t min_idx = 0;
    const std::size_t lim = parts.size() - 2;
    for (std::size_t i = 0; i < lim; ++i) {
      if (ranks[i] < min_rank) {
        min_rank = ranks[i];
        min_idx = i;
      }
    }
    if (min_rank == kInf) break;
    // Merge part `min_idx` and `min_idx + 1` by erasing boundary `parts[min_idx + 1]`.
    parts.erase(parts.begin() + static_cast<std::ptrdiff_t>(min_idx + 1));
    ranks.erase(ranks.begin() + static_cast<std::ptrdiff_t>(min_idx + 1));
    ranks[min_idx] = pair_rank(min_idx);
    if (min_idx > 0) ranks[min_idx - 1] = pair_rank(min_idx - 1);
  }

  std::vector<std::uint32_t> piece_ids;
  piece_ids.reserve(parts.size() - 1);
  for (std::size_t i = 0; i + 1 < parts.size(); ++i) {
    const std::size_t lo = parts[i];
    const std::size_t len = parts[i + 1] - lo;
    if (len == 1) {
      const std::uint32_t bid = single_byte_id_[static_cast<unsigned char>(piece[lo])];
      if (bid != 0xFFFFFFFFu) piece_ids.push_back(bid);
    } else {
      key_buf.assign(piece.data() + lo, len);
      auto it = bytes_to_rank_.find(key_buf);
      if (it != bytes_to_rank_.end()) {
        piece_ids.push_back(it->second);
      } else {
        for (std::size_t b = 0; b < len; ++b) {
          const std::uint32_t bid = single_byte_id_[static_cast<unsigned char>(piece[lo + b])];
          if (bid != 0xFFFFFFFFu) piece_ids.push_back(bid);
        }
      }
    }
  }
  out.insert(out.end(), piece_ids.begin(), piece_ids.end());
  if (cacheable) {
    if (tls_cache.map.size() >= 32768u) tls_cache.map.clear();
    tls_cache.map.emplace(std::string(piece), std::move(piece_ids));
  }
}

void Qwen4Tokenizer::pretokenize_qwen(std::string_view text,
                                      std::vector<std::uint32_t>& out) const {
  const auto cps = decode_utf8(text);
  const std::size_t n = cps.size();
  std::size_t i = 0;
  auto emit = [&](std::size_t a, std::size_t b) {
    const std::size_t s = cps[a].off;
    const std::size_t e = cps[b - 1].off + cps[b - 1].len;
    encode_tiktoken_piece(text.substr(s, e - s), out);
  };

  while (i < n) {
    // 1. (?i:'s|'t|'re|'ve|'m|'ll|'d)
    if (std::size_t cl = match_contraction(cps, i); cl > 0) {
      emit(i, i + cl);
      i += cl;
      continue;
    }
    // 2. [^\r\n\p{L}\p{N}]?[\p{L}\p{M}]+
    if (is_letter_or_mark(cps[i].cp)) {
      std::size_t j = i + 1;
      while (j < n && is_letter_or_mark(cps[j].cp)) ++j;
      emit(i, j);
      i = j;
      continue;
    }
    if (!is_nl(cps[i].cp) && !is_digit(cps[i].cp) && i + 1 < n &&
        is_letter_or_mark(cps[i + 1].cp)) {
      std::size_t j = i + 2;
      while (j < n && is_letter_or_mark(cps[j].cp)) ++j;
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
    if (!is_ws(cps[i].cp) ||
        (cps[i].cp == ' ' && i + 1 < n && !is_ws(cps[i + 1].cp) &&
         !is_letter_or_mark(cps[i + 1].cp) && !is_digit(cps[i + 1].cp))) {
      std::size_t j = (cps[i].cp == ' ') ? (i + 1) : i;
      while (j < n && !is_ws(cps[j].cp) && !is_letter_or_mark(cps[j].cp) && !is_digit(cps[j].cp)) {
        ++j;
      }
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

std::vector<std::uint32_t> Qwen4Tokenizer::encode(std::string_view text, bool allow_special) const {
  if (!use_tiktoken_) return hf_bpe_.encode(text, allow_special);

  std::vector<std::uint32_t> out;
  out.reserve(text.size() / 3 + 16);
  if (!allow_special || special_sorted_.empty()) {
    pretokenize_qwen(text, out);
    return out;
  }

  std::size_t pos = 0;
  std::size_t plain_start = 0;
  while (pos < text.size()) {
    bool matched = false;
    if (text[pos] == '<') {
      for (const auto& [tok, tid] : special_sorted_) {
        if (pos + tok.size() <= text.size() && text.substr(pos, tok.size()) == tok) {
          if (pos > plain_start) {
            pretokenize_qwen(text.substr(plain_start, pos - plain_start), out);
          }
          out.push_back(tid);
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
    pretokenize_qwen(text.substr(plain_start), out);
  }
  return out;
}

std::string Qwen4Tokenizer::decode_token(std::uint32_t id, bool skip_special) const {
  if (!use_tiktoken_) return hf_bpe_.decode_token(id, skip_special);
  if (id >= id_to_bytes_.size()) return {};
  if (skip_special && is_special_id(id)) return {};
  return id_to_bytes_[id];
}

std::string Qwen4Tokenizer::decode(const std::vector<std::uint32_t>& ids, bool skip_special) const {
  if (!use_tiktoken_) return hf_bpe_.decode(ids, skip_special);
  std::string out;
  out.reserve(ids.size() * 4);
  for (std::uint32_t id : ids) {
    if (id < id_to_bytes_.size()) {
      if (skip_special && is_special_id(id)) continue;
      out.append(id_to_bytes_[id]);
    }
  }
  return out;
}

}  // namespace glitter::sparkqwen
