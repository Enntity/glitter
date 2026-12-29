#include "ltx25_enc.hpp"

#include <fcntl.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <limits>
#include <sstream>

#include "glitter/memory.hpp"
#include "kernels_ltx25_enc.hpp"

#if GLITTER_HAS_CUDA
#include <cuda_runtime.h>
#endif

namespace glitter {

namespace {

constexpr double kPi = 3.14159265358979323846;

std::uint16_t float_to_bf16(float f) {
  std::uint32_t u = 0;
  std::memcpy(&u, &f, 4);
  const std::uint32_t lsb = (u >> 16) & 1u;
  u += 0x7FFFu + lsb;
  return static_cast<std::uint16_t>(u >> 16);
}

float bf16_to_float(std::uint16_t b) {
  std::uint32_t u = static_cast<std::uint32_t>(b) << 16;
  float f = 0.0f;
  std::memcpy(&f, &u, 4);
  return f;
}

void append_utf8(std::string& out, std::uint32_t cp) {
  if (cp < 0x80) {
    out.push_back(static_cast<char>(cp));
  } else if (cp < 0x800) {
    out.push_back(static_cast<char>(0xC0 | (cp >> 6)));
    out.push_back(static_cast<char>(0x80 | (cp & 0x3F)));
  } else if (cp < 0x10000) {
    out.push_back(static_cast<char>(0xE0 | (cp >> 12)));
    out.push_back(static_cast<char>(0x80 | ((cp >> 6) & 0x3F)));
    out.push_back(static_cast<char>(0x80 | (cp & 0x3F)));
  } else {
    out.push_back(static_cast<char>(0xF0 | (cp >> 18)));
    out.push_back(static_cast<char>(0x80 | ((cp >> 12) & 0x3F)));
    out.push_back(static_cast<char>(0x80 | ((cp >> 6) & 0x3F)));
    out.push_back(static_cast<char>(0x80 | (cp & 0x3F)));
  }
}

bool parse_hex4(const char* p, std::uint32_t& out) {
  std::uint32_t v = 0;
  for (int i = 0; i < 4; ++i) {
    const unsigned char c = static_cast<unsigned char>(p[i]);
    v <<= 4;
    if (c >= '0' && c <= '9') v |= static_cast<std::uint32_t>(c - '0');
    else if (c >= 'a' && c <= 'f') v |= static_cast<std::uint32_t>(c - 'a' + 10);
    else if (c >= 'A' && c <= 'F') v |= static_cast<std::uint32_t>(c - 'A' + 10);
    else return false;
  }
  out = v;
  return true;
}

bool parse_json_string(const std::string& s, std::size_t& pos, std::string& out) {
  if (pos >= s.size() || s[pos] != '"') return false;
  ++pos;
  out.clear();
  while (pos < s.size()) {
    const char c = s[pos++];
    if (c == '"') return true;
    if (c == '\\') {
      if (pos >= s.size()) return false;
      const char e = s[pos++];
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
          if (pos + 4 > s.size()) return false;
          std::uint32_t cp = 0;
          if (!parse_hex4(s.data() + pos, cp)) return false;
          pos += 4;
          if (cp >= 0xD800 && cp <= 0xDBFF && pos + 6 <= s.size() && s[pos] == '\\' &&
              s[pos + 1] == 'u') {
            std::uint32_t lo = 0;
            if (parse_hex4(s.data() + pos + 2, lo) && lo >= 0xDC00 && lo <= 0xDFFF) {
              pos += 6;
              cp = 0x10000u + (((cp - 0xD800u) << 10) | (lo - 0xDC00u));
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

void skip_ws(const std::string& s, std::size_t& pos) {
  while (pos < s.size() && (s[pos] == ' ' || s[pos] == '\t' || s[pos] == '\r' || s[pos] == '\n')) {
    ++pos;
  }
}

std::size_t find_key_value_start(const std::string& s, std::size_t start, std::string_view key) {
  const std::string needle = "\"" + std::string(key) + "\"";
  std::size_t p = s.find(needle, start);
  while (p != std::string::npos) {
    std::size_t q = p + needle.size();
    skip_ws(s, q);
    if (q < s.size() && s[q] == ':') {
      ++q;
      skip_ws(s, q);
      return q;
    }
    p = s.find(needle, p + 1);
  }
  return std::string::npos;
}

std::uint64_t pack_pair(std::uint32_t a, std::uint32_t b) {
  return (static_cast<std::uint64_t>(a) << 32) | static_cast<std::uint64_t>(b);
}

void build_1d_split_rope_cs(int seq, int dim, float theta, int max_pos,
                            std::vector<float>& out_cs_f2) {
  const int half_dim = dim / 2;
  std::vector<double> indices(static_cast<std::size_t>(half_dim));
  for (int k = 0; k < half_dim; ++k) {
    const double frac =
        (half_dim > 1) ? (static_cast<double>(k) / static_cast<double>(half_dim - 1)) : 0.0;
    indices[static_cast<std::size_t>(k)] = std::pow(static_cast<double>(theta), frac) * (kPi / 2.0);
  }
  out_cs_f2.resize(static_cast<std::size_t>(seq) * half_dim * 2);
  for (int t = 0; t < seq; ++t) {
    const double fp = (static_cast<double>(t) / static_cast<double>(max_pos)) * 2.0 - 1.0;
    float* dst = out_cs_f2.data() + static_cast<std::size_t>(t) * half_dim * 2;
    for (int k = 0; k < half_dim; ++k) {
      const double ang = indices[static_cast<std::size_t>(k)] * fp;
      dst[2 * k + 0] = static_cast<float>(std::cos(ang));
      dst[2 * k + 1] = static_cast<float>(std::sin(ang));
    }
  }
}

void build_gemma4_rope_tables(int seq, int pos_offset, int head_dim, float theta,
                              float partial_rotary_factor, std::vector<float>& cos_half,
                              std::vector<float>& sin_half) {
  const int half = head_dim / 2;
  const int rope_angles = static_cast<int>(partial_rotary_factor * static_cast<float>(head_dim) / 2.0f);
  std::vector<double> inv_freq(static_cast<std::size_t>(half), 0.0);
  for (int k = 0; k < rope_angles && k < half; ++k) {
    inv_freq[static_cast<std::size_t>(k)] =
        1.0 / std::pow(static_cast<double>(theta),
                       static_cast<double>(2 * k) / static_cast<double>(head_dim));
  }
  cos_half.resize(static_cast<std::size_t>(seq) * half);
  sin_half.resize(static_cast<std::size_t>(seq) * half);
  for (int t = 0; t < seq; ++t) {
    const double pos = static_cast<double>(pos_offset + t);
    for (int k = 0; k < half; ++k) {
      const double ang = pos * inv_freq[static_cast<std::size_t>(k)];
      cos_half[static_cast<std::size_t>(t) * half + k] = static_cast<float>(std::cos(ang));
      sin_half[static_cast<std::size_t>(t) * half + k] = static_cast<float>(std::sin(ang));
    }
  }
}

}  // namespace

// ---------------------------------------------------------------------------
// Gemma4BpeTokenizer
// ---------------------------------------------------------------------------
bool Gemma4BpeTokenizer::load(const std::string& tokenizer_json_path, std::string* err_out) {
  std::ifstream ifs(tokenizer_json_path, std::ios::binary);
  if (!ifs) {
    if (err_out) *err_out = "failed to open Gemma-4 tokenizer: " + tokenizer_json_path;
    return false;
  }
  std::string raw((std::istreambuf_iterator<char>(ifs)), std::istreambuf_iterator<char>());
  if (raw.empty()) {
    if (err_out) *err_out = "empty Gemma-4 tokenizer: " + tokenizer_json_path;
    return false;
  }

  vocab_.clear();
  merge_ranks_.clear();
  std::fill(std::begin(byte_ids_), std::end(byte_ids_), 0u);

  const std::size_t model_pos = find_key_value_start(raw, 0, "model");
  if (model_pos == std::string::npos) {
    if (err_out) *err_out = "tokenizer.json missing 'model' object";
    return false;
  }

  // 1. Parse `model.vocab`
  std::size_t vp = find_key_value_start(raw, model_pos, "vocab");
  if (vp == std::string::npos || raw[vp] != '{') {
    if (err_out) *err_out = "tokenizer.json missing model.vocab";
    return false;
  }
  ++vp;
  vocab_.reserve(270000);
  std::string tok;
  while (vp < raw.size()) {
    skip_ws(raw, vp);
    if (vp >= raw.size() || raw[vp] == '}') {
      if (vp < raw.size()) ++vp;
      break;
    }
    if (raw[vp] == ',') {
      ++vp;
      continue;
    }
    if (!parse_json_string(raw, vp, tok)) {
      if (err_out) *err_out = "failed parsing model.vocab key";
      return false;
    }
    skip_ws(raw, vp);
    if (vp >= raw.size() || raw[vp] != ':') return false;
    ++vp;
    skip_ws(raw, vp);
    std::uint32_t id = 0;
    while (vp < raw.size() && raw[vp] >= '0' && raw[vp] <= '9') {
      id = id * 10u + static_cast<std::uint32_t>(raw[vp++] - '0');
    }
    vocab_[tok] = id;
  }

  // Resolve special & byte-fallback tokens (`<bos>`, `<unk>`, `<0x00>`..`<0xFF>`)
  if (auto it = vocab_.find("<bos>"); it != vocab_.end()) bos_id_ = it->second;
  if (auto it = vocab_.find("<unk>"); it != vocab_.end()) unk_id_ = it->second;
  char bbuf[8];
  for (int b = 0; b < 256; ++b) {
    std::snprintf(bbuf, sizeof(bbuf), "<0x%02X>", b);
    auto it = vocab_.find(bbuf);
    byte_ids_[b] = (it != vocab_.end()) ? it->second : unk_id_;
  }

  // 2. Parse `model.merges` (array of ["a","b"] pairs OR "a b" strings)
  std::size_t mp = find_key_value_start(raw, vp, "merges");
  if (mp == std::string::npos || raw[mp] != '[') {
    if (err_out) *err_out = "tokenizer.json missing model.merges";
    return false;
  }
  ++mp;
  merge_ranks_.reserve(520000);
  std::uint32_t rank = 0;
  std::string a, b, merged;
  while (mp < raw.size()) {
    skip_ws(raw, mp);
    if (mp >= raw.size() || raw[mp] == ']') break;
    if (raw[mp] == ',') {
      ++mp;
      continue;
    }
    if (raw[mp] == '[') {
      ++mp;
      skip_ws(raw, mp);
      if (!parse_json_string(raw, mp, a)) break;
      skip_ws(raw, mp);
      if (mp < raw.size() && raw[mp] == ',') ++mp;
      skip_ws(raw, mp);
      if (!parse_json_string(raw, mp, b)) break;
      skip_ws(raw, mp);
      if (mp < raw.size() && raw[mp] == ']') ++mp;
    } else if (raw[mp] == '"') {
      std::string pair_s;
      if (!parse_json_string(raw, mp, pair_s)) break;
      const std::size_t sp = pair_s.find(' ');
      if (sp == std::string::npos) {
        ++rank;
        continue;
      }
      a = pair_s.substr(0, sp);
      b = pair_s.substr(sp + 1);
    } else {
      break;
    }
    auto ia = vocab_.find(a);
    auto ib = vocab_.find(b);
    if (ia != vocab_.end() && ib != vocab_.end()) {
      merged.clear();
      merged.reserve(a.size() + b.size());
      merged.append(a);
      merged.append(b);
      auto im = vocab_.find(merged);
      if (im != vocab_.end()) {
        merge_ranks_.emplace(pack_pair(ia->second, ib->second), MergeEntry{rank, im->second});
      }
    }
    ++rank;
  }
  return !vocab_.empty();
}

std::vector<std::uint32_t> Gemma4BpeTokenizer::encode(std::string_view text, int max_length,
                                                      bool add_bos) const {
  // Trim leading/trailing ASCII whitespace (matches LTXGemmaTokenizer: text = text.strip())
  while (!text.empty() && std::isspace(static_cast<unsigned char>(text.front()))) {
    text.remove_prefix(1);
  }
  while (!text.empty() && std::isspace(static_cast<unsigned char>(text.back()))) {
    text.remove_suffix(1);
  }

  // Normalizer: Replace(' ' -> '▁' = \xE2\x96\x81)
  std::string norm;
  norm.reserve(text.size() * 3 / 2 + 8);
  for (char c : text) {
    if (c == ' ') {
      norm.append("\xE2\x96\x81");
    } else {
      norm.push_back(c);
    }
  }

  // Split into initial UTF-8 codepoint tokens (with <0xXX> byte fallback for unknown chars)
  std::vector<std::uint32_t> ids;
  ids.reserve(norm.size() + 2);
  std::size_t i = 0;
  while (i < norm.size()) {
    const unsigned char lead = static_cast<unsigned char>(norm[i]);
    std::size_t clen = 1;
    if ((lead & 0xE0) == 0xC0) clen = 2;
    else if ((lead & 0xF0) == 0xE0) clen = 3;
    else if ((lead & 0xF8) == 0xF0) clen = 4;
    if (i + clen > norm.size()) clen = 1;

    const std::string ch = norm.substr(i, clen);
    auto it = vocab_.find(ch);
    if (it != vocab_.end()) {
      ids.push_back(it->second);
    } else {
      for (std::size_t k = 0; k < clen; ++k) {
        ids.push_back(byte_ids_[static_cast<unsigned char>(norm[i + k])]);
      }
    }
    i += clen;
  }

  // Greedy lowest-rank BPE merge loop (exact HF BPE)
  while (ids.size() >= 2) {
    std::uint32_t best_rank = std::numeric_limits<std::uint32_t>::max();
    std::uint32_t best_merged = 0;
    std::size_t best_pos = std::string::npos;
    for (std::size_t p = 0; p + 1 < ids.size(); ++p) {
      auto it = merge_ranks_.find(pack_pair(ids[p], ids[p + 1]));
      if (it != merge_ranks_.end() && it->second.rank < best_rank) {
        best_rank = it->second.rank;
        best_merged = it->second.merged_id;
        best_pos = p;
      }
    }
    if (best_pos == std::string::npos) break;
    // Merge all non-overlapping occurrences of the winning pair left-to-right
    const std::uint32_t pa = ids[best_pos];
    const std::uint32_t pb = ids[best_pos + 1];
    std::size_t w = 0;
    for (std::size_t r = 0; r < ids.size();) {
      if (r + 1 < ids.size() && ids[r] == pa && ids[r + 1] == pb) {
        ids[w++] = best_merged;
        r += 2;
      } else {
        ids[w++] = ids[r++];
      }
    }
    ids.resize(w);
  }

  std::vector<std::uint32_t> out;
  out.reserve(ids.size() + 1);
  if (add_bos) out.push_back(bos_id_);
  for (std::uint32_t id : ids) {
    if (static_cast<int>(out.size()) >= max_length) break;
    out.push_back(id);
  }
  return out;
}

// ---------------------------------------------------------------------------
// Ltx25TextEncoderSlot
// ---------------------------------------------------------------------------
Ltx25TextEncoderSlot::Ltx25TextEncoderSlot(ModelId id, std::string name)
    : id_(id), name_(std::move(name)) {}

Ltx25TextEncoderSlot::~Ltx25TextEncoderSlot() { close_embed_mmap(); }

void Ltx25TextEncoderSlot::close_embed_mmap() noexcept {
  if (embed_mmap_ && embed_bytes_ > 0) {
    ::munmap(const_cast<std::uint16_t*>(embed_mmap_), embed_bytes_);
    embed_mmap_ = nullptr;
    embed_bytes_ = 0;
  }
  if (embed_fd_ >= 0) {
    ::close(embed_fd_);
    embed_fd_ = -1;
  }
}

bool Ltx25TextEncoderSlot::load_pack(const SparklePack& pack, SparkleRuntime& rt,
                                     std::string* err_out) {
  cuda_ref_ = rt.cuda;
  gpu_yield_ = rt.gpu_yield;

  const std::string glit_p =
      !pack.weights_path.empty() ? pack.weights_path : pack.asset("text_enc_glit");
  const std::string emb_p = pack.asset("text_enc_embed", pack.base_dir + "/gemma4_embed_bf16.bin");
  const std::string tok_p =
      pack.asset("text_enc_tokenizer", pack.base_dir + "/gemma4_tokenizer.json");

  if (!enc_glit_.open(glit_p, err_out)) return false;
  if (!tok_.load(tok_p, err_out)) return false;

  close_embed_mmap();
  embed_path_ = emb_p;
  embed_fd_ = ::open(embed_path_.c_str(), O_RDONLY);
  if (embed_fd_ < 0) {
    if (err_out) *err_out = "failed to open Gemma-4 embed table: " + embed_path_;
    return false;
  }
  struct stat st{};
  if (::fstat(embed_fd_, &st) != 0 || st.st_size <= 0) {
    close_embed_mmap();
    if (err_out) *err_out = "failed to stat Gemma-4 embed table: " + embed_path_;
    return false;
  }
  embed_bytes_ = static_cast<std::size_t>(st.st_size);
  void* mm = ::mmap(nullptr, embed_bytes_, PROT_READ, MAP_PRIVATE, embed_fd_, 0);
  if (mm == MAP_FAILED) {
    close_embed_mmap();
    if (err_out) *err_out = "mmap failed for Gemma-4 embed table";
    return false;
  }
  embed_mmap_ = static_cast<const std::uint16_t*>(mm);

  // Parse layer types from glit metadata (default: every 6th layer 5,11,17,23,29,35,41,47 is full)
  const std::string_view mj = enc_glit_.metadata_json();
  (void)json::get_int(mj, "num_layers", num_layers_);
  (void)json::get_int(mj, "hidden_size", hidden_size_);
  (void)json::get_int(mj, "intermediate_size", inter_size_);
  (void)json::get_int(mj, "vocab_size", vocab_size_);
  (void)json::get_int(mj, "num_heads", num_heads_);
  (void)json::get_int(mj, "sliding_kv_heads", sliding_kv_heads_);
  (void)json::get_int(mj, "sliding_head_dim", sliding_head_dim_);
  (void)json::get_int(mj, "global_kv_heads", global_kv_heads_);
  (void)json::get_int(mj, "global_head_dim", global_head_dim_);
  (void)json::get_int(mj, "v_dim", v_dim_);
  (void)json::get_int(mj, "v_heads", v_heads_);
  (void)json::get_int(mj, "v_head_dim", v_head_dim_);
  (void)json::get_int(mj, "v_conn_layers", v_conn_layers_);
  (void)json::get_int(mj, "a_dim", a_dim_);
  (void)json::get_int(mj, "a_heads", a_heads_);
  (void)json::get_int(mj, "a_head_dim", a_head_dim_);
  (void)json::get_int(mj, "a_conn_layers", a_conn_layers_);
  (void)json::get_int(mj, "num_registers", num_registers_);
  (void)json::get_int(mj, "connector_max_pos", connector_max_pos_);

  is_full_attn_.assign(static_cast<std::size_t>(num_layers_), false);
  for (int i = 0; i < num_layers_; ++i) {
    is_full_attn_[static_cast<std::size_t>(i)] =
        (enc_glit_.find("g" + std::to_string(i) + ".v.w") == nullptr);
  }
  return true;
}

void Ltx25TextEncoderSlot::unload(SparkleRuntime& /*rt*/) noexcept {
  close_embed_mmap();
  enc_glit_.close();
  weights_.release();
#if GLITTER_HAS_CUDA
  kernels::ltx25_enc::release_cublas_workspace();
#endif
  cuda_ref_ = nullptr;
  gpu_yield_ = nullptr;
}

bool Ltx25TextEncoderSlot::encode_prompt(std::string_view text, std::vector<std::uint16_t>& v_out_bf16,
                                         std::vector<std::uint16_t>& a_out_bf16,
                                         Ltx25EncTimings* timings_out, std::string* err_out) {
#if !GLITTER_HAS_CUDA
  (void)text; (void)v_out_bf16; (void)a_out_bf16; (void)timings_out;
  if (err_out) *err_out = "LTX-2.5 prompt encoder requires CUDA";
  return false;
#else
  if (!cuda_ref_ || !cuda_ref_->ready() || !embed_mmap_) {
    if (err_out) *err_out = "LTX-2.5 prompt encoder not initialized";
    return false;
  }
  using namespace kernels::ltx25_enc;
  (void)cudaSetDevice(cuda_ref_->info().ordinal);
  cudaStream_t stream = cuda_ref_->stream();
  const auto t_all0 = std::chrono::steady_clock::now();
  Ltx25EncTimings tm{};

  // 1. Tokenize & gather host embeddings (0 GPU RAM for 2.0 GiB vocab table!)
  constexpr int kMaxSeq = 1024;
  std::vector<std::uint32_t> ids = tok_.encode(text, kMaxSeq, /*add_bos=*/true);
  if (ids.empty()) ids.push_back(2u);
  const int seq = static_cast<int>(ids.size());
  const int m_gemm = (seq + 15) & ~15;
  const int m_pad = (m_gemm + 127) & ~127;
  tm.num_tokens = seq;

  const float embed_scale = bf16_to_float(float_to_bf16(std::sqrt(static_cast<float>(hidden_size_))));
  std::vector<std::uint16_t> emb_host(static_cast<std::size_t>(m_gemm) * hidden_size_, 0u);
  for (int t = 0; t < seq; ++t) {
    const std::uint32_t tid = std::min<std::uint32_t>(ids[static_cast<std::size_t>(t)],
                                                      static_cast<std::uint32_t>(vocab_size_ - 1));
    const std::uint16_t* src = embed_mmap_ + static_cast<std::size_t>(tid) * hidden_size_;
    std::uint16_t* dst = emb_host.data() + static_cast<std::size_t>(t) * hidden_size_;
    for (int d = 0; d < hidden_size_; ++d) {
      dst[d] = float_to_bf16(bf16_to_float(src[d]) * embed_scale);
    }
  }
  // Keep the small subset of faulted prompt embedding rows (<1 MiB per prompt) warm in Linux page
  // cache instead of evicting the entire 1.9 GiB mmap with MADV_DONTNEED after every encode, which
  // otherwise forces 60-100 random NVMe page faults on every subsequent live scene prompt.

  // 2. Plan chunked sequential streaming of NVFP4 encoder weights (~1.9 GiB peak instead of
  // 7.4 GiB!) since Gemma-4 (48L) + aggregators + connectors visit every weight tensor once.
  struct WeightChunk {
    std::size_t lo{SIZE_MAX};
    std::size_t hi{0};
    void add(const TensorView& tv) noexcept {
      lo = std::min(lo, tv.rel_offset);
      hi = std::max(hi, tv.rel_offset + tv.byte_size);
    }
    [[nodiscard]] bool valid() const noexcept { return lo < hi; }
    [[nodiscard]] std::size_t bytes() const noexcept { return valid() ? (hi - lo) : 0; }
  };

  constexpr int kLayersPerChunk = 16;
  const int n_gemma_chunks = std::max(1, (num_layers_ + kLayersPerChunk - 1) / kLayersPerChunk);
  std::vector<WeightChunk> gemma_chunks(static_cast<std::size_t>(n_gemma_chunks));
  WeightChunk tail_chunk{};
  bool chunks_ok = (num_layers_ > 0);
  for (const auto& tv : enc_glit_.tensors()) {
    int li = -1;
    if (tv.name.size() > 2 && tv.name[0] == 'g' && tv.name[1] >= '0' && tv.name[1] <= '9') {
      const std::size_t dot = tv.name.find('.');
      if (dot != std::string_view::npos && dot > 1) {
        int val = 0;
        bool digits = true;
        for (std::size_t i = 1; i < dot; ++i) {
          if (tv.name[i] < '0' || tv.name[i] > '9') {
            digits = false;
            break;
          }
          val = val * 10 + (tv.name[i] - '0');
        }
        if (digits && val >= 0 && val < num_layers_) li = val;
      }
    }
    if (li >= 0) {
      gemma_chunks[static_cast<std::size_t>(li / kLayersPerChunk)].add(tv);
    } else if (tv.name == "g_final_norm") {
      gemma_chunks.back().add(tv);
    } else {
      tail_chunk.add(tv);
    }
  }
  std::size_t max_chunk_bytes = tail_chunk.bytes();
  if (!tail_chunk.valid()) chunks_ok = false;
  for (const auto& ch : gemma_chunks) {
    if (!ch.valid()) chunks_ok = false;
    max_chunk_bytes = std::max(max_chunk_bytes, ch.bytes());
  }
  const bool resident = keep_ && keep_weights();
  const bool use_chunked =
      !resident && chunks_ok && max_chunk_bytes > 0 && max_chunk_bytes < (enc_glit_.payload_bytes() * 3u) / 4u;
  const std::size_t slab_bytes = use_chunked ? max_chunk_bytes : enc_glit_.payload_bytes();

  MemorySlab w_slab;
  if (!resident && !w_slab.allocate(slab_bytes, MemKind::Device)) {
    if (err_out) *err_out = "ltx25_enc failed to allocate weight slab";
    return false;
  }
  const std::byte* wbase = resident ? weights_.data() : w_slab.data();
  std::size_t active_rel_base = 0;
  std::size_t active_rel_end = 0;
  auto load_chunk = [&](std::size_t rel_lo, std::size_t rel_hi, bool need_sync,
                        double* extra_io_ms = nullptr) -> bool {
    if (need_sync) {
      const cudaError_t ce = cudaStreamSynchronize(stream);
      if (ce != cudaSuccess) {
        if (err_out) {
          *err_out = std::string("ltx25_enc pre-chunk sync error: ") + cudaGetErrorString(ce);
        }
        return false;
      }
    }
    const auto t_c0 = std::chrono::steady_clock::now();
    {
      ScopedGpuIoSuspend io_guard(gpu_yield_);
      if (!enc_glit_.load_range_into(rel_lo, rel_hi - rel_lo, w_slab.data(), true, err_out)) {
        return false;
      }
    }
    active_rel_base = rel_lo;
    active_rel_end = rel_hi;
    const double dt_ms =
        std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t_c0).count();
    tm.load_ms += dt_ms;
    if (extra_io_ms) *extra_io_ms += dt_ms;
    return true;
  };

  if (resident) {
    active_rel_end = enc_glit_.payload_bytes();
  } else if (use_chunked) {
    if (!load_chunk(gemma_chunks[0].lo, gemma_chunks[0].hi, /*need_sync=*/false)) return false;
  } else {
    if (!load_chunk(0, enc_glit_.payload_bytes(), /*need_sync=*/false)) return false;
  }

  struct Nvfp4Lin {
    const void* w{nullptr};
    const std::uint8_t* sf{nullptr};
    const void* b{nullptr};
    float scale2{1.0f};
    int n{0};
    int k{0};
  };
  auto resolve_tv = [&](const TensorView* tv) -> const std::byte* {
    if (!tv) return nullptr;
    if (tv->rel_offset < active_rel_base || tv->rel_offset + tv->byte_size > active_rel_end) {
      return nullptr;
    }
    return wbase + (tv->rel_offset - active_rel_base);
  };
  auto get_ptr = [&](const std::string& nm) -> const void* {
    return static_cast<const void*>(resolve_tv(enc_glit_.find(nm)));
  };
  auto get_lin = [&](const std::string& pref, int n, int k, bool with_bias = false) -> Nvfp4Lin {
    Nvfp4Lin l{};
    l.n = n;
    l.k = k;
    const auto* tw = enc_glit_.find(pref + ".w");
    const auto* ts = enc_glit_.find(pref + ".s");
    const auto* tb = with_bias ? enc_glit_.find(pref + ".b") : nullptr;
    if (tw) {
      l.w = resolve_tv(tw);
      l.scale2 = tw->tensor_scale;
    }
    if (ts) l.sf = reinterpret_cast<const std::uint8_t*>(resolve_tv(ts));
    if (tb) l.b = resolve_tv(tb);
    return l;
  };

  // 3. Gemma-4-12B forward pass over N valid tokens (exact left-padded RoPE pos = (1024 - N) + i!)
  const auto t_g0 = std::chrono::steady_clock::now();
  const int pos_off = kMaxSeq - seq;
  std::vector<float> cos_sl_h, sin_sl_h, cos_gl_h, sin_gl_h;
  build_gemma4_rope_tables(seq, pos_off, sliding_head_dim_, rope_theta_sliding_, 1.0f, cos_sl_h,
                           sin_sl_h);
  build_gemma4_rope_tables(seq, pos_off, global_head_dim_, rope_theta_full_, partial_rotary_factor_,
                           cos_gl_h, sin_gl_h);

  const int n_hid = num_layers_ + 1;
  const int agg_k = n_hid * hidden_size_;  // 49 * 3840 = 188160
  const int q_max = std::max(num_heads_ * sliding_head_dim_, num_heads_ * global_head_dim_);  // 8192
  const int kv_max = std::max(sliding_kv_heads_ * sliding_head_dim_, global_kv_heads_ * global_head_dim_);  // 2048
  const int k_fp4_max = std::max(agg_k, inter_size_);
  const std::size_t sf_k_max = align_up(static_cast<std::size_t>(k_fp4_max) / 16u, 4u);

  const std::size_t g_ws_bytes =
      align_up(static_cast<std::size_t>(m_gemm) * hidden_size_ * 2, 256) * 4 +  // x, norm, tmp, out
      align_up(static_cast<std::size_t>(m_gemm) * q_max * 2, 256) * 2 +         // q, attn
      align_up(static_cast<std::size_t>(m_gemm) * kv_max * 2, 256) * 2 +        // k, v
      align_up(static_cast<std::size_t>(m_gemm) * inter_size_ * 2, 256) * 3 +   // gate, up, act
      align_up(static_cast<std::size_t>(m_gemm) * agg_k * 2, 256) +             // normed_concat [m_gemm, 188160]
      align_up(static_cast<std::size_t>(m_pad) * (k_fp4_max / 2), 256) +        // act_fp4
      align_up(static_cast<std::size_t>(m_pad) * sf_k_max, 256) +               // act_sf
      align_up(static_cast<std::size_t>(seq) * (sliding_head_dim_ / 2) * 4, 256) * 2 +
      align_up(static_cast<std::size_t>(seq) * (global_head_dim_ / 2) * 4, 256) * 2 +
      align_up(static_cast<std::size_t>(m_gemm) * v_dim_ * 2, 256) +            // v_feat
      align_up(static_cast<std::size_t>(m_gemm) * a_dim_ * 2, 256);             // a_feat

  MemorySlab g_ws;
  if (!g_ws.allocate(g_ws_bytes, MemKind::Device)) {
    if (err_out) *err_out = "ltx25_enc failed to allocate Gemma-4 workspace";
    return false;
  }
  std::size_t off = 0;
  auto galloc = [&](std::size_t b) -> void* {
    void* p = g_ws.data() + off;
    off += align_up(b, 256);
    return p;
  };
  void* d_x = galloc(static_cast<std::size_t>(m_gemm) * hidden_size_ * 2);
  void* d_norm = galloc(static_cast<std::size_t>(m_gemm) * hidden_size_ * 2);
  void* d_o = galloc(static_cast<std::size_t>(m_gemm) * hidden_size_ * 2);
  void* d_tmp = galloc(static_cast<std::size_t>(m_gemm) * hidden_size_ * 2);
  void* d_q = galloc(static_cast<std::size_t>(m_gemm) * q_max * 2);
  void* d_attn = galloc(static_cast<std::size_t>(m_gemm) * q_max * 2);
  void* d_k = galloc(static_cast<std::size_t>(m_gemm) * kv_max * 2);
  void* d_v = galloc(static_cast<std::size_t>(m_gemm) * kv_max * 2);
  void* d_gate = galloc(static_cast<std::size_t>(m_gemm) * inter_size_ * 2);
  void* d_up = galloc(static_cast<std::size_t>(m_gemm) * inter_size_ * 2);
  void* d_act = galloc(static_cast<std::size_t>(m_gemm) * inter_size_ * 2);
  void* d_concat = galloc(static_cast<std::size_t>(m_gemm) * agg_k * 2);
  auto* d_fp4 = static_cast<std::uint8_t*>(galloc(static_cast<std::size_t>(m_pad) * (k_fp4_max / 2)));
  auto* d_sf = static_cast<std::uint8_t*>(galloc(static_cast<std::size_t>(m_pad) * sf_k_max));
  auto* d_cos_sl = static_cast<float*>(galloc(static_cast<std::size_t>(seq) * (sliding_head_dim_ / 2) * 4));
  auto* d_sin_sl = static_cast<float*>(galloc(static_cast<std::size_t>(seq) * (sliding_head_dim_ / 2) * 4));
  auto* d_cos_gl = static_cast<float*>(galloc(static_cast<std::size_t>(seq) * (global_head_dim_ / 2) * 4));
  auto* d_sin_gl = static_cast<float*>(galloc(static_cast<std::size_t>(seq) * (global_head_dim_ / 2) * 4));
  void* d_vfeat = galloc(static_cast<std::size_t>(m_gemm) * v_dim_ * 2);
  void* d_afeat = galloc(static_cast<std::size_t>(m_gemm) * a_dim_ * 2);

  cudaMemsetAsync(d_concat, 0, static_cast<std::size_t>(m_gemm) * agg_k * 2, stream);
  cudaMemcpyAsync(d_x, emb_host.data(), emb_host.size() * 2, cudaMemcpyHostToDevice, stream);
  cudaMemcpyAsync(d_cos_sl, cos_sl_h.data(), cos_sl_h.size() * 4, cudaMemcpyHostToDevice, stream);
  cudaMemcpyAsync(d_sin_sl, sin_sl_h.data(), sin_sl_h.size() * 4, cudaMemcpyHostToDevice, stream);
  cudaMemcpyAsync(d_cos_gl, cos_gl_h.data(), cos_gl_h.size() * 4, cudaMemcpyHostToDevice, stream);
  cudaMemcpyAsync(d_sin_gl, sin_gl_h.data(), sin_gl_h.size() * 4, cudaMemcpyHostToDevice, stream);

  // hidden_states[0] = inputs_embeds
  launch_pack_normed_layer_bf16(d_x, d_concat, seq, hidden_size_, 0, n_hid, rms_norm_eps_, stream);

  double gemma_io_ms = 0.0;
  for (int li = 0; li < num_layers_; ++li) {
    if (use_chunked && li > 0 && (li % kLayersPerChunk) == 0) {
      const auto& ch = gemma_chunks[static_cast<std::size_t>(li / kLayersPerChunk)];
      if (!load_chunk(ch.lo, ch.hi, /*need_sync=*/true, &gemma_io_ms)) return false;
    }
    if (gpu_yield_ && gpu_yield_->fn) gpu_yield_->fn(gpu_yield_->user);
    const std::string p = "g" + std::to_string(li);
    const bool is_full = is_full_attn_[static_cast<std::size_t>(li)];
    const int hd = is_full ? global_head_dim_ : sliding_head_dim_;
    const int hkv = is_full ? global_kv_heads_ : sliding_kv_heads_;
    const int q_dim = num_heads_ * hd;
    const int kv_dim = hkv * hd;

    // 1. Input RMSNorm -> Q, K, (V)
    launch_rmsnorm_bf16(d_x, get_ptr(p + ".in_ln"), d_norm, m_gemm, hidden_size_, rms_norm_eps_,
                        stream);
    launch_quantize_bf16_to_nvfp4_swizzled(d_norm, d_fp4, d_sf, m_gemm, hidden_size_, stream);

    const Nvfp4Lin lq = get_lin(p + ".q", q_dim, hidden_size_);
    const Nvfp4Lin lk = get_lin(p + ".k", kv_dim, hidden_size_);
    const Nvfp4Lin lo = get_lin(p + ".o", hidden_size_, q_dim);
    if (!gemm_nvfp4_tn_prequant(d_fp4, d_sf, lq.w, lq.sf, lq.scale2, d_q, m_gemm, q_dim,
                                hidden_size_, stream) ||
        !gemm_nvfp4_tn_prequant(d_fp4, d_sf, lk.w, lk.sf, lk.scale2, d_k, m_gemm, kv_dim,
                                hidden_size_, stream)) {
      if (err_out) *err_out = "Gemma-4 Q/K GEMM failed at layer " + std::to_string(li);
      return false;
    }
    if (!is_full) {
      const Nvfp4Lin lv = get_lin(p + ".v", kv_dim, hidden_size_);
      if (!gemm_nvfp4_tn_prequant(d_fp4, d_sf, lv.w, lv.sf, lv.scale2, d_v, m_gemm, kv_dim,
                                  hidden_size_, stream)) {
        if (err_out) *err_out = "Gemma-4 V GEMM failed at layer " + std::to_string(li);
        return false;
      }
    } else {
      // attention_k_eq_v = true: V starts from raw K BEFORE k_norm & RoPE!
      cudaMemcpyAsync(d_v, d_k, static_cast<std::size_t>(seq) * kv_dim * 2,
                      cudaMemcpyDeviceToDevice, stream);
    }

    // Per-head Q-norm, K-norm, unscaled V-norm, and RoPE
    launch_rmsnorm_bf16(d_q, get_ptr(p + ".qn"), d_q, seq * num_heads_, hd, rms_norm_eps_, stream);
    launch_rmsnorm_bf16(d_k, get_ptr(p + ".kn"), d_k, seq * hkv, hd, rms_norm_eps_, stream);
    launch_rmsnorm_bf16(d_v, nullptr, d_v, seq * hkv, hd, rms_norm_eps_, stream);
    const float* cur_cos = is_full ? d_cos_gl : d_cos_sl;
    const float* cur_sin = is_full ? d_sin_gl : d_sin_sl;
    launch_gemma4_rope_bf16(d_q, cur_cos, cur_sin, seq, num_heads_, hd, stream);
    launch_gemma4_rope_bf16(d_k, cur_cos, cur_sin, seq, hkv, hd, stream);

    // Causal GQA attention with Gemma-4 scaling = 1.0f!
    launch_gemma4_causal_attn_bf16(d_q, d_k, d_v, d_attn, seq, num_heads_, hkv, hd, 1.0f, stream);
    if (m_gemm > seq) {
      cudaMemsetAsync(static_cast<std::uint8_t*>(d_attn) + static_cast<std::size_t>(seq) * q_dim * 2,
                      0, static_cast<std::size_t>(m_gemm - seq) * q_dim * 2, stream);
    }

    // O projection -> post_attention_layernorm -> residual
    launch_quantize_bf16_to_nvfp4_swizzled(d_attn, d_fp4, d_sf, m_gemm, q_dim, stream);
    if (!gemm_nvfp4_tn_prequant(d_fp4, d_sf, lo.w, lo.sf, lo.scale2, d_o, m_gemm, hidden_size_,
                                q_dim, stream)) {
      if (err_out) *err_out = "Gemma-4 O GEMM failed at layer " + std::to_string(li);
      return false;
    }
    launch_rmsnorm_bf16(d_o, get_ptr(p + ".pa_ln"), d_tmp, seq, hidden_size_, rms_norm_eps_,
                        stream);
    launch_resid_scale_bf16(d_x, d_tmp, nullptr, seq * hidden_size_, stream);

    // 2. Pre-FF RMSNorm -> GeGLU MLP -> post_ff_ln -> residual -> * layer_scalar
    launch_rmsnorm_bf16(d_x, get_ptr(p + ".pff_ln"), d_norm, m_gemm, hidden_size_, rms_norm_eps_,
                        stream);
    launch_quantize_bf16_to_nvfp4_swizzled(d_norm, d_fp4, d_sf, m_gemm, hidden_size_, stream);
    const Nvfp4Lin lg = get_lin(p + ".gate", inter_size_, hidden_size_);
    const Nvfp4Lin lu = get_lin(p + ".up", inter_size_, hidden_size_);
    const Nvfp4Lin ld = get_lin(p + ".down", hidden_size_, inter_size_);
    if (!gemm_nvfp4_tn_prequant(d_fp4, d_sf, lg.w, lg.sf, lg.scale2, d_gate, m_gemm, inter_size_,
                                hidden_size_, stream) ||
        !gemm_nvfp4_tn_prequant(d_fp4, d_sf, lu.w, lu.sf, lu.scale2, d_up, m_gemm, inter_size_,
                                hidden_size_, stream)) {
      if (err_out) *err_out = "Gemma-4 MLP gate/up failed at layer " + std::to_string(li);
      return false;
    }
    launch_gemma4_geglu_bf16(d_gate, d_up, d_act, m_gemm * inter_size_, stream);
    launch_quantize_bf16_to_nvfp4_swizzled(d_act, d_fp4, d_sf, m_gemm, inter_size_, stream);
    if (!gemm_nvfp4_tn_prequant(d_fp4, d_sf, ld.w, ld.sf, ld.scale2, d_o, m_gemm, hidden_size_,
                                inter_size_, stream)) {
      if (err_out) *err_out = "Gemma-4 MLP down failed at layer " + std::to_string(li);
      return false;
    }
    launch_rmsnorm_bf16(d_o, get_ptr(p + ".poff_ln"), d_tmp, seq, hidden_size_, rms_norm_eps_,
                        stream);
    launch_resid_scale_bf16(d_x, d_tmp, get_ptr(p + ".sc"), seq * hidden_size_, stream);

    if (li + 1 < num_layers_) {
      // hidden_states[1..47] = layer 0..46 outputs
      launch_pack_normed_layer_bf16(d_x, d_concat, seq, hidden_size_, li + 1, n_hid, rms_norm_eps_,
                                    stream);
    } else {
      // hidden_states[48] = final_norm(layer 47 output)
      launch_rmsnorm_bf16(d_x, get_ptr("g_final_norm"), d_norm, seq, hidden_size_, rms_norm_eps_,
                          stream);
      launch_pack_normed_layer_bf16(d_norm, d_concat, seq, hidden_size_, num_layers_, n_hid,
                                    rms_norm_eps_, stream);
    }
  }
  cudaStreamSynchronize(stream);
  tm.gemma_ms = std::max(
      0.0,
      std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t_g0).count() -
          gemma_io_ms);

  // Load aggregator + video/audio connector chunk into the same reusable slab (stream already idle)
  if (use_chunked) {
    if (!load_chunk(tail_chunk.lo, tail_chunk.hi, /*need_sync=*/false)) return false;
  }

  // 4. FeatureExtractorV2 aggregate projections (with fused sqrt(out_dim/3840) scale into alpha!)
  const auto t_a0 = std::chrono::steady_clock::now();
  launch_quantize_bf16_to_nvfp4_swizzled(d_concat, d_fp4, d_sf, m_gemm, agg_k, stream);
  const Nvfp4Lin lv_agg = get_lin("v_agg", v_dim_, agg_k, true);
  const Nvfp4Lin la_agg = get_lin("a_agg", a_dim_, agg_k, true);
  const float v_alpha =
      lv_agg.scale2 * std::sqrt(static_cast<float>(v_dim_) / static_cast<float>(hidden_size_));
  const float a_alpha =
      la_agg.scale2 * std::sqrt(static_cast<float>(a_dim_) / static_cast<float>(hidden_size_));
  if (!gemm_nvfp4_tn_prequant(d_fp4, d_sf, lv_agg.w, lv_agg.sf, v_alpha, d_vfeat, m_gemm, v_dim_,
                              agg_k, stream, lv_agg.b) ||
      !gemm_nvfp4_tn_prequant(d_fp4, d_sf, la_agg.w, la_agg.sf, a_alpha, d_afeat, m_gemm, a_dim_,
                              agg_k, stream, la_agg.b)) {
    if (err_out) *err_out = "FeatureExtractorV2 aggregate GEMM failed";
    return false;
  }

  // Copy valid [seq, v_dim] & [seq, a_dim] features to host, then free Gemma-4 workspace!
  std::vector<std::uint16_t> v_feat_h(static_cast<std::size_t>(seq) * v_dim_);
  std::vector<std::uint16_t> a_feat_h(static_cast<std::size_t>(seq) * a_dim_);
  cudaMemcpyAsync(v_feat_h.data(), d_vfeat, v_feat_h.size() * 2, cudaMemcpyDeviceToHost, stream);
  cudaMemcpyAsync(a_feat_h.data(), d_afeat, a_feat_h.size() * 2, cudaMemcpyDeviceToHost, stream);
  cudaStreamSynchronize(stream);
  g_ws.release();
  tm.agg_ms =
      std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t_a0).count();

  // 5. Run 8-layer Video Connector (1024 x 4096) + 8-layer Audio Connector (1024 x 2048)
  const auto t_c0 = std::chrono::steady_clock::now();
  auto run_connector = [&](const std::string& tag, int n_blk, int dim, int n_heads, int h_dim,
                           const std::vector<std::uint16_t>& feat_h,
                           std::vector<std::uint16_t>& out_h) -> bool {
    const int ffn_dim = dim * 4;
    const std::size_t c_ws_bytes =
        align_up(static_cast<std::size_t>(kMaxSeq) * dim * 2, 256) * 6 +      // x, norm, q, k, v, attn
        align_up(static_cast<std::size_t>(kMaxSeq) * ffn_dim * 2, 256) * 2 +  // ff1, ff_act
        align_up(static_cast<std::size_t>(kMaxSeq) * n_heads * 2, 256) +      // gate_logits
        align_up(static_cast<std::size_t>(kMaxSeq) * (ffn_dim / 2), 256) +    // act_fp4
        align_up(static_cast<std::size_t>(kMaxSeq) * (ffn_dim / 16), 256) +   // act_sf
        align_up(static_cast<std::size_t>(kMaxSeq) * dim * 4, 256);           // rope_cs float2
    MemorySlab c_ws;
    if (!c_ws.allocate(c_ws_bytes, MemKind::Device)) {
      if (err_out) *err_out = "ltx25_enc failed to allocate connector workspace";
      return false;
    }
    std::size_t coff = 0;
    auto calloc_ = [&](std::size_t b) -> void* {
      void* p = c_ws.data() + coff;
      coff += align_up(b, 256);
      return p;
    };
    void* cx = calloc_(static_cast<std::size_t>(kMaxSeq) * dim * 2);
    void* cnorm = calloc_(static_cast<std::size_t>(kMaxSeq) * dim * 2);
    void* cq = calloc_(static_cast<std::size_t>(kMaxSeq) * dim * 2);
    void* ck = calloc_(static_cast<std::size_t>(kMaxSeq) * dim * 2);
    void* cv = calloc_(static_cast<std::size_t>(kMaxSeq) * dim * 2);
    void* cattn = calloc_(static_cast<std::size_t>(kMaxSeq) * dim * 2);
    void* cff1 = calloc_(static_cast<std::size_t>(kMaxSeq) * ffn_dim * 2);
    void* cff_act = calloc_(static_cast<std::size_t>(kMaxSeq) * ffn_dim * 2);
    void* cgate = calloc_(static_cast<std::size_t>(kMaxSeq) * n_heads * 2);
    auto* cfp4 = static_cast<std::uint8_t*>(calloc_(static_cast<std::size_t>(kMaxSeq) * (ffn_dim / 2)));
    auto* csf = static_cast<std::uint8_t*>(calloc_(static_cast<std::size_t>(kMaxSeq) * (ffn_dim / 16)));
    auto* crope = static_cast<float*>(calloc_(static_cast<std::size_t>(kMaxSeq) * dim * 4));

    // Tile learnable_registers across [0..1023], then overwrite [0..seq-1] with valid features!
    const void* reg_dev = get_ptr(tag + ".reg");
    const int n_tiles = kMaxSeq / num_registers_;
    const std::size_t tile_b = static_cast<std::size_t>(num_registers_) * dim * 2;
    for (int ti = 0; ti < n_tiles; ++ti) {
      cudaMemcpyAsync(static_cast<std::uint8_t*>(cx) + static_cast<std::size_t>(ti) * tile_b,
                      reg_dev, tile_b, cudaMemcpyDeviceToDevice, stream);
    }
    cudaMemcpyAsync(cx, feat_h.data(), feat_h.size() * 2, cudaMemcpyHostToDevice, stream);

    std::vector<float> rope_h;
    build_1d_split_rope_cs(kMaxSeq, dim, 10000.0f, connector_max_pos_, rope_h);
    cudaMemcpyAsync(crope, rope_h.data(), rope_h.size() * 4, cudaMemcpyHostToDevice, stream);

    for (int bi = 0; bi < n_blk; ++bi) {
      if (gpu_yield_ && gpu_yield_->fn) gpu_yield_->fn(gpu_yield_->user);
      const std::string bp = tag + std::to_string(bi);

      // 1. Pre-attn unscaled RMSNorm
      launch_rmsnorm_bf16(cx, nullptr, cnorm, kMaxSeq, dim, rms_norm_eps_, stream);
      launch_quantize_bf16_to_nvfp4_swizzled(cnorm, cfp4, csf, kMaxSeq, dim, stream);

      const Nvfp4Lin lq = get_lin(bp + ".q", dim, dim, true);
      const Nvfp4Lin lk = get_lin(bp + ".k", dim, dim, true);
      const Nvfp4Lin lv = get_lin(bp + ".v", dim, dim, true);
      const Nvfp4Lin lo = get_lin(bp + ".o", dim, dim, true);
      if (!gemm_nvfp4_tn_prequant(cfp4, csf, lq.w, lq.sf, lq.scale2, cq, kMaxSeq, dim, dim, stream,
                                  lq.b) ||
          !gemm_nvfp4_tn_prequant(cfp4, csf, lk.w, lk.sf, lk.scale2, ck, kMaxSeq, dim, dim, stream,
                                  lk.b) ||
          !gemm_nvfp4_tn_prequant(cfp4, csf, lv.w, lv.sf, lv.scale2, cv, kMaxSeq, dim, dim, stream,
                                  lv.b)) {
        if (err_out) *err_out = "Connector QKV failed at " + bp;
        return false;
      }

      launch_conn_rmsnorm_splitrope_bf16(cq, get_ptr(bp + ".qn"), crope, kMaxSeq, dim, n_heads,
                                         h_dim, rms_norm_eps_, stream);
      launch_conn_rmsnorm_splitrope_bf16(ck, get_ptr(bp + ".kn"), crope, kMaxSeq, dim, n_heads,
                                         h_dim, rms_norm_eps_, stream);

      launch_conn_bidir_attn_bf16(cq, ck, cv, cattn, kMaxSeq, n_heads, h_dim, stream);

      // Per-head gating: gate_logits = cnorm @ gw^T + gb; out = attn * 2 * sigmoid(gate_logits)
      if (!gemm_bf16_tn(cnorm, get_ptr(bp + ".gw"), cgate, kMaxSeq, n_heads, dim, stream,
                        get_ptr(bp + ".gb"))) {
        if (err_out) *err_out = "Connector gate GEMM failed at " + bp;
        return false;
      }
      launch_conn_head_gate_bf16(cattn, cgate, cq, kMaxSeq, n_heads, h_dim, stream);
      launch_quantize_bf16_to_nvfp4_swizzled(cq, cfp4, csf, kMaxSeq, dim, stream);
      if (!gemm_nvfp4_tn_prequant(cfp4, csf, lo.w, lo.sf, lo.scale2, cattn, kMaxSeq, dim, dim,
                                  stream, lo.b)) {
        if (err_out) *err_out = "Connector O GEMM failed at " + bp;
        return false;
      }
      launch_resid_scale_bf16(cx, cattn, nullptr, kMaxSeq * dim, stream);

      // 2. Pre-FF unscaled RMSNorm -> GELU(tanh) FFN -> residual
      launch_rmsnorm_bf16(cx, nullptr, cnorm, kMaxSeq, dim, rms_norm_eps_, stream);
      launch_quantize_bf16_to_nvfp4_swizzled(cnorm, cfp4, csf, kMaxSeq, dim, stream);
      const Nvfp4Lin lf0 = get_lin(bp + ".f0", ffn_dim, dim, true);
      const Nvfp4Lin lf2 = get_lin(bp + ".f2", dim, ffn_dim, true);
      if (!gemm_nvfp4_tn_prequant(cfp4, csf, lf0.w, lf0.sf, lf0.scale2, cff1, kMaxSeq, ffn_dim, dim,
                                  stream, lf0.b)) {
        if (err_out) *err_out = "Connector FF0 GEMM failed at " + bp;
        return false;
      }
      launch_gelu_tanh_bf16(cff1, cff_act, kMaxSeq * ffn_dim, stream);
      launch_quantize_bf16_to_nvfp4_swizzled(cff_act, cfp4, csf, kMaxSeq, ffn_dim, stream);
      if (!gemm_nvfp4_tn_prequant(cfp4, csf, lf2.w, lf2.sf, lf2.scale2, cattn, kMaxSeq, dim, ffn_dim,
                                  stream, lf2.b)) {
        if (err_out) *err_out = "Connector FF2 GEMM failed at " + bp;
        return false;
      }
      launch_resid_scale_bf16(cx, cattn, nullptr, kMaxSeq * dim, stream);
    }

    // Final unscaled RMSNorm
    launch_rmsnorm_bf16(cx, nullptr, cnorm, kMaxSeq, dim, rms_norm_eps_, stream);
    out_h.resize(static_cast<std::size_t>(kMaxSeq) * dim);
    cudaMemcpyAsync(out_h.data(), cnorm, out_h.size() * 2, cudaMemcpyDeviceToHost, stream);
    const cudaError_t ce = cudaStreamSynchronize(stream);
    if (ce != cudaSuccess) {
      if (err_out) *err_out = std::string("Connector CUDA error: ") + cudaGetErrorString(ce);
      return false;
    }
    return true;
  };

  if (!run_connector("vc", v_conn_layers_, v_dim_, v_heads_, v_head_dim_, v_feat_h, v_out_bf16) ||
      !run_connector("ac", a_conn_layers_, a_dim_, a_heads_, a_head_dim_, a_feat_h, a_out_bf16)) {
    return false;
  }

  tm.conn_ms =
      std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t_c0).count();
  // Release temporary cuBLASLt workspace + 7.1 GiB w_slab -> 0.00 GiB GPU RAM steady-state!
  w_slab.release();
  release_cublas_workspace();

  tm.total_ms =
      std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t_all0).count();
  last_timings_ = tm;
  ++encodes_completed_;
  if (timings_out) *timings_out = tm;
  return true;
#endif
}

/// Streaming the weights takes most of a prompt's two seconds. Keeps them, if that leaves room.
bool Ltx25TextEncoderSlot::keep_weights() {
  if (weights_.data()) return true;
  if (!cuda_ref_ || !cuda_ref_->ready()) return false;
  // What a laptop's driver reports as free is gigabytes off. Only an allocation tells.
  MemorySlab all, room;
  if (!all.allocate(enc_glit_.payload_bytes(), MemKind::Device) ||
      !room.allocate(std::size_t{1} << 30, MemKind::Device)) {
    return false;
  }
  room.release();
  ScopedGpuIoSuspend io_guard(gpu_yield_);  // a call goes on meanwhile; other media waits
  if (!enc_glit_.load_payload_into(all.data(), true, nullptr)) return false;
  weights_ = std::move(all);
  return true;
}

bool Ltx25TextEncoderSlot::command(std::string_view cmd, std::string_view json_args,
                                   std::string* json_out, std::vector<std::byte>* /*bin_out*/,
                                   std::string* err_out) {
  if (cmd == "status") {
    if (json_out) {
      std::ostringstream ss;
      ss << "{\"ok\":true,\"arch\":\"ltx25_enc\",\"vocab_size\":" << tok_.vocab_size()
         << ",\"num_layers\":" << num_layers_ << ",\"encodes_completed\":" << encodes_completed_
         << ",\"last_total_ms\":" << last_timings_.total_ms
         << ",\"last_load_ms\":" << last_timings_.load_ms
         << ",\"last_gemma_ms\":" << last_timings_.gemma_ms
         << ",\"last_conn_ms\":" << last_timings_.conn_ms << "}";
      *json_out = ss.str();
    }
    return true;
  }

  if (cmd == "warmup") {
    keep_ = true;  // if not now, then at the first prompt that finds the room
    const bool kept = keep_weights();
    if (!kept && err_out) *err_out = "too little memory free to keep its weights yet: prompts stream them";
    return kept;
  }

  if (cmd == "give_way") {
    weights_.release();
    return true;
  }

  if (cmd == "encode") {
    std::string text, name = "custom", out_glit;
    (void)json::get_string(json_args, "prompt", text);
    if (text.empty()) (void)json::get_string(json_args, "text", text);
    (void)json::get_string(json_args, "name", name);
    (void)json::get_string(json_args, "out_glit", out_glit);
    if (out_glit.empty()) (void)json::get_string(json_args, "output_path", out_glit);
    if (text.empty()) {
      if (err_out) *err_out = "ltx25_enc encode requires 'prompt' or 'text'";
      return false;
    }
    if (out_glit.empty()) {
      if (err_out) *err_out = "ltx25_enc encode requires 'out_glit' or 'output_path'";
      return false;
    }

    std::vector<std::uint16_t> v_bf16, a_bf16;
    Ltx25EncTimings tm{};
    if (!encode_prompt(text, v_bf16, a_bf16, &tm, err_out)) return false;

    GlitWriter gw(ModelKind::VideoDit);
    gw.set_metadata_json("{\"arch\":\"ltx25_prompts\",\"names\":[\"" + json::escape(name) + "\"]}");
    if (!gw.add_tensor(name + ".v", DType::BF16, {1024u, static_cast<std::uint64_t>(v_dim_)},
                       v_bf16.data(), v_bf16.size() * 2) ||
        !gw.add_tensor(name + ".a", DType::BF16, {1024u, static_cast<std::uint64_t>(a_dim_)},
                       a_bf16.data(), a_bf16.size() * 2) ||
        !gw.write(out_glit, err_out)) {
      return false;
    }
    if (json_out) {
      std::ostringstream ss;
      ss << "{\"ok\":true,\"name\":\"" << json::escape(name) << "\",\"out_glit\":\""
         << json::escape(out_glit) << "\",\"tokens\":" << tm.num_tokens
         << ",\"load_ms\":" << tm.load_ms << ",\"gemma_ms\":" << tm.gemma_ms
         << ",\"agg_ms\":" << tm.agg_ms << ",\"conn_ms\":" << tm.conn_ms
         << ",\"total_ms\":" << tm.total_ms << "}";
      *json_out = ss.str();
    }
    return true;
  }

  if (err_out) *err_out = "unknown ltx25_enc command: " + std::string(cmd);
  return false;
}

}  // namespace glitter
