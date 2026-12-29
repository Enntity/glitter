#include "wander_bank.hpp"
#include "glitter/pose_join.hpp"

#include <fcntl.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <sstream>
#include <utility>

#if GLITTER_HAS_ZLIB
#include <zlib.h>
#endif

namespace glitter {

namespace {

std::string slurp(const std::string& path) {
  std::ifstream ifs(path, std::ios::binary);
  if (!ifs) return {};
  std::ostringstream oss;
  oss << ifs.rdbuf();
  return oss.str();
}

float srgb_to_lin(float c) {
  return (c > 0.04045f) ? std::pow((c + 0.055f) / 1.055f, 2.4f) : (c / 12.92f);
}

float lab_f(float t) {
  t = std::clamp(t, 1e-8f, 1.0f);
  return (t > 0.008856f) ? std::cbrt(t) : ((903.3f * t + 16.0f) / 116.0f);
}

}  // namespace

std::array<float, 6> compute_rgb_lab_stats(const std::uint8_t* rgb, std::size_t num_pixels) {
  double sL = 0, sa = 0, sb = 0, qL = 0, qa = 0, qb = 0;
  for (std::size_t i = 0; i < num_pixels; ++i) {
    const float r = static_cast<float>(rgb[i * 3 + 0]) / 255.0f;
    const float g = static_cast<float>(rgb[i * 3 + 1]) / 255.0f;
    const float b = static_cast<float>(rgb[i * 3 + 2]) / 255.0f;
    const float lr = srgb_to_lin(r), lg = srgb_to_lin(g), lb = srgb_to_lin(b);
    const float x = (0.4124564f * lr + 0.3575761f * lg + 0.1804375f * lb) / 0.95047f;
    const float y = (0.2126729f * lr + 0.7151522f * lg + 0.0721750f * lb);
    const float z = (0.0193339f * lr + 0.1191920f * lg + 0.9503041f * lb) / 1.08883f;
    const float fx = lab_f(x), fy = lab_f(y), fz = lab_f(z);
    const double L = 116.0 * fy - 16.0;
    const double a = 500.0 * (fx - fy);
    const double bv = 200.0 * (fy - fz);
    sL += L; sa += a; sb += bv;
    qL += L * L; qa += a * a; qb += bv * bv;
  }
  const double n = static_cast<double>(std::max<std::size_t>(1, num_pixels));
  const double mL = sL / n, ma = sa / n, mb = sb / n;
  return {static_cast<float>(mL),
          static_cast<float>(ma),
          static_cast<float>(mb),
          static_cast<float>(std::sqrt(std::max(qL / n - mL * mL, 1e-6))),
          static_cast<float>(std::sqrt(std::max(qa / n - ma * ma, 1e-6))),
          static_cast<float>(std::sqrt(std::max(qb / n - mb * mb, 1e-6)))};
}

namespace {
// Tiny JSON scanner for safetensors header & manifest clips.
struct TinyJson {
  const char* p;
  const char* end;
  void ws() {
    while (p < end && (*p == ' ' || *p == '\t' || *p == '\n' || *p == '\r')) ++p;
  }
  bool ch(char c) {
    ws();
    if (p < end && *p == c) {
      ++p;
      return true;
    }
    return false;
  }
  bool str(std::string& out) {
    ws();
    if (p >= end || *p != '"') return false;
    ++p;
    out.clear();
    while (p < end) {
      char c = *p++;
      if (c == '"') return true;
      if (c == '\\' && p < end) {
        out.push_back(*p++);
      } else {
        out.push_back(c);
      }
    }
    return false;
  }
  bool u64(std::uint64_t& out) {
    ws();
    if (p >= end || (*p < '0' || *p > '9')) return false;
    std::uint64_t v = 0;
    while (p < end && *p >= '0' && *p <= '9') v = v * 10 + static_cast<std::uint64_t>(*p++ - '0');
    out = v;
    return true;
  }
  bool f64(double& out) {
    ws();
    if (p >= end) return false;
    char* endp = nullptr;
    out = std::strtod(p, &endp);
    if (endp == p) return false;
    p = endp;
    return true;
  }
  bool boolean(bool& out) {
    ws();
    if (p + 4 <= end && std::memcmp(p, "true", 4) == 0) {
      p += 4;
      out = true;
      return true;
    }
    if (p + 5 <= end && std::memcmp(p, "false", 5) == 0) {
      p += 5;
      out = false;
      return true;
    }
    return false;
  }
  void skip() {
    ws();
    if (p >= end) return;
    if (*p == '"') {
      std::string d;
      str(d);
    } else if (*p == '{') {
      ++p;
      if (ch('}')) return;
      while (p < end) {
        std::string k;
        if (!str(k)) return;
        ch(':');
        skip();
        if (!ch(',')) {
          ch('}');
          return;
        }
      }
    } else if (*p == '[') {
      ++p;
      if (ch(']')) return;
      while (p < end) {
        skip();
        if (!ch(',')) {
          ch(']');
          return;
        }
      }
    } else {
      while (p < end && *p != ',' && *p != '}' && *p != ']' && *p != ' ' && *p != '\n' &&
             *p != '\r' && *p != '\t')
        ++p;
    }
  }
};

std::uint32_t crc32_buf(const std::uint8_t* data, std::size_t len, std::uint32_t seed = 0) {
  std::uint32_t crc = ~seed;
  for (std::size_t i = 0; i < len; ++i) {
    crc ^= data[i];
    for (int b = 0; b < 8; ++b) crc = (crc >> 1) ^ (0xEDB88320u & (0u - (crc & 1u)));
  }
  return ~crc;
}

void write_be32(FILE* f, std::uint32_t v) {
  const std::uint8_t b[4] = {static_cast<std::uint8_t>(v >> 24),
                             static_cast<std::uint8_t>(v >> 16),
                             static_cast<std::uint8_t>(v >> 8), static_cast<std::uint8_t>(v)};
  std::fwrite(b, 1, 4, f);
}

void write_png_chunk(FILE* f, const char type[4], const std::uint8_t* payload, std::size_t len) {
  write_be32(f, static_cast<std::uint32_t>(len));
  std::fwrite(type, 1, 4, f);
  if (len > 0) std::fwrite(payload, 1, len, f);
  std::uint32_t crc = crc32_buf(reinterpret_cast<const std::uint8_t*>(type), 4, 0);
  if (len > 0) crc = crc32_buf(payload, len, crc);
  write_be32(f, crc);
}

}  // namespace

std::vector<std::uint16_t> LatentClip::slice_temporal(int t_start, int len) const {
  std::vector<std::uint16_t> out(static_cast<std::size_t>(kLtxLatentC * len * kLtxSpatial), 0);
  if (!bf16_data || t_start < 0 || t_start + len > t_lat) return out;
  for (int c = 0; c < kLtxLatentC; ++c) {
    const std::size_t src =
        (static_cast<std::size_t>(c) * t_lat + t_start) * kLtxSpatial;
    const std::size_t dst = static_cast<std::size_t>(c) * len * kLtxSpatial;
    std::memcpy(out.data() + dst, bf16_data + src,
                static_cast<std::size_t>(len * kLtxSpatial) * 2);
  }
  return out;
}

std::vector<std::uint16_t> LatentClip::chunk_5(int chunk_idx, bool chunked_bookends) const {
  const int start_t =
      chunked_bookends ? (chunk_idx * 5) : std::min(chunk_idx * 3, std::max(0, t_lat - 5));
  return slice_temporal(start_t, 5);
}

std::vector<std::uint16_t> LatentClip::trailing_motion_2(int end_t) const {
  const int clamped = std::min(end_t, t_lat);
  return slice_temporal(std::max(0, clamped - 2), 2);
}

WanderBank::~WanderBank() { close(); }

WanderBank::WanderBank(WanderBank&& o) noexcept
    : mapped_(std::exchange(o.mapped_, nullptr)),
      file_bytes_(std::exchange(o.file_bytes_, 0)),
      entity_(std::move(o.entity_)),
      chunked_bookends_(o.chunked_bookends_),
      metas_(std::move(o.metas_)),
      idle_mood_families_(std::move(o.idle_mood_families_)),
      anchors_(std::move(o.anchors_)),
      faces_(std::move(o.faces_)),
      color_labs_(std::move(o.color_labs_)),
      color_rgbs_(std::move(o.color_rgbs_)),
      clips_(std::move(o.clips_)) {}

WanderBank& WanderBank::operator=(WanderBank&& o) noexcept {
  if (this != &o) {
    close();
    mapped_ = std::exchange(o.mapped_, nullptr);
    file_bytes_ = std::exchange(o.file_bytes_, 0);
    entity_ = std::move(o.entity_);
    chunked_bookends_ = o.chunked_bookends_;
    metas_ = std::move(o.metas_);
    idle_mood_families_ = std::move(o.idle_mood_families_);
    anchors_ = std::move(o.anchors_);
    faces_ = std::move(o.faces_);
    color_labs_ = std::move(o.color_labs_);
    color_rgbs_ = std::move(o.color_rgbs_);
    clips_ = std::move(o.clips_);
  }
  return *this;
}

void WanderBank::close() noexcept {
  if (mapped_) {
    ::munmap(mapped_, file_bytes_);
    mapped_ = nullptr;
    file_bytes_ = 0;
  }
  metas_.clear();
  idle_mood_families_.clear();
  anchors_.clear();
  faces_.clear();
  color_labs_.clear();
  color_rgbs_.clear();
  clips_.clear();
}

bool WanderBank::load(const std::string& safetensors_path, const std::string& manifest_path,
                      std::string* err_out) {
  close();
  // Only apply the shared-home contract to packs that declare chunked bookends.
  bool declared_bookends = false;
  chunked_bookends_ = true;
  const std::string mraw = slurp(manifest_path);
  if (mraw.empty()) {
    if (err_out) *err_out = "failed to read wander manifest: " + manifest_path;
    return false;
  }
  {
    TinyJson cur{mraw.data(), mraw.data() + mraw.size()};
    if (cur.ch('{') && !cur.ch('}')) {
      while (cur.p < cur.end) {
        std::string k;
        if (!cur.str(k)) break;
        cur.ch(':');
        if (k == "entity") {
          cur.str(entity_);
        } else if (k == "chunked_bookends") {
          cur.boolean(chunked_bookends_);
          declared_bookends = chunked_bookends_;
        } else if (k == "idle_mood_families") {
          if (cur.ch('{') && !cur.ch('}')) {
            while (cur.p < cur.end) {
              std::string fam_k;
              if (!cur.str(fam_k)) break;
              cur.ch(':');
              std::vector<std::string> vals;
              if (cur.ch('[') && !cur.ch(']')) {
                while (cur.p < cur.end) {
                  std::string fv;
                  if (cur.str(fv)) vals.push_back(std::move(fv));
                  if (!cur.ch(',')) { cur.ch(']'); break; }
                }
              } else {
                cur.skip();
              }
              idle_mood_families_[std::move(fam_k)] = std::move(vals);
              if (!cur.ch(',')) { cur.ch('}'); break; }
            }
          }
        } else if (k == "clips") {
          if (cur.ch('[') && !cur.ch(']')) {
            while (cur.p < cur.end) {
              if (!cur.ch('{')) break;
              WanderClipMeta cm{};
              if (!cur.ch('}')) {
                while (cur.p < cur.end) {
                  std::string ck;
                  if (!cur.str(ck)) break;
                  cur.ch(':');
                  if (ck == "id") cur.str(cm.id);
                  else if (ck == "mood") cur.str(cm.mood);
                  else if (ck == "anchor_mood") cur.str(cm.anchor_mood);
                  else if (ck == "playback_style") cur.str(cm.playback_style);
                  else if (ck == "one_shot") cur.boolean(cm.one_shot);
                  else if (ck == "bookended") cur.boolean(cm.bookended);
                  else if (ck == "is_base_idle") cur.boolean(cm.is_base_idle);
                  else if (ck == "duration_secs") cur.f64(cm.duration_secs);
                  else if (ck == "num_frames_25fps") {
                    std::uint64_t nf = 0;
                    if (cur.u64(nf)) cm.num_frames_25fps = static_cast<int>(nf);
                  }
                  else cur.skip();
                  if (!cur.ch(',')) { cur.ch('}'); break; }
                }
              }
              if (!cm.id.empty()) metas_.push_back(std::move(cm));
              if (!cur.ch(',')) { cur.ch(']'); break; }
            }
          }
        } else {
          cur.skip();
        }
        if (!cur.ch(',')) { cur.ch('}'); break; }
      }
    }
  }

  // 2. Zero-copy mmap safetensors bank
  const int fd = ::open(safetensors_path.c_str(), O_RDONLY);
  if (fd < 0) {
    if (err_out) *err_out = "failed to open wander bank: " + safetensors_path;
    return false;
  }
  struct stat st {};
  if (::fstat(fd, &st) != 0 || st.st_size < 16) {
    ::close(fd);
    if (err_out) *err_out = "wander bank file too small";
    return false;
  }
  file_bytes_ = static_cast<std::size_t>(st.st_size);
#ifdef MAP_POPULATE  // Linux: read it now, not in the middle of a call
  constexpr int kMap = MAP_PRIVATE | MAP_POPULATE;
#else
  constexpr int kMap = MAP_PRIVATE;
#endif
  mapped_ = ::mmap(nullptr, file_bytes_, PROT_READ, kMap, fd, 0);
  ::close(fd);
  if (mapped_ == MAP_FAILED) {
    mapped_ = nullptr;
    if (err_out) *err_out = "mmap failed on wander bank";
    return false;
  }
  // Read a clip from the disk only here. She would stand still while a slow one is waited for.
  (void)::mlock(mapped_, file_bytes_);  // as far as the system lets us

  const auto* base = static_cast<const std::uint8_t*>(mapped_);
  std::uint64_t hdr_len = 0;
  std::memcpy(&hdr_len, base, 8);
  if (8 + hdr_len > file_bytes_) {
    close();
    if (err_out) *err_out = "corrupt safetensors header in wander bank";
    return false;
  }
  const std::uint8_t* data_base = base + 8 + hdr_len;

  TinyJson cur{reinterpret_cast<const char*>(base + 8),
               reinterpret_cast<const char*>(base + 8 + hdr_len)};
  if (!cur.ch('{')) {
    close();
    if (err_out) *err_out = "invalid safetensors JSON";
    return false;
  }
  if (!cur.ch('}')) {
    while (cur.p < cur.end) {
      std::string tname;
      if (!cur.str(tname)) break;
      cur.ch(':');
      if (tname == "__metadata__") {
        cur.skip();
      } else if (cur.ch('{')) {
        std::string dtype;
        std::vector<std::uint64_t> shape;
        std::uint64_t off0 = 0, off1 = 0;
        if (!cur.ch('}')) {
          while (cur.p < cur.end) {
            std::string fk;
            if (!cur.str(fk)) break;
            cur.ch(':');
            if (fk == "dtype") {
              cur.str(dtype);
            } else if (fk == "shape") {
              if (cur.ch('[') && !cur.ch(']')) {
                while (cur.p < cur.end) {
                  std::uint64_t d = 0;
                  cur.u64(d);
                  shape.push_back(d);
                  if (!cur.ch(',')) { cur.ch(']'); break; }
                }
              }
            } else if (fk == "data_offsets") {
              if (cur.ch('[')) {
                cur.u64(off0);
                cur.ch(',');
                cur.u64(off1);
                cur.ch(']');
              }
            } else {
              cur.skip();
            }
            if (!cur.ch(',')) { cur.ch('}'); break; }
          }
        }
        const std::uint8_t* ptr = data_base + off0;
        if (tname.rfind("anchor.", 0) == 0 && dtype == "BF16" && shape.size() == 4) {
          anchors_[tname.substr(7)] = LatentClip{
              static_cast<int>(shape[1]), reinterpret_cast<const std::uint16_t*>(ptr)};
        } else if (tname.rfind("face.", 0) == 0 && dtype == "BF16" && shape.size() == 4) {
          faces_[tname.substr(5)] = LatentClip{
              static_cast<int>(shape[1]), reinterpret_cast<const std::uint16_t*>(ptr)};
        } else if (tname.rfind("clip.", 0) == 0 && dtype == "BF16" && shape.size() == 4) {
          clips_[tname.substr(5)] = LatentClip{
              static_cast<int>(shape[1]), reinterpret_cast<const std::uint16_t*>(ptr)};
        } else if (tname.rfind("color.", 0) == 0 && dtype == "U8" && off1 > off0) {
          const std::string mkey = tname.substr(6);
          color_labs_[mkey] = compute_rgb_lab_stats(ptr, (off1 - off0) / 3);
          if ((off1 - off0) == static_cast<std::size_t>(kVideoW) * kVideoH * 3) {
            color_rgbs_[mkey] = ptr;
          }
        }
      }
      if (!cur.ch(',')) { cur.ch('}'); break; }
    }
  }

  if (anchors_.empty()) {
    close();
    if (err_out) *err_out = "wander bank contains no anchor.* tensors";
    return false;
  }

  // Older Studio compilers captured the middle of an idle as anchor.<mood>.
  // FlashHead then changed both portrait and Lab target at the first silent
  // frame, even though that idle starts and ends at the neutral bookend.
  // Resolve once, without rewriting the sealed pack or changing mood routing.
  // Preserve named homes and unbookended material, including mixed banks.
  if (declared_bookends && anchors_.count("neutral")) {
    for (auto& [mood, anchor] : anchors_) {
      if (mood == "neutral") continue;
      bool shared_idle = false;
      bool independent = false;
      for (const auto& m : metas_) {
        if (!clips_.count(m.id)) continue;
        if (m.anchor_mood == mood) independent = true;
        if (m.one_shot || m.mood != mood) continue;
        if (!m.bookended || (!m.anchor_mood.empty() && m.anchor_mood != "neutral")) {
          independent = true;
        } else {
          shared_idle = true;
        }
      }
      if (!shared_idle || independent) continue;
      anchor = anchors_.at("neutral");
      // Lookup already falls back to neutral. Never retain the old pose's
      // exposure when only the neutral latent was provided.
      color_labs_.erase(mood);
      color_rgbs_.erase(mood);
    }
  }
  return true;
}

std::string WanderBank::canonicalize_mood(const std::string& requested) const {
  std::string q;
  q.reserve(requested.size());
  for (unsigned char c : requested) {
    if (std::isspace(c) || c == '_') {
      if (!q.empty() && q.back() != '-') q.push_back('-');
    } else {
      q.push_back(static_cast<char>(std::tolower(c)));
    }
  }
  while (!q.empty() && q.back() == '-') q.pop_back();
  if (q.empty() || q == "none") return {};

  auto has_mood = [&](const std::string& m) {
    return anchors_.count(m) > 0 || faces_.count(m) > 0 || clips_.count(m) > 0 || idle_mood_families_.count(m) > 0;
  };
  auto first_available = [&](std::initializer_list<const char*> cands) -> std::string {
    for (const char* c : cands) {
      if (has_mood(c)) return c;
    }
    return {};
  };

  if (has_mood(q)) return q;

  // Resolve common semantic aliases and natural emotion/gesture words to real pack moods
  if (q == "smile" || q == "smiling" || q == "smiles" || q == "big-smile" || q == "grin" ||
      q == "grinning" || q == "happy" || q == "cheerful" || q == "joy" || q == "joyful" ||
      q == "beaming" || q == "beam" || q == "delighted") {
    if (auto m = first_available({"smile", "warm"}); !m.empty()) return m;
  }
  if (q == "laugh" || q == "laughs" || q == "laughing" || q == "chuckle" || q == "chuckles" ||
      q == "chuckling" || q == "giggle" || q == "giggles" || q == "giggling" || q == "haha") {
    if (auto m = first_available({"laugh", "smile", "warm"}); !m.empty()) return m;
  }
  if (q == "angry" || q == "mad" || q == "pissed" || q == "pissed-off" || q == "furious" ||
      q == "rage" || q == "annoyed" || q == "glare" || q == "glares" || q == "scowl" ||
      q == "scowls" || q == "scowling" || q == "stern" || q == "grumpy" || q == "irritated" ||
      q == "frustrated") {
    if (auto m = first_available({"angry", "frown", "uneasy", "smug"}); !m.empty()) return m;
  }
  if (q == "frown" || q == "frowns" || q == "frowning" || q == "sad" || q == "upset" ||
      q == "worried" || q == "concerned" || q == "sorry" || q == "sympathetic" ||
      q == "disappointed" || q == "unhappy" || q == "pout" || q == "uneasy" || q == "moved" ||
      q == "sigh" || q == "sighs") {
    if (auto m = first_available({"frown", "uneasy", "think"}); !m.empty()) return m;
  }
  if (q == "surprised" || q == "surprise" || q == "shocked" || q == "amazed" ||
      q == "astonished" || q == "wow" || q == "whoa" || q == "gasp" || q == "gasps" ||
      q == "startled" || q == "excited" || q == "amped" || q == "wide-eyed") {
    if (auto m = first_available({"surprised", "amped", "smile", "curious"}); !m.empty()) return m;
  }
  if (q == "wry" || q == "amused" || q == "playful" || q == "smirk" || q == "smirks" ||
      q == "smirking" || q == "cheeky" || q == "mischievous" || q == "sarcastic" ||
      q == "teasing") {
    if (auto m = first_available({"smug", "warm"}); !m.empty()) return m;
  }
  if (q == "focused" || q == "ponder" || q == "ponders" || q == "pondering" || q == "thinking" ||
      q == "thinks" || q == "concentrated" || q == "thoughtful" || q == "hmm") {
    if (auto m = first_available({"think", "curious"}); !m.empty()) return m;
  }
  if (q == "interested" || q == "listen" || q == "listening" || q == "intrigued" ||
      q == "inquisitive" || q == "tilts-head") {
    if (auto m = first_available({"curious", "warm"}); !m.empty()) return m;
  }
  if (q == "calm" || q == "soft" || q == "gentle" || q == "relaxed" || q == "friendly" ||
      q == "kind" || q == "welcome" || q == "idle") {
    if (auto m = first_available({"warm", "neutral"}); !m.empty()) return m;
  }
  if (q == "hi" || q == "hello" || q == "greet" || q == "greeting" || q == "bye" ||
      q == "goodbye" || q == "waves" || q == "waving") {
    if (auto m = first_available({"wave", "warm"}); !m.empty()) return m;
  }
  if (q == "yes" || q == "agree" || q == "confirm" || q == "nods" || q == "nodding") {
    if (auto m = first_available({"nod", "warm"}); !m.empty()) return m;
  }
  if (q == "no" || q == "disagree" || q == "nope" || q == "shake" || q == "shakes-head" ||
      q == "headshake" || q == "head-shake" || q == "shaking") {
    if (auto m = first_available({"head-shake", "frown", "neutral"}); !m.empty()) return m;
  }
  if (q == "look-up" || q == "lookup" || q == "looks-up" || q == "looking-up" ||
      q == "glance-up" || q == "up" || q == "ceiling" || q == "sky") {
    if (auto m = first_available({"look-up", "curious"}); !m.empty()) return m;
  }
  if (q == "look-down" || q == "lookdown" || q == "looks-down" || q == "looking-down" ||
      q == "glance-down" || q == "down") {
    if (auto m = first_available({"look-down", "think"}); !m.empty()) return m;
  }
  if (q == "look-left" || q == "lookleft" || q == "looks-left" || q == "looking-left" ||
      q == "glance-left" || q == "turn-left" || q == "left") {
    if (auto m = first_available({"look-left", "curious"}); !m.empty()) return m;
  }
  if (q == "look-right" || q == "lookright" || q == "looks-right" || q == "looking-right" ||
      q == "glance-right" || q == "turn-right" || q == "right") {
    if (auto m = first_available({"look-right", "curious"}); !m.empty()) return m;
  }
  if (q == "shrug" || q == "shrugs" || q == "shrugging" || q == "idk" || q == "dunno" ||
      q == "whatever" || q == "who-knows") {
    if (auto m = first_available({"shrug", "smug"}); !m.empty()) return m;
  }
  if (q == "wink" || q == "winks" || q == "winking" || q == "playful-wink") {
    if (auto m = first_available({"wink", "smug"}); !m.empty()) return m;
  }
  if (q == "eye-roll" || q == "eyeroll" || q == "roll-eyes" || q == "rolls-eyes" ||
      q == "rolling-eyes" || q == "oh-please") {
    if (auto m = first_available({"eye-roll", "smug"}); !m.empty()) return m;
  }
  if (q == "thumbs-up" || q == "thumbsup" || q == "thumb-up" || q == "thumbs" ||
      q == "nice" || q == "good-job" || q == "approve") {
    if (auto m = first_available({"thumbs-up", "smile", "warm"}); !m.empty()) return m;
  }

  if (has_mood(q)) return q;
  return q;
}

bool WanderBank::is_oneshot_mood(const std::string& requested) const {
  const std::string canon = canonicalize_mood(requested);
  if (canon.empty()) return false;
  // Studio labels actions with the expression they return to. That does
  // not make "warm" (or another base mood) an alias for the first action.
  if (clips_.count(canon)) {
    for (const auto& m : metas_)
      if (m.id == canon) return m.one_shot;
  }
  if (anchors_.count(canon) || faces_.count(canon) || idle_mood_families_.count(canon)) return false;
  bool action = false;
  for (const auto& m : metas_) {
    if (m.mood != canon || !clips_.count(m.id)) continue;
    if (!m.one_shot) return false;
    action = true;  // Legacy banks can have several takes of one gesture.
  }
  return action;
}

std::vector<std::uint16_t> WanderBank::pure_anchor(const std::string& mood) const {
  const std::string canon = canonicalize_mood(mood);
  auto it = anchors_.find(canon);
  if (it == anchors_.end()) it = anchors_.find(mood);
  if (it == anchors_.end()) it = anchors_.find("neutral");
  if (it == anchors_.end()) it = anchors_.begin();
  const LatentClip& a = it->second;
  return a.slice_temporal(0, std::min(5, a.t_lat));
}

std::vector<std::uint16_t> WanderBank::speaking_face(const std::string& mood) const {
  const auto it = faces_.find(canonicalize_mood(mood));
  return it == faces_.end() ? pure_anchor(mood) : it->second.slice_temporal(0, std::min(5, it->second.t_lat));
}

bool WanderBank::color_lab(const std::string& mood, float out_lab[6]) const {
  const std::string canon = canonicalize_mood(mood);
  auto it = color_labs_.find(canon);
  if (it == color_labs_.end()) it = color_labs_.find(mood);
  if (it == color_labs_.end()) it = color_labs_.find("neutral");
  if (it == color_labs_.end()) it = color_labs_.begin();
  if (it == color_labs_.end()) return false;
  for (int i = 0; i < 6; ++i) out_lab[i] = it->second[i];
  return true;
}

const std::uint8_t* WanderBank::color_rgb(const std::string& mood) const noexcept {
  if (!loaded() || color_rgbs_.empty()) return nullptr;
  if (!mood.empty()) {
    const std::string canon = canonicalize_mood(mood);
    if (auto it = color_rgbs_.find(canon); it != color_rgbs_.end()) return it->second;
    if (auto it = color_rgbs_.find(mood); it != color_rgbs_.end()) return it->second;
  }
  if (auto it = color_rgbs_.find("neutral"); it != color_rgbs_.end()) return it->second;
  if (auto it = color_rgbs_.find("warm"); it != color_rgbs_.end()) return it->second;
  return color_rgbs_.begin()->second;
}

const LatentClip* WanderBank::clip(const std::string& id) const {
  auto it = clips_.find(id);
  return (it != clips_.end()) ? &it->second : nullptr;
}

bool WanderBank::rests_like(const WanderBank& was) const {
  const auto same = [](const LatentClip& a, const LatentClip& b) {
    return a.t_lat == b.t_lat &&
           std::equal(a.bf16_data, a.bf16_data + static_cast<std::size_t>(a.t_lat) * kLtxLatentC * kLtxSpatial,
                      b.bf16_data);
  };
  if (chunked_bookends_ != was.chunked_bookends_ || idle_mood_families_ != was.idle_mood_families_ ||
      color_labs_ != was.color_labs_ || anchors_.size() != was.anchors_.size())
    return false;
  for (const auto& [mood, anchor] : anchors_) {
    const auto it = was.anchors_.find(mood);
    if (it == was.anchors_.end() || !same(anchor, it->second)) return false;
  }
  // The scheduler deals idles in the order they are listed.
  const auto rests = [](const WanderBank& bank) {
    std::vector<const WanderClipMeta*> out;
    for (const auto& meta : bank.metas_)
      if (!meta.one_shot && bank.clip(meta.id)) out.push_back(&meta);
    return out;
  };
  const auto now = rests(*this), before = rests(was);
  return std::equal(now.begin(), now.end(), before.begin(), before.end(),
                    [&](const WanderClipMeta* a, const WanderClipMeta* b) {
                      return a->id == b->id && a->mood == b->mood && a->is_base_idle == b->is_base_idle &&
                             a->playback_style == b->playback_style && same(*clip(a->id), *was.clip(b->id));
                    });
}

std::vector<std::string> WanderBank::available_moods() const {
  std::vector<std::string> out;
  for (const auto& [m, _] : anchors_) out.push_back(m);
  for (const auto& m : metas_) {
    if (!m.one_shot && m.bookended && clips_.count(m.id) && idle_mood_families_.count(m.mood))
      out.push_back(m.mood);
  }
  std::sort(out.begin(), out.end());
  out.erase(std::unique(out.begin(), out.end()), out.end());
  return out;
}

std::vector<std::string> WanderBank::gesture_clips() const {
  std::vector<std::string> out;
  for (const auto& m : metas_) {
    if (m.one_shot) out.push_back(m.id);
  }
  return out;
}

const LatentClip* WanderBank::pick_idle_clip(const std::string& sticky_mood, std::size_t cursor,
                                             std::string* clip_id_out) const {
  const std::string canon = canonicalize_mood(sticky_mood);
  std::vector<std::string> exact;
  std::vector<std::string> fallback;
  for (const auto& m : metas_) {
    if (!m.one_shot && clips_.count(m.id)) {
      if (m.mood == canon || m.mood == sticky_mood) exact.push_back(m.id);
      else if (m.mood == "warm" || m.mood == "neutral") fallback.push_back(m.id);
    }
  }
  const auto& candidates = !exact.empty() ? exact : fallback;
  if (!candidates.empty()) {
    const std::string& chosen = candidates[cursor % candidates.size()];
    if (clip_id_out) *clip_id_out = chosen;
    return &clips_.at(chosen);
  }
  if (!clips_.empty()) {
    std::vector<std::string> any;
    for (const auto& [cid, _] : clips_) any.push_back(cid);
    const std::string& chosen = any[cursor % any.size()];
    if (clip_id_out) *clip_id_out = chosen;
    return &clips_.at(chosen);
  }
  return nullptr;
}

std::vector<std::string> WanderBank::allowed_idle_moods(const std::string& sticky_mood) const {
  const std::string canon = canonicalize_mood(sticky_mood);
  if (!canon.empty()) {
    auto it = idle_mood_families_.find(canon);
    if (it != idle_mood_families_.end() && !it->second.empty()) return it->second;
  }
  auto it = idle_mood_families_.find(sticky_mood);
  if (it != idle_mood_families_.end() && !it->second.empty()) return it->second;
  if (canon == "neutral" || canon.empty()) return {"warm", "neutral"};
  return {canon};
}

const WanderClipMeta* WanderBank::clip_meta(const std::string& id) const {
  for (const auto& m : metas_) {
    if (m.id == id) return &m;
  }
  return nullptr;
}

std::string WanderBank::clip_mood(const std::string& id) const {
  if (const auto* m = clip_meta(id)) {
    if (!m->mood.empty()) return m->mood;
  }
  return id;
}

std::string WanderBank::clip_anchor_mood(const std::string& id) const {
  if (const auto* m = clip_meta(id)) {
    if (!m->anchor_mood.empty()) return m->anchor_mood;
  }
  return "neutral";
}

std::string WanderBank::base_idle_anchor_for_mood(const std::string& sticky_mood) const {
  const auto allowed = allowed_idle_moods(sticky_mood);
  const std::string primary = allowed.empty() ? canonicalize_mood(sticky_mood) : allowed[0];
  for (const auto& m : metas_) {
    if (m.one_shot || !m.bookended || !m.is_base_idle || !clips_.count(m.id)) continue;
    if (m.mood == primary && !m.anchor_mood.empty()) return m.anchor_mood;
  }
  return "neutral";
}

std::string WanderBank::resolve_gesture_clip(const std::string& requested) const {
  std::string q;
  q.reserve(requested.size());
  for (unsigned char c : requested) {
    if (std::isspace(c) || c == '_') {
      if (!q.empty() && q.back() != '-') q.push_back('-');
    } else {
      q.push_back(static_cast<char>(std::tolower(c)));
    }
  }
  while (!q.empty() && q.back() == '-') q.pop_back();
  if (q.empty() || q == "none") return {};
  if (clips_.count(q)) return q;

  const std::string canon = canonicalize_mood(q);
  if (clips_.count(canon)) return canon;
  const bool action = is_oneshot_mood(canon);
  for (const auto& m : metas_) {
    if (m.one_shot == action && clips_.count(m.id) && (m.mood == canon || m.mood == q)) {
      return m.id;
    }
  }
  return {};
}

void blend_home_seam(const std::uint8_t* prev_frame, std::vector<std::uint8_t>& rgb_chunk,
                     int n_blend) {
  constexpr std::size_t kFrameBytes = static_cast<std::size_t>(kVideoW) * kVideoH * 3;
  if (!prev_frame || rgb_chunk.size() < kFrameBytes || n_blend <= 0) return;
  // Four-frame home feathers are silent transitions. Explicit scene
  // crossfades and speech blends keep their requested timing.
  if (n_blend == 4 && pose_join::join(prev_frame, rgb_chunk)) return;
  const int total_frames = static_cast<int>(rgb_chunk.size() / kFrameBytes);
  const int frames = std::min(total_frames, n_blend);
  constexpr float kPi = 3.14159265358979323846f;
  for (int fi = 0; fi < frames; ++fi) {
    const float t = (static_cast<float>(fi) + 0.5f) / static_cast<float>(frames);
    const float alpha = 0.5f - 0.5f * std::cos(kPi * t);
    const float inv = 1.0f - alpha;
    std::uint8_t* dst = rgb_chunk.data() + static_cast<std::size_t>(fi) * kFrameBytes;
    for (std::size_t i = 0; i < kFrameBytes; ++i) {
      const float v = inv * static_cast<float>(prev_frame[i]) + alpha * static_cast<float>(dst[i]);
      dst[i] = static_cast<std::uint8_t>(std::clamp(std::lround(v), 0l, 255l));
    }
  }
}

bool write_rgb_strip_png(const std::string& path, const std::vector<const std::uint8_t*>& frames,
                         std::string* err_out) {
  if (frames.empty()) {
    if (err_out) *err_out = "cannot write empty PNG strip";
    return false;
  }
  const std::uint32_t w = static_cast<std::uint32_t>(kVideoW * frames.size());
  const std::uint32_t h = static_cast<std::uint32_t>(kVideoH);
  const std::size_t row_bytes = static_cast<std::size_t>(w) * 3;
  std::vector<std::uint8_t> raw(static_cast<std::size_t>(h) * (1 + row_bytes), 0);
  for (std::uint32_t y = 0; y < h; ++y) {
    std::uint8_t* dst = raw.data() + static_cast<std::size_t>(y) * (1 + row_bytes);
    dst[0] = 0;  // PNG filter type None
    for (std::size_t fi = 0; fi < frames.size(); ++fi) {
      std::memcpy(dst + 1 + fi * kVideoW * 3,
                  frames[fi] + static_cast<std::size_t>(y) * kVideoW * 3, kVideoW * 3);
    }
  }

  std::vector<std::uint8_t> zbuf;
#if GLITTER_HAS_ZLIB
  uLongf dst_len = compressBound(static_cast<uLong>(raw.size()));
  zbuf.resize(dst_len);
  if (compress2(zbuf.data(), &dst_len, raw.data(), static_cast<uLong>(raw.size()), 1) != Z_OK) {
    if (err_out) *err_out = "zlib compress2 failed";
    return false;
  }
  zbuf.resize(dst_len);
#else
  // Valid uncompressed zlib stream (RFC 1950 + stored DEFLATE blocks) — zero external deps!
  zbuf.push_back(0x78);
  zbuf.push_back(0x01);
  std::uint32_t s1 = 1, s2 = 0;
  std::size_t pos = 0;
  while (pos < raw.size()) {
    const std::size_t blk = std::min<std::size_t>(65535, raw.size() - pos);
    const bool final_blk = (pos + blk == raw.size());
    zbuf.push_back(final_blk ? 0x01 : 0x00);
    const std::uint16_t len16 = static_cast<std::uint16_t>(blk);
    const std::uint16_t nlen16 = static_cast<std::uint16_t>(~len16);
    zbuf.push_back(static_cast<std::uint8_t>(len16 & 0xFF));
    zbuf.push_back(static_cast<std::uint8_t>(len16 >> 8));
    zbuf.push_back(static_cast<std::uint8_t>(nlen16 & 0xFF));
    zbuf.push_back(static_cast<std::uint8_t>(nlen16 >> 8));
    zbuf.insert(zbuf.end(), raw.begin() + static_cast<std::ptrdiff_t>(pos),
                raw.begin() + static_cast<std::ptrdiff_t>(pos + blk));
    for (std::size_t i = 0; i < blk; ++i) {
      s1 = (s1 + raw[pos + i]) % 65521;
      s2 = (s2 + s1) % 65521;
    }
    pos += blk;
  }
  const std::uint32_t adler = (s2 << 16) | s1;
  zbuf.push_back(static_cast<std::uint8_t>(adler >> 24));
  zbuf.push_back(static_cast<std::uint8_t>(adler >> 16));
  zbuf.push_back(static_cast<std::uint8_t>(adler >> 8));
  zbuf.push_back(static_cast<std::uint8_t>(adler));
#endif

  FILE* f = std::fopen(path.c_str(), "wb");
  if (!f) {
    if (err_out) *err_out = "failed to create PNG: " + path;
    return false;
  }
  static constexpr std::uint8_t kSig[8] = {137, 80, 78, 71, 13, 10, 26, 10};
  std::fwrite(kSig, 1, 8, f);
  std::uint8_t ihdr[13]{};
  ihdr[0] = static_cast<std::uint8_t>(w >> 24);
  ihdr[1] = static_cast<std::uint8_t>(w >> 16);
  ihdr[2] = static_cast<std::uint8_t>(w >> 8);
  ihdr[3] = static_cast<std::uint8_t>(w);
  ihdr[4] = static_cast<std::uint8_t>(h >> 24);
  ihdr[5] = static_cast<std::uint8_t>(h >> 16);
  ihdr[6] = static_cast<std::uint8_t>(h >> 8);
  ihdr[7] = static_cast<std::uint8_t>(h);
  ihdr[8] = 8;  // bit depth
  ihdr[9] = 2;  // RGB
  write_png_chunk(f, "IHDR", ihdr, 13);
  write_png_chunk(f, "IDAT", zbuf.data(), zbuf.size());
  write_png_chunk(f, "IEND", nullptr, 0);
  std::fclose(f);
  return true;
}

}  // namespace glitter
