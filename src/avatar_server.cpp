#include "glitter/avatar_server.hpp"

#include <arpa/inet.h>
#include <netinet/in.h>
#include <netinet/tcp.h>
#include <poll.h>
#include <signal.h>
#include <sys/socket.h>
#include <sys/wait.h>
#include <unistd.h>

#include <algorithm>
#include <atomic>
#include <cctype>
#include <chrono>
#include <cmath>
#include <condition_variable>
#include <cstdio>
#include <cstring>
#include <deque>
#include <filesystem>
#include <fstream>
#include <mutex>
#include <sstream>
#include <string>
#include <string_view>
#include <thread>
#include <unordered_map>
#include <unordered_set>
#include <vector>

#include "glitter/audio_io.hpp"
#include "glitter/format.hpp"
#include "glitter/priority_gpu_lock.hpp"

namespace glitter {

namespace {

constexpr std::uint32_t kPcm44Rate = 44100;
constexpr std::size_t kChunkPcm44Samples = 42336;   // 960 ms @ 44.1 kHz (24f @ 25 fps)
constexpr std::size_t kW2vWin16kSamples = 32000;    // 2.0 s @ 16 kHz
constexpr std::size_t kChunkPcm16kSamples = 15360;  // 960 ms @ 16 kHz
constexpr std::size_t kLeadInPcm44Samples = 882;    // 20 ms crisp opening lead-in @ 44.1 kHz
constexpr std::size_t kBreathPcm44Samples = 882;    // 20 ms natural inter-segment breath @ 44.1 kHz (after trimming Drama 3's trailing EOS silence to <= 50 ms)
constexpr std::size_t kMaxSegmentTailSilence44 = 2205;  // 50 ms max kept trailing silence between queued segments @ 44.1 kHz
constexpr int kMaxSpeechFrames = 640;               // ~29.7 s per segment guard
constexpr std::size_t kRgbFrameBytes = 512u * 512u * 3u;

std::atomic<bool> g_stop_server{false};

void handle_sigint(int) { g_stop_server.store(true); }

struct StandardMotionDef {
  const char* id;
  const char* title;
  const char* category;  // "idle" | "emotion" | "gesture"
  const char* mood;
  bool one_shot;
  bool decoupled;
  const char* prompt_key;
  const char* fallback_key;
  const char* prompt_text;
};

constexpr StandardMotionDef kStandardMotions[] = {
    {"idle-warm", "Warm Presence Idle", "idle", "warm", false, false, "std_idle_warm",
     "pixel_idle", "A relaxed natural breathing idle with soft blinks and warm eye contact."},
    {"idle-curious", "Curious Idle", "idle", "curious", false, false, "std_idle_curious",
     "pixel_idle", "An attentive curious expression with a gentle head tilt and soft natural blinks."},
    {"idle-think", "Thoughtful Idle", "idle", "think", false, false, "std_idle_think",
     "pixel_idle", "A brief thoughtful pause glancing slightly upward with relaxed natural motion."},
    {"idle-smug", "Confident Idle", "idle", "smug", false, false, "std_idle_smug",
     "pixel_idle", "A relaxed confident half-smile with calm eye contact and subtle breathing."},
    {"idle-fidget", "Natural Shift Idle", "idle", "fidget", false, false, "std_idle_fidget",
     "pixel_idle", "A subtle natural posture shift and relaxed glance before settling back comfortably."},
    {"smile", "Warm Smile", "emotion", "warm", true, false, "std_smile", "pixel_idle",
     "A genuine warm smile slowly blooming with relaxed eyes."},
    {"laugh", "Natural Laugh", "emotion", "warm", true, true, "std_laugh", "pixel_simple_wave",
     "A light natural joyful laugh with gentle shoulder movement."},
    {"nod", "Listening Nod", "gesture", "warm", true, true, "std_nod", "pixel_simple_wave",
     "A natural friendly nod of agreement while keeping relaxed eye contact."},
    {"head-shake", "Gentle Head Shake", "gesture", "warm", true, true, "std_head_shake",
     "pixel_simple_wave", "A gentle natural side-to-side head shake."},
    {"wave", "Friendly Wave", "gesture", "warm", true, true, "std_wave", "pixel_simple_wave",
     "Give a natural friendly wave to the camera."},
    {"thumbs-up", "Thumbs Up", "gesture", "warm", true, true, "std_thumbs_up",
     "pixel_simple_thumbsup", "Give a casual enthusiastic thumbs-up with a warm smile."},
    {"peace", "Peace Sign", "gesture", "warm", true, true, "std_peace", "pixel_simple_peace",
     "Hold up a playful peace sign with a natural smile."},
    {"shrug", "Casual Shrug", "gesture", "warm", true, true, "std_shrug", "pixel_simple_wave",
     "Give a casual natural shrug with relaxed shoulders and an expressive glance."},
    {"wink", "Playful Wink", "gesture", "warm", true, false, "std_wink", "pixel_idle",
     "Give a playful quick wink with a slight natural smile."},
    {"eye-roll", "Amused Eye Roll", "gesture", "warm", true, false, "std_eye_roll", "pixel_idle",
     "Give a lighthearted amused eye roll with a subtle smirk."},
};

std::string canon_motion_id(std::string_view raw) {
  std::string out;
  out.reserve(raw.size());
  for (unsigned char c : raw) {
    if (std::isspace(c) || c == '_' || c == '-') {
      if (!out.empty() && out.back() != '-') out.push_back('-');
    } else {
      out.push_back(static_cast<char>(std::tolower(c)));
    }
  }
  while (!out.empty() && out.back() == '-') out.pop_back();
  if (out == "idle-breathe" || out == "warm-presence-a" || out == "warm-presence-b") return "idle-warm";
  if (out == "curious-a") return "idle-curious";
  if (out == "think-a" || out == "ponder") return "idle-think";
  if (out == "smug-a") return "idle-smug";
  if (out == "fidget-shift") return "idle-fidget";
  if (out == "nod-a" || out == "yes" || out == "agree" || out == "nods") return "nod";
  if (out == "no" || out == "nope" || out == "headshake") return "head-shake";
  if (out == "hi" || out == "hello" || out == "greet" || out == "waves") return "wave";
  if (out == "thumbsup" || out == "approve") return "thumbs-up";
  if (out == "peace-sign" || out == "v-sign") return "peace";
  if (out == "shrugs" || out == "dunno") return "shrug";
  if (out == "winks" || out == "playful-wink") return "wink";
  if (out == "eyeroll" || out == "oh-you") return "eye-roll";
  if (out == "chuckle" || out == "laughs") return "laugh";
  return out;
}

const StandardMotionDef* find_standard_motion(std::string_view raw) {
  const std::string cid = canon_motion_id(raw);
  for (const auto& def : kStandardMotions) {
    if (cid == def.id) return &def;
  }
  return nullptr;
}

std::string base64_encode_bytes(const void* data, std::size_t len) {
  static constexpr char kTab[] =
      "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
  const auto* p = static_cast<const std::uint8_t*>(data);
  std::string out;
  out.reserve(((len + 2) / 3) * 4);
  for (std::size_t i = 0; i < len; i += 3) {
    const std::uint32_t v0 = p[i];
    const std::uint32_t v1 = (i + 1 < len) ? p[i + 1] : 0u;
    const std::uint32_t v2 = (i + 2 < len) ? p[i + 2] : 0u;
    const std::uint32_t tri = (v0 << 16) | (v1 << 8) | v2;
    out.push_back(kTab[(tri >> 18) & 63u]);
    out.push_back(kTab[(tri >> 12) & 63u]);
    out.push_back((i + 1 < len) ? kTab[(tri >> 6) & 63u] : '=');
    out.push_back((i + 2 < len) ? kTab[tri & 63u] : '=');
  }
  return out;
}

bool base64_decode_bytes(std::string_view in, std::vector<std::uint8_t>& out) {
  const std::size_t comma = in.find(',');
  if (in.rfind("data:", 0) == 0 && comma != std::string_view::npos) {
    in = in.substr(comma + 1);
  }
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
  out.reserve((in.size() * 3) / 4);
  int val = 0;
  int valb = -8;
  for (unsigned char c : in) {
    if (std::isspace(c)) continue;
    const int d = kDec[c];
    if (d == -2) break;
    if (d < 0) return false;
    val = (val << 6) + d;
    valb += 6;
    if (valb >= 0) {
      out.push_back(static_cast<std::uint8_t>((val >> valb) & 0xFF));
      valb -= 8;
    }
  }
  return !out.empty();
}

bool parse_json_string_array(std::string_view obj, std::string_view key,
                             std::vector<std::string>& out) {
  out.clear();
  const std::string needle = "\"" + std::string(key) + "\"";
  std::size_t pos = obj.find(needle);
  if (pos == std::string_view::npos) return false;
  pos = obj.find(':', pos + needle.size());
  if (pos == std::string_view::npos) return false;
  ++pos;
  while (pos < obj.size() && std::isspace(static_cast<unsigned char>(obj[pos]))) ++pos;
  if (pos >= obj.size() || obj[pos] != '[') return false;
  ++pos;
  while (pos < obj.size()) {
    while (pos < obj.size() && (std::isspace(static_cast<unsigned char>(obj[pos])) || obj[pos] == ','))
      ++pos;
    if (pos >= obj.size() || obj[pos] == ']') return true;
    if (obj[pos] != '"') return !out.empty();
    ++pos;
    std::string item;
    while (pos < obj.size() && obj[pos] != '"') {
      if (obj[pos] == '\\' && pos + 1 < obj.size()) {
        ++pos;
        const char esc = obj[pos];
        if (esc == 'n') item.push_back('\n');
        else if (esc == 'r') item.push_back('\r');
        else if (esc == 't') item.push_back('\t');
        else item.push_back(esc);
      } else {
        item.push_back(obj[pos]);
      }
      ++pos;
    }
    if (pos < obj.size() && obj[pos] == '"') ++pos;
    out.push_back(std::move(item));
  }
  return !out.empty();
}

bool read_file_bytes(const std::string& p, std::vector<std::uint8_t>& out) {
  std::ifstream ifs(p, std::ios::binary);
  if (!ifs) return false;
  ifs.seekg(0, std::ios::end);
  const std::streamoff sz = ifs.tellg();
  if (sz <= 0) return false;
  ifs.seekg(0, std::ios::beg);
  out.resize(static_cast<std::size_t>(sz));
  ifs.read(reinterpret_cast<char*>(out.data()), sz);
  return static_cast<bool>(ifs);
}

bool encode_rgb24_to_mp4(const void* rgb_data, std::size_t rgb_bytes, int w, int h, int fps,
                         const std::string& wav_path, const std::string& out_mp4,
                         std::string* err_out) {
  if (!rgb_data || rgb_bytes == 0 || w <= 0 || h <= 0 || fps <= 0 || out_mp4.empty()) {
    if (err_out) *err_out = "encode_rgb24_to_mp4 invalid parameters";
    return false;
  }
  namespace fs = std::filesystem;
  std::error_code ec;
  const fs::path out_p(out_mp4);
  if (out_p.has_parent_path()) fs::create_directories(out_p.parent_path(), ec);
  static std::atomic<std::uint64_t> seq{0};
  const std::string tmp_rgb =
      "/tmp/glitter_enc_" + std::to_string(::getpid()) + "_" +
      std::to_string(seq.fetch_add(1, std::memory_order_relaxed)) + ".rgb";
  {
    std::ofstream ofs(tmp_rgb, std::ios::binary);
    if (!ofs) {
      if (err_out) *err_out = "failed to write temp RGB24 file: " + tmp_rgb;
      return false;
    }
    ofs.write(static_cast<const char*>(rgb_data), static_cast<std::streamsize>(rgb_bytes));
    if (!ofs) {
      fs::remove(tmp_rgb, ec);
      if (err_out) *err_out = "short write to temp RGB24 file";
      return false;
    }
  }
  const std::string size_arg = std::to_string(w) + "x" + std::to_string(h);
  const std::string fps_arg = std::to_string(fps);
  std::vector<std::string> argv_s = {
      "ffmpeg", "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "rgb24",
      "-s", size_arg, "-r", fps_arg, "-i", tmp_rgb};
  if (!wav_path.empty() && fs::exists(wav_path, ec)) {
    argv_s.insert(argv_s.end(), {"-i", wav_path, "-c:a", "aac", "-b:a", "192k", "-shortest"});
  }
  argv_s.insert(argv_s.end(), {"-c:v", "libx264", "-preset", "veryfast", "-crf", "16",
                               "-pix_fmt", "yuv420p", "-movflags", "+faststart", out_mp4});
  std::vector<char*> argv_c;
  argv_c.reserve(argv_s.size() + 1);
  for (auto& s : argv_s) argv_c.push_back(s.data());
  argv_c.push_back(nullptr);

  const pid_t pid = ::fork();
  if (pid < 0) {
    fs::remove(tmp_rgb, ec);
    if (err_out) *err_out = "fork failed invoking ffmpeg";
    return false;
  }
  if (pid == 0) {
    ::execvp("ffmpeg", argv_c.data());
    ::_exit(127);
  }
  int status = 0;
  while (::waitpid(pid, &status, 0) < 0) {
    if (errno != EINTR) break;
  }
  fs::remove(tmp_rgb, ec);
  if (!WIFEXITED(status) || WEXITSTATUS(status) != 0 || !fs::exists(out_mp4, ec)) {
    if (err_out) *err_out = "ffmpeg MP4 encode failed";
    return false;
  }
  return true;
}

void cosine_seam_blend_rgb24(const std::uint8_t* prev_frame, std::uint8_t* clip_rgb,
                             int clip_frames, std::size_t fb, int blend_frames) {
  if (!prev_frame || !clip_rgb || clip_frames <= 0 || blend_frames <= 0) return;
  const int n = std::min(blend_frames, clip_frames);
  for (int i = 0; i < n; ++i) {
    const double t = static_cast<double>(i + 1) / static_cast<double>(n + 1);
    const double alpha = 0.5 * (1.0 - std::cos(3.14159265358979323846 * t));
    const double inv_a = 1.0 - alpha;
    std::uint8_t* dst = clip_rgb + static_cast<std::size_t>(i) * fb;
    for (std::size_t p = 0; p < fb; ++p) {
      const double v = inv_a * static_cast<double>(prev_frame[p]) + alpha * static_cast<double>(dst[p]);
      dst[p] = static_cast<std::uint8_t>(std::clamp(std::llround(v), 0LL, 255LL));
    }
  }
}

struct HttpRequest {
  std::string method;
  std::string path;
  std::string query;
  std::string content_type;
  std::string request_class;
  std::string enntity_entity;
  std::string enntity_purpose;
  std::vector<std::byte> body;
};

bool is_client_disconnected(int fd) noexcept {
  if (fd < 0) return true;
  struct pollfd pfd{};
  pfd.fd = fd;
  pfd.events = POLLIN | POLLHUP | POLLERR;
  if (::poll(&pfd, 1, 0) <= 0) return false;
  if (pfd.revents & (POLLHUP | POLLERR | POLLNVAL)) return true;
  if (pfd.revents & POLLIN) {
    char b = 0;
    const ssize_t n = ::recv(fd, &b, 1, MSG_PEEK | MSG_DONTWAIT);
    if (n == 0) return true;  // Orderly TCP FIN from peer (AbortController.abort())
  }
  return false;
}

bool send_all(int fd, const void* data, std::size_t len) {
  const auto* p = static_cast<const char*>(data);
  std::size_t sent = 0;
  while (sent < len) {
    const ssize_t n = ::send(fd, p + sent, len - sent, 0);
    if (n <= 0) return false;
    sent += static_cast<std::size_t>(n);
  }
  return true;
}

void send_http(int fd, int status, const char* reason, const char* content_type,
               const void* body, std::size_t body_len,
               const std::vector<std::pair<std::string, std::string>>& extra_headers = {}) {
  std::ostringstream hdr;
  hdr << "HTTP/1.1 " << status << " " << reason << "\r\n"
      << "Content-Type: " << content_type << "\r\n"
      << "Content-Length: " << body_len << "\r\n"
      << "Connection: close\r\n"
      << "Access-Control-Allow-Origin: *\r\n";
  for (const auto& [k, v] : extra_headers) {
    hdr << k << ": " << v << "\r\n";
  }
  hdr << "\r\n";
  const std::string hs = hdr.str();
  if (!send_all(fd, hs.data(), hs.size())) return;
  if (body && body_len > 0) (void)send_all(fd, body, body_len);
}

void send_json(int fd, int status, std::string_view json_body,
               const std::vector<std::pair<std::string, std::string>>& extra = {}) {
  const char* reason = (status == 200) ? "OK" :
                       (status == 400) ? "Bad Request" :
                       (status == 404) ? "Not Found" :
                       (status == 501) ? "Not Implemented" :
                       (status == 503) ? "Service Unavailable" : "Internal Server Error";
  send_http(fd, status, reason, "application/json", json_body.data(), json_body.size(), extra);
}

/// Extract the uploaded file payload from a `multipart/form-data` body (OpenAI Whisper client).
bool extract_multipart_file(std::string_view content_type, const std::vector<std::byte>& body,
                            const std::byte*& data_out, std::size_t& size_out) {
  const std::size_t bpos = content_type.find("boundary=");
  if (bpos == std::string_view::npos) return false;
  std::string_view bnd = content_type.substr(bpos + 9);
  if (const std::size_t semi = bnd.find(';'); semi != std::string_view::npos) bnd = bnd.substr(0, semi);
  while (!bnd.empty() && (bnd.front() == ' ' || bnd.front() == '"')) bnd.remove_prefix(1);
  while (!bnd.empty() && (bnd.back() == ' ' || bnd.back() == '"' || bnd.back() == '\r')) {
    bnd.remove_suffix(1);
  }
  if (bnd.empty()) return false;

  const std::string delim = "--" + std::string(bnd);
  const std::string_view bv(reinterpret_cast<const char*>(body.data()), body.size());
  std::size_t pos = bv.find(delim);
  const std::byte* fallback_ptr = nullptr;
  std::size_t fallback_len = 0;

  while (pos != std::string_view::npos) {
    pos += delim.size();
    if (pos + 2 <= bv.size() && bv[pos] == '-' && bv[pos + 1] == '-') break;
    if (pos + 2 <= bv.size() && bv[pos] == '\r' && bv[pos + 1] == '\n') pos += 2;
    const std::size_t hdr_end = bv.find("\r\n\r\n", pos);
    if (hdr_end == std::string_view::npos) break;
    const std::string_view phdr = bv.substr(pos, hdr_end - pos);
    const std::size_t val_start = hdr_end + 4;
    const std::size_t next = bv.find("\r\n" + delim, val_start);
    if (next == std::string_view::npos) break;
    const std::size_t val_len = next - val_start;
    if (phdr.find("name=\"file\"") != std::string_view::npos ||
        phdr.find("filename=") != std::string_view::npos) {
      data_out = body.data() + val_start;
      size_out = val_len;
      return true;
    }
    if (!fallback_ptr && val_len > 44) {
      fallback_ptr = body.data() + val_start;
      fallback_len = val_len;
    }
    pos = next + 2;
  }
  if (fallback_ptr) {
    data_out = fallback_ptr;
    size_out = fallback_len;
    return true;
  }
  return false;
}

bool read_http_request(int fd, HttpRequest& req) {
  std::string raw;
  raw.reserve(4096);
  char buf[4096];
  std::size_t hdr_end = std::string::npos;
  while (hdr_end == std::string::npos) {
    const ssize_t n = ::recv(fd, buf, sizeof(buf), 0);
    if (n <= 0) return false;
    raw.append(buf, static_cast<std::size_t>(n));
    hdr_end = raw.find("\r\n\r\n");
    if (raw.size() > 65536 && hdr_end == std::string::npos) return false;
  }

  const std::string_view head(raw.data(), hdr_end);
  const std::size_t line_end = head.find("\r\n");
  if (line_end == std::string_view::npos) return false;
  const std::string_view req_line = head.substr(0, line_end);
  const std::size_t sp1 = req_line.find(' ');
  const std::size_t sp2 = (sp1 != std::string_view::npos) ? req_line.find(' ', sp1 + 1) : std::string_view::npos;
  if (sp1 == std::string_view::npos || sp2 == std::string_view::npos) return false;

  req.method = std::string(req_line.substr(0, sp1));
  std::string_view target = req_line.substr(sp1 + 1, sp2 - sp1 - 1);
  const std::size_t qpos = target.find('?');
  if (qpos != std::string_view::npos) {
    req.path = std::string(target.substr(0, qpos));
    req.query = std::string(target.substr(qpos + 1));
  } else {
    req.path = std::string(target);
  }

  std::size_t content_length = 0;
  std::size_t cur = line_end + 2;
  while (cur < head.size()) {
    const std::size_t next = head.find("\r\n", cur);
    const std::string_view line =
        (next == std::string_view::npos) ? head.substr(cur) : head.substr(cur, next - cur);
    const std::size_t col = line.find(':');
    if (col != std::string_view::npos) {
      std::string k(line.substr(0, col));
      for (char& c : k) c = static_cast<char>(std::tolower(static_cast<unsigned char>(c)));
      std::string_view v = line.substr(col + 1);
      while (!v.empty() && (v.front() == ' ' || v.front() == '\t')) v.remove_prefix(1);
      if (k == "content-length") {
        content_length = static_cast<std::size_t>(std::strtoull(std::string(v).c_str(), nullptr, 10));
      } else if (k == "content-type") {
        req.content_type = std::string(v);
      } else if (k == "x-lloom-request-class") {
        req.request_class = std::string(v);
      } else if (k == "x-enntity-entity") {
        req.enntity_entity = std::string(v);
      } else if (k == "x-enntity-purpose") {
        req.enntity_purpose = std::string(v);
      }
    }
    if (next == std::string_view::npos) break;
    cur = next + 2;
  }

  constexpr std::size_t kMaxBody = 64ull * 1024ull * 1024ull;
  if (content_length > kMaxBody) return false;

  const std::size_t already = raw.size() - (hdr_end + 4);
  req.body.resize(content_length);
  const std::size_t copy_n = std::min(already, content_length);
  if (copy_n > 0) std::memcpy(req.body.data(), raw.data() + hdr_end + 4, copy_n);
  std::size_t got = copy_n;
  while (got < content_length) {
    const ssize_t n = ::recv(fd, reinterpret_cast<char*>(req.body.data()) + got,
                             content_length - got, 0);
    if (n <= 0) return false;
    got += static_cast<std::size_t>(n);
  }
  return true;
}

std::string query_param(std::string_view query, std::string_view key, std::string def = {}) {
  std::size_t pos = 0;
  while (pos < query.size()) {
    const std::size_t amp = query.find('&', pos);
    const std::string_view pair =
        (amp == std::string_view::npos) ? query.substr(pos) : query.substr(pos, amp - pos);
    const std::size_t eq = pair.find('=');
    if (eq != std::string_view::npos && pair.substr(0, eq) == key) {
      return std::string(pair.substr(eq + 1));
    }
    if (amp == std::string_view::npos) break;
    pos = amp + 1;
  }
  return def;
}

std::string to_lower_str(std::string_view sv) {
  std::string out(sv.size(), '\0');
  for (std::size_t i = 0; i < sv.size(); ++i) {
    out[i] = static_cast<char>(std::tolower(static_cast<unsigned char>(sv[i])));
  }
  return out;
}

/// Classify foreground (live human voice/chat -> Bank 0, preempts background) vs background
/// (private Presence thinking / continuity synthesis / Eidos -> Bank 1, instantly preemptible).
bool is_foreground_llm_request(const HttpRequest& req, std::string_view body_sv) {
  // Helper / continuity / observer / synthesis purposes ALWAYS run in Bank 1 so they can NEVER
  // evict Bank 0's live voice KV cache, even if a caller forwarded a foreground request class!
  const std::string purp = to_lower_str(req.enntity_purpose);
  if (!purp.empty() && purp != "chat" && purp != "message" && purp != "presence") {
    return false;
  }
  const std::string rc = to_lower_str(req.request_class);
  if (rc == "foreground" || rc == "interactive") return true;
  if (rc == "background" || rc == "standard") return false;
  std::string body_pri;
  if (json::get_string(body_sv, "priority", body_pri) ||
      json::get_string(body_sv, "request_class", body_pri)) {
    const std::string bp = to_lower_str(body_pri);
    if (bp == "foreground" || bp == "interactive") return true;
    if (bp == "background" || bp == "standard") return false;
  }
  // Enntity Runtime always attaches `x-enntity-entity`, and ONLY sets `x-lloom-request-class: foreground`
  // when a live human is waiting. All other Enntity Runtime requests are background cognition/continuity!
  if (!req.enntity_entity.empty()) return false;
  return true;
}

/// Route Inkling KV banks so foreground live voice (Bank 0), background Presence cognition
/// (Bank 1), and auxiliary background helpers like continuity synthesis / outcome observer /
/// appraisal / foreground integration (Bank 2) never cross-evict each other's prefix caches!
int select_llm_kv_bank(const HttpRequest& req, bool is_fg) {
  if (is_fg) return 0;
  const std::string purp = to_lower_str(req.enntity_purpose);
  if (purp.empty() || purp == "presence" || purp == "chat" || purp == "message") {
    return 1;
  }
  return 2;
}

void send_interactive_priority_503(int fd) {
  static constexpr std::string_view kBody =
      "{\"error\":{\"code\":\"INTERACTIVE_PRIORITY\","
      "\"message\":\"Background inference preempted for live foreground conversation\","
      "\"retry_after_ms\":1000}}";
  send_json(fd, 503, kBody,
            {{"x-lloom-error-code", "INTERACTIVE_PRIORITY"},
             {"Retry-After", "1"},
             {"retry-after-ms", "1000"}});
}

/// Split long speech into <= 560-char sentence segments without breaking inside `<...>` or `[...]`.
std::vector<std::string> split_speech_segments(std::string_view text) {
  std::vector<std::string> sentences;
  std::string cur;
  int open_tags = 0;
  bool in_bracket = false;

  auto trimmed = [](std::string_view s) {
    while (!s.empty() && std::isspace(static_cast<unsigned char>(s.front()))) s.remove_prefix(1);
    while (!s.empty() && std::isspace(static_cast<unsigned char>(s.back()))) s.remove_suffix(1);
    return std::string(s);
  };

  for (std::size_t i = 0; i < text.size(); ++i) {
    const char c = text[i];
    if (c == '<') ++open_tags;
    else if (c == '>' && open_tags > 0) --open_tags;
    else if (c == '[') in_bracket = true;
    else if (c == ']') in_bracket = false;
    cur.push_back(c);
    if (open_tags == 0 && !in_bracket && (c == '.' || c == '!' || c == '?' || c == '\n')) {
      const std::string tr = trimmed(cur);
      if (tr.size() >= 18) {
        sentences.push_back(tr);
        cur.clear();
      }
    }
  }
  const std::string rem = trimmed(cur);
  if (!rem.empty()) sentences.push_back(rem);

  std::vector<std::string> packed;
  std::string acc;
  for (const auto& s : sentences) {
    if (!acc.empty() && acc.size() + 1 + s.size() > 560) {
      packed.push_back(acc);
      acc = s;
    } else {
      if (!acc.empty()) acc.push_back(' ');
      acc += s;
    }
  }
  if (!acc.empty()) packed.push_back(acc);
  return packed;
}

struct ParsedMarkup {
  std::string mood;
  std::string gesture;
  bool has_cue{false};
};

/// Parse spoken delivery + visual expression markup into FlashHead mood & gesture directives.
ParsedMarkup parse_spoken_markup(std::string_view text, const std::string& fallback_mood) {
  ParsedMarkup out{};
  out.mood = fallback_mood;
  const std::string lo = to_lower_str(text);
  auto has = [&](std::string_view needle) { return lo.find(needle) != std::string::npos; };
  if (has("[laugh") || has("[chuckl") || has("[giggl")) {
    out.mood = "laugh";
    out.gesture = "laugh";
    out.has_cue = true;
  } else if (has("[wave") || has("[waving")) {
    out.gesture = "wave";
    if (out.mood.empty() || out.mood == "neutral") out.mood = "warm";
    out.has_cue = true;
  } else if (has("[nod")) {
    out.gesture = "nod";
    out.has_cue = true;
  } else if (has("[shakes head") || has("[head-shake") || has("[head shake")) {
    out.gesture = "head-shake";
    out.has_cue = true;
  } else if (has("[look up") || has("[looks up") || has("[looking up") || has("[look-up")) {
    out.gesture = "look-up";
    out.has_cue = true;
  } else if (has("[look down") || has("[looks down") || has("[looking down") || has("[look-down")) {
    out.gesture = "look-down";
    out.has_cue = true;
  } else if (has("[look left") || has("[looks left") || has("[looking left") || has("[look-left")) {
    out.gesture = "look-left";
    out.has_cue = true;
  } else if (has("[look right") || has("[looks right") || has("[looking right") || has("[look-right")) {
    out.gesture = "look-right";
    out.has_cue = true;
  } else if (has("[shrug")) {
    out.gesture = "shrug";
    out.has_cue = true;
  } else if (has("[wink")) {
    out.gesture = "wink";
    out.has_cue = true;
  } else if (has("[eye roll") || has("[eye-roll") || has("[rolls eyes") || has("[rolling eyes")) {
    out.gesture = "eye-roll";
    out.has_cue = true;
  } else if (has("[thumbs up") || has("[thumbs-up") || has("[thumb up")) {
    out.gesture = "thumbs-up";
    if (out.mood.empty() || out.mood == "neutral") out.mood = "smile";
    out.has_cue = true;
  } else if (has("[angry") || has("[scowl") || has("[glare") || has("[furious") ||
             has("[mad]") || has("[annoyed") || has("[pissed")) {
    out.mood = "angry";
    out.has_cue = true;
  } else if (has("[frown") || has("[sad") || has("[sigh") || has("[groan")) {
    out.mood = "frown";
    out.has_cue = true;
  } else if (has("[surpris") || has("[gasp") || has("[shock") || has("[wide-eyed")) {
    out.mood = "surprised";
    out.has_cue = true;
  } else if (has("[smil") || has("[grin") || has("[beam")) {
    out.mood = "smile";
    out.has_cue = true;
  } else if (has("[smirk") || has("[wry") || has("[smug") || has("[playful")) {
    out.mood = "smug";
    out.has_cue = true;
  } else if (has("[think") || has("[ponder")) {
    out.mood = "think";
    out.has_cue = true;
  } else if (has("[curious") || has("[tilts head")) {
    out.mood = "curious";
    out.has_cue = true;
  } else if (has("<emphasis>")) {
    if (fallback_mood == "neutral") out.mood = "smug";
    out.has_cue = true;
  } else if (has("<whisper>") || has("<soft>")) {
    out.mood = "warm";
    out.has_cue = true;
  }
  return out;
}

/// Remove pure physical-movement stage directions (e.g. `[waves]`, `[nods]`, `[shrugs]`,
/// `[looks left]`) before handing text to Drama 3 TTS, while keeping ALL vocal & acting cues
/// (`[laughs]`, `[soft chuckle]`, `[sighs]`, `[warmly]`, `[playfully]`, `[curious]`, `[smiling]`,
/// `[thoughtful]`, `[excited]`, `<emphasis>`, `<whisper>`, `<soft>`, `<shout>`) intact so Drama 3
/// performs natural open-domain prosody!
std::string strip_visual_cues_for_tts(std::string_view text) {
  std::string out;
  out.reserve(text.size());
  std::size_t i = 0;
  while (i < text.size()) {
    if (text[i] == '[') {
      const std::size_t close = text.find(']', i + 1);
      if (close != std::string_view::npos && close - i <= 40) {
        const std::string tag = to_lower_str(text.substr(i + 1, close - i - 1));
        const bool is_physical_only =
            tag.rfind("wave", 0) == 0 || tag.rfind("waving", 0) == 0 ||
            tag.rfind("nod", 0) == 0 || tag.rfind("shakes head", 0) == 0 ||
            tag.rfind("head-shake", 0) == 0 || tag.rfind("head shake", 0) == 0 ||
            tag.rfind("tilts head", 0) == 0 || tag.rfind("tilt head", 0) == 0 ||
            tag.rfind("wink", 0) == 0 || tag.rfind("shrug", 0) == 0 ||
            tag.rfind("fidget", 0) == 0 || tag.rfind("glare", 0) == 0 ||
            tag.rfind("scowl", 0) == 0 || tag.rfind("wide-eyed", 0) == 0 ||
            tag.rfind("look up", 0) == 0 || tag.rfind("looks up", 0) == 0 ||
            tag.rfind("looking up", 0) == 0 || tag.rfind("look-up", 0) == 0 ||
            tag.rfind("look down", 0) == 0 || tag.rfind("looks down", 0) == 0 ||
            tag.rfind("looking down", 0) == 0 || tag.rfind("look-down", 0) == 0 ||
            tag.rfind("look left", 0) == 0 || tag.rfind("looks left", 0) == 0 ||
            tag.rfind("looking left", 0) == 0 || tag.rfind("look-left", 0) == 0 ||
            tag.rfind("look right", 0) == 0 || tag.rfind("looks right", 0) == 0 ||
            tag.rfind("looking right", 0) == 0 || tag.rfind("look-right", 0) == 0 ||
            tag.rfind("eye roll", 0) == 0 || tag.rfind("eye-roll", 0) == 0 ||
            tag.rfind("rolls eyes", 0) == 0 || tag.rfind("rolling eyes", 0) == 0 ||
            tag.rfind("thumbs up", 0) == 0 || tag.rfind("thumbs-up", 0) == 0 ||
            tag.rfind("thumb up", 0) == 0;
        if (is_physical_only) {
          i = close + 1;
          if (!out.empty() && out.back() == ' ' && i < text.size() && text[i] == ' ') ++i;
          continue;
        }
      }
    }
    out.push_back(text[i++]);
  }
  while (!out.empty() && std::isspace(static_cast<unsigned char>(out.front()))) out.erase(out.begin());
  while (!out.empty() && std::isspace(static_cast<unsigned char>(out.back()))) out.pop_back();
  // Strip any dangling trailing em-dash / en-dash / double-hyphen so Drama 3 never hits an
  // unnatural mid-clause punctuation EOS glitch when an opening clause flushes on "—".
  auto trim_trailing_dash = [&]() -> bool {
    // UTF-8 em-dash (U+2014: E2 80 94) or en-dash (U+2013: E2 80 93)
    if (out.size() >= 3 &&
        static_cast<unsigned char>(out[out.size() - 3]) == 0xE2 &&
        static_cast<unsigned char>(out[out.size() - 2]) == 0x80 &&
        (static_cast<unsigned char>(out[out.size() - 1]) == 0x94 ||
         static_cast<unsigned char>(out[out.size() - 1]) == 0x93)) {
      out.resize(out.size() - 3);
      return true;
    }
    if (out.size() >= 2 && out[out.size() - 2] == '-' && out[out.size() - 1] == '-') {
      out.resize(out.size() - 2);
      return true;
    }
    if (out.size() >= 2 && out[out.size() - 2] == ' ' && out[out.size() - 1] == '-') {
      out.resize(out.size() - 1);
      return true;
    }
    return false;
  };
  bool stripped_dash = false;
  while (trim_trailing_dash()) {
    stripped_dash = true;
    while (!out.empty() && std::isspace(static_cast<unsigned char>(out.back()))) out.pop_back();
  }
  if (stripped_dash && !out.empty()) {
    const char last = out.back();
    if (last != '.' && last != '!' && last != '?' && last != ',' && last != ';' && last != ':') {
      out.push_back(',');
    }
  }
  return out;
}

std::string preset_text_for(std::string_view id, std::string_view /*entity*/) {
  if (id == "greeting" || id == "intro" || id == "1") {
    return "Hey there! Welcome to SparkLive powered by Glitter — live expressive voice "
           "and twenty-five frames per second video sharing one Blackwell GPU stream.";
  }
  if (id == "fast" || id == "bench" || id == "2") {
    return "Eighteen milliseconds per audio frame, fifty-five frames per second video, and zero "
           "audio underruns with headroom left over for live speech recognition and scoring.";
  }
  return "Glitter Sparkles are live on DGX Spark! Any combination of models, one unified memory "
         "pool, zero wasted milliseconds.";
}

std::string sanitize_preset_id(std::string_view id) {
  std::string out;
  out.reserve(id.size());
  for (unsigned char c : id) {
    if (std::isalnum(c) || c == '_' || c == '-') out.push_back(static_cast<char>(c));
  }
  return out;
}

bool read_file_bytes(const std::string& path, std::vector<std::byte>& out) {
  std::ifstream f(path, std::ios::binary | std::ios::ate);
  if (!f) return false;
  const auto sz = f.tellg();
  if (sz <= 0) return false;
  f.seekg(0, std::ios::beg);
  out.resize(static_cast<std::size_t>(sz));
  return static_cast<bool>(f.read(reinterpret_cast<char*>(out.data()), sz));
}

struct LiveEngineState {
  SparkleHost* host{nullptr};
  ModelId drama_id{kInvalidModelId};
  ModelId fh_id{kInvalidModelId};          // Currently ACTIVE live video engine (flashhead or ltx23/ltx25)
  ModelId flashhead_id{kInvalidModelId};   // Resident FlashHead-1.3B-NVFP4 talking-head Sparkle
  ModelId ltx23_id{kInvalidModelId};       // Resident (or active live-swapped) LTX-2.3/2.5 Sparkle
  bool ltx_live_ephemeral{false};          // True when dormant ltx25 was swapped in for active live video
  bool live_world_active{false};           // True when streaming continuous pure-T2V live world (no portrait ref)
  std::string ltx_arch{"ltx23"};           // Concrete loaded LTX arch ("ltx23" or "ltx25")
  std::string video_arch;
  int video_chunk_frames{24};
  std::size_t chunk_pcm44_samples{kChunkPcm44Samples};
  std::size_t chunk_pcm16k_samples{kChunkPcm16kSamples};
  std::size_t w2v_win16k_samples{kW2vWin16kSamples};
  ModelId stt_id{kInvalidModelId};
  ModelId scorer_id{kInvalidModelId};
  ModelId embed_id{kInvalidModelId};
  ModelId llm_id{kInvalidModelId};
  std::string llm_arch;
  std::string llm_model;
  int llm_max_ctx{65536};
  ModelId image_gen_id{kInvalidModelId};
  ModelId video_gen_id{kInvalidModelId};
  ModelId ltx_enc_id{kInvalidModelId};
  std::string preset_dir;
  std::string profile{"full-128g"};
  std::string scene_cache_dir;
  std::mutex scene_mu;
  std::unordered_map<std::string, std::string> compiled_scenes;  // "entity:scene" -> png_path
  std::mutex forge_mu;
  std::unordered_set<std::string> forging_gestures;  // canonical gesture IDs currently forging
  std::atomic<std::uint64_t> scene_gen{1};
  std::atomic<int> next_transition_ms{0};
  std::atomic<std::uint64_t> dream_req_seq{0};
  std::atomic<int> dream_staging_count{0};
  std::atomic<bool> perform_in_flight{false};
  std::atomic<bool> ltx_resident_atomic{false};
  std::atomic<int> llm_ple_mode{0};  // 0=none/unknown, 1=mmap, 2=resident
  std::atomic<bool> ple_demoted_for_media{false};
  std::atomic<bool> ple_promote_cancel{false};
  std::atomic<std::int64_t> last_media_activity_ms{0};
  int auto_return_fh_chunks_left{0};
  bool auto_return_fh_pending{false};
  bool holding_dream_loop{false};
  std::vector<std::byte> last_dream_chunk_rgb;
  std::vector<std::byte> dream_hold_frames;
  int dream_hold_num_frames{0};
  int dream_hold_cursor{0};
  int dream_hold_dir{1};
  double load_secs{0.0};

  static std::int64_t steady_now_ms() noexcept {
    return std::chrono::duration_cast<std::chrono::milliseconds>(
               std::chrono::steady_clock::now().time_since_epoch())
        .count();
  }

  static double host_mem_available_gib() noexcept {
#if defined(__linux__)
    if (FILE* f = std::fopen("/proc/meminfo", "r")) {
      char line[128];
      unsigned long long avail_kb = 0;
      while (std::fgets(line, sizeof(line), f)) {
        if (std::sscanf(line, "MemAvailable: %llu kB", &avail_kb) == 1) {
          std::fclose(f);
          return static_cast<double>(avail_kb) / (1024.0 * 1024.0);
        }
      }
      std::fclose(f);
    }
#endif
    return 999.0;
  }

  void note_media_activity_now() noexcept {
    last_media_activity_ms.store(steady_now_ms(), std::memory_order_release);
  }

  void note_media_activity_and_cancel_ple_promote() noexcept {
    note_media_activity_now();
    ple_promote_cancel.store(true, std::memory_order_release);
  }

  /// Ensure enough Linux/UMA headroom before swapping in a heavy dormant media Sparkle
  /// (`ltx25_enc` ~8.5 GiB, `qwen_image` ~11 GiB, `ltx25` ~19 GiB).
  /// MUST be called under `BgMediaGpuGuard` (non-suspended, so SparkQwen is 100% quiescent!).
  /// Demotes SparkQwen's 19.07 GiB resident PLE table to mmap in < 5 ms when needed; normal
  /// studio voice/video conversations never trigger this and stay 100% on resident PLE.
  void ensure_uma_headroom_for_media_locked(double need_free_gib, const char* reason) {
    note_media_activity_now();
    if (!host || llm_id == kInvalidModelId || llm_arch != "sparkqwen") return;
    const double avail_before = host_mem_available_gib();
    if (avail_before >= need_free_gib) return;
    if (llm_ple_mode.load(std::memory_order_acquire) == 1) return;  // Already mmap
    std::string resp, err;
    if (host->command(llm_id, "set_ple_mode", "{\"mode\":\"mmap\"}", &resp, nullptr, &err)) {
      llm_ple_mode.store(1, std::memory_order_release);
      ple_demoted_for_media.store(true, std::memory_order_release);
      refresh_telemetry_locked();
      const double avail_after = host_mem_available_gib();
      std::fprintf(stderr,
                   "[glitter-uma] %s requested %.1f GiB free (had %.2f GiB) -> demoted SparkQwen "
                   "PLE to mmap (now %.2f GiB free) %s\n",
                   reason ? reason : "media", need_free_gib, avail_before, avail_after,
                   resp.c_str());
    } else if (!err.empty()) {
      std::fprintf(stderr,
                   "[glitter-uma] WARNING: %s could not demote SparkQwen PLE (MemAvail=%.2f GiB): %s\n",
                   reason ? reason : "media", avail_before, err.c_str());
    }
  }

  void bump_scene_gen(int transition_ms = 320) noexcept {
    next_transition_ms.store(transition_ms, std::memory_order_release);
    scene_gen.fetch_add(1, std::memory_order_acq_rel);
  }

  void snapshot_dream_hold_locked(const std::byte* rgb, std::size_t nbytes) {
    if (!rgb || nbytes < kRgbFrameBytes) return;
    if (video_arch != "ltx23" && video_arch != "ltx25") return;
    last_dream_chunk_rgb.assign(rgb, rgb + nbytes);
  }

  void sync_active_video_timing_locked() {
    video_chunk_frames = 24;
    if (fh_id != kInvalidModelId && host) {
      std::string v_stat;
      if (host->command(fh_id, "status", "{}", &v_stat)) {
        int cf = 0;
        if (json::get_int(v_stat, "chunk_frames", cf) && cf >= 8 && cf <= 128) {
          video_chunk_frames = cf;
        }
      }
    }
    chunk_pcm44_samples = static_cast<std::size_t>(
        std::llround(static_cast<double>(video_chunk_frames) / 25.0 * kPcm44Rate));
    chunk_pcm16k_samples = static_cast<std::size_t>(
        std::llround(static_cast<double>(video_chunk_frames) / 25.0 * 16000.0));
    const std::size_t next_win =
        std::max<std::size_t>(kW2vWin16kSamples, chunk_pcm16k_samples * 2);
    if (rolling_w2v_16k.size() != next_win) {
      std::vector<float> resized(next_win, 0.0f);
      const std::size_t keep = std::min(rolling_w2v_16k.size(), next_win);
      if (keep > 0) {
        std::memcpy(resized.data() + (next_win - keep),
                    rolling_w2v_16k.data() + (rolling_w2v_16k.size() - keep),
                    keep * sizeof(float));
      }
      rolling_w2v_16k = std::move(resized);
    }
    w2v_win16k_samples = next_win;
  }

  bool activate_video_engine_locked(const std::string& target) {
    if (target == "flashhead" && flashhead_id != kInvalidModelId) {
      fh_id = flashhead_id;
      video_arch = "flashhead";
      live_world_active = false;
      sync_active_video_timing_locked();
      return true;
    }
    if ((target == "ltx23" || target == "ltx25" || target == "ltx" || target == ltx_arch) &&
        ltx23_id != kInvalidModelId) {
      fh_id = ltx23_id;
      video_arch = ltx_arch;
      sync_active_video_timing_locked();
      return true;
    }
    return false;
  }

  void rebind_slots_locked() {
    drama_id = kInvalidModelId;
    fh_id = kInvalidModelId;
    flashhead_id = kInvalidModelId;
    ltx23_id = kInvalidModelId;
    ltx_live_ephemeral = false;
    ltx_arch = "ltx23";
    video_arch.clear();
    video_chunk_frames = 24;
    chunk_pcm44_samples = kChunkPcm44Samples;
    chunk_pcm16k_samples = kChunkPcm16kSamples;
    w2v_win16k_samples = kW2vWin16kSamples;
    stt_id = kInvalidModelId;
    scorer_id = kInvalidModelId;
    embed_id = kInvalidModelId;
    llm_id = kInvalidModelId;
    llm_arch.clear();
    llm_model.clear();
    llm_max_ctx = 65536;
    image_gen_id = kInvalidModelId;
    video_gen_id = kInvalidModelId;
    ltx_enc_id = kInvalidModelId;
    if (!host) return;
    auto bind_llm = [&](const LoadedSparkleInfo& s) {
      llm_id = s.id;
      llm_arch = s.arch;
      llm_model = s.name;
    };
    for (const auto& s : host->loaded_slots()) {
      if (s.arch == "drama3") drama_id = s.id;
      else if (s.arch == "ltx23" || s.arch == "ltx25") {
        ltx23_id = s.id;
        ltx_arch = s.arch;
      } else if (s.arch == "flashhead") {
        flashhead_id = s.id;
      } else if (s.arch == "parakeet") stt_id = s.id;
      else if (s.arch == "sparkscore") scorer_id = s.id;
      else if (s.arch == "inkling" || s.arch == "sparkqwen") bind_llm(s);
      else if (s.arch == "qwen") {
        if (s.kind == ModelKind::Scorer) embed_id = s.id;
        else if (llm_id == kInvalidModelId) bind_llm(s);
      } else if (s.arch == "flux2" || s.arch == "qwen_image" || s.arch == "image_gen") {
        image_gen_id = s.id;
      } else if (s.arch == "wan_motion" || s.arch == "ltx2" || s.arch == "video_gen") {
        video_gen_id = s.id;
      } else if (s.arch == "ltx25_enc") {
        ltx_enc_id = s.id;
      } else {
        if (s.kind == ModelKind::Tts && drama_id == kInvalidModelId) drama_id = s.id;
        else if (s.kind == ModelKind::VideoDit && fh_id == kInvalidModelId) {
          fh_id = s.id;
          video_arch = s.arch;
        } else if (s.kind == ModelKind::Stt && stt_id == kInvalidModelId) stt_id = s.id;
        else if (s.kind == ModelKind::Scorer && scorer_id == kInvalidModelId) scorer_id = s.id;
        else if (s.kind == ModelKind::Llm && llm_id == kInvalidModelId) bind_llm(s);
      }
    }
    // Prefer FlashHead as the default conversational talking-head engine whenever BOTH FlashHead
    // and LTX-2.3 are hot-resident; fall back to LTX-2.3 when FlashHead is not loaded.
    if (flashhead_id != kInvalidModelId) {
      fh_id = flashhead_id;
      video_arch = "flashhead";
    } else if (ltx23_id != kInvalidModelId) {
      fh_id = ltx23_id;
      video_arch = ltx_arch;
    }
    if (fh_id != kInvalidModelId) {
      sync_active_video_timing_locked();
    }
    if (llm_id != kInvalidModelId) {
      std::string st_j;
      if (host->command(llm_id, "status", "{}", &st_j)) {
        int mc = 0;
        if (json::get_int(st_j, "max_ctx", mc) && mc > 0) llm_max_ctx = mc;
        std::string mdl;
        if (json::get_string(st_j, "model", mdl) && !mdl.empty()) llm_model = mdl;
        std::string pm;
        if (json::get_string(st_j, "ple_mode", pm)) {
          if (pm == "resident") llm_ple_mode.store(2, std::memory_order_release);
          else if (pm == "mmap") llm_ple_mode.store(1, std::memory_order_release);
        }
      }
    }
    ltx_resident_atomic.store(ltx23_id != kInvalidModelId, std::memory_order_release);
  }

  std::string find_dormant_image_arch() const {
    if (!host) return {};
    for (const auto& d : host->dormant_slots()) {
      if (d.arch == "qwen_image" || d.arch == "flux2" || d.arch == "image_gen") {
        return d.arch;
      }
    }
    return {};
  }

  bool has_image_gen_capability() const {
    return image_gen_id != kInvalidModelId || !find_dormant_image_arch().empty();
  }

  bool run_image_sparkle_command(std::string_view cmd, std::string_view body_sv,
                                 std::string* out_j, std::string* err_out) {
    if (!host) {
      if (err_out) *err_out = "SparkleHost unavailable";
      return false;
    }
    note_media_activity_and_cancel_ple_promote();
    BgMediaGpuGuard lk(gpu_lock);
    if (image_gen_id != kInvalidModelId) {
      const bool ok = host->command(image_gen_id, cmd, body_sv, out_j, nullptr, err_out);
      note_media_activity_now();
      return ok;
    }
    const std::string arch = find_dormant_image_arch();
    if (arch.empty()) {
      if (err_out) *err_out = "No resident or dormant Image Sparkle (qwen_image/flux2) configured";
      return false;
    }
    ensure_uma_headroom_for_media_locked(7.5, "qwen_image");
    ModelId slot_id = kInvalidModelId;
    bool swapped = false;
    if (!host->acquire_on_demand(arch, &slot_id, &swapped, err_out)) return false;
    const bool ok = host->command(slot_id, cmd, body_sv, out_j, nullptr, err_out);
    if (swapped) (void)host->release_on_demand(slot_id);
    note_media_activity_now();
    return ok;
  }

  std::string find_dormant_ltx_arch() const {
    if (!host) return {};
    for (const auto& d : host->dormant_slots()) {
      if (d.arch == "ltx25" || d.arch == "ltx23") return d.arch;
    }
    return {};
  }

  bool has_ltx_capability() const {
    return ltx23_id != kInvalidModelId || !find_dormant_ltx_arch().empty();
  }

  /// RAII lease for resident OR dormant on-demand LTX-2.x Sparkle (0 GiB steady-state when dormant;
  /// replays any dynamically registered prompt packs automatically on each NVMe swap-in).
  struct LtxLease {
    LiveEngineState* state{nullptr};
    SparkleHost* host{nullptr};
    ModelId id{kInvalidModelId};
    bool swapped{false};
    void release() {
      if (swapped && host && id != kInvalidModelId) {
        (void)host->release_on_demand(id);
        if (state) state->note_media_activity_now();
      }
      swapped = false;
      id = kInvalidModelId;
    }
    ~LtxLease() { release(); }
  };

  std::vector<std::string> extra_ltx_prompt_payloads;

  bool acquire_ltx_locked(LtxLease& lease, std::string* err_out = nullptr,
                          bool skip_ref_encode = false) {
    lease.state = this;
    lease.host = host;
    lease.id = kInvalidModelId;
    lease.swapped = false;
    if (!host) {
      if (err_out) *err_out = "SparkleHost unavailable";
      return false;
    }
    if (ltx23_id != kInvalidModelId) {
      note_media_activity_now();
      lease.id = ltx23_id;
      return true;
    }
    const std::string arch = find_dormant_ltx_arch();
    if (arch.empty()) {
      if (err_out) *err_out = "No resident or dormant LTX-2.x Sparkle configured";
      return false;
    }
    ensure_uma_headroom_for_media_locked(23.0, "ltx25_lease");
    if (!host->acquire_on_demand(arch, &lease.id, &lease.swapped, err_out)) return false;
    if (!entity.empty()) {
      (void)host->command(lease.id, "switch_entity",
                          "{\"entity\":\"" + json::escape(entity) + "\",\"mood\":\"" +
                              json::escape(mood) + "\",\"skip_ref_encode\":" +
                              (skip_ref_encode ? "true}" : "false}"));
    }
    for (const auto& payload : extra_ltx_prompt_payloads) {
      (void)host->command(lease.id, "register_prompt", payload);
    }
    return true;
  }

  /// Ensure LTX-2.x is resident for LIVE real-time streaming under `BgMediaGpuGuard` so cold
  /// NVMe weight streaming + TensorRT deserialization + cuBLASLt prewarm run with
  /// `ScopedGpuIoSuspend` active (FlashHead + Drama 3 + Bank-0 LLM stay 25 fps with ZERO freeze!).
  bool ensure_ltx_live_resident_bg_unlocked(std::string* err_out = nullptr,
                                            bool skip_ref_encode = false) {
    if (!host) {
      if (err_out) *err_out = "SparkleHost unavailable";
      return false;
    }
    note_media_activity_and_cancel_ple_promote();
    {
      RtGpuGuard check_lk(gpu_lock);
      if (ltx23_id != kInvalidModelId) return true;
    }
    const std::string arch = find_dormant_ltx_arch();
    if (arch.empty()) {
      if (err_out) *err_out = "No resident or dormant LTX-2.x Sparkle configured";
      return false;
    }
    BgMediaGpuGuard lk(gpu_lock);
    if (ltx23_id != kInvalidModelId) return true;
    ensure_uma_headroom_for_media_locked(23.0, "ltx25_live");
    ModelId slot_id = kInvalidModelId;
    bool swapped = false;
    if (!host->acquire_on_demand(arch, &slot_id, &swapped, err_out)) return false;
    ltx23_id = slot_id;
    ltx_resident_atomic.store(true, std::memory_order_release);
    ltx_arch = arch;
    ltx_live_ephemeral = swapped;
    if (!entity.empty()) {
      (void)host->command(ltx23_id, "switch_entity",
                          "{\"entity\":\"" + json::escape(entity) + "\",\"mood\":\"" +
                              json::escape(mood) + "\",\"skip_ref_encode\":" +
                              (skip_ref_encode ? "true}" : "false}"));
    }
    for (const auto& payload : extra_ltx_prompt_payloads) {
      (void)host->command(ltx23_id, "register_prompt", payload);
    }
    return true;
  }

  /// Ensure LTX-2.x is resident for LIVE real-time streaming (caller already holds GPU lock).
  bool ensure_ltx_live_resident_locked(std::string* err_out = nullptr,
                                       bool skip_ref_encode = false) {
    if (!host) {
      if (err_out) *err_out = "SparkleHost unavailable";
      return false;
    }
    if (ltx23_id != kInvalidModelId) return true;
    const std::string arch = find_dormant_ltx_arch();
    if (arch.empty()) {
      if (err_out) *err_out = "No resident or dormant LTX-2.x Sparkle configured";
      return false;
    }
    ModelId slot_id = kInvalidModelId;
    bool swapped = false;
    if (!host->acquire_on_demand(arch, &slot_id, &swapped, err_out)) return false;
    ltx23_id = slot_id;
    ltx_resident_atomic.store(true, std::memory_order_release);
    ltx_arch = arch;
    ltx_live_ephemeral = swapped;
    if (!entity.empty()) {
      (void)host->command(ltx23_id, "switch_entity",
                          "{\"entity\":\"" + json::escape(entity) + "\",\"mood\":\"" +
                              json::escape(mood) + "\",\"skip_ref_encode\":" +
                              (skip_ref_encode ? "true}" : "false}"));
    }
    for (const auto& payload : extra_ltx_prompt_payloads) {
      (void)host->command(ltx23_id, "register_prompt", payload);
    }
    return true;
  }

  /// Release a dormant-swapped live LTX-2.x slot once FlashHead is active again (reclaims 100% RAM!).
  void release_ephemeral_ltx_if_inactive_locked() {
    if (!host || !ltx_live_ephemeral || ltx23_id == kInvalidModelId) return;
    if (fh_id == ltx23_id) return;
    const ModelId old_id = ltx23_id;
    ltx23_id = kInvalidModelId;
    ltx_resident_atomic.store(false, std::memory_order_release);
    ltx_live_ephemeral = false;
    (void)host->release_on_demand(old_id);
    note_media_activity_now();
  }

  /// Temporarily park ephemeral LTX-2.x BEFORE running heavy dormant media helpers (Qwen-Image
  /// ~7.6 GiB or Gemma-4 encoder ~7.4 GiB) so single-box 128 GB UMA hosts never stack 14+ GiB LTX
  /// + 7.5 GiB media helper concurrently. Smoothly crossfade back to live 25 fps FlashHead
  /// Presence while the next Dream stages so the avatar stays alive, blinking, and lip-syncing instead
  /// of freezing on a single static frame for 8-14 seconds!
  bool park_ephemeral_ltx_for_media_locked() {
    if (!host || !ltx_live_ephemeral || ltx23_id == kInvalidModelId) return false;
    if (fh_id == ltx23_id) {
      if (flashhead_id != kInvalidModelId) {
        (void)return_to_flashhead_seamless_locked(/*use_tail9_glide=*/false);
        return true;
      }
      if (last_dream_chunk_rgb.size() >= kRgbFrameBytes) {
        const std::size_t last_off = last_dream_chunk_rgb.size() - kRgbFrameBytes;
        dream_hold_frames.assign(last_dream_chunk_rgb.begin() + static_cast<std::ptrdiff_t>(last_off),
                                 last_dream_chunk_rgb.end());
        dream_hold_num_frames = 1;
        dream_hold_cursor = 0;
        dream_hold_dir = 0;
        holding_dream_loop = true;
        discard_unsent_idle_slices();
        video_chunk_frames = 24;
        chunk_pcm44_samples = (static_cast<std::size_t>(video_chunk_frames) * kPcm44Rate) / 25u;
        chunk_pcm16k_samples = (static_cast<std::size_t>(video_chunk_frames) * 16000u) / 25u;
        fh_id = kInvalidModelId;
      }
    }
    release_ephemeral_ltx_if_inactive_locked();
    refresh_telemetry_locked();
    return true;
  }

  /// Seamlessly return from Dream / live LTX-2.5 Perform back to FlashHead Presence (`studio`).
  /// When `use_tail9_glide` is true (in-place FH->LTX->FH gesture/musing), seeds FlashHead's
  /// motion prefix from LTX's exact trailing 9 RGB frames (`video/tail9_rgb`) + `request_settle`
  /// with `transition_ms = 0` so Gateway keeps strict FIFO and FlashHead glides home seamlessly!
  bool return_to_flashhead_seamless_locked(bool use_tail9_glide, std::string* detail_out = nullptr,
                                           std::string* err_out = nullptr) {
    holding_dream_loop = false;
    dream_hold_frames.clear();
    dream_hold_num_frames = 0;
    auto_return_fh_chunks_left = 0;
    auto_return_fh_pending = false;
    live_world_active = false;
    if (flashhead_id == kInvalidModelId) {
      if (err_out) *err_out = "FlashHead Sparkle not resident";
      return false;
    }
    std::string out_j;
    const bool restored =
        host->command(flashhead_id, "restore_bank_anchor", "{}", &out_j, nullptr, err_out);
    if (!restored) return false;
    if (detail_out) *detail_out = out_j;
    if (use_tail9_glide) {
      discard_unsent_idle_slices();
      int avail_f = 0;
      if (publish_tail9_to_bus_locked(&avail_f)) {
        (void)host->command(flashhead_id, "sync_motion_prefix", "{\"topic\":\"video/tail9_rgb\"}");
        (void)host->command(flashhead_id, "request_settle", "{}");
      }
      activate_video_engine_locked("flashhead");
      release_ephemeral_ltx_if_inactive_locked();
      active_scene = "studio";
      bump_scene_gen(/*transition_ms=*/0);
    } else {
      clear_sent_history();
      std::fill(rolling_w2v_16k.begin(), rolling_w2v_16k.end(), 0.0f);
      activate_video_engine_locked("flashhead");
      release_ephemeral_ltx_if_inactive_locked();
      active_scene = "studio";
      bump_scene_gen(/*transition_ms=*/320);
    }
    refresh_telemetry_locked();
    return true;
  }

  /// Inspect available LTX prompt names without swapping a dormant 11 GB LTX pack into GPU RAM!
  bool list_dormant_ltx_prompts_json(std::string& json_out, std::string* err_out = nullptr) const {
    const std::string arch = find_dormant_ltx_arch();
    const SparklePack* pack = (!arch.empty() && host) ? host->find_dormant_pack(arch) : nullptr;
    if (!pack) {
      if (err_out) *err_out = "LTX-2.x Sparkle not loaded or dormant";
      return false;
    }
    std::unordered_set<std::string> seen;
    auto scan_glit = [&](const std::string& p) {
      if (p.empty()) return;
      GlitFile gf;
      if (!gf.open(p)) return;
      for (const auto& tv : gf.tensors()) {
        if (tv.name.size() > 2 && tv.name.compare(tv.name.size() - 2, 2, ".v") == 0) {
          const std::string pname(tv.name.substr(0, tv.name.size() - 2));
          if (gf.find(pname + ".a") != nullptr) seen.insert(pname);
        }
      }
    };
    scan_glit(pack->asset("prompts_glit"));
    for (const auto& payload : extra_ltx_prompt_payloads) {
      std::string pp, pname;
      (void)json::get_string(payload, "prompts_path", pp);
      if (pp.empty()) (void)json::get_string(payload, "path", pp);
      (void)json::get_string(payload, "name", pname);
      if (!pp.empty()) scan_glit(pp);
      if (!pname.empty()) seen.insert(pname);
    }
    std::vector<std::string> names(seen.begin(), seen.end());
    std::sort(names.begin(), names.end());
    const std::string active_p = pack->option("prompt");
    std::ostringstream ss;
    ss << "{\"ok\":true,\"dormant\":true,\"active_prompt\":\"" << json::escape(active_p)
       << "\",\"count\":" << names.size() << ",\"prompts\":[";
    for (std::size_t i = 0; i < names.size(); ++i) {
      if (i > 0) ss << ",";
      ss << "\"" << json::escape(names[i]) << "\"";
    }
    ss << "]}";
    json_out = ss.str();
    return true;
  }

  PriorityGpuLock gpu_lock;
  std::atomic<std::uint64_t> rt_yields{0};
  std::atomic<std::uint64_t> bg_llm_preempts{0};
  std::atomic<bool> urgent_live_work{false};
  std::mutex tel_mu;

  void notify_urgent_live_work() {
    urgent_live_work.store(true, std::memory_order_release);
    gpu_lock.wake_waiters();
  }
  std::mutex join_mu;
  std::condition_variable join_cv;
  int active_clients{0};

  std::string entity{"default"};
  std::string mood{"warm"};
  bool mood_locked{true};
  double energy = 0.5;  // how lively the moment is, 0 to 1
  std::string mode{"voice_and_video"};
  std::string pack_tier{"full"};
  std::string cached_health_json{
      "{\"ok\":true,\"product\":\"SparkLive\",\"brand\":\"Enntity Labs\","
      "\"runtime\":\"glitter-sm121-sparkles\",\"engine\":\"glitter-sm121-sparkles\","
      "\"state\":\"idle\"}"};

  // Sample-locked speech audio queue (44.1 kHz floats), queued multi-segment text, & settle state
  static constexpr int kIdleSliceFrames = 3;  // 120 ms per idle pull (8 slices per 24f VAE chunk -> tighter speech onset!)
  static constexpr std::size_t kRgbFrameBytes = 512u * 512u * 3u;
  struct QueuedSpeechSeg {
    std::string text{};
    std::string voice_register{};
    double temperature{0.0};  // <=0 means use register preset / live default
    double top_p{0.0};
    double cfg_gamma{0.0};
    int top_k{-1};            // <0 means use preset (0 = unlimited official Drama 3)
    double tower_temperature{0.0};
    double tower_top_p{0.0};
    bool continue_conversation{false};
    bool record_history{false};
    bool reset_conversation{false};
    std::string extra_refs{};
  };
  struct VoiceRegisterPreset {
    double temperature;
    double top_p;
    double cfg_gamma;
    double tower_temperature;
    double tower_top_p;
    int top_k;
  };
  static VoiceRegisterPreset preset_for_voice_register(std::string_view reg) {
    // Official Drama 3 sampling defaults (temperature=1.0, top_p=0.90, top_k=30, tower=1.0/0.90)
    // preserve full prosodic pitch excursions, whispers, laughs, and question intonation.
    if (reg == "warm") return {1.00, 0.90, 1.00, 1.00, 0.90, 30};
    if (reg == "curious") return {1.02, 0.90, 1.00, 1.00, 0.90, 30};
    if (reg == "playful") return {1.04, 0.91, 1.00, 1.00, 0.90, 30};
    if (reg == "excited") return {1.04, 0.91, 1.00, 1.00, 0.90, 30};
    if (reg == "soft") return {1.00, 0.90, 1.00, 1.00, 0.90, 30};
    if (reg == "thoughtful") return {1.00, 0.90, 1.00, 1.00, 0.90, 30};
    return {1.00, 0.90, 1.00, 1.00, 0.90, 30};
  }
  bool live_segment_continued_{false};
  std::uint32_t room_air_rng_{0xA511E9B3u};
  float room_air_lp_{0.0f};
  std::deque<float> pending_pcm_44k;
  std::deque<QueuedSpeechSeg> pending_texts;
  std::vector<float> rolling_w2v_16k;
  bool drama_speaking{false};
  bool speech_was_active{false};
  std::atomic<bool> speech_active_atomic{false};
  std::atomic<bool> speech_chunk0_done{false};
  std::atomic<bool> pending_texts_atomic{false};
  std::atomic<int> speak_pending{0};
  std::mutex speak_pending_mu;
  std::condition_variable speak_pending_cv;
  int settle_chunks_left{0};

  struct SpeakPendingGuard {
    LiveEngineState* st{nullptr};
    bool active{false};
    SpeakPendingGuard(LiveEngineState* s, bool enable) : st(s), active(enable) {
      if (active && st) {
        st->speak_pending.fetch_add(1, std::memory_order_acq_rel);
        st->notify_urgent_live_work();
      }
    }
    ~SpeakPendingGuard() {
      if (active && st) {
        {
          std::lock_guard<std::mutex> lk(st->speak_pending_mu);
          st->speak_pending.fetch_sub(1, std::memory_order_acq_rel);
        }
        st->speak_pending_cv.notify_all();
      }
    }
    SpeakPendingGuard(const SpeakPendingGuard&) = delete;
    SpeakPendingGuard& operator=(const SpeakPendingGuard&) = delete;
  };

  void wait_for_pending_speak_ms(int timeout_ms = 500) {
    if (speak_pending.load(std::memory_order_acquire) <= 0) return;
    std::unique_lock<std::mutex> lk(speak_pending_mu);
    speak_pending_cv.wait_for(lk, std::chrono::milliseconds(timeout_ms),
                              [&] { return speak_pending.load(std::memory_order_acquire) <= 0; });
  }
  std::atomic<std::uint64_t> barge_epoch{0};
  std::int64_t sim_clock_us{0};
  std::uint64_t audio_underruns{0};

  // Unsent 8-frame idle RGB slices (never seen by gateway -> safe to discard on speech/bridge!)
  // plus exact 9-frame rolling RGB history of the last frames actually sent to gateway.
  std::mutex slice_mu;
  std::deque<std::vector<std::byte>> idle_rgb_slices;
  std::string idle_slice_clip;
  std::string idle_slice_mood;
  std::deque<std::vector<std::uint8_t>> last_sent_rgb_9f;
  std::vector<std::uint8_t> tail9_packed_buf;
  std::vector<std::uint8_t> anchor_rgb_buf;  // portrait being encoded by /v1/live/encode_anchor
  bool need_motion_prefix_sync{false};

  void record_sent_rgb_locked(const std::byte* rgb, std::size_t rgb_len, bool synced_with_fh) {
    if (!rgb || rgb_len < kRgbFrameBytes) return;
    const std::size_t nf = rgb_len / kRgbFrameBytes;
    const std::size_t start_f = (nf > 9) ? (nf - 9) : 0;
    for (std::size_t i = start_f; i < nf; ++i) {
      std::vector<std::uint8_t> fr(kRgbFrameBytes);
      std::memcpy(fr.data(), rgb + i * kRgbFrameBytes, kRgbFrameBytes);
      last_sent_rgb_9f.push_back(std::move(fr));
      while (last_sent_rgb_9f.size() > 9) last_sent_rgb_9f.pop_front();
    }
    need_motion_prefix_sync = !synced_with_fh;
  }

  void discard_unsent_idle_slices() {
    std::lock_guard<std::mutex> slk(slice_mu);
    idle_rgb_slices.clear();
  }

  void clear_sent_history() {
    std::lock_guard<std::mutex> slk(slice_mu);
    idle_rgb_slices.clear();
    last_sent_rgb_9f.clear();
    need_motion_prefix_sync = false;
  }

  /// Pack the exact last 9 displayed RGB frames onto `video/tail9_rgb` on the Glitter Bus
  /// (padding by repeating the earliest frame if fewer than 9 frames have been displayed yet).
  bool publish_tail9_to_bus_locked(int* avail_out = nullptr) {
    if (!host) return false;
    {
      std::lock_guard<std::mutex> slk(slice_mu);
      if (last_sent_rgb_9f.empty()) return false;
      const std::size_t avail = last_sent_rgb_9f.size();
      if (avail_out) *avail_out = static_cast<int>(avail);
      tail9_packed_buf.resize(9 * kRgbFrameBytes);
      for (std::size_t i = 0; i < 9; ++i) {
        const std::size_t src_i = (avail >= 9) ? (avail - 9 + i)
                                               : (i < (9 - avail) ? 0 : (i - (9 - avail)));
        std::memcpy(tail9_packed_buf.data() + i * kRgbFrameBytes, last_sent_rgb_9f[src_i].data(),
                    kRgbFrameBytes);
      }
      need_motion_prefix_sync = false;
    }
    BusTensor bt{};
    bt.topic = "video/tail9_rgb";
    bt.dtype = DType::FP8_E4M3;  // 1 byte/element raw RGB buffer
    bt.rank = 4;
    bt.shape = {9, 512, 512, 3};
    bt.ptr = tail9_packed_buf.data();
    bt.byte_size = tail9_packed_buf.size();
    bt.on_device = false;
    host->bus().publish(std::move(bt));
    return true;
  }

  /// Sync active video engine's `[1f, 8f]` causal motion prefix to the EXACT last 9 RGB frames
  /// delivered to the gateway (~4 ms TRT encode) before starting Speech Chunk 0 or a diffusion bridge!
  void sync_flashhead_prefix_locked() {
    if (fh_id == kInvalidModelId || !host) return;
    // LTX-2.3/2.5 already maintain native GPU temporal carry latents (`v_carry_seq_`), and static
    // 1-frame TRT VideoEnc plans reject 9-frame RGB batches (and would wipe 2-latent carry!).
    if (video_arch == "ltx23" || video_arch == "ltx25") {
      std::lock_guard<std::mutex> slk(slice_mu);
      need_motion_prefix_sync = false;
      return;
    }
    {
      std::lock_guard<std::mutex> slk(slice_mu);
      if (!need_motion_prefix_sync || last_sent_rgb_9f.size() < 9) return;
    }
    if (!publish_tail9_to_bus_locked()) return;
    (void)host->command(fh_id, "sync_motion_prefix", "{\"topic\":\"video/tail9_rgb\"}");
  }

  std::string dynamic_pack_dir() const {
    const std::string base = scene_cache_dir.empty() ? "/tmp/glitter_scene_cache" : scene_cache_dir;
    return base + "/dynamic_pack";
  }

  static std::string fnv1a_hex16(std::string_view sv) {
    std::uint64_t h = 14695981039346656037ULL;
    for (unsigned char c : sv) {
      h ^= static_cast<std::uint64_t>(c);
      h *= 1099511628211ULL;
    }
    static constexpr char kHex[] = "0123456789abcdef";
    std::string out(16, '0');
    for (int i = 15; i >= 0; --i) {
      out[static_cast<std::size_t>(i)] = kHex[h & 0xFu];
      h >>= 4;
    }
    return out;
  }

  /// Ensure an arbitrary free-text LTX-2.5 prompt has a real Gemma-4-12B + LTX-2.5 connector
  /// embedding `.glit` cached on disk and registered for LTX-2.5. MUST be called OUTSIDE
  /// `acquire_ltx_locked()` so the 7.4 GiB encoder slab frees BEFORE the 11.3 GiB DiT loads!
  bool ensure_free_text_ltx_prompt_unlocked(const std::string& prompt_text,
                                            const std::string& gesture_id,
                                            std::string& key_out,
                                            std::string* timing_json_out = nullptr,
                                            std::string* err_out = nullptr) {
    key_out.clear();
    if (prompt_text.empty()) return true;

    // 1. Check already-available prompt names (without swapping dormant LTX DiT into RAM!)
    std::vector<std::string> known;
    {
      std::string pj;
      if (ltx23_id != kInvalidModelId) {
        RtGpuGuard lk(gpu_lock);
        if (host->command(ltx23_id, "list_prompts", "{}", &pj)) {
          (void)parse_json_string_array(pj, "prompts", known);
        }
      } else if (list_dormant_ltx_prompts_json(pj)) {
        (void)parse_json_string_array(pj, "prompts", known);
      }
    }
    auto is_known = [&](const std::string& k) {
      return !k.empty() && std::find(known.begin(), known.end(), k) != known.end();
    };
    if (is_known(prompt_text)) {
      key_out = prompt_text;
      return true;
    }
    if (!gesture_id.empty()) {
      if (const auto* def = find_standard_motion(gesture_id)) {
        if (prompt_text == def->prompt_key || prompt_text == def->fallback_key) {
          if (is_known(def->prompt_key)) {
            key_out = def->prompt_key;
            return true;
          }
        }
      }
    }

    const std::string dyn_key = "dyn_" + fnv1a_hex16(prompt_text);
    if (is_known(dyn_key)) {
      key_out = dyn_key;
      return true;
    }

    const std::string pdir =
        (scene_cache_dir.empty() ? "/tmp/glitter_scene_cache" : scene_cache_dir) + "/ltx_prompts";
    std::error_code ec;
    std::filesystem::create_directories(pdir, ec);
    const std::string glit_path = pdir + "/" + dyn_key + ".glit";

    auto register_glit = [&]() {
      const std::string payload = "{\"prompts_path\":\"" + json::escape(glit_path) +
                                  "\",\"name\":\"" + json::escape(dyn_key) + "\"}";
      RtGpuGuard lk(gpu_lock);
      if (std::find(extra_ltx_prompt_payloads.begin(), extra_ltx_prompt_payloads.end(), payload) ==
          extra_ltx_prompt_payloads.end()) {
        extra_ltx_prompt_payloads.push_back(payload);
      }
      if (ltx23_id != kInvalidModelId) {
        (void)host->command(ltx23_id, "register_prompt", payload);
      }
    };

    if (std::filesystem::exists(glit_path, ec) && std::filesystem::file_size(glit_path, ec) > 1024) {
      register_glit();
      key_out = dyn_key;
      if (timing_json_out) *timing_json_out = "{\"ok\":true,\"cache_hit\":true,\"name\":\"" + dyn_key + "\"}";
      return true;
    }

    if (ltx_enc_id == kInvalidModelId) {
      // No on-box text encoder available -> caller falls back to smart keyword prompt selection
      return false;
    }

    // Park ephemeral live LTX only when UMA headroom is below 10 GiB so chained Dreams keep
    // LTX-2.5 warm across Gemma-4 encodes (-4.6s!) whenever RAM headroom comfortably allows!
    if (ltx_live_ephemeral && ltx23_id != kInvalidModelId && host_mem_available_gib() < 10.0) {
      RtGpuGuard lk(gpu_lock);
      (void)park_ephemeral_ltx_for_media_locked();
    }

    note_media_activity_and_cancel_ple_promote();
    std::string ej, eerr;
    bool ok = false;
    {
      BgMediaGpuGuard lk(gpu_lock);
      ensure_uma_headroom_for_media_locked(4.5, "ltx25_enc");
      const std::string args = "{\"prompt\":\"" + json::escape(prompt_text) +
                               "\",\"name\":\"" + json::escape(dyn_key) +
                               "\",\"out_glit\":\"" + json::escape(glit_path) + "\"}";
      ok = host->command(ltx_enc_id, "encode", args, &ej, nullptr, &eerr);
      note_media_activity_now();
    }
    if (!ok) {
      if (err_out) *err_out = eerr;
      return false;
    }
    register_glit();
    key_out = dyn_key;
    if (timing_json_out) *timing_json_out = ej;
    std::printf("[glitter-ltx25-enc] encoded free-text prompt '%s' -> %s\n", dyn_key.c_str(),
                ej.c_str());
    std::fflush(stdout);
    return true;
  }

  /// Resolve a prompt name against currently loaded LTX-2.x prompts, with smart fallback for
  /// canonical standard motions (`std_<id>` -> `pixel_simple_<id>` -> scene keyword -> active).
  std::string resolve_ltx_prompt_locked(ModelId slot_id, const std::string& requested,
                                        const std::string& gesture_id,
                                        bool is_return = false) {
    if (slot_id == kInvalidModelId) return requested;
    std::string pj;
    if (!host->command(slot_id, "list_prompts", "{}", &pj)) return requested;
    std::vector<std::string> avail;
    (void)parse_json_string_array(pj, "prompts", avail);
    std::string active_p;
    (void)json::get_string(pj, "active_prompt", active_p);
    auto has_p = [&](const std::string& k) {
      return !k.empty() && std::find(avail.begin(), avail.end(), k) != avail.end();
    };
    if (has_p(requested)) return requested;
    if (is_return) {
      if (has_p("std_return_home")) return "std_return_home";
      if (has_p("pixel_simple_return")) return "pixel_simple_return";
      if (has_p("pixel_idle")) return "pixel_idle";
      return !active_p.empty() ? active_p : requested;
    }
    if (const auto* def = find_standard_motion(gesture_id)) {
      if (has_p(def->prompt_key)) return def->prompt_key;
      if (has_p(def->fallback_key)) return def->fallback_key;
    }
    if (!gesture_id.empty() && has_p("std_" + canon_motion_id(gesture_id))) {
      return "std_" + canon_motion_id(gesture_id);
    }
    // Never fall back to a talking portrait prompt ("pixel_talk") for arbitrary non-talking scenes!
    if (!requested.empty()) {
      const std::string lo = to_lower_str(requested);
      if ((lo.find("arcade") != std::string::npos || lo.find("galaga") != std::string::npos ||
           lo.find("game") != std::string::npos || lo.find("pixel art") != std::string::npos) &&
          has_p("scene_arcade")) {
        return "scene_arcade";
      }
      if ((lo.find("walk") != std::string::npos || lo.find("street") != std::string::npos ||
           lo.find("stroll") != std::string::npos || lo.find("tokyo") != std::string::npos) &&
          has_p("scene_walking")) {
        return "scene_walking";
      }
      if ((lo.find("star wars") != std::string::npos || lo.find("laser") != std::string::npos ||
           lo.find("space") != std::string::npos || lo.find("action") != std::string::npos ||
           lo.find("lightsaber") != std::string::npos) &&
          has_p("scene_action")) {
        return "scene_action";
      }
      if (has_p("scene_ambient")) return "scene_ambient";
    }
    if (!active_p.empty()) return active_p;
    return !avail.empty() ? avail.front() : requested;
  }

  /// Background-safe LTX-2.x -> FlashHead bookended motion/gesture/idle forge (must be called under
  /// BgGpuGuard or RtGpuGuard). Generates `ltx_frames` with LTX-2.x, optionally appends 24f FlashHead
  /// settle, persists `.glitclip`, optionally exports H.264 `.mp4`, and registers into FlashHead!
  bool run_forge_gesture_locked(const std::string& gesture_id, const std::string& prompt_name,
                                const std::string& return_prompt, const std::string& img_path,
                                const std::string& category, const std::string& mood_arg,
                                bool one_shot, int ltx_frames, int gesture_frames,
                                bool decoupled_return, bool bookend_home, int bookend_frame,
                                int tail_blend_frames, bool bookend_settle, double seed_val,
                                bool enqueue_after, const std::string& save_dir,
                                const std::string& export_mp4_path, bool return_b64_mp4,
                                std::string* json_out, std::string* err_out,
                                bool bank_latents = false, bool match_portrait_tone = false,
                                int pass_latents = 0, const std::string& for_entity = {}) {
    if (!has_ltx_capability() || flashhead_id == kInvalidModelId) {
      if (err_out) *err_out = "forge_gesture requires flashhead and resident/dormant ltx23/ltx25 Sparkle";
      return false;
    }
    if (bank_latents && !host->command(flashhead_id, "encode_clip", "{\"probe\":true}", nullptr,
                                       nullptr, err_out)) {
      return false;  // no clip encoder on this engine: said before the render, not after it
    }
    if (gesture_id.empty()) {
      if (err_out) *err_out = "forge_gesture requires non-empty 'gesture' or 'id'";
      return false;
    }
    LtxLease ltx_lease;
    if (!acquire_ltx_locked(ltx_lease, err_out, /*skip_ref_encode=*/true)) return false;
    const ModelId ltx_slot = ltx_lease.id;

    const std::string eff_prompt = resolve_ltx_prompt_locked(ltx_slot, prompt_name, gesture_id, false);
    if (eff_prompt.empty()) {
      if (err_out) *err_out = "forge_gesture requires 'prompt' (or a standard catalog motion id)";
      return false;
    }
    const std::string eff_return =
        decoupled_return ? resolve_ltx_prompt_locked(ltx_slot, return_prompt, gesture_id, true)
                         : return_prompt;
    const std::string eff_cat = category.empty() ? (one_shot ? "gesture" : "idle") : category;
    const std::string eff_mood = mood_arg.empty() ? "warm" : mood_arg;
    const auto t_all0 = std::chrono::steady_clock::now();
    std::string resolved_img = img_path;
    std::vector<std::byte> live_anchor_bytes;
    bool using_bus_anchor = false;
    if (resolved_img.empty()) {
      if (host->command(flashhead_id, "get_live_anchor_rgb", "{}", nullptr, &live_anchor_bytes) &&
          live_anchor_bytes.size() == kRgbFrameBytes) {
        BusTensor abt{};
        abt.topic = "video/forge_anchor";
        abt.dtype = DType::FP8_E4M3;
        abt.rank = 3;
        abt.shape = {512, 512, 3, 0};
        abt.ptr = live_anchor_bytes.data();
        abt.byte_size = live_anchor_bytes.size();
        abt.on_device = false;
        host->bus().publish(std::move(abt));
        using_bus_anchor = true;
      } else {
        std::string eref_j;
        if (host->command(ltx_slot, "entity_ref",
                          "{\"entity\":\"" + json::escape(entity) + "\"}", &eref_j)) {
          (void)json::get_string(eref_j, "ref_path", resolved_img);
        }
      }
    }

    // 1. Render LTX-2.x motion clip (`ltx_frames`, rounded cleanly to multiple of 24)
    const int req_ltx_f = std::max(24, ((ltx_frames + 23) / 24) * 24);
    std::ostringstream fargs;
    fargs << "{\"prompt\":\"" << json::escape(eff_prompt) << "\",\"frames\":" << req_ltx_f
          // In full: a stream writes a double to six digits, which makes neighbouring seeds one seed.
          << ",\"seed\":"
          << (std::isfinite(seed_val) ? static_cast<long long>(std::clamp(seed_val, -9.0e15, 9.0e15)) : 0LL)
          << ",\"bookend_home\":" << (bookend_home ? "true" : "false")
          << ",\"decoupled_return\":" << (decoupled_return ? "true" : "false")
          // A gesture is trimmed to its action. An idle keeps its whole return, so it lands home.
          << ",\"trim_idle_bookends\":" << ((decoupled_return && one_shot) ? "true" : "false")
          << ",\"tail_blend_frames\":" << std::max(0, tail_blend_frames)
          << ",\"match_portrait_tone\":" << (match_portrait_tone ? "true" : "false")
          // A bank plays whole 24-frame chunks: keep that much of the gesture's own settle.
          << ",\"trim_frame_multiple\":" << (bank_latents ? 24 : 3)
          << ",\"restore_config\":" << (ltx_lease.swapped ? "false" : "true");
    if (!eff_return.empty()) fargs << ",\"return_prompt\":\"" << json::escape(eff_return) << "\"";
    if (gesture_frames > 0) fargs << ",\"gesture_frames\":" << gesture_frames;
    if (pass_latents > 0) fargs << ",\"pass_latents\":" << pass_latents;
    if (bookend_frame >= 0) fargs << ",\"bookend_frame\":" << bookend_frame;
    if (!resolved_img.empty()) fargs << ",\"image_path\":\"" << json::escape(resolved_img) << "\"";
    else if (using_bus_anchor) fargs << ",\"topic\":\"video/forge_anchor\"";
    fargs << "}";

    std::string ltx_j;
    std::vector<std::byte> ltx_rgb;
    if (!host->command(ltx_slot, "render_forge_clip", fargs.str(), &ltx_j, &ltx_rgb, err_out)) {
      return false;
    }
    const int got_ltx_f = static_cast<int>(ltx_rgb.size() / kRgbFrameBytes);
    if (got_ltx_f < 9) {
      if (err_out) *err_out = "LTX-2.x render_forge_clip produced fewer than 9 frames";
      return false;
    }
    double ltx_ms = 0.0;
    double raw_psnr_db = 0.0;
    double bookend_psnr_db = 0.0;
    int used_bf = -1;
    int used_gf = 0;
    int used_rf = 0;
    bool used_decoupled = false;
    (void)json::get_number(ltx_j, "ltx_ms", ltx_ms);
    (void)json::get_number(ltx_j, "raw_bookend_psnr_db", raw_psnr_db);
    (void)json::get_number(ltx_j, "bookend_psnr_db", bookend_psnr_db);
    (void)json::get_int(ltx_j, "bookend_frame", used_bf);
    (void)json::get_int(ltx_j, "gesture_frames", used_gf);
    (void)json::get_int(ltx_j, "return_frames", used_rf);
    (void)json::get_bool(ltx_j, "decoupled_return", used_decoupled);

    // 2. Bookend return to exact anchor via ONE 24f FlashHead settle chunk (~200 ms)
    std::vector<std::byte> full_clip = std::move(ltx_rgb);
    double settle_ms = 0.0;
    int total_frames = got_ltx_f;
    if (bookend_settle && got_ltx_f >= 9) {
      BusTensor tbt{};
      tbt.topic = "video/forge_tail9";
      tbt.dtype = DType::FP8_E4M3;
      tbt.rank = 4;
      tbt.shape = {9, 512, 512, 3};
      tbt.ptr = full_clip.data() + static_cast<std::size_t>(got_ltx_f - 9) * kRgbFrameBytes;
      tbt.byte_size = 9 * kRgbFrameBytes;
      tbt.on_device = false;
      host->bus().publish(std::move(tbt));

      std::ostringstream sargs;
      sargs << "{\"tail9_topic\":\"video/forge_tail9\"";
      if (!resolved_img.empty()) sargs << ",\"image_path\":\"" << json::escape(resolved_img) << "\"";
      else if (using_bus_anchor) sargs << ",\"anchor_topic\":\"video/forge_anchor\"";
      sargs << "}";

      std::string set_j;
      std::vector<std::byte> settle_rgb;
      if (!host->command(flashhead_id, "render_settle_from_rgb9", sargs.str(), &set_j, &settle_rgb,
                         err_out)) {
        return false;
      }
      (void)json::get_number(set_j, "settle_ms", settle_ms);
      full_clip.insert(full_clip.end(), settle_rgb.begin(), settle_rgb.end());
      total_frames = static_cast<int>(full_clip.size() / kRgbFrameBytes);
    }

    // 3. Register + persist into FlashHead's dynamic expanding avatar pack
    BusTensor cbt{};
    cbt.topic = "video/forge_clip_rgb";
    cbt.dtype = DType::FP8_E4M3;
    cbt.rank = 4;
    cbt.shape = {static_cast<std::size_t>(total_frames), 512, 512, 3};
    cbt.ptr = full_clip.data();
    cbt.byte_size = full_clip.size();
    cbt.on_device = false;
    host->bus().publish(std::move(cbt));

    // 3a. For an avatar bank: the clip as bank latents, handed back to the caller, who writes the
    // bank. The clip is not kept here as raw frames, and a clip that cannot be encoded fails the
    // forge. A raw filming of it from before would play in its place, so that goes too, when the
    // clip is for the avatar on stage (the only one whose raw clips are loaded).
    std::vector<std::byte> clip_latents;
    std::string latents_j;
    const bool to_bank = bank_latents;
    if (to_bank &&
        !host->command(flashhead_id, "encode_clip",
                       "{\"topic\":\"video/forge_clip_rgb\",\"id\":\"" + json::escape(gesture_id) +
                           "\",\"forget_raw\":" +
                           (for_entity.empty() || for_entity == entity ? "true" : "false") + "}",
                       &latents_j, &clip_latents, err_out)) {
      return false;
    }

    const std::string out_dir = save_dir.empty() ? dynamic_pack_dir() : save_dir;
    std::ostringstream rargs;
    rargs << "{\"id\":\"" << json::escape(gesture_id) << "\",\"entity\":\"" << json::escape(entity)
          << "\",\"scene\":\"" << json::escape(active_scene) << "\",\"category\":\""
          << json::escape(eff_cat) << "\",\"mood\":\"" << json::escape(eff_mood)
          << "\",\"prompt\":\"" << json::escape(eff_prompt) << "\",\"num_frames\":" << total_frames
          << ",\"one_shot\":" << (one_shot ? "true" : "false")
          << ",\"topic\":\"video/forge_clip_rgb\",\"save_dir\":\"" << json::escape(out_dir) << "\"}";
    std::string reg_j;
    if (!to_bank && !host->command(flashhead_id, "register_dynamic_clip", rargs.str(), &reg_j,
                                   nullptr, err_out)) {
      return false;
    }

    // 4. Optional browser-playable H.264 MP4 preview export for Avatar Studio UX / pack authoring
    std::string written_mp4;
    std::size_t mp4_bytes = 0;
    std::string mp4_b64;
    if (!export_mp4_path.empty() || return_b64_mp4) {
      const std::string target_mp4 =
          !export_mp4_path.empty()
              ? export_mp4_path
              : (out_dir + "/" + entity + "/gestures/" + canon_motion_id(gesture_id) + ".mp4");
      std::string enc_err;
      if (encode_rgb24_to_mp4(full_clip.data(), full_clip.size(), 512, 512, 25, "", target_mp4,
                              &enc_err)) {
        written_mp4 = target_mp4;
        std::vector<std::uint8_t> mp4_raw;
        if (read_file_bytes(target_mp4, mp4_raw)) {
          mp4_bytes = mp4_raw.size();
          if (return_b64_mp4) mp4_b64 = base64_encode_bytes(mp4_raw.data(), mp4_raw.size());
        }
      }
    }

    if (enqueue_after && !to_bank) {
      (void)host->command(flashhead_id, "direct",
                          "{\"gesture\":\"" + json::escape(gesture_id) + "\"}");
    }
    ltx_lease.release();
    refresh_telemetry_locked();
    const double total_ms =
        std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t_all0).count();
    if (json_out) {
      std::string dp;
      (void)json::get_string(reg_j, "disk_path", dp);
      std::ostringstream resp;
      resp << "{\"ok\":true,\"id\":\"" << json::escape(canon_motion_id(gesture_id))
           << "\",\"gesture\":\"" << json::escape(gesture_id) << "\",\"category\":\""
           << json::escape(eff_cat) << "\",\"mood\":\"" << json::escape(eff_mood)
           << "\",\"one_shot\":" << (one_shot ? "true" : "false") << ",\"prompt\":\""
           << json::escape(eff_prompt) << "\",\"return_prompt\":\"" << json::escape(eff_return)
           << "\",\"ltx_frames\":" << got_ltx_f
           << ",\"decoupled_return\":" << (used_decoupled ? "true" : "false")
           << ",\"gesture_frames\":" << used_gf << ",\"return_frames\":" << used_rf
           << ",\"bookend_home\":" << (bookend_home ? "true" : "false")
           << ",\"bookend_frame\":" << used_bf << ",\"raw_bookend_psnr_db\":" << raw_psnr_db
           << ",\"bookend_psnr_db\":" << bookend_psnr_db
           << ",\"bookend_settle\":" << (bookend_settle ? "true" : "false")
           << ",\"total_frames\":" << total_frames
           << ",\"duration_s\":" << (static_cast<double>(total_frames) / 25.0)
           << ",\"ltx_ms\":" << ltx_ms << ",\"settle_ms\":" << settle_ms
           << ",\"total_ms\":" << total_ms << ",\"disk_path\":\"" << json::escape(dp)
           << "\",\"mp4_path\":\"" << json::escape(written_mp4) << "\",\"mp4_bytes\":" << mp4_bytes
           << ",\"enqueued\":" << ((enqueue_after && !to_bank) ? "true" : "false");
      if (!mp4_b64.empty()) resp << ",\"b64_mp4\":\"" << mp4_b64 << "\"";
      if (to_bank && latents_j.size() > 2) {
        // `{"ok":true,"latent_shape":[...],"latent_dtype":"BF16"}` -> its fields, then the latents
        resp << "," << latents_j.substr(latents_j.find(',') + 1, latents_j.size() - latents_j.find(',') - 2)
             << ",\"latent_b64\":\"" << base64_encode_bytes(clip_latents.data(), clip_latents.size())
             << "\"";
      }
      resp << "}";
      *json_out = resp.str();
    }
    return true;
  }

  // Cached telemetry metrics
  double voice_ms_per_frame{0.0};
  double chunk_ms{0.0};
  double dit_ms{0.0};
  double vae_ms{0.0};
  double aud_ms{0.0};
  double gb10_duty_pct{0.0};
  int ltx23_active_steps{0};
  bool ltx23_adaptive_steps{false};
  int ltx23_adaptive_degrades{0};
  int ltx23_adaptive_recoveries{0};
  std::string active_scene{"studio"};
  std::string active_clip{"wander"};
  std::string avail_entities_json{"[]"};
  std::string avail_moods_json{"[\"neutral\",\"warm\"]"};
  std::string gestures_json{"[]"};
  std::string dynamic_gestures_json{"[]"};

  LiveEngineState() : rolling_w2v_16k(kW2vWin16kSamples, 0.0f) {}

  std::string presets_json() const {
    namespace fs = std::filesystem;
    const std::string ent = entity.empty() ? "default" : entity;
    if (!preset_dir.empty() && fs::is_directory(preset_dir)) {
      std::vector<std::string> wav_ids;
      const std::string prefix = ent + "_";
      for (const auto& entry : fs::directory_iterator(preset_dir)) {
        if (!entry.is_regular_file()) continue;
        const std::string stem = entry.path().stem().string();
        if (entry.path().extension() == ".wav" && stem.rfind(prefix, 0) == 0) {
          wav_ids.push_back(stem);
        }
      }
      if (!wav_ids.empty()) {
        std::sort(wav_ids.begin(), wav_ids.end());
        std::ostringstream ss;
        ss << "{\"" << json::escape(ent) << "\":[";
        for (std::size_t i = 0; i < wav_ids.size(); ++i) {
          if (i) ss << ",";
          ss << "{\"id\":\"" << json::escape(wav_ids[i]) << "\",\"label\":\""
             << json::escape(wav_ids[i]) << " (Cached WAV)\",\"mood\":\"warm\"}";
        }
        ss << "]}";
        return ss.str();
      }
    }
    std::ostringstream ss;
    ss << "{\"" << json::escape(ent) << "\":["
       << "{\"id\":\"greeting\",\"label\":\"Glitter SM121 Intro\",\"mood\":\"warm\"},"
       << "{\"id\":\"fast\",\"label\":\"Real-Time Voice + Video\",\"mood\":\"curious\"},"
       << "{\"id\":\"sparkles\",\"label\":\"Unified Memory Pool\",\"mood\":\"playful\"}"
       << "]}";
    return ss.str();
  }

  void refresh_telemetry_locked() {
    std::string d_stat, f_stat;
    if (drama_id != kInvalidModelId) (void)host->command(drama_id, "status", "{}", &d_stat);
    if (fh_id != kInvalidModelId) (void)host->command(fh_id, "status", "{}", &f_stat);

    double v_ms = 0.0, c_ms = 0.0, d_ms = 0.0, va_ms = 0.0, w_ms = 0.0, p_ms = 0.0, idle_ms = 0.0;
    bool d_act = false;
    (void)json::get_number(d_stat, "frame_ms", v_ms);
    (void)json::get_bool(d_stat, "active", d_act);
    bool voice_encode = false;
    (void)json::get_bool(d_stat, "audio_encoder", voice_encode);
    (void)json::get_number(f_stat, "chunk_ms", c_ms);
    (void)json::get_number(f_stat, "dit4_ms", d_ms);
    (void)json::get_number(f_stat, "vae_ms", va_ms);
    (void)json::get_number(f_stat, "w2v_ms", w_ms);
    (void)json::get_number(f_stat, "proj_ms", p_ms);
    (void)json::get_number(f_stat, "idle_ms", idle_ms);
    std::string clip, tier, scn;
    if (json::get_string(f_stat, "active_clip", clip) && !clip.empty()) active_clip = clip;
    if (json::get_string(f_stat, "pack_tier", tier) && !tier.empty()) pack_tier = tier;
    if (json::get_string(f_stat, "active_scene", scn) && !scn.empty()) active_scene = scn;
    (void)json::get_int(f_stat, "active_steps", ltx23_active_steps);
    (void)json::get_bool(f_stat, "adaptive_steps", ltx23_adaptive_steps);
    (void)json::get_int(f_stat, "adaptive_degrades", ltx23_adaptive_degrades);
    (void)json::get_int(f_stat, "adaptive_recoveries", ltx23_adaptive_recoveries);

    auto extract_arr = [](std::string_view src, std::string_view key, std::string& dst) {
      const std::string pat = "\"" + std::string(key) + "\":[";
      const std::size_t p = src.find(pat);
      if (p == std::string_view::npos) return;
      const std::size_t b = p + pat.size() - 1;
      const std::size_t e = src.find(']', b);
      if (e != std::string_view::npos) dst = std::string(src.substr(b, e - b + 1));
    };
    extract_arr(f_stat, "available_entities", avail_entities_json);
    extract_arr(f_stat, "available_moods", avail_moods_json);
    extract_arr(f_stat, "wander_gestures", gestures_json);
    extract_arr(f_stat, "dynamic_gestures", dynamic_gestures_json);
    if (flashhead_id != kInvalidModelId && flashhead_id != fh_id) {
      std::string fh_stat;
      if (host->command(flashhead_id, "status", "{}", &fh_stat)) {
        extract_arr(fh_stat, "dynamic_gestures", dynamic_gestures_json);
      }
    }

    const bool speaking = d_act || !pending_pcm_44k.empty() || !pending_texts.empty() ||
                          speech_active_atomic.load(std::memory_order_acquire);
    if (v_ms > 0.0) voice_ms_per_frame = v_ms;
    const double rt_factor = (voice_ms_per_frame > 0.0) ? (46.4399 / voice_ms_per_frame) : 0.0;
    const double chunk_dur_ms = static_cast<double>(std::max(1, video_chunk_frames)) * 40.0;
    const double voice_frames_per_chunk = chunk_dur_ms / 46.4399;
    const double eff_chunk =
        speaking ? (c_ms > 0.0 ? c_ms : 434.0) : (idle_ms > 0.0 ? idle_ms : 110.0);
    chunk_ms = eff_chunk;
    dit_ms = speaking ? d_ms : 0.0;
    vae_ms = speaking ? va_ms : (idle_ms > 0.0 ? idle_ms : 110.0);
    aud_ms = speaking ? (voice_frames_per_chunk * voice_ms_per_frame + w_ms + p_ms) : 0.0;
    gb10_duty_pct = ((dit_ms + vae_ms + aud_ms) / chunk_dur_ms) * 100.0;

    bool p_ready = false;
    // Ready means everything the profile promises is loaded. The first name of each pair is the
    // one the catalog's bundles use.
    const bool face_and_voice = drama_id != kInvalidModelId && fh_id != kInvalidModelId;
    if (profile == "avatar-only" || profile == "presence-only") {
      p_ready = face_and_voice;
    } else if (profile == "compact" || profile == "lite-64g") {
      p_ready = face_and_voice && stt_id != kInvalidModelId;
    } else if (profile == "presence") {
      p_ready = face_and_voice && stt_id != kInvalidModelId && scorer_id != kInvalidModelId;
    } else {
      p_ready = (drama_id != kInvalidModelId && fh_id != kInvalidModelId &&
                 stt_id != kInvalidModelId && scorer_id != kInvalidModelId &&
                 llm_id != kInvalidModelId);
    }
    const auto dsw = host->dynamic_swap_stats();
    const auto dormant = host->dormant_slots();

    std::ostringstream ss;
    const std::string avail_ltx_arch =
        (ltx23_id != kInvalidModelId) ? ltx_arch : find_dormant_ltx_arch();
    ss << "{\"ok\":true,\"product\":\"SparkLive\",\"brand\":\"Enntity Labs\""
       << ",\"runtime\":\"glitter-sm121-sparkles\",\"engine\":\"glitter-sm121-sparkles\""
       << ",\"profile\":\"" << json::escape(profile) << "\""
       << ",\"device\":\"" << json::escape(host->cuda().info().name) << "\""
       << ",\"state\":\"" << (speaking ? "speaking" : "idle") << "\""
       << ",\"mode\":\"" << json::escape(mode) << "\""
       << ",\"entity\":\"" << json::escape(entity) << "\""
       << ",\"pack_tier\":\"" << json::escape(pack_tier) << "\""
       << ",\"video_arch\":\"" << json::escape(video_arch) << "\""
       << ",\"dual_video_resident\":"
       << ((flashhead_id != kInvalidModelId && ltx23_id != kInvalidModelId) ? "true" : "false")
       << ",\"dual_video_ready\":"
       << ((flashhead_id != kInvalidModelId && !avail_ltx_arch.empty()) ? "true" : "false")
       << ",\"available_video_engines\":["
       << (flashhead_id != kInvalidModelId ? "\"flashhead\"" : "")
       << ((flashhead_id != kInvalidModelId && !avail_ltx_arch.empty()) ? "," : "")
       << (!avail_ltx_arch.empty() ? ("\"" + avail_ltx_arch + "\"") : "") << "]"
       << ",\"chunk_frames\":" << video_chunk_frames
       << ",\"live_world\":" << (live_world_active ? "true" : "false")
       << ",\"scene_gen\":" << scene_gen.load(std::memory_order_acquire)
       << ",\"dream_staging\":" << (dream_staging_count.load(std::memory_order_acquire) > 0 ? "true" : "false")
       << ",\"active_scene\":\"" << json::escape(active_scene) << "\""
       << ",\"mood\":\"" << json::escape(mood) << "\""
       << ",\"mood_locked\":" << (mood_locked ? "true" : "false")
       << ",\"active_clip\":\"" << json::escape(active_clip) << "\""
       << ",\"available_entities\":" << avail_entities_json
       << ",\"available_moods\":" << avail_moods_json
       << ",\"wander_gestures\":" << gestures_json
       << ",\"dynamic_gestures\":" << dynamic_gestures_json
       << ",\"presets\":" << presets_json()
       << ",\"load_secs\":" << load_secs
       << ",\"voice_ms_per_frame\":" << voice_ms_per_frame
       << ",\"ms_per_frame\":" << voice_ms_per_frame
       << ",\"rt_factor\":" << rt_factor
       << ",\"chunk_ms\":" << chunk_ms
       << ",\"dit_ms\":" << dit_ms
       << ",\"vae_ms\":" << vae_ms
       << ",\"aud_ms\":" << aud_ms
       << ",\"gb10_duty_pct\":" << gb10_duty_pct
       << ",\"ltx23_active_steps\":" << ltx23_active_steps
       << ",\"ltx23_adaptive_steps\":" << (ltx23_adaptive_steps ? "true" : "false")
       << ",\"ltx23_adaptive_degrades\":" << ltx23_adaptive_degrades
       << ",\"ltx23_adaptive_recoveries\":" << ltx23_adaptive_recoveries
       << ",\"audio_underruns\":" << audio_underruns
       << ",\"rt_yields\":" << rt_yields.load(std::memory_order_relaxed)
       << ",\"bg_llm_preempts\":" << bg_llm_preempts.load(std::memory_order_relaxed)
       << ",\"presence_ready\":" << (p_ready ? "true" : "false")
       << ",\"capabilities\":{\"tts\":" << (drama_id != kInvalidModelId ? "true" : "false")
       << ",\"voice_encode\":" << (voice_encode ? "true" : "false")
       << ",\"video\":" << (fh_id != kInvalidModelId ? "true" : "false")
       << ",\"stt\":" << (stt_id != kInvalidModelId ? "true" : "false")
       << ",\"scorer\":" << (scorer_id != kInvalidModelId ? "true" : "false")
       << ",\"embeddings\":" << (embed_id != kInvalidModelId ? "true" : "false")
       << ",\"llm\":" << (llm_id != kInvalidModelId ? "true" : "false")
       << ",\"image_gen\":" << (has_image_gen_capability() ? "true" : "false")
       << ",\"video_gen\":" << ((video_gen_id != kInvalidModelId || has_ltx_capability()) ? "true" : "false")
       << ",\"ltx_video\":" << (has_ltx_capability() ? "true" : "false")
       << ",\"ltx_prompt_encoder\":" << (ltx_enc_id != kInvalidModelId ? "true" : "false")
       << ",\"motion_forge\":" << ((has_ltx_capability() && flashhead_id != kInvalidModelId) ? "true" : "false")
       << ",\"scene_compile\":" << (has_image_gen_capability() ? "true" : "false") << "}"
       << ",\"display_carveout_mib\":"
       << (static_cast<double>(host->display_carveout_bytes()) / (1024.0 * 1024.0))
       << ",\"dynamic_swaps\":{\"swap_ins\":" << dsw.total_swap_ins
       << ",\"swap_outs\":" << dsw.total_swap_outs
       << ",\"last_swap_in_ms\":" << dsw.last_swap_in_ms
       << ",\"dormant_count\":" << dormant.size() << "}"
       << ",\"weight_arena_gib\":"
       << (static_cast<double>(host->weights().used_bytes()) / (1024.0 * 1024.0 * 1024.0))
       << ",\"weight_arena_cap_gib\":"
       << (static_cast<double>(host->weights().capacity_bytes()) / (1024.0 * 1024.0 * 1024.0))
       << ",\"llm_ple_mode\":\""
       << (llm_ple_mode.load(std::memory_order_relaxed) == 2
               ? "resident"
               : (llm_ple_mode.load(std::memory_order_relaxed) == 1 ? "mmap" : "none"))
       << "\",\"mem_avail_gib\":" << host_mem_available_gib()
       << ",\"loaded_sparkles\":[";
    const auto slots = host->loaded_slots();
    for (std::size_t i = 0; i < slots.size(); ++i) {
      if (i > 0) ss << ",";
      ss << "{\"id\":" << slots[i].id << ",\"name\":\"" << json::escape(slots[i].name)
         << "\",\"arch\":\"" << json::escape(slots[i].arch) << "\"}";
    }
    ss << "],\"dormant_sparkles\":[";
    for (std::size_t i = 0; i < dormant.size(); ++i) {
      if (i > 0) ss << ",";
      ss << "{\"name\":\"" << json::escape(dormant[i].name)
         << "\",\"arch\":\"" << json::escape(dormant[i].arch)
         << "\",\"keep_warm\":" << (dormant[i].keep_warm_after_use ? "true" : "false") << "}";
    }
    ss << "]}";

    std::lock_guard<std::mutex> tlk(tel_mu);
    cached_health_json = ss.str();
  }

  std::string direction_json_locked() const {
    std::ostringstream ss;
    ss << "{\"sticky_mood\":\"" << json::escape(mood) << "\",\"intensity\":0.88,\"mood_locked\":"
       << (mood_locked ? "true" : "false") << ",\"energy\":" << energy << "}";
    return ss.str();
  }

  void apply_markup_locked(std::string_view text, bool allow_gesture = true) {
    const auto pm = parse_spoken_markup(text, mood);
    if (!pm.has_cue) return;
    if (!pm.mood.empty()) mood = pm.mood;
    if (fh_id != kInvalidModelId) {
      std::ostringstream a;
      a << "{\"mood\":\"" << json::escape(pm.mood) << "\",\"from_speak\":true";
      if (allow_gesture && !pm.gesture.empty()) {
        a << ",\"gesture\":\"" << json::escape(pm.gesture) << "\"";
      }
      a << "}";
      std::string fh_resp;
      if (host->command(fh_id, "direct", a.str(), &fh_resp)) {
        std::string canon;
        if (json::get_string(fh_resp, "mood", canon) && !canon.empty()) mood = canon;
      }
    }
  }

  bool start_next_segment_locked(std::string* out_j = nullptr, std::string* err_out = nullptr) {
    if (drama_id == kInvalidModelId || pending_texts.empty()) return false;
    QueuedSpeechSeg cur = std::move(pending_texts.front());
    pending_texts.pop_front();
    apply_markup_locked(cur.text);
    std::string seg = strip_visual_cues_for_tts(cur.text);
    // Coalesce consecutive queued follow-up sentences (up to 480 chars) into ONE cohesive
    // Drama 3 prosody pass whenever the next item shares the same voice_register and has
    // no new visual mood/gesture cue. Shifting registers breaks cleanly between sentences!
    constexpr std::size_t kMaxCoalescedChars = 480;
    while (!seg.empty() && !pending_texts.empty()) {
      const QueuedSpeechSeg& next_item = pending_texts.front();
      if (next_item.voice_register != cur.voice_register) break;
      if (parse_spoken_markup(next_item.text, mood).has_cue) break;
      const std::string next_clean = strip_visual_cues_for_tts(next_item.text);
      if (next_clean.empty()) {
        pending_texts.pop_front();
        continue;
      }
      if (seg.size() + 1 + next_clean.size() > kMaxCoalescedChars) break;
      seg.push_back(' ');
      seg += next_clean;
      pending_texts.pop_front();
    }
    if (seg.empty()) {
      // Visual-only segment (e.g. "[waves]") already directed FlashHead; skip empty TTS.
      return !pending_texts.empty() ? start_next_segment_locked(out_j, err_out) : true;
    }
    const auto preset = preset_for_voice_register(cur.voice_register);
    const double eff_temp = (cur.temperature > 0.05) ? cur.temperature : preset.temperature;
    const double eff_top_p = (cur.top_p > 0.05) ? cur.top_p : preset.top_p;
    const double eff_cfg = (cur.cfg_gamma >= 1.0) ? cur.cfg_gamma : preset.cfg_gamma;
    const int eff_top_k = (cur.top_k >= 0) ? cur.top_k : preset.top_k;
    const double eff_tw_temp =
        (cur.tower_temperature > 0.05) ? cur.tower_temperature : preset.tower_temperature;
    const double eff_tw_top_p =
        (cur.tower_top_p > 0.05) ? cur.tower_top_p : preset.tower_top_p;
    if (cur.reset_conversation) live_segment_continued_ = false;
    const bool eff_continue = !cur.reset_conversation && cur.continue_conversation;
    const bool eff_record = cur.record_history || eff_continue;
    std::ostringstream args;
    args << "{\"text\":\"" << json::escape(seg) << "\",\"entity\":\"" << json::escape(entity)
         << "\"";
    if (!cur.voice_register.empty()) {
      args << ",\"voice_register\":\"" << json::escape(cur.voice_register) << "\"";
    }
    if (!cur.extra_refs.empty()) {
      args << ",\"extra_refs\":\"" << json::escape(cur.extra_refs) << "\"";
    }
    args << ",\"max_frames\":" << kMaxSpeechFrames << ",\"temperature\":" << eff_temp
         << ",\"top_p\":" << eff_top_p << ",\"top_k\":" << eff_top_k
         << ",\"tower_temperature\":" << eff_tw_temp << ",\"tower_top_p\":" << eff_tw_top_p
         << ",\"cfg_gamma\":" << eff_cfg << ",\"stop_on_eos\":true"
         << ",\"continue_conversation\":" << (eff_continue ? "true" : "false")
         << ",\"record_history\":" << (eff_record ? "true" : "false");
    if (cur.reset_conversation) args << ",\"reset_conversation\":true";
    args << "}";
    if (!host->command(drama_id, "speak", args.str(), out_j, nullptr, err_out)) return false;
    live_segment_continued_ = eff_record;
    pending_texts_atomic.store(!pending_texts.empty(), std::memory_order_release);
    drama_speaking = true;
    settle_chunks_left = 1;
    return true;
  }

  void drain_drama_pcm_locked() {
    if (drama_id == kInvalidModelId) return;
    std::string dj;
    std::vector<std::byte> pcm_b;
    if (!host->command(drama_id, "drain_pcm", "{}", &dj, &pcm_b)) return;
    bool act = false;
    (void)json::get_bool(dj, "active", act);
    drama_speaking = act;
    if (!pcm_b.empty()) {
      const std::size_t n = pcm_b.size() / sizeof(float);
      const auto* fp = reinterpret_cast<const float*>(pcm_b.data());
      pending_pcm_44k.insert(pending_pcm_44k.end(), fp, fp + n);
    }
  }

  void step_scheduler_once_locked(bool advance_drama = true) {
    ExecContext ctx{&host->cuda(), &host->scratch(), &host->kv_pool(), &host->bus(), sim_clock_us};
    const auto t0 = std::chrono::steady_clock::now();
    const bool ran = host->scheduler().step(ctx);
    const auto dt_us = std::chrono::duration_cast<std::chrono::microseconds>(
                           std::chrono::steady_clock::now() - t0)
                           .count();
    if (ran) {
      sim_clock_us += std::max<std::int64_t>(1, dt_us);
      if (advance_drama && drama_id != kInvalidModelId && drama_speaking) {
        const double ms = static_cast<double>(dt_us) / 1000.0;
        std::string cj;
        if (host->command(drama_id, "consume_audio", "{\"ms\":" + std::to_string(ms) + "}", &cj)) {
          bool ur = false;
          if (json::get_bool(cj, "underrun", ur) && ur) ++audio_underruns;
        }
      }
      drain_drama_pcm_locked();
    } else {
      sim_clock_us += 10'000;
      if (advance_drama && drama_id != kInvalidModelId && drama_speaking) {
        (void)host->command(drama_id, "consume_audio", "{\"ms\":10.0}");
      }
    }
  }

  /// Append natural ultra-quiet room-tone air (~-64 dBFS low-pass filtered) instead of
  /// dead-vacuum digital zeroes so inter-segment joins feel like an open live mic.
  void append_room_air_locked(std::size_t n_samples) {
    constexpr float kAmp = 0.00055f;
    for (std::size_t i = 0; i < n_samples; ++i) {
      room_air_rng_ = room_air_rng_ * 1664525u + 1013904223u;
      const float white =
          (static_cast<float>((room_air_rng_ >> 8) & 0xFFFFu) / 32768.0f) - 1.0f;
      room_air_lp_ = 0.85f * room_air_lp_ + 0.15f * white;
      pending_pcm_44k.push_back(room_air_lp_ * kAmp);
    }
  }

  /// Trim excessive Drama 3 trailing EOS silence off `pending_pcm_44k` before splicing the next
  /// queued segment so inter-segment joins feel like a crisp natural breath instead of a hitch.
  void trim_trailing_silence_locked() {
    if (pending_pcm_44k.size() <= kMaxSegmentTailSilence44) return;
    constexpr float kQuietThresh = 0.0045f;
    std::size_t quiet = 0;
    const std::size_t n = pending_pcm_44k.size();
    while (quiet < n && std::fabs(pending_pcm_44k[n - 1 - quiet]) < kQuietThresh) {
      ++quiet;
    }
    if (quiet <= kMaxSegmentTailSilence44) return;
    const std::size_t drop = quiet - kMaxSegmentTailSilence44;
    pending_pcm_44k.resize(n - drop);
    // 3 ms cosine-like linear fade-out on the trimmed tail to prevent any DC click.
    constexpr std::size_t kFade = 132;
    const std::size_t m = pending_pcm_44k.size();
    const std::size_t fade = std::min(kFade, m);
    for (std::size_t i = 0; i < fade; ++i) {
      const float gain = static_cast<float>(fade - 1 - i) / static_cast<float>(fade);
      pending_pcm_44k[m - fade + i] *= gain;
    }
  }

  /// Render ONE sample-locked `SAL1` chunk (live speech A+V, live_settle_home, or 4-frame idle slice).
  bool produce_next_sal1_chunk(std::vector<std::byte>& sal1_out, std::string& clip_out,
                               std::string& mood_out, std::string* err_out,
                               int max_bg_wait_ms = 0, int buffered_frames = -1,
                               int speech_fg_slice_ms = 0) {
    // Fast-path RAM idle slice delivery: 2 out of 3 idle pulls return in <0.5 ms with ZERO GPU
    // lock contention, keeping Inkling prefill/decode completely uninterrupted while holding a
    // tight 8-frame (320 ms) idle cadence on the gateway!
    if (!urgent_live_work.load(std::memory_order_acquire) &&
        speak_pending.load(std::memory_order_acquire) == 0 && !speech_was_active) {
      std::vector<std::byte> cached_rgb;
      {
        std::lock_guard<std::mutex> slk(slice_mu);
        if (!idle_rgb_slices.empty()) {
          cached_rgb = std::move(idle_rgb_slices.front());
          idle_rgb_slices.pop_front();
          clip_out = idle_slice_clip;
          mood_out = idle_slice_mood;
          record_sent_rgb_locked(cached_rgb.data(), cached_rgb.size(), false);
        }
      }
      if (!cached_rgb.empty()) {
        const std::uint32_t flags = 0u;
        const std::uint32_t rgb_len = static_cast<std::uint32_t>(cached_rgb.size());
        const std::uint32_t pcm_len = 0u;
        sal1_out.resize(16 + rgb_len);
        std::memcpy(sal1_out.data() + 0, "SAL1", 4);
        std::memcpy(sal1_out.data() + 4, &flags, 4);
        std::memcpy(sal1_out.data() + 8, &rgb_len, 4);
        std::memcpy(sal1_out.data() + 12, &pcm_len, 4);
        std::memcpy(sal1_out.data() + 16, cached_rgb.data(), rgb_len);
        return true;
      }
    }

    // If a cold /v1/live/speak onset is waiting for or running Drama 3 prefill, yield BEFORE
    // taking the GPU lock so we never stall /v1/live/speak behind a throwaway idle render —
    // once /v1/live/speak finishes prefill (~150 ms), we immediately render Speech Chunk 0!
    if (speak_pending.load(std::memory_order_acquire) > 0 &&
        !speech_active_atomic.load(std::memory_order_acquire)) {
      wait_for_pending_speak_ms(500);
      max_bg_wait_ms = 0;
    }

    bool has_speech = false;
    bool was_speaking_before = false;
    int speech_emit_frames = video_chunk_frames;
    std::vector<float> chunk_44k;
    const std::uint64_t pre_epoch = barge_epoch.load(std::memory_order_acquire);
    std::uint64_t epoch0 = 0;
    const auto overall_wall_t0 = std::chrono::steady_clock::now();

    for (int speak_yield = 0; speak_yield < 2; ++speak_yield) {
      bool yield_to_pending_speak = false;
      const auto chunk_wall_t0 = std::chrono::steady_clock::now();
      {
        LiveChunkGpuGuard lk(gpu_lock, max_bg_wait_ms, urgent_live_work, speech_fg_slice_ms,
                             barge_epoch, pre_epoch);
        if (auto_return_fh_pending) {
          auto_return_fh_pending = false;
          (void)return_to_flashhead_seamless_locked(/*use_tail9_glide=*/true);
        }
        epoch0 = barge_epoch.load(std::memory_order_acquire);
        was_speaking_before = speech_was_active;
        drain_drama_pcm_locked();

        // Prime Drama 3 until we have 1 full chunk (960-2560 ms) or all queued segments complete.
        // Never break early and zero-pad a half-filled chunk while `pending_texts` already has
        // the next segment ready. During large LTX-2.5 chunks (48-64f), grant brief 25ms yields to
        // Bank-0 foreground LLM every 12 Drama-3 steps when Gateway runway is safe (>=28f) so
        // concurrent LLM tokens never stall for ~900ms during TTS synthesis!
        bool prefilled_segment_this_chunk = false;
        const bool is_ltx_engine = (video_arch == "ltx23" || video_arch == "ltx25");
        const bool is_nonface_subchunk = is_ltx_engine && live_world_active;
        const int eff_chunk_frames = is_nonface_subchunk ? 32 : video_chunk_frames;
        const std::size_t eff_pcm44_samples =
            is_nonface_subchunk ? ((32u * kPcm44Rate) / 25u) : chunk_pcm44_samples;
        int drama_steps_since_yield = 0;
        int drama_fg_yield_ms = 0;
        while (pending_pcm_44k.size() < eff_pcm44_samples) {
          if (drama_speaking) {
            step_scheduler_once_locked();
            if (is_ltx_engine && gpu_lock.has_fg_llm_active_or_waiting()) {
              const double el_ms = std::chrono::duration<double, std::milli>(
                                       std::chrono::steady_clock::now() - overall_wall_t0)
                                       .count();
              const int rem_f = (buffered_frames >= 0)
                                    ? (buffered_frames - static_cast<int>(el_ms / 40.0))
                                    : 999;
              const bool safe_runway = (rem_f >= 20);
              const int step_cadence = safe_runway ? 12 : 14;
              const int max_drama_y = safe_runway ? 140 : 105;
              const int slice_drama_y = 35;
              if (drama_fg_yield_ms < max_drama_y && ++drama_steps_since_yield >= step_cadence) {
                drama_steps_since_yield = 0;
                const auto ty0 = std::chrono::steady_clock::now();
                lk.yield_to_fg_llm(slice_drama_y, barge_epoch, epoch0);
                drama_fg_yield_ms += static_cast<int>(
                    std::chrono::duration<double, std::milli>(
                        std::chrono::steady_clock::now() - ty0)
                        .count());
              }
            }
            continue;
          }
          if (!pending_texts.empty()) {
            if (!pending_pcm_44k.empty()) {
              trim_trailing_silence_locked();
              append_room_air_locked(kBreathPcm44Samples);
            }
            if (!start_next_segment_locked(nullptr, err_out)) return false;
            prefilled_segment_this_chunk = true;
            continue;
          }
          break;
        }

        has_speech = !pending_pcm_44k.empty();
        // If this idle next_chunk woke up and won gpu_lock right ahead of an incoming /v1/live/speak,
        // release gpu_lock immediately WITHOUT clearing urgent_live_work or rendering a throwaway
        // idle chunk, wait for /v1/live/speak's Drama 3 prefill (~150 ms), and render Speech Chunk 0!
        if (!has_speech && !speech_was_active &&
            speak_pending.load(std::memory_order_acquire) > 0 && speak_yield == 0) {
          yield_to_pending_speak = true;
        } else {
          if (fh_id != kInvalidModelId && (video_arch == "ltx23" || video_arch == "ltx25")) {
            const double drama_elapsed_ms =
                std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() -
                                                          chunk_wall_t0)
                    .count();
            const int est_buf =
                (buffered_frames >= 0)
                    ? std::max(0, buffered_frames - static_cast<int>(drama_elapsed_ms / 40.0))
                    : -1;
            const bool drama_still_busy =
                drama_speaking || !pending_texts.empty() ||
                (has_speech && drama_elapsed_ms >= 250.0);
            const bool fg_llm_busy = gpu_lock.has_fg_llm_active_or_waiting();
            (void)host->command(
                fh_id, "set_buffer_runway",
                "{\"buffered_frames\":" + std::to_string(est_buf) +
                    ",\"drama_busy\":" + std::string(drama_still_busy ? "true" : "false") +
                    ",\"fg_llm_busy\":" + std::string(fg_llm_busy ? "true" : "false") + "}");
          }
          speech_emit_frames = eff_chunk_frames;
          if (has_speech) {
            speech_was_active = true;
            speech_active_atomic.store(true, std::memory_order_release);
            chunk_44k.assign(eff_pcm44_samples, 0.0f);
            const std::size_t take = std::min(eff_pcm44_samples, pending_pcm_44k.size());
            for (std::size_t i = 0; i < take; ++i) {
              chunk_44k[i] = pending_pcm_44k.front();
              pending_pcm_44k.pop_front();
            }
            if (pending_pcm_44k.empty() && !drama_speaking && pending_texts.empty() &&
                take < eff_pcm44_samples) {
              const int real_f = static_cast<int>((take * 25u + kPcm44Rate - 1u) / kPcm44Rate);
              if (video_arch == "flashhead") {
                speech_emit_frames = std::clamp(real_f + 3, 6, eff_chunk_frames);
              } else {
                speech_emit_frames = std::clamp(real_f + 4, 12, eff_chunk_frames);
              }
            }
          }

          // Mid-chunk release ONLY if we did NOT already grant a pre-chunk FG Inkling slice
          // (prevents double-yielding on stale `buffered_frames`!) AND Gateway holds a safe cushion
          // AND no freshly staged scene transition is waiting to pop Chunk 0 immediately.
          const int min_fg_yield_buf = (video_chunk_frames >= 48) ? 64 : 38;
          const bool has_pending_transition =
              (next_transition_ms.load(std::memory_order_acquire) > 0);
          const bool allow_fg_yield = has_speech && was_speaking_before && !prefilled_segment_this_chunk &&
                                      !has_pending_transition &&
                                      speech_fg_slice_ms == 0 &&
                                      gpu_lock.has_fg_llm_active_or_waiting() &&
                                      (buffered_frames < 0 || buffered_frames >= min_fg_yield_buf);
          if (!allow_fg_yield) {
            std::vector<std::int16_t> pcm_i16;
            bool is_idle_slice_render = false;
            bool used_prerendered_nonface_chunk = false;
            std::vector<std::byte> prerendered_rgb;
            if (has_speech && !holding_dream_loop && live_world_active &&
                fh_id != kInvalidModelId &&
                (video_arch == "ltx23" || video_arch == "ltx25") &&
                mode != "voice_only" && mode != "motion_only") {
              // Non-face live video (pure-T2V worlds & external-photo I2V) needs zero lip-sync:
              // if `prepare_live_scene` already pre-rendered Chunk 0, pair it directly with live
              // Drama 3 voiceover PCM (<5 ms swap!) instead of discarding 2s of GPU work!
              std::string pj;
              if (host->command(fh_id, "pop_chunk", "{}", &pj, &prerendered_rgb, err_out)) {
                bool has_c = false;
                (void)json::get_bool(pj, "has_chunk", has_c);
                if (has_c && prerendered_rgb.size() >= kRgbFrameBytes) {
                  used_prerendered_nonface_chunk = true;
                  (void)json::get_string(pj, "clip", clip_out);
                  const std::size_t pre_f = prerendered_rgb.size() / kRgbFrameBytes;
                  const std::size_t want_pcm = (pre_f * kPcm44Rate) / 25u;
                  if (want_pcm > chunk_44k.size()) {
                    const std::size_t extra_need = want_pcm - chunk_44k.size();
                    while (pending_pcm_44k.size() < extra_need) {
                      if (drama_speaking) {
                        step_scheduler_once_locked();
                        continue;
                      }
                      if (!pending_texts.empty()) {
                        if (!pending_pcm_44k.empty()) {
                          trim_trailing_silence_locked();
                          append_room_air_locked(kBreathPcm44Samples);
                        }
                        if (!start_next_segment_locked(nullptr, err_out)) return false;
                        continue;
                      }
                      break;
                    }
                    const std::size_t prev_sz = chunk_44k.size();
                    chunk_44k.resize(want_pcm, 0.0f);
                    const std::size_t take_extra = std::min(extra_need, pending_pcm_44k.size());
                    for (std::size_t i = 0; i < take_extra; ++i) {
                      chunk_44k[prev_sz + i] = pending_pcm_44k.front();
                      pending_pcm_44k.pop_front();
                    }
                  }
                  pcm_i16.resize(want_pcm);
                  for (std::size_t i = 0; i < want_pcm; ++i) {
                    const float c = std::clamp(chunk_44k[i], -1.0f, 1.0f);
                    pcm_i16[i] = static_cast<std::int16_t>(std::lround(c * 32767.0f));
                  }
                  speech_emit_frames = static_cast<int>(pre_f);
                }
              }
            }
            if (has_speech && !used_prerendered_nonface_chunk) {
              discard_unsent_idle_slices();
              sync_flashhead_prefix_locked();
              pcm_i16.resize(eff_pcm44_samples);
              for (std::size_t i = 0; i < eff_pcm44_samples; ++i) {
                const float c = std::clamp(chunk_44k[i], -1.0f, 1.0f);
                pcm_i16[i] = static_cast<std::int16_t>(std::lround(c * 32767.0f));
              }
              auto chunk_16k = resample_linear(chunk_44k.data(), chunk_44k.size(), kPcm44Rate, 16000);
              if (chunk_16k.size() < chunk_pcm16k_samples) chunk_16k.resize(chunk_pcm16k_samples, 0.0f);
              const std::size_t keep = w2v_win16k_samples - chunk_pcm16k_samples;
              std::memmove(rolling_w2v_16k.data(), rolling_w2v_16k.data() + chunk_pcm16k_samples,
                           keep * sizeof(float));
              std::memcpy(rolling_w2v_16k.data() + keep, chunk_16k.data(),
                          chunk_pcm16k_samples * sizeof(float));

              BusTensor bt{};
              bt.topic = "tts/pcm_16k";
              bt.dtype = DType::F32;
              bt.rank = 1;
              bt.shape = {rolling_w2v_16k.size(), 0, 0, 0};
              bt.ptr = rolling_w2v_16k.data();
              bt.byte_size = rolling_w2v_16k.size() * sizeof(float);
              bt.on_device = false;
              host->bus().publish(std::move(bt));

              if (!holding_dream_loop && fh_id != kInvalidModelId && mode != "voice_only" &&
                  mode != "motion_only") {
                (void)host->command(fh_id, "queue_audio",
                                    "{\"topic\":\"tts/pcm_16k\",\"offset\":0,\"valid_frames\":" +
                                        std::to_string(speech_emit_frames) + "}");
              }
            } else if (!holding_dream_loop && !live_world_active && speech_was_active &&
                       settle_chunks_left > 0 && fh_id != kInvalidModelId &&
                       mode != "voice_only" && mode != "motion_only") {
              discard_unsent_idle_slices();
              sync_flashhead_prefix_locked();
              is_idle_slice_render = true;
              --settle_chunks_left;
              if (settle_chunks_left == 0) {
                speech_was_active = false;
                live_segment_continued_ = false;
                speech_active_atomic.store(false, std::memory_order_release);
                speech_chunk0_done.store(false, std::memory_order_release);
                if (speak_pending.load(std::memory_order_acquire) == 0) {
                  urgent_live_work.store(false, std::memory_order_release);
                }
              }
              std::fill(rolling_w2v_16k.begin(), rolling_w2v_16k.end(), 0.0f);
              (void)host->command(fh_id, "request_settle", "{}");
            } else if (holding_dream_loop) {
              speech_was_active = false;
              live_segment_continued_ = false;
              speech_active_atomic.store(false, std::memory_order_release);
              speech_chunk0_done.store(false, std::memory_order_release);
              if (speak_pending.load(std::memory_order_acquire) == 0) {
                urgent_live_work.store(false, std::memory_order_release);
              }
            } else if (fh_id != kInvalidModelId && mode != "voice_only") {
              speech_was_active = false;
              live_segment_continued_ = false;
              speech_active_atomic.store(false, std::memory_order_release);
              speech_chunk0_done.store(false, std::memory_order_release);
              if (speak_pending.load(std::memory_order_acquire) == 0) {
                urgent_live_work.store(false, std::memory_order_release);
              }
              // Check if a gesture/mood arrived while in calm base idle (`warm_presence_*`):
              // if so, smoothly glide to common home via FlashHead DiT instead of hard-restarting!
              bool bridging = false;
              if (mode != "motion_only") {
                std::string br_j;
                if (host->command(fh_id, "begin_base_idle_bridge", "{}", &br_j)) {
                  (void)json::get_bool(br_j, "bridging", bridging);
                }
              }
              if (bridging) {
                discard_unsent_idle_slices();
                sync_flashhead_prefix_locked();
                is_idle_slice_render = true;
                std::fill(rolling_w2v_16k.begin(), rolling_w2v_16k.end(), 0.0f);
              } else {
                // If we already hold unsent slices of a non-base clip (e.g. direct arrived mid-gesture),
                // serve the next slice cleanly so zero frames are skipped!
                std::vector<std::byte> pending_slice;
                {
                  std::lock_guard<std::mutex> slk(slice_mu);
                  if (!idle_rgb_slices.empty()) {
                    pending_slice = std::move(idle_rgb_slices.front());
                    idle_rgb_slices.pop_front();
                    clip_out = idle_slice_clip;
                    mood_out = idle_slice_mood;
                    record_sent_rgb_locked(pending_slice.data(), pending_slice.size(), false);
                  }
                }
                if (!pending_slice.empty()) {
                  const std::uint32_t flags = 0u;
                  const std::uint32_t rgb_len = static_cast<std::uint32_t>(pending_slice.size());
                  const std::uint32_t pcm_len = 0u;
                  sal1_out.resize(16 + rgb_len);
                  std::memcpy(sal1_out.data() + 0, "SAL1", 4);
                  std::memcpy(sal1_out.data() + 4, &flags, 4);
                  std::memcpy(sal1_out.data() + 8, &rgb_len, 4);
                  std::memcpy(sal1_out.data() + 12, &pcm_len, 4);
                  std::memcpy(sal1_out.data() + 16, pending_slice.data(), rgb_len);
                  return true;
                }
                is_idle_slice_render = true;
                std::fill(rolling_w2v_16k.begin(), rolling_w2v_16k.end(), 0.0f);
                (void)host->command(fh_id, "request_idle", "{}");
              }
            }

            const auto video_t0 = std::chrono::steady_clock::now();
            const double drama_ms_chunk =
                std::chrono::duration<double, std::milli>(video_t0 - chunk_wall_t0).count();
            int chunk_steps_used = 0;
            bool aborted_idle_for_speak = false;
            std::vector<std::byte> rgb_bytes;
            if (used_prerendered_nonface_chunk) {
              rgb_bytes = std::move(prerendered_rgb);
              is_idle_slice_render = false;
            } else if (holding_dream_loop && dream_hold_num_frames > 0 && mode != "voice_only") {
              // Dream A -> Dream B 0%-GPU living loop hold: gently ping-pong Dream A's cached RGB
              // frames (paired with live Drama 3 voice PCM if the avatar is speaking!) so we NEVER snap
              // back to the FlashHead studio desk while Qwen-Image/Gemma-4 stage Dream B!
              const int emit_n = has_speech ? std::max(1, speech_emit_frames) : 4;
              rgb_bytes.resize(static_cast<std::size_t>(emit_n) * kRgbFrameBytes);
              for (int fi = 0; fi < emit_n; ++fi) {
                const int idx = std::clamp(dream_hold_cursor, 0, dream_hold_num_frames - 1);
                std::memcpy(rgb_bytes.data() + static_cast<std::size_t>(fi) * kRgbFrameBytes,
                            dream_hold_frames.data() + static_cast<std::size_t>(idx) * kRgbFrameBytes,
                            kRgbFrameBytes);
                if (dream_hold_num_frames > 1) {
                  dream_hold_cursor += dream_hold_dir;
                  if (dream_hold_cursor >= dream_hold_num_frames) {
                    dream_hold_cursor = dream_hold_num_frames - 2;
                    dream_hold_dir = -1;
                  } else if (dream_hold_cursor < 0) {
                    dream_hold_cursor = 1;
                    dream_hold_dir = 1;
                  }
                }
              }
              clip_out = "dream_hold_" + active_scene;
              is_idle_slice_render = false;
            } else if (fh_id != kInvalidModelId && mode != "voice_only") {
              const bool is_ltx_loop = (video_arch == "ltx23" || video_arch == "ltx25");
              int ltx_slices_since_yield = 0;
              int fg_yield_used_ms = 0;
              for (int guard = 0; guard < 256; ++guard) {
                std::string pj;
                if (!host->command(fh_id, "pop_chunk", "{}", &pj, &rgb_bytes, err_out)) return false;
                bool has_c = false;
                (void)json::get_bool(pj, "has_chunk", has_c);
                if (has_c) {
                  (void)json::get_string(pj, "clip", clip_out);
                  (void)json::get_int(pj, "steps_used", chunk_steps_used);
                  break;
                }
                step_scheduler_once_locked(/*advance_drama=*/!is_ltx_loop);
                if (is_ltx_loop) {
                  if (dream_staging_count.load(std::memory_order_acquire) > 0 &&
                      !holding_dream_loop && last_dream_chunk_rgb.size() >= kRgbFrameBytes) {
                    // A new Dream (or Wake) is waiting to stage on LTX-2.5 right now: abort this
                    // throwaway Dream-A chunk immediately (~35 ms) and enter 0%-GPU dream-hold so
                    // audio/video stay 25 fps while the new Dream gets immediate GPU access!
                    std::string cj;
                    (void)host->command(fh_id, "cancel_idle", "{\"force\":true}", &cj);
                    const std::size_t last_off = last_dream_chunk_rgb.size() - kRgbFrameBytes;
                    dream_hold_frames.assign(
                        last_dream_chunk_rgb.begin() + static_cast<std::ptrdiff_t>(last_off),
                        last_dream_chunk_rgb.end());
                    dream_hold_num_frames = 1;
                    dream_hold_cursor = 0;
                    dream_hold_dir = 0;
                    holding_dream_loop = true;
                    discard_unsent_idle_slices();
                    const int emit_n = has_speech ? std::max(1, speech_emit_frames) : 4;
                    rgb_bytes.resize(static_cast<std::size_t>(emit_n) * kRgbFrameBytes);
                    for (int fi = 0; fi < emit_n; ++fi) {
                      std::memcpy(
                          rgb_bytes.data() + static_cast<std::size_t>(fi) * kRgbFrameBytes,
                          dream_hold_frames.data(), kRgbFrameBytes);
                    }
                    clip_out = "dream_hold_" + active_scene;
                    is_idle_slice_render = false;
                    break;
                  }
                  if (!has_speech && speak_pending.load(std::memory_order_acquire) > 0) {
                    // Abort an in-flight throwaway LTX idle chunk BEFORE v_carry_seq_ is written so
                    // Speech Chunk 0 starts in ~150 ms instead of burning 1.5-2.0s finishing idle!
                    std::string cj;
                    bool cancelled = false;
                    if (speak_yield == 0 && host->command(fh_id, "cancel_idle", "{}", &cj) &&
                        json::get_bool(cj, "cancelled", cancelled) && cancelled) {
                      aborted_idle_for_speak = true;
                      yield_to_pending_speak = true;
                      break;
                    }
                    lk.yield_briefly();
                  } else if (gpu_lock.has_fg_llm_active_or_waiting()) {
                    const double elapsed_ms =
                        std::chrono::duration<double, std::milli>(
                            std::chrono::steady_clock::now() - chunk_wall_t0)
                            .count();
                    const int est_rem_f =
                        (buffered_frames >= 0)
                            ? (buffered_frames - static_cast<int>(elapsed_ms / 40.0))
                            : 999;
                    if (!has_speech && !live_world_active) {
                      if (est_rem_f >= 16 && fg_yield_used_ms < 360) {
                        const auto ty0 = std::chrono::steady_clock::now();
                        lk.yield_to_fg_llm(80, barge_epoch, epoch0);
                        fg_yield_used_ms += static_cast<int>(
                            std::chrono::duration<double, std::milli>(
                                std::chrono::steady_clock::now() - ty0)
                                .count());
                      }
                    } else if (!has_speech && live_world_active) {
                      // Continuous pure-T2V worlds in 3-step during FG LLM take ~1.55s per 64f
                      // (2.56s playback -> +1,010ms surplus!): yield 55ms every 2 slices up to
                      // 550ms so Bank-0 SparkQwen runs 25-80 tok/s with 0f video freeze!
                      if (est_rem_f >= 18 && fg_yield_used_ms < 550 &&
                          ++ltx_slices_since_yield >= 2) {
                        ltx_slices_since_yield = 0;
                        const auto ty0 = std::chrono::steady_clock::now();
                        lk.yield_to_fg_llm(55, barge_epoch, epoch0);
                        fg_yield_used_ms += static_cast<int>(
                            std::chrono::duration<double, std::milli>(
                                std::chrono::steady_clock::now() - ty0)
                                .count());
                      }
                    } else if (has_speech) {
                      const bool d_busy = drama_speaking || !pending_texts.empty();
                      const int req_runway = d_busy ? 16 : 14;
                      const bool has_runway = (est_rem_f >= req_runway);
                      // Spread Bank-0 foreground LLM micro-yields evenly across ALL DiT steps
                      // (once every 6 slices = once per DiT step when low-runway, every 3 slices
                      // when runway is safe) so SparkQwen never hits a multi-second blackout!
                      const int max_y = has_runway
                                            ? (live_world_active ? (d_busy ? 320 : 520)
                                                                 : (d_busy ? 300 : 500))
                                            : (was_speaking_before ? 240 : 180);
                      const int slice_y =
                          has_runway ? (d_busy ? 50 : 65) : (was_speaking_before ? 45 : 35);
                      const int every_n = has_runway ? 3 : 6;
                      if (fg_yield_used_ms < max_y && ++ltx_slices_since_yield >= every_n) {
                        ltx_slices_since_yield = 0;
                        const auto ty0 = std::chrono::steady_clock::now();
                        lk.yield_to_fg_llm(slice_y, barge_epoch, epoch0);
                        fg_yield_used_ms += static_cast<int>(
                            std::chrono::duration<double, std::milli>(
                                std::chrono::steady_clock::now() - ty0)
                                .count());
                      }
                    }
                  }
                }
              }
            }
            if (!aborted_idle_for_speak) {
            refresh_telemetry_locked();
            if (const char* lt = std::getenv("GLITTER_LIVE_TRACE"); lt && lt[0] == '1') {
              const auto t_now = std::chrono::steady_clock::now();
              const double vid_ms =
                  std::chrono::duration<double, std::milli>(t_now - video_t0).count();
              const double tot_ms =
                  std::chrono::duration<double, std::milli>(t_now - chunk_wall_t0).count();
              std::printf(
                  "[glitter-live-timing] arch=%s scene=%s clip=%s spk=%d f=%zu steps=%d "
                  "drama=%.0fms vid=%.0fms tot=%.0fms buf=%d\n",
                  video_arch.c_str(), active_scene.c_str(), clip_out.c_str(), has_speech ? 1 : 0,
                  rgb_bytes.size() / kRgbFrameBytes, chunk_steps_used, drama_ms_chunk, vid_ms,
                  tot_ms, buffered_frames);
              std::fflush(stdout);
            }
            if (clip_out.empty()) clip_out = active_clip;
            mood_out = mood;

            // Trim silent tail on final short speech chunks for BOTH FlashHead and LTX-2.5 so
            // short spoken replies never end in 1+ second of frozen silent video!
            if (has_speech && speech_emit_frames > 0 &&
                rgb_bytes.size() > static_cast<std::size_t>(speech_emit_frames) * kRgbFrameBytes) {
              rgb_bytes.resize(static_cast<std::size_t>(speech_emit_frames) * kRgbFrameBytes);
            }

            // Slice idle/settle/bridge chunks ONLY for FlashHead (3-frame = 120 ms FIFO slices so
            // FlashHead holds a tight 320 ms idle cushion). Live LTX-2.5 Dreams (both Dream(self)
            // and pure-T2V worlds) emit full chunks directly so Gateway keeps a 2.5-3.5s live
            // cushion and speech onset NEVER drains frame_q dry!
            const std::size_t total_frames = rgb_bytes.size() / kRgbFrameBytes;
            const int idle_slice_f =
                ((video_chunk_frames % kIdleSliceFrames) == 0) ? kIdleSliceFrames
                                                               : ((video_chunk_frames % 4) == 0 ? 4 : kIdleSliceFrames);
            if (!holding_dream_loop && !rgb_bytes.empty() &&
                (video_arch == "ltx23" || video_arch == "ltx25")) {
              snapshot_dream_hold_locked(rgb_bytes.data(), rgb_bytes.size());
            }
            if (is_idle_slice_render && video_arch == "flashhead" &&
                total_frames > static_cast<std::size_t>(idle_slice_f) &&
                rgb_bytes.size() == total_frames * kRgbFrameBytes) {
              const std::size_t first_bytes = static_cast<std::size_t>(idle_slice_f) * kRgbFrameBytes;
              {
                std::lock_guard<std::mutex> slk(slice_mu);
                idle_rgb_slices.clear();
                idle_slice_clip = clip_out;
                idle_slice_mood = mood_out;
                for (std::size_t off_f = static_cast<std::size_t>(idle_slice_f);
                     off_f < total_frames;
                     off_f += static_cast<std::size_t>(idle_slice_f)) {
                  const std::size_t nf =
                      std::min<std::size_t>(static_cast<std::size_t>(idle_slice_f), total_frames - off_f);
                  const std::size_t nb = nf * kRgbFrameBytes;
                  std::vector<std::byte> sl(nb);
                  std::memcpy(sl.data(), rgb_bytes.data() + off_f * kRgbFrameBytes, nb);
                  idle_rgb_slices.push_back(std::move(sl));
                }
                record_sent_rgb_locked(rgb_bytes.data(), first_bytes, false);
              }
              rgb_bytes.resize(first_bytes);
            } else if (!rgb_bytes.empty()) {
              std::lock_guard<std::mutex> slk(slice_mu);
              record_sent_rgb_locked(rgb_bytes.data(), rgb_bytes.size(), true);
            }

            if (auto_return_fh_chunks_left > 0 && !holding_dream_loop &&
                (video_arch == "ltx23" || video_arch == "ltx25")) {
              if (--auto_return_fh_chunks_left == 0) {
                auto_return_fh_pending = true;
              }
            }

            if (has_speech) {
              speech_chunk0_done.store(true, std::memory_order_release);
              if (total_frames > 0 && total_frames < static_cast<std::size_t>(video_chunk_frames)) {
                const std::size_t exp_pcm = (total_frames * kPcm44Rate) / 25u;
                if (pcm_i16.size() > exp_pcm) pcm_i16.resize(exp_pcm);
              }
            }
            const std::uint32_t flags = has_speech ? 1u : 0u;
            const std::uint32_t rgb_len = static_cast<std::uint32_t>(rgb_bytes.size());
            const std::uint32_t pcm_len =
                static_cast<std::uint32_t>(pcm_i16.size() * sizeof(std::int16_t));
            sal1_out.resize(16 + rgb_len + pcm_len);
            std::memcpy(sal1_out.data() + 0, "SAL1", 4);
            std::memcpy(sal1_out.data() + 4, &flags, 4);
            std::memcpy(sal1_out.data() + 8, &rgb_len, 4);
            std::memcpy(sal1_out.data() + 12, &pcm_len, 4);
            if (rgb_len > 0) std::memcpy(sal1_out.data() + 16, rgb_bytes.data(), rgb_len);
            if (pcm_len > 0) std::memcpy(sal1_out.data() + 16 + rgb_len, pcm_i16.data(), pcm_len);
            return true;
            }
          }
        }
      }
      if (yield_to_pending_speak) {
        wait_for_pending_speak_ms(500);
        max_bg_wait_ms = 0;
        continue;
      }
      break;
    }

    // Chunk 1+ path: CPU PCM i16 + 44.1k->16k resample OUTSIDE RtGpuGuard so Inkling gets a clean slice!
    std::vector<std::int16_t> pcm_i16(chunk_pcm44_samples);
    for (std::size_t i = 0; i < chunk_pcm44_samples; ++i) {
      const float c = std::clamp(chunk_44k[i], -1.0f, 1.0f);
      pcm_i16[i] = static_cast<std::int16_t>(std::lround(c * 32767.0f));
    }
    auto chunk_16k = resample_linear(chunk_44k.data(), chunk_44k.size(), kPcm44Rate, 16000);
    if (chunk_16k.size() < chunk_pcm16k_samples) chunk_16k.resize(chunk_pcm16k_samples, 0.0f);
    std::this_thread::yield();

    std::vector<std::byte> rgb_bytes;
    bool chunk_valid = true;
    {
      RtGpuGuard lk(gpu_lock);
      if (barge_epoch.load(std::memory_order_acquire) != epoch0) {
        chunk_valid = false;
        pcm_i16.clear();
        if (holding_dream_loop && dream_hold_num_frames > 0 && mode != "voice_only") {
        const int emit_n = std::max(1, speech_emit_frames);
        rgb_bytes.resize(static_cast<std::size_t>(emit_n) * kRgbFrameBytes);
        for (int fi = 0; fi < emit_n; ++fi) {
          const int idx = std::clamp(dream_hold_cursor, 0, dream_hold_num_frames - 1);
          std::memcpy(rgb_bytes.data() + static_cast<std::size_t>(fi) * kRgbFrameBytes,
                      dream_hold_frames.data() + static_cast<std::size_t>(idx) * kRgbFrameBytes,
                      kRgbFrameBytes);
          if (dream_hold_num_frames > 1) {
            dream_hold_cursor += dream_hold_dir;
            if (dream_hold_cursor >= dream_hold_num_frames) {
              dream_hold_cursor = dream_hold_num_frames - 2;
              dream_hold_dir = -1;
            } else if (dream_hold_cursor < 0) {
              dream_hold_cursor = 1;
              dream_hold_dir = 1;
            }
          }
        }
        clip_out = "dream_hold_" + active_scene;
      } else if (fh_id != kInvalidModelId && mode != "voice_only") {
          std::fill(rolling_w2v_16k.begin(), rolling_w2v_16k.end(), 0.0f);
          // Smoothly glide mouth shut onto home via settle chunk instead of snapping to idle!
          (void)host->command(fh_id, "request_settle", "{}");
        }
      } else {
        const std::size_t keep = w2v_win16k_samples - chunk_pcm16k_samples;
        std::memmove(rolling_w2v_16k.data(), rolling_w2v_16k.data() + chunk_pcm16k_samples,
                     keep * sizeof(float));
        std::memcpy(rolling_w2v_16k.data() + keep, chunk_16k.data(),
                    chunk_pcm16k_samples * sizeof(float));

        BusTensor bt{};
        bt.topic = "tts/pcm_16k";
        bt.dtype = DType::F32;
        bt.rank = 1;
        bt.shape = {rolling_w2v_16k.size(), 0, 0, 0};
        bt.ptr = rolling_w2v_16k.data();
        bt.byte_size = rolling_w2v_16k.size() * sizeof(float);
        bt.on_device = false;
        host->bus().publish(std::move(bt));

        if (!holding_dream_loop && fh_id != kInvalidModelId && mode != "voice_only" &&
            mode != "motion_only") {
          (void)host->command(fh_id, "queue_audio",
                              "{\"topic\":\"tts/pcm_16k\",\"offset\":0,\"valid_frames\":" +
                                  std::to_string(speech_emit_frames) + "}");
        }
      }

      if (holding_dream_loop && dream_hold_num_frames > 0 && mode != "voice_only") {
        const int emit_n = std::max(1, speech_emit_frames);
        rgb_bytes.resize(static_cast<std::size_t>(emit_n) * kRgbFrameBytes);
        for (int fi = 0; fi < emit_n; ++fi) {
          const int idx = std::clamp(dream_hold_cursor, 0, dream_hold_num_frames - 1);
          std::memcpy(rgb_bytes.data() + static_cast<std::size_t>(fi) * kRgbFrameBytes,
                      dream_hold_frames.data() + static_cast<std::size_t>(idx) * kRgbFrameBytes,
                      kRgbFrameBytes);
          if (dream_hold_num_frames > 1) {
            dream_hold_cursor += dream_hold_dir;
            if (dream_hold_cursor >= dream_hold_num_frames) {
              dream_hold_cursor = dream_hold_num_frames - 2;
              dream_hold_dir = -1;
            } else if (dream_hold_cursor < 0) {
              dream_hold_cursor = 1;
              dream_hold_dir = 1;
            }
          }
        }
        clip_out = "dream_hold_" + active_scene;
      } else if (fh_id != kInvalidModelId && mode != "voice_only") {
        const bool is_ltx_loop = (video_arch == "ltx23" || video_arch == "ltx25");
        int ltx_slices_since_yield = 0;
        int fg_yield_used_ms = 0;
        for (int guard = 0; guard < 256; ++guard) {
          std::string pj;
          if (!host->command(fh_id, "pop_chunk", "{}", &pj, &rgb_bytes, err_out)) return false;
          bool has_c = false;
          (void)json::get_bool(pj, "has_chunk", has_c);
          if (has_c) {
            (void)json::get_string(pj, "clip", clip_out);
            break;
          }
          step_scheduler_once_locked();
          if (is_ltx_loop && dream_staging_count.load(std::memory_order_acquire) > 0 &&
              !holding_dream_loop && last_dream_chunk_rgb.size() >= kRgbFrameBytes) {
            std::string cj;
            (void)host->command(fh_id, "cancel_idle", "{\"force\":true}", &cj);
            const std::size_t last_off = last_dream_chunk_rgb.size() - kRgbFrameBytes;
            dream_hold_frames.assign(
                last_dream_chunk_rgb.begin() + static_cast<std::ptrdiff_t>(last_off),
                last_dream_chunk_rgb.end());
            dream_hold_num_frames = 1;
            dream_hold_cursor = 0;
            dream_hold_dir = 0;
            holding_dream_loop = true;
            discard_unsent_idle_slices();
            const int emit_n = std::max(1, speech_emit_frames);
            rgb_bytes.resize(static_cast<std::size_t>(emit_n) * kRgbFrameBytes);
            for (int fi = 0; fi < emit_n; ++fi) {
              std::memcpy(rgb_bytes.data() + static_cast<std::size_t>(fi) * kRgbFrameBytes,
                          dream_hold_frames.data(), kRgbFrameBytes);
            }
            clip_out = "dream_hold_" + active_scene;
            break;
          }
          if (is_ltx_loop && gpu_lock.has_fg_llm_active_or_waiting()) {
            const double elapsed_ms =
                std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() -
                                                          overall_wall_t0)
                    .count();
            const int est_rem_f =
                (buffered_frames >= 0) ? (buffered_frames - static_cast<int>(elapsed_ms / 40.0))
                                       : 999;
            const bool d_busy = drama_speaking || !pending_texts.empty();
            const int req_runway = d_busy ? 16 : 14;
            const bool has_runway = (est_rem_f >= req_runway);
            const int max_y = has_runway
                                  ? (live_world_active ? (d_busy ? 320 : 520)
                                                       : (d_busy ? 300 : 500))
                                  : 240;
            const int slice_y = has_runway ? (d_busy ? 50 : 65) : 45;
            const int every_n = has_runway ? 3 : 6;
            if (fg_yield_used_ms < max_y && ++ltx_slices_since_yield >= every_n) {
              ltx_slices_since_yield = 0;
              const auto ty0 = std::chrono::steady_clock::now();
              lk.yield_to_fg_llm(slice_y, barge_epoch, epoch0);
              fg_yield_used_ms += static_cast<int>(
                  std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - ty0)
                      .count());
            }
          }
        }
      }
      if (chunk_valid && speech_emit_frames > 0 &&
          rgb_bytes.size() > static_cast<std::size_t>(speech_emit_frames) * kRgbFrameBytes) {
        rgb_bytes.resize(static_cast<std::size_t>(speech_emit_frames) * kRgbFrameBytes);
      }
      if (!rgb_bytes.empty()) {
        if (!holding_dream_loop && (video_arch == "ltx23" || video_arch == "ltx25")) {
          snapshot_dream_hold_locked(rgb_bytes.data(), rgb_bytes.size());
        }
        std::lock_guard<std::mutex> slk(slice_mu);
        record_sent_rgb_locked(rgb_bytes.data(), rgb_bytes.size(), true);
        if (chunk_valid) {
          const std::size_t emitted_f = rgb_bytes.size() / kRgbFrameBytes;
          if (emitted_f > 0 && emitted_f < static_cast<std::size_t>(video_chunk_frames)) {
            const std::size_t exp_pcm = (emitted_f * kPcm44Rate) / 25u;
            if (pcm_i16.size() > exp_pcm) pcm_i16.resize(exp_pcm);
          }
        }
      }
      if (auto_return_fh_chunks_left > 0 && !holding_dream_loop &&
          (video_arch == "ltx23" || video_arch == "ltx25")) {
        if (--auto_return_fh_chunks_left == 0) {
          auto_return_fh_pending = true;
        }
      }
      refresh_telemetry_locked();
      if (clip_out.empty()) clip_out = active_clip;
      mood_out = mood;
    }

    const std::uint32_t flags = chunk_valid ? 1u : 0u;
    const std::uint32_t rgb_len = static_cast<std::uint32_t>(rgb_bytes.size());
    const std::uint32_t pcm_len = static_cast<std::uint32_t>(pcm_i16.size() * sizeof(std::int16_t));
    sal1_out.resize(16 + rgb_len + pcm_len);
    std::memcpy(sal1_out.data() + 0, "SAL1", 4);
    std::memcpy(sal1_out.data() + 4, &flags, 4);
    std::memcpy(sal1_out.data() + 8, &rgb_len, 4);
    std::memcpy(sal1_out.data() + 12, &pcm_len, 4);
    if (rgb_len > 0) std::memcpy(sal1_out.data() + 16, rgb_bytes.data(), rgb_len);
    if (pcm_len > 0) std::memcpy(sal1_out.data() + 16 + rgb_len, pcm_i16.data(), pcm_len);
    return true;
  }

  /// Apply mood/gesture from a direct payload or SparkScore `answers` object (caller holds GPU lock).
  void apply_direction_locked(std::string_view payload, std::string& out_mood,
                              std::string& out_gesture) {
    std::string m, g, src;
    bool sticky_lock = mood_locked;
    bool from_speak = false;
    (void)json::get_bool(payload, "sticky_lock", sticky_lock);
    (void)json::get_bool(payload, "from_speak", from_speak);
    (void)json::get_string(payload, "source", src);
    if (src == "say-stream" || src == "say") from_speak = true;
    if (!json::get_string(payload, "mood", m)) {
      std::string_view mood_obj;
      if (json::get_object(payload, "mood", mood_obj)) {
        (void)json::get_string(mood_obj, "name", m);
        (void)json::get_bool(mood_obj, "sticky", sticky_lock);
      }
    }
    if (!json::get_string(payload, "gesture", g)) {
      std::string_view gest_obj;
      if (json::get_object(payload, "gesture", gest_obj)) {
        (void)json::get_string(gest_obj, "name", g);
      }
    }

    std::string_view ans_obj;
    if (json::get_object(payload, "answers", ans_obj)) {
      std::string_view m_ans, g_ans, a_ans, t_ans;
      if (m.empty() && json::get_object(ans_obj, "mood", m_ans)) {
        (void)json::get_string(m_ans, "choice", m);
      }
      if (g.empty() && json::get_object(ans_obj, "gesture", g_ans)) {
        (void)json::get_string(g_ans, "choice", g);
      }
      double p_amused = 0.0, p_trouble = 0.0;
      if (m.empty() && json::get_object(ans_obj, "amused", a_ans) &&
          json::get_number(a_ans, "noul", p_amused) && p_amused >= 0.65) {
        m = "laugh";
      } else if (m.empty() && json::get_object(ans_obj, "trouble", t_ans) &&
                 json::get_number(t_ans, "noul", p_trouble) && p_trouble >= 0.65) {
        m = "uneasy";
      }
    }
    if (g == "none") g.clear();
    // How lively the moment is, 0 to 1: the avatar at rest plays accents sooner or later for it.
    double new_energy = energy;
    const bool has_energy =
        json::get_number(payload, "energy", new_energy) && std::isfinite(new_energy);
    if (has_energy) energy = std::clamp(new_energy, 0.0, 1.0);

    mood_locked = sticky_lock;
    if (!m.empty()) mood = m;
    if (fh_id != kInvalidModelId && (!m.empty() || !g.empty() || has_energy)) {
      std::ostringstream a;
      a << "{\"energy\":" << energy;
      if (!m.empty()) a << ",\"mood\":\"" << json::escape(m) << "\"";
      if (!g.empty()) a << ",\"gesture\":\"" << json::escape(g) << "\"";
      if (from_speak) a << ",\"from_speak\":true";
      a << "}";
      std::string fh_resp;
      if (host->command(fh_id, "direct", a.str(), &fh_resp)) {
        std::string canon;
        if (json::get_string(fh_resp, "mood", canon) && !canon.empty()) mood = canon;
        std::string resolved_g;
        if (g.empty() && json::get_string(fh_resp, "gesture", resolved_g) && !resolved_g.empty()) {
          g = resolved_g;
        }
      }
    }
    out_mood = mood;
    out_gesture = g;
  }

  /// Run Parakeet STT on raw WAV or 16 kHz s16le bytes (handles BG GPU lock internally).
  bool transcribe_audio_bytes(const std::byte* data, std::size_t size, std::string& json_out,
                              std::string* err_out) {
    if (stt_id == kInvalidModelId) {
      if (err_out) *err_out = "Parakeet STT Sparkle not loaded";
      return false;
    }
    std::vector<float> pcm;
    std::uint32_t sr = 16000;
    if (size >= 44 && std::memcmp(data, "RIFF", 4) == 0) {
      if (!decode_wav_mono_f32(data, size, pcm, &sr, err_out)) return false;
    } else if (size >= 2) {
      const std::size_t n = size / sizeof(std::int16_t);
      const auto* s16 = reinterpret_cast<const std::int16_t*>(data);
      pcm.resize(n);
      for (std::size_t i = 0; i < n; ++i) pcm[i] = static_cast<float>(s16[i]) / 32768.0f;
    } else {
      if (err_out) *err_out = "Empty audio payload";
      return false;
    }
    if (sr != 16000) pcm = resample_linear(pcm.data(), pcm.size(), sr, 16000);

    // Parakeet STT is a ~13-30 ms real-time voice-onset op: use RtGpuGuard so it preempts
    // background LLM/Scorer/Embedding work cleanly instead of stalling 500-700 ms!
    RtGpuGuard lk(gpu_lock);
    BusTensor bt{};
    bt.topic = "stt/pcm_16k";
    bt.dtype = DType::F32;
    bt.rank = 1;
    bt.shape = {pcm.size(), 0, 0, 0};
    bt.ptr = pcm.data();
    bt.byte_size = pcm.size() * sizeof(float);
    bt.on_device = false;
    host->bus().publish(std::move(bt));
    return host->command(stt_id, "transcribe", "{\"topic\":\"stt/pcm_16k\"}", &json_out, nullptr,
                         err_out);
  }
};

void yield_gpu_for_rt(void* user) noexcept {
  auto* st = static_cast<LiveEngineState*>(user);
  if (!st || !st->host) return;
  if (st->gpu_lock.yield_bg_if_rt_waiting([&]() noexcept { (void)st->host->cuda().sync(); })) {
    st->rt_yields.fetch_add(1, std::memory_order_relaxed);
  }
}

void begin_gpu_io(void* user) noexcept {
  auto* st = static_cast<LiveEngineState*>(user);
  if (!st || !st->host) return;
  (void)st->gpu_lock.suspend_bg_media_for_io([&]() noexcept { (void)st->host->cuda().sync(); });
}

void end_gpu_io(void* user) noexcept {
  auto* st = static_cast<LiveEngineState*>(user);
  if (!st) return;
  st->gpu_lock.resume_bg_media_after_io();
}

void handle_client(int fd, LiveEngineState* st) {
  struct ClientGuard {
    LiveEngineState* s;
    ~ClientGuard() {
      std::lock_guard<std::mutex> lk(s->join_mu);
      --s->active_clients;
      s->join_cv.notify_all();
    }
  } guard{st};

  int one = 1;
  ::setsockopt(fd, IPPROTO_TCP, TCP_NODELAY, &one, sizeof(one));
  timeval rtv{30, 0};
  ::setsockopt(fd, SOL_SOCKET, SO_RCVTIMEO, &rtv, sizeof(rtv));

  HttpRequest req;
  if (!read_http_request(fd, req)) {
    ::close(fd);
    return;
  }

  const std::string_view body_sv(reinterpret_cast<const char*>(req.body.data()), req.body.size());

  if (req.method == "OPTIONS") {
    send_http(fd, 204, "No Content", "text/plain", nullptr, 0,
              {{"Access-Control-Allow-Methods", "GET, POST, OPTIONS"},
               {"Access-Control-Allow-Headers", "Content-Type"}});
    ::close(fd);
    return;
  }

  if (req.method == "GET" && (req.path == "/health" || req.path == "/v1/live/state")) {
    std::string h;
    {
      std::lock_guard<std::mutex> tlk(st->tel_mu);
      h = st->cached_health_json;
    }
    send_json(fd, 200, h);
    ::close(fd);
    return;
  }

  if (req.method == "GET" && req.path == "/v1/live/entities") {
    std::ostringstream oss;
    {
      std::lock_guard<std::mutex> tlk(st->tel_mu);
      oss << "{\"ok\":true,\"entity\":\"" << json::escape(st->entity)
          << "\",\"entities\":" << st->avail_entities_json
          << ",\"moods\":" << st->avail_moods_json
          << ",\"gestures\":" << st->gestures_json << "}";
    }
    send_json(fd, 200, oss.str());
    ::close(fd);
    return;
  }

  if (req.method == "GET" && req.path == "/v1/live/presets") {
    send_json(fd, 200, st->presets_json());
    ::close(fd);
    return;
  }

  if (req.method == "GET" && req.path == "/v1/models") {
    std::ostringstream oss;
    oss << "{\"object\":\"list\",\"data\":[";
    bool first = true;
    auto add_model = [&](const char* mid, const char* owned_by) {
      if (!first) oss << ",";
      first = false;
      oss << "{\"id\":\"" << mid << "\",\"object\":\"model\",\"owned_by\":\"" << owned_by << "\"}";
    };
    if (st->llm_id != kInvalidModelId) {
      if (st->llm_arch == "sparkqwen") {
        add_model("qwen4-35b-a3b", "enntity-glitter");
        add_model("sparkqwen", "enntity-glitter");
        add_model("qwen4-35b-a3b-atlas", "enntity-glitter");
      } else if (st->llm_arch == "inkling") {
        add_model("inkling-2-mini", "enntity-glitter");
        add_model("sparkinkling", "enntity-glitter");
      } else {
        if (!st->llm_model.empty()) add_model(st->llm_model.c_str(), "enntity-glitter");
        if (!st->llm_arch.empty() && st->llm_arch != st->llm_model) {
          add_model(st->llm_arch.c_str(), "enntity-glitter");
        }
      }
      add_model("enntity-presence", "enntity-glitter");
      add_model("chat-capable", "enntity-glitter");
    }
    if (st->embed_id != kInvalidModelId) {
      add_model("qwen3-embedding-4b", "enntity-glitter");
      add_model("embedding", "enntity-glitter");
    }
    if (st->scorer_id != kInvalidModelId) {
      add_model("sparkscore-d3", "enntity-glitter");
      add_model("sparkscore-latest", "enntity-glitter");
      add_model("jev-latest", "enntity-glitter");
    }
    if (st->stt_id != kInvalidModelId) {
      add_model("parakeet-0.6b", "enntity-glitter");
      add_model("stt", "enntity-glitter");
    }
    if (st->drama_id != kInvalidModelId) {
      add_model("drama3", "enntity-glitter");
      add_model("tts", "enntity-glitter");
    }
    if (st->fh_id != kInvalidModelId) {
      add_model(st->video_arch.empty() ? "flashhead" : st->video_arch.c_str(), "enntity-glitter");
      add_model("video-presence", "enntity-glitter");
    }
    if (st->has_image_gen_capability()) {
      add_model("glitter-image", "enntity-glitter");
      add_model("qwen-image-2.1-turbo", "enntity-glitter");
    }
    if (st->video_gen_id != kInvalidModelId) add_model("glitter-video", "enntity-glitter");
    oss << "]}";
    send_json(fd, 200, oss.str());
    ::close(fd);
    return;
  }

  if (req.method == "GET" && req.path == "/v1/sparkles") {
    std::ostringstream oss;
    oss << "{\"ok\":true,\"weight_arena_used_gib\":"
        << (static_cast<double>(st->host->weights().used_bytes()) / (1024.0 * 1024.0 * 1024.0))
        << ",\"weight_arena_cap_gib\":"
        << (static_cast<double>(st->host->weights().capacity_bytes()) / (1024.0 * 1024.0 * 1024.0))
        << ",\"display_carveout_mib\":"
        << (static_cast<double>(st->host->display_carveout_bytes()) / (1024.0 * 1024.0))
        << ",\"loaded\":[";
    const auto slots = st->host->loaded_slots();
    for (std::size_t i = 0; i < slots.size(); ++i) {
      if (i > 0) oss << ",";
      oss << "{\"id\":" << slots[i].id << ",\"name\":\"" << json::escape(slots[i].name)
          << "\",\"arch\":\"" << json::escape(slots[i].arch)
          << "\",\"weight_gib\":"
          << (static_cast<double>(slots[i].weight_bytes) / (1024.0 * 1024.0 * 1024.0)) << "}";
    }
    oss << "],\"dormant\":[";
    const auto dormant = st->host->dormant_slots();
    for (std::size_t i = 0; i < dormant.size(); ++i) {
      if (i > 0) oss << ",";
      oss << "{\"arch\":\"" << json::escape(dormant[i].arch) << "\",\"name\":\""
          << json::escape(dormant[i].name) << "\",\"active_id\":" << dormant[i].active_id
          << ",\"swaps\":" << dormant[i].swap_in_count << "}";
    }
    oss << "],\"available\":[";
    const auto disc = st->host->discover();
    for (std::size_t i = 0; i < disc.size(); ++i) {
      if (i > 0) oss << ",";
      oss << "{\"arch\":\"" << json::escape(disc[i].arch) << "\",\"aliases\":\""
          << json::escape(disc[i].aliases) << "\",\"version\":\"" << json::escape(disc[i].version)
          << "\"}";
    }
    oss << "]}";
    send_json(fd, 200, oss.str());
    ::close(fd);
    return;
  }

  if (req.method == "POST" && req.path == "/v1/sparkles/load") {
    std::string pack_path;
    if (!json::get_string(body_sv, "pack_path", pack_path) || pack_path.empty()) {
      (void)json::get_string(body_sv, "path", pack_path);
    }
    if (pack_path.empty()) {
      send_json(fd, 400, "{\"ok\":false,\"error\":\"missing pack_path\"}");
      ::close(fd);
      return;
    }
    SparklePack pack;
    std::string err;
    if (!SparklePack::load(pack_path, pack, &err)) {
      send_json(fd, 400, "{\"ok\":false,\"error\":\"" + json::escape(err) + "\"}");
      ::close(fd);
      return;
    }
    ModelId loaded_id = kInvalidModelId;
    bool ok = false;
    {
      ExclusiveGpuGuard lk(st->gpu_lock);
      ok = st->host->load_sparkle(pack, &loaded_id, &err);
      if (ok) {
        st->rebind_slots_locked();
        st->refresh_telemetry_locked();
      }
    }
    if (!ok) {
      send_json(fd, 500, "{\"ok\":false,\"error\":\"" + json::escape(err) + "\"}");
    } else {
      send_json(fd, 200,
                "{\"ok\":true,\"id\":" + std::to_string(loaded_id) + ",\"name\":\"" +
                    json::escape(pack.name) + "\",\"arch\":\"" + json::escape(pack.arch) + "\"}");
    }
    ::close(fd);
    return;
  }

  if (req.method == "POST" && req.path == "/v1/sparkles/unload") {
    int id_int = 0;
    std::string target_name, target_arch;
    (void)json::get_int(body_sv, "id", id_int);
    (void)json::get_string(body_sv, "name", target_name);
    (void)json::get_string(body_sv, "arch", target_arch);
    bool ok = false;
    ModelId target_id = static_cast<ModelId>(id_int > 0 ? id_int : 0);
    {
      ExclusiveGpuGuard lk(st->gpu_lock);
      if (target_id == kInvalidModelId && !target_name.empty()) {
        target_id = st->host->find_by_name(target_name);
      }
      if (target_id == kInvalidModelId && !target_arch.empty()) {
        target_id = st->host->find_by_arch(target_arch);
      }
      if (target_id != kInvalidModelId) {
        ok = st->host->unload_sparkle(target_id);
        st->rebind_slots_locked();
        st->refresh_telemetry_locked();
      }
    }
    if (!ok) {
      send_json(fd, 404, "{\"ok\":false,\"error\":\"sparkle not found or unload failed\"}");
    } else {
      send_json(fd, 200, "{\"ok\":true,\"unloaded_id\":" + std::to_string(target_id) + "}");
    }
    ::close(fd);
    return;
  }

  // Portrait -> studio anchor latent for a new avatar's bank. Body: raw 512x512 RGB. Whoever is on
  // the live stage stays there; the caller writes the bank and then calls register_entity.
  if (req.method == "POST" && req.path == "/v1/live/encode_anchor") {
    if (st->flashhead_id == kInvalidModelId) {
      send_json(fd, 503, "{\"ok\":false,\"error\":\"FlashHead Sparkle not loaded\"}");
      ::close(fd);
      return;
    }
    if (req.body.size() != kRgbFrameBytes) {
      send_json(fd, 400, "{\"ok\":false,\"error\":\"body must be raw 512x512 RGB (786432 bytes)\"}");
      ::close(fd);
      return;
    }
    std::string out_j, err;
    std::vector<std::byte> latent;
    bool ok = false;
    {
      RtGpuGuard lk(st->gpu_lock);
      const auto* body = reinterpret_cast<const std::uint8_t*>(req.body.data());
      st->anchor_rgb_buf.assign(body, body + kRgbFrameBytes);
      BusTensor bt{};
      bt.topic = "studio/anchor_rgb";
      bt.dtype = DType::FP8_E4M3;  // 1 byte/element raw RGB buffer
      bt.rank = 3;
      bt.shape = {512, 512, 3};
      bt.ptr = st->anchor_rgb_buf.data();
      bt.byte_size = st->anchor_rgb_buf.size();
      bt.on_device = false;
      st->host->bus().publish(std::move(bt));
      ok = st->host->command(st->flashhead_id, "encode_anchor", "{\"topic\":\"studio/anchor_rgb\"}",
                             &out_j, &latent, &err);
    }
    if (!ok || out_j.size() < 2 || out_j.back() != '}') {
      send_json(fd, 400, "{\"ok\":false,\"error\":\"" + json::escape(err) + "\"}");
    } else {
      out_j.pop_back();
      send_json(fd, 200, out_j + ",\"latent_b64\":\"" +
                             base64_encode_bytes(latent.data(), latent.size()) + "\"}");
    }
    ::close(fd);
    return;
  }

  if (req.method == "POST" && req.path == "/v1/live/register_entity") {
    std::string ent, bank_path, man_path, voice_ref_path, portrait_path, mood_opt;
    std::string_view voice_regs_obj;
    bool switch_to = false;
    (void)json::get_string(body_sv, "entity", ent);
    if (!json::get_string(body_sv, "bank_path", bank_path) || bank_path.empty()) {
      (void)json::get_string(body_sv, "bank", bank_path);
    }
    if (!json::get_string(body_sv, "manifest_path", man_path) || man_path.empty()) {
      (void)json::get_string(body_sv, "manifest", man_path);
    }
    if (!json::get_string(body_sv, "voice_ref_path", voice_ref_path) || voice_ref_path.empty()) {
      (void)json::get_string(body_sv, "voice_ref", voice_ref_path);
    }
    if (!json::get_string(body_sv, "portrait_path", portrait_path) || portrait_path.empty()) {
      (void)json::get_string(body_sv, "portrait", portrait_path);
    }
    (void)json::get_object(body_sv, "voice_registers", voice_regs_obj);
    (void)json::get_string(body_sv, "mood", mood_opt);
    if (!json::get_bool(body_sv, "switch_to", switch_to)) {
      (void)json::get_bool(body_sv, "activate", switch_to);
    }
    if (ent.empty() ||
        (bank_path.empty() && voice_ref_path.empty() && voice_regs_obj.empty() &&
         portrait_path.empty())) {
      send_json(fd, 400,
                "{\"ok\":false,\"error\":\"requires entity and bank_path/manifest_path, voice_ref_path, voice_registers, or portrait_path\"}");
      ::close(fd);
      return;
    }
    std::string fh_out = "{}", dr_out = "{}", err;
    bool ok = true;
    {
      RtGpuGuard lk(st->gpu_lock);
      if (((!bank_path.empty() && !man_path.empty()) || !portrait_path.empty()) &&
          st->fh_id != kInvalidModelId) {
        std::string fargs = "{\"entity\":\"" + json::escape(ent) + "\"";
        if (!bank_path.empty()) fargs += ",\"bank_path\":\"" + json::escape(bank_path) + "\"";
        if (!man_path.empty()) fargs += ",\"manifest_path\":\"" + json::escape(man_path) + "\"";
        if (!portrait_path.empty()) {
          fargs += ",\"portrait_path\":\"" + json::escape(portrait_path) + "\"";
        }
        fargs += "}";
        if (!st->host->command(st->fh_id, "register_entity", fargs, &fh_out, nullptr, &err)) {
          ok = false;
        }
      }
      if (ok && (!voice_ref_path.empty() || !voice_regs_obj.empty()) &&
          st->drama_id != kInvalidModelId) {
        std::string dargs = "{\"entity\":\"" + json::escape(ent) + "\"";
        if (!voice_ref_path.empty()) {
          dargs += ",\"voice_ref_path\":\"" + json::escape(voice_ref_path) + "\"";
        }
        if (!voice_regs_obj.empty()) {
          dargs += ",\"voice_registers\":" + std::string(voice_regs_obj);
        }
        dargs += "}";
        if (!st->host->command(st->drama_id, "register_entity", dargs, &dr_out, nullptr, &err)) {
          ok = false;
        }
      }
      const bool auto_activate = switch_to || st->entity.empty() || st->entity == "default";
      if (ok && auto_activate) {
        st->entity = ent;
        if (!mood_opt.empty()) st->mood = mood_opt;
        if (st->drama_id != kInvalidModelId) {
          (void)st->host->command(st->drama_id, "switch_entity",
                                  "{\"entity\":\"" + json::escape(ent) + "\"}");
        }
        if (st->fh_id != kInvalidModelId) {
          (void)st->host->command(st->fh_id, "switch_entity",
                                  "{\"entity\":\"" + json::escape(ent) + "\",\"mood\":\"" +
                                      json::escape(st->mood) + "\"}");
          if (st->host->cuda().ready()) {
            std::string f_stat;
            bool graph_cap = false;
            if (st->host->command(st->fh_id, "status", "{}", &f_stat)) {
              (void)json::get_bool(f_stat, "graph_captured", graph_cap);
            }
            if (!graph_cap) {
              (void)st->host->command(st->fh_id, "warmup", "{}");
            }
          }
        }
      }
      if (ok) st->refresh_telemetry_locked();
    }
    if (!ok) {
      send_json(fd, 400, "{\"ok\":false,\"error\":\"" + json::escape(err) + "\"}");
    } else {
      send_json(fd, 200,
                "{\"ok\":true,\"entity\":\"" + json::escape(ent) + "\",\"flashhead\":" + fh_out +
                    ",\"drama3\":" + dr_out + "}");
    }
    ::close(fd);
    return;
  }

  if (req.method == "POST" && req.path == "/v1/embeddings") {
    if (st->embed_id == kInvalidModelId) {
      send_json(fd, 503, "{\"ok\":false,\"error\":\"Embedding Sparkle not loaded\"}");
      ::close(fd);
      return;
    }
    const bool is_fg = is_foreground_llm_request(req, body_sv);
    std::string out_j, err;
    bool ok = false;
    if (is_fg) {
      FgLlmGpuGuard lk(st->gpu_lock);
      ok = st->host->command(st->embed_id, "embed", body_sv, &out_j, nullptr, &err);
    } else {
      // Never ambush 92%-duty live speech with a non-preemptible background embedding pass!
      const auto spk_deadline = std::chrono::steady_clock::now() + std::chrono::milliseconds(1500);
      while (st->speech_active_atomic.load(std::memory_order_acquire)) {
        if (is_client_disconnected(fd) || std::chrono::steady_clock::now() >= spk_deadline) {
          st->bg_llm_preempts.fetch_add(1, std::memory_order_relaxed);
          send_interactive_priority_503(fd);
          ::close(fd);
          return;
        }
        std::this_thread::sleep_for(std::chrono::milliseconds(25));
      }
      const std::uint64_t my_epoch = st->gpu_lock.bg_epoch();
      if (!st->gpu_lock.try_lock_bg_cancellable(my_epoch, [fd]() noexcept {
            return is_client_disconnected(fd);
          })) {
        st->bg_llm_preempts.fetch_add(1, std::memory_order_relaxed);
        send_interactive_priority_503(fd);
        ::close(fd);
        return;
      }
      struct UnlockBg {
        PriorityGpuLock& l;
        ~UnlockBg() { l.unlock_bg(); }
      } ulk{st->gpu_lock};
      ok = st->host->command(st->embed_id, "embed", body_sv, &out_j, nullptr, &err);
    }
    if (!ok) {
      send_json(fd, 400, "{\"ok\":false,\"error\":\"" + json::escape(err) + "\"}");
    } else {
      send_json(fd, 200, out_j);
    }
    ::close(fd);
    return;
  }

  if (req.method == "POST" && req.path == "/v1/images/generations") {
    if (!st->has_image_gen_capability()) {
      send_json(fd, 503, "{\"ok\":false,\"error\":\"Image Sparkle (qwen_image/flux2) not loaded or dormant\"}");
      ::close(fd);
      return;
    }
    std::string out_j, err;
    const bool ok = st->run_image_sparkle_command("generate", body_sv, &out_j, &err);
    if (!ok) {
      send_json(fd, 400, "{\"ok\":false,\"error\":\"" + json::escape(err) + "\"}");
    } else {
      send_json(fd, 200, out_j);
    }
    ::close(fd);
    return;
  }

  if (req.method == "POST" && req.path == "/v1/images/edits") {
    if (!st->has_image_gen_capability()) {
      send_json(fd, 503, "{\"ok\":false,\"error\":\"Image Sparkle (qwen_image/flux2) not loaded or dormant\"}");
      ::close(fd);
      return;
    }
    std::string out_j, err;
    const bool ok = st->run_image_sparkle_command("edit", body_sv, &out_j, &err);
    if (!ok) {
      send_json(fd, 400, "{\"ok\":false,\"error\":\"" + json::escape(err) + "\"}");
    } else {
      send_json(fd, 200, out_j);
    }
    ::close(fd);
    return;
  }

  if (req.method == "POST" && req.path == "/v1/sparkles/prefetch") {
    std::string arch;
    (void)json::get_string(body_sv, "arch", arch);
    if (arch.empty()) arch = st->find_dormant_image_arch();
    const bool ok = !arch.empty() && st->host->prefetch_dormant(arch);
    send_json(fd, ok ? 200 : 404,
              "{\"ok\":" + std::string(ok ? "true" : "false") + ",\"arch\":\"" +
                  json::escape(arch) + "\"}");
    ::close(fd);
    return;
  }

  if (req.method == "POST" && req.path == "/v1/live/wake") {
    // Cleanly wake from any active or staging Dream back to FlashHead Presence (`studio`),
    // cancelling any stale in-flight async Dream and reclaiming ephemeral LTX-2.5 RAM.
    st->dream_req_seq.fetch_add(1, std::memory_order_acq_rel);
    st->dream_staging_count.fetch_add(1, std::memory_order_acq_rel);
    std::string detail, err;
    bool ok = false;
    {
      RtGpuGuard lk(st->gpu_lock);
      ok = st->return_to_flashhead_seamless_locked(/*use_tail9_glide=*/false, &detail, &err);
    }
    st->dream_staging_count.fetch_sub(1, std::memory_order_acq_rel);
    send_json(fd, ok ? 200 : 500,
              "{\"ok\":" + std::string(ok ? "true" : "false") +
                  ",\"mode\":\"presence\",\"scene\":\"studio\",\"active_video_engine\":\"" +
                  json::escape(st->video_arch) +
                  "\",\"chunk_frames\":" + std::to_string(st->video_chunk_frames) +
                  ",\"scene_gen\":" + std::to_string(st->scene_gen.load(std::memory_order_acquire)) +
                  (err.empty() ? "" : ",\"error\":\"" + json::escape(err) + "\"") + "}");
    ::close(fd);
    return;
  }

  if (req.method == "POST" && req.path == "/v1/live/perform") {
    // Unified real-time FH -> LTX-2.5 -> FH performance pipeline for unknown gestures, custom
    // idles, and live musing:
    //   1. If `gesture` is already in FlashHead's WanderBank or DynamicPack -> plays in <5 ms!
    //   2. Otherwise -> encodes free-text prompt via Gemma-4 (~1s), swaps in LTX-2.5 while
    //      FlashHead stays 25 fps, seeds from FlashHead's exact live `video/tail9_rgb`, streams
    //      live (with real-time lip-sync if speaking!), and seamlessly returns to FlashHead via
    //      `sync_motion_prefix(tail9)` + `request_settle` when `return_after_chunks` finishes!
    std::string gesture_id, prompt_text;
    int return_after_chunks = 1;  // 1 = 2.56s one-shot gesture, 0 = continuous live musing
    int wait_ready_ms = 0;
    bool async_mode = true;
    int seed = 42;
    (void)json::get_string(body_sv, "gesture", gesture_id);
    if (gesture_id.empty()) (void)json::get_string(body_sv, "name", gesture_id);
    if (gesture_id.empty()) (void)json::get_string(body_sv, "id", gesture_id);
    (void)json::get_string(body_sv, "prompt", prompt_text);
    (void)json::get_int(body_sv, "return_after_chunks", return_after_chunks);
    (void)json::get_int(body_sv, "wait_ready_ms", wait_ready_ms);
    (void)json::get_bool(body_sv, "async", async_mode);
    (void)json::get_int(body_sv, "seed", seed);
    if (return_after_chunks < 0) return_after_chunks = 0;

    const std::string cid = canon_motion_id(gesture_id);
    // 1. Instant FlashHead hit (<5 ms) if already installed in WanderBank or DynamicPack
    if (!cid.empty() && st->flashhead_id != kInvalidModelId) {
      std::string matched_id;
      {
        RtGpuGuard lk(st->gpu_lock);
        auto find_id = [&](const char* cmd_name) -> std::string {
          std::string j;
          if (!st->host->command(st->flashhead_id, cmd_name, "{}", &j)) return {};
          std::size_t pos = 0;
          while ((pos = j.find("\"id\":\"", pos)) != std::string::npos) {
            pos += 6;
            const std::size_t end = j.find('"', pos);
            if (end == std::string::npos) break;
            const std::string raw = j.substr(pos, end - pos);
            if (canon_motion_id(raw) == cid) return raw;
            pos = end + 1;
          }
          return {};
        };
        matched_id = find_id("list_dynamic_clips");
        if (matched_id.empty()) matched_id = find_id("list_bank_clips");
        if (!matched_id.empty() && st->fh_id == st->flashhead_id) {
          (void)st->host->command(st->flashhead_id, "direct",
                                  "{\"gesture\":\"" + json::escape(matched_id) + "\"}");
        }
      }
      if (!matched_id.empty()) {
        send_json(fd, 200,
                  "{\"ok\":true,\"mode\":\"presence\",\"already_exists\":true,\"ready_now\":true,"
                  "\"visible_now\":true,\"playing_now\":true,\"staging\":false,"
                  "\"enqueued\":true,\"id\":\"" +
                      json::escape(cid) + "\",\"gesture\":\"" + json::escape(matched_id) + "\"}");
        ::close(fd);
        return;
      }
    }

    if (prompt_text.empty()) {
      if (!gesture_id.empty()) {
        prompt_text = "Naturally perform a " + gesture_id +
                      " gesture while keeping relaxed eye contact and expressive natural motion.";
      } else {
        send_json(fd, 400, "{\"ok\":false,\"error\":\"perform requires 'prompt' or 'gesture'\"}");
        ::close(fd);
        return;
      }
    }
    if (!st->has_ltx_capability()) {
      send_json(fd, 503, "{\"ok\":false,\"error\":\"LTX-2.5 not available for live perform\"}");
      ::close(fd);
      return;
    }

    bool expected = false;
    if (!st->perform_in_flight.compare_exchange_strong(expected, true, std::memory_order_acq_rel)) {
      send_json(fd, 202,
                "{\"ok\":true,\"mode\":\"perform\",\"staging\":true,\"already_staging\":true,"
                "\"ready_now\":false,\"visible_now\":false,\"playing_now\":false,\"id\":\"" +
                    json::escape(cid.empty() ? "perform" : cid) + "\"}");
      ::close(fd);
      return;
    }

    st->note_media_activity_and_cancel_ple_promote();
    st->gpu_lock.interrupt_bg_llm();
    const std::uint64_t my_seq = st->dream_req_seq.fetch_add(1, std::memory_order_acq_rel) + 1;
    auto run_perform = [st, cid, gesture_id, prompt_text, return_after_chunks, seed,
                        my_seq]() -> std::pair<bool, std::string> {
      struct PerformGuard {
        std::atomic<bool>& flag;
        ~PerformGuard() { flag.store(false, std::memory_order_release); }
      } pg{st->perform_in_flight};

      const auto t0 = std::chrono::steady_clock::now();
      const bool use_seamless_flashhead_forge =
          (return_after_chunks == 1 && st->flashhead_id != kInvalidModelId &&
           st->fh_id == st->flashhead_id);
      if (use_seamless_flashhead_forge) {
        // Seamless studio one-shot gesture: forge a decoupled-return, home-bookended 5-step BF16
        // LTX-2.5 clip anchored to FlashHead's exact live studio frame (`get_live_anchor_rgb`)
        // under BgMediaGpuGuard while FlashHead continues talking & streaming live at 25 fps!
        // Registers directly into FlashHead's DynamicPack (cached forever for 0 ms replay!) and
        // enqueues onto FlashHead so `begin_base_idle_bridge` + 4-frame seam feather transitions
        // smoothly with ZERO ghost crossfade, ZERO mid-air hand teleport, and ZERO exit snap!
        std::string forge_prompt_key = prompt_text;
        std::string enc_key, enc_tj, enc_err;
        if (!prompt_text.empty() &&
            st->ensure_free_text_ltx_prompt_unlocked(prompt_text, gesture_id, enc_key, &enc_tj,
                                                     &enc_err) &&
            !enc_key.empty()) {
          forge_prompt_key = enc_key;
        }
        if (my_seq != st->dream_req_seq.load(std::memory_order_acquire) || g_stop_server.load()) {
          return {false, "cancelled"};
        }
        const std::string eff_gid = cid.empty() ? "perform" : cid;
        std::string forge_j, ferr;
        bool forged_ok = false;
        {
          BgMediaGpuGuard bg_lk(st->gpu_lock);
          forged_ok = st->run_forge_gesture_locked(
              eff_gid, forge_prompt_key, "std_return_home", /*img_path=*/"", "gesture", st->mood,
              /*one_shot=*/true, /*ltx_frames=*/96, /*gesture_frames=*/57,
              /*decoupled_return=*/true, /*bookend_home=*/true, /*bookend_frame=*/-1,
              /*tail_blend_frames=*/6, /*bookend_settle=*/false,
              /*seed_val=*/(seed > 0 ? static_cast<double>(seed) : 42.0), /*enqueue_after=*/true,
              /*save_dir=*/"", /*export_mp4_path=*/"", /*return_b64_mp4=*/false, &forge_j, &ferr);
        }
        if (!forged_ok) return {false, ferr.empty() ? "live gesture forge failed" : ferr};
        const double ms =
            std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
        std::printf("[glitter-perform] seamless FH-bookended gesture '%s' forged & enqueued in %.0f ms: %s\n",
                    eff_gid.c_str(), ms, forge_j.c_str());
        std::fflush(stdout);
        std::ostringstream out;
        out << "{\"ok\":true,\"mode\":\"perform\",\"seamless_flashhead\":true,\"ready_now\":true,"
            << "\"visible_now\":true,\"playing_now\":true,\"staging\":false,"
            << "\"gesture\":\"" << json::escape(eff_gid) << "\",\"active_video_engine\":\""
            << json::escape(st->video_arch) << "\",\"elapsed_ms\":" << ms;
        if (!forge_j.empty()) out << ",\"forge\":" << forge_j;
        out << "}";
        return {true, out.str()};
      }

      std::string ltx_prompt_text = prompt_text;
      {
        std::string lo = to_lower_str(ltx_prompt_text);
        if (lo.find("speaking") == std::string::npos && lo.find("talking") == std::string::npos &&
            lo.find("lip") == std::string::npos) {
          ltx_prompt_text =
              "The woman moves naturally with relaxed conversational presence and clear natural "
              "lip movement if speaking: " +
              ltx_prompt_text;
        }
      }
      std::string ltx_prompt_key = ltx_prompt_text;
      std::string enc_key, enc_tj, enc_err;
      if (st->ensure_free_text_ltx_prompt_unlocked(ltx_prompt_text, gesture_id, enc_key, &enc_tj,
                                                   &enc_err) &&
          !enc_key.empty()) {
        ltx_prompt_key = enc_key;
      }
      if (my_seq != st->dream_req_seq.load(std::memory_order_acquire) || g_stop_server.load()) {
        return {false, "cancelled"};
      }

      std::string err, seed_resp, prep_resp;
      if (!st->ensure_ltx_live_resident_bg_unlocked(&err, /*skip_ref_encode=*/true)) {
        return {false, err};
      }
      if (my_seq != st->dream_req_seq.load(std::memory_order_acquire) || g_stop_server.load()) {
        return {false, "cancelled"};
      }

      // Snapshot FlashHead's exact live last 9 frames onto `video/tail9_rgb` (~1 ms under RtGpuGuard!)
      int avail_f = 0;
      bool has_tail9 = false;
      {
        RtGpuGuard rlk(st->gpu_lock);
        has_tail9 = st->publish_tail9_to_bus_locked(&avail_f);
      }

      // Seed LTX-2.5 from FlashHead's live frames and pre-render Chunk 0 under BgMediaGpuGuard
      // while FlashHead continues streaming 25 fps with zero freeze!
      // For one-shot gestures (`return_after_chunks == 1`), skip Bank-1 warmup completely (saves ~2.4s!).
      bool staged_ok = false;
      const std::string perform_scene = cid.empty() ? "perform" : ("perform-" + cid);
      {
        BgMediaGpuGuard bg_lk(st->gpu_lock);
        if (st->ltx23_id != kInvalidModelId) {
          const std::string eff_prompt =
              st->resolve_ltx_prompt_locked(st->ltx23_id, ltx_prompt_key, gesture_id, false);
          if (has_tail9) {
            std::ostringstream sargs;
            sargs << "{\"topic\":\"video/tail9_rgb\",\"use_motion_carry\":true,\"scene\":\""
                  << json::escape(perform_scene) << "\"";
            if (!eff_prompt.empty()) sargs << ",\"prompt\":\"" << json::escape(eff_prompt) << "\"";
            if (seed > 0) sargs << ",\"seed\":" << seed;
            sargs << "}";
            staged_ok = st->host->command(st->ltx23_id, "seed_from_live_bus", sargs.str(),
                                          &seed_resp, nullptr, &err);
          } else {
            std::ostringstream sargs;
            sargs << "{\"scene\":\"" << json::escape(perform_scene) << "\",\"hard_cut\":true";
            if (!eff_prompt.empty()) sargs << ",\"prompt\":\"" << json::escape(eff_prompt) << "\"";
            if (seed > 0) sargs << ",\"seed\":" << seed;
            sargs << "}";
            staged_ok =
                st->host->command(st->ltx23_id, "set_scene", sargs.str(), &seed_resp, nullptr, &err);
          }
          if (staged_ok) {
            const bool need_bank1 = (return_after_chunks != 1);
            std::string pargs = std::string("{\"warm_bank1\":") + (need_bank1 ? "true" : "false") +
                                ",\"use_existing_carry\":" + (has_tail9 ? "true" : "false") +
                                ",\"world_steps\":4,\"world_max_ctx\":256}";
            std::string perr;
            if (!st->host->command(st->ltx23_id, "prepare_live_scene", pargs, &prep_resp, nullptr,
                                   &perr)) {
              std::fprintf(stderr, "[glitter-perform] prepare_live_scene warning: %s\n",
                           perr.c_str());
            }
          }
        }
      }
      if (!staged_ok || my_seq != st->dream_req_seq.load(std::memory_order_acquire) ||
          g_stop_server.load()) {
        return {false, err.empty() ? "cancelled" : err};
      }

      {
        RtGpuGuard lk(st->gpu_lock);
        if (st->ltx23_id != kInvalidModelId &&
            my_seq == st->dream_req_seq.load(std::memory_order_acquire)) {
          st->holding_dream_loop = false;
          st->dream_hold_frames.clear();
          st->dream_hold_num_frames = 0;
          st->active_scene = perform_scene;
          st->live_world_active = false;
          st->auto_return_fh_chunks_left = return_after_chunks;
          st->auto_return_fh_pending = false;
          st->discard_unsent_idle_slices();
          st->activate_video_engine_locked(st->ltx_arch);
          st->bump_scene_gen(/*transition_ms=*/200);
          st->refresh_telemetry_locked();
        }
      }
      const double ms =
          std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
      std::printf("[glitter-perform] live FH->LTX->FH '%s' activated in %.0f ms (ret_chunks=%d) prep=%s\n",
                  perform_scene.c_str(), ms, return_after_chunks, prep_resp.c_str());
      std::fflush(stdout);
      std::ostringstream out;
      out << "{\"ok\":true,\"mode\":\"perform\",\"ready_now\":true,\"visible_now\":true,"
          << "\"playing_now\":true,\"staging\":false,\"scene\":\""
          << json::escape(perform_scene) << "\",\"active_video_engine\":\""
          << json::escape(st->video_arch) << "\",\"chunk_frames\":" << st->video_chunk_frames
          << ",\"scene_gen\":" << st->scene_gen.load(std::memory_order_acquire)
          << ",\"return_after_chunks\":" << return_after_chunks << ",\"elapsed_ms\":" << ms;
      if (!prep_resp.empty()) out << ",\"live_prep\":" << prep_resp;
      out << "}";
      return {true, out.str()};
    };

    if (async_mode) {
      if (wait_ready_ms > 0) {
        struct PerformWaitState {
          std::mutex mu;
          std::condition_variable cv;
          bool done{false};
          bool ok{false};
          std::string body;
        };
        auto ws = std::make_shared<PerformWaitState>();
        std::thread([run_perform, ws]() {
          auto res_pair = run_perform();
          {
            std::lock_guard<std::mutex> lk(ws->mu);
            ws->ok = res_pair.first;
            ws->body = std::move(res_pair.second);
            ws->done = true;
          }
          ws->cv.notify_all();
        }).detach();
        const int wait_clamped = std::clamp(wait_ready_ms, 50, 25000);
        std::unique_lock<std::mutex> lk(ws->mu);
        if (ws->cv.wait_for(lk, std::chrono::milliseconds(wait_clamped),
                            [&]() { return ws->done || g_stop_server.load(); }) &&
            ws->done) {
          send_json(fd, ws->ok ? 200 : 500,
                    ws->ok ? ws->body
                           : ("{\"ok\":false,\"error\":\"" + json::escape(ws->body) + "\"}"));
          ::close(fd);
          return;
        }
      } else {
        std::thread([run_perform]() { (void)run_perform(); }).detach();
      }
      send_json(fd, 202,
                "{\"ok\":true,\"mode\":\"perform\",\"staging\":true,\"ready_now\":false,"
                "\"visible_now\":false,\"playing_now\":false,\"id\":\"" +
                    json::escape(cid.empty() ? "perform" : cid) + "\",\"return_after_chunks\":" +
                    std::to_string(return_after_chunks) + "}");
      ::close(fd);
      return;
    }

    auto [ok, body_out] = run_perform();
    send_json(fd, ok ? 200 : 500,
              ok ? body_out : ("{\"ok\":false,\"error\":\"" + json::escape(body_out) + "\"}"));
    ::close(fd);
    return;
  }

  if (req.method == "POST" &&
      (req.path == "/v1/live/dream" || req.path == "/v1/scenes/compile" ||
       req.path == "/v1/live/world")) {
    // Unified Dream & Scene compiler (`POST /v1/live/dream`, aliasing `/v1/scenes/compile` and
    // `/v1/live/world`):
    //   - "studio"/"default"/"reset" -> smoothly wakes back to FlashHead Presence (`studio`).
    //   - Pure Dream (`POST /v1/live/world` or `use_entity_ref=false` / `no_ref=true` / `world=true`):
    //     Skips Qwen-Image, encodes prompt via Gemma-4, streams continuous live T2V (Galaga, etc.).
    //   - Dream(self) (`use_entity_ref=true`):
    //     Compiles/caches waist-up environmental keyframe via Qwen-Image (or uses `handoff="live_frame"`
    //     for live `tail9` continuation), encodes conversational acting prompt via Gemma-4, and
    //     streams live LTX-2.5 with real-time lip-sync!
    //   - Supports `async: true` so brand-new Dreams return 202 immediately (<5 ms) while staging in
    //     the background (holding Dream A's 0%-GPU cached loop on Dream A -> Dream B transitions!),
    //     and already-resident cached revisits still switch synchronously in <0.5s!
    const bool is_world_route = (req.path == "/v1/live/world");
    std::string scene_id, ent = st->entity, img_path, img_b64, first_frame, prompt, ltx_prompt,
                engine_req, handoff = "keyframe";
    int res = 512;
    int seed = 42;
    int wait_ready_ms = 0;
    bool activate = true;
    bool force = false;
    bool hard_cut = false;
    bool async_mode = false;
    bool use_entity_ref = !is_world_route;
    bool no_ref_flag = is_world_route;
    bool world_flag = is_world_route;
    (void)json::get_string(body_sv, "scene", scene_id);
    if (scene_id.empty()) (void)json::get_string(body_sv, "scene_id", scene_id);
    if (scene_id.empty()) (void)json::get_string(body_sv, "name", scene_id);
    if (scene_id.empty()) scene_id = is_world_route ? "dream-world" : "dream";
    (void)json::get_string(body_sv, "entity", ent);
    (void)json::get_string(body_sv, "image_path", img_path);
    if (img_path.empty()) (void)json::get_string(body_sv, "ref", img_path);
    (void)json::get_string(body_sv, "image_b64", img_b64);
    if (img_b64.empty()) (void)json::get_string(body_sv, "first_frame_b64", img_b64);
    (void)json::get_string(body_sv, "first_frame", first_frame);
    if (!first_frame.empty()) {
      if (first_frame.rfind("data:", 0) == 0 || first_frame.size() > 512) {
        if (img_b64.empty()) img_b64 = first_frame;
      } else if (img_path.empty()) {
        img_path = first_frame;
      }
    }
    if (!img_path.empty() && (img_path.rfind("data:", 0) == 0 || img_path.size() > 512)) {
      if (img_b64.empty()) img_b64 = img_path;
      img_path.clear();
    }
    (void)json::get_string(body_sv, "prompt", prompt);
    (void)json::get_string(body_sv, "ltx_prompt", ltx_prompt);
    (void)json::get_string(body_sv, "engine", engine_req);
    (void)json::get_string(body_sv, "handoff", handoff);
    (void)json::get_int(body_sv, "resolution", res);
    (void)json::get_int(body_sv, "seed", seed);
    (void)json::get_int(body_sv, "wait_ready_ms", wait_ready_ms);
    (void)json::get_bool(body_sv, "activate", activate);
    (void)json::get_bool(body_sv, "force", force);
    (void)json::get_bool(body_sv, "hard_cut", hard_cut);
    (void)json::get_bool(body_sv, "async", async_mode);
    (void)json::get_bool(body_sv, "use_entity_ref", use_entity_ref);
    (void)json::get_bool(body_sv, "no_ref", no_ref_flag);
    (void)json::get_bool(body_sv, "world", world_flag);
    auto wait_speech_settled_for_scene = [&]() {
      if (hard_cut) return;
      for (int w = 0; w < 100 && !g_stop_server.load(); ++w) {
        if (!st->speech_active_atomic.load(std::memory_order_acquire) &&
            st->speak_pending.load(std::memory_order_acquire) == 0) {
          break;
        }
        std::this_thread::sleep_for(std::chrono::milliseconds(25));
      }
    };
    if ((scene_id == "studio" || scene_id == "default" || scene_id == "reset" ||
         scene_id == "presence") &&
        prompt.empty() && img_path.empty() && img_b64.empty()) {
      st->dream_req_seq.fetch_add(1, std::memory_order_acq_rel);
      std::string scene_resp, err;
      bool activated = false;
      if (activate) {
        const bool already_on_fh =
            (st->flashhead_id != kInvalidModelId && st->fh_id == st->flashhead_id);
        if (!already_on_fh) wait_speech_settled_for_scene();
        RtGpuGuard lk(st->gpu_lock);
        if (st->flashhead_id != kInvalidModelId && st->fh_id == st->flashhead_id) {
          st->holding_dream_loop = false;
          st->dream_hold_frames.clear();
          st->dream_hold_num_frames = 0;
          st->auto_return_fh_chunks_left = 0;
          st->auto_return_fh_pending = false;
          st->live_world_active = false;
          activated = st->host->command(st->flashhead_id, "restore_bank_anchor", "{}", &scene_resp,
                                        nullptr, &err);
          if (activated) {
            st->discard_unsent_idle_slices();
            st->active_scene = "studio";
            st->bump_scene_gen(/*transition_ms=*/320);
            st->refresh_telemetry_locked();
          }
        } else {
          activated = st->return_to_flashhead_seamless_locked(/*use_tail9_glide=*/false,
                                                              &scene_resp, &err);
        }
      }
      send_json(fd, activated ? 200 : 500,
                "{\"ok\":" + std::string(activated ? "true" : "false") +
                    ",\"mode\":\"presence\",\"scene\":\"studio\",\"ready_now\":" +
                    (activated ? "true" : "false") + ",\"visible_now\":" +
                    (activated ? "true" : "false") + ",\"staging\":false,\"activated\":" +
                    (activated ? "true" : "false") + ",\"active_video_engine\":\"" +
                    json::escape(st->video_arch) +
                    "\",\"chunk_frames\":" + std::to_string(st->video_chunk_frames) +
                    ",\"scene_gen\":" +
                    std::to_string(st->scene_gen.load(std::memory_order_acquire)) +
                    (err.empty() ? "" : ",\"error\":\"" + json::escape(err) + "\"") + "}");
      ::close(fd);
      return;
    }

    const bool has_custom_ref_img = !img_path.empty() || !img_b64.empty();
    const bool direct_first_frame =
        !img_b64.empty() || !first_frame.empty() ||
        (!img_path.empty() && (!use_entity_ref || no_ref_flag || world_flag));
    // Conversational Dream(self) scenes default to FlashHead `set_scene` (Qwen-Image environmental
    // portrait keyframe + FlashHead live talking: ~3-5s startup, 0% long-horizon drift, ~25% GPU
    // speaking / 0% idle -> zero speech underruns and full Bank-0 LLM headroom). Pure-T2V worlds,
    // external-photo I2V, `handoff="live_frame"`, and explicit `engine="ltx25"` use LTX-2.5.
    const bool wants_self_portrait_scene =
        use_entity_ref && !no_ref_flag && !world_flag && !direct_first_frame &&
        handoff != "live_frame";
    const bool use_ltx_live =
        st->has_ltx_capability() && (engine_req != "flashhead") &&
        (!wants_self_portrait_scene || engine_req == "ltx25" || engine_req == "ltx23" ||
         st->flashhead_id == kInvalidModelId);
    const bool want_live_world =
        use_ltx_live && (!use_entity_ref || no_ref_flag || world_flag) && !has_custom_ref_img &&
        handoff != "live_frame";
    const bool is_non_face_live =
        use_ltx_live && (want_live_world || (has_custom_ref_img && (!use_entity_ref || no_ref_flag || world_flag)));
    st->note_media_activity_and_cancel_ple_promote();
    st->gpu_lock.interrupt_bg_llm();
    const std::uint64_t my_dream_seq =
        st->dream_req_seq.fetch_add(1, std::memory_order_acq_rel) + 1;

    // Pre-check whether this is an already-resident instant cache hit (<0.5s) vs. background staging
    const std::string cache_key = ent + ":" + scene_id;
    const std::string base_dir =
        st->scene_cache_dir.empty() ? "/tmp/glitter_scene_cache" : st->scene_cache_dir;
    std::error_code ec;
    std::filesystem::create_directories(base_dir, ec);
    const std::string out_path = base_dir + "/" + ent + "_" + scene_id + ".png";
    const std::string prompt_hash =
        prompt.empty()
            ? std::string{}
            : LiveEngineState::fnv1a_hex16(std::string(use_ltx_live ? "ltx13:" : "fh14:") + prompt);
    bool pre_cache_hit = false;
    bool ltx_already_live = false;
    {
      std::string cp;
      {
        std::lock_guard<std::mutex> slk(st->scene_mu);
        auto it = st->compiled_scenes.find(cache_key);
        if (it != st->compiled_scenes.end() && std::filesystem::exists(it->second)) cp = it->second;
      }
      if (cp.empty() && std::filesystem::exists(out_path)) cp = out_path;
      if (!force && !cp.empty() && !want_live_world && !direct_first_frame &&
          handoff != "live_frame") {
        std::string sh;
        std::ifstream hifs(cp + ".prompt");
        if (hifs) std::getline(hifs, sh);
        if (prompt.empty() || (!sh.empty() && sh == prompt_hash)) pre_cache_hit = true;
      }
      ltx_already_live = (st->ltx23_id != kInvalidModelId && st->fh_id == st->ltx23_id);
    }

    // Core Dream/Scene staging + activation routine (used for both sync 200 and async 202 paths!)
    auto execute_dream = [st, scene_id, ent, img_path_in = img_path, img_b64_in = std::move(img_b64),
                          prompt, ltx_prompt, engine_req, handoff, res, seed, activate, force,
                          hard_cut, use_entity_ref, use_ltx_live, want_live_world,
                          direct_first_frame, is_non_face_live, cache_key, base_dir, out_path,
                          prompt_hash, my_dream_seq](bool is_async) -> std::pair<int, std::string> {
      struct DreamStagingGuard {
        LiveEngineState* state;
        std::uint64_t seq;
        std::string temp_file;
        bool entered_hold{false};
        bool activated{false};
        DreamStagingGuard(LiveEngineState* s, std::uint64_t q) : state(s), seq(q) {
          state->dream_staging_count.fetch_add(1, std::memory_order_acq_rel);
        }
        ~DreamStagingGuard() {
          state->dream_staging_count.fetch_sub(1, std::memory_order_acq_rel);
          if (entered_hold && !activated &&
              seq == state->dream_req_seq.load(std::memory_order_acquire)) {
            RtGpuGuard lk(state->gpu_lock);
            if (state->holding_dream_loop) {
              (void)state->return_to_flashhead_seamless_locked(false);
            }
          }
          if (!temp_file.empty()) {
            std::error_code rm_ec;
            std::filesystem::remove(temp_file, rm_ec);
          }
        }
      };
      DreamStagingGuard staging_guard(st, my_dream_seq);

      const auto dream_t0 = std::chrono::steady_clock::now();
      double hold_wait_ms = 0.0, enc_wall_ms = 0.0, set_scene_ms = 0.0, prep_wall_ms = 0.0;
      // On Dream A -> Dream B (or Overlay -> Dream B while LTX-2.5 is active), enter 0%-GPU
      // dream-hold on Dream A's latest frame IMMEDIATELY before Qwen-Image / Gemma-4 encoding!
      // Otherwise Dream A keeps burning 100% GPU during Gemma-4 NVMe reads and adds 5-7s of
      // contention stalls. Held frames + live Drama 3 speech keep streaming at 25 fps!
      if (activate && handoff != "live_frame") {
        const auto th0 = std::chrono::steady_clock::now();
        RtGpuGuard chk_lk(st->gpu_lock);
        if (st->fh_id == st->ltx23_id && st->ltx23_id != kInvalidModelId) {
          if (st->holding_dream_loop) {
            staging_guard.entered_hold = true;
          } else {
            std::string cj;
            (void)st->host->command(st->ltx23_id, "cancel_idle", "{\"force\":true}", &cj);
            if (st->last_dream_chunk_rgb.size() >= LiveEngineState::kRgbFrameBytes) {
              const std::size_t last_off =
                  st->last_dream_chunk_rgb.size() - LiveEngineState::kRgbFrameBytes;
              st->dream_hold_frames.assign(
                  st->last_dream_chunk_rgb.begin() + static_cast<std::ptrdiff_t>(last_off),
                  st->last_dream_chunk_rgb.end());
              st->dream_hold_num_frames = 1;
              st->dream_hold_cursor = 0;
              st->dream_hold_dir = 0;
              st->holding_dream_loop = true;
              st->discard_unsent_idle_slices();
              staging_guard.entered_hold = true;
            }
          }
        }
        hold_wait_ms =
            std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - th0).count();
      }
      std::string img_path = img_path_in;
      if (!img_b64_in.empty()) {
        std::vector<std::uint8_t> raw_bytes;
        if (!base64_decode_bytes(img_b64_in, raw_bytes)) {
          return {400, "{\"ok\":false,\"error\":\"invalid image_b64 payload\"}"};
        }
        const std::string tmp_ref = "/tmp/glitter_dream_ref_" + std::to_string(::getpid()) + "_" +
                                    std::to_string(my_dream_seq) + ".img";
        std::ofstream ofs(tmp_ref, std::ios::binary | std::ios::trunc);
        ofs.write(reinterpret_cast<const char*>(raw_bytes.data()),
                  static_cast<std::streamsize>(raw_bytes.size()));
        if (!ofs) {
          return {500, "{\"ok\":false,\"error\":\"failed to stage image_b64 to temp file\"}"};
        }
        img_path = tmp_ref;
        staging_guard.temp_file = tmp_ref;
      }
      if (!want_live_world && !direct_first_frame && img_path.empty() && use_entity_ref &&
          handoff != "live_frame") {
        const ModelId ref_slot =
            (st->ltx23_id != kInvalidModelId) ? st->ltx23_id : st->fh_id;
        if (ref_slot != kInvalidModelId) {
          std::string eref_j;
          RtGpuGuard lk(st->gpu_lock);
          if (st->host->command(ref_slot, "entity_ref",
                                "{\"entity\":\"" + json::escape(ent) + "\"}", &eref_j)) {
            (void)json::get_string(eref_j, "ref_path", img_path);
          }
        }
        if (img_path.empty()) {
          for (const char* arch_try : {"ltx25", "ltx23"}) {
            if (const auto* dp = st->host->find_dormant_pack(arch_try)) {
              const std::string r = dp->asset("ref." + ent);
              if (!r.empty() && std::filesystem::exists(r)) {
                img_path = r;
                break;
              }
            }
          }
        }
      }

      std::string cached_path;
      if (direct_first_frame) {
        cached_path = img_path;
      } else {
        {
          std::lock_guard<std::mutex> slk(st->scene_mu);
          auto it = st->compiled_scenes.find(cache_key);
          if (it != st->compiled_scenes.end() && std::filesystem::exists(it->second)) {
            cached_path = it->second;
          }
        }
        if (cached_path.empty() && std::filesystem::exists(out_path)) cached_path = out_path;
      }

      bool cache_hit = false;
      std::string gen_json, err;
      const std::string hash_sidecar = out_path + ".prompt";
      if (handoff != "live_frame" && !want_live_world && !direct_first_frame) {
        std::string stored_hash;
        if (!cached_path.empty()) {
          std::ifstream hifs(cached_path + ".prompt");
          if (hifs) std::getline(hifs, stored_hash);
        }
        const bool prompt_matches =
            prompt.empty() || (!stored_hash.empty() && stored_hash == prompt_hash);
        if (!force && !cached_path.empty() && prompt_matches) {
          cache_hit = true;
        } else {
          if (prompt.empty()) {
            return {400, "{\"ok\":false,\"error\":\"compile requires 'prompt' on cache miss\"}"};
          }
          if (!st->has_image_gen_capability()) {
            return {503, "{\"ok\":false,\"error\":\"No resident or dormant Image Sparkle\"}"};
          }
          if (st->ltx_live_ephemeral && st->ltx23_id != kInvalidModelId &&
              LiveEngineState::host_mem_available_gib() < 7.5) {
            RtGpuGuard lk(st->gpu_lock);
            (void)st->park_ephemeral_ltx_for_media_locked();
          }
          if (my_dream_seq != st->dream_req_seq.load(std::memory_order_acquire) ||
              g_stop_server.load()) {
            return {200, "{\"ok\":true,\"cancelled\":true}"};
          }
          std::string lower_p = prompt;
          for (char& ch : lower_p) ch = static_cast<char>(std::tolower(static_cast<unsigned char>(ch)));
          const bool has_explicit_framing =
              (lower_p.find("close-up") != std::string::npos ||
               lower_p.find("closeup") != std::string::npos ||
               lower_p.find("headshot") != std::string::npos ||
               lower_p.find("portrait") != std::string::npos ||
               lower_p.find("selfie") != std::string::npos ||
               lower_p.find("waist-up") != std::string::npos ||
               lower_p.find("chest-up") != std::string::npos ||
               lower_p.find("medium") != std::string::npos ||
               lower_p.find("full body") != std::string::npos ||
               lower_p.find("wide shot") != std::string::npos ||
               lower_p.find("pov") != std::string::npos);
          // For FlashHead Dream(self), strip camera-distance phrases ("full-body shot of me",
          // "wide shot", "first-person pov", etc.) so Qwen-Image never fights the strict
          // background-replacement lock and zooms the subject out of FlashHead's ~55-60% head
          // height training distribution.
          auto sanitize_fh_setting = [](const std::string& raw) -> std::string {
            std::string cur = raw;
            static constexpr const char* kStripPhrases[] = {
                "a full-body shot of me", "full-body shot of me", "a full body shot of me",
                "full body shot of me",   "a full-body shot",     "full-body shot",
                "a full body shot",       "full body shot",       "full-body",
                "full body",              "a wide-angle shot of me", "wide-angle shot of me",
                "a wide-angle shot",      "wide-angle shot",      "a wide shot of me",
                "wide shot of me",        "a wide shot",          "wide shot",
                "a medium shot of me",    "medium shot of me",    "a medium shot",
                "medium shot",            "a waist-up shot of me","waist-up shot of me",
                "a waist-up shot",        "waist-up shot",        "waist-up",
                "first-person pov",       "first person pov",     "first-person",
                "first person",           "pov shot",             "pov"};
            for (const char* phrase : kStripPhrases) {
              const std::string needle(phrase);
              while (true) {
                std::string low = cur;
                for (char& ch : low) {
                  ch = static_cast<char>(std::tolower(static_cast<unsigned char>(ch)));
                }
                const std::size_t pos = low.find(needle);
                if (pos == std::string::npos) break;
                const bool left_ok =
                    (pos == 0) || !std::isalnum(static_cast<unsigned char>(low[pos - 1]));
                const std::size_t end = pos + needle.size();
                const bool right_ok =
                    (end >= low.size()) || !std::isalnum(static_cast<unsigned char>(low[end]));
                if (!left_ok || !right_ok) break;
                cur.replace(pos, needle.size(), " ");
              }
            }
            std::string collapsed;
            collapsed.reserve(cur.size());
            bool prev_sp = true;
            for (char ch : cur) {
              const bool sp = std::isspace(static_cast<unsigned char>(ch)) != 0;
              if (sp) {
                if (!prev_sp) collapsed.push_back(' ');
              } else {
                collapsed.push_back(ch);
              }
              prev_sp = sp;
            }
            while (!collapsed.empty() &&
                   (collapsed.front() == ' ' || collapsed.front() == ',' ||
                    collapsed.front() == ':' || collapsed.front() == '-')) {
              collapsed.erase(collapsed.begin());
            }
            while (!collapsed.empty() && collapsed.back() == ' ') collapsed.pop_back();
            return collapsed.empty() ? raw : collapsed;
          };
          const std::string img_prompt =
              use_ltx_live
                  ? (use_entity_ref
                         ? (has_explicit_framing
                                ? ("Keep the exact same person's face, natural cheeks, hair, and "
                                   "likeness, placed naturally in the scene with authentic "
                                   "environmental lighting and candid relaxed posture: " +
                                   prompt)
                                : ("Keep the exact same person's face, natural cheeks, hair, and "
                                   "likeness in a relaxed candid medium chest-up environmental "
                                   "shot with authentic environmental lighting and natural "
                                   "off-center posture: " +
                                   prompt))
                         : prompt)
                  : ("Background replacement only. Keep the exact foreground person from the "
                     "reference close-up headshot at the EXACT same pixel scale, head size, face "
                     "position, hair, and clothing (head filling the center, shoulders spanning "
                     "the full bottom edge). Do NOT zoom out, do NOT shrink their head, and do "
                     "NOT show their waist or full body. ONLY replace the background behind their "
                     "shoulders to depict this setting, matching natural ambient and rim lighting "
                     "on their hair and face: " +
                     sanitize_fh_setting(prompt));
          std::ostringstream req_j;
          req_j << "{\"prompt\":\"" << json::escape(img_prompt) << "\",\"resolution\":" << res
                << ",\"width\":" << res << ",\"height\":" << res << ",\"seed\":" << seed
                << ",\"response_format\":\"path\",\"output_path\":\"" << json::escape(out_path) << "\"";
          if (!img_path.empty()) {
            req_j << ",\"image_path\":\"" << json::escape(img_path) << "\"";
          }
          req_j << "}";
          const std::string cmd = img_path.empty() ? "generate" : "edit";
          if (!st->run_image_sparkle_command(cmd, req_j.str(), &gen_json, &err)) {
            if (st->holding_dream_loop) {
              RtGpuGuard rlk(st->gpu_lock);
              (void)st->return_to_flashhead_seamless_locked(false);
            }
            return {500, "{\"ok\":false,\"error\":\"" + json::escape(err) + "\"}"};
          }
          cached_path = out_path;
          if (!prompt_hash.empty()) {
            std::ofstream hofs(hash_sidecar, std::ios::trunc);
            if (hofs) hofs << prompt_hash << "\n";
          }
          {
            std::lock_guard<std::mutex> slk(st->scene_mu);
            st->compiled_scenes[cache_key] = cached_path;
          }
        }
      }

      if (my_dream_seq != st->dream_req_seq.load(std::memory_order_acquire) ||
          g_stop_server.load()) {
        return {200, "{\"ok\":true,\"cancelled\":true}"};
      }

      std::string ltx_prompt_key = !ltx_prompt.empty() ? ltx_prompt : prompt;
      if (activate && use_ltx_live && ltx_prompt.empty() && !is_non_face_live && use_entity_ref &&
          !ltx_prompt_key.empty()) {
        std::string lp_low = ltx_prompt_key;
        for (char& ch : lp_low) ch = static_cast<char>(std::tolower(static_cast<unsigned char>(ch)));
        if (lp_low.find("speaking") == std::string::npos &&
            lp_low.find("talking") == std::string::npos &&
            lp_low.find("lip") == std::string::npos) {
          ltx_prompt_key =
              "Static locked-off tripod camera, fixed medium waist-up framing, zero zoom, zero "
              "dolly motion. The woman stays in place facing the camera, speaking warmly and "
              "expressively with clear natural lip movement, relaxed subtle head motion, and "
              "natural blinking while the background stays calm and steady behind her. Setting: " +
              ltx_prompt_key;
        }
      }
      if (activate && use_ltx_live && !ltx_prompt_key.empty()) {
        const auto te0 = std::chrono::steady_clock::now();
        std::string enc_key, enc_tj, enc_err;
        if (st->ensure_free_text_ltx_prompt_unlocked(ltx_prompt_key, "", enc_key, &enc_tj,
                                                     &enc_err) &&
            !enc_key.empty()) {
          ltx_prompt_key = enc_key;
        } else if (!enc_err.empty()) {
          std::fprintf(stderr, "[glitter-ltx25-enc] live scene prompt fallback: %s\n",
                       enc_err.c_str());
        }
        enc_wall_ms =
            std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - te0).count();
      }

      if (my_dream_seq != st->dream_req_seq.load(std::memory_order_acquire) ||
          g_stop_server.load()) {
        return {200, "{\"ok\":true,\"cancelled\":true}"};
      }

      // Wait briefly for FlashHead cover speech to finish ONLY on talking-face swaps; non-face
      // worlds and live photo I2V activate immediately so ongoing cover voiceover flows smoothly
      // across the 320 ms dissolve right over pre-rendered Chunk 0!
      auto wait_settled = [&]() {
        if (hard_cut || is_non_face_live) return;
        for (int w = 0; w < 100 && !g_stop_server.load(); ++w) {
          if (my_dream_seq != st->dream_req_seq.load(std::memory_order_acquire)) break;
          if (!st->speech_active_atomic.load(std::memory_order_acquire) &&
              st->speak_pending.load(std::memory_order_acquire) == 0) {
            break;
          }
          std::this_thread::sleep_for(std::chrono::milliseconds(25));
        }
      };

      std::string scene_resp, prep_resp;
      bool activated = false;
      if (activate) {
        if (use_ltx_live) {
          if (st->ensure_ltx_live_resident_bg_unlocked(&err, /*skip_ref_encode=*/true)) {
            if (my_dream_seq != st->dream_req_seq.load(std::memory_order_acquire) ||
                g_stop_server.load()) {
              return {200, "{\"ok\":true,\"cancelled\":true}"};
            }
            if (handoff != "live_frame") {
              // Ensure dream-hold is active if LTX-2.5 became active after staging began.
              {
                RtGpuGuard chk_lk(st->gpu_lock);
                if (st->fh_id == st->ltx23_id && st->ltx23_id != kInvalidModelId &&
                    !st->holding_dream_loop) {
                  std::string cj;
                  (void)st->host->command(st->ltx23_id, "cancel_idle", "{}", &cj);
                  if (st->last_dream_chunk_rgb.size() >= LiveEngineState::kRgbFrameBytes) {
                    const std::size_t last_off =
                        st->last_dream_chunk_rgb.size() - LiveEngineState::kRgbFrameBytes;
                    st->dream_hold_frames.assign(
                        st->last_dream_chunk_rgb.begin() + static_cast<std::ptrdiff_t>(last_off),
                        st->last_dream_chunk_rgb.end());
                    st->dream_hold_num_frames = 1;
                    st->dream_hold_cursor = 0;
                    st->dream_hold_dir = 0;
                    st->holding_dream_loop = true;
                    st->discard_unsent_idle_slices();
                    staging_guard.entered_hold = true;
                  }
                }
              }

              bool staged_ok = false;
              {
                BgMediaGpuGuard bg_lk(st->gpu_lock);
                if (st->ltx23_id != kInvalidModelId &&
                    (st->fh_id != st->ltx23_id || st->holding_dream_loop)) {
                  const std::string eff_prompt =
                      st->resolve_ltx_prompt_locked(st->ltx23_id, ltx_prompt_key, "", false);
                  std::ostringstream sargs;
                  if (want_live_world) {
                    sargs << "{\"scene\":\"" << json::escape(scene_id)
                          << "\",\"hard_cut\":true,\"no_ref\":true,\"world\":true,\"non_face\":true";
                  } else {
                    sargs << "{\"scene\":\"" << json::escape(scene_id) << "\",\"hard_cut\":true";
                    if (is_non_face_live) sargs << ",\"non_face\":true";
                    if (!cached_path.empty()) {
                      sargs << ",\"image_path\":\"" << json::escape(cached_path) << "\"";
                    }
                  }
                  if (!eff_prompt.empty()) sargs << ",\"prompt\":\"" << json::escape(eff_prompt) << "\"";
                  if (seed > 0) sargs << ",\"seed\":" << seed;
                  sargs << "}";
                  const auto ts0 = std::chrono::steady_clock::now();
                  if (st->host->command(st->ltx23_id, "set_scene", sargs.str(), &scene_resp,
                                        nullptr, &err)) {
                    set_scene_ms = std::chrono::duration<double, std::milli>(
                                       std::chrono::steady_clock::now() - ts0)
                                       .count();
                    const auto tp0 = std::chrono::steady_clock::now();
                    std::string prep_err;
                    const char* prep_args =
                        (direct_first_frame && !want_live_world)
                            ? "{\"warm_bank1\":false,\"ch0_steps\":4,\"world_steps\":5,\"world_max_ctx\":256}"
                            : "{\"warm_bank1\":false,\"world_steps\":5,\"world_max_ctx\":256}";
                    if (st->host->command(st->ltx23_id, "prepare_live_scene", prep_args,
                                          &prep_resp, nullptr, &prep_err)) {
                      staged_ok = true;
                    } else {
                      std::fprintf(stderr, "[glitter-ltx25] prepare_live_scene warning: %s\n",
                                   prep_err.c_str());
                      staged_ok = true;
                    }
                    prep_wall_ms = std::chrono::duration<double, std::milli>(
                                       std::chrono::steady_clock::now() - tp0)
                                       .count();
                  }
                }
              }
              if (staged_ok &&
                  my_dream_seq == st->dream_req_seq.load(std::memory_order_acquire) &&
                  !g_stop_server.load()) {
                wait_settled();
                RtGpuGuard lk(st->gpu_lock);
                if (st->ltx23_id != kInvalidModelId &&
                    my_dream_seq == st->dream_req_seq.load(std::memory_order_acquire)) {
                  activated = true;
                  staging_guard.activated = true;
                  st->holding_dream_loop = false;
                  st->dream_hold_frames.clear();
                  st->dream_hold_num_frames = 0;
                  st->auto_return_fh_chunks_left = 0;
                  st->auto_return_fh_pending = false;
                  st->active_scene = scene_id;
                  st->live_world_active = is_non_face_live;
                  if (!is_non_face_live) {
                    st->clear_sent_history();
                    std::fill(st->rolling_w2v_16k.begin(), st->rolling_w2v_16k.end(), 0.0f);
                  } else {
                    st->discard_unsent_idle_slices();
                  }
                  st->activate_video_engine_locked(st->ltx_arch);
                  st->bump_scene_gen(/*transition_ms=*/320);
                  st->refresh_telemetry_locked();
                }
              }
            } else {
              // Seamless FH->LTX live_frame Dream (A/B testable for in-place/bridge transitions!)
              int avail_f = 0;
              bool has_tail9 = false;
              {
                RtGpuGuard rlk(st->gpu_lock);
                has_tail9 = st->publish_tail9_to_bus_locked(&avail_f);
              }
              bool staged_ok = false;
              {
                BgMediaGpuGuard bg_lk(st->gpu_lock);
                if (st->ltx23_id != kInvalidModelId && has_tail9) {
                  const std::string eff_prompt =
                      st->resolve_ltx_prompt_locked(st->ltx23_id, ltx_prompt_key, "", false);
                  std::ostringstream sargs;
                  sargs << "{\"topic\":\"video/tail9_rgb\",\"use_motion_carry\":true,\"scene\":\""
                        << json::escape(scene_id) << "\"";
                  if (!eff_prompt.empty()) sargs << ",\"prompt\":\"" << json::escape(eff_prompt) << "\"";
                  if (seed > 0) sargs << ",\"seed\":" << seed;
                  sargs << "}";
                  if (st->host->command(st->ltx23_id, "seed_from_live_bus", sargs.str(),
                                        &scene_resp, nullptr, &err)) {
                    std::string prep_err;
                    (void)st->host->command(
                        st->ltx23_id, "prepare_live_scene",
                        "{\"warm_bank1\":false,\"use_existing_carry\":true,\"world_steps\":4}",
                        &prep_resp, nullptr, &prep_err);
                    staged_ok = true;
                  }
                }
              }
              if (staged_ok &&
                  my_dream_seq == st->dream_req_seq.load(std::memory_order_acquire)) {
                RtGpuGuard lk(st->gpu_lock);
                if (st->ltx23_id != kInvalidModelId) {
                  activated = true;
                  st->holding_dream_loop = false;
                  st->dream_hold_frames.clear();
                  st->dream_hold_num_frames = 0;
                  st->auto_return_fh_chunks_left = 0;
                  st->auto_return_fh_pending = false;
                  st->active_scene = scene_id;
                  st->live_world_active = false;
                  st->discard_unsent_idle_slices();
                  st->activate_video_engine_locked(st->ltx_arch);
                  st->bump_scene_gen(/*transition_ms=*/200);
                  st->refresh_telemetry_locked();
                }
              }
            }
          }
        } else if (st->flashhead_id != kInvalidModelId) {
          // FlashHead `set_live_anchor_rgb` snapshots `last_speech_frame_` and dissolves cleanly
          // over 8 frames (320 ms) between 24f speech chunks without touching `pending_pcm_44k`
          // or `rolling_w2v_16k`, so skip `wait_settled()` to avoid 2.5 s tail-chase delays!
          RtGpuGuard lk(st->gpu_lock);
          if (my_dream_seq == st->dream_req_seq.load(std::memory_order_acquire) &&
              !g_stop_server.load()) {
            const auto ts0 = std::chrono::steady_clock::now();
            std::ostringstream sargs;
            sargs << "{\"scene\":\"" << json::escape(scene_id) << "\",\"image_path\":\""
                  << json::escape(cached_path)
                  << "\",\"hard_cut\":" << (hard_cut ? "true" : "false") << "}";
            activated = st->host->command(st->flashhead_id, "set_scene", sargs.str(), &scene_resp,
                                          nullptr, &err);
            set_scene_ms =
                std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - ts0)
                    .count();
            if (activated) {
              staging_guard.activated = true;
              st->holding_dream_loop = false;
              st->dream_hold_frames.clear();
              st->dream_hold_num_frames = 0;
              st->auto_return_fh_chunks_left = 0;
              st->auto_return_fh_pending = false;
              st->active_scene = scene_id;
              st->live_world_active = false;
              if (hard_cut) {
                st->clear_sent_history();
                std::fill(st->rolling_w2v_16k.begin(), st->rolling_w2v_16k.end(), 0.0f);
              } else {
                st->discard_unsent_idle_slices();
              }
              st->activate_video_engine_locked("flashhead");
              st->release_ephemeral_ltx_if_inactive_locked();
              st->bump_scene_gen(/*transition_ms=*/320);
              st->refresh_telemetry_locked();
            }
          }
        }
      }

      const double dream_ms = std::chrono::duration<double, std::milli>(
                                    std::chrono::steady_clock::now() - dream_t0)
                                    .count();
      const char* dream_kind_str =
          want_live_world ? "world" : (direct_first_frame ? "i2v" : "self");
      std::fprintf(stderr,
                   "[glitter-dream] %s dream '%s' (%s) activated=%d cache_hit=%d engine=%s "
                   "ms=%.1f (hold=%.1f enc=%.1f set=%.1f prep=%.1f) err='%s' prep=%s\n",
                   is_async ? "async" : "sync", scene_id.c_str(), dream_kind_str,
                   activated ? 1 : 0, cache_hit ? 1 : 0, st->video_arch.c_str(), dream_ms,
                   hold_wait_ms, enc_wall_ms, set_scene_ms, prep_wall_ms, err.c_str(),
                   prep_resp.c_str());

      std::ostringstream resp;
      resp << "{\"ok\":true,\"mode\":\"dream\",\"dream_kind\":\"" << dream_kind_str
           << "\",\"scene\":\"" << json::escape(scene_id) << "\",\"entity\":\""
           << json::escape(ent) << "\",\"keyframe_path\":\""
           << json::escape(staging_guard.temp_file.empty() ? cached_path : std::string{})
           << "\",\"cache_hit\":" << (cache_hit ? "true" : "false")
           << ",\"ready_now\":" << (activated ? "true" : "false")
           << ",\"visible_now\":" << (activated ? "true" : "false")
           << ",\"staging\":false"
           << ",\"activated\":" << (activated ? "true" : "false")
           << ",\"live_world\":" << (st->live_world_active ? "true" : "false")
           << ",\"active_video_engine\":\"" << json::escape(st->video_arch)
           << "\",\"chunk_frames\":" << st->video_chunk_frames
           << ",\"scene_gen\":" << st->scene_gen.load(std::memory_order_acquire)
           << ",\"dream_ms\":" << dream_ms;
      if (!err.empty()) resp << ",\"activation_error\":\"" << json::escape(err) << "\"";
      if (!gen_json.empty()) resp << ",\"image_result\":" << gen_json;
      if (!scene_resp.empty()) resp << ",\"video_scene\":" << scene_resp;
      if (!prep_resp.empty()) resp << ",\"live_prep\":" << prep_resp;
      resp << "}";
      return {200, resp.str()};
    };

    // Fast-path: if already-resident cached Dream revisit (<0.5s), run synchronously even if async=true!
    // When `wait_ready_ms > 0` with `async=true`, wait boundedly for staging so fast ~2.5-4s
    // live Dreams return HTTP 200 `ready_now:true` directly while slow ones still fall back to 202!
    const bool already_on_target_engine =
        use_ltx_live ? ltx_already_live
                     : (st->flashhead_id != kInvalidModelId && st->fh_id == st->flashhead_id);
    if (async_mode && activate && !(pre_cache_hit && already_on_target_engine)) {
      if (wait_ready_ms > 0) {
        struct DreamWaitState {
          std::mutex mu;
          std::condition_variable cv;
          bool done{false};
          int status{200};
          std::string body;
        };
        auto ws = std::make_shared<DreamWaitState>();
        std::thread([execute_dream, ws]() {
          auto res_pair = execute_dream(true);
          {
            std::lock_guard<std::mutex> lk(ws->mu);
            ws->status = res_pair.first;
            ws->body = std::move(res_pair.second);
            ws->done = true;
          }
          ws->cv.notify_all();
        }).detach();
        const int wait_clamped = std::clamp(wait_ready_ms, 50, 25000);
        std::unique_lock<std::mutex> lk(ws->mu);
        if (ws->cv.wait_for(lk, std::chrono::milliseconds(wait_clamped),
                            [&]() { return ws->done || g_stop_server.load(); }) &&
            ws->done) {
          send_json(fd, ws->status, ws->body);
          ::close(fd);
          return;
        }
      } else {
        std::thread([execute_dream]() { (void)execute_dream(true); }).detach();
      }
      send_json(fd, 202,
                "{\"ok\":true,\"mode\":\"dream\",\"dreaming\":true,\"staging\":true,"
                "\"ready_now\":false,\"visible_now\":false,\"dream_kind\":\"" +
                    std::string(want_live_world ? "world" : (direct_first_frame ? "i2v" : "self")) +
                    "\",\"scene\":\"" + json::escape(scene_id) + "\",\"cache_hit\":" +
                    (pre_cache_hit ? "true" : "false") + "}");
      ::close(fd);
      return;
    }

    auto [status_code, resp_body] = execute_dream(false);
    send_json(fd, status_code, resp_body);
    ::close(fd);
    return;
  }

  if (req.method == "POST" && req.path == "/v1/live/video_engine") {
    std::string engine, handoff = "live_frame", prompt, scene_id, img_path, mood_opt, ent_opt;
    bool use_motion_carry = true;
    int ref_crf = -1;
    double seed_d = -1.0;
    (void)json::get_string(body_sv, "engine", engine);
    (void)json::get_string(body_sv, "handoff", handoff);
    (void)json::get_string(body_sv, "prompt", prompt);
    (void)json::get_string(body_sv, "scene", scene_id);
    if (scene_id.empty()) (void)json::get_string(body_sv, "scene_id", scene_id);
    (void)json::get_string(body_sv, "image_path", img_path);
    if (img_path.empty()) (void)json::get_string(body_sv, "ref", img_path);
    (void)json::get_string(body_sv, "mood", mood_opt);
    (void)json::get_string(body_sv, "entity", ent_opt);
    (void)json::get_bool(body_sv, "use_motion_carry", use_motion_carry);
    (void)json::get_int(body_sv, "ref_crf", ref_crf);
    (void)json::get_number(body_sv, "seed", seed_d);

    // Encode arbitrary free-text LTX-2.5 prompt BEFORE locking GPU / swapping in dormant LTX-2.5!
    std::string prompt_key = prompt;
    if (engine == "ltx23" || engine == "ltx25" || engine == "ltx") {
      st->note_media_activity_and_cancel_ple_promote();
      st->gpu_lock.interrupt_bg_llm();
    }
    if ((engine == "ltx23" || engine == "ltx25" || engine == "ltx") && !prompt_key.empty()) {
      std::string enc_key, enc_tj, enc_err;
      if (st->ensure_free_text_ltx_prompt_unlocked(prompt_key, "", enc_key, &enc_tj, &enc_err) &&
          !enc_key.empty()) {
        prompt_key = enc_key;
      }
    }

    std::string out_j, err;
    bool ok = false;
    if (engine == "ltx23" || engine == "ltx25" || engine == "ltx") {
      (void)st->ensure_ltx_live_resident_bg_unlocked(&err);
    }
    {
      RtGpuGuard lk(st->gpu_lock);
      if (engine == "ltx23" || engine == "ltx25" || engine == "ltx") {
        if (!st->ensure_ltx_live_resident_locked(&err)) {
          // err populated by ensure_ltx_live_resident_locked
        } else {
          const std::string eff_prompt =
              !prompt_key.empty() ? st->resolve_ltx_prompt_locked(st->ltx23_id, prompt_key, "", false)
                                  : std::string{};
          if (handoff == "live_frame") {
            int avail_f = 0;
            if (!st->publish_tail9_to_bus_locked(&avail_f)) {
              err = "No live RGB frames available yet for live_frame handoff";
            } else {
              std::ostringstream args;
              args << "{\"topic\":\"video/tail9_rgb\",\"use_motion_carry\":"
                   << (use_motion_carry ? "true" : "false");
              if (!eff_prompt.empty()) args << ",\"prompt\":\"" << json::escape(eff_prompt) << "\"";
              if (!scene_id.empty()) args << ",\"scene\":\"" << json::escape(scene_id) << "\"";
              if (ref_crf >= 0) args << ",\"ref_crf\":" << ref_crf;
              if (seed_d >= 0.0) args << ",\"seed\":" << static_cast<std::uint64_t>(seed_d);
              args << "}";
              ok = st->host->command(st->ltx23_id, "seed_from_live_bus", args.str(), &out_j, nullptr,
                                     &err);
              if (ok) {
                st->discard_unsent_idle_slices();
                st->activate_video_engine_locked(st->ltx_arch);
                if (!scene_id.empty()) st->active_scene = scene_id;
                st->refresh_telemetry_locked();
              }
            }
          } else {
            // Cutaway / explicit keyframe scene switch onto LTX-2.x
            std::ostringstream args;
            args << "{\"hard_cut\":true";
            if (!scene_id.empty()) args << ",\"scene\":\"" << json::escape(scene_id) << "\"";
            if (!img_path.empty()) args << ",\"image_path\":\"" << json::escape(img_path) << "\"";
            if (!eff_prompt.empty()) args << ",\"prompt\":\"" << json::escape(eff_prompt) << "\"";
            if (ref_crf >= 0) args << ",\"ref_crf\":" << ref_crf;
            if (seed_d >= 0.0) args << ",\"seed\":" << static_cast<std::uint64_t>(seed_d);
            args << "}";
            ok = st->host->command(st->ltx23_id, "set_scene", args.str(), &out_j, nullptr, &err);
            if (ok) {
              st->clear_sent_history();
              st->activate_video_engine_locked(st->ltx_arch);
              if (!scene_id.empty()) st->active_scene = scene_id;
              st->refresh_telemetry_locked();
            }
          }
        }
      } else if (engine == "flashhead") {
        if (st->flashhead_id == kInvalidModelId) {
          err = "FlashHead Sparkle not resident";
        } else if (handoff == "studio_bank") {
          std::ostringstream args;
          args << "{";
          if (!mood_opt.empty()) args << "\"mood\":\"" << json::escape(mood_opt) << "\"";
          args << "}";
          ok = st->host->command(st->flashhead_id, "restore_bank_anchor", args.str(), &out_j,
                                 nullptr, &err);
          if (ok) {
            st->clear_sent_history();
            st->activate_video_engine_locked("flashhead");
            st->release_ephemeral_ltx_if_inactive_locked();
            st->active_scene = "studio";
            st->live_world_active = false;
            st->refresh_telemetry_locked();
          }
        } else if (handoff == "image" || !img_path.empty()) {
          std::ostringstream args;
          args << "{\"image_path\":\"" << json::escape(img_path) << "\",\"use_tail9_motion\":false";
          if (!scene_id.empty()) args << ",\"scene\":\"" << json::escape(scene_id) << "\"";
          if (!ent_opt.empty()) args << ",\"entity\":\"" << json::escape(ent_opt) << "\"";
          args << "}";
          ok = st->host->command(st->flashhead_id, "set_live_anchor_rgb", args.str(), &out_j,
                                 nullptr, &err);
          if (ok) {
            st->clear_sent_history();
            if (!ent_opt.empty()) st->entity = ent_opt;
            st->activate_video_engine_locked("flashhead");
            st->release_ephemeral_ltx_if_inactive_locked();
            st->active_scene = scene_id.empty() ? "home" : scene_id;
            st->refresh_telemetry_locked();
          }
        } else {
          // Seamless LTX-2.x -> FlashHead live_frame handoff!
          int avail_f = 0;
          if (!st->publish_tail9_to_bus_locked(&avail_f)) {
            err = "No live RGB frames available yet for live_frame handoff";
          } else {
            std::ostringstream args;
            args << "{\"topic\":\"video/tail9_rgb\",\"use_tail9_motion\":"
                 << (use_motion_carry ? "true" : "false");
            if (!scene_id.empty()) args << ",\"scene\":\"" << json::escape(scene_id) << "\"";
            if (!ent_opt.empty()) args << ",\"entity\":\"" << json::escape(ent_opt) << "\"";
            args << "}";
            ok = st->host->command(st->flashhead_id, "set_live_anchor_rgb", args.str(), &out_j,
                                   nullptr, &err);
            if (ok) {
              st->discard_unsent_idle_slices();
              st->activate_video_engine_locked("flashhead");
              st->release_ephemeral_ltx_if_inactive_locked();
              if (!scene_id.empty()) st->active_scene = scene_id;
              st->refresh_telemetry_locked();
            }
          }
        }
      } else {
        err = "engine must be 'flashhead', 'ltx23', or 'ltx25'";
      }
    }
    if (!ok) {
      send_json(fd, 400, "{\"ok\":false,\"error\":\"" + json::escape(err) + "\"}");
    } else {
      std::ostringstream resp;
      resp << "{\"ok\":true,\"active_video_engine\":\"" << json::escape(st->video_arch)
           << "\",\"chunk_frames\":" << st->video_chunk_frames
           << ",\"handoff\":\"" << json::escape(handoff) << "\",\"detail\":" << out_j << "}";
      send_json(fd, 200, resp.str());
    }
    ::close(fd);
    return;
  }

  if (req.method == "POST" && req.path == "/v1/live/forge_gesture") {
    std::string gesture_id, prompt_name, return_prompt, img_path, save_dir, category, mood_arg;
    std::string export_mp4_path, for_entity;
    bool bookend_home = true;
    bool has_decoupled_arg = false;
    bool decoupled_return = false;
    bool has_one_shot_arg = false;
    bool one_shot = true;
    int bookend_frame = -1;
    int tail_blend_frames = 0;
    bool has_settle_arg = false;
    bool bookend_settle = false;
    bool has_frames_arg = false;
    int ltx_frames = 72;
    int gesture_frames = 0;
    bool enqueue_after = false;
    bool bank_latents = false;
    bool match_portrait_tone = false;
    int pass_latents = 0;  // latent frames per render pass (16 is 121 frames): a longer performance
    bool async_idle = false;
    bool force_forge = false;
    bool return_b64_mp4 = false;
    double seed_val = 42.0;
    (void)json::get_string(body_sv, "gesture", gesture_id);
    if (gesture_id.empty()) (void)json::get_string(body_sv, "id", gesture_id);
    (void)json::get_string(body_sv, "prompt", prompt_name);
    (void)json::get_string(body_sv, "return_prompt", return_prompt);
    (void)json::get_string(body_sv, "image_path", img_path);
    if (img_path.empty()) (void)json::get_string(body_sv, "ref", img_path);
    (void)json::get_string(body_sv, "save_dir", save_dir);
    (void)json::get_string(body_sv, "category", category);
    (void)json::get_string(body_sv, "mood", mood_arg);
    (void)json::get_string(body_sv, "export_mp4_path", export_mp4_path);
    if (export_mp4_path.empty()) (void)json::get_string(body_sv, "output_mp4", export_mp4_path);
    (void)json::get_bool(body_sv, "return_b64_mp4", return_b64_mp4);
    (void)json::get_bool(body_sv, "bookend_home", bookend_home);
    has_decoupled_arg = json::get_bool(body_sv, "decoupled_return", decoupled_return);
    has_one_shot_arg = json::get_bool(body_sv, "one_shot", one_shot);
    (void)json::get_int(body_sv, "bookend_frame", bookend_frame);
    (void)json::get_int(body_sv, "tail_blend_frames", tail_blend_frames);
    (void)json::get_int(body_sv, "gesture_frames", gesture_frames);
    has_settle_arg = json::get_bool(body_sv, "bookend_settle", bookend_settle);
    has_frames_arg = json::get_int(body_sv, "ltx_frames", ltx_frames);
    if (!has_frames_arg) has_frames_arg = json::get_int(body_sv, "frames", ltx_frames);

    // Apply clean defaults from the canonical Standard Motion Catalog when omitted
    if (const auto* std_def = find_standard_motion(gesture_id)) {
      if (category.empty()) category = std_def->category;
      if (mood_arg.empty()) mood_arg = std_def->mood;
      if (!has_one_shot_arg) one_shot = std_def->one_shot;
      if (!has_decoupled_arg) decoupled_return = std_def->decoupled;
    } else if (!has_one_shot_arg && category == "idle") {
      one_shot = false;
    }
    if (!has_decoupled_arg &&
        (!return_prompt.empty() || gesture_frames > 0 || (one_shot && bookend_home))) {
      decoupled_return = true;
    }
    if (decoupled_return && return_prompt.empty()) {
      return_prompt = "std_return_home";
    }
    if (!has_settle_arg) bookend_settle = !bookend_home;
    if (!has_frames_arg) {
      ltx_frames = decoupled_return ? 96 : ((bookend_home && !bookend_settle) ? 72 : 48);
    }
    (void)json::get_bool(body_sv, "enqueue", enqueue_after);
    (void)json::get_bool(body_sv, "bank_latents", bank_latents);
    (void)json::get_bool(body_sv, "match_portrait_tone", match_portrait_tone);
    (void)json::get_int(body_sv, "pass_latents", pass_latents);
    (void)json::get_string(body_sv, "entity", for_entity);
    (void)json::get_bool(body_sv, "async", async_idle);
    (void)json::get_bool(body_sv, "force", force_forge);
    (void)json::get_number(body_sv, "seed", seed_val);

    const std::string cid = canon_motion_id(gesture_id);
    // 1. Instant replay (<2 ms!) if this gesture is ALREADY loaded in FlashHead's dynamic pack
    //    or motion bank (unless caller explicitly requested `force: true` or MP4 export).
    if (!force_forge && !bank_latents && export_mp4_path.empty() && !return_b64_mp4 &&
        !cid.empty() && st->flashhead_id != kInvalidModelId) {
      std::string matched_id;
      {
        RtGpuGuard lk(st->gpu_lock);
        auto find_loaded_id = [&](const char* cmd_name) -> std::string {
          std::string j;
          if (!st->host->command(st->flashhead_id, cmd_name, "{}", &j)) return {};
          std::size_t pos = 0;
          while ((pos = j.find("\"id\":\"", pos)) != std::string::npos) {
            pos += 6;
            const std::size_t end = j.find('"', pos);
            if (end == std::string::npos) break;
            const std::string raw_id = j.substr(pos, end - pos);
            if (canon_motion_id(raw_id) == cid) return raw_id;
            pos = end + 1;
          }
          return {};
        };
        matched_id = find_loaded_id("list_dynamic_clips");
        if (matched_id.empty()) matched_id = find_loaded_id("list_bank_clips");
        if (!matched_id.empty() && enqueue_after) {
          (void)st->host->command(st->flashhead_id, "direct",
                                  "{\"gesture\":\"" + json::escape(matched_id) + "\"}");
        }
      }
      if (!matched_id.empty()) {
        send_json(fd, 200,
                  "{\"ok\":true,\"already_exists\":true,\"ready_now\":true,\"enqueued\":" +
                      std::string(enqueue_after ? "true" : "false") + ",\"id\":\"" +
                      json::escape(cid) + "\",\"gesture\":\"" + json::escape(matched_id) + "\"}");
        ::close(fd);
        return;
      }
    }

    // 2. Deduplicate concurrent in-flight forges of the same canonical gesture ID so repeat calls
    //    never stack duplicate 12s LTX forge threads!
    if (!cid.empty()) {
      std::lock_guard<std::mutex> flk(st->forge_mu);
      if (st->forging_gestures.count(cid) > 0) {
        send_json(fd, 202,
                  "{\"ok\":true,\"queued\":true,\"already_forging\":true,\"ready_now\":false,\"id\":\"" +
                      json::escape(cid) + "\",\"gesture\":\"" + json::escape(gesture_id) + "\"}");
        ::close(fd);
        return;
      }
      st->forging_gestures.insert(cid);
    }
    struct ForgeFlightGuard {
      LiveEngineState* state{nullptr};
      std::string key;
      void release() {
        if (state && !key.empty()) {
          std::lock_guard<std::mutex> flk(state->forge_mu);
          state->forging_gestures.erase(key);
        }
        state = nullptr;
        key.clear();
      }
      ~ForgeFlightGuard() { release(); }
    };

    if (async_idle) {
      std::thread([st, cid, gesture_id, prompt_name, return_prompt, img_path, category, mood_arg,
                   one_shot, ltx_frames, gesture_frames, decoupled_return, bookend_home,
                   bookend_frame, tail_blend_frames, bookend_settle, seed_val, enqueue_after,
                   save_dir, export_mp4_path, bank_latents, match_portrait_tone, pass_latents,
                   for_entity]() {
        ForgeFlightGuard flight{st, cid};
        // Wait for an idle moment (no live speech in progress) before acquiring BgGpuGuard!
        for (int w = 0; w < 600 && !g_stop_server.load(); ++w) {
          if (!st->speech_active_atomic.load(std::memory_order_acquire) &&
              st->speak_pending.load(std::memory_order_acquire) == 0) {
            break;
          }
          std::this_thread::sleep_for(std::chrono::milliseconds(50));
        }
        if (g_stop_server.load()) return;
        st->note_media_activity_and_cancel_ple_promote();
        std::string resolved_p = prompt_name;
        if (!prompt_name.empty()) {
          std::string dyn_k;
          if (st->ensure_free_text_ltx_prompt_unlocked(prompt_name, gesture_id, dyn_k) &&
              !dyn_k.empty()) {
            resolved_p = dyn_k;
          }
        }
        st->note_media_activity_and_cancel_ple_promote();
        BgMediaGpuGuard lk(st->gpu_lock);
        std::string oj, er;
        if (!st->run_forge_gesture_locked(gesture_id, resolved_p, return_prompt, img_path,
                                          category, mood_arg, one_shot, ltx_frames, gesture_frames,
                                          decoupled_return, bookend_home, bookend_frame,
                                          tail_blend_frames, bookend_settle, seed_val,
                                          enqueue_after, save_dir, export_mp4_path, false, &oj,
                                          &er, bank_latents, match_portrait_tone, pass_latents,
                                          for_entity)) {
          std::fprintf(stderr, "[glitter-forge] async forge '%s' failed: %s\n", gesture_id.c_str(),
                       er.c_str());
        } else {
          std::printf("[glitter-forge] forged '%s' during idle: %s\n", gesture_id.c_str(),
                      oj.c_str());
          std::fflush(stdout);
        }
      }).detach();
      send_json(fd, 202,
                "{\"ok\":true,\"queued\":true,\"async\":true,\"ready_now\":false,\"id\":\"" +
                    json::escape(cid) + "\",\"gesture\":\"" + json::escape(gesture_id) + "\"}");
      ::close(fd);
      return;
    }

    ForgeFlightGuard sync_flight{st, cid};
    st->note_media_activity_and_cancel_ple_promote();
    std::string resolved_p = prompt_name;
    if (!prompt_name.empty()) {
      std::string dyn_k;
      if (st->ensure_free_text_ltx_prompt_unlocked(prompt_name, gesture_id, dyn_k) &&
          !dyn_k.empty()) {
        resolved_p = dyn_k;
      }
    }
    st->note_media_activity_and_cancel_ple_promote();
    std::string out_j, err;
    bool ok = false;
    {
      BgMediaGpuGuard lk(st->gpu_lock);
      ok = st->run_forge_gesture_locked(gesture_id, resolved_p, return_prompt, img_path, category,
                                        mood_arg, one_shot, ltx_frames, gesture_frames,
                                        decoupled_return, bookend_home, bookend_frame,
                                        tail_blend_frames, bookend_settle, seed_val, enqueue_after,
                                        save_dir, export_mp4_path, return_b64_mp4, &out_j, &err,
                                        bank_latents, match_portrait_tone, pass_latents,
                                        for_entity);
    }
    if (!ok) {
      send_json(fd, 400, "{\"ok\":false,\"error\":\"" + json::escape(err) + "\"}");
    } else {
      send_json(fd, 200, out_j);
    }
    ::close(fd);
    return;
  }

  if (req.method == "GET" && req.path == "/v1/live/ltx_prompts") {
    if (!st->has_ltx_capability()) {
      send_json(fd, 503, "{\"ok\":false,\"error\":\"LTX-2.x Sparkle not resident or dormant\"}");
      ::close(fd);
      return;
    }
    std::string out_j, err;
    bool ok = false;
    if (st->ltx23_id != kInvalidModelId) {
      RtGpuGuard lk(st->gpu_lock);
      ok = st->host->command(st->ltx23_id, "list_prompts", "{}", &out_j, nullptr, &err);
    } else {
      RtGpuGuard lk(st->gpu_lock);
      ok = st->list_dormant_ltx_prompts_json(out_j, &err);
    }
    send_json(fd, ok ? 200 : 500,
              ok ? out_j : ("{\"ok\":false,\"error\":\"" + json::escape(err) + "\"}"));
    ::close(fd);
    return;
  }

  if (req.method == "POST" && req.path == "/v1/live/encode_prompt") {
    std::string prompt_text, gesture_id;
    (void)json::get_string(body_sv, "prompt", prompt_text);
    if (prompt_text.empty()) (void)json::get_string(body_sv, "text", prompt_text);
    (void)json::get_string(body_sv, "gesture", gesture_id);
    if (prompt_text.empty()) {
      send_json(fd, 400, "{\"ok\":false,\"error\":\"encode_prompt requires 'prompt' or 'text'\"}");
      ::close(fd);
      return;
    }
    std::string key_out, tj, err;
    if (!st->ensure_free_text_ltx_prompt_unlocked(prompt_text, gesture_id, key_out, &tj, &err) ||
        key_out.empty()) {
      send_json(fd, st->ltx_enc_id == kInvalidModelId ? 503 : 500,
                "{\"ok\":false,\"error\":\"" +
                    json::escape(err.empty() ? "LTX-2.5 prompt encoder unavailable" : err) + "\"}");
    } else {
      send_json(fd, 200,
                "{\"ok\":true,\"name\":\"" + json::escape(key_out) + "\"" +
                    (tj.empty() ? "" : ",\"detail\":" + tj) + "}");
    }
    ::close(fd);
    return;
  }

  if (req.method == "POST" && req.path == "/v1/live/ltx_prompts") {
    if (!st->has_ltx_capability()) {
      send_json(fd, 503, "{\"ok\":false,\"error\":\"LTX-2.x Sparkle not resident or dormant\"}");
      ::close(fd);
      return;
    }
    std::string out_j, err;
    bool ok = false;
    if (st->ltx23_id != kInvalidModelId) {
      BgGpuGuard lk(st->gpu_lock);
      ok = st->host->command(st->ltx23_id, "register_prompt", body_sv, &out_j, nullptr, &err);
      if (ok) st->extra_ltx_prompt_payloads.emplace_back(body_sv);
    } else {
      std::string pp, pname, vb64, ab64;
      int s_ctx = 0;
      (void)json::get_string(body_sv, "prompts_path", pp);
      if (pp.empty()) (void)json::get_string(body_sv, "path", pp);
      (void)json::get_string(body_sv, "name", pname);
      (void)json::get_string(body_sv, "v_ctx_b64", vb64);
      (void)json::get_string(body_sv, "a_ctx_b64", ab64);
      (void)json::get_int(body_sv, "s_ctx", s_ctx);
      if (!pp.empty()) {
        GlitFile gf;
        if (gf.open(pp, &err)) {
          RtGpuGuard lk(st->gpu_lock);
          st->extra_ltx_prompt_payloads.emplace_back(body_sv);
          ok = true;
          out_j = "{\"ok\":true,\"dormant\":true,\"cached\":true}";
        }
      } else if (!pname.empty() && !vb64.empty() && !ab64.empty() && s_ctx > 0) {
        RtGpuGuard lk(st->gpu_lock);
        st->extra_ltx_prompt_payloads.emplace_back(body_sv);
        ok = true;
        out_j = "{\"ok\":true,\"dormant\":true,\"cached\":true,\"name\":\"" + json::escape(pname) +
                "\"}";
      } else {
        err = "register_prompt requires prompts_path or (name, s_ctx, v_ctx_b64, a_ctx_b64)";
      }
    }
    send_json(fd, ok ? 200 : 400,
              ok ? out_j : ("{\"ok\":false,\"error\":\"" + json::escape(err) + "\"}"));
    ::close(fd);
    return;
  }

  if (req.method == "GET" && req.path == "/v1/live/motion_clips") {
    std::string bank_j = "{\"ok\":true,\"clips\":[]}";
    std::string dyn_j = "{\"ok\":true,\"clips\":[]}";
    if (st->flashhead_id != kInvalidModelId) {
      RtGpuGuard lk(st->gpu_lock);
      (void)st->host->command(st->flashhead_id, "list_bank_clips", "{}", &bank_j);
      (void)st->host->command(st->flashhead_id, "list_dynamic_clips", "{}", &dyn_j);
    }
    // Extract present IDs from both static WanderBank and forged DynamicPack
    std::unordered_set<std::string> bank_ids, dyn_ids;
    auto collect_ids = [](std::string_view j, std::unordered_set<std::string>& dst) {
      std::size_t pos = 0;
      while ((pos = j.find("\"id\":\"", pos)) != std::string_view::npos) {
        pos += 6;
        const std::size_t end = j.find('"', pos);
        if (end == std::string_view::npos) break;
        dst.insert(canon_motion_id(j.substr(pos, end - pos)));
        pos = end + 1;
      }
    };
    collect_ids(bank_j, bank_ids);
    collect_ids(dyn_j, dyn_ids);

    std::ostringstream ss;
    ss << "{\"ok\":true,\"entity\":\"" << json::escape(st->entity)
       << "\",\"motion_forge\":"
       << ((st->has_ltx_capability() && st->flashhead_id != kInvalidModelId) ? "true" : "false")
       << ",\"ltx_video\":" << (st->has_ltx_capability() ? "true" : "false")
       << ",\"standard\":[";
    std::vector<std::string> missing;
    bool first = true;
    for (const auto& def : kStandardMotions) {
      if (!first) ss << ",";
      first = false;
      const bool in_dyn = dyn_ids.count(def.id) > 0;
      const bool in_bank = bank_ids.count(def.id) > 0;
      const bool ready = in_dyn || in_bank;
      if (!ready) missing.push_back(def.id);
      const char* src = in_dyn ? "dynamic_pack" : (in_bank ? "wander_bank" : "none");
      ss << "{\"id\":\"" << def.id << "\",\"title\":\"" << json::escape(def.title)
         << "\",\"category\":\"" << def.category << "\",\"mood\":\"" << def.mood
         << "\",\"one_shot\":" << (def.one_shot ? "true" : "false")
         << ",\"decoupled\":" << (def.decoupled ? "true" : "false")
         << ",\"prompt_key\":\"" << def.prompt_key
         << "\",\"prompt\":\"" << json::escape(def.prompt_text)
         << "\",\"status\":\"" << (ready ? "ready" : "missing")
         << "\",\"source\":\"" << src << "\"}";
    }
    ss << "],\"missing_standard\":[";
    for (std::size_t i = 0; i < missing.size(); ++i) {
      if (i > 0) ss << ",";
      ss << "\"" << json::escape(missing[i]) << "\"";
    }
    ss << "],\"bank\":" << bank_j << ",\"dynamic\":" << dyn_j << "}";
    send_json(fd, 200, ss.str());
    ::close(fd);
    return;
  }

  if (req.method == "POST" && req.path == "/v1/live/render_avatar_video") {
    // Integrated Avatar Video Renderer: Drama 3 TTS + FlashHead speech chunks + LTX-2.5 dynamic
    // gestures (zero-freeze 4f seam feather) + optional Qwen-Image scene staging -> H.264/AAC MP4.
    if (st->flashhead_id == kInvalidModelId || st->drama_id == kInvalidModelId) {
      send_json(fd, 503,
                "{\"ok\":false,\"error\":\"render_avatar_video requires FlashHead and Drama 3 Sparkles\"}");
      ::close(fd);
      return;
    }
    std::string script, direction, mood_req, ent = st->entity, scene_name, scene_img, scene_prompt;
    std::string output_path, response_format = "b64_json";
    bool bookend = true;
    double seed_val = 42.0;
    std::vector<std::string> explicit_gestures;
    (void)json::get_string(body_sv, "script", script);
    if (script.empty()) (void)json::get_string(body_sv, "text", script);
    (void)json::get_string(body_sv, "direction", direction);
    (void)json::get_string(body_sv, "mood", mood_req);
    (void)json::get_string(body_sv, "entity", ent);
    (void)json::get_string(body_sv, "scene", scene_name);
    (void)json::get_string(body_sv, "scene_image_path", scene_img);
    (void)json::get_string(body_sv, "scene_prompt", scene_prompt);
    (void)json::get_string(body_sv, "output_path", output_path);
    (void)json::get_string(body_sv, "response_format", response_format);
    (void)json::get_bool(body_sv, "bookend", bookend);
    (void)json::get_number(body_sv, "seed", seed_val);
    (void)parse_json_string_array(body_sv, "gestures", explicit_gestures);
    if (script.empty() && explicit_gestures.empty()) {
      send_json(fd, 400, "{\"ok\":false,\"error\":\"script or gestures is required\"}");
      ::close(fd);
      return;
    }

    // 1. Optional scene keyframe staging (uses Qwen-Image if scene_prompt provided)
    std::string staged_scene_img = scene_img;
    std::string temp_scene_img;
    if (staged_scene_img.empty() && !scene_prompt.empty() && st->has_image_gen_capability()) {
      std::string ref_img;
      {
        BgGpuGuard lk(st->gpu_lock);
        const ModelId ref_slot = (st->ltx23_id != kInvalidModelId) ? st->ltx23_id : st->flashhead_id;
        std::string eref_j;
        if (st->host->command(ref_slot, "entity_ref",
                              "{\"entity\":\"" + json::escape(ent) + "\"}", &eref_j)) {
          (void)json::get_string(eref_j, "ref_path", ref_img);
        }
      }
      static std::atomic<std::uint64_t> sc_seq{0};
      const std::string sc_out =
          "/tmp/glitter_av_scene_" + std::to_string(::getpid()) + "_" +
          std::to_string(sc_seq.fetch_add(1, std::memory_order_relaxed)) + ".png";
      std::ostringstream ij;
      ij << "{\"prompt\":\"" << json::escape(scene_prompt)
         << "\",\"width\":512,\"height\":512,\"resolution\":512,\"seed\":"
         << static_cast<int>(seed_val) << ",\"response_format\":\"path\",\"output_path\":\""
         << json::escape(sc_out) << "\"";
      if (!ref_img.empty()) ij << ",\"image_path\":\"" << json::escape(ref_img) << "\"";
      ij << "}";
      std::string ig_j, ig_err;
      if (st->run_image_sparkle_command(ref_img.empty() ? "generate" : "edit", ij.str(), &ig_j,
                                        &ig_err)) {
        staged_scene_img = sc_out;
        temp_scene_img = sc_out;
      }
    }

    auto cleanup_temp_scene = [&]() {
      if (!temp_scene_img.empty()) {
        std::error_code ec;
        std::filesystem::remove(temp_scene_img, ec);
      }
    };

    auto wait_for_live_speech_idle = [&](int max_ms) -> bool {
      const int steps = std::max(1, max_ms / 25);
      for (int i = 0; i < steps && !g_stop_server.load(); ++i) {
        if (!st->speech_active_atomic.load(std::memory_order_acquire) &&
            st->speak_pending.load(std::memory_order_acquire) == 0) {
          return true;
        }
        std::this_thread::sleep_for(std::chrono::milliseconds(25));
      }
      return !st->speech_active_atomic.load(std::memory_order_acquire) &&
             st->speak_pending.load(std::memory_order_acquire) == 0;
    };

    if (!wait_for_live_speech_idle(200)) {
      cleanup_temp_scene();
      send_json(fd, 503,
                "{\"ok\":false,\"error\":\"Live speech active; retry render_avatar_video when idle\"}");
      ::close(fd);
      return;
    }

    // 2. Parse script into ordered segments: speech runs and [gesture] beats
    struct RenderSeg {
      bool is_gesture{false};
      std::string text;
      std::string gesture;
    };
    std::vector<RenderSeg> segs;
    {
      std::string cur;
      std::size_t i = 0;
      while (i < script.size()) {
        if (script[i] == '[') {
          const std::size_t close = script.find(']', i + 1);
          if (close != std::string::npos) {
            const std::string tag = script.substr(i + 1, close - i - 1);
            const std::string cid = canon_motion_id(tag);
            const auto* std_def = find_standard_motion(cid);
            if (std_def && std_def->one_shot) {
              if (!cur.empty()) {
                segs.push_back({false, cur, ""});
                cur.clear();
              }
              segs.push_back({true, "", std_def->id});
              i = close + 1;
              continue;
            }
          }
        }
        cur.push_back(script[i++]);
      }
      if (!cur.empty()) segs.push_back({false, cur, ""});
      // Append any explicit gestures not already embedded
      for (const auto& g : explicit_gestures) {
        const std::string cid = canon_motion_id(g);
        if (!cid.empty()) segs.push_back({true, "", cid});
      }
    }

    // 3. Render video frames + sample-locked 44.1 kHz PCM via isolated offscreen commands.
    //    NEVER mutates live FlashHead queues, live_scene_mode_, or Drama 3 history, and releases
    //    BgGpuGuard between steps so incoming live calls get immediate GPU priority!
    std::vector<std::uint8_t> all_rgb;
    std::vector<std::int16_t> all_pcm44;
    std::string render_err;
    bool ok = true;
    bool live_busy = false;
    int rendered_segs = 0;
    {
      std::vector<std::uint8_t> prev_tail_frame;
      for (const auto& seg : segs) {
        if (seg.is_gesture) {
          std::vector<std::byte> g_rgb;
          std::string gj;
          bool got_g = false;
          {
            BgMediaGpuGuard lk(st->gpu_lock);
            got_g = st->host->command(
                st->flashhead_id, "get_dynamic_clip_rgb",
                "{\"id\":\"" + json::escape(seg.gesture) + "\"}", &gj, &g_rgb);
            if (!got_g && st->has_ltx_capability()) {
              std::string fj, fe;
              const auto* def = find_standard_motion(seg.gesture);
              const bool dec = def ? def->decoupled : true;
              if (st->run_forge_gesture_locked(
                      seg.gesture, def ? def->prompt_key : "", dec ? "std_return_home" : "",
                      staged_scene_img, def ? def->category : "gesture", def ? def->mood : "warm",
                      true, dec ? 96 : 72, 0, dec, true, -1, 0, false, seed_val, false, "", "",
                      false, &fj, &fe)) {
                got_g = st->host->command(st->flashhead_id, "get_dynamic_clip_rgb",
                                          "{\"id\":\"" + json::escape(seg.gesture) + "\"}", &gj,
                                          &g_rgb);
              }
            }
          }
          if (got_g && g_rgb.size() >= kRgbFrameBytes) {
            const int gf = static_cast<int>(g_rgb.size() / kRgbFrameBytes);
            std::vector<std::uint8_t> seg_rgb(g_rgb.size());
            std::memcpy(seg_rgb.data(), g_rgb.data(), g_rgb.size());
            if (!prev_tail_frame.empty()) {
              cosine_seam_blend_rgb24(prev_tail_frame.data(), seg_rgb.data(), gf, kRgbFrameBytes, 4);
            }
            prev_tail_frame.assign(seg_rgb.end() - static_cast<std::ptrdiff_t>(kRgbFrameBytes),
                                   seg_rgb.end());
            all_rgb.insert(all_rgb.end(), seg_rgb.begin(), seg_rgb.end());
            all_pcm44.resize(all_pcm44.size() + static_cast<std::size_t>(gf) * 1764u, 0);
            ++rendered_segs;
          }
        } else {
          // Speech segment: Drama 3 synth_wav (record_history=false) -> isolated FlashHead offscreen chunks
          std::string clean_txt = strip_visual_cues_for_tts(seg.text);
          while (!clean_txt.empty() && std::isspace(static_cast<unsigned char>(clean_txt.front())))
            clean_txt.erase(clean_txt.begin());
          while (!clean_txt.empty() && std::isspace(static_cast<unsigned char>(clean_txt.back())))
            clean_txt.pop_back();
          if (clean_txt.empty()) continue;
          if (!wait_for_live_speech_idle(15000)) {
            ok = false;
            live_busy = true;
            render_err = "Live speech stayed active during render_avatar_video";
            break;
          }
          std::ostringstream dargs;
          dargs << "{\"text\":\"" << json::escape(clean_txt) << "\",\"entity\":\""
                << json::escape(ent) << "\",\"record_history\":false";
          if (!mood_req.empty()) dargs << ",\"voice_register\":\"" << json::escape(mood_req) << "\"";
          dargs << "}";
          std::string dj;
          std::vector<std::byte> wav_bytes;
          {
            BgGpuGuard lk(st->gpu_lock);
            if (!st->host->command(st->drama_id, "synth_wav", dargs.str(), &dj, &wav_bytes,
                                   &render_err)) {
              ok = false;
              break;
            }
          }
          std::vector<std::int16_t> pcm44;
          if (wav_bytes.size() > 44 && std::memcmp(wav_bytes.data(), "RIFF", 4) == 0) {
            const std::size_t n_s = (wav_bytes.size() - 44) / 2;
            pcm44.resize(n_s);
            std::memcpy(pcm44.data(), wav_bytes.data() + 44, n_s * 2);
          } else {
            const std::size_t n_s = wav_bytes.size() / 2;
            pcm44.resize(n_s);
            std::memcpy(pcm44.data(), wav_bytes.data(), n_s * 2);
          }
          if (pcm44.empty()) continue;
          // Trim long trailing EOS silence so speech flows directly into gestures
          std::size_t last_voiced = pcm44.size();
          while (last_voiced > 0 && std::abs(static_cast<int>(pcm44[last_voiced - 1])) < 160) {
            --last_voiced;
          }
          const std::size_t keep_s = std::min(pcm44.size(), last_voiced + 2205u);
          pcm44.resize(keep_s);

          // Resample 44.1 kHz -> 16 kHz float for FlashHead Wav2Vec2
          const std::size_t n16 = static_cast<std::size_t>(
              std::llround(static_cast<double>(pcm44.size()) * (16000.0 / 44100.0)));
          std::vector<float> pcm16(n16, 0.0f);
          for (std::size_t k = 0; k < n16; ++k) {
            const double src_i = static_cast<double>(k) * (44100.0 / 16000.0);
            const std::size_t i0 = std::min(pcm44.size() - 1, static_cast<std::size_t>(src_i));
            const std::size_t i1 = std::min(pcm44.size() - 1, i0 + 1);
            const double frac = src_i - static_cast<double>(i0);
            pcm16[k] = static_cast<float>(
                ((1.0 - frac) * static_cast<double>(pcm44[i0]) +
                 frac * static_cast<double>(pcm44[i1])) /
                32768.0);
          }

          // Render synchronized 24f FlashHead speech chunks completely isolated from live state
          const int total_f = std::max(1, static_cast<int>((pcm44.size() + 1763u) / 1764u));
          const int n_chunks = (total_f + 23) / 24;
          std::vector<float> roll(kW2vWin16kSamples, 0.0f);
          for (int c = 0; c < n_chunks; ++c) {
            if (!wait_for_live_speech_idle(15000)) {
              ok = false;
              live_busy = true;
              render_err = "Live speech stayed active during render_avatar_video";
              break;
            }
            const int take_f = std::min(24, total_f - c * 24);
            const std::size_t s16_off = static_cast<std::size_t>(c) * kChunkPcm16kSamples;
            std::memmove(roll.data(), roll.data() + kChunkPcm16kSamples,
                         (kW2vWin16kSamples - kChunkPcm16kSamples) * sizeof(float));
            std::fill(roll.begin() + static_cast<std::ptrdiff_t>(kW2vWin16kSamples - kChunkPcm16kSamples),
                      roll.end(), 0.0f);
            if (s16_off < pcm16.size()) {
              const std::size_t cp = std::min(kChunkPcm16kSamples, pcm16.size() - s16_off);
              std::memcpy(roll.data() + (kW2vWin16kSamples - kChunkPcm16kSamples),
                          pcm16.data() + s16_off, cp * sizeof(float));
            }
            std::vector<std::byte> chunk_rgb;
            std::string cj;
            {
              BgGpuGuard lk(st->gpu_lock);
              BusTensor bt{};
              bt.topic = "video/offscreen_pcm_16k";
              bt.dtype = DType::F32;
              bt.rank = 1;
              bt.shape = {roll.size(), 0, 0, 0};
              bt.ptr = roll.data();
              bt.byte_size = roll.size() * sizeof(float);
              bt.on_device = false;
              st->host->bus().publish(std::move(bt));

              std::ostringstream oargs;
              oargs << "{\"audio_topic\":\"video/offscreen_pcm_16k\""
                    << ",\"next_motion_topic\":\"video/offscreen_next_motion\"";
              if (!staged_scene_img.empty()) {
                oargs << ",\"image_path\":\"" << json::escape(staged_scene_img) << "\"";
              }
              if (c > 0) {
                oargs << ",\"motion_topic\":\"video/offscreen_next_motion\"";
              } else if (all_rgb.size() >= 9u * kRgbFrameBytes) {
                const std::size_t cur_f = all_rgb.size() / kRgbFrameBytes;
                BusTensor tbt{};
                tbt.topic = "video/offscreen_tail9";
                tbt.dtype = DType::FP8_E4M3;
                tbt.rank = 4;
                tbt.shape = {9, 512, 512, 3};
                tbt.ptr = all_rgb.data() + (cur_f - 9u) * kRgbFrameBytes;
                tbt.byte_size = 9u * kRgbFrameBytes;
                tbt.on_device = false;
                st->host->bus().publish(std::move(tbt));
                oargs << ",\"tail9_topic\":\"video/offscreen_tail9\"";
              }
              oargs << "}";
              if (!st->host->command(st->flashhead_id, "render_offscreen_speech_chunk", oargs.str(),
                                     &cj, &chunk_rgb, &render_err) ||
                  chunk_rgb.empty()) {
                ok = false;
                if (render_err.find("busy") != std::string::npos) live_busy = true;
                if (render_err.empty()) render_err = "FlashHead offscreen speech chunk failed";
                break;
              }
            }
            const int got_f = std::min(take_f, static_cast<int>(chunk_rgb.size() / kRgbFrameBytes));
            std::vector<std::uint8_t> seg_rgb(static_cast<std::size_t>(got_f) * kRgbFrameBytes);
            std::memcpy(seg_rgb.data(), chunk_rgb.data(), seg_rgb.size());
            if (c == 0 && !prev_tail_frame.empty()) {
              cosine_seam_blend_rgb24(prev_tail_frame.data(), seg_rgb.data(), got_f, kRgbFrameBytes, 4);
            }
            prev_tail_frame.assign(seg_rgb.end() - static_cast<std::ptrdiff_t>(kRgbFrameBytes),
                                   seg_rgb.end());
            all_rgb.insert(all_rgb.end(), seg_rgb.begin(), seg_rgb.end());
          }
          if (!ok) break;
          pcm44.resize(static_cast<std::size_t>(total_f) * 1764u, 0);
          all_pcm44.insert(all_pcm44.end(), pcm44.begin(), pcm44.end());
          ++rendered_segs;
        }
      }
      // Optional smooth return-to-rest bookend settle (24f FlashHead settle onto anchor)
      if (ok && bookend && !all_rgb.empty() && (all_rgb.size() / kRgbFrameBytes) >= 9 &&
          wait_for_live_speech_idle(15000)) {
        BgGpuGuard lk(st->gpu_lock);
        const int cur_f = static_cast<int>(all_rgb.size() / kRgbFrameBytes);
        BusTensor tbt{};
        tbt.topic = "video/forge_tail9";
        tbt.dtype = DType::FP8_E4M3;
        tbt.rank = 4;
        tbt.shape = {9, 512, 512, 3};
        tbt.ptr = all_rgb.data() + static_cast<std::size_t>(cur_f - 9) * kRgbFrameBytes;
        tbt.byte_size = 9 * kRgbFrameBytes;
        tbt.on_device = false;
        st->host->bus().publish(std::move(tbt));
        std::ostringstream sargs;
        sargs << "{\"tail9_topic\":\"video/forge_tail9\"";
        if (!staged_scene_img.empty()) {
          sargs << ",\"image_path\":\"" << json::escape(staged_scene_img) << "\"";
        }
        sargs << "}";
        std::string sj;
        std::vector<std::byte> set_rgb;
        if (st->host->command(st->flashhead_id, "render_settle_from_rgb9", sargs.str(), &sj,
                              &set_rgb) &&
            set_rgb.size() >= kRgbFrameBytes) {
          const int sf = static_cast<int>(set_rgb.size() / kRgbFrameBytes);
          const auto* sp = reinterpret_cast<const std::uint8_t*>(set_rgb.data());
          all_rgb.insert(all_rgb.end(), sp, sp + set_rgb.size());
          all_pcm44.resize(all_pcm44.size() + static_cast<std::size_t>(sf) * 1764u, 0);
        }
      }
    }
    cleanup_temp_scene();

    if (!ok || all_rgb.empty()) {
      send_json(fd, live_busy ? 503 : 500,
                "{\"ok\":false,\"error\":\"" +
                    json::escape(render_err.empty() ? "avatar video render produced no frames"
                                                    : render_err) +
                    "\"}");
      ::close(fd);
      return;
    }

    static std::atomic<std::uint64_t> av_seq{0};
    const std::uint64_t sid = av_seq.fetch_add(1, std::memory_order_relaxed);
    const std::string wav_tmp =
        "/tmp/glitter_av_" + std::to_string(::getpid()) + "_" + std::to_string(sid) + ".wav";
    const std::string out_mp4 =
        !output_path.empty()
            ? output_path
            : ("/tmp/glitter_av_" + std::to_string(::getpid()) + "_" + std::to_string(sid) + ".mp4");
    {
      std::ofstream wfs(wav_tmp, std::ios::binary);
      const std::uint32_t data_bytes = static_cast<std::uint32_t>(all_pcm44.size() * 2);
      const std::uint32_t riff_size = 36u + data_bytes;
      const std::uint16_t audio_fmt = 1, n_ch = 1, blk_align = 2, bps = 16;
      const std::uint32_t sr = 44100, byte_rate = 88200, fmt_sz = 16;
      wfs.write("RIFF", 4);
      wfs.write(reinterpret_cast<const char*>(&riff_size), 4);
      wfs.write("WAVEfmt ", 8);
      wfs.write(reinterpret_cast<const char*>(&fmt_sz), 4);
      wfs.write(reinterpret_cast<const char*>(&audio_fmt), 2);
      wfs.write(reinterpret_cast<const char*>(&n_ch), 2);
      wfs.write(reinterpret_cast<const char*>(&sr), 4);
      wfs.write(reinterpret_cast<const char*>(&byte_rate), 4);
      wfs.write(reinterpret_cast<const char*>(&blk_align), 2);
      wfs.write(reinterpret_cast<const char*>(&bps), 2);
      wfs.write("data", 4);
      wfs.write(reinterpret_cast<const char*>(&data_bytes), 4);
      wfs.write(reinterpret_cast<const char*>(all_pcm44.data()),
                static_cast<std::streamsize>(data_bytes));
    }
    const int n_frames = static_cast<int>(all_rgb.size() / kRgbFrameBytes);
    std::string enc_err;
    const bool enc_ok =
        encode_rgb24_to_mp4(all_rgb.data(), all_rgb.size(), 512, 512, 25, wav_tmp, out_mp4, &enc_err);
    std::error_code ec;
    std::filesystem::remove(wav_tmp, ec);
    if (!enc_ok) {
      send_json(fd, 500, "{\"ok\":false,\"error\":\"" + json::escape(enc_err) + "\"}");
      ::close(fd);
      return;
    }
    std::vector<std::uint8_t> mp4_bytes;
    (void)read_file_bytes(out_mp4, mp4_bytes);
    std::ostringstream resp;
    resp << "{\"ok\":true,\"engine\":\"glitter-flashhead-ltx25\",\"entity\":\""
         << json::escape(ent) << "\",\"frames\":" << n_frames
         << ",\"duration_s\":" << (static_cast<double>(n_frames) / 25.0)
         << ",\"segments\":" << rendered_segs
         << ",\"bookended\":" << (bookend ? "true" : "false")
         << ",\"path\":\"" << json::escape(out_mp4) << "\",\"bytes\":" << mp4_bytes.size()
         << ",\"data\":[{\"path\":\"" << json::escape(out_mp4) << "\"";
    if (response_format != "path" && !mp4_bytes.empty()) {
      resp << ",\"b64_json\":\"" << base64_encode_bytes(mp4_bytes.data(), mp4_bytes.size()) << "\"";
    }
    resp << "}]}";
    send_json(fd, 200, resp.str());
    ::close(fd);
    return;
  }

  if (req.method == "GET" && req.path == "/v1/live/dynamic_pack") {
    if (st->flashhead_id == kInvalidModelId) {
      send_json(fd, 503, "{\"ok\":false,\"error\":\"FlashHead Sparkle not resident\"}");
      ::close(fd);
      return;
    }
    std::string out_j, err;
    bool ok = false;
    {
      RtGpuGuard lk(st->gpu_lock);
      ok = st->host->command(st->flashhead_id, "list_dynamic_clips", "{}", &out_j, nullptr, &err);
    }
    if (!ok) {
      send_json(fd, 500, "{\"ok\":false,\"error\":\"" + json::escape(err) + "\"}");
    } else {
      send_json(fd, 200, out_j);
    }
    ::close(fd);
    return;
  }

  if (req.method == "POST" && req.path == "/v1/live/scene") {
    if (st->fh_id == kInvalidModelId && !st->has_ltx_capability()) {
      send_json(fd, 503, "{\"ok\":false,\"error\":\"VideoPresence Sparkle not loaded\"}");
      ::close(fd);
      return;
    }
    std::string scene_id, img_path, img_b64, prompt;
    bool hard_cut = (st->fh_id != st->flashhead_id);
    int ref_crf = -1;
    double carry_anchor_alpha = -1.0;
    double seed_d = -1.0;
    bool has_ref_kv_sink = false;
    bool ref_kv_sink = true;
    double ref_kv_t_pos = 0.0;
    const bool has_ref_kv_t_pos = json::get_number(body_sv, "ref_kv_t_pos", ref_kv_t_pos);
    double ref_kv_log2_bias = 0.0;
    const bool has_ref_kv_log2_bias =
        json::get_number(body_sv, "ref_kv_log2_bias", ref_kv_log2_bias);
    int ref_kv_min_step = 0;
    const bool has_ref_kv_min_step = json::get_int(body_sv, "ref_kv_min_step", ref_kv_min_step);
    int ref_kv_max_step = 7;
    const bool has_ref_kv_max_step = json::get_int(body_sv, "ref_kv_max_step", ref_kv_max_step);
    int ref_kv_skip_lat = 1;
    const bool has_ref_kv_skip_lat = json::get_int(body_sv, "ref_kv_skip_lat", ref_kv_skip_lat);
    double ref_kv_ramp_span = 0.0;
    const bool has_ref_kv_ramp_span =
        json::get_number(body_sv, "ref_kv_ramp_span", ref_kv_ramp_span);
    has_ref_kv_sink = json::get_bool(body_sv, "ref_kv_sink", ref_kv_sink);
    bool pixel_bridge_carry = false;
    const bool has_pixel_bridge_carry =
        json::get_bool(body_sv, "pixel_bridge_carry", pixel_bridge_carry);
    bool ref_kv_from_chunk0 = false;
    const bool has_ref_kv_from_chunk0 =
        json::get_bool(body_sv, "ref_kv_from_chunk0", ref_kv_from_chunk0);
    int ref_kv_cap_step = 2;
    const bool has_ref_kv_cap_step = json::get_int(body_sv, "ref_kv_cap_step", ref_kv_cap_step);
    (void)json::get_string(body_sv, "scene", scene_id);
    if (scene_id.empty()) (void)json::get_string(body_sv, "scene_id", scene_id);
    (void)json::get_string(body_sv, "image_path", img_path);
    if (img_path.empty()) (void)json::get_string(body_sv, "ref", img_path);
    (void)json::get_string(body_sv, "image_b64", img_b64);
    (void)json::get_string(body_sv, "prompt", prompt);
    const bool has_hard_cut_arg = json::get_bool(body_sv, "hard_cut", hard_cut);
    (void)json::get_int(body_sv, "ref_crf", ref_crf);
    (void)json::get_number(body_sv, "carry_anchor_alpha", carry_anchor_alpha);
    (void)json::get_number(body_sv, "seed", seed_d);

    // Returning to Studio ("studio"/"default"/"reset"): smoothly switch back to FlashHead studio
    // desk and release ephemeral on-demand LTX-2.5 back to 0 GiB!
    if ((scene_id == "studio" || scene_id == "default" || scene_id == "reset" ||
         scene_id == "presence") &&
        prompt.empty() && img_path.empty() && img_b64.empty() &&
        st->flashhead_id != kInvalidModelId &&
        (st->fh_id != st->flashhead_id || st->holding_dream_loop)) {
      st->dream_req_seq.fetch_add(1, std::memory_order_acq_rel);
      std::string out_j, err;
      bool ok = false;
      {
        RtGpuGuard lk(st->gpu_lock);
        ok = st->return_to_flashhead_seamless_locked(/*use_tail9_glide=*/false, &out_j, &err);
      }
      if (!ok) {
        send_json(fd, 400, "{\"ok\":false,\"error\":\"" + json::escape(err) + "\"}");
      } else {
        send_json(fd, 200,
                  "{\"ok\":true,\"scene\":\"studio\",\"active_video_engine\":\"flashhead\","
                  "\"chunk_frames\":" + std::to_string(st->video_chunk_frames) + "}");
      }
      ::close(fd);
      return;
    }

    // Allow arbitrary free-text mid-scene prompt updates on live LTX-2.5!
    const bool target_is_ltx = (st->ltx23_id != kInvalidModelId && st->fh_id == st->ltx23_id) ||
                               (!prompt.empty() && st->has_ltx_capability() &&
                                scene_id != "studio" && scene_id != "default" && scene_id != "reset");
    std::string resolved_prompt_key = prompt;
    if (target_is_ltx && !resolved_prompt_key.empty()) {
      std::string enc_key, enc_tj, enc_err;
      if (st->ensure_free_text_ltx_prompt_unlocked(resolved_prompt_key, "", enc_key, &enc_tj,
                                                   &enc_err) &&
          !enc_key.empty()) {
        resolved_prompt_key = enc_key;
      }
    }
    if (!has_hard_cut_arg && target_is_ltx && img_path.empty() && img_b64.empty() && !prompt.empty()) {
      // Mid-stream direction/prompt update without swapping keyframe: keep continuous motion carry!
      hard_cut = false;
    }

    std::string temp_scene_png;
    if (img_path.empty() && !img_b64.empty()) {
      std::vector<std::uint8_t> bytes;
      if (base64_decode_bytes(img_b64, bytes) && !bytes.empty()) {
        static std::atomic<std::uint64_t> sc_b64_seq{0};
        temp_scene_png = "/tmp/glitter_live_scene_" + std::to_string(::getpid()) + "_" +
                         std::to_string(sc_b64_seq.fetch_add(1, std::memory_order_relaxed)) + ".png";
        std::ofstream ofs(temp_scene_png, std::ios::binary);
        ofs.write(reinterpret_cast<const char*>(bytes.data()),
                  static_cast<std::streamsize>(bytes.size()));
        img_path = temp_scene_png;
      }
    }
    if (img_path.empty() && img_b64.empty() && !scene_id.empty() && scene_id != "studio" &&
        scene_id != "default" && scene_id != "reset") {
      std::lock_guard<std::mutex> slk(st->scene_mu);
      const std::string key = st->entity + ":" + scene_id;
      auto it = st->compiled_scenes.find(key);
      if (it != st->compiled_scenes.end()) img_path = it->second;
      else if (!st->scene_cache_dir.empty()) {
        const std::string cand = st->scene_cache_dir + "/" + st->entity + "_" + scene_id + ".png";
        if (std::filesystem::exists(cand)) img_path = cand;
      }
    }

    std::string out_j, err;
    bool ok = false;
    if (target_is_ltx) {
      (void)st->ensure_ltx_live_resident_bg_unlocked(&err);
    }
    {
      RtGpuGuard lk(st->gpu_lock);
      ModelId target_scene_id = st->fh_id;
      if (target_is_ltx) {
        if (!st->ensure_ltx_live_resident_locked(&err)) {
          target_scene_id = kInvalidModelId;
        } else {
          target_scene_id = st->ltx23_id;
          if (!resolved_prompt_key.empty()) {
            resolved_prompt_key =
                st->resolve_ltx_prompt_locked(st->ltx23_id, resolved_prompt_key, "", false);
          }
        }
      }
      if (target_scene_id != kInvalidModelId) {
        std::ostringstream sargs;
        sargs << "{\"hard_cut\":" << (hard_cut ? "true" : "false");
        if (!scene_id.empty()) sargs << ",\"scene\":\"" << json::escape(scene_id) << "\"";
        if (!img_path.empty()) sargs << ",\"image_path\":\"" << json::escape(img_path) << "\"";
        if (!img_b64.empty()) sargs << ",\"image_b64\":\"" << json::escape(img_b64) << "\"";
        if (!resolved_prompt_key.empty())
          sargs << ",\"prompt\":\"" << json::escape(resolved_prompt_key) << "\"";
        if (ref_crf >= 0) sargs << ",\"ref_crf\":" << ref_crf;
        if (carry_anchor_alpha >= 0.0) sargs << ",\"carry_anchor_alpha\":" << carry_anchor_alpha;
        if (has_ref_kv_sink) sargs << ",\"ref_kv_sink\":" << (ref_kv_sink ? "true" : "false");
        if (has_ref_kv_t_pos) sargs << ",\"ref_kv_t_pos\":" << ref_kv_t_pos;
        if (has_ref_kv_log2_bias) sargs << ",\"ref_kv_log2_bias\":" << ref_kv_log2_bias;
        if (has_ref_kv_min_step) sargs << ",\"ref_kv_min_step\":" << ref_kv_min_step;
        if (has_ref_kv_max_step) sargs << ",\"ref_kv_max_step\":" << ref_kv_max_step;
        if (has_ref_kv_skip_lat) sargs << ",\"ref_kv_skip_lat\":" << ref_kv_skip_lat;
        if (has_ref_kv_ramp_span) sargs << ",\"ref_kv_ramp_span\":" << ref_kv_ramp_span;
        if (has_pixel_bridge_carry)
          sargs << ",\"pixel_bridge_carry\":" << (pixel_bridge_carry ? "true" : "false");
        if (has_ref_kv_from_chunk0)
          sargs << ",\"ref_kv_from_chunk0\":" << (ref_kv_from_chunk0 ? "true" : "false");
        if (has_ref_kv_cap_step) sargs << ",\"ref_kv_cap_step\":" << ref_kv_cap_step;
        if (seed_d >= 0.0) sargs << ",\"seed\":" << static_cast<std::uint64_t>(seed_d);
        sargs << "}";

        ok = st->host->command(target_scene_id, "set_scene", sargs.str(), &out_j, nullptr, &err);
        if (ok) {
          if (target_is_ltx && st->fh_id != st->ltx23_id) {
            st->activate_video_engine_locked(st->ltx_arch);
          }
          if (!scene_id.empty()) st->active_scene = scene_id;
          if (hard_cut) {
            st->clear_sent_history();
            std::fill(st->rolling_w2v_16k.begin(), st->rolling_w2v_16k.end(), 0.0f);
          } else {
            st->discard_unsent_idle_slices();
          }
          st->refresh_telemetry_locked();
        }
      }
    }
    if (!temp_scene_png.empty()) {
      std::error_code ec;
      std::filesystem::remove(temp_scene_png, ec);
    }
    std::fprintf(stderr, "[glitter-scene] /v1/live/scene scene='%s' ok=%d engine=%s err='%s'\n",
                 scene_id.c_str(), ok ? 1 : 0, st->video_arch.c_str(), err.c_str());
    if (!ok) {
      send_json(fd, 400, "{\"ok\":false,\"error\":\"" + json::escape(err) + "\"}");
    } else {
      send_json(fd, 200, out_j);
    }
    ::close(fd);
    return;
  }

  if (req.method == "POST" && req.path == "/v1/videos/generations") {
    std::string engine_req;
    (void)json::get_string(body_sv, "engine", engine_req);
    const bool use_ltx = st->has_ltx_capability() && (engine_req != "wan_motion");
    if (use_ltx) {
      std::string prompt, ltx_prompt, first_frame, last_frame, img_b64, last_b64;
      std::string wav_path, script, ent = st->entity, output_path, response_format = "b64_json";
      double duration_s = 4.0;
      int seed_i = 42;
      int width = 512, height = 512;
      bool no_ref = false;
      std::vector<std::string> references;
      (void)json::get_string(body_sv, "prompt", prompt);
      (void)json::get_string(body_sv, "ltx_prompt", ltx_prompt);
      (void)json::get_string(body_sv, "first_frame_path", first_frame);
      if (first_frame.empty()) (void)json::get_string(body_sv, "first_frame", first_frame);
      if (first_frame.empty()) (void)json::get_string(body_sv, "image_path", first_frame);
      (void)json::get_string(body_sv, "last_frame_path", last_frame);
      if (last_frame.empty()) (void)json::get_string(body_sv, "last_frame", last_frame);
      (void)json::get_string(body_sv, "image", img_b64);
      if (img_b64.empty()) (void)json::get_string(body_sv, "image_b64", img_b64);
      (void)json::get_string(body_sv, "last_frame_b64", last_b64);
      (void)json::get_string(body_sv, "wav_path", wav_path);
      (void)json::get_string(body_sv, "script", script);
      (void)json::get_string(body_sv, "entity", ent);
      (void)json::get_string(body_sv, "output_path", output_path);
      (void)json::get_string(body_sv, "response_format", response_format);
      (void)json::get_number(body_sv, "duration", duration_s);
      (void)json::get_number(body_sv, "duration_secs", duration_s);
      (void)json::get_int(body_sv, "seed", seed_i);
      (void)json::get_int(body_sv, "width", width);
      (void)json::get_int(body_sv, "height", height);
      (void)json::get_bool(body_sv, "no_ref", no_ref);
      (void)parse_json_string_array(body_sv, "references", references);

      static std::atomic<std::uint64_t> vid_seq{0};
      const std::uint64_t sid = vid_seq.fetch_add(1, std::memory_order_relaxed);
      std::vector<std::string> temp_files;
      auto materialize_img = [&](const std::string& raw, const char* tag) -> std::string {
        if (raw.empty()) return {};
        if (raw.rfind("data:", 0) == 0 || raw.size() > 512) {
          std::vector<std::uint8_t> bytes;
          if (!base64_decode_bytes(raw, bytes)) return {};
          const std::string p = "/tmp/glitter_vg_" + std::to_string(::getpid()) + "_" +
                                std::to_string(sid) + "_" + tag + ".png";
          std::ofstream ofs(p, std::ios::binary);
          ofs.write(reinterpret_cast<const char*>(bytes.data()),
                    static_cast<std::streamsize>(bytes.size()));
          temp_files.push_back(p);
          return p;
        }
        return raw;
      };
      if (first_frame.empty() && !img_b64.empty()) first_frame = materialize_img(img_b64, "f0");
      if (!last_frame.empty() && (last_frame.rfind("data:", 0) == 0 || last_frame.size() > 512)) {
        last_frame = materialize_img(last_frame, "f1");
      } else if (last_frame.empty() && !last_b64.empty()) {
        last_frame = materialize_img(last_b64, "f1");
      }

      // Stage 1: If references provided without an explicit first_frame, synthesize a
      // reference-consistent keyframe via Qwen-Image-2.1-Turbo!
      std::string keyframe_path;
      if (first_frame.empty() && !references.empty() && st->has_image_gen_capability() &&
          !prompt.empty()) {
        std::vector<std::string> ref_paths;
        for (std::size_t ri = 0; ri < references.size(); ++ri) {
          std::string rp = materialize_img(references[ri], ("ref" + std::to_string(ri)).c_str());
          if (!rp.empty()) ref_paths.push_back(std::move(rp));
        }
        if (!ref_paths.empty()) {
          keyframe_path = "/tmp/glitter_vg_kf_" + std::to_string(::getpid()) + "_" +
                          std::to_string(sid) + ".png";
          std::ostringstream ij;
          ij << "{\"prompt\":\"" << json::escape(prompt) << "\",\"width\":512,\"height\":512"
             << ",\"resolution\":512,\"seed\":" << seed_i
             << ",\"response_format\":\"path\",\"output_path\":\"" << json::escape(keyframe_path)
             << "\",\"image_path\":\"" << json::escape(ref_paths[0]) << "\",\"image_paths\":[";
          for (std::size_t ri = 0; ri < ref_paths.size(); ++ri) {
            if (ri > 0) ij << ",";
            ij << "\"" << json::escape(ref_paths[ri]) << "\"";
          }
          ij << "]}";
          std::string ig_j, ig_err;
          if (st->run_image_sparkle_command("edit", ij.str(), &ig_j, &ig_err)) {
            first_frame = keyframe_path;
            temp_files.push_back(keyframe_path);
          }
        }
      }

      // Optional Drama 3 speech synthesis when `script` is passed without `wav_path`
      if (wav_path.empty() && !script.empty() && st->drama_id != kInvalidModelId) {
        // Wait briefly for any active live speech turn to finish so Drama 3 stays isolated.
        for (int w = 0; w < 400 && !g_stop_server.load(); ++w) {
          if (!st->speech_active_atomic.load(std::memory_order_acquire) &&
              st->speak_pending.load(std::memory_order_acquire) == 0) {
            break;
          }
          std::this_thread::sleep_for(std::chrono::milliseconds(25));
        }
        std::string dj, derr;
        std::vector<std::byte> wav_bytes;
        bool dok = false;
        if (!st->speech_active_atomic.load(std::memory_order_acquire) &&
            st->speak_pending.load(std::memory_order_acquire) == 0) {
          BgGpuGuard lk(st->gpu_lock);
          dok = st->host->command(
              st->drama_id, "synth_wav",
              "{\"text\":\"" + json::escape(script) + "\",\"entity\":\"" + json::escape(ent) +
                  "\",\"record_history\":false}",
              &dj, &wav_bytes, &derr);
        }
        if (dok && !wav_bytes.empty()) {
          wav_path = "/tmp/glitter_vg_aud_" + std::to_string(::getpid()) + "_" +
                     std::to_string(sid) + ".wav";
          std::ofstream ofs(wav_path, std::ios::binary);
          ofs.write(reinterpret_cast<const char*>(wav_bytes.data()),
                    static_cast<std::streamsize>(wav_bytes.size()));
          temp_files.push_back(wav_path);
        }
      }

      const std::string out_rgb = "/tmp/glitter_vg_out_" + std::to_string(::getpid()) + "_" +
                                  std::to_string(sid) + ".rgb";
      temp_files.push_back(out_rgb);
      const std::string out_mp4 =
          !output_path.empty()
              ? output_path
              : ("/tmp/glitter_vg_out_" + std::to_string(::getpid()) + "_" + std::to_string(sid) +
                 ".mp4");

      // Stage 1.5: Encode free-text prompt via native Gemma-4-12B + LTX-2.5 connectors BEFORE
      // swapping in dormant 11.3 GiB LTX-2.5 DiT so peak GPU RAM stays <= 11.8 GiB!
      std::string prompt_req_for_ltx = !ltx_prompt.empty() ? ltx_prompt : prompt;
      if (!prompt_req_for_ltx.empty()) {
        std::string enc_key, enc_tj, enc_err;
        if (st->ensure_free_text_ltx_prompt_unlocked(prompt_req_for_ltx, "", enc_key, &enc_tj,
                                                     &enc_err) &&
            !enc_key.empty()) {
          prompt_req_for_ltx = enc_key;
        } else if (!enc_err.empty()) {
          std::fprintf(stderr, "[glitter-ltx25-enc] prompt encode fallback: %s\n", enc_err.c_str());
        }
      }

      std::string render_j, err;
      bool ok = false;
      {
        st->note_media_activity_and_cancel_ple_promote();
        BgMediaGpuGuard lk(st->gpu_lock);
        LiveEngineState::LtxLease ltx_lease;
        if (st->acquire_ltx_locked(ltx_lease, &err)) {
          const std::string eff_prompt =
              st->resolve_ltx_prompt_locked(ltx_lease.id, prompt_req_for_ltx, "", false);
          std::ostringstream rv;
          rv << "{\"out_rgb\":\"" << json::escape(out_rgb) << "\",\"duration\":" << duration_s
             << ",\"seed\":" << seed_i
             << ",\"no_ref\":" << ((no_ref || first_frame.empty()) ? "true" : "false")
             << ",\"restore_config\":" << (ltx_lease.swapped ? "false" : "true");
          if (!eff_prompt.empty()) rv << ",\"prompt\":\"" << json::escape(eff_prompt) << "\"";
          if (!first_frame.empty()) rv << ",\"ref\":\"" << json::escape(first_frame) << "\"";
          if (!last_frame.empty()) rv << ",\"last_frame\":\"" << json::escape(last_frame) << "\"";
          if (!wav_path.empty()) rv << ",\"wav\":\"" << json::escape(wav_path) << "\"";
          rv << "}";
          ok = st->host->command(ltx_lease.id, "render_video", rv.str(), &render_j, nullptr, &err);
          ltx_lease.release();
          st->refresh_telemetry_locked();
        }
      }

      std::vector<std::uint8_t> raw_rgb;
      if (ok && read_file_bytes(out_rgb, raw_rgb)) {
        ok = encode_rgb24_to_mp4(raw_rgb.data(), raw_rgb.size(), 512, 512, 25, wav_path, out_mp4,
                                 &err);
      } else if (ok) {
        ok = false;
        err = "LTX-2.x render_video produced empty RGB output";
      }

      std::error_code ec;
      for (const auto& tf : temp_files) std::filesystem::remove(tf, ec);

      if (!ok) {
        send_json(fd, 400, "{\"ok\":false,\"error\":\"" + json::escape(err) + "\"}");
      } else {
        std::vector<std::uint8_t> mp4_bytes;
        (void)read_file_bytes(out_mp4, mp4_bytes);
        const int n_frames = static_cast<int>(raw_rgb.size() / kRgbFrameBytes);
        std::ostringstream resp;
        resp << "{\"ok\":true,\"model\":\"ltx25\",\"path\":\"" << json::escape(out_mp4)
             << "\",\"frames\":" << n_frames
             << ",\"duration_s\":" << (static_cast<double>(n_frames) / 25.0)
             << ",\"width\":512,\"height\":512,\"fps\":25,\"bytes\":" << mp4_bytes.size()
             << ",\"data\":[{\"path\":\"" << json::escape(out_mp4) << "\"";
        if (response_format != "path" && !mp4_bytes.empty()) {
          resp << ",\"b64_json\":\"" << base64_encode_bytes(mp4_bytes.data(), mp4_bytes.size())
               << "\"";
        }
        resp << "}]}";
        send_json(fd, 200, resp.str());
      }
      ::close(fd);
      return;
    }

    if (st->video_gen_id == kInvalidModelId) {
      send_json(fd, 503, "{\"ok\":false,\"error\":\"No Video Sparkle (ltx25 or wan_motion) loaded\"}");
      ::close(fd);
      return;
    }
    std::string out_j, err;
    bool ok = false;
    {
      BgGpuGuard lk(st->gpu_lock);
      ok = st->host->command(st->video_gen_id, "generate", body_sv, &out_j, nullptr, &err);
    }
    if (!ok) {
      send_json(fd, 400, "{\"ok\":false,\"error\":\"" + json::escape(err) + "\"}");
    } else {
      send_json(fd, 200, out_j);
    }
    ::close(fd);
    return;
  }

  if (req.method == "GET" && req.path == "/v1/limits") {
    std::ostringstream oss;
    oss << "{\"ok\":true,\"runtime\":\"glitter-sm121-sparkles\",\"max_prompt_tokens\":8192,"
        << "\"max_questions\":32,\"llm_arch\":\"" << json::escape(st->llm_arch)
        << "\",\"llm_model\":\"" << json::escape(st->llm_model)
        << "\",\"llm_max_ctx\":" << st->llm_max_ctx
        << ",\"inkling_max_ctx\":" << st->llm_max_ctx << "}";
    send_json(fd, 200, oss.str());
    ::close(fd);
    return;
  }

  if (req.method == "GET" && req.path == "/v1/live/next_chunk") {
    // A Spark that has no avatar yet has nothing to stream; say so rather than block.
    if (st->fh_id != kInvalidModelId && st->avail_entities_json == "[]" &&
        st->mode != "voice_only") {
      send_json(fd, 503, "{\"ok\":false,\"error\":\"no_avatar_loaded\"}");
      ::close(fd);
      return;
    }
    int max_bg_wait_ms = 0;
    int speech_fg_slice_ms = 0;
    int buffered_frames = -1;
    const std::string buf_str = query_param(req.query, "buffered_frames");
    if (!buf_str.empty()) {
      buffered_frames = std::atoi(buf_str.c_str());
      const bool speaking_now = st->speech_active_atomic.load(std::memory_order_acquire) ||
                                st->speak_pending.load(std::memory_order_acquire) > 0;
      // Keep >= 400 ms (10 frames) guaranteed safety margin against Inkling prefill yields +
      // 105 ms LTX-VAE decode, while letting warm Inkling prefill (<=420 ms) finish uninterrupted
      // when the gateway holds its full idle cushion. Never delay a freshly staged scene cut or
      // push LTX-2.5 (64f chunks with ~340 ms/chunk headroom) below real-time 25 fps!
      const bool has_pending_scene_cut =
          (st->next_transition_ms.load(std::memory_order_acquire) > 0);
      if (has_pending_scene_cut) {
        max_bg_wait_ms = 0;
      } else if (!speaking_now && st->video_chunk_frames >= 32) {
        if (buffered_frames >= st->video_chunk_frames + 12) {
          max_bg_wait_ms = std::min(120, (buffered_frames - (st->video_chunk_frames + 10)) * 20);
        }
      } else if (!speaking_now && buffered_frames >= 11) {
        max_bg_wait_ms = std::min(420, (buffered_frames - 10) * 35);
      } else if (speaking_now && st->speech_chunk0_done.load(std::memory_order_acquire) &&
                 st->gpu_lock.has_fg_llm_active_or_waiting()) {
        if (st->video_chunk_frames >= 48) {
          // Live LTX-2.5 (48-64f chunks): never gate SparkQwen on `buffered_frames > 64` (which
          // Gateway rarely exceeds during Drama 3 + LTX!). Give generous pre-chunk slices above 28f
          // and a guaranteed 40 ms floor below so Bank-0 LLM never starves across chunk boundaries!
          const int min_buf = st->pending_texts_atomic.load(std::memory_order_acquire) ? 34 : 28;
          if (buffered_frames > min_buf) {
            speech_fg_slice_ms = std::min(220, 40 + (buffered_frames - min_buf) * 18);
          } else {
            speech_fg_slice_ms = 40;
          }
        } else {
          // Steady 60%-duty FlashHead speech chunk takes ~640 ms (16f); a long coalesced Segment 2
          // prefill chunk can take ~920 ms (23f). Reserve >= 24f (960 ms) when steady and >= 32f
          // whenever another segment is queued (`pending_texts_atomic`) so Segment 2 never stalls!
          const int base_min = (st->video_chunk_frames >= 32) ? st->video_chunk_frames : 24;
          const int min_buf = st->pending_texts_atomic.load(std::memory_order_acquire)
                                  ? std::max(base_min + 8, 32)
                                  : base_min;
          if (buffered_frames > min_buf) {
            speech_fg_slice_ms = std::min(240, (buffered_frames - min_buf) * 36);
          }
        }
      }
    }
    std::vector<std::byte> sal1;
    std::string clip, mood, err;
    if (!st->produce_next_sal1_chunk(sal1, clip, mood, &err, max_bg_wait_ms, buffered_frames,
                                     speech_fg_slice_ms)) {
      send_json(fd, 500, "{\"ok\":false,\"error\":\"" + json::escape(err) + "\"}");
    } else {
      const std::uint64_t cur_sg = st->scene_gen.load(std::memory_order_acquire);
      const int trans_ms = st->next_transition_ms.exchange(0, std::memory_order_acq_rel);
      send_http(fd, 200, "OK", "application/octet-stream", sal1.data(), sal1.size(),
                {{"x-sparklive-clip", clip},
                 {"x-sparklive-mood", mood},
                 {"x-sparklive-scene-gen", std::to_string(cur_sg)},
                 {"x-sparklive-chunk-frames", std::to_string(st->video_chunk_frames)},
                 {"x-sparklive-live-world", st->live_world_active ? "1" : "0"},
                 {"x-sparklive-transition-ms", std::to_string(trans_ms)}});
    }
    ::close(fd);
    return;
  }

  if (req.method == "POST" && req.path == "/v1/live/preset") {
    LiveEngineState::SpeakPendingGuard speak_guard(st, true);
    RtGpuGuard lk(st->gpu_lock);
    std::string pid, ent = st->entity, mood = st->mood;
    (void)json::get_string(body_sv, "id", pid);
    (void)json::get_string(body_sv, "entity", ent);
    (void)json::get_string(body_sv, "mood", mood);

    if (!ent.empty() && ent != st->entity) {
      st->entity = ent;
      if (st->fh_id != kInvalidModelId) {
        (void)st->host->command(st->fh_id, "switch_entity",
                                "{\"entity\":\"" + json::escape(ent) + "\",\"mood\":\"" +
                                    json::escape(mood) + "\"}");
      }
    }
    if (!mood.empty() && mood != st->mood) {
      st->mood = mood;
      if (st->fh_id != kInvalidModelId) {
        (void)st->host->command(st->fh_id, "direct", "{\"mood\":\"" + json::escape(mood) + "\"}");
      }
    }

    // Fast path: cached preset WAV (<5 ms ack, 0% Drama 3 duty!)
    const std::string safe_id = sanitize_preset_id(pid);
    if (!st->preset_dir.empty() && !safe_id.empty()) {
      std::vector<std::byte> wav_raw;
      const std::string wav_path = st->preset_dir + "/" + safe_id + ".wav";
      if (read_file_bytes(wav_path, wav_raw)) {
        std::vector<float> pcm;
        std::uint32_t sr = kPcm44Rate;
        std::string derr;
        if (decode_wav_mono_f32(wav_raw.data(), wav_raw.size(), pcm, &sr, &derr)) {
          if (sr != kPcm44Rate) pcm = resample_linear(pcm.data(), pcm.size(), sr, kPcm44Rate);
          st->pending_texts.clear();
          st->pending_pcm_44k.clear();
          st->drama_speaking = false;
          st->live_segment_continued_ = false;
          if (st->drama_id != kInvalidModelId) (void)st->host->command(st->drama_id, "barge_in", "{}");
          st->pending_pcm_44k.insert(st->pending_pcm_44k.end(), pcm.begin(), pcm.end());
          st->settle_chunks_left = 1;
          st->speech_was_active = true;
          st->speech_active_atomic.store(true, std::memory_order_release);
          st->speech_chunk0_done.store(false, std::memory_order_release);
          const std::size_t chunks = std::max<std::size_t>(
              1, (pcm.size() + st->chunk_pcm44_samples - 1) / st->chunk_pcm44_samples);
          st->refresh_telemetry_locked();
          send_json(fd, 200, "{\"ok\":true,\"cached_wav\":true,\"chunks_queued\":" +
                                 std::to_string(chunks) + "}");
          ::close(fd);
          return;
        }
      }
    }

    // Live Drama 3 fallback if cached preset WAV doesn't exist
    const std::string text = preset_text_for(pid, st->entity);
    if (st->drama_id == kInvalidModelId) {
      send_json(fd, 500, "{\"ok\":false,\"error\":\"Drama3 Sparkle not loaded\"}");
      ::close(fd);
      return;
    }
    st->barge_epoch.fetch_add(1, std::memory_order_release);
    st->speech_chunk0_done.store(false, std::memory_order_release);
    st->gpu_lock.wake_waiters();
    st->pending_texts.clear();
    st->pending_pcm_44k.clear();
    st->pending_pcm_44k.insert(st->pending_pcm_44k.end(), kLeadInPcm44Samples, 0.0f);
    for (auto& seg : split_speech_segments(text)) {
      LiveEngineState::QueuedSpeechSeg item;
      item.text = std::move(seg);
      st->pending_texts.push_back(std::move(item));
    }
    std::string out_j, err;
    if (!st->start_next_segment_locked(&out_j, &err)) {
      send_json(fd, 500, "{\"ok\":false,\"error\":\"" + json::escape(err) + "\"}");
      ::close(fd);
      return;
    }
    st->speech_active_atomic.store(true, std::memory_order_release);
    st->refresh_telemetry_locked();
    send_json(fd, 200, out_j);
    ::close(fd);
    return;
  }

  if (req.method == "POST" && req.path == "/v1/live/warm_voice_registers") {
    if (st->drama_id == kInvalidModelId) {
      send_json(fd, 500, "{\"ok\":false,\"error\":\"Drama3 Sparkle not loaded\"}");
      ::close(fd);
      return;
    }
    std::string ent = st->entity;
    (void)json::get_string(body_sv, "entity", ent);
    std::string out_j, err;
    bool ok = false;
    {
      RtGpuGuard lk(st->gpu_lock);
      ok = st->host->command(st->drama_id, "warm_registers",
                             "{\"entity\":\"" + json::escape(ent) + "\"}", &out_j, nullptr, &err);
      if (ok) st->refresh_telemetry_locked();
    }
    if (!ok) {
      send_json(fd, 500, "{\"ok\":false,\"error\":\"" + json::escape(err) + "\"}");
    } else {
      send_json(fd, 200, out_j);
    }
    ::close(fd);
    return;
  }

  if (req.method == "POST" && req.path == "/v1/live/speak") {
    std::string text, ent, mood, gesture, voice_reg, extra_refs;
    bool queue = false, continue_conv = false, reset_conv = false;
    double temperature = 0.0, top_p = 0.0, cfg_gamma = 0.0;
    double tower_temp = 0.0, tower_top_p = 0.0;
    int top_k = -1;
    (void)json::get_string(body_sv, "entity", ent);
    (void)json::get_string(body_sv, "mood", mood);
    (void)json::get_string(body_sv, "gesture", gesture);
    if (!json::get_string(body_sv, "voice_register", voice_reg)) {
      (void)json::get_string(body_sv, "register", voice_reg);
    }
    (void)json::get_string(body_sv, "extra_refs", extra_refs);
    (void)json::get_string(body_sv, "text", text);
    (void)json::get_bool(body_sv, "queue", queue);
    (void)json::get_bool(body_sv, "continue_conversation", continue_conv);
    (void)json::get_bool(body_sv, "reset_conversation", reset_conv);
    (void)json::get_number(body_sv, "temperature", temperature);
    (void)json::get_number(body_sv, "top_p", top_p);
    (void)json::get_int(body_sv, "top_k", top_k);
    if (!json::get_number(body_sv, "tower_temperature", tower_temp)) {
      (void)json::get_number(body_sv, "tower_temp", tower_temp);
    }
    (void)json::get_number(body_sv, "tower_top_p", tower_top_p);
    (void)json::get_number(body_sv, "cfg_gamma", cfg_gamma);

    if (text.empty()) {
      send_json(fd, 400, "{\"ok\":false,\"error\":\"missing text\"}");
      ::close(fd);
      return;
    }
    if (st->drama_id == kInvalidModelId) {
      send_json(fd, 500, "{\"ok\":false,\"error\":\"Drama3 Sparkle not loaded\"}");
      ::close(fd);
      return;
    }

    const bool cold_speak_onset = !queue || !st->speech_active_atomic.load(std::memory_order_acquire);
    LiveEngineState::SpeakPendingGuard speak_guard(st, cold_speak_onset);
    if (!cold_speak_onset) st->notify_urgent_live_work();
    RtGpuGuard lk(st->gpu_lock);
    if (ent.empty()) ent = st->entity;

    const bool same_entity = (ent.empty() || ent == st->entity);
    if (!same_entity) {
      st->entity = ent;
      if (st->fh_id != kInvalidModelId) {
        (void)st->host->command(st->fh_id, "switch_entity",
                                "{\"entity\":\"" + json::escape(ent) + "\",\"mood\":\"" +
                                    json::escape(mood.empty() ? st->mood : mood) + "\"}");
      }
    }
    if ((!mood.empty() || !gesture.empty()) && st->fh_id != kInvalidModelId) {
      std::ostringstream da;
      da << "{\"from_speak\":true";
      if (!mood.empty()) da << ",\"mood\":\"" << json::escape(mood) << "\"";
      if (!gesture.empty()) da << ",\"gesture\":\"" << json::escape(gesture) << "\"";
      da << "}";
      std::string fh_resp;
      if (st->host->command(st->fh_id, "direct", da.str(), &fh_resp)) {
        std::string canon;
        if (json::get_string(fh_resp, "mood", canon) && !canon.empty()) st->mood = canon;
      }
    }

    auto segs = split_speech_segments(text);
    if (segs.empty()) segs.push_back(text);

    const bool currently_speaking =
        st->drama_speaking || !st->pending_pcm_44k.empty() || !st->pending_texts.empty();
    if (queue && same_entity && currently_speaking) {
      for (std::size_t si = 0; si < segs.size(); ++si) {
        const bool seg_reset = (si == 0) && reset_conv;
        const bool seg_cont = seg_reset ? false : ((si > 0) || continue_conv);
        st->pending_texts.push_back(LiveEngineState::QueuedSpeechSeg{
            std::move(segs[si]), voice_reg, temperature, top_p, cfg_gamma, top_k, tower_temp,
            tower_top_p, seg_cont, /*record_history=*/seg_cont, seg_reset, extra_refs});
      }
      st->pending_texts_atomic.store(!st->pending_texts.empty(), std::memory_order_release);
      st->settle_chunks_left = 1;
      st->apply_markup_locked(text, gesture.empty());
      st->refresh_telemetry_locked();
      send_json(fd, 200,
                "{\"ok\":true,\"queued\":true,\"voice_register\":\"" + json::escape(voice_reg) +
                    "\",\"tts_ms\":0.0,\"prefill_ms\":0.0,\"chunks_queued\":" +
                    std::to_string(st->pending_texts.size()) + ",\"director\":" +
                    st->direction_json_locked() + "}");
      ::close(fd);
      return;
    }

    st->barge_epoch.fetch_add(1, std::memory_order_release);
    st->speech_chunk0_done.store(false, std::memory_order_release);
    st->gpu_lock.wake_waiters();
    st->pending_texts.clear();
    st->pending_pcm_44k.clear();
    st->live_segment_continued_ = false;
    st->append_room_air_locked(kLeadInPcm44Samples);
    for (std::size_t si = 0; si < segs.size(); ++si) {
      const bool seg_reset = (si == 0) && (reset_conv || !continue_conv);
      const bool seg_cont = seg_reset ? false : ((si > 0) || continue_conv);
      st->pending_texts.push_back(LiveEngineState::QueuedSpeechSeg{
          std::move(segs[si]), voice_reg, temperature, top_p, cfg_gamma, top_k, tower_temp,
          tower_top_p, seg_cont, /*record_history=*/seg_cont || (segs.size() > 1), seg_reset,
          extra_refs});
    }

    std::string out_j, err;
    if (!st->start_next_segment_locked(&out_j, &err)) {
      send_json(fd, 500, "{\"ok\":false,\"error\":\"" + json::escape(err) + "\"}");
      ::close(fd);
      return;
    }
    // Mark speech_active_atomic immediately so SparkScore / warm / embeddings NEVER sneak
    // into the window between /v1/live/speak returning and Chunk 0 finishing Drama 3!
    st->speech_active_atomic.store(true, std::memory_order_release);
    double p_ms = 0.0;
    bool prefix_hit = false;
    std::string used_voice_key;
    (void)json::get_number(out_j, "prefill_ms", p_ms);
    (void)json::get_bool(out_j, "prefix_cache_hit", prefix_hit);
    (void)json::get_string(out_j, "voice_key", used_voice_key);
    st->refresh_telemetry_locked();
    std::ostringstream resp;
    resp << "{\"ok\":true,\"entity\":\"" << json::escape(st->entity)
         << "\",\"voice_register\":\"" << json::escape(voice_reg)
         << "\",\"voice_key\":\"" << json::escape(used_voice_key)
         << "\",\"prefix_cache_hit\":" << (prefix_hit ? "true" : "false")
         << ",\"tts_ms\":" << p_ms << ",\"prefill_ms\":" << p_ms
         << ",\"chunks_queued\":" << (1 + st->pending_texts.size())
         << ",\"director\":" << st->direction_json_locked() << "}";
    send_json(fd, 200, resp.str());
    ::close(fd);
    return;
  }

  if (req.method == "POST" && req.path == "/v1/live/play_pcm") {
    const std::string q_ent = query_param(req.query, "entity");
    const std::string q_mood = query_param(req.query, "mood");
    const std::string q_gesture = query_param(req.query, "gesture");
    const std::string q_sr = query_param(req.query, "sample_rate");
    const std::string q_queue = query_param(req.query, "queue", "false");
    const std::string q_if_idle = query_param(req.query, "if_idle", "false");
    const std::string q_settle = query_param(req.query, "settle", "true");
    const std::string q_trim = query_param(req.query, "trim_silence", "true");
    const bool queue = (q_queue == "true" || q_queue == "1");
    const bool if_idle = (q_if_idle == "true" || q_if_idle == "1");
    const bool want_settle = !(q_settle == "false" || q_settle == "0");
    const bool want_trim = !(q_trim == "false" || q_trim == "0");
    if (if_idle && st->speech_active_atomic.load(std::memory_order_acquire)) {
      send_json(fd, 200, "{\"ok\":true,\"skipped\":\"already_speaking\"}");
      ::close(fd);
      return;
    }
    st->notify_urgent_live_work();
    RtGpuGuard lk(st->gpu_lock);
    if (if_idle && (st->drama_speaking || !st->pending_texts.empty())) {
      send_json(fd, 200, "{\"ok\":true,\"skipped\":\"already_speaking\"}");
      ::close(fd);
      return;
    }
    std::uint32_t sr = q_sr.empty() ? kPcm44Rate
                                    : static_cast<std::uint32_t>(std::strtoul(q_sr.c_str(), nullptr, 10));
    if (sr == 0) sr = kPcm44Rate;

    if (!q_ent.empty() && q_ent != st->entity) {
      st->entity = q_ent;
      if (st->fh_id != kInvalidModelId) {
        (void)st->host->command(st->fh_id, "switch_entity",
                                "{\"entity\":\"" + json::escape(q_ent) + "\",\"mood\":\"" +
                                    json::escape(q_mood.empty() ? st->mood : q_mood) + "\"}");
      }
    }
    if ((!q_mood.empty() || !q_gesture.empty()) && st->fh_id != kInvalidModelId) {
      std::ostringstream da;
      da << "{\"from_speak\":true";
      if (!q_mood.empty()) da << ",\"mood\":\"" << json::escape(q_mood) << "\"";
      if (!q_gesture.empty()) da << ",\"gesture\":\"" << json::escape(q_gesture) << "\"";
      da << "}";
      std::string fh_resp;
      if (st->host->command(st->fh_id, "direct", da.str(), &fh_resp)) {
        std::string canon;
        if (json::get_string(fh_resp, "mood", canon) && !canon.empty()) st->mood = canon;
      }
    }

    std::vector<float> pcm;
    if (req.body.size() >= 44 && std::memcmp(req.body.data(), "RIFF", 4) == 0) {
      std::string err;
      if (!decode_wav_mono_f32(req.body.data(), req.body.size(), pcm, &sr, &err)) {
        send_json(fd, 400, "{\"ok\":false,\"error\":\"" + json::escape(err) + "\"}");
        ::close(fd);
        return;
      }
    } else {
      const std::size_t n = req.body.size() / sizeof(std::int16_t);
      const auto* s16 = reinterpret_cast<const std::int16_t*>(req.body.data());
      pcm.resize(n);
      for (std::size_t i = 0; i < n; ++i) pcm[i] = static_cast<float>(s16[i]) / 32768.0f;
    }
    if (sr != kPcm44Rate) pcm = resample_linear(pcm.data(), pcm.size(), sr, kPcm44Rate);
    // Trim excessive trailing dead silence past 0.35s (preserves a natural smiling outro while
    // preventing 1.5-2.0s zero-padded WAV tails from spawning an empty trailing video chunk).
    if (want_trim && pcm.size() > static_cast<std::size_t>(kPcm44Rate / 2)) {
      constexpr std::size_t kKeepTail = 15435;  // 0.35 s natural post-speech smile/breath @ 44.1 kHz
      constexpr float kQuietThresh = 0.0045f;
      std::size_t quiet = 0;
      while (quiet < pcm.size() && std::fabs(pcm[pcm.size() - 1 - quiet]) < kQuietThresh) ++quiet;
      if (quiet > kKeepTail && quiet < pcm.size()) {
        pcm.resize(pcm.size() - (quiet - kKeepTail));
        constexpr std::size_t kFade = 132;
        const std::size_t fade = std::min(kFade, pcm.size());
        for (std::size_t i = 0; i < fade; ++i) {
          pcm[pcm.size() - fade + i] *= static_cast<float>(fade - 1 - i) / static_cast<float>(fade);
        }
      }
    }

    if (!queue) {
      st->barge_epoch.fetch_add(1, std::memory_order_release);
      st->speech_chunk0_done.store(false, std::memory_order_release);
      st->gpu_lock.wake_waiters();
      st->pending_texts.clear();
      st->pending_pcm_44k.clear();
      std::fill(st->rolling_w2v_16k.begin(), st->rolling_w2v_16k.end(), 0.0f);
      st->drama_speaking = false;
      st->live_segment_continued_ = false;
      if (st->drama_id != kInvalidModelId) (void)st->host->command(st->drama_id, "barge_in", "{}");
    }
    st->pending_pcm_44k.insert(st->pending_pcm_44k.end(), pcm.begin(), pcm.end());
    st->settle_chunks_left = want_settle ? 1 : 0;
    st->speech_was_active = true;
    st->speech_active_atomic.store(true, std::memory_order_release);
    const std::size_t chunks = std::max<std::size_t>(
        1, (pcm.size() + st->chunk_pcm44_samples - 1) / st->chunk_pcm44_samples);
    const double dur_s = static_cast<double>(pcm.size()) / static_cast<double>(kPcm44Rate);
    st->refresh_telemetry_locked();
    send_json(fd, 200, "{\"ok\":true,\"samples\":" + std::to_string(pcm.size()) +
                           ",\"duration_s\":" + std::to_string(dur_s) +
                           ",\"chunks_queued\":" + std::to_string(chunks) + "}");
    ::close(fd);
    return;
  }

  if (req.method == "POST" && req.path == "/v1/score") {
    if (st->scorer_id == kInvalidModelId) {
      send_json(fd, 503, "{\"ok\":false,\"error\":\"SparkScore Sparkle not loaded\"}");
      ::close(fd);
      return;
    }
    // Never ambush 92%-duty live speech with a non-preemptible ~410 ms SparkScore pass!
    const auto spk_deadline = std::chrono::steady_clock::now() + std::chrono::milliseconds(1200);
    while (st->speech_active_atomic.load(std::memory_order_acquire)) {
      if (is_client_disconnected(fd) || std::chrono::steady_clock::now() >= spk_deadline) {
        send_json(fd, 503, "{\"ok\":false,\"error\":\"busy_speaking\"}");
        ::close(fd);
        return;
      }
      std::this_thread::sleep_for(std::chrono::milliseconds(25));
    }
    std::string out_j, err;
    bool ok = false;
    {
      BgGpuGuard lk(st->gpu_lock);
      ok = st->host->command(st->scorer_id, "score", body_sv, &out_j, nullptr, &err);
    }
    if (!ok) {
      send_json(fd, 400, "{\"ok\":false,\"error\":\"" + json::escape(err) + "\"}");
    } else {
      send_json(fd, 200, out_j);
    }
    ::close(fd);
    return;
  }

  if (req.method == "POST" && req.path == "/v1/systemone" &&
      body_sv.find("\"questions\"") != std::string_view::npos &&
      st->scorer_id != kInvalidModelId) {
    // SparkScore (~410 ms) is non-preemptible and runs strictly OFF the critical speech/LLM path!
    // Never block or ambush foreground Inkling or live Drama 3 + FlashHead speech: if either is
    // active or waiting, bail immediately with 503 fg_busy so Inkling onset has ZERO stall!
    std::string priority;
    (void)json::get_string(body_sv, "priority", priority);
    const bool is_pause_priority = (priority == "pause");
    const bool is_opportunistic = (priority == "opportunistic");
    if (st->speech_active_atomic.load(std::memory_order_acquire) ||
        st->urgent_live_work.load(std::memory_order_acquire) ||
        st->speak_pending.load(std::memory_order_acquire) > 0 ||
        st->gpu_lock.has_fg_llm_active_or_waiting()) {
      send_json(fd, 503, is_opportunistic ? "{\"ok\":false,\"error\":\"gpu_busy_opportunistic\"}"
                                          : "{\"ok\":false,\"error\":\"fg_busy\"}");
      ::close(fd);
      return;
    }
    std::string out_j, err;
    bool ok = false;
    bool fg_busy = false;
    auto can_run_scorer = [&]() -> bool {
      return !st->speech_active_atomic.load(std::memory_order_acquire) &&
             !st->urgent_live_work.load(std::memory_order_acquire) &&
             st->speak_pending.load(std::memory_order_acquire) == 0 &&
             !st->gpu_lock.has_fg_llm_active_or_waiting() && !st->drama_speaking &&
             st->pending_pcm_44k.empty() && st->pending_texts.empty();
    };
    if (is_opportunistic) {
      // Purely opportunistic slip-in: only runs when the GPU is completely idle right now
      // (<1 us fast-fail if any RT/FG/BG work is active or queued; zero critical-path impact!).
      if (!st->gpu_lock.try_lock_bg_immediate()) {
        send_json(fd, 503, "{\"ok\":false,\"error\":\"gpu_busy_opportunistic\"}");
        ::close(fd);
        return;
      }
      struct UnlockBg {
        PriorityGpuLock& l;
        ~UnlockBg() { l.unlock_bg(); }
      } ulk{st->gpu_lock};
      if (!can_run_scorer()) {
        fg_busy = true;
      } else {
        ok = st->host->command(st->scorer_id, "systemone", body_sv, &out_j, nullptr, &err);
      }
    } else if (is_pause_priority) {
      // Mid-utterance / listening pause scoring while user is talking: preempts background Bank 1
      // cleanly, but re-checks foreground Inkling/speech AFTER acquiring lock so it NEVER ambushes!
      RtGpuGuard lk(st->gpu_lock);
      if (!can_run_scorer()) {
        fg_busy = true;
      } else {
        ok = st->host->command(st->scorer_id, "systemone", body_sv, &out_j, nullptr, &err);
      }
    } else {
      BgGpuGuard lk(st->gpu_lock);
      if (!can_run_scorer()) {
        fg_busy = true;
      } else {
        ok = st->host->command(st->scorer_id, "systemone", body_sv, &out_j, nullptr, &err);
      }
    }
    if (fg_busy) {
      send_json(fd, 503, is_opportunistic ? "{\"ok\":false,\"error\":\"gpu_busy_opportunistic\"}"
                                          : "{\"ok\":false,\"error\":\"fg_busy\"}");
      ::close(fd);
      return;
    }
    if (!ok) {
      send_json(fd, 400, "{\"ok\":false,\"error\":\"" + json::escape(err) + "\"}");
      ::close(fd);
      return;
    }
    bool do_direct = false;
    (void)json::get_bool(body_sv, "direct", do_direct);
    if (do_direct && st->fh_id != kInvalidModelId) {
      RtGpuGuard lk(st->gpu_lock);
      std::string m, g;
      st->apply_direction_locked(out_j, m, g);
      st->refresh_telemetry_locked();
    }
    send_json(fd, 200, out_j);
    ::close(fd);
    return;
  }

  if (req.method == "POST" &&
      (req.path == "/v1/live/direct" || req.path == "/v1/live/gesture" ||
       req.path == "/v1/systemone")) {
    st->notify_urgent_live_work();
    RtGpuGuard lk(st->gpu_lock);
    std::string mood, gesture;
    st->apply_direction_locked(body_sv, mood, gesture);
    if (!st->speech_was_active && !st->drama_speaking && st->pending_texts.empty() &&
        st->pending_pcm_44k.empty() && st->settle_chunks_left == 0 &&
        st->speak_pending.load(std::memory_order_acquire) == 0) {
      st->urgent_live_work.store(false, std::memory_order_release);
    }
    st->refresh_telemetry_locked();
    send_json(fd, 200,
              "{\"ok\":true,\"mood\":\"" + json::escape(st->mood) + "\",\"gesture\":\"" +
                  json::escape(gesture) + "\",\"direction\":" + st->direction_json_locked() + "}");
    ::close(fd);
    return;
  }

  if (req.method == "POST" && (req.path == "/v1/live/switch" || req.path == "/v1/live/entity")) {
    st->notify_urgent_live_work();
    RtGpuGuard lk(st->gpu_lock);
    std::string ent, mood = st->mood;
    if (!json::get_string(body_sv, "entity", ent) || ent.empty()) {
      if (!st->speech_was_active && !st->drama_speaking && st->pending_texts.empty() &&
          st->pending_pcm_44k.empty() && st->settle_chunks_left == 0 &&
          st->speak_pending.load(std::memory_order_acquire) == 0) {
        st->urgent_live_work.store(false, std::memory_order_release);
      }
      send_json(fd, 400, "{\"ok\":false,\"error\":\"missing entity\"}");
      ::close(fd);
      return;
    }
    (void)json::get_string(body_sv, "mood", mood);
    st->barge_epoch.fetch_add(1, std::memory_order_release);
    st->speech_chunk0_done.store(false, std::memory_order_release);
    st->gpu_lock.wake_waiters();
    st->clear_sent_history();
    st->pending_texts.clear();
    st->pending_pcm_44k.clear();
    st->drama_speaking = false;
    st->live_segment_continued_ = false;
    st->speech_was_active = false;
    st->settle_chunks_left = 0;
    if (st->drama_id != kInvalidModelId) {
      (void)st->host->command(st->drama_id, "barge_in", "{}");
      (void)st->host->command(st->drama_id, "switch_entity",
                              "{\"entity\":\"" + json::escape(ent) + "\"}");
    }
    if (st->fh_id != kInvalidModelId) {
      std::string err;
      if (!st->host->command(st->fh_id, "switch_entity",
                             "{\"entity\":\"" + json::escape(ent) + "\",\"mood\":\"" +
                                 json::escape(mood) + "\"}",
                             nullptr, nullptr, &err)) {
        st->urgent_live_work.store(false, std::memory_order_release);
        send_json(fd, 400, "{\"ok\":false,\"error\":\"" + json::escape(err) + "\"}");
        ::close(fd);
        return;
      }
    }
    st->entity = ent;
    st->mood = mood;
    st->speech_was_active = false;
    st->speech_active_atomic.store(false, std::memory_order_release);
    if (st->speak_pending.load(std::memory_order_acquire) == 0) {
      st->urgent_live_work.store(false, std::memory_order_release);
    }
    st->refresh_telemetry_locked();
    std::string h;
    {
      std::lock_guard<std::mutex> tlk(st->tel_mu);
      h = st->cached_health_json;
    }
    send_json(fd, 200, "{\"ok\":true,\"telemetry\":" + h + "}");
    ::close(fd);
    return;
  }

  if (req.method == "POST" && (req.path == "/v1/live/barge_in" || req.path == "/v1/live/interrupt")) {
    st->notify_urgent_live_work();
    RtGpuGuard lk(st->gpu_lock);
    bool standby = false;
    (void)json::get_bool(body_sv, "standby", standby);
    st->barge_epoch.fetch_add(1, std::memory_order_release);
    st->speech_chunk0_done.store(false, std::memory_order_release);
    st->gpu_lock.wake_waiters();
    const bool was_speaking = st->speech_was_active || st->drama_speaking || !st->pending_pcm_44k.empty();
    st->pending_texts.clear();
    st->pending_texts_atomic.store(false, std::memory_order_release);
    st->pending_pcm_44k.clear();
    st->drama_speaking = false;
    if (was_speaking && !standby) {
      st->speech_was_active = true;
      st->speech_active_atomic.store(true, std::memory_order_release);
      st->settle_chunks_left = std::min(st->settle_chunks_left > 0 ? st->settle_chunks_left : 1, 1);
    } else {
      st->speech_was_active = false;
      st->speech_active_atomic.store(false, std::memory_order_release);
      st->settle_chunks_left = 0;
      if (st->speak_pending.load(std::memory_order_acquire) == 0) {
        st->urgent_live_work.store(false, std::memory_order_release);
      }
    }
    if (st->drama_id != kInvalidModelId) (void)st->host->command(st->drama_id, "barge_in", "{}");
    if (st->flashhead_id != kInvalidModelId) (void)st->host->command(st->flashhead_id, "barge_in", "{}");
    if (st->ltx23_id != kInvalidModelId) (void)st->host->command(st->ltx23_id, "barge_in", "{}");
    if (st->fh_id != kInvalidModelId && st->fh_id != st->flashhead_id && st->fh_id != st->ltx23_id) {
      (void)st->host->command(st->fh_id, "barge_in", "{}");
    }
    st->refresh_telemetry_locked();
    send_json(fd, 200, "{\"ok\":true}");
    ::close(fd);
    return;
  }

  if (req.method == "POST" && req.path == "/v1/live/mode") {
    RtGpuGuard lk(st->gpu_lock);
    std::string m;
    if (json::get_string(body_sv, "mode", m) && !m.empty()) {
      if (m == "voice") m = "voice_only";
      else if (m == "video") m = "video_only";
      else if (m == "motion") m = "motion_only";
      st->mode = m;
    }
    st->refresh_telemetry_locked();
    std::string h;
    {
      std::lock_guard<std::mutex> tlk(st->tel_mu);
      h = st->cached_health_json;
    }
    send_json(fd, 200, "{\"ok\":true,\"mode\":\"" + json::escape(st->mode) + "\",\"telemetry\":" + h + "}");
    ::close(fd);
    return;
  }

  if (req.method == "POST" && req.path == "/v1/live/video_chunk") {
    RtGpuGuard lk(st->gpu_lock);
    if (st->fh_id == kInvalidModelId) {
      send_json(fd, 500, "{\"ok\":false,\"error\":\"FlashHead Sparkle not loaded\"}");
      ::close(fd);
      return;
    }
    std::vector<float> pcm;
    std::uint32_t sr = 16000;
    if (req.body.size() >= 44 && std::memcmp(req.body.data(), "RIFF", 4) == 0) {
      std::string err;
      if (!decode_wav_mono_f32(req.body.data(), req.body.size(), pcm, &sr, &err)) {
        send_json(fd, 400, "{\"ok\":false,\"error\":\"" + json::escape(err) + "\"}");
        ::close(fd);
        return;
      }
      if (sr != 16000) pcm = resample_linear(pcm.data(), pcm.size(), sr, 16000);
    } else if (!req.body.empty()) {
      // Accept raw 16 kHz f32le (Atlas convention) when byte size is multiple of 4 and looks like f32, else s16le
      if (req.body.size() >= kChunkPcm16kSamples * sizeof(float) && (req.body.size() % 4) == 0) {
        const std::size_t n = req.body.size() / sizeof(float);
        pcm.resize(n);
        std::memcpy(pcm.data(), req.body.data(), n * sizeof(float));
      } else {
        const std::size_t n = req.body.size() / sizeof(std::int16_t);
        const auto* s16 = reinterpret_cast<const std::int16_t*>(req.body.data());
        pcm.resize(n);
        for (std::size_t i = 0; i < n; ++i) pcm[i] = static_cast<float>(s16[i]) / 32768.0f;
      }
    }
    if (pcm.size() < kW2vWin16kSamples) pcm.resize(kW2vWin16kSamples, 0.0f);
    BusTensor bt{};
    bt.topic = "video_only/pcm_16k";
    bt.dtype = DType::F32;
    bt.rank = 1;
    bt.shape = {pcm.size(), 0, 0, 0};
    bt.ptr = pcm.data();
    bt.byte_size = pcm.size() * sizeof(float);
    bt.on_device = false;
    st->host->bus().publish(std::move(bt));

    const auto t0 = std::chrono::steady_clock::now();
    (void)st->host->command(st->fh_id, "queue_audio",
                            "{\"topic\":\"video_only/pcm_16k\",\"offset\":0}");
    std::vector<std::byte> rgb_bytes;
    std::string err;
    for (int guard = 0; guard < 16; ++guard) {
      std::string pj;
      if (!st->host->command(st->fh_id, "pop_chunk", "{}", &pj, &rgb_bytes, &err)) {
        send_json(fd, 500, "{\"ok\":false,\"error\":\"" + json::escape(err) + "\"}");
        ::close(fd);
        return;
      }
      bool has_c = false;
      (void)json::get_bool(pj, "has_chunk", has_c);
      if (has_c) break;
      st->step_scheduler_once_locked();
    }
    const double ms =
        std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
    st->refresh_telemetry_locked();
    send_http(fd, 200, "OK", "application/octet-stream", rgb_bytes.data(), rgb_bytes.size(),
              {{"x-sparklive-video-ms", std::to_string(ms)},
               {"x-glitter-chunk-ms", std::to_string(ms)}});
    ::close(fd);
    return;
  }

  if (req.method == "POST" && req.path == "/v1/audio/speech") {
    RtGpuGuard lk(st->gpu_lock);
    if (st->drama_id == kInvalidModelId) {
      send_json(fd, 500, "{\"ok\":false,\"error\":\"Drama3 Sparkle not loaded\"}");
      ::close(fd);
      return;
    }
    std::string input, voice = st->entity, voice_reg, fmt = "wav", extra_refs;
    double temp = 1.0, top_p = 0.90, seed_d = 0.0, cfg_gamma = 1.0;
    double tower_temp = 0.0, tower_top_p = 0.0, ras_temp = 1.0, ras_top_p = 0.95;
    int top_k = 0, ras_window = 16, max_hist_frames = 0;
    bool bypass_prefix_cache = false, continue_conv = false, record_hist = false,
         reset_conv = false;
    if (!json::get_string(body_sv, "input", input)) (void)json::get_string(body_sv, "text", input);
    if (!json::get_string(body_sv, "voice", voice)) (void)json::get_string(body_sv, "entity", voice);
    if (!json::get_string(body_sv, "voice_register", voice_reg)) {
      (void)json::get_string(body_sv, "register", voice_reg);
    }
    (void)json::get_string(body_sv, "extra_refs", extra_refs);
    (void)json::get_string(body_sv, "response_format", fmt);
    (void)json::get_number(body_sv, "temperature", temp);
    (void)json::get_number(body_sv, "top_p", top_p);
    (void)json::get_int(body_sv, "top_k", top_k);
    if (!json::get_number(body_sv, "tower_temperature", tower_temp)) {
      (void)json::get_number(body_sv, "tower_temp", tower_temp);
    }
    (void)json::get_number(body_sv, "tower_top_p", tower_top_p);
    (void)json::get_int(body_sv, "ras_window", ras_window);
    (void)json::get_number(body_sv, "ras_temperature", ras_temp);
    (void)json::get_number(body_sv, "ras_top_p", ras_top_p);
    const bool has_cfg_gamma = json::get_number(body_sv, "cfg_gamma", cfg_gamma) && cfg_gamma >= 1.0;
    const bool has_seed = json::get_number(body_sv, "seed", seed_d) && seed_d > 0.0;
    (void)json::get_bool(body_sv, "bypass_prefix_cache", bypass_prefix_cache);
    (void)json::get_bool(body_sv, "continue_conversation", continue_conv);
    bool return_codes = false;
    (void)json::get_bool(body_sv, "return_codes", return_codes);
    const bool has_record_hist = json::get_bool(body_sv, "record_history", record_hist);
    (void)json::get_bool(body_sv, "reset_conversation", reset_conv);
    (void)json::get_int(body_sv, "max_history_frames", max_hist_frames);
    if (input.empty()) {
      send_json(fd, 400, "{\"ok\":false,\"error\":\"missing input\"}");
      ::close(fd);
      return;
    }
    std::string out_j, err;
    std::vector<std::byte> audio_bin;
    std::ostringstream args;
    args << "{\"text\":\"" << json::escape(input) << "\",\"entity\":\"" << json::escape(voice)
         << "\"";
    if (!voice_reg.empty()) {
      args << ",\"voice_register\":\"" << json::escape(voice_reg) << "\"";
    }
    if (!extra_refs.empty()) {
      args << ",\"extra_refs\":\"" << json::escape(extra_refs) << "\"";
    }
    args << ",\"format\":\"" << json::escape(fmt) << "\",\"temperature\":" << temp
         << ",\"top_p\":" << top_p << ",\"top_k\":" << top_k
         << ",\"ras_window\":" << ras_window << ",\"ras_temperature\":" << ras_temp
         << ",\"ras_top_p\":" << ras_top_p << ",\"max_frames\":" << kMaxSpeechFrames
         << ",\"stop_on_eos\":true";
    if (tower_temp > 0.0) args << ",\"tower_temperature\":" << tower_temp;
    if (tower_top_p > 0.0) args << ",\"tower_top_p\":" << tower_top_p;
    if (has_cfg_gamma) args << ",\"cfg_gamma\":" << cfg_gamma;
    if (has_seed) args << ",\"seed\":" << static_cast<std::uint64_t>(seed_d);
    if (bypass_prefix_cache) args << ",\"bypass_prefix_cache\":true";
    if (continue_conv) args << ",\"continue_conversation\":true";
    if (has_record_hist) args << ",\"record_history\":" << (record_hist ? "true" : "false");
    if (reset_conv) args << ",\"reset_conversation\":true";
    if (max_hist_frames > 0) args << ",\"max_history_frames\":" << max_hist_frames;
    if (return_codes && fmt == "json") args << ",\"return_codes\":true";
    args << "}";
    if (!st->host->command(st->drama_id, "synth_wav", args.str(), &out_j, &audio_bin, &err)) {
      send_json(fd, 500, "{\"ok\":false,\"error\":\"" + json::escape(err) + "\"}");
      ::close(fd);
      return;
    }
    if (fmt == "json" && return_codes && out_j.size() > 2 && out_j.back() == '}') {
      // Asked for with both: the audio with the codes the voice model spoke it in. Anything else
      // gets the audio alone, as before.
      st->refresh_telemetry_locked();
      out_j.pop_back();
      send_json(fd, 200, out_j + ",\"wav_b64\":\"" +
                             base64_encode_bytes(audio_bin.data(), audio_bin.size()) + "\"}");
      ::close(fd);
      return;
    }
    double f_ms = 0.0, rt_x = 0.0, prefill_ms = 0.0, used_cfg = 1.0, used_tw_temp = temp;
    int used_hist_turns = 0, used_top_k = top_k;
    bool prefix_hit = false;
    (void)json::get_number(out_j, "frame_ms", f_ms);
    (void)json::get_number(out_j, "rt_x", rt_x);
    (void)json::get_number(out_j, "prefill_ms", prefill_ms);
    (void)json::get_number(out_j, "cfg_gamma", used_cfg);
    (void)json::get_number(out_j, "tower_temp", used_tw_temp);
    (void)json::get_int(out_j, "history_turns", used_hist_turns);
    (void)json::get_int(out_j, "top_k", used_top_k);
    (void)json::get_bool(out_j, "prefix_cache_hit", prefix_hit);
    st->refresh_telemetry_locked();
    const char* ctype = (fmt == "pcm") ? "audio/pcm; rate=44100; channels=1" : "audio/wav";
    send_http(fd, 200, "OK", ctype, audio_bin.data(), audio_bin.size(),
              {{"x-sparklive-ms-per-frame", std::to_string(f_ms)},
               {"x-sparklive-rt-factor", std::to_string(rt_x)},
               {"x-sparklive-prefill-ms", std::to_string(prefill_ms)},
               {"x-sparklive-prefix-hit", prefix_hit ? "1" : "0"},
               {"x-cfg-gamma", std::to_string(used_cfg)},
               {"x-drama3-top-k", std::to_string(used_top_k)},
               {"x-drama3-tower-temp", std::to_string(used_tw_temp)},
               {"x-drama3-history-turns", std::to_string(used_hist_turns)}});
    ::close(fd);
    return;
  }

  // A recording -> the codes of its voice, in the layout `/v1/audio/speech` answers with for a
  // rolled voice (`return_codes`), so a recorded voice is registered the same way. Body: a WAV.
  if (req.method == "POST" && req.path == "/v1/audio/encode") {
    if (st->drama_id == kInvalidModelId) {
      send_json(fd, 503, "{\"ok\":false,\"error\":\"Drama 3 Sparkle not loaded\"}");
      ::close(fd);
      return;
    }
    // What the caller got wrong is a 400 and is settled here, before the GPU is asked for: a
    // recording is resampled on this thread while the stage carries on.
    std::string d_stat, out_j, err;
    bool has_encoder = false;
    double max_s = 0.0;
    (void)st->host->command(st->drama_id, "status", "{}", &d_stat);
    (void)json::get_bool(d_stat, "audio_encoder", has_encoder);
    (void)json::get_number(d_stat, "audio_encoder_seconds", max_s);
    std::vector<float> pcm;
    std::uint32_t sr = 0;
    int status = 200;
    if (!has_encoder) {
      status = 501;
      err = "no audio encoder: the voice pack carries no dac_enc_plan";
    } else if (!decode_wav_mono_f32(req.body.data(), req.body.size(), pcm, &sr, &err)) {
      status = 400;
    } else if (sr < 8000 || sr > 192000) {
      status = 400;
      err = "sample rate must be between 8 and 192 kHz";
    } else if (pcm.empty()) {
      status = 400;
      err = "no audio to encode";
    } else if (static_cast<double>(pcm.size()) / sr > max_s) {
      status = 400;
      err = "recording too long: the audio encoder takes at most " +
            std::to_string(static_cast<int>(max_s)) + " seconds";
    } else {
      if (sr != kPcm44Rate) pcm = resample_sinc(pcm.data(), pcm.size(), sr, kPcm44Rate);
      // Resampling may round a recording of the full length up by a sample or two.
      pcm.resize(std::min(pcm.size(), static_cast<std::size_t>(max_s * kPcm44Rate)));
      // Background work: a voice being made waits for whoever is speaking on the stage.
      BgMediaGpuGuard lk(st->gpu_lock);
      BusTensor bt{};
      bt.topic = "studio/voice_pcm";
      bt.dtype = DType::F32;
      bt.rank = 1;
      bt.shape = {pcm.size()};
      bt.ptr = pcm.data();
      bt.byte_size = pcm.size() * sizeof(float);
      bt.on_device = false;
      st->host->bus().publish(std::move(bt));
      if (!st->host->command(st->drama_id, "encode_voice", "{\"topic\":\"studio/voice_pcm\"}",
                             &out_j, nullptr, &err)) {
        status = 500;  // the recording was fine: the encoder did not run
      }
      // The recording is this request's: leave nothing on the bus pointing at it.
      BusTensor gone{};
      gone.topic = "studio/voice_pcm";
      st->host->bus().publish(std::move(gone));
    }
    if (status == 200) {
      send_json(fd, 200, out_j);
    } else {
      send_json(fd, status, "{\"ok\":false,\"error\":\"" + json::escape(err) + "\"}");
    }
    ::close(fd);
    return;
  }

  if (req.method == "POST" && req.path == "/v1/audio/transcriptions") {
    if (st->stt_id == kInvalidModelId) {
      send_json(fd, 503, "{\"ok\":false,\"error\":\"Parakeet STT Sparkle not loaded\"}");
      ::close(fd);
      return;
    }
    const std::byte* audio_ptr = req.body.data();
    std::size_t audio_len = req.body.size();
    const std::string ctype_lo = to_lower_str(req.content_type);
    if (ctype_lo.find("multipart/form-data") != std::string::npos) {
      if (!extract_multipart_file(req.content_type, req.body, audio_ptr, audio_len)) {
        send_json(fd, 400, "{\"ok\":false,\"error\":\"multipart/form-data missing file part\"}");
        ::close(fd);
        return;
      }
    }
    std::string out_j, err;
    if (!st->transcribe_audio_bytes(audio_ptr, audio_len, out_j, &err)) {
      send_json(fd, 400, "{\"ok\":false,\"error\":\"" + json::escape(err) + "\"}");
    } else {
      send_json(fd, 200, out_j);
    }
    ::close(fd);
    return;
  }

  if (req.method == "POST" && req.path == "/v1/chat/interrupt") {
    st->gpu_lock.interrupt_bg_llm();
    send_json(fd, 200, "{\"ok\":true,\"interrupted\":true}");
    ::close(fd);
    return;
  }

  if (req.method == "POST" && req.path == "/v1/chat/warm") {
    if (st->llm_id == kInvalidModelId) {
      send_json(fd, 503, "{\"ok\":false,\"error\":\"Chat LLM Sparkle not loaded\"}");
      ::close(fd);
      return;
    }
    const bool is_fg = is_foreground_llm_request(req, body_sv);
    if (is_fg && (st->gpu_lock.has_fg_llm_active_or_waiting() ||
                  st->speech_active_atomic.load(std::memory_order_acquire))) {
      const char* why = st->speech_active_atomic.load(std::memory_order_acquire) ? "speaking" : "fg_busy";
      send_json(fd, 200, std::string("{\"ok\":true,\"skipped\":\"") + why + "\"}");
      ::close(fd);
      return;
    }
    const std::uint64_t my_epoch = st->gpu_lock.bg_epoch();
    struct CancelCtx {
      int fd;
      bool is_fg;
      std::uint64_t epoch;
      PriorityGpuLock* lock;
      const std::atomic<bool>* speech_active;
      bool preempted{false};
    } cctx{fd, is_fg, my_epoch, &st->gpu_lock, &st->speech_active_atomic, false};
    auto check_cancel = [](void* user) noexcept -> bool {
      auto* c = static_cast<CancelCtx*>(user);
      if (is_client_disconnected(c->fd)) return true;
      if (c->is_fg) {
        // Yield speculative Bank-0 pre-prefill immediately if a real foreground turn OR live speech arrives!
        if (c->lock->has_fg_llm_waiter() ||
            (c->speech_active && c->speech_active->load(std::memory_order_acquire))) {
          c->preempted = true;
          return true;
        }
        return false;
      }
      if (c->lock->is_bg_preempted(c->epoch)) {
        c->preempted = true;
        return true;
      }
      return false;
    };
    std::string out_j, err;
    bool ok = false;
    if (is_fg) {
      FgLlmGpuGuard lk(st->gpu_lock);
      if (st->gpu_lock.has_fg_llm_waiter()) {
        cctx.preempted = true;
      } else {
        // Chunked 256-token prefill keeps speculative Bank-0 warm cooperatively yieldable to
        // Hard-RT Drama 3 / FlashHead AND cancellable within ~150 ms if the human speaks!
        CancelScope cscope(check_cancel, &cctx, /*kv_bank=*/0, /*prefill_chunk_override=*/256);
        ok = st->host->command(st->llm_id, "warm", body_sv, &out_j, nullptr, &err);
      }
    } else {
      if (!st->gpu_lock.try_lock_bg_cancellable(my_epoch, [fd]() noexcept {
            return is_client_disconnected(fd);
          })) {
        st->bg_llm_preempts.fetch_add(1, std::memory_order_relaxed);
        send_interactive_priority_503(fd);
        ::close(fd);
        return;
      }
      struct UnlockBg {
        PriorityGpuLock& l;
        ~UnlockBg() { l.unlock_bg(); }
      } ulk{st->gpu_lock};
      const int bg_warm_bank = select_llm_kv_bank(req, false);
      CancelScope cscope(check_cancel, &cctx, /*kv_bank=*/bg_warm_bank, /*prefill_chunk_override=*/256);
      ok = st->host->command(st->llm_id, "warm", body_sv, &out_j, nullptr, &err);
    }
    if (cctx.preempted) {
      if (is_fg) {
        send_json(fd, 200, "{\"ok\":true,\"preempted\":true}");
      } else {
        st->bg_llm_preempts.fetch_add(1, std::memory_order_relaxed);
        send_interactive_priority_503(fd);
      }
    } else if (!ok) {
      send_json(fd, 400, "{\"ok\":false,\"error\":\"" + json::escape(err) + "\"}");
    } else {
      send_json(fd, 200, out_j);
    }
    ::close(fd);
    return;
  }

  if (req.method == "POST" && req.path == "/v1/chat/completions") {
    if (st->llm_id == kInvalidModelId) {
      send_json(fd, 503, "{\"ok\":false,\"error\":\"Chat LLM Sparkle not loaded\"}");
      ::close(fd);
      return;
    }
    bool stream = false;
    (void)json::get_bool(body_sv, "stream", stream);
    const bool is_fg = is_foreground_llm_request(req, body_sv);
    const std::uint64_t my_epoch = st->gpu_lock.bg_epoch();

    struct CancelCtx {
      int fd;
      bool is_fg;
      std::uint64_t epoch;
      PriorityGpuLock* lock;
      bool preempted{false};
    } cctx{fd, is_fg, my_epoch, &st->gpu_lock, false};

    auto check_cancel = [](void* user) noexcept -> bool {
      auto* c = static_cast<CancelCtx*>(user);
      if (is_client_disconnected(c->fd)) return true;
      if (!c->is_fg && c->lock->is_bg_preempted(c->epoch)) {
        c->preempted = true;
        return true;
      }
      return false;
    };

    const int kv_bank = select_llm_kv_bank(req, is_fg);
    const std::uint32_t bg_chunk = is_fg ? 0u : 256u;

    if (!stream) {
      std::string out_j, err;
      bool ok = false;
      if (is_fg) {
        FgLlmGpuGuard lk(st->gpu_lock);
        CancelScope cscope(check_cancel, &cctx, kv_bank, bg_chunk);
        ok = st->host->command(st->llm_id, "chat", body_sv, &out_j, nullptr, &err);
      } else {
        if (!st->gpu_lock.try_lock_bg_cancellable(my_epoch, [fd]() noexcept {
            return is_client_disconnected(fd);
          })) {
          st->bg_llm_preempts.fetch_add(1, std::memory_order_relaxed);
          send_interactive_priority_503(fd);
          ::close(fd);
          return;
        }
        struct UnlockBg {
          PriorityGpuLock& l;
          ~UnlockBg() { l.unlock_bg(); }
        } ulk{st->gpu_lock};
        CancelScope cscope(check_cancel, &cctx, kv_bank, bg_chunk);
        ok = st->host->command(st->llm_id, "chat", body_sv, &out_j, nullptr, &err);
      }
      if (cctx.preempted) {
        st->bg_llm_preempts.fetch_add(1, std::memory_order_relaxed);
        send_interactive_priority_503(fd);
      } else if (!ok) {
        send_json(fd, 400, "{\"ok\":false,\"error\":\"" + json::escape(err) + "\"}");
      } else {
        send_json(fd, 200, out_j);
      }
      ::close(fd);
      return;
    }

    // Live token-by-token SSE streaming (sends HTTP headers on first SSE frame, flushes immediately!)
    struct SseCtx {
      int fd;
      bool headers_sent{false};
      bool write_ok{true};
    } sctx{fd, false, true};

    auto sse_emit = [](void* user, const char* data, std::size_t len) noexcept -> bool {
      auto* c = static_cast<SseCtx*>(user);
      if (!c->write_ok) return false;
      if (!c->headers_sent) {
        static constexpr char kHdr[] =
            "HTTP/1.1 200 OK\r\n"
            "Content-Type: text/event-stream\r\n"
            "Cache-Control: no-cache\r\n"
            "Connection: close\r\n"
            "Access-Control-Allow-Origin: *\r\n\r\n";
        if (!send_all(c->fd, kHdr, sizeof(kHdr) - 1)) {
          c->write_ok = false;
          return false;
        }
        c->headers_sent = true;
      }
      if (len > 0 && !send_all(c->fd, data, len)) {
        c->write_ok = false;
        return false;
      }
      return true;
    };

    std::string out_j, err;
    bool ok = false;
    if (is_fg) {
      FgLlmGpuGuard lk(st->gpu_lock);
      CancelScope cscope(check_cancel, &cctx, kv_bank, bg_chunk);
      StreamSinkScope sink_guard(sse_emit, &sctx);
      ok = st->host->command(st->llm_id, "chat", body_sv, &out_j, nullptr, &err);
    } else {
      if (!st->gpu_lock.try_lock_bg_cancellable(my_epoch, [fd]() noexcept {
            return is_client_disconnected(fd);
          })) {
        st->bg_llm_preempts.fetch_add(1, std::memory_order_relaxed);
        send_interactive_priority_503(fd);
        ::close(fd);
        return;
      }
      struct UnlockBg {
        PriorityGpuLock& l;
        ~UnlockBg() { l.unlock_bg(); }
      } ulk{st->gpu_lock};
      CancelScope cscope(check_cancel, &cctx, kv_bank, bg_chunk);
      StreamSinkScope sink_guard(sse_emit, &sctx);
      ok = st->host->command(st->llm_id, "chat", body_sv, &out_j, nullptr, &err);
    }
    if (cctx.preempted) {
      st->bg_llm_preempts.fetch_add(1, std::memory_order_relaxed);
      if (!sctx.headers_sent) send_interactive_priority_503(fd);
    } else if (!ok && !sctx.headers_sent) {
      send_json(fd, 400, "{\"ok\":false,\"error\":\"" + json::escape(err) + "\"}");
    }
    ::close(fd);
    return;
  }

  if (req.method == "POST" && req.path == "/v1/presence/turn") {
    const auto t_turn0 = std::chrono::steady_clock::now();
    std::string ent = query_param(req.query, "entity");
    std::string sys_prompt = query_param(req.query, "system");
    std::string effort = query_param(req.query, "reasoning_effort", "minimal");
    std::string user_text;
    int max_tokens = 384;
    double temp = 0.6;
    bool score_mood = true;
    bool do_speak = true;

    double stt_ms = 0.0, llm_ms = 0.0, llm_tps = 0.0, score_ms = 0.0, tts_prefill_ms = 0.0;

    const bool is_audio =
        (req.body.size() >= 44 && std::memcmp(req.body.data(), "RIFF", 4) == 0) ||
        to_lower_str(req.content_type).find("audio/") != std::string::npos ||
        to_lower_str(req.content_type).find("multipart/form-data") != std::string::npos;

    if (is_audio) {
      const std::byte* audio_ptr = req.body.data();
      std::size_t audio_len = req.body.size();
      if (to_lower_str(req.content_type).find("multipart/form-data") != std::string::npos) {
        if (!extract_multipart_file(req.content_type, req.body, audio_ptr, audio_len)) {
          send_json(fd, 400, "{\"ok\":false,\"error\":\"invalid multipart audio\"}");
          ::close(fd);
          return;
        }
      }
      const auto t0 = std::chrono::steady_clock::now();
      std::string stt_j, err;
      if (!st->transcribe_audio_bytes(audio_ptr, audio_len, stt_j, &err)) {
        send_json(fd, 400, "{\"ok\":false,\"error\":\"" + json::escape(err) + "\"}");
        ::close(fd);
        return;
      }
      stt_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
      (void)json::get_string(stt_j, "text", user_text);
    } else {
      (void)json::get_string(body_sv, "entity", ent);
      (void)json::get_string(body_sv, "text", user_text);
      (void)json::get_string(body_sv, "system", sys_prompt);
      (void)json::get_string(body_sv, "reasoning_effort", effort);
      (void)json::get_int(body_sv, "max_tokens", max_tokens);
      (void)json::get_number(body_sv, "temperature", temp);
      (void)json::get_bool(body_sv, "score_mood", score_mood);
      (void)json::get_bool(body_sv, "speak", do_speak);
    }
    if (ent.empty()) {
      std::lock_guard<std::mutex> tlk(st->tel_mu);
      ent = st->entity;
    }
    if (user_text.empty()) {
      send_json(fd, 400, "{\"ok\":false,\"error\":\"empty user text or silent audio\"}");
      ::close(fd);
      return;
    }

    // Step 2: Inkling 2 Mini reply (cooperatively yields every <=24 ms to Hard-RT avatar chunks!)
    std::string reply_text = user_text;
    std::string reasoning_text;
    if (st->llm_id != kInvalidModelId) {
      reply_text.clear();
      if (sys_prompt.empty()) {
        sys_prompt = "You are " + ent +
                     ", a warm, witty real-time AI voice and video presence running locally on one "
                     "DGX Spark. Reply naturally in one or two short spoken sentences without "
                     "markdown or lists.";
      }
      std::ostringstream chat_req;
      chat_req << "{\"messages\":[{\"role\":\"system\",\"content\":\"" << json::escape(sys_prompt)
               << "\"},{\"role\":\"user\",\"content\":\"" << json::escape(user_text)
               << "\"}],\"max_tokens\":" << max_tokens << ",\"temperature\":" << temp
               << ",\"reasoning_effort\":\"" << json::escape(effort) << "\"}";
      const auto t0 = std::chrono::steady_clock::now();
      std::string llm_j, err;
      bool ok = false;
      {
        BgGpuGuard lk(st->gpu_lock);
        ok = st->host->command(st->llm_id, "chat", chat_req.str(), &llm_j, nullptr, &err);
      }
      llm_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
      if (!ok) {
        send_json(fd, 500, "{\"ok\":false,\"error\":\"LLM failed: " + json::escape(err) + "\"}");
        ::close(fd);
        return;
      }
      if (std::size_t mpos = llm_j.find("\"message\":{"); mpos != std::string::npos) {
        std::string_view msv(llm_j.data() + mpos + 10, llm_j.size() - mpos - 10);
        (void)json::get_string(msv, "content", reply_text);
        (void)json::get_string(msv, "reasoning_content", reasoning_text);
      }
      if (std::size_t tpos = llm_j.find("\"timing\":{"); tpos != std::string::npos) {
        std::string_view tsv(llm_j.data() + tpos + 9, llm_j.size() - tpos - 9);
        (void)json::get_number(tsv, "tok_per_sec", llm_tps);
      }
    }

    // Step 3: SparkScore mood + gesture direction in ONE single forward pass!
    std::string scored_mood, scored_gesture;
    if (score_mood && st->scorer_id != kInvalidModelId && !reply_text.empty()) {
      const std::string score_ctx =
          "User: " + user_text + "\n" + ent + ": " + reply_text;
      std::ostringstream sc_req;
      sc_req << "{\"state\":\"" << json::escape(score_ctx)
             << "\",\"questions\":{"
                "\"mood\":{\"type\":\"choice\",\"instructions\":\"Best facial mood for the assistant's reply.\","
                "\"criteria\":{\"warm\":\"Warm, friendly, encouraging\",\"playful\":\"Playful, witty, upbeat\","
                "\"curious\":\"Curious, interested, thoughtful\",\"laugh\":\"Laughing, joyful, celebratory\","
                "\"smug\":\"Confident, cheeky, playful pride\",\"uneasy\":\"Serious, concerned, uneasy\"}},"
                "\"gesture\":{\"type\":\"choice\",\"instructions\":\"Best subtle physical gesture while speaking.\","
                "\"criteria\":{\"none\":\"Natural speech without an explicit gesture\","
                "\"nod\":\"Affirmative nod of agreement\",\"wave\":\"Friendly wave or greeting\"}}}}";
      const auto t0 = std::chrono::steady_clock::now();
      std::string sc_j;
      bool ok = false;
      {
        BgGpuGuard lk(st->gpu_lock);
        ok = st->host->command(st->scorer_id, "systemone", sc_req.str(), &sc_j);
      }
      score_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
      if (ok) {
        std::string_view ans_obj, m_ans, g_ans;
        if (json::get_object(sc_j, "answers", ans_obj)) {
          if (json::get_object(ans_obj, "mood", m_ans)) (void)json::get_string(m_ans, "choice", scored_mood);
          if (json::get_object(ans_obj, "gesture", g_ans)) {
            (void)json::get_string(g_ans, "choice", scored_gesture);
          }
        }
        if (scored_gesture == "none") scored_gesture.clear();
      }
    }

    // Step 4: Queue Drama 3 + VideoPresence live A+V with scored mood/gesture
    if (do_speak && st->drama_id != kInvalidModelId && !reply_text.empty()) {
      LiveEngineState::SpeakPendingGuard sp_guard(st, true);
      RtGpuGuard lk(st->gpu_lock);
      st->barge_epoch.fetch_add(1, std::memory_order_release);
      st->speech_chunk0_done.store(false, std::memory_order_release);
      st->gpu_lock.wake_waiters();
      st->discard_unsent_idle_slices();
      if (!ent.empty() && ent != st->entity) {
        st->entity = ent;
        if (st->fh_id != kInvalidModelId) {
          (void)st->host->command(st->fh_id, "switch_entity",
                                  "{\"entity\":\"" + json::escape(ent) + "\",\"mood\":\"" +
                                      json::escape(scored_mood.empty() ? st->mood : scored_mood) + "\"}");
        }
      }
      if (!scored_mood.empty() || !scored_gesture.empty()) {
        std::ostringstream dir;
        dir << "{";
        if (!scored_mood.empty()) {
          st->mood = scored_mood;
          dir << "\"mood\":\"" << json::escape(scored_mood) << "\"";
        }
        if (!scored_mood.empty() && !scored_gesture.empty()) dir << ",";
        if (!scored_gesture.empty()) dir << "\"gesture\":\"" << json::escape(scored_gesture) << "\"";
        dir << "}";
        if (st->fh_id != kInvalidModelId) (void)st->host->command(st->fh_id, "direct", dir.str());
      }
      auto segs = split_speech_segments(reply_text);
      if (segs.empty()) segs.push_back(reply_text);
      st->pending_texts.clear();
      st->pending_pcm_44k.clear();
      st->pending_pcm_44k.insert(st->pending_pcm_44k.end(), kLeadInPcm44Samples, 0.0f);
      const std::string voice_reg =
          (scored_mood == "warm" || scored_mood == "curious" || scored_mood == "playful" ||
           scored_mood == "excited" || scored_mood == "soft" || scored_mood == "thoughtful")
              ? scored_mood
              : std::string{};
      for (auto& s : segs) {
        LiveEngineState::QueuedSpeechSeg item;
        item.text = std::move(s);
        item.voice_register = voice_reg;
        st->pending_texts.push_back(std::move(item));
      }
      st->speech_was_active = true;
      st->speech_active_atomic.store(true, std::memory_order_release);
      st->settle_chunks_left = 1;
      std::string out_j;
      if (st->start_next_segment_locked(&out_j)) {
        (void)json::get_number(out_j, "prefill_ms", tts_prefill_ms);
      }
      st->refresh_telemetry_locked();
    }

    const double total_ms =
        std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t_turn0).count();
    std::ostringstream resp;
    resp << "{\"ok\":true,\"entity\":\"" << json::escape(ent)
         << "\",\"transcript\":\"" << json::escape(user_text)
         << "\",\"reply\":\"" << json::escape(reply_text) << "\"";
    if (!reasoning_text.empty()) {
      resp << ",\"reasoning_content\":\"" << json::escape(reasoning_text) << "\"";
    }
    resp << ",\"mood\":\"" << json::escape(scored_mood.empty() ? st->mood : scored_mood)
         << "\",\"gesture\":\"" << json::escape(scored_gesture)
         << "\",\"spoke\":" << ((do_speak && st->drama_id != kInvalidModelId) ? "true" : "false")
         << ",\"timing\":{\"stt_ms\":" << stt_ms << ",\"llm_ms\":" << llm_ms
         << ",\"llm_tok_per_sec\":" << llm_tps << ",\"score_ms\":" << score_ms
         << ",\"tts_prefill_ms\":" << tts_prefill_ms << ",\"total_ms\":" << total_ms << "}}";
    send_json(fd, 200, resp.str());
    ::close(fd);
    return;
  }

  send_json(fd, 404, "{\"ok\":false,\"error\":\"not found\"}");
  ::close(fd);
}

}  // namespace

int run_avatar_server(SparkleHost& host, const AvatarServerConfig& cfg) {
  LiveEngineState st;
  st.host = &host;
  st.profile = cfg.profile.empty() ? "full-128g" : cfg.profile;
  st.scene_cache_dir = cfg.scene_cache_dir;
  st.rebind_slots_locked();
  st.entity = cfg.default_entity;
  st.mood = cfg.default_mood;
  st.preset_dir = cfg.preset_dir;
  st.load_secs = cfg.load_secs;

  host.set_gpu_yield_hook(&yield_gpu_for_rt, &st, &begin_gpu_io, &end_gpu_io);

  // Auto-discover co-located staged-NVMe Gemma-4 + LTX-2.5 prompt encoder (`0 GiB` steady-state!)
  // inside any resident or dormant `ltx25` pack directory so arbitrary free-text prompts work
  // out of the box with zero extra CLI flags!
  if (st.ltx_enc_id == kInvalidModelId) {
    namespace fs = std::filesystem;
    std::vector<std::string> candidate_dirs;
    if (const SparklePack* dp = host.find_dormant_pack("ltx25")) {
      // Beside the weights first: a private manifest for hand-made avatars sits in a folder of
      // its own and points at a published pack's files.
      if (!dp->weights_path.empty()) {
        candidate_dirs.push_back(fs::path(dp->weights_path).parent_path().string());
      }
      if (!dp->base_dir.empty()) candidate_dirs.push_back(dp->base_dir);
    }
    if (st.ltx23_id != kInvalidModelId) {
      std::string eref_j, rp, pack_dir;
      if (host.command(st.ltx23_id, "entity_ref", "{}", &eref_j)) {
        if (json::get_string(eref_j, "pack_dir", pack_dir) && !pack_dir.empty()) {
          candidate_dirs.push_back(pack_dir);
        }
        if (json::get_string(eref_j, "ref_path", rp) && !rp.empty()) {
          candidate_dirs.push_back(fs::path(rp).parent_path().string());
        }
      }
    }
    // Each folder once, in order: a pack's weights usually sit in its own folder.
    std::vector<std::string> dirs;
    for (const auto& d : candidate_dirs) {
      if (std::find(dirs.begin(), dirs.end(), d) == dirs.end()) dirs.push_back(d);
    }
    for (const auto& dir : dirs) {
      const std::string g_path = dir + "/ltx25_text_enc_nvfp4.glit";
      const std::string e_path = dir + "/gemma4_embed_bf16.bin";
      const std::string t_path = dir + "/gemma4_tokenizer.json";
      if (fs::exists(g_path) && fs::exists(e_path) && fs::exists(t_path)) {
        SparklePack ep{};
        ep.pack_path = dir;
        ep.base_dir = dir;
        ep.arch = "ltx25_enc";
        ep.name = "ltx25-gemma4-enc-nvfp4";
        ep.weights_path = g_path;
        ep.assets["text_enc_glit"] = g_path;
        ep.assets["text_enc_embed"] = e_path;
        ep.assets["text_enc_tokenizer"] = t_path;
        ModelId enc_id = kInvalidModelId;
        std::string enc_err;
        if (host.load_sparkle(ep, &enc_id, &enc_err)) {
          st.ltx_enc_id = enc_id;
          std::printf("[glitter-presence] Auto-loaded 0-GiB staged LTX-2.5 Gemma-4 prompt encoder from %s\n",
                      dir.c_str());
          std::fflush(stdout);
          break;
        } else {
          std::fprintf(stderr, "[glitter-presence] LTX-2.5 prompt encoder auto-load warning: %s\n",
                       enc_err.c_str());
        }
      }
    }
  }

  // When `--entity` is omitted (defaults to "default"), adopt the active entity
  // loaded by FlashHead or Drama 3 so multi-pack and single-pack configs work
  // out of the box without requiring `--entity`.
  if (st.entity.empty() || st.entity == "default") {
    std::string detected;
    if (st.fh_id != kInvalidModelId) {
      std::string f_stat;
      if (host.command(st.fh_id, "status", "{}", &f_stat)) {
        std::string fe;
        if (json::get_string(f_stat, "entity", fe) && !fe.empty() && fe != "default") {
          detected = fe;
        }
      }
    }
    if (detected.empty() && st.drama_id != kInvalidModelId) {
      std::string d_stat;
      if (host.command(st.drama_id, "status", "{}", &d_stat)) {
        std::string de;
        if (json::get_string(d_stat, "entity", de) && !de.empty() && de != "default") {
          detected = de;
        }
      }
    }
    if (!detected.empty()) {
      st.entity = detected;
      std::printf("[glitter-presence] Auto-selected loaded entity: %s\n", st.entity.c_str());
      std::fflush(stdout);
    }
  }

  if (st.drama_id != kInvalidModelId && !st.entity.empty()) {
    (void)host.command(st.drama_id, "switch_entity",
                       "{\"entity\":\"" + json::escape(st.entity) + "\"}");
    if (host.cuda().ready()) {
      std::printf("[glitter-presence] Warming up Drama 3 voice reference prefixes (%s)...\n",
                  st.entity.c_str());
      std::fflush(stdout);
      std::string warm_j;
      if (host.command(st.drama_id, "warm_registers",
                       "{\"entity\":\"" + json::escape(st.entity) + "\"}", &warm_j)) {
        std::printf("[glitter-presence] Drama 3 prefix cache warm: %s\n", warm_j.c_str());
        std::fflush(stdout);
      } else {
        (void)host.command(st.drama_id, "speak",
                           "{\"text\":\"Hi.\",\"entity\":\"" + json::escape(st.entity) +
                               "\",\"max_frames\":1,\"stop_on_eos\":true}");
        (void)host.command(st.drama_id, "barge_in", "{}");
      }
    }
  }
  if (st.flashhead_id != kInvalidModelId && !st.entity.empty()) {
    (void)host.command(st.flashhead_id, "switch_entity",
                       "{\"entity\":\"" + json::escape(st.entity) + "\",\"mood\":\"" +
                           json::escape(cfg.default_mood) + "\"}");
  }
  if (st.ltx23_id != kInvalidModelId && !st.entity.empty()) {
    (void)host.command(st.ltx23_id, "switch_entity",
                       "{\"entity\":\"" + json::escape(st.entity) + "\",\"mood\":\"" +
                           json::escape(cfg.default_mood) + "\"}");
  }
  if (host.cuda().ready()) {
    if (st.flashhead_id != kInvalidModelId) {
      std::string w_err;
      std::printf("[glitter-presence] Warming up flashhead VideoPresence CUDA Graphs (24f chunks)...\n");
      std::fflush(stdout);
      if (!host.command(st.flashhead_id, "warmup", "{}", nullptr, nullptr, &w_err)) {
        std::fprintf(stderr, "[glitter-presence] flashhead warmup warning: %s\n", w_err.c_str());
      }
      // Auto-load any persisted dynamically forged gestures from dynamic_pack_dir
      std::string lp_j;
      if (host.command(st.flashhead_id, "load_dynamic_pack",
                       "{\"dir\":\"" + json::escape(st.dynamic_pack_dir()) + "\",\"entity\":\"" +
                           json::escape(cfg.default_entity) + "\"}",
                       &lp_j)) {
        std::printf("[glitter-presence] FlashHead dynamic pack: %s\n", lp_j.c_str());
        std::fflush(stdout);
      }
    }
    if (st.ltx23_id != kInvalidModelId) {
      std::string w_err;
      std::printf("[glitter-presence] Warming up %s VideoPresence CUDA Graphs (56f chunks)...\n",
                  st.ltx_arch.c_str());
      std::fflush(stdout);
      if (!host.command(st.ltx23_id, "warmup", "{}", nullptr, nullptr, &w_err)) {
        std::fprintf(stderr, "[glitter-presence] %s warmup warning: %s\n", st.ltx_arch.c_str(),
                     w_err.c_str());
      }
    }
    if (st.fh_id != kInvalidModelId && st.fh_id != st.flashhead_id && st.fh_id != st.ltx23_id) {
      std::string w_err;
      (void)host.command(st.fh_id, "warmup", "{}", nullptr, nullptr, &w_err);
    }
  }
  {
    RtGpuGuard lk(st.gpu_lock);
    st.refresh_telemetry_locked();
  }

  int srv = ::socket(AF_INET, SOCK_STREAM, 0);
  if (srv < 0) {
    host.set_gpu_yield_hook(nullptr, nullptr);
    std::fprintf(stderr, "[glitter-presence] socket() failed\n");
    return 1;
  }
  int reuse = 1;
  ::setsockopt(srv, SOL_SOCKET, SO_REUSEADDR, &reuse, sizeof(reuse));

  sockaddr_in addr{};
  addr.sin_family = AF_INET;
  addr.sin_port = htons(cfg.port);
  if (::inet_pton(AF_INET, cfg.bind_host.c_str(), &addr.sin_addr) != 1) {
    addr.sin_addr.s_addr = INADDR_ANY;
  }
  if (::bind(srv, reinterpret_cast<sockaddr*>(&addr), sizeof(addr)) != 0 ||
      ::listen(srv, 32) != 0) {
    host.set_gpu_yield_hook(nullptr, nullptr);
    std::fprintf(stderr, "[glitter-presence] bind/listen on %s:%u failed\n", cfg.bind_host.c_str(),
                 cfg.port);
    ::close(srv);
    return 1;
  }

  g_stop_server.store(false);
  ::signal(SIGINT, handle_sigint);
  ::signal(SIGTERM, handle_sigint);
  ::signal(SIGPIPE, SIG_IGN);

  std::printf(
      "[glitter-presence] Listening on http://%s:%u (profile=%s | Sparkles: %zu resident, %zu dormant | "
      "tts=%d video=%s(%df) stt=%d scorer=%d embed=%d llm=%s img=%d | Arena: %.2f GiB | Carveout: %.0f MiB | load: %.2fs)\n",
      cfg.bind_host.c_str(), cfg.port, st.profile.c_str(), host.loaded_slots().size(),
      host.dormant_slots().size(), st.drama_id != kInvalidModelId ? 1 : 0,
      st.fh_id != kInvalidModelId ? (st.video_arch.empty() ? "on" : st.video_arch.c_str()) : "off",
      st.video_chunk_frames, st.stt_id != kInvalidModelId ? 1 : 0,
      st.scorer_id != kInvalidModelId ? 1 : 0, st.embed_id != kInvalidModelId ? 1 : 0,
      st.llm_id != kInvalidModelId ? (st.llm_arch.empty() ? "on" : st.llm_arch.c_str()) : "off",
      st.has_image_gen_capability() ? 1 : 0,
      static_cast<double>(host.weights().used_bytes()) / (1024.0 * 1024.0 * 1024.0),
      static_cast<double>(host.display_carveout_bytes()) / (1024.0 * 1024.0), cfg.load_secs);
  std::fflush(stdout);

  // Background idle PLE re-promoter: if SparkQwen's 19 GiB resident PLE table was demoted to mmap
  // to make UMA headroom for LTX-2.5 / Qwen-Image, silently re-promote it back to GPU-resident
  // once media activity has been quiet for `cooldown_sec` (default 90s) and LTX is unloaded.
  // Phase-1 NVMe streaming runs under `ScopedGpuIoSuspend` with 8 ms cancellation if new media
  // arrives, so FlashHead + Foreground Bank-0 LLM + new Dreams are never blocked.
  std::thread ple_repromote_thread([&st]() {
    int cooldown_sec = 90;
    if (const char* env_cd = std::getenv("GLITTER_PLE_REPROMOTE_SEC"); env_cd && env_cd[0] != '\0') {
      const int v = std::atoi(env_cd);
      if (v >= 5) cooldown_sec = v;
    }
    const std::int64_t cooldown_ms = static_cast<std::int64_t>(cooldown_sec) * 1000LL;
    auto is_cancelled = +[](void* u) noexcept -> bool {
      auto* s = static_cast<LiveEngineState*>(u);
      return g_stop_server.load(std::memory_order_acquire) ||
             (s && s->ple_promote_cancel.load(std::memory_order_acquire));
    };
    while (!g_stop_server.load(std::memory_order_acquire)) {
      for (int i = 0; i < 25 && !g_stop_server.load(std::memory_order_acquire); ++i) {
        std::this_thread::sleep_for(std::chrono::milliseconds(200));
      }
      if (g_stop_server.load(std::memory_order_acquire)) break;
      if (!st.ple_demoted_for_media.load(std::memory_order_acquire)) continue;
      if (st.llm_id == kInvalidModelId || st.llm_arch != "sparkqwen") continue;
      if (st.ltx_resident_atomic.load(std::memory_order_acquire)) continue;
      if (st.perform_in_flight.load(std::memory_order_acquire)) continue;
      if (st.speech_active_atomic.load(std::memory_order_acquire) ||
          st.speak_pending.load(std::memory_order_acquire) > 0) {
        continue;
      }
      {
        std::lock_guard<std::mutex> flk(st.forge_mu);
        if (!st.forging_gestures.empty()) continue;
      }
      const std::int64_t last_ms = st.last_media_activity_ms.load(std::memory_order_acquire);
      if (last_ms > 0 && (LiveEngineState::steady_now_ms() - last_ms) < cooldown_ms) continue;
      if (LiveEngineState::host_mem_available_gib() < 32.0) continue;

      st.ple_promote_cancel.store(false, std::memory_order_release);
      BgMediaGpuGuard lk(st.gpu_lock);
      if (g_stop_server.load(std::memory_order_acquire) ||
          st.ple_promote_cancel.load(std::memory_order_acquire)) {
        continue;
      }
      if (st.ltx23_id != kInvalidModelId || st.perform_in_flight.load(std::memory_order_acquire)) {
        continue;
      }
      {
        std::lock_guard<std::mutex> flk(st.forge_mu);
        if (!st.forging_gestures.empty()) continue;
      }
      if (LiveEngineState::host_mem_available_gib() < 32.0) continue;

      CancelScope cscope(is_cancelled, &st);
      std::string resp, err;
      if (st.host->command(st.llm_id, "set_ple_mode", "{\"mode\":\"resident\"}", &resp, nullptr,
                           &err)) {
        st.llm_ple_mode.store(2, std::memory_order_release);
        st.ple_demoted_for_media.store(false, std::memory_order_release);
        st.refresh_telemetry_locked();
        std::fprintf(stderr,
                     "[glitter-uma] Idle cooldown (%ds) elapsed -> re-promoted SparkQwen PLE to "
                     "resident (MemAvail=%.2f GiB) %s\n",
                     cooldown_sec, LiveEngineState::host_mem_available_gib(), resp.c_str());
      } else if (err == "cancelled") {
        std::fprintf(stderr,
                     "[glitter-uma] Aborted idle SparkQwen PLE re-promotion for incoming media "
                     "(MemAvail=%.2f GiB)\n",
                     LiveEngineState::host_mem_available_gib());
      } else if (!err.empty()) {
        std::fprintf(stderr, "[glitter-uma] Idle SparkQwen PLE re-promotion deferred: %s\n",
                     err.c_str());
        st.note_media_activity_now();
      }
    }
  });

  while (!g_stop_server.load()) {
    fd_set rfds;
    FD_ZERO(&rfds);
    FD_SET(srv, &rfds);
    timeval tv{0, 200'000};
    const int ready = ::select(srv + 1, &rfds, nullptr, nullptr, &tv);
    if (ready <= 0) continue;
    sockaddr_in cli{};
    socklen_t clen = sizeof(cli);
    const int cfd = ::accept(srv, reinterpret_cast<sockaddr*>(&cli), &clen);
    if (cfd < 0) continue;
    {
      std::lock_guard<std::mutex> lk(st.join_mu);
      ++st.active_clients;
    }
    std::thread(handle_client, cfd, &st).detach();
  }

  ::close(srv);
  st.ple_promote_cancel.store(true, std::memory_order_release);
  if (ple_repromote_thread.joinable()) ple_repromote_thread.join();
  {
    std::unique_lock<std::mutex> lk(st.join_mu);
    st.join_cv.wait(lk, [&] { return st.active_clients == 0; });
  }
  host.set_gpu_yield_hook(nullptr, nullptr);
  return 0;
}

}  // namespace glitter
