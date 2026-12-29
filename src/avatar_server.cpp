#include "glitter/avatar_server.hpp"
#include "glitter/motion_history.hpp"
#include "glitter/live_detail.hpp"
#include <memory>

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
#include <charconv>
#include <chrono>
#include <cmath>
#include <condition_variable>
#include <cstdio>
#include <cstring>
#include <deque>
#include <filesystem>
#include <fstream>
#include <mutex>
#include <functional>
#include <optional>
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
#include "glitter/speech_onset.hpp"

namespace glitter {

namespace {

constexpr std::uint32_t kPcm44Rate = 44100;
constexpr std::size_t kChunkPcm44Samples = 42336;   // 960 ms @ 44.1 kHz (24f @ 25 fps)
constexpr std::size_t kW2vWin16kSamples = 32000;    // 2.0 s @ 16 kHz
constexpr std::size_t kChunkPcm16kSamples = 15360;  // 960 ms @ 16 kHz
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

/// Somebody is waiting for a live take. A fourth step is the last that shows in it, but for the pass that puts
/// away what a pose holds.
constexpr const char* kLiveTakeSteps = ",\"steps\":4";
constexpr const char* kPosedTakeSteps = ",\"steps\":6";

/// The seed the caller gave, or 0 for the painter to pick one: films may share a seed, pictures must not.
int picture_seed(std::string_view body) {
  int seed = 0;
  (void)json::get_int(body, "seed", seed);
  return seed;
}

struct TempFile {
  std::string path;
  TempFile() = default;
  TempFile(const TempFile&) = delete;
  TempFile& operator=(const TempFile&) = delete;
  ~TempFile() {
    std::error_code ec;
    if (!path.empty()) std::filesystem::remove(path, ec);
  }
};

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
  std::string atd_playing;
  std::string sparklive_bank;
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
      } else if (k == "x-atd-playing") {
        req.atd_playing = std::string(v);
      } else if (k == "x-sparklive-bank") {
        req.sparklive_bank = std::string(v);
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

std::string url_decoded(std::string_view text) {
  std::string out;
  for (std::size_t i = 0; i < text.size(); ++i) {
    unsigned byte = 0;
    if (text[i] == '%' && i + 2 < text.size() &&
        std::from_chars(text.data() + i + 1, text.data() + i + 3, byte, 16).ptr == text.data() + i + 3) {
      out += static_cast<char>(byte), i += 2;
    } else {
      out += text[i] == '+' ? ' ' : text[i];
    }
  }
  return out;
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
  if (!req.sparklive_bank.empty()) {
    char* ep = nullptr;
    const long b = std::strtol(req.sparklive_bank.c_str(), &ep, 10);
    if (ep != req.sparklive_bank.c_str() && b >= 0 && b <= 2) {
      return static_cast<int>(b);
    }
  }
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

/// Filming with the full model: guided steps, away from another prompt, then the distilled model's last steps.
struct GuidedFilm {
  int steps = 0;  // about 30; 0 is the distilled model alone
  int negative_steps = 0, finish_steps = 0;
  double guidance = 3.0;
  std::string negative;

  void read(std::string_view body) {
    (void)json::get_int(body, "guided_steps", steps);
    if (steps == 0) return;
    negative = "pc game, console game, video game, cartoon, childish, ugly";
    (void)json::get_int(body, "negative_steps", negative_steps);
    (void)json::get_int(body, "finish_steps", finish_steps);
    (void)json::get_number(body, "guidance", guidance);
    (void)json::get_string(body, "negative_prompt", negative);
  }
};

struct LiveEngineState {
  std::mutex stt_mu;
#if GLITTER_HAS_CUDA
  LiveDetail detail;
  std::mutex detail_mu;
  MemorySlab detail_room;  // a block's pictures and what they are enlarged to. Asking for memory halts a call
#endif
  /// A first block joins the idle pictures some time before its own first one is on screen. How long that usually takes.
  struct Seam {
    SpeechOnset::UsualTime times;  // one is sent at a time
    std::atomic<double> usual_ms{330.0};
    std::atomic<std::int64_t> joined_ms{0};  // when the one under way did
    void joined() { joined_ms.store(steady_now_ms(), std::memory_order_relaxed); }
    void sent() {
      if (const auto joined = joined_ms.exchange(0, std::memory_order_relaxed))
        usual_ms.store(times.took(steady_now_ms() - joined + SpeechOnset::unpack_ms), std::memory_order_relaxed);
    }
  };
  Seam line_seam, clip_seam;
  void picture_sent() { line_seam.sent(), clip_seam.sent(); }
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
  ModelId upscale_id{kInvalidModelId};
  ModelId atd_id{kInvalidModelId};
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
  std::unordered_set<std::string> forging_gestures;  // avatar and gesture pairs currently forging
  std::atomic<std::uint64_t> scene_gen{1};
  std::atomic<int> next_transition_ms{0};
  std::atomic<std::uint64_t> dream_req_seq{0};
  std::atomic<int> dream_staging_count{0};
  std::atomic<bool> perform_in_flight{false};
  std::atomic<bool> ltx_resident_atomic{false};
  std::atomic<int> llm_ple_mode{0};  // 0=none/unknown, 1=mmap, 2=resident
  std::atomic<bool> ple_demoted_for_media{false};
  std::atomic<bool> ple_promote_cancel{false};
  std::atomic<bool> ltx_enc_gave_way{false};  // to an image; it comes back once nothing is being made and nobody is on a call
  std::atomic<std::int64_t> last_media_activity_ms{0};
  int auto_return_fh_chunks_left{0};
  bool auto_return_fh_pending{false};
  bool holding_dream_loop{false};
  std::vector<std::byte> last_dream_chunk_rgb;
  std::vector<std::byte> dream_hold_frames;
  std::size_t dream_hold_cursor{0};
  double load_secs{0.0};
  std::atomic<std::int64_t> last_live_pull_ms{0};
  double reported_gpu_gib{-1.0};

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

  static double host_mem_total_gib() noexcept {
#if defined(__linux__)
    if (FILE* f = std::fopen("/proc/meminfo", "r")) {
      char line[128];
      unsigned long long total_kb = 0;
      while (std::fgets(line, sizeof(line), f)) {
        if (std::sscanf(line, "MemTotal: %llu kB", &total_kb) == 1) {
          std::fclose(f);
          return static_cast<double>(total_kb) / (1024.0 * 1024.0);
        }
      }
      std::fclose(f);
    }
#endif
    return 0.0;
  }

  /// Effective GPU/UMA free memory in GiB across both flat-UMA Linux hosts (DGX Spark GB10, where
  /// Linux MemAvailable includes reclaimable page cache) and split-VRAM / WSL2 hosts (RTX Spark
  /// N1X under Windows 11 + WSL2, where GPU VRAM 96 GiB >> Linux VM MemTotal 14.85 GiB).
  double gpu_or_uma_available_gib() const noexcept {
    const double host_avail = host_mem_available_gib();
    if (!host || !host->cuda().ready()) return host_avail;
    const double cuda_free =
        static_cast<double>(host->cuda().free_mem_bytes()) / (1024.0 * 1024.0 * 1024.0);
    const double cuda_total =
        static_cast<double>(host->cuda().info().total_mem_bytes) / (1024.0 * 1024.0 * 1024.0);
    const double host_total = host_mem_total_gib();
    if (host_total > 1.0 && cuda_total > host_total * 0.75 && cuda_total < host_total * 1.25) {
      return std::min(cuda_total, std::max(cuda_free, host_avail));
    }
    return cuda_free;
  }

  bool on_a_call() const noexcept {
    return steady_now_ms() - last_live_pull_ms.load(std::memory_order_relaxed) < 5000;
  }

  /// For the status only. Now and then the driver takes 0.7 s to answer, and a call would wait for
  /// it, so during one this is the last answer.
  double reported_gpu_avail_gib_locked() {
    if (reported_gpu_gib < 0.0 || !on_a_call()) reported_gpu_gib = gpu_or_uma_available_gib();
    return reported_gpu_gib;
  }

  ModelId effective_systemone_slot(std::string_view req_model = {}) const noexcept {
    if ((req_model == "sparkscore-d3" || req_model == "sparkscore-latest" ||
         req_model == "jev-latest") &&
        scorer_id != kInvalidModelId) {
      return scorer_id;
    }
    if ((req_model == "qwen4-bank2" || req_model == "qwen4-systemone" || req_model == "sparkqwen") &&
        llm_id != kInvalidModelId && llm_arch == "sparkqwen") {
      return llm_id;
    }
    if (llm_id != kInvalidModelId && llm_arch == "sparkqwen") return llm_id;
    if (scorer_id != kInvalidModelId) return scorer_id;
    return kInvalidModelId;
  }

  const char* systemone_backend_name() const noexcept {
    if (llm_id != kInvalidModelId && llm_arch == "sparkqwen") return "qwen4-bank2";
    if (scorer_id != kInvalidModelId) return "sparkscore-d3";
    return "none";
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
    const double avail_before = gpu_or_uma_available_gib();
    if (avail_before >= need_free_gib) return;
    if (llm_ple_mode.load(std::memory_order_acquire) == 1) return;  // Already mmap
    std::string resp, err;
    if (host->command(llm_id, "set_ple_mode", "{\"mode\":\"mmap\"}", &resp, nullptr, &err)) {
      llm_ple_mode.store(1, std::memory_order_release);
      ple_demoted_for_media.store(true, std::memory_order_release);
      refresh_telemetry_locked();
      const double avail_after = gpu_or_uma_available_gib();
      std::fprintf(stderr,
                   "[glitter-uma] %s requested %.1f GiB free (had %.2f GiB) -> demoted SparkQwen "
                   "PLE to mmap (now %.2f GiB free) %s\n",
                   reason ? reason : "media", need_free_gib, avail_before, avail_after,
                   resp.c_str());
    } else if (!err.empty()) {
      std::fprintf(stderr,
                   "[glitter-uma] WARNING: %s could not demote SparkQwen PLE (Avail=%.2f GiB): %s\n",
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

  /// A place changes to a new shot of itself with these pictures.
  void drift_into_shot(const std::string& popped) {
    bool shot = false;
    if (json::get_bool(popped, "new_shot", shot) && shot)
      next_transition_ms.store(1100, std::memory_order_release);
  }

  /// The next place takes the GPU. This one moves on through the pictures it still has, then
  /// stands still.
  bool hold_dream_locked() {
    if (last_dream_chunk_rgb.size() < kRgbFrameBytes) return false;
    dream_hold_frames.clear();
    std::vector<std::byte> more;
    std::string pj;
    bool shot = false;
    (void)host->command(fh_id, "cancel_idle", "{\"force\":true}");
    while (host->command(fh_id, "pop_chunk", "{}", &pj, &more) && !more.empty() &&
           !(json::get_bool(pj, "new_shot", shot) && shot))
      dream_hold_frames.insert(dream_hold_frames.end(), more.begin(), more.end());
    if (dream_hold_frames.empty())
      dream_hold_frames.assign(last_dream_chunk_rgb.end() - kRgbFrameBytes, last_dream_chunk_rgb.end());
    dream_hold_cursor = 0;
    holding_dream_loop = true;
    discard_unsent_idle_slices();
    return true;
  }

  void take_held_locked(int frames, std::vector<std::byte>& rgb, std::string& clip) {
    const std::size_t last = dream_hold_frames.size() / kRgbFrameBytes - 1;
    rgb.resize(static_cast<std::size_t>(frames) * kRgbFrameBytes);
    for (int i = 0; i < frames; ++i, ++dream_hold_cursor) {
      std::memcpy(rgb.data() + static_cast<std::size_t>(i) * kRgbFrameBytes,
                  dream_hold_frames.data() + std::min(dream_hold_cursor, last) * kRgbFrameBytes, kRgbFrameBytes);
    }
    clip = "dream_hold_" + active_scene;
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
      // A scene's next pictures were under way. Left there, they keep the model from filming.
      if (ltx23_id != kInvalidModelId && fh_id == ltx23_id)
        (void)host->command(ltx23_id, "cancel_idle", "{\"force\":true}");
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
    upscale_id = kInvalidModelId;
    atd_id = kInvalidModelId;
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
      else if (s.arch == "upscale") upscale_id = s.id;
      else if (s.arch == "atd") atd_id = s.id;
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

  std::string find_dormant_embedder() const {
    if (!host) return {};
    for (const auto& d : host->dormant_slots()) {
      if (d.name.find("embed") != std::string::npos) return d.name;
    }
    return {};
  }

  bool has_image_gen_capability() const {
    return image_gen_id != kInvalidModelId || !find_dormant_image_arch().empty();
  }

  // Only a picture or a film that nobody waits for gives up its physical slot here. The media
  // lease stays held, so another job cannot swap out this model mid-step.
  struct GivesWay {
    static inline thread_local std::int64_t until_ms = 0;
    static inline thread_local bool opens = false;  // a scene
    static inline thread_local bool spare = false;  // it has all the time, and is left unfinished for any other
    explicit GivesWay(std::int64_t for_ms, bool is_spare = false, bool opens_scene = false) {
      until_ms = for_ms ? steady_now_ms() + (is_spare ? 240000 : for_ms) : 0;
      spare = is_spare;
      opens = opens_scene;
    }
    ~GivesWay() {
      until_ms = 0;
      spare = false;
    }
    GivesWay(const GivesWay&) = delete;
    GivesWay& operator=(const GivesWay&) = delete;
  };
  std::atomic<std::int64_t> last_live_input_ms{0};
  std::atomic<std::int64_t> caller_talks_ms{0};  // before there is a word of it to write down
  std::atomic<std::int64_t> awaited_since_ms{0};  // when the scene somebody waits to see was asked for
  std::atomic<std::uint64_t> sent_scene_gen{0};  // the last scene a viewer was sent pictures of

  // While nobody watches, decode the clips the avatar rests on, so that the next call finds them ready.
  void rest_clips_ready() {
    for (int had = -1, has = 0; has > had && steady_now_ms() - last_live_pull_ms.load(std::memory_order_relaxed) > 1500;) {
      if (!gpu_lock.try_lock_bg_immediate()) return;
      struct Unlock {
        PriorityGpuLock& lock;
        ~Unlock() { lock.unlock_bg(); }
      } unlock{gpu_lock};
      if (fh_id == kInvalidModelId || video_arch != "flashhead") return;
      std::string reply;
      had = has;
      if (!host->command(fh_id, "cache_idle_block", "{}", &reply) || !json::get_int(reply, "cached", has)) return;
    }
  }

  /// Something for a dream of herself: before she enters it, or while she is there. What her next word needs is `now`.
  bool for_scene(const char* cmd, const std::string& args, bool opens, std::string* json_out = nullptr, std::string* err_out = nullptr,
                 bool now = false) {
    const GivesWay scope(now ? 0 : 15000, false, opens);
    BgMediaGpuGuard lk(gpu_lock);
    return flashhead_id != kInvalidModelId && host->command(flashhead_id, cmd, args, json_out, nullptr, err_out);
  }

  bool wanted() const noexcept { return !(GivesWay::spare && gpu_lock.has_media_waiting()); }

  void yield_media_for_speech() noexcept {
    if (!GivesWay::until_ms) return;
    const auto busy = [&]() {
      const auto now = steady_now_ms();
      return now < GivesWay::until_ms && wanted() && !gpu_lock.has_awaited_media() &&
             now - last_live_pull_ms.load(std::memory_order_relaxed) < 1800 &&
             SpeechOnset::gives_way(GivesWay::opens, now - std::max(last_live_input_ms.load(std::memory_order_relaxed),
                                                                    caller_talks_ms.load(std::memory_order_relaxed)),
                                    speak_pending.load(std::memory_order_acquire) > 0,
                                    speech_active_atomic.load(std::memory_order_acquire),
                                    speech_chunk0_done.load(std::memory_order_acquire));
    };
    if (!busy() || !gpu_lock.suspend_bg_media_for_io([&]() { (void)host->cuda().sync(); }, true)) return;
    while (busy()) std::this_thread::sleep_for(std::chrono::milliseconds(10));
    gpu_lock.resume_bg_media_after_io();
  }

  /// Put the picture FlashHead is living in first in an image request, as a file that lasts as long as `file`.
  bool stage_portrait(std::string& body, TempFile& file, std::string* err_out) {
    file.path = "/tmp/glitter_stage_" + std::to_string(::getpid()) + "_" + std::to_string(steady_now_ms()) + ".png";
    RtGpuGuard lk(gpu_lock);
    if (flashhead_id == kInvalidModelId || fh_id != flashhead_id) {
      if (err_out) *err_out = "no face is on stage";
      return false;
    }
    if (!host->command(flashhead_id, "get_live_anchor_rgb",
                       "{\"png_path\":\"" + json::escape(file.path) + "\"}", nullptr, nullptr, err_out)) return false;
    const auto open = body.find('{');
    if (open == std::string::npos) return false;
    body.insert(open + 1, "\"image_path\":\"" + json::escape(file.path) + "\",");
    return true;
  }

  /// For media the caller waits to see. A model that is not loaded yet makes room first, and that
  /// needs the LLM at rest between two replies, not between two tokens.
  void put_first(std::optional<AwaitedMedia>& awaited, bool loaded) {
    if (!loaded) return;
    awaited_since_ms.store(steady_now_ms(), std::memory_order_relaxed);
    awaited.emplace(gpu_lock);
  }

  static constexpr double kImageRoomGib = 7.5;

  bool run_image_sparkle_command(std::string_view cmd, std::string_view body_sv,
                                 std::string* out_j, std::string* err_out) {
    if (!host) {
      if (err_out) *err_out = "SparkleHost unavailable";
      return false;
    }
    note_media_activity_and_cancel_ple_promote();
    // It waits for a line to end, unless somebody is waiting to see it. Either way it gives way as it goes.
    bool now = false;
    std::string scene;  // the one it is for: over, there is nothing to paint
    (void)json::get_bool(body_sv, "now", now);
    (void)json::get_string(body_sv, "scene", scene);
    std::optional<AwaitedMedia> awaited;
    if (now) put_first(awaited, image_gen_id != kInvalidModelId);
    BgMediaGpuGuard lk(gpu_lock);
    if (!scene.empty() && scene != active_scene) {
      if (err_out) *err_out = kSceneOver;
      return false;
    }
    const GivesWay scope(now ? 0 : 12000, !scene.empty());
    yield_media_for_speech();
    // An image model that is not all in memory needs what the film model's prompt encoder rests in.
    const auto* painter = host->slot(image_gen_id);
    if (ltx_enc_id != kInvalidModelId && !(painter && painter->resident_weight_bytes()) &&
        gpu_or_uma_available_gib() < kImageRoomGib &&
        host->command(ltx_enc_id, "give_way", "{}")) {
      ltx_enc_gave_way.store(true, std::memory_order_release);
    }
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
    ensure_uma_headroom_for_media_locked(kImageRoomGib, "qwen_image");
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
  static constexpr const char* kSceneOver = "that scene is over";
  static constexpr const char* kSceneShowing =
      "a scene is showing or opening, and the same model films clips. Try again when it closes";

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
    // One video model draws the scene a call is in and films clips. Halfway through one it cannot
    // do the other, and between a scene's chunks a take would replace what the scene is made of.
    if (dream_staging_count.load(std::memory_order_acquire) > 0 || holding_dream_loop ||
        (ltx23_id != kInvalidModelId && fh_id == ltx23_id)) {
      if (err_out) *err_out = kSceneShowing;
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
      if (hold_dream_locked()) {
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
  std::timed_mutex interactive_score_mu;  // one is answered at a time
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
    int max_history_frames{180};
    std::string extra_refs{};
    int resumed{0};           // times she stopped in this line and went on with what was left of it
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
    // Moderated Drama 3 sampling + CFG=1.5 speaker guidance keeps voice identity tightly locked
    // from Turn 1 onward while preserving laughs, sighs, question intonation, and whispers (CFG=1).
    if (reg == "whisper") return {0.80, 0.85, 1.00, 0.78, 0.85, 30};
    if (reg == "warm") return {0.80, 0.85, 1.50, 0.78, 0.85, 30};
    if (reg == "curious") return {0.82, 0.86, 1.50, 0.78, 0.85, 30};
    if (reg == "playful") return {0.85, 0.86, 1.50, 0.80, 0.85, 30};
    if (reg == "excited") return {0.85, 0.86, 1.50, 0.80, 0.85, 30};
    if (reg == "soft") return {0.80, 0.85, 1.50, 0.78, 0.85, 30};
    if (reg == "thoughtful") return {0.80, 0.85, 1.50, 0.78, 0.85, 30};
    return {0.80, 0.85, 1.50, 0.78, 0.85, 30};
  }
  SpeechOnset speech_onset;
  LiveSilence decoder_silence;
  QueuedSpeechSeg saying;
  std::uint64_t silent_decodes{0};
  const bool guard_live_silence = [] {
    const char* option = std::getenv("GLITTER_LIVE_SILENCE_GUARD");
    return !option || std::string_view(option) != "0";
  }();

  std::vector<std::string> live_segments(const std::string& text) const {
    if (guard_live_silence) {
      const auto cut = soft_sentence_boundary(text);
      if (cut != std::string::npos) return {text.substr(0, cut), text.substr(cut + 1)};
    }
    return split_speech_segments(text);
  }
  bool supports_short_onset{false};

  // Start only after this generation owns the live queues. A speculative
  // prefill never advances the active face or its audio cursor.
  void begin_onset_locked(bool requested) {
    const char* option = std::getenv("GLITTER_LIVE_SHORT_ONSET");
    const std::string_view opening = option ? option : "1";
    speech_onset.start(barge_epoch.load(std::memory_order_acquire),
                       requested && supports_short_onset && opening != "0", opening == "paced");
  }

  bool live_segment_continued_{false};
  std::uint32_t room_air_rng_{0xA511E9B3u};
  float room_air_lp_{0.0f};
  std::deque<float> pending_pcm_44k;
  bool line_opens{false};   // and nothing of it was heard yet
  bool line_unmade{false};  // nor painted
  std::int64_t voice_due_ms{0};  // its turn, when it was made before that
  int way_left{0};  // quiet blocks she still has to come home, with the one being made. A line nobody sees keeps them
  /// Before anything else of a line that starts now, and may be shown in `hold_ms`.
  void line_begins_locked(int hold_ms = 0) {
    if (!line_unmade && speech_was_active) way_left = std::max(1, settle_chunks_left);
    line_opens = line_unmade = true;
    voice_due_ms = hold_ms > 0 ? steady_now_ms() + hold_ms : 0;
  }
  std::deque<QueuedSpeechSeg> pending_texts;
  std::vector<float> rolling_w2v_16k;
  bool drama_speaking{false};
  bool speech_was_active{false};
  std::atomic<bool> speech_active_atomic{false};
  std::atomic<bool> speech_chunk0_done{false};
  std::atomic<std::size_t> pending_texts_atomic{0};  // how many
  std::atomic<int> speak_pending{0};
  std::atomic<std::uint64_t> film_parts{0};  // of gestures shown while they are filmed
  std::mutex speak_pending_mu;
  std::condition_variable speak_pending_cv;
  int settle_chunks_left{0};

  // Speculative staged Drama 3 TTS buffer (populated during ATD/VAD `eager_end`, NEVER exposed to
  // `/v1/live/next_chunk` until promoted atomically by `/v1/live/commit_staged`, and wiped cleanly
  // on `/v1/live/cancel_staged`, `/v1/live/barge_in`, `/v1/live/speak`, or `/v1/live/switch`).
  struct StagedSpeechState {
    bool active{false};
    std::uint64_t seq{0};
    std::string stage_id;
    std::string entity;
    std::string raw_text;
    std::string tts_text;
    std::string voice_register;
    std::string mood;
    std::string gesture;
    bool drama_active{false};
    bool short_onset{true};
    bool record_history{false};
    double prefill_ms{0.0};
    bool prefix_cache_hit{false};
    std::string voice_key;
    std::vector<float> pcm_44k;
    QueuedSpeechSeg saying;
    std::deque<QueuedSpeechSeg> remaining_texts;
  };
  StagedSpeechState staged_speech;
  std::atomic<std::uint64_t> staged_seq{0};
  std::atomic<std::uint64_t> staged_cancel_seq{0};
  std::atomic<int> lines_in_the_making{0};  // a line is given its voice before it is asked for
  std::atomic<std::uint64_t> replies_asked{0};
  std::atomic<std::uint64_t> staged_answers{0};  // which of those its words come from
  std::deque<std::string> cancelled_stage_ids;

  bool is_stage_id_cancelled_locked(const std::string& sid) const {
    if (sid.empty()) return false;
    return std::find(cancelled_stage_ids.begin(), cancelled_stage_ids.end(), sid) !=
           cancelled_stage_ids.end();
  }

  void remember_cancelled_stage_id_locked(const std::string& sid) {
    if (sid.empty() || is_stage_id_cancelled_locked(sid)) return;
    cancelled_stage_ids.push_back(sid);
    while (cancelled_stage_ids.size() > 32) cancelled_stage_ids.pop_front();
  }

  void clear_staged_locked(bool send_drama_barge_in = true) {
    staged_cancel_seq.fetch_add(1, std::memory_order_acq_rel);
    if (!staged_speech.active) return;
    if (!staged_speech.stage_id.empty()) {
      remember_cancelled_stage_id_locked(staged_speech.stage_id);
    }
    staged_speech = StagedSpeechState{};
    if (send_drama_barge_in && drama_id != kInvalidModelId && !drama_speaking) {
      (void)host->command(drama_id, "barge_in", "{\"keep_history\":true}");
    }
  }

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
  std::atomic<std::uint64_t> barge_interrupt_seq{0};
  std::int64_t sim_clock_us{0};
  std::uint64_t audio_underruns{0};

  /// The voice of a block is there some 300 ms before its pictures. Whoever plays the call listens here, so that it goes
  /// on when they are late: the block's number, its bytes, and 16-bit samples at 44.1 kHz.
  std::mutex voice_mu;
  int voice_fd{-1};
  std::atomic<std::uint32_t> voice_block{0};

  void send_voice(const std::int16_t* pcm, std::size_t samples, bool opens) {
    std::lock_guard<std::mutex> lk(voice_mu);
    const std::uint32_t block = ++voice_block;
    if (opens || voice_fd < 0) return;  // a line starts with its picture
    const std::uint32_t head[2]{block, static_cast<std::uint32_t>(samples * sizeof(*pcm))};
    if (send_all(voice_fd, head, sizeof(head)) && send_all(voice_fd, pcm, head[1])) return;
    ::close(std::exchange(voice_fd, -1));
  }

  /// The block that was asked for takes the place of the last pictures, so many of them. Whoever shows them hears it here
  /// before that block is made, and leaves them out: it can take longer than usual, and from a later one she would jump.
  bool send_join(int ask, int count) {
    if (ask <= 0 || count <= 0) return false;
    std::lock_guard<std::mutex> lk(voice_mu);
    const std::uint32_t told[4]{0, 8, static_cast<std::uint32_t>(ask), static_cast<std::uint32_t>(count)};
    if (voice_fd < 0 || send_all(voice_fd, told, sizeof(told))) return voice_fd >= 0;
    ::close(std::exchange(voice_fd, -1));
    return false;
  }

  /// `fd` is this one's from here on.
  void hear_voice(int fd) {
    const timeval patience{0, 200000};
    (void)::setsockopt(fd, SOL_SOCKET, SO_SNDTIMEO, &patience, sizeof(patience));
    constexpr std::string_view head = "HTTP/1.1 200 OK\r\nContent-Type: application/octet-stream\r\nConnection: close\r\n\r\n";
    std::lock_guard<std::mutex> lk(voice_mu);
    if (voice_fd >= 0) ::close(voice_fd);
    voice_fd = send_all(fd, head.data(), head.size()) ? fd : (::close(fd), -1);
  }

  // Unsent 8-frame idle RGB slices (never seen by gateway -> safe to discard on speech/bridge!)
  // plus exact 9-frame rolling RGB history of the last frames actually sent to gateway.
  std::mutex slice_mu;
  std::deque<std::vector<std::byte>> idle_rgb_slices;
  std::string idle_slice_clip;
  std::string idle_slice_mood;
  bool idle_slice_action{false};              // they belong to a gesture
  std::atomic<bool> gesture_asked{false};     // since the last block of idle motion
  MotionHistory last_sent_rgb_9f{kRgbFrameBytes};
  std::vector<std::uint8_t> tail9_packed_buf;
  std::vector<std::uint8_t> studio_rgb_buf;  // Studio portrait or clip on the tensor bus
  bool need_motion_prefix_sync{false};
  bool line_withdrawn{false};  // FlashHead does not know any more what was shown last, and paints from somewhere else
  // The idle motion that the current line replaced, in case nobody gets to see the line.
  std::deque<std::vector<std::byte>> held_idle;
  int line_frames{-1};  // video kept of that line, or -1 without held idle motion

  /// A block takes over the light of the pictures before it.
  void carry_light(std::vector<std::byte>& rgb) {
    if (video_arch != "flashhead" || holding_dream_loop) return;
    std::lock_guard<std::mutex> slk(slice_mu);
    last_sent_rgb_9f.carry_light(rgb.data(), rgb.size() / kRgbFrameBytes);
  }

  void record_sent_rgb_locked(const std::byte* rgb, std::size_t rgb_len, bool synced_with_fh, bool action = false) {
    if (!rgb || rgb_len < kRgbFrameBytes) return;
    need_motion_prefix_sync = last_sent_rgb_9f.append(rgb, rgb_len, synced_with_fh, action);
  }

  /// Hand over queued idle slices until the caller has the frames it wants, or just one. Pulled one
  /// by one behind a film being made, slices arrive no faster than they play.
  bool take_idle_slices(int want, std::vector<std::byte>& sal1, std::string& clip,
                        std::string& mood_out) {
    std::lock_guard<std::mutex> lk(slice_mu);
    if (idle_rgb_slices.empty()) return false;
    sal1.assign(16, std::byte{0});
    std::memcpy(sal1.data(), "SAL1", 4);
    int frames = 0;
    do {
      const auto& slice = idle_rgb_slices.front();
      sal1.insert(sal1.end(), slice.begin(), slice.end());
      frames += static_cast<int>(slice.size() / kRgbFrameBytes);
      idle_rgb_slices.pop_front();
    } while (!idle_rgb_slices.empty() && frames < want);
    const std::uint32_t rgb_len = static_cast<std::uint32_t>(sal1.size() - 16);
    std::memcpy(sal1.data() + 8, &rgb_len, 4);
    clip = idle_slice_clip;
    mood_out = idle_slice_mood;
    record_sent_rgb_locked(sal1.data() + 16, rgb_len, false, idle_slice_action);
    return true;
  }

  void discard_unsent_idle_slices() {
    std::lock_guard<std::mutex> slk(slice_mu);
    idle_rgb_slices.clear();
    held_idle.clear();
    line_frames = -1;
  }

  /// Let a gesture that waits start from a queued frame that shows her at home, instead of taking her
  /// there first. -1 when none does, else how many frames the caller has to drop.
  int start_gesture_from_home_locked(int spare) {
    if (!host->command(fh_id, "gesture_from_home", "{}")) return -1;
    const BusTensor* home = host->bus().latest("video/home_rgb");
    if (!home || home->byte_size != kRgbFrameBytes) return -1;
    int dropped = 0;
    {
      std::lock_guard<std::mutex> slk(slice_mu);
      dropped = last_sent_rgb_9f.rewind_to(static_cast<const std::byte*>(home->ptr), spare);
    }
    if (dropped < 0) return -1;
    discard_unsent_idle_slices();
    (void)host->command(fh_id, "gesture_from_home", "{\"at_home\":true}");
    return dropped;
  }

  void clear_sent_history() {
    discard_unsent_idle_slices();
    std::lock_guard<std::mutex> slk(slice_mu);
    last_sent_rgb_9f.clear();
    need_motion_prefix_sync = false;
  }

  /// Pack the last 9 RGB frames published in order onto `video/tail9_rgb` on the Glitter Bus
  /// (padding by repeating the earliest frame if fewer than 9 frames have been displayed yet).
  bool publish_tail9_to_bus_locked(int* avail_out = nullptr) {
    if (!host) return false;
    {
      std::lock_guard<std::mutex> slk(slice_mu);
      if (!last_sent_rgb_9f.pack(tail9_packed_buf)) return false;
      if (avail_out) *avail_out = static_cast<int>(last_sent_rgb_9f.size());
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

  /// Take back a line. If nobody saw it, she goes on at the very frame that would have played, at rest or
  /// on her way home. Otherwise close the mouth and go home from the last frame shown. Never cut.
  void end_line_locked() {
    // Not even painted, so her idle motion was never left.
    if (std::exchange(line_unmade, false) && !way_left) return;
    std::lock_guard<std::mutex> slk(slice_mu);
    settle_chunks_left = MotionHistory::blocks_home(line_frames, video_chunk_frames, way_left);
    speech_was_active = settle_chunks_left > 0;
    idle_rgb_slices.clear();
    if (line_frames == 0) {
      idle_rgb_slices.swap(held_idle);
      line_frames = -1;
      line_withdrawn = true;
    }
    need_motion_prefix_sync = last_sent_rgb_9f.size() > 0;
  }

  /// Sync active video engine's `[1f, 8f]` causal motion prefix to the EXACT last 9 RGB frames
  /// delivered to the gateway (~4 ms TRT encode) before starting Speech Chunk 0 or a diffusion bridge!
  void sync_flashhead_prefix_locked() {
    line_withdrawn = false;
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
      if (!need_motion_prefix_sync) return;
    }
    if (!publish_tail9_to_bus_locked()) return;
    std::string reply;
    bool synced = false;
    if (host->command(fh_id, "sync_motion_prefix", "{\"topic\":\"video/tail9_rgb\"}", &reply) &&
        json::get_bool(reply, "synced", synced) && synced) {
      std::lock_guard<std::mutex> slk(slice_mu);
      need_motion_prefix_sync = false;
    } else {
      std::fprintf(stderr, "[glitter-live] FlashHead could not encode output history\n");
    }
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
                                            std::string* err_out = nullptr, bool now = false) {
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
    if (ltx_live_ephemeral && ltx23_id != kInvalidModelId && gpu_or_uma_available_gib() < 10.0) {
      RtGpuGuard lk(gpu_lock);
      (void)park_ephemeral_ltx_for_media_locked();
    }

    note_media_activity_and_cancel_ple_promote();
    std::string ej, eerr;
    bool ok = false;
    {
      std::optional<AwaitedMedia> awaited;
      if (now) put_first(awaited, true);
      BgMediaGpuGuard lk(gpu_lock);
      yield_media_for_speech();
      if (const auto* enc = host->slot(ltx_enc_id); !enc || !enc->resident_weight_bytes()) {
        ensure_uma_headroom_for_media_locked(4.5, "ltx25_enc");
      }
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

  /// The name a prompt in somebody's own words goes by once it is encoded. A name stays as it is.
  std::string read_prompt_unlocked(const std::string& words, const std::string& gesture_id = {}) {
    if (words.starts_with("std_")) return words;  // one of the standard motions, looked up when it is filmed
    std::string key;
    return ensure_free_text_ltx_prompt_unlocked(words, gesture_id, key) && !key.empty() ? key : words;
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

  static constexpr int kPreviewSide = 256;
  static constexpr int kPreviewShots = 4;

  /// Four moments of a take side by side, small enough to look at: does it show what was asked?
  static std::vector<std::uint8_t> take_preview(const std::byte* clip, int frames) {
    constexpr int kStep = 512 / kPreviewSide;
    std::vector<std::uint8_t> out(static_cast<std::size_t>(kPreviewSide) * kPreviewSide *
                                  kPreviewShots * 3);
    for (int shot = 0; shot < kPreviewShots; ++shot) {
      const int at = std::clamp(frames * (2 * shot + 2) / (2 * kPreviewShots + 3), 0, frames - 1);
      const auto* rgb = reinterpret_cast<const std::uint8_t*>(clip) +
                        static_cast<std::size_t>(at) * kRgbFrameBytes;
      for (int y = 0; y < kPreviewSide; ++y) {
        for (int x = 0; x < kPreviewSide; ++x) {
          auto* to = &out[(static_cast<std::size_t>(y) * kPreviewShots + shot) * kPreviewSide * 3 +
                          static_cast<std::size_t>(x) * 3];
          std::memcpy(to, rgb + (static_cast<std::size_t>(y) * 512 + x) * kStep * 3, 3);
        }
      }
    }
    return out;
  }

  /// Follow a clip with the block that takes her from its last frames back to a portrait.
  bool append_return_locked(std::vector<std::byte>& clip, const std::string& portrait, bool on_bus, double* ms,
                            std::string* err_out) {
    if (clip.size() < 9 * kRgbFrameBytes) return true;  // too short to move on from
    BusTensor tail{};
    tail.topic = "video/forge_tail9";
    tail.dtype = DType::FP8_E4M3;
    tail.rank = 4;
    tail.shape = {9, 512, 512, 3};
    tail.ptr = clip.data() + clip.size() - 9 * kRgbFrameBytes;
    tail.byte_size = 9 * kRgbFrameBytes;
    tail.on_device = false;
    host->bus().publish(std::move(tail));
    std::string args = "{\"tail9_topic\":\"video/forge_tail9\"", timing;
    if (!portrait.empty()) args += ",\"image_path\":\"" + json::escape(portrait) + "\"";
    else if (on_bus) args += ",\"anchor_topic\":\"video/forge_anchor\"";
    std::vector<std::byte> back;
    if (!host->command(flashhead_id, "render_settle_from_rgb9", args + "}", &timing, &back, err_out)) return false;
    if (ms) (void)json::get_number(timing, "settle_ms", *ms);
    clip.insert(clip.end(), back.begin(), back.end());
    return true;
  }

  /// Save a take that is in memory: bank latents for the caller's bank, and a playable preview. In the
  /// call the live renderer took her back from it. A saved one needs its own way back, to `portrait`.
  bool archive_gesture_locked(const std::string& id, const std::string& mp4, const std::string& portrait,
                              std::string* json_out, std::string* err_out) {
    std::vector<std::byte> clip, latents;
    std::string shape;
    if (flashhead_id == kInvalidModelId ||
        !host->command(flashhead_id, "get_dynamic_clip_rgb", "{\"id\":\"" + json::escape(id) + "\"}",
                       nullptr, &clip, err_out) ||
        (!portrait.empty() && !append_return_locked(clip, portrait, false, nullptr, err_out))) {
      return false;
    }
    BusTensor t{};
    t.topic = "video/forge_clip_rgb";
    t.dtype = DType::FP8_E4M3;
    t.rank = 4;
    t.shape = {clip.size() / kRgbFrameBytes, 512, 512, 3};
    t.ptr = clip.data();
    t.byte_size = clip.size();
    t.on_device = false;
    host->bus().publish(std::move(t));
    if (!host->command(flashhead_id, "encode_clip", "{\"topic\":\"video/forge_clip_rgb\"}", &shape,
                       &latents, err_out)) {
      return false;
    }
    std::string enc_err;
    (void)gpu_lock.suspend_bg_media_for_io([&]() noexcept { (void)host->cuda().sync(); });
    const bool wrote = mp4.empty() || encode_rgb24_to_mp4(clip.data(), clip.size(), 512, 512, 25, "",
                                                          mp4, &enc_err);
    gpu_lock.resume_bg_media_after_io();
    if (!wrote) {
      if (err_out) *err_out = enc_err;
      return false;
    }
    *json_out = "{\"ok\":true,\"total_frames\":" + std::to_string(clip.size() / kRgbFrameBytes) + "," +
                shape.substr(shape.find(',') + 1, shape.size() - shape.find(',') - 2) +
                ",\"latent_b64\":\"" + base64_encode_bytes(latents.data(), latents.size()) + "\"}";
    return true;
  }

  /// The first take sets the film model up and brings in its picture encoder, as the first painting does
  /// for its own model: seconds that nobody on a call should wait. So does a pass of another length: one
  /// for each that calls film, a rest in a dream and a gesture. The film model stays set up for the
  /// last, until a scene needs it.
  /// False when a scene has the model.
  bool rehearse_take() {
    std::string words, err, painted, pose = "{\"prompt\":\"The person waves.\",\"width\":512,\"height\":512,\"steps\":4}";
    TempFile portrait;
    if (!ensure_free_text_ltx_prompt_unlocked("A person looks at the camera.", "", words, nullptr, &err) ||
        !stage_portrait(pose, portrait, &err)) return false;
    if (image_gen_id != kInvalidModelId) (void)run_image_sparkle_command("edit", pose, &painted, &err);
    BgMediaGpuGuard lk(gpu_lock);
    LtxLease lease;
    if (!acquire_ltx_locked(lease, &err, true)) return false;
    for (const char* passes : {"13", "10,\"home_frame\":64"}) {
      std::vector<std::byte> take;
      if (!host->command(lease.id, "render_forge_clip",
                         "{\"prompt\":\"" + json::escape(words) + "\",\"image_path\":\"" + json::escape(portrait.path) +
                         "\",\"pose_path\":\"" + json::escape(portrait.path) + "\",\"pose_frame\":40,\"frames\":72,"
                         "\"pass_latents\":" + passes + ",\"bookend_home\":true,\"park\":true" + kPosedTakeSteps + "}",
                         nullptr, &take, &err)) {
        std::fprintf(stderr, "[glitter-presence] no rehearsal take: %s\n", err.c_str());
      }
    }
    return true;
  }

  /// A gesture on screen while it is filmed: every part goes to the face as soon as it is done, and
  /// `begun` is told of the first.
  struct FilmShowing {
    LiveEngineState* st;
    std::string clip;  // its id and how long it will be, as JSON
    const std::function<void()>& begun;
    int filmed{0};
    std::string err;

    static bool part(void* user, const char* rgb, std::size_t bytes) noexcept {
      auto& film = *static_cast<FilmShowing*>(user);
      if (film.filmed == 0 && MotionHistory(kRgbFrameBytes).leaps(reinterpret_cast<const std::byte*>(rgb), bytes / kRgbFrameBytes))
        film.err = "the film does not go on from where she is";
      if (!film.err.empty()) return false;
      BusTensor t{};
      t.topic = "video/film_part";
      t.dtype = DType::FP8_E4M3;
      t.rank = 4;
      t.shape = {bytes / kRgbFrameBytes, 512, 512, 3};
      t.ptr = const_cast<char*>(rgb);
      t.byte_size = bytes;
      t.on_device = false;
      film.st->host->bus().publish(std::move(t));
      if (!film.st->host->command(film.st->flashhead_id, "register_dynamic_clip",
                                  "{" + film.clip + ",\"topic\":\"video/film_part\",\"at\":" + std::to_string(film.filmed) + "}",
                                  nullptr, nullptr, &film.err)) {
        return false;
      }
      const bool first = film.filmed == 0;
      film.filmed += static_cast<int>(bytes / kRgbFrameBytes);
      film.st->film_parts.fetch_add(1, std::memory_order_acq_rel);
      film.st->gpu_lock.wake_waiters();
      if (first) film.begun();
      return true;
    }
  };

  /// The gesture on screen can be shorter filmed than played. Its next part is made by the chip this thread holds.
  void wait_for_film_locked(int spare_ms) {
    const auto parts = film_parts.load(std::memory_order_acquire);
    if (spare_ms > 0 && host->command(fh_id, "film_behind", "{}")) {
      gpu_lock.lend_rt(spare_ms, [&] {
        return film_parts.load(std::memory_order_acquire) != parts || speak_pending.load(std::memory_order_acquire) > 0;
      });
    }
  }

  std::string guided_args_locked(const GuidedFilm& film, ModelId ltx) {
    if (film.steps == 0) return {};
    std::ostringstream out;
    out << ",\"guided_steps\":" << film.steps << ",\"negative_steps\":" << film.negative_steps << ",\"finish_steps\":"
        << film.finish_steps << ",\"guidance\":" << film.guidance << ",\"negative\":\""
        << json::escape(resolve_ltx_prompt_locked(ltx, film.negative, "", false)) << "\"";
    return out.str();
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
                                int pass_latents = 0, const std::string& for_entity = {},
                                bool adaptive_cut = false, bool live_take = false,
                                const std::string& pose_path = {}, int pose_frame = 32, int home_frame = -1, bool awaited = false,
                                const std::function<void()>& begun = {}, const GuidedFilm& guided = {}) {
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
    const std::string filmed_in = active_scene;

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
    const auto since_ms = [&] {
      return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t_all0).count();
    };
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
    const bool rests = live_take && !one_shot;  // she plays it again and again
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
          << ",\"rests\":" << (rests ? "true" : "false")
          // A bank plays whole 24-frame chunks: keep that much of the gesture's own settle.
          << ",\"trim_frame_multiple\":" << (bank_latents ? 24 : 3)
          << ",\"restore_config\":" << (ltx_lease.swapped ? "false" : "true")
          << ",\"park\":" << ((live_take && !ltx_lease.swapped) ? "true" : "false")
          << (!live_take ? "" : pose_path.empty() ? kLiveTakeSteps : kPosedTakeSteps);
    if (!pose_path.empty()) {
      fargs << ",\"pose_path\":\"" << json::escape(pose_path) << "\",\"pose_frame\":" << pose_frame
            << ",\"home_frame\":" << home_frame;
    }
    if (!eff_return.empty()) fargs << ",\"return_prompt\":\"" << json::escape(eff_return) << "\"";
    if (gesture_frames > 0) fargs << ",\"gesture_frames\":" << gesture_frames;
    if (adaptive_cut) {
      fargs << ",\"adaptive_cut\":true,\"accent\":" << (one_shot ? "true" : "false");
    }
    if (pass_latents > 0) fargs << ",\"pass_latents\":" << pass_latents;
    if (bookend_frame >= 0) fargs << ",\"bookend_frame\":" << bookend_frame;
    if (!resolved_img.empty()) fargs << ",\"image_path\":\"" << json::escape(resolved_img) << "\"";
    else if (using_bus_anchor) fargs << ",\"topic\":\"video/forge_anchor\"";
    fargs << guided_args_locked(guided, ltx_slot) << "}";

    // Somebody waits to see it. She comes home for it meanwhile, where it starts.
    struct WaitsAtHome {
      LiveEngineState* st;
      ~WaitsAtHome() { st->wait_at_home_locked(0); }
    };
    std::optional<WaitsAtHome> waiting;
    if (awaited && (for_entity.empty() || for_entity == entity)) {
      wait_at_home_locked(60000);
      waiting.emplace(this);
    }
    std::string ltx_j;
    std::vector<std::byte> ltx_rgb;
    const std::string clip_j = "\"id\":\"" + json::escape(gesture_id) + "\",\"entity\":\"" + json::escape(entity) +
        "\",\"scene\":\"" + json::escape(active_scene) + "\",\"category\":\"gesture\",\"mood\":\"" +
        json::escape(eff_mood) + "\",\"one_shot\":true,\"persist\":false";
    FilmShowing showing{this, clip_j + ",\"num_frames\":" + std::to_string(req_ltx_f), begun, 0, {}};
    {
      std::optional<StreamSinkScope> watched;
      if (begun) watched.emplace(&FilmShowing::part, &showing);
      const bool filmed = host->command(ltx_slot, "render_forge_clip", fargs.str(), &ltx_j, &ltx_rgb, err_out);
      if (begun && (!filmed || !showing.err.empty())) {
        (void)host->command(flashhead_id, "end_film", "{" + showing.clip + "}");
        if (filmed && err_out) *err_out = showing.err;
        return false;
      }
      if (!filmed) return false;
    }
    const double filmed_ms = since_ms();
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
    int performance_frames = 0, return_attempts = 0;
    (void)json::get_int(ltx_j, "performance_frames", performance_frames);
    (void)json::get_int(ltx_j, "return_attempts", return_attempts);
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
    // The film model reaches the portrait only in its last pictures, with a jump. She walks there from before it.
    if (rests && got_ltx_f > 48) full_clip.resize(full_clip.size() - 24 * kRgbFrameBytes);
    if ((bookend_settle || rests) && !append_return_locked(full_clip, resolved_img, using_bus_anchor, &settle_ms, err_out)) return false;
    const int total_frames = static_cast<int>(full_clip.size() / kRgbFrameBytes);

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

    // 3. A take for the call in progress is in memory and ready to play. Its caller looks at it,
    // plays it, and only then has it saved (`archive_gesture_locked`), so nothing waits for a file.
    if (live_take) {
      if (active_scene != filmed_in) {
        if (err_out) *err_out = "the scene changed while the gesture was filmed";
        return false;
      }
      if (rests) {  // from now on
        if (!host->command(flashhead_id, "rests", "{\"topic\":\"video/forge_clip_rgb\"}", nullptr, nullptr, err_out)) return false;
      } else if (!begun && !host->command(flashhead_id, "register_dynamic_clip",
                                   "{" + clip_j + ",\"num_frames\":" + std::to_string(total_frames) +
                                       ",\"topic\":\"video/forge_clip_rgb\"}",
                                   nullptr, nullptr, err_out)) {
        return false;
      }
      ltx_lease.release();
      if (json_out) {
        double dit_ms = 0.0, vae_ms = 0.0;
        (void)json::get_number(ltx_j, "dit_ms", dit_ms);
        (void)json::get_number(ltx_j, "vae_ms", vae_ms);
        const auto look = take_preview(full_clip.data(), got_ltx_f);
        const bool cuts = MotionHistory(kRgbFrameBytes).cuts(full_clip.data(), static_cast<std::size_t>(total_frames));
        *json_out = "{\"ok\":true,\"id\":\"" + json::escape(canon_motion_id(gesture_id)) +
                    "\",\"live_take\":true,\"cuts\":" + (cuts ? "true" : "false") +
                    ",\"total_frames\":" + std::to_string(total_frames) +
                    ",\"dit_ms\":" + std::to_string(dit_ms) + ",\"vae_ms\":" + std::to_string(vae_ms) +
                    ",\"ltx_ms\":" + std::to_string(ltx_ms) + ",\"filmed_ms\":" + std::to_string(filmed_ms) +
                    ",\"settle_ms\":" + std::to_string(settle_ms) + ",\"total_ms\":" + std::to_string(since_ms()) +
                    ",\"preview_size\":[" + std::to_string(kPreviewSide * kPreviewShots) + "," +
                    std::to_string(kPreviewSide) + "],\"preview_rgb_b64\":\"" +
                    base64_encode_bytes(look.data(), look.size()) + "\"}";
      }
      return true;
    }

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
      (void)gpu_lock.suspend_bg_media_for_io([&]() noexcept { (void)host->cuda().sync(); });
      const bool exported = encode_rgb24_to_mp4(full_clip.data(), full_clip.size(), 512, 512, 25, "",
                                                target_mp4, &enc_err);
      gpu_lock.resume_bg_media_after_io();
      if (exported) {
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
    const double total_ms = since_ms();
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
           << ",\"performance_frames\":" << performance_frames
           << ",\"return_attempts\":" << return_attempts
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
    bool preview = false, enc9 = false;
    (void)json::get_bool(d_stat, "causal_preview", preview);
    (void)json::get_bool(f_stat, "motion_enc9", enc9);
    supports_short_onset = preview && enc9;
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

    const bool speaking = (!staged_speech.active && d_act) || !pending_pcm_44k.empty() ||
                          !pending_texts.empty() ||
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
    // Readiness and /v1/systemone must agree for both dedicated and shared classifiers.
    const bool classifier_ready = effective_systemone_slot() != kInvalidModelId;
    const bool face_and_voice = drama_id != kInvalidModelId && fh_id != kInvalidModelId;
    if (profile == "avatar-only" || profile == "presence-only") {
      p_ready = face_and_voice;
    } else if (profile == "compact" || profile == "lite-64g") {
      p_ready = face_and_voice && stt_id != kInvalidModelId;
    } else if (profile == "presence") {
      p_ready = face_and_voice && stt_id != kInvalidModelId && classifier_ready;
    } else {
      p_ready = (drama_id != kInvalidModelId && fh_id != kInvalidModelId &&
                 stt_id != kInvalidModelId && classifier_ready &&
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
       << ",\"silent_decodes\":" << silent_decodes
       << ",\"rt_yields\":" << rt_yields.load(std::memory_order_relaxed)
       << ",\"bg_llm_preempts\":" << bg_llm_preempts.load(std::memory_order_relaxed)
       << ",\"presence_ready\":" << (p_ready ? "true" : "false")
       << ",\"capabilities\":{\"tts\":" << (drama_id != kInvalidModelId ? "true" : "false")
       << ",\"staged_tts\":" << (drama_id != kInvalidModelId ? "true" : "false")
       << ",\"voice_encode\":" << (voice_encode ? "true" : "false")
       << ",\"video\":" << (fh_id != kInvalidModelId ? "true" : "false")
       << ",\"stt\":" << (stt_id != kInvalidModelId ? "true" : "false")
       << ",\"atd\":" << (atd_id != kInvalidModelId ? "true" : "false")
       << ",\"scorer\":" << (classifier_ready ? "true" : "false")
       << ",\"scorer_backend\":\"" << systemone_backend_name() << "\""
       << ",\"embeddings\":" << (embed_id != kInvalidModelId ? "true" : "false")
       << ",\"llm\":" << (llm_id != kInvalidModelId ? "true" : "false")
       << ",\"image_gen\":" << (has_image_gen_capability() ? "true" : "false")
       << ",\"video_gen\":" << ((video_gen_id != kInvalidModelId || has_ltx_capability()) ? "true" : "false")
       << ",\"ltx_video\":" << (has_ltx_capability() ? "true" : "false")
       << ",\"ltx_prompt_encoder\":" << (ltx_enc_id != kInvalidModelId ? "true" : "false")
       << ",\"adaptive_cut\":" << (avail_ltx_arch == "ltx25" ? "true" : "false")
       << ",\"posed_cut\":" << (avail_ltx_arch == "ltx25" ? "true" : "false")
       << ",\"studio_landing\":" << (avail_ltx_arch == "ltx25" ? "true" : "false")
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
       << ",\"gpu_avail_gib\":" << reported_gpu_avail_gib_locked()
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

  bool start_next_segment_locked(std::string* out_j = nullptr, std::string* err_out = nullptr,
                                 int seed = 0) {
    if (drama_id == kInvalidModelId || pending_texts.empty()) return false;
    QueuedSpeechSeg cur = std::move(pending_texts.front());
    pending_texts.pop_front();
    apply_markup_locked(cur.text);
    std::string seg = strip_visual_cues_for_tts(cur.text);
    // Coalesce consecutive queued follow-up sentences (up to 480 chars) into ONE cohesive
    // Drama 3 prosody pass whenever the next item shares the same voice_register and has
    // no new visual mood/gesture cue. Shifting registers breaks cleanly between sentences!
    constexpr std::size_t kMaxCoalescedChars = 480;
    while (!seg.empty() && !pending_texts.empty() &&
           !(guard_live_silence && is_gentle_opening(cur.text))) {
      const QueuedSpeechSeg& next_item = pending_texts.front();
      if (next_item.voice_register != cur.voice_register || next_item.reset_conversation) break;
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
    if (seed > 0) args << ",\"seed\":" << seed;
    if (cur.max_history_frames > 0) args << ",\"max_history_frames\":" << cur.max_history_frames;
    if (cur.reset_conversation) args << ",\"reset_conversation\":true";
    args << "}";
    if (!host->command(drama_id, "speak", args.str(), out_j, nullptr, err_out)) return false;
    decoder_silence = {};
    live_segment_continued_ = eff_record;
    cur.text = std::move(seg);
    saying = std::move(cur);
    pending_texts_atomic.store(pending_texts.size(), std::memory_order_release);
    drama_speaking = true;
    settle_chunks_left = 1;
    return true;
  }

  // A line that fell silent half way, or ended before its last sentence, goes on from there.
  void say_the_rest_locked(bool ended) {
    auto rest = guard_live_silence && saying.resumed < 3 ? decoder_silence.unsaid(saying.text, ended)
                                                         : std::string{};
    if (rest.empty()) return;
    std::fprintf(stderr, "[glitter-live] %s after %.1f s of speech, %zu of %zu characters still to say\n",
                 ended ? "the voice ended" : "the voice stopped",
                 static_cast<double>(decoder_silence.heard) / 44100.0, rest.size(), saying.text.size());
    saying.text = std::move(rest);
    saying.reset_conversation = false;
    ++saying.resumed;
    pending_texts.push_front(std::move(saying));
    pending_texts_atomic.store(pending_texts.size(), std::memory_order_release);
  }

  void drain_drama_pcm_locked(std::size_t target = 0) {
    if (drama_id == kInvalidModelId || staged_speech.active) return;
    std::string dj;
    std::vector<std::byte> pcm_b;
    const auto request = target > pending_pcm_44k.size()
        ? "{\"preview_samples\":" + std::to_string(target - pending_pcm_44k.size()) + "}" : "{}";
    if (!host->command(drama_id, "drain_pcm", request, &dj, &pcm_b)) return;
    bool act = false;
    (void)json::get_bool(dj, "active", act);
    const bool ended = drama_speaking && !act;
    drama_speaking = act;
    const std::size_t n = pcm_b.size() / sizeof(float);
    const auto* fp = reinterpret_cast<const float*>(pcm_b.data());
    pending_pcm_44k.insert(pending_pcm_44k.end(), fp, fp + n);
    if (decoder_silence.append(fp, n) && guard_live_silence && act &&
        host->command(drama_id, "barge_in", "{\"keep_history\":true}")) {
      // Stop just this synthesis. Already rendered pairs, staged ownership,
      // the next text and the caller's session remain intact.
      ++silent_decodes;
      drama_speaking = false;
      const auto drop = std::min(pending_pcm_44k.size(), decoder_silence.quiet - 4410);
      pending_pcm_44k.resize(pending_pcm_44k.size() - drop);
      say_the_rest_locked(false);
    } else if (ended) {
      say_the_rest_locked(true);
    }
  }

  void step_scheduler_once_locked(bool advance_drama = true, std::size_t target = 0) {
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
    } else {
      sim_clock_us += 10'000;
      if (advance_drama && drama_id != kInvalidModelId && drama_speaking) {
        (void)host->command(drama_id, "consume_audio", "{\"ms\":10.0}");
      }
    }
    drain_drama_pcm_locked(target);  // also when nothing ran: that may be because the voice has ended
  }

  /// The voice model has one sentence at a time, and the one said on a call comes first.
  struct VoiceGuard {
    PriorityGpuLock& lock;
    explicit VoiceGuard(LiveEngineState& st) : lock(st.gpu_lock) {
      lock.lock_rt();
      const auto patience = steady_now_ms() + 30'000;  // no line is that long. One may be left behind
      while (steady_now_ms() < patience && !g_stop_server.load() &&
             (st.drama_speaking || !st.pending_texts.empty() || st.staged_speech.active) && st.on_a_call()) {
        lock.unlock_rt();
        std::this_thread::sleep_for(std::chrono::milliseconds(10));
        lock.lock_rt();
      }
    }
    ~VoiceGuard() { lock.unlock_rt(); }
    VoiceGuard(const VoiceGuard&) = delete;
    VoiceGuard& operator=(const VoiceGuard&) = delete;
  };

  /// Read what comes before every sentence, for each voice this one has.
  bool warm_voices(const std::string& who, std::string& reply, std::string* err_out = nullptr) {
    for (bool more = true; more && !g_stop_server.load();) {
      VoiceGuard lk(*this);
      if (!host->command(drama_id, "warm_registers", "{\"entity\":\"" + json::escape(who) + "\"}", &reply, nullptr,
                         err_out)) {
        return false;
      }
      refresh_telemetry_locked();
      more = false;
      (void)json::get_bool(reply, "more", more);
    }
    return true;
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
  void settle_segment_tail_locked() {
    if (pending_pcm_44k.empty()) return;
    constexpr float kQuietThresh = 0.0045f;
    std::size_t quiet = 0;
    const std::size_t n = pending_pcm_44k.size();
    while (quiet < n && std::fabs(pending_pcm_44k[n - 1 - quiet]) < kQuietThresh) {
      ++quiet;
    }
    const auto target = segment_tail_samples(quiet);
    if (quiet < target) append_room_air_locked(target - quiet);
    if (quiet <= target) return;
    const std::size_t drop = quiet - target;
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
                               int speech_fg_slice_ms = 0,
                               bool* barge_aborted_out = nullptr, int* idle_spare = nullptr,
                               int unshown = 0, int pictures = -1, int idle_want = 0,
                               PriorityGpuLock::NextStep* enlarging = nullptr, int ask = 0) {
    const auto overall_wall_t0 = std::chrono::steady_clock::now();
    if (barge_aborted_out) *barge_aborted_out = false;
    // In: idle frames the caller can still drop. Out: how many this block replaces.
    const int idle_queued = idle_spare ? std::exchange(*idle_spare, 0) : 0;
    bool left_out = false;  // by the caller, before it has the block
    auto write_barge_aborted_sal1 = [&]() {
      if (idle_spare && *idle_spare > 0 && !left_out) {
        // What it was to take the place of stays where it is. The interruption may have taken the line back already.
        std::lock_guard<std::mutex> slk(slice_mu);
        if (auto& taken = held_idle.empty() ? idle_rgb_slices : held_idle; !taken.empty()) {
          need_motion_prefix_sync |= last_sent_rgb_9f.append(taken.front().data(), taken.front().size(), false);
          *idle_spare -= static_cast<int>(taken.front().size() / kRgbFrameBytes);
          taken.pop_front();
        }
      }
      if (barge_aborted_out) *barge_aborted_out = true;
      const std::uint32_t z = 0u;
      sal1_out.resize(16);
      std::memcpy(sal1_out.data() + 0, "SAL1", 4);
      std::memcpy(sal1_out.data() + 4, &z, 4);
      std::memcpy(sal1_out.data() + 8, &z, 4);
      std::memcpy(sal1_out.data() + 12, &z, 4);
    };
    // The caller cut a line and threw these frames away. Continue from the one it kept.
    if (unshown > 0) {
      std::lock_guard<std::mutex> slk(slice_mu);
      if (line_frames > 0) line_frames = std::max(0, line_frames - unshown);
      unshown = last_sent_rgb_9f.rewind(unshown);  // none after a switch
      if (unshown > 0) idle_rgb_slices.clear();
      need_motion_prefix_sync |= unshown > 0;
    }
    // Fast-path RAM idle slice delivery: most idle pulls return in <0.5 ms with ZERO GPU
    // lock contention, keeping Inkling prefill/decode completely uninterrupted.
    if (!urgent_live_work.load(std::memory_order_acquire) &&
        speak_pending.load(std::memory_order_acquire) == 0 && !speech_was_active &&
        !gesture_asked.load(std::memory_order_acquire)) {
      if (take_idle_slices(idle_want, sal1_out, clip_out, mood_out)) return true;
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
    const std::uint64_t bi_seq0 = barge_interrupt_seq.load(std::memory_order_acquire);
    std::uint64_t epoch0 = 0;
    // Continue from an earlier queued frame when this block will be ready
    // before the idle queue runs out. The caller drops the frames after it.
    const auto join_earlier = [&](int most, std::vector<std::byte>* taken = nullptr) {
      if (idle_queued <= 0) return;
      const double spent = std::chrono::duration<double, std::milli>(
                               std::chrono::steady_clock::now() - overall_wall_t0).count();
      std::lock_guard<std::mutex> slk(slice_mu);
      const double hold = spent + static_cast<double>(voice_due_ms - steady_now_ms());
      *idle_spare += last_sent_rgb_9f.rewind(std::min(most, SpeechOnset::spare_idle(idle_queued - *idle_spare, spent, line_seam.usual_ms.load(std::memory_order_relaxed), hold)), taken);
      need_motion_prefix_sync |= *idle_spare > 0;
      left_out = send_join(ask, *idle_spare);
    };

    for (int speak_yield = 0; speak_yield < 2; ++speak_yield) {
      bool yield_to_pending_speak = false;
      const auto chunk_wall_t0 = std::chrono::steady_clock::now();
      // Over a place, voice and pictures need nearly all of the GPU. Whoever writes the lines can
      // wait while two of them still have to be spoken.
      const auto written_ahead = [&] {
        return live_world_active && pending_texts_atomic.load(std::memory_order_acquire) >= 2;
      };
      if (written_ahead()) speech_fg_slice_ms = 0;
      {
        LiveChunkGpuGuard lk(gpu_lock, max_bg_wait_ms, urgent_live_work, speech_fg_slice_ms,
                             barge_epoch, pre_epoch);
        if (line_unmade) gpu_lock.step_taken();
        if (auto_return_fh_pending) {
          auto_return_fh_pending = false;
          (void)return_to_flashhead_seamless_locked(/*use_tail9_glide=*/true);
        }
        if (barge_interrupt_seq.load(std::memory_order_acquire) != bi_seq0) {
          // Interrupted while this waited. The caller throws away what it had asked for before that, and with it
          // would go the beginning of a line that came since.
          write_barge_aborted_sal1();
          return true;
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
        // The first block of a new place carries its picture, and the fade into it.
        const bool voice_over = is_nonface_subchunk && !holding_dream_loop &&
                next_transition_ms.load(std::memory_order_acquire) == 0;
        // The voice is decoded without a picture in between. What it leaves is for painting.
        int painted = 0;
        double next_paint_ms = 0.0;
        const auto painter = fh_id;  // the scene can change meanwhile
        const auto painting = [&](const char* args) {
          std::string reply;
          bool busy = false;
          (void)host->command(painter, "painting", args, &reply);
          (void)json::get_int(reply, "painted", painted);
          (void)json::get_bool(reply, "busy", busy);
          (void)json::get_number(reply, "next_ms", next_paint_ms);
          return busy;
        };
        if (voice_over) (void)painting("{\"hold\":true}");
        const auto release = [&](void*) { (void)painting("{\"hold\":false}"); };
        std::unique_ptr<void, decltype(release)> hold(voice_over ? this : nullptr, release);
        // A line can start on a request made for pictures. That counted those, and none are voice.
        const int voice_ahead = was_speaking_before ? buffered_frames : 0;
        const int alone = voice_over
            ? SpeechOnset::voice_alone(pictures < 0 ? idle_queued + buffered_frames : pictures,
                                       voice_ahead, painted > 0) : 0;
        const int eff_chunk_frames = alone ? alone : is_nonface_subchunk ? 32 : video_chunk_frames;
        const std::size_t eff_pcm44_samples = is_nonface_subchunk
            ? static_cast<std::size_t>(eff_chunk_frames) * kPcm44Rate / 25u : chunk_pcm44_samples;
        const bool live_face = video_arch == "flashhead" && eff_chunk_frames == 24 &&
            !holding_dream_loop && mode == "voice_and_video" && supports_short_onset;
        const bool opening = speech_onset.eligible(epoch0, live_face, drama_speaking);
        const auto target = opening ? speech_onset.target() : eff_pcm44_samples;
        const auto preview = speech_onset.needs_preview(epoch0, live_face, buffered_frames)
            ? target : 0;
        int drama_steps_since_yield = 0;
        int drama_fg_yield_ms = 0;
        const auto opened = [&] {
          if (line_opens) {
            const auto quiet = SpeechOnset::quiet_start(pending_pcm_44k);
            if (quiet == pending_pcm_44k.size()) return false;
            pending_pcm_44k.erase(pending_pcm_44k.begin(), pending_pcm_44k.begin() + static_cast<std::ptrdiff_t>(quiet));
            line_opens = false;
          }
          return true;
        };
        while (!opened() || pending_pcm_44k.size() < target) {
          if (barge_interrupt_seq.load(std::memory_order_acquire) != bi_seq0 ||
              barge_epoch.load(std::memory_order_acquire) != epoch0) {
            write_barge_aborted_sal1();
            return true;
          }
          if (drama_speaking) {
            step_scheduler_once_locked(true, preview);
            // Yield between 18 ms Drama 3 frames if a Hard-RT op (ATD 15 ms, Parakeet STT 35 ms,
            // barge-in, or queued speak) is waiting so STT never stalls 400-600 ms behind TTS!
            if (gpu_lock.has_rt_waiter()) {
              lk.yield_briefly();
              if (barge_interrupt_seq.load(std::memory_order_acquire) != bi_seq0 ||
                  barge_epoch.load(std::memory_order_acquire) != epoch0) {
                write_barge_aborted_sal1();
                return true;
              }
            }
            if (is_ltx_engine && !written_ahead() && gpu_lock.has_fg_llm_active_or_waiting()) {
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
              settle_segment_tail_locked();
            }
            if (!start_next_segment_locked(nullptr, err_out)) return false;
            prefilled_segment_this_chunk = true;
            continue;
          }
          break;
        }

        hold.reset();
        has_speech = !pending_pcm_44k.empty();
        if (unshown > 0 && !has_speech && video_arch == "flashhead") end_line_locked();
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
          const bool partial = opening && speech_onset.take(
              pending_pcm_44k.size(), drama_speaking, !pending_texts.empty());
          speech_emit_frames = partial ? speech_onset.emit_frames : eff_chunk_frames;
          if (has_speech) {
            speech_was_active = true;
            line_unmade = false;
            speech_active_atomic.store(true, std::memory_order_release);
            chunk_44k.assign(eff_pcm44_samples, 0.0f);
            const auto take = partial ? speech_onset.emit_samples() : std::min(eff_pcm44_samples, pending_pcm_44k.size());
            for (std::size_t i = 0; i < take; ++i) {
              chunk_44k[i] = pending_pcm_44k.front();
              pending_pcm_44k.pop_front();
            }
            if (partial) {
              // Condition the trailing mouth shapes on real future audio.
              // These samples stay queued for playback with the next block.
              std::copy_n(pending_pcm_44k.begin(), std::min(eff_pcm44_samples - take, pending_pcm_44k.size()),
                          chunk_44k.begin() + take);
            }
            // Until chunk zero leaves the renderer, none of its audio has
            // actually played. In particular, a partial stage may have 1-20
            // codec frames and zero decoded samples at commit. Reconcile the
            // scheduler with the now complete block, just like a full stage,
            // so next-block synthesis doesn't run ahead of first video.
            // Also finish rendering before starting the following decode
            // when a queued segment or a short opening leaves little headroom.
            const bool low_water = preview && SpeechOnset::protect_video(
                buffered_frames, std::chrono::duration<double, std::milli>(
                                     std::chrono::steady_clock::now() - overall_wall_t0).count());
            if (video_arch == "flashhead" && drama_speaking && (partial || low_water ||
                (take == eff_pcm44_samples && !speech_chunk0_done.load(std::memory_order_acquire)))) {
              (void)host->command(drama_id, "resume_staged", "{\"buffered_audio_ms\":700}");
            }
            if (pending_pcm_44k.empty() && !drama_speaking && pending_texts.empty() &&
                take < eff_pcm44_samples) {
              const int real_f = static_cast<int>((take * 25u + kPcm44Rate - 1u) / kPcm44Rate);
              if (video_arch == "flashhead") {
                speech_emit_frames = MotionHistory::closing_frames(real_f, eff_chunk_frames);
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
          // World voiceover is sliced to 32 frames. The unlocked path
          // below reads an entire video_chunk_frames block of samples.
          const bool allow_fg_yield = !is_nonface_subchunk && has_speech && was_speaking_before &&
                                      !prefilled_segment_this_chunk &&
                                      !has_pending_transition &&
                                      speech_fg_slice_ms == 0 &&
                                      gpu_lock.has_fg_llm_active_or_waiting() &&
                                      (buffered_frames < 0 || buffered_frames >= min_fg_yield_buf);
          if (!allow_fg_yield) {
            std::vector<std::int16_t> pcm_i16;
            bool is_idle_slice_render = false;
            const char* render_command = nullptr;  // what this block was asked for with, if it can be asked again
            std::string render_request;
            bool used_prerendered_nonface_chunk = false;
            bool refilling_world = false;
            std::vector<std::byte> prerendered_rgb;
            if (has_speech && alone) {
              pcm_i16.resize(static_cast<std::size_t>(speech_emit_frames) * kPcm44Rate / 25u);
              for (std::size_t i = 0; i < pcm_i16.size(); ++i) {
                pcm_i16[i] = static_cast<std::int16_t>(std::lround(std::clamp(chunk_44k[i], -1.0f, 1.0f) * 32767.0f));
              }
              clip_out = "voice_over_" + active_scene;
            } else if (has_speech && !holding_dream_loop && live_world_active &&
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
                  drift_into_shot(pj);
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
                          settle_segment_tail_locked();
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
            if (has_speech && !alone && !used_prerendered_nonface_chunk) {
              if (live_face && line_frames < 0) {
                std::vector<std::byte> taken;
                join_earlier(idle_queued, &taken);
                line_seam.joined();
                std::lock_guard<std::mutex> slk(slice_mu);
                held_idle.swap(idle_rgb_slices);
                idle_rgb_slices.clear();
                if (!taken.empty()) held_idle.push_front(std::move(taken));
                line_frames = 0;
              } else if (line_frames < 0) {
                discard_unsent_idle_slices();
              }
              sync_flashhead_prefix_locked();
              pcm_i16.resize(eff_pcm44_samples);
              for (std::size_t i = 0; i < eff_pcm44_samples; ++i) {
                const float c = std::clamp(chunk_44k[i], -1.0f, 1.0f);
                pcm_i16[i] = static_cast<std::int16_t>(std::lround(c * 32767.0f));
              }
              send_voice(pcm_i16.data(), std::min(pcm_i16.size(), speech_emit_frames * std::size_t{kPcm44Rate} / 25u),
                         !speech_chunk0_done.load(std::memory_order_acquire));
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
                render_request = "{\"topic\":\"tts/pcm_16k\",\"offset\":0,\"valid_frames\":" +
                                 std::to_string(speech_emit_frames) + "}";
                (void)host->command(fh_id, "queue_audio", render_request);
                if (!partial) render_command = "queue_audio";
              }
              if (partial) {
                // queue_audio owns its copy. Undo the unplayed part of the
                // analysis window before the next 16 kHz history shift.
                const auto unused = (24 - speech_onset.emit_frames) * (16000 / 25);
                std::move_backward(rolling_w2v_16k.begin(), rolling_w2v_16k.end() - unused,
                                   rolling_w2v_16k.end());
              }
            } else if (has_speech && alone) {
              // Nothing to render.
            } else if (!holding_dream_loop && !live_world_active && speech_was_active &&
                       settle_chunks_left > 0 && fh_id != kInvalidModelId &&
                       mode != "voice_only" && mode != "motion_only") {
              // What a line that nobody saw had taken the place of comes first.
              if (take_idle_slices(idle_want, sal1_out, clip_out, mood_out)) return true;
              discard_unsent_idle_slices();
              sync_flashhead_prefix_locked();
              way_left = settle_chunks_left--;
              is_idle_slice_render = settle_chunks_left == 0;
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
              render_command = "request_settle";
              render_request = settle_chunks_left ? "{\"quiet\":true}" : "{}";
              (void)host->command(fh_id, render_command, render_request);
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
              bool bridging = false, hurry = false;
              const int joined = gesture_asked.exchange(false, std::memory_order_acq_rel) && mode != "motion_only" && idle_spare
                  ? start_gesture_from_home_locked(SpeechOnset::spare_idle(
                        idle_queued, std::chrono::duration<double, std::milli>(
                                         std::chrono::steady_clock::now() - overall_wall_t0).count(),
                        clip_seam.usual_ms.load(std::memory_order_relaxed))) : -1;
              if (joined >= 0) clip_seam.joined();
              if (joined > 0) {
                *idle_spare += joined;
                idle_want += joined;  // the caller had this many more
                left_out = send_join(ask, *idle_spare);
              }
              if (joined < 0 && mode != "motion_only") {
                std::string br_j;
                const bool talk = steady_now_ms() - last_live_input_ms.load(std::memory_order_relaxed) < 900;
                if (host->command(fh_id, "begin_base_idle_bridge", talk ? "{\"can_wait\":true}" : "{}", &br_j)) {
                  (void)json::get_bool(br_j, "bridging", bridging);
                  (void)json::get_bool(br_j, "hurry", hurry);
                }
              }
              if (bridging) {
                discard_unsent_idle_slices();
                if (hurry) join_earlier(last_sent_rgb_9f.since_action());
                sync_flashhead_prefix_locked();
                is_idle_slice_render = true;
                std::fill(rolling_w2v_16k.begin(), rolling_w2v_16k.end(), 0.0f);
              } else {
                // If we already hold unsent slices of a non-base clip (e.g. direct arrived mid-gesture),
                // serve the next slice cleanly so zero frames are skipped!
                if (take_idle_slices(idle_want, sal1_out, clip_out, mood_out)) return true;
                if (line_withdrawn) sync_flashhead_prefix_locked();
                is_idle_slice_render = true;
                std::fill(rolling_w2v_16k.begin(), rolling_w2v_16k.end(), 0.0f);
                if (is_nonface_subchunk && buffered_frames >= 56 && speak_yield == 0 &&
                    !gpu_lock.has_fg_llm_active_or_waiting()) {
                  std::string receipt;
                  (void)host->command(fh_id, "request_idle", "{\"reserve_world\":true}", &receipt);
                  (void)json::get_bool(receipt, "refilling", refilling_world);
                } else {
                  wait_for_film_locked((buffered_frames - 3) * 40 - static_cast<int>(std::chrono::duration<double, std::milli>(
                      std::chrono::steady_clock::now() - chunk_wall_t0).count()));
                  (void)host->command(fh_id, "request_idle", "{}");
                }
              }
            }

            const auto video_t0 = std::chrono::steady_clock::now();
            const double drama_ms_chunk =
                std::chrono::duration<double, std::milli>(video_t0 - chunk_wall_t0).count();
            int chunk_steps_used = 0;
            bool aborted_idle_for_speak = false, action = false;
            std::vector<std::byte> rgb_bytes;
            if (has_speech && voice_over && fh_id == painter) {
              // The place keeps moving under a long line.
              (void)host->command(fh_id, "request_idle", "{\"reserve_world\":true}");
              for (int slice = 1; painting("{}") &&
                   dream_staging_count.load(std::memory_order_acquire) == 0 &&
                   SpeechOnset::painting_ms(voice_ahead, std::chrono::duration<double, std::milli>(
                       std::chrono::steady_clock::now() - overall_wall_t0).count(), next_paint_ms) > 0; ++slice) {
                step_scheduler_once_locked(/*advance_drama=*/false);
                (void)gpu_lock.yield_rt_if_waiting();
                if (slice % 3 == 0 && !written_ahead() && gpu_lock.has_fg_llm_active_or_waiting())
                  lk.yield_to_fg_llm(40, barge_epoch, epoch0);
                if (barge_interrupt_seq.load(std::memory_order_acquire) != bi_seq0) break;
              }
            }
            if (has_speech && alone) {
              // Sound only.
            } else if (used_prerendered_nonface_chunk) {
              rgb_bytes = std::move(prerendered_rgb);
              is_idle_slice_render = false;
            } else if (holding_dream_loop && !dream_hold_frames.empty() && mode != "voice_only") {
              take_held_locked(has_speech ? std::max(1, speech_emit_frames) : 8, rgb_bytes, clip_out);
              is_idle_slice_render = false;
            } else if (fh_id != kInvalidModelId && mode != "voice_only") {
              const bool is_ltx_loop = (video_arch == "ltx23" || video_arch == "ltx25");
              int ltx_slices_since_yield = 0;
              int fg_yield_used_ms = 0;
              // Nobody waits for a quiet block while enough pictures are queued. `kept` last until the next block.
              // What the avatar thinks, and gives its voice, goes before it. Once that is a line to be said, this block
              // has to get out of its way.
              const auto spare_pictures = [&](int kept = 15) {
                return buffered_frames < 0 ? 999
                    : buffered_frames - kept - static_cast<int>(std::chrono::duration<double, std::milli>(
                          std::chrono::steady_clock::now() - chunk_wall_t0).count() / 40.0);
              };
              const auto let_the_reply_go_first = [&] {
                const int spare = spare_pictures();
                const auto at_it = [&] {
                  return speak_pending.load(std::memory_order_acquire) == 0 && !speech_active_atomic.load(std::memory_order_acquire) &&
                         (lines_in_the_making.load(std::memory_order_acquire) > 0 || gpu_lock.has_fg_llm_active_or_waiting());
                };
                if (spare > 0 && at_it()) gpu_lock.lend_rt(std::min(spare * 40, 1000), [&] { return !at_it(); });
              };
              const auto line_came = [&] {
                return speak_pending.load(std::memory_order_acquire) > 0 || drama_speaking || !pending_texts.empty();
              };
              for (int guard = 0; guard < 256; ++guard) {
                // The way home is thrown away with the line, and begins again after it.
                if ((has_speech || render_command) && barge_interrupt_seq.load(std::memory_order_acquire) != bi_seq0) {
                  (void)host->command(fh_id, "barge_in", "{\"attentive\":true}");
                  write_barge_aborted_sal1();
                  return true;
                }
                std::string pj;
                const auto pop_args = refilling_world ? "{\"wait_for_refill\":true}" : "{}";
                if (!host->command(fh_id, "pop_chunk", pop_args, &pj, &rgb_bytes, err_out)) return false;
                bool has_c = false;
                (void)json::get_bool(pj, "has_chunk", has_c);
                if (has_c) {
                  (void)json::get_string(pj, "clip", clip_out);
                  (void)json::get_bool(pj, "action", action);
                  (void)json::get_int(pj, "steps_used", chunk_steps_used);
                  drift_into_shot(pj);
                  // Every render differs. Take another if this block would jump, the queue
                  // covers it, and no reply is waiting.
                  if (render_command && video_arch == "flashhead" && rgb_bytes.size() >= kRgbFrameBytes &&
                      speak_pending.load(std::memory_order_acquire) == 0) {
                    const auto now = std::chrono::steady_clock::now();
                    const double took = std::chrono::duration<double, std::milli>(
                                            (now - overall_wall_t0) + (now - video_t0)).count();
                    std::unique_lock<std::mutex> slk(slice_mu);
                    if (buffered_frames * 40.0 - took > 200.0 &&
                        last_sent_rgb_9f.snaps(rgb_bytes.data(), rgb_bytes.size() / kRgbFrameBytes)) {
                      need_motion_prefix_sync = true;
                      slk.unlock();
                      // Whoever writes the reply comes first. If it was written by then, this block will do.
                      lk.yield_to_fg_llm(std::max(0, spare_pictures(18)) * 40, barge_epoch, epoch0);
                      if (barge_interrupt_seq.load(std::memory_order_acquire) != bi_seq0) continue;
                      if (speak_pending.load(std::memory_order_acquire) > 0 ||
                          barge_epoch.load(std::memory_order_acquire) != epoch0) break;
                      sync_flashhead_prefix_locked();
                      (void)host->command(fh_id, "once_more", "{}");
                      (void)host->command(fh_id, render_command, render_request);
                      continue;
                    }
                  }
                  break;
                }
                if (!is_ltx_loop && !has_speech) {
                  let_the_reply_go_first();
                  if (barge_interrupt_seq.load(std::memory_order_acquire) != bi_seq0) {
                    write_barge_aborted_sal1();  // the face was told to drop this block, so none would come
                    return true;
                  }
                  if (line_came() && spare_pictures(13) > 0 && speak_yield == 0) {
                    std::string cj;
                    if (host->command(fh_id, "cancel_idle", "{}", &cj) &&
                        json::get_bool(cj, "cancelled", aborted_idle_for_speak) && aborted_idle_for_speak) {
                      std::lock_guard<std::mutex> slk(slice_mu);
                      need_motion_prefix_sync = line_withdrawn = true;
                      yield_to_pending_speak = true;
                      break;
                    }
                  }
                }
                step_scheduler_once_locked(/*advance_drama=*/!is_ltx_loop);
                // Parakeet and turn detection also use the RT lane. LTX
                // generates multiple slices per chunk, including while
                // the caller speaks over a silent world. Do not hold their
                // admission until the whole video chunk is finished.
                if ((is_ltx_loop || has_speech) && gpu_lock.yield_rt_if_waiting()) {
                  if (barge_interrupt_seq.load(std::memory_order_acquire) != bi_seq0 ||
                      barge_epoch.load(std::memory_order_acquire) != epoch0) {
                    (void)host->command(fh_id, "barge_in", "{\"attentive\":true}");
                    write_barge_aborted_sal1();
                    return true;
                  }
                }
                if (is_ltx_loop) {
                  if (dream_staging_count.load(std::memory_order_acquire) > 0 &&
                      !holding_dream_loop && hold_dream_locked()) {
                    // A new Dream (or Wake) is waiting to stage on LTX-2.5 right now: abort this
                    // throwaway Dream-A chunk immediately (~35 ms) and enter 0%-GPU dream-hold so
                    // audio/video stay 25 fps while the new Dream gets immediate GPU access!
                    take_held_locked(has_speech ? std::max(1, speech_emit_frames) : 8, rgb_bytes, clip_out);
                    is_idle_slice_render = false;
                    break;
                  }
                  // A line can be queued, or begun, while this block steps aside.
                  if (!has_speech && line_came()) {
                    // Abort an in-flight throwaway LTX idle chunk BEFORE v_carry_seq_ is written so
                    // Speech Chunk 0 starts in ~150 ms instead of burning 1.5-2.0s finishing idle!
                    // In a place it is not thrown away: the voice goes first, over the pictures
                    // already shown, and the painting goes on under it.
                    std::string cj;
                    bool cancelled = live_world_active;
                    if (speak_yield == 0 && (cancelled ||
                        (host->command(fh_id, "cancel_idle", "{}", &cj) &&
                         json::get_bool(cj, "cancelled", cancelled) && cancelled))) {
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
                      let_the_reply_go_first();
                    } else if (!has_speech && live_world_active) {
                      // Give an incoming question a decoding window even near
                      // the end of the video buffer. Bound the low-runway cost
                      // and lend more time when playback is covered. With more
                      // pictures queued than a reply takes to write, step aside.
                      const bool buffered = est_rem_f >= 18;
                      const bool plenty = est_rem_f >= 40;
                      if (fg_yield_used_ms < (plenty ? 2500 : buffered ? 550 : 160) &&
                          ++ltx_slices_since_yield >= (plenty ? 1 : 2)) {
                        ltx_slices_since_yield = 0;
                        const auto ty0 = std::chrono::steady_clock::now();
                        lk.yield_to_fg_llm(plenty ? 250 : buffered ? 100 : 55, barge_epoch, epoch0);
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
            // One that gives way to a line is not made. If the line does not come, or nobody sees it, it still is.
            if (!has_speech && !line_unmade) {
              if (!aborted_idle_for_speak) way_left = speech_was_active ? settle_chunks_left : 0;
              else if (way_left) speech_was_active = (settle_chunks_left = way_left) > 0;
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
                  "drama=%.0fms vid=%.0fms tot=%.0fms buf=%d join=%.1f\n",
                  video_arch.c_str(), active_scene.c_str(), clip_out.c_str(), has_speech ? 1 : 0,
                  rgb_bytes.size() / kRgbFrameBytes, chunk_steps_used, drama_ms_chunk, vid_ms,
                  tot_ms, buffered_frames, [&] {  // the step to it from the last picture shown
                    std::lock_guard<std::mutex> slk(slice_mu);
                    return rgb_bytes.size() < kRgbFrameBytes ? 0.0 : last_sent_rgb_9f.step(rgb_bytes.data());
                  }());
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
            carry_light(rgb_bytes);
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
              {
                std::lock_guard<std::mutex> slk(slice_mu);
                idle_rgb_slices.clear();
                idle_slice_clip = clip_out;
                idle_slice_action = action;
                idle_slice_mood = mood_out;
                const auto slice = static_cast<std::size_t>(idle_slice_f) * kRgbFrameBytes;
                for (std::size_t off = 0; off < rgb_bytes.size(); off += slice) {
                  const auto* at = rgb_bytes.data() + off;
                  idle_rgb_slices.emplace_back(at, at + std::min(slice, rgb_bytes.size() - off));
                }
              }
              if (buffered_frames >= 6 && speak_pending.load(std::memory_order_acquire) == 0 &&
                  !gpu_lock.has_rt_waiter() && !gpu_lock.has_fg_llm_active_or_waiting() &&
                  !gpu_lock.has_awaited_media() &&
                  steady_now_ms() - last_live_input_ms.load(std::memory_order_relaxed) > 2000) {  // not while a caller talks
                (void)host->command(fh_id, "cache_idle_block", "{}");
              }
              return take_idle_slices(idle_want, sal1_out, clip_out, mood_out);
            }
            if (!rgb_bytes.empty()) {
              std::lock_guard<std::mutex> slk(slice_mu);
              record_sent_rgb_locked(rgb_bytes.data(), rgb_bytes.size(), true);
              if (has_speech && line_frames >= 0) line_frames += static_cast<int>(total_frames);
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
            if (has_speech && enlarging) enlarging->follows();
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
      if (barge_epoch.load(std::memory_order_acquire) != epoch0 ||
          barge_interrupt_seq.load(std::memory_order_acquire) != bi_seq0) {
        write_barge_aborted_sal1();
        return true;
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

      if (holding_dream_loop && !dream_hold_frames.empty() && mode != "voice_only") {
        take_held_locked(std::max(1, speech_emit_frames), rgb_bytes, clip_out);
      } else if (fh_id != kInvalidModelId && mode != "voice_only") {
        const bool is_ltx_loop = (video_arch == "ltx23" || video_arch == "ltx25");
        int ltx_slices_since_yield = 0;
        int fg_yield_used_ms = 0;
        for (int guard = 0; guard < 256; ++guard) {
          if (barge_interrupt_seq.load(std::memory_order_acquire) != bi_seq0) {
            (void)host->command(fh_id, "barge_in", "{\"attentive\":true}");
            write_barge_aborted_sal1();
            return true;
          }
          std::string pj;
          if (!host->command(fh_id, "pop_chunk", "{}", &pj, &rgb_bytes, err_out)) return false;
          bool has_c = false;
          (void)json::get_bool(pj, "has_chunk", has_c);
          if (has_c) {
            (void)json::get_string(pj, "clip", clip_out);
            break;
          }
          step_scheduler_once_locked();
          if (gpu_lock.yield_rt_if_waiting()) {
            if (barge_interrupt_seq.load(std::memory_order_acquire) != bi_seq0 ||
                barge_epoch.load(std::memory_order_acquire) != epoch0) {
              (void)host->command(fh_id, "barge_in", "{\"attentive\":true}");
              write_barge_aborted_sal1();
              return true;
            }
          }
          if (is_ltx_loop && dream_staging_count.load(std::memory_order_acquire) > 0 &&
              !holding_dream_loop && hold_dream_locked()) {
            take_held_locked(std::max(1, speech_emit_frames), rgb_bytes, clip_out);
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
        carry_light(rgb_bytes);
        std::lock_guard<std::mutex> slk(slice_mu);
        record_sent_rgb_locked(rgb_bytes.data(), rgb_bytes.size(), true);
        if (line_frames >= 0) line_frames += static_cast<int>(rgb_bytes.size() / kRgbFrameBytes);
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
      if (enlarging) enlarging->follows();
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

  /// She comes home and stays there for the time given, or no longer: a gesture that starts there is being made.
  void wait_at_home_locked(int ms) {
    if (ms > 0) gesture_asked.store(true, std::memory_order_release);
    (void)host->command(flashhead_id, "wait_at_home", "{\"ms\":" + std::to_string(ms) + "}");
  }

  /// Apply mood/gesture from a direct payload or SparkScore `answers` object (caller holds GPU lock).
  void apply_direction_locked(std::string_view payload, std::string& out_mood,
                              std::string& out_gesture) {
    std::string m, g, src, drop;
    bool sticky_lock = mood_locked;
    bool from_speak = false, asked = false;
    (void)json::get_bool(payload, "sticky_lock", sticky_lock);
    (void)json::get_bool(payload, "asked", asked);
    (void)json::get_bool(payload, "from_speak", from_speak);
    (void)json::get_string(payload, "source", src);
    (void)json::get_string(payload, "drop", drop);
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

    if (int ms = 0; flashhead_id != kInvalidModelId && json::get_int(payload, "wait_ms", ms)) wait_at_home_locked(ms);

    mood_locked = sticky_lock;
    if (!m.empty()) mood = m;
    if (!g.empty()) gesture_asked.store(true, std::memory_order_release);
    if (fh_id != kInvalidModelId && (!m.empty() || !g.empty() || !drop.empty() || has_energy)) {
      std::ostringstream a;
      a << "{\"energy\":" << energy;
      if (!m.empty()) a << ",\"mood\":\"" << json::escape(m) << "\"";
      if (!g.empty()) a << ",\"gesture\":\"" << json::escape(g) << "\"";
      if (!drop.empty()) a << ",\"drop\":\"" << json::escape(drop) << "\"";
      if (from_speak) a << ",\"from_speak\":true";
      if (asked) a << ",\"asked\":true";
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
  /// `words`, with commas between them, are names and the like that may well be said.
  bool transcribe_audio_bytes(const std::byte* data, std::size_t size, std::string& json_out,
                              std::string* err_out, const std::string& words = {}) {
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

    // Beside whatever holds the GPU: a caller's words must not wait 600 ms for the avatar's face.
    std::lock_guard<std::mutex> lk(stt_mu);
    BusTensor bt{};
    bt.topic = "stt/pcm_16k";
    bt.dtype = DType::F32;
    bt.rank = 1;
    bt.shape = {pcm.size(), 0, 0, 0};
    bt.ptr = pcm.data();
    bt.byte_size = pcm.size() * sizeof(float);
    bt.on_device = false;
    host->bus().publish(std::move(bt));
    std::string expected;
    std::istringstream list(words);
    std::size_t n = 0;
    for (std::string word; n < 64 && std::getline(list, word, ',');)
      if (!word.empty() && word.size() <= 64) expected += (n++ ? ",\"" : "\"") + json::escape(word) + "\"";
    return host->command(stt_id, "transcribe", "{\"topic\":\"stt/pcm_16k\",\"words\":[" + expected + "]}", &json_out,
                         nullptr, err_out);
  }

  /// Advance Fish Audio Realtime1-Mini-ATD by one 320 ms audio chunk under RtGpuGuard
  /// so turn detection and barge-in preempt background LLM/scoring work cleanly.
  bool step_turn_audio_bytes(const std::byte* data, std::size_t size, std::string_view ctype_lo,
                             bool playing, std::string& json_out, std::string* err_out) {
    if (atd_id == kInvalidModelId) {
      if (err_out) *err_out = "ATD Turn Detector Sparkle not loaded";
      return false;
    }
    std::vector<float> pcm;
    std::uint32_t sr = 16000;
    if (size >= 44 && std::memcmp(data, "RIFF", 4) == 0) {
      if (!decode_wav_mono_f32(data, size, pcm, &sr, err_out)) return false;
    } else if (ctype_lo.find("float") != std::string_view::npos && (size % sizeof(float)) == 0 &&
               size >= 4) {
      const std::size_t n = size / sizeof(float);
      pcm.resize(n);
      std::memcpy(pcm.data(), data, n * sizeof(float));
    } else if (size >= 2) {
      const std::size_t n = size / sizeof(std::int16_t);
      const auto* s16 = reinterpret_cast<const std::int16_t*>(data);
      pcm.resize(n);
      for (std::size_t i = 0; i < n; ++i) pcm[i] = static_cast<float>(s16[i]) / 32768.0f;
    } else {
      if (err_out) *err_out = "Empty ATD audio payload";
      return false;
    }
    if (sr != 16000) pcm = resample_linear(pcm.data(), pcm.size(), sr, 16000);

    RtGpuGuard lk(gpu_lock);
    BusTensor bt{};
    bt.topic = "atd/pcm_16k";
    bt.dtype = DType::F32;
    bt.rank = 1;
    bt.shape = {pcm.size(), 0, 0, 0};
    bt.ptr = pcm.data();
    bt.byte_size = pcm.size() * sizeof(float);
    bt.on_device = false;
    host->bus().publish(std::move(bt));
    const std::string cmd_args =
        std::string("{\"topic\":\"atd/pcm_16k\",\"playing\":") + (playing ? "true" : "false") + "}";
    const bool ok = host->command(atd_id, "step", cmd_args, &json_out, nullptr, err_out);
    BusTensor gone{};
    gone.topic = "atd/pcm_16k";
    host->bus().publish(std::move(gone));
    return ok;
  }
};

bool yield_gpu_for_rt(void* user) noexcept {
  auto* st = static_cast<LiveEngineState*>(user);
  if (!st || !st->host) return true;
  st->gpu_lock.gpu_answered();
  st->yield_media_for_speech();
  // A caller who speaks up waits for an answer now, not for the scene. A film they are watching goes on.
  if (st->last_live_input_ms.load(std::memory_order_relaxed) >
          st->awaited_since_ms.load(std::memory_order_relaxed) &&
      !st->host->command(st->flashhead_id, "plays_film", "{}")) {
    st->gpu_lock.media_can_wait();
  }
  if (st->gpu_lock.yield_bg_if_rt_waiting([&]() noexcept { (void)st->host->cuda().sync(); })) {
    st->rt_yields.fetch_add(1, std::memory_order_relaxed);
  }
  return st->wanted();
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

#if GLITTER_HAS_CUDA
/// Through the upscale Sparkle, if there is one. Without it, or when it fails, the filter does it.
bool enlarge_locked(LiveEngineState& st, void* small, void* large, int frames, float& ms) {
  if (st.upscale_id == kInvalidModelId) return false;
  const std::size_t bytes = std::size_t(frames) * LiveDetail::frame_bytes;
  st.host->bus().publish({.topic = "video/small", .ptr = small, .byte_size = bytes});
  st.host->bus().publish({.topic = "video/large", .ptr = large, .byte_size = 4 * bytes});
  std::string out, err;
  double took = 0;
  if (!st.host->command(st.upscale_id, "enlarge", "{}", &out, nullptr, &err)) {
    std::fprintf(stderr, "[live] %s\n", err.c_str());
    st.upscale_id = kInvalidModelId;  // not every block of a call
    return false;
  }
  if (json::get_number(out, "ms", took)) ms = static_cast<float>(took);
  return true;
}

// Return false only while we can still send the original SAL1 on failure.
// SAL2 is opt-in: PCM first, then RGB in presentation order. The gateway
// can resample the complete audio and start playout after three frames.
constexpr std::size_t kDetailRoom = 5 * 64 * LiveDetail::frame_bytes;
bool send_live_detail(int fd, LiveEngineState& st, const std::vector<std::byte>& native,
                      std::vector<std::pair<std::string, std::string>> headers,
                      bool progressive, PriorityGpuLock::NextStep& enlarging) {
  if (native.size() < 16 || std::memcmp(native.data(), "SAL1", 4)) return false;
  std::uint32_t flags, rgb, pcm;
  std::memcpy(&flags, native.data()+4, 4);
  std::memcpy(&rgb, native.data()+8, 4);
  std::memcpy(&pcm, native.data()+12, 4);
  constexpr auto frame = LiveDetail::frame_bytes;
  if (!rgb || rgb % frame || 5ULL * rgb > kDetailRoom || 16ULL+rgb+pcm != native.size()) return false;
  const int frames = rgb / frame;
  const bool stream = progressive && (flags & 1) && frames >= 11;  // the voice comes first
  MemorySlab room;
  {
    std::lock_guard<std::mutex> lk(st.detail_mu);
    room = std::move(st.detail_room);
  }
  if (!room.valid() && !room.allocate(kDetailRoom, MemKind::HostLocked)) return false;
  auto* expanded = room.data() + rgb;
  std::memcpy(room.data(), native.data() + 16, rgb);

  // The whole block at once. It takes the GPU a few ms, but behind a film being
  // made every new turn on it is a wait of up to 120 ms.
  const auto start = std::chrono::steady_clock::now();
  float kernel_ms = 0;
  {
    RtGpuGuard guard(st.gpu_lock);
    enlarging.arrived();
    if (!enlarge_locked(st, room.data(), expanded, frames, kernel_ms) &&
        !st.detail.run(st.host->cuda().stream(), room.data(), expanded, frames, kernel_ms)) return false;
  }
  const double ms = std::chrono::duration<double, std::milli>(
      std::chrono::steady_clock::now()-start).count();
  headers.emplace_back("x-sparklive-side", "1024");
  headers.emplace_back("x-glitter-detail-frames", std::to_string(frames));
  headers.emplace_back("x-glitter-detail-ms", std::to_string(ms));
  headers.emplace_back("x-glitter-detail-kernel-ms", std::to_string(kernel_ms));
  std::byte header[16];
  std::memcpy(header, native.data(), 16);
  if (stream) std::memcpy(header, "SAL2", 4);
  const std::uint32_t bytes = rgb*4;
  std::memcpy(header+8, &bytes, 4);
  const auto* audio = native.data()+16+rgb;
  send_http(fd, 200, "OK", "application/octet-stream", nullptr, 16+bytes+pcm, headers);
  // After a partial response the caller closes, so the receiver discards the incomplete tail.
  const bool begun = send_all(fd, header, 16) && (!stream || send_all(fd, audio, pcm)) &&
                     send_all(fd, expanded, 4 * frame);
  // It is on its way. The rest arrives while the first picture is shown.
  st.picture_sent();
  (void)(begun && send_all(fd, expanded + 4 * frame, 4 * (std::size_t(rgb) - frame)) &&
         (stream || send_all(fd, audio, pcm)));
  std::lock_guard<std::mutex> lk(st.detail_mu);
  if (!st.detail_room.valid()) st.detail_room = std::move(room);
  return true;
}
#endif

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
        add_model("qwen4-bank2", "enntity-glitter");
        add_model("systemone", "enntity-glitter");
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
    if (st->atd_id != kInvalidModelId) {
      add_model("realtime1-mini-atd", "enntity-glitter");
      add_model("atd", "enntity-glitter");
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

  // Offline Studio imports use the same GPU encoders as live filming. Limit each
  // clip request to three chunks (54 MiB) within the 64 MiB HTTP body limit.
  const bool import_clip = req.path == "/v1/live/encode_clip";
  if (req.method == "POST" && (import_clip || req.path == "/v1/live/encode_anchor")) {
    if (st->flashhead_id == kInvalidModelId) {
      send_json(fd, 503, "{\"ok\":false,\"error\":\"FlashHead Sparkle not loaded\"}");
      ::close(fd);
      return;
    }
    const std::size_t frames = req.body.size() / kRgbFrameBytes;
    if (import_clip && (!frames || frames > 72 || req.body.size() % kRgbFrameBytes)) {
      send_json(fd, 400, "{\"ok\":false,\"error\":\"expected 1 to 72 raw 512x512 RGB frames\"}");
      ::close(fd);
      return;
    }
    if (!import_clip && req.body.size() != kRgbFrameBytes) {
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
      st->studio_rgb_buf.assign(body, body + req.body.size());
      BusTensor bt{};
      bt.topic = "studio/encode_rgb";
      bt.dtype = DType::FP8_E4M3;  // 1 byte/element raw RGB buffer
      if (import_clip) {
        bt.rank = 4;
        bt.shape = {frames, 512, 512, 3};
      } else {
        bt.rank = 3;
        bt.shape = {512, 512, 3};
      }
      bt.ptr = st->studio_rgb_buf.data();
      bt.byte_size = st->studio_rgb_buf.size();
      bt.on_device = false;
      st->host->bus().publish(std::move(bt));
      ok = st->host->command(st->flashhead_id, import_clip ? "encode_clip" : "encode_anchor",
                             "{\"topic\":\"studio/encode_rgb\"}",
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
      std::string out_j, err = "Embedding Sparkle not loaded";
      bool ok = false;
      if (const std::string name = st->find_dormant_embedder(); !name.empty()) {
        BgMediaGpuGuard lk(st->gpu_lock);
        ModelId slot = kInvalidModelId;
        bool swapped = false;
        ok = st->host->acquire_on_demand(name, &slot, &swapped, &err) &&
             st->host->command(slot, "embed", body_sv, &out_j, nullptr, &err);
        if (swapped) (void)st->host->release_on_demand(slot);
      }
      send_json(fd, ok ? 200 : 503, ok ? out_j : "{\"ok\":false,\"error\":\"" + json::escape(err) + "\"}");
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
    std::string out_j, err, body(body_sv);
    // "on_stage" edits the face as it is on stage now: at home, or the picture of the dream it is in.
    TempFile staged;
    bool on_stage = false;
    if (json::get_bool(body_sv, "on_stage", on_stage) && on_stage && !st->stage_portrait(body, staged, &err)) {
      send_json(fd, 409, "{\"ok\":false,\"error\":\"" + json::escape(err) + "\"}");
      ::close(fd);
      return;
    }
    const bool ok = st->run_image_sparkle_command("edit", body, &out_j, &err);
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

  // The face as it is on stage now, and the films it rests on there: those kept of the scene, and how many there are.
  if (req.path == "/v1/live/stage") {
    std::string scene, err, reply = "{}";
    TempFile staged;
    std::vector<std::uint8_t> picture;
    if (req.method == "POST") {
      (void)json::get_string(body_sv, "scene", scene);
      if (scene != st->active_scene) err = LiveEngineState::kSceneOver;
      else {
        std::string face, args = "{}", seen;
        if (json::get_string(body_sv, "face_path", face)) args = "{\"image_path\":\"" + json::escape(face) + "\"}";
        if ((!st->for_scene("scene_face", args, false, &seen, &err, true) || (face.empty() && !st->for_scene("rests", "{}", false, &reply, &err))) &&
            err.empty()) err = "no face is on stage";
        if (err.empty()) reply = face.empty() ? reply.substr(0, reply.size() - 1) + "," + seen.substr(seen.find("\"face\"")) : seen;
      }
    } else if (st->stage_portrait(reply, staged, &err) && read_file_bytes(staged.path, picture)) {
      reply = "{\"ok\":true,\"image_b64\":\"" + base64_encode_bytes(picture.data(), picture.size()) + "\"}";
    } else if (err.empty()) {
      err = "the picture could not be read";
    }
    send_json(fd, err.empty() ? 200 : 409, err.empty() ? reply : "{\"ok\":false,\"error\":\"" + json::escape(err) + "\"}");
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
    //     Qwen-Image paints one waist-up picture of the avatar there, which is kept. FlashHead then moves and
    //     speaks in it as it does at home. An engine that asks for LTX-2.5 instead has it film on from that
    //     picture, or from the live one (`handoff="live_frame"`), with an acting prompt encoded by Gemma-4.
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
            : LiveEngineState::fnv1a_hex16(std::string(use_ltx_live ? "ltx13:" : "fh16:") + prompt);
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
                          prompt, ltx_prompt, engine_req, handoff, res, seed, paint_seed = picture_seed(body_sv),
                          activate, force, hard_cut, use_entity_ref, use_ltx_live, want_live_world,
                          direct_first_frame, is_non_face_live, cache_key, base_dir, out_path,
                          prompt_hash, my_dream_seq](bool is_async) -> std::pair<int, std::string> {
      struct DreamStagingGuard {
        LiveEngineState* state;
        std::uint64_t seq;
        TempFile temp_file;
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
          staging_guard.entered_hold = st->holding_dream_loop || st->hold_dream_locked();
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
        staging_guard.temp_file.path = tmp_ref;
      }
      if (!want_live_world && !direct_first_frame && img_path.empty() && use_entity_ref &&
          handoff != "live_frame") {
        // The face on stage is dreamt from its own portrait. Any other comes from the video pack.
        if (!use_ltx_live && ent == st->entity) {
          const std::string portrait = "/tmp/glitter_dream_self_" + std::to_string(::getpid()) + "_" +
                                       std::to_string(my_dream_seq) + ".png";
          staging_guard.temp_file.path = portrait;
          RtGpuGuard lk(st->gpu_lock);
          if (st->host->command(st->flashhead_id, "get_live_anchor_rgb",
                                "{\"home\":true,\"png_path\":\"" + json::escape(portrait) + "\"}")) {
            img_path = portrait;
          }
        }
        const ModelId ref_slot = !img_path.empty() ? kInvalidModelId
            : (st->ltx23_id != kInvalidModelId) ? st->ltx23_id : st->fh_id;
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
          if (!use_ltx_live && use_entity_ref && img_path.empty()) {  // never dream up a stranger
            return {404, "{\"ok\":false,\"error\":\"No portrait of '" + json::escape(ent) + "' to dream from\"}"};
          }
          if (st->ltx_live_ephemeral && st->ltx23_id != kInvalidModelId &&
              st->gpu_or_uma_available_gib() < 7.5) {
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
                  : ("The reference is a close-up on a video call. Paint the same close-up again: the same figure at "
                     "exactly the same size and in the same place, the head filling the middle of the picture, the "
                     "shoulders reaching both edges at the bottom, nothing below the chest in view, the camera no "
                     "further away. The same face with everything on it, looking into the camera. Only what the "
                     "description names is different: where they are, the light there, what they wear. Large things "
                     "are only partly seen. The description: " +
                     prompt);
          std::ostringstream req_j;
          req_j << "{\"prompt\":\"" << json::escape(img_prompt) << "\",\"resolution\":" << res
                << ",\"width\":" << res << ",\"height\":" << res << ",\"seed\":" << paint_seed
                << ",\"response_format\":\"path\",\"output_path\":\"" << json::escape(out_path) << "\"";
          if (!img_path.empty()) {
            req_j << ",\"image_path\":\"" << json::escape(img_path) << "\"";
            // FlashHead warps a face that is much smaller than the ones it learned from.
            if (!use_ltx_live) req_j << ",\"same_face\":true";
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
          std::error_code ec;
          std::filesystem::remove(cached_path + ".rests", ec);  // films of the picture before
          std::filesystem::remove(cached_path + ".face", ec);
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
      std::optional<AwaitedMedia> awaited;
      if (activate && use_ltx_live && is_non_face_live) {
        RtGpuGuard lk(st->gpu_lock);
        const auto* enc = st->host->slot(st->ltx_enc_id);
        st->put_first(awaited, st->ltx23_id != kInvalidModelId && enc && enc->resident_weight_bytes());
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
                    !st->holding_dream_loop && st->hold_dream_locked()) {
                  staging_guard.entered_hold = true;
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
          if (!cache_hit) (void)st->for_scene("prepare_scene", "{\"image_path\":\"" + json::escape(cached_path) + "\"}", true);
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
      // It is awaited until the first of it is on its way, and nobody may be watching.
      for (int w = 0; w < 80 && awaited && activated && is_async &&
                      st->sent_scene_gen.load(std::memory_order_acquire) <
                          st->scene_gen.load(std::memory_order_acquire); ++w) {
        std::this_thread::sleep_for(std::chrono::milliseconds(10));
      }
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
           << json::escape(img_b64_in.empty() ? cached_path : std::string{})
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
    bool adaptive_cut = false;
    (void)json::get_bool(body_sv, "adaptive_cut", adaptive_cut);
    GuidedFilm guided;
    guided.read(body_sv);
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

    bool live_take = false, keep_take = false, now = true;
    std::string pose_path;
    std::string scene;  // the one it is for: over, there is nothing to film
    int pose_frame = 32;
    (void)json::get_string(body_sv, "scene", scene);
    (void)json::get_string(body_sv, "pose_path", pose_path);
    (void)json::get_int(body_sv, "pose_frame", pose_frame);
    int home_frame = -1;  // where a gesture of one pass is back home from it
    (void)json::get_int(body_sv, "home_frame", home_frame);
    (void)json::get_bool(body_sv, "live_take", live_take);
    (void)json::get_bool(body_sv, "now", now);
    (void)json::get_bool(body_sv, "keep_take", keep_take);
    bool stream = false;  // on screen while it is filmed. The answer's first line says it has begun, its last how it went
    (void)json::get_bool(body_sv, "stream", stream);
    if (stream && (!live_take || decoupled_return || bookend_settle)) {
      send_json(fd, 400, "{\"ok\":false,\"error\":\"stream needs live_take, without a separate return or bookend_settle\"}");
      ::close(fd);
      return;
    }
    if ((async_idle && (live_take || !pose_path.empty())) ||
        (!pose_path.empty() && decoupled_return && !adaptive_cut) || (async_idle && guided.steps != 0)) {
      send_json(fd, 400, "{\"ok\":false,\"error\":\"live_take, pose_path and guided_steps film while the caller waits, so async must be off. "
                         "With pose_path, a separate return needs adaptive_cut\"}");
      ::close(fd);
      return;
    }

    const std::string cid = canon_motion_id(gesture_id);
    // 1. Instant replay (<2 ms!) if this gesture is ALREADY loaded in FlashHead's dynamic pack
    //    or motion bank (unless caller explicitly requested `force: true` or MP4 export).
    if (!force_forge && !keep_take && !bank_latents && export_mp4_path.empty() && !return_b64_mp4 &&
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

    if (keep_take) {
      std::string out_j, err;
      bool ok = false;
      {
        BgMediaGpuGuard lk(st->gpu_lock);
        ok = st->archive_gesture_locked(gesture_id, export_mp4_path, bookend_settle ? img_path : "", &out_j, &err);
      }
      send_json(fd, ok ? 200 : 400,
                ok ? out_j : "{\"ok\":false,\"error\":\"" + json::escape(err) + "\"}");
      ::close(fd);
      return;
    }

    // Two avatars can both need a nod. Only coalesce duplicate work for the same avatar.
    const std::string flight_key = for_entity + '\0' + cid;
    if (!cid.empty()) {
      std::lock_guard<std::mutex> flk(st->forge_mu);
      if (st->forging_gestures.count(flight_key) > 0) {
        send_json(fd, 202,
                  "{\"ok\":true,\"queued\":true,\"already_forging\":true,\"ready_now\":false,\"id\":\"" +
                      json::escape(cid) + "\",\"gesture\":\"" + json::escape(gesture_id) + "\"}");
        ::close(fd);
        return;
      }
      st->forging_gestures.insert(flight_key);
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
      std::thread([st, flight_key, gesture_id, prompt_name, return_prompt, img_path, category, mood_arg,
                   one_shot, ltx_frames, gesture_frames, decoupled_return, bookend_home,
                   bookend_frame, tail_blend_frames, bookend_settle, seed_val, enqueue_after,
                   save_dir, export_mp4_path, bank_latents, match_portrait_tone, pass_latents,
                   for_entity, adaptive_cut]() {
        ForgeFlightGuard flight{st, flight_key};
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
        const std::string resolved_p = st->read_prompt_unlocked(prompt_name, gesture_id);
        const std::string resolved_return = st->read_prompt_unlocked(return_prompt);
        st->note_media_activity_and_cancel_ple_promote();
        BgMediaGpuGuard lk(st->gpu_lock);
        std::string oj, er;
        if (!st->run_forge_gesture_locked(gesture_id, resolved_p, resolved_return, img_path,
                                          category, mood_arg, one_shot, ltx_frames, gesture_frames,
                                          decoupled_return, bookend_home, bookend_frame,
                                          tail_blend_frames, bookend_settle, seed_val,
                                          enqueue_after, save_dir, export_mp4_path, false, &oj,
                                          &er, bank_latents, match_portrait_tone, pass_latents,
                                          for_entity, adaptive_cut)) {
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

    ForgeFlightGuard sync_flight{st, flight_key};
    st->note_media_activity_and_cancel_ple_promote();
    const std::string resolved_p = st->read_prompt_unlocked(prompt_name, gesture_id);
    return_prompt = st->read_prompt_unlocked(return_prompt);
    guided.negative = st->read_prompt_unlocked(guided.negative);
    if (guided.steps != 0) {  // live, any gesture is better than none; a studio film is right or it is not made
      for (const std::string& text : {resolved_p, return_prompt, guided.negative}) {
        if (text.find(' ') == std::string::npos) continue;
        send_json(fd, 500, "{\"ok\":false,\"error\":\"Could not encode this prompt: " + json::escape(text) + "\"}");
        ::close(fd);
        return;
      }
    }
    st->note_media_activity_and_cancel_ple_promote();
    bool on_screen = false;
    std::function<void()> begun;
    if (stream) {
      begun = [&] {
        on_screen = true;
        const std::string line = "HTTP/1.1 200 OK\r\nContent-Type: application/x-ndjson\r\nCache-Control: no-cache\r\n"
                                 "Connection: close\r\n\r\n{\"ok\":true,\"on_screen\":true,\"id\":\"" + json::escape(cid) + "\"}\n";
        (void)send_all(fd, line.data(), line.size());
      };
    }
    std::string out_j, err;
    bool ok = false;
    {
      std::optional<AwaitedMedia> awaited;
      if (live_take && now) st->put_first(awaited, st->ltx23_id != kInvalidModelId);
      BgMediaGpuGuard lk(st->gpu_lock);
      // With `now` off nobody waits for it: it stands still while an answer is on its way.
      const LiveEngineState::GivesWay scope(now ? 0 : 30000, !scene.empty());
      if (!scene.empty() && scene != st->active_scene) err = LiveEngineState::kSceneOver;
      ok = err.empty() && st->run_forge_gesture_locked(gesture_id, resolved_p, return_prompt, img_path, category,
                                        mood_arg, one_shot, ltx_frames, gesture_frames,
                                        decoupled_return, bookend_home, bookend_frame,
                                        tail_blend_frames, bookend_settle, seed_val, enqueue_after,
                                        save_dir, export_mp4_path, return_b64_mp4, &out_j, &err,
                                        bank_latents, match_portrait_tone, pass_latents,
                                        for_entity, adaptive_cut, live_take, pose_path, pose_frame, home_frame,
                                        /*awaited=*/live_take && now, begun, guided);
    }
    if (on_screen) {
      const std::string line = (ok ? out_j : "{\"ok\":false,\"error\":\"" + json::escape(err) + "\"}") + "\n";
      (void)send_all(fd, line.data(), line.size());
    } else if (!ok) {
      const bool showing = err == LiveEngineState::kSceneShowing;
      send_json(fd, showing ? 409 : 400,
                std::string("{\"ok\":false,") + (showing ? "\"scene_showing\":true," : "") +
                    "\"error\":\"" + json::escape(err) + "\"}");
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
    bool now = false;  // somebody waits to see what it is for
    (void)json::get_bool(body_sv, "now", now);
    std::string key_out, tj, err;
    const LiveEngineState::GivesWay scope(now ? 0 : 12000);
    if (!st->ensure_free_text_ltx_prompt_unlocked(prompt_text, gesture_id, key_out, &tj, &err, now) ||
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
         << picture_seed(body_sv) << ",\"response_format\":\"path\",\"output_path\":\""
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
      int steps = 0;  // 0 films at the painter's best; 4 is ready in about half the time
      GuidedFilm guided;
      guided.read(body_sv);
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
      (void)json::get_int(body_sv, "steps", steps);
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
             << ",\"resolution\":512,\"seed\":" << picture_seed(body_sv)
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
      for (std::string* text : {&prompt_req_for_ltx, &guided.negative}) {
        if (text->empty()) continue;
        std::string enc_key, enc_tj, enc_err;
        if (st->ensure_free_text_ltx_prompt_unlocked(*text, "", enc_key, &enc_tj, &enc_err) &&
            !enc_key.empty()) {
          *text = enc_key;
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
          if (steps > 0) rv << ",\"steps\":" << std::min(steps, 8);
          rv << st->guided_args_locked(guided, ltx_lease.id);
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

  if (req.method == "GET" && req.path == "/v1/live/voice") {
    st->hear_voice(fd);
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
    st->last_live_pull_ms.store(LiveEngineState::steady_now_ms(), std::memory_order_relaxed);
    if (query_param(req.query, "caller") == "1") st->caller_talks_ms.store(LiveEngineState::steady_now_ms(), std::memory_order_relaxed);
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
    bool barge_aborted = false;
    int idle_spare = std::atoi(query_param(req.query, "idle").c_str());
    const int unshown = std::atoi(query_param(req.query, "dropped").c_str());
    const std::string shown_next = query_param(req.query, "pictures");
    const bool upscale = GLITTER_HAS_CUDA && query_param(req.query, "upscale") == "2";
    PriorityGpuLock::NextStep enlarging(st->gpu_lock);
    if (!st->produce_next_sal1_chunk(sal1, clip, mood, &err, max_bg_wait_ms, buffered_frames,
                                     speech_fg_slice_ms, &barge_aborted, &idle_spare, unshown,
                                     shown_next.empty() ? -1 : std::atoi(shown_next.c_str()),
                                     std::atoi(query_param(req.query, "want").c_str()),
                                     upscale ? &enlarging : nullptr,
                                     std::atoi(query_param(req.query, "ask").c_str()))) {
      send_json(fd, 500, "{\"ok\":false,\"error\":\"" + json::escape(err) + "\"}");
    } else {
      const std::uint64_t cur_sg = st->scene_gen.load(std::memory_order_acquire);
      const std::uint64_t cur_be = st->barge_epoch.load(std::memory_order_acquire);
      const int trans_ms =
          barge_aborted ? 0 : st->next_transition_ms.exchange(0, std::memory_order_acq_rel);
      std::vector<std::pair<std::string, std::string>> headers{
                 {"x-sparklive-clip", clip},
                 {"x-sparklive-mood", mood},
                 {"x-sparklive-scene-gen", std::to_string(cur_sg)},
                 {"x-sparklive-barge-epoch", std::to_string(cur_be)},
                 {"x-sparklive-barge-aborted", barge_aborted ? "1" : "0"},
                 {"x-sparklive-chunk-frames", std::to_string(st->video_chunk_frames)},
                 {"x-sparklive-live-world", st->live_world_active ? "1" : "0"},
                 {"x-sparklive-transition-ms", std::to_string(trans_ms)},
                 {"x-sparklive-voice-block", std::to_string(st->voice_block.load())}};
      if (idle_spare > 0) headers.emplace_back("x-sparklive-drop-idle", std::to_string(idle_spare));
#if GLITTER_HAS_CUDA
      // Output only. The motion cache and all model inputs stay native.
      if (!barge_aborted && upscale &&
          send_live_detail(fd, *st, sal1, headers, query_param(req.query, "progressive") == "1", enlarging)) {
        st->sent_scene_gen.store(cur_sg, std::memory_order_release);
        ::close(fd);
        return;
      }
#endif
      enlarging.arrived();
      send_http(fd, 200, "OK", "application/octet-stream", sal1.data(), sal1.size(), headers);
      st->picture_sent();
      st->sent_scene_gen.store(cur_sg, std::memory_order_release);
    }
    ::close(fd);
    return;
  }

  if (req.method == "POST" && req.path == "/v1/live/preset") {
    st->staged_cancel_seq.fetch_add(1, std::memory_order_acq_rel);
    LiveEngineState::SpeakPendingGuard speak_guard(st, true);
    RtGpuGuard lk(st->gpu_lock);
    st->clear_staged_locked(/*send_drama_barge_in=*/false);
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
    st->line_begins_locked();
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
    if (!st->warm_voices(ent, out_j, &err)) {
      send_json(fd, 500, "{\"ok\":false,\"error\":\"" + json::escape(err) + "\"}");
    } else {
      send_json(fd, 200, out_j);
    }
    ::close(fd);
    return;
  }

  if (req.method == "POST" && req.path == "/v1/live/speak") {
    std::string text, ent, mood, gesture, voice_reg, extra_refs;
    bool queue = false, continue_conv = false, reset_conv = false, record_hist = false;
    bool has_record_hist = false;
    double temperature = 0.0, top_p = 0.0, cfg_gamma = 0.0;
    double tower_temp = 0.0, tower_top_p = 0.0;
    int top_k = -1, max_hist_frames = 180;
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
    has_record_hist = json::get_bool(body_sv, "record_history", record_hist);
    (void)json::get_int(body_sv, "max_history_frames", max_hist_frames);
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
    if (cold_speak_onset) st->staged_cancel_seq.fetch_add(1, std::memory_order_acq_rel);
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

    auto segs = st->live_segments(text);
    if (segs.empty()) segs.push_back(text);

    const bool currently_speaking =
        st->drama_speaking || !st->pending_pcm_44k.empty() || !st->pending_texts.empty();
    if (queue && same_entity && currently_speaking) {
      for (std::size_t si = 0; si < segs.size(); ++si) {
        const bool seg_reset = (si == 0) && reset_conv;
        const bool seg_cont = seg_reset ? false : ((si > 0) || continue_conv);
        const bool seg_rec = has_record_hist ? record_hist : (seg_cont || !seg_reset);
        st->pending_texts.push_back(LiveEngineState::QueuedSpeechSeg{
            std::move(segs[si]), voice_reg, temperature, top_p, cfg_gamma, top_k, tower_temp,
            tower_top_p, seg_cont, seg_rec, seg_reset, max_hist_frames, extra_refs});
      }
      st->pending_texts_atomic.store(st->pending_texts.size(), std::memory_order_release);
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

    st->clear_staged_locked(/*send_drama_barge_in=*/true);
    st->barge_epoch.fetch_add(1, std::memory_order_release);
    st->speech_chunk0_done.store(false, std::memory_order_release);
    st->gpu_lock.wake_waiters();
    st->pending_texts.clear();
    st->pending_pcm_44k.clear();
    st->live_segment_continued_ = false;
    bool short_onset = true;
    (void)json::get_bool(body_sv, "short_onset", short_onset);
    st->begin_onset_locked(short_onset);
    st->line_begins_locked();
    for (std::size_t si = 0; si < segs.size(); ++si) {
      const bool seg_reset = (si == 0) && (reset_conv || !continue_conv);
      const bool seg_cont = seg_reset ? false : ((si > 0) || continue_conv);
      const bool seg_rec = has_record_hist ? record_hist : (seg_cont || (segs.size() > 1));
      st->pending_texts.push_back(LiveEngineState::QueuedSpeechSeg{
          std::move(segs[si]), voice_reg, temperature, top_p, cfg_gamma, top_k, tower_temp,
          tower_top_p, seg_cont, seg_rec, seg_reset, max_hist_frames, extra_refs});
    }

    std::string out_j, err;
    int seed = 0;
    (void)json::get_int(body_sv, "seed", seed);
    if (!st->start_next_segment_locked(&out_j, &err, seed)) {
      send_json(fd, 500, "{\"ok\":false,\"error\":\"" + json::escape(err) + "\"}");
      ::close(fd);
      return;
    }
    // Mark speech_active_atomic immediately so SparkScore / warm / embeddings NEVER sneak
    // into the window between /v1/live/speak returning and Chunk 0 finishing Drama 3!
    st->speech_active_atomic.store(true, std::memory_order_release);
    double p_ms = 0.0;
    bool prefix_hit = false;
    int hist_turns = 0;
    std::string used_voice_key;
    (void)json::get_number(out_j, "prefill_ms", p_ms);
    (void)json::get_bool(out_j, "prefix_cache_hit", prefix_hit);
    (void)json::get_int(out_j, "history_turns", hist_turns);
    (void)json::get_string(out_j, "voice_key", used_voice_key);
    st->refresh_telemetry_locked();
    std::ostringstream resp;
    resp << "{\"ok\":true,\"entity\":\"" << json::escape(st->entity)
         << "\",\"voice_register\":\"" << json::escape(voice_reg)
         << "\",\"voice_key\":\"" << json::escape(used_voice_key)
         << "\",\"history_turns\":" << hist_turns
         << ",\"prefix_cache_hit\":" << (prefix_hit ? "true" : "false")
         << ",\"tts_ms\":" << p_ms << ",\"prefill_ms\":" << p_ms
         << ",\"chunks_queued\":" << (1 + st->pending_texts.size())
         << ",\"director\":" << st->direction_json_locked() << "}";
    send_json(fd, 200, resp.str());
    ::close(fd);
    return;
  }

  if (req.method == "POST" && req.path == "/v1/live/stage_speak") {
    st->last_live_input_ms.store(LiveEngineState::steady_now_ms(), std::memory_order_relaxed);
    std::string text, ent, mood, gesture, voice_reg, extra_refs, stage_id;
    bool continue_conv = false, reset_conv = false, record_hist = false;
    bool has_record_hist = false;
    double temperature = 0.0, top_p = 0.0, cfg_gamma = 0.0;
    double tower_temp = 0.0, tower_top_p = 0.0;
    int top_k = -1, max_hist_frames = 180;
    int target_ms = 960;
    (void)json::get_string(body_sv, "stage_id", stage_id);
    (void)json::get_string(body_sv, "entity", ent);
    (void)json::get_string(body_sv, "mood", mood);
    (void)json::get_string(body_sv, "gesture", gesture);
    if (!json::get_string(body_sv, "voice_register", voice_reg)) {
      (void)json::get_string(body_sv, "register", voice_reg);
    }
    (void)json::get_string(body_sv, "extra_refs", extra_refs);
    (void)json::get_string(body_sv, "text", text);
    (void)json::get_bool(body_sv, "continue_conversation", continue_conv);
    (void)json::get_bool(body_sv, "reset_conversation", reset_conv);
    has_record_hist = json::get_bool(body_sv, "record_history", record_hist);
    (void)json::get_int(body_sv, "max_history_frames", max_hist_frames);
    (void)json::get_number(body_sv, "temperature", temperature);
    (void)json::get_number(body_sv, "top_p", top_p);
    (void)json::get_int(body_sv, "top_k", top_k);
    if (!json::get_number(body_sv, "tower_temperature", tower_temp)) {
      (void)json::get_number(body_sv, "tower_temp", tower_temp);
    }
    (void)json::get_number(body_sv, "tower_top_p", tower_top_p);
    (void)json::get_number(body_sv, "cfg_gamma", cfg_gamma);
    (void)json::get_int(body_sv, "target_ms", target_ms);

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
    // One that is just being asked for may be taken back already.
    st->wait_for_pending_speak_ms();
    if (st->speech_active_atomic.load(std::memory_order_acquire)) {
      send_json(fd, 200, "{\"ok\":true,\"staged\":false,\"reason\":\"already_speaking\"}");
      ::close(fd);
      return;
    }

    const auto t_stage0 = std::chrono::steady_clock::now();
    struct InTheMaking {
      LiveEngineState& st;
      explicit InTheMaking(LiveEngineState& s) : st(s) { st.lines_in_the_making.fetch_add(1, std::memory_order_acq_rel); }
      ~InTheMaking() {
        st.lines_in_the_making.fetch_sub(1, std::memory_order_acq_rel);
        st.gpu_lock.wake_waiters();
      }
    } in_the_making(*st);
    st->staged_answers.store(st->replies_asked.load(std::memory_order_acquire), std::memory_order_release);
    const std::uint64_t my_cancel_base =
        st->staged_cancel_seq.fetch_add(1, std::memory_order_acq_rel) + 1;
    const std::uint64_t my_seq = st->staged_seq.fetch_add(1, std::memory_order_acq_rel) + 1;
    if (stage_id.empty()) stage_id = "stg_" + std::to_string(my_seq);

    double prefill_ms = 0.0;
    bool prefix_hit = false;
    std::string used_voice_key;
    std::size_t target_samples = st->chunk_pcm44_samples;
    if (target_ms > 0) {
      const int clamped_ms = std::clamp(target_ms, 200, 1200);
      target_samples = std::max(
          st->chunk_pcm44_samples,
          static_cast<std::size_t>((static_cast<std::uint64_t>(clamped_ms) * kPcm44Rate) / 1000u));
    }

    // Slice 0: Drama 3 prefill only (keeps `staged_paused_ = true`, NEVER touches live queues or FlashHead).
    std::string fail_reason;
    std::string prefill_err;
    PriorityGpuLock::NextStep decoding(st->gpu_lock);
    {
      RtGpuGuard lk(st->gpu_lock);
      if (st->staged_cancel_seq.load(std::memory_order_acquire) != my_cancel_base ||
          st->is_stage_id_cancelled_locked(stage_id)) {
        fail_reason = "cancelled";
      } else if (st->speech_active_atomic.load(std::memory_order_acquire) ||
                 st->drama_speaking || !st->pending_pcm_44k.empty() ||
                 !st->pending_texts.empty() ||
                 st->speak_pending.load(std::memory_order_acquire) > 0) {
        fail_reason = "already_speaking";
      } else {
        if (ent.empty()) ent = st->entity;
        if (!ent.empty() && ent != st->entity) {
          fail_reason = "entity_mismatch";
        } else {
          if (st->staged_speech.active) {
            st->staged_speech = LiveEngineState::StagedSpeechState{};
            (void)st->host->command(st->drama_id, "barge_in", "{\"keep_history\":true}");
          }
          auto segs = st->live_segments(text);
          if (segs.empty()) segs.push_back(text);
          const std::string seg0_clean = strip_visual_cues_for_tts(segs[0]);
          if (seg0_clean.empty()) {
            fail_reason = "empty_tts_text";
          } else {
            const auto preset = LiveEngineState::preset_for_voice_register(voice_reg);
            const double eff_temp = (temperature > 0.05) ? temperature : preset.temperature;
            const double eff_top_p = (top_p > 0.05) ? top_p : preset.top_p;
            const double eff_cfg = (cfg_gamma >= 1.0) ? cfg_gamma : preset.cfg_gamma;
            const int eff_top_k = (top_k >= 0) ? top_k : preset.top_k;
            const double eff_tw_temp =
                (tower_temp > 0.05) ? tower_temp : preset.tower_temperature;
            const double eff_tw_top_p =
                (tower_top_p > 0.05) ? tower_top_p : preset.tower_top_p;
            const bool seg0_reset = reset_conv || !continue_conv;
            const bool seg0_cont = seg0_reset ? false : continue_conv;
            const bool seg0_record = has_record_hist ? record_hist : (seg0_cont || (segs.size() > 1));
            std::ostringstream args;
            args << "{\"text\":\"" << json::escape(seg0_clean) << "\",\"entity\":\""
                 << json::escape(ent) << "\"";
            if (!voice_reg.empty()) {
              args << ",\"voice_register\":\"" << json::escape(voice_reg) << "\"";
            }
            if (!extra_refs.empty()) {
              args << ",\"extra_refs\":\"" << json::escape(extra_refs) << "\"";
            }
            args << ",\"max_frames\":" << kMaxSpeechFrames << ",\"temperature\":" << eff_temp
                 << ",\"top_p\":" << eff_top_p << ",\"top_k\":" << eff_top_k
                 << ",\"tower_temperature\":" << eff_tw_temp << ",\"tower_top_p\":" << eff_tw_top_p
                 << ",\"cfg_gamma\":" << eff_cfg << ",\"stop_on_eos\":true,\"staged\":true"
                 << ",\"continue_conversation\":" << (seg0_cont ? "true" : "false")
                 << ",\"record_history\":" << (seg0_record ? "true" : "false");
            int seed = 0;
            if (json::get_int(body_sv, "seed", seed) && seed > 0) args << ",\"seed\":" << seed;
            if (max_hist_frames > 0) args << ",\"max_history_frames\":" << max_hist_frames;
            if (seg0_reset) args << ",\"reset_conversation\":true";
            args << "}";

            std::string out_j;
            if (!st->host->command(st->drama_id, "speak", args.str(), &out_j, nullptr,
                                   &prefill_err)) {
              fail_reason = "prefill_error";
            } else {
              (void)json::get_number(out_j, "prefill_ms", prefill_ms);
              (void)json::get_bool(out_j, "prefix_cache_hit", prefix_hit);
              (void)json::get_string(out_j, "voice_key", used_voice_key);
              st->staged_speech = LiveEngineState::StagedSpeechState{};
              st->staged_speech.active = true;
              st->staged_speech.seq = my_seq;
              st->staged_speech.stage_id = stage_id;
              st->staged_speech.entity = ent;
              st->staged_speech.raw_text = text;
              st->staged_speech.tts_text = seg0_clean;
              st->staged_speech.voice_register = voice_reg;
              st->staged_speech.mood = mood;
              st->staged_speech.gesture = gesture;
              st->staged_speech.drama_active = true;
              (void)json::get_bool(body_sv, "short_onset", st->staged_speech.short_onset);
              st->staged_speech.record_history = seg0_record;
              st->staged_speech.prefill_ms = prefill_ms;
              st->staged_speech.prefix_cache_hit = prefix_hit;
              st->staged_speech.voice_key = used_voice_key;
              const auto part = [&](std::string words) {
                return LiveEngineState::QueuedSpeechSeg{
                    std::move(words), voice_reg, temperature, top_p, cfg_gamma, top_k,
                    tower_temp, tower_top_p, /*continue_conversation=*/true,
                    /*record_history=*/true, /*reset_conversation=*/false, max_hist_frames,
                    extra_refs};
              };
              st->staged_speech.saying = part(seg0_clean);
              for (std::size_t si = 1; si < segs.size(); ++si) {
                st->staged_speech.remaining_texts.push_back(part(std::move(segs[si])));
              }
              decoding.follows();
            }
          }
        }
      }
    }

    if (!fail_reason.empty()) {
      if (fail_reason == "prefill_error") {
        send_json(fd, 500, "{\"ok\":false,\"error\":\"" + json::escape(prefill_err) + "\"}");
      } else {
        send_json(fd, 200,
                  "{\"ok\":true,\"staged\":false,\"reason\":\"" + json::escape(fail_reason) +
                      "\"}");
      }
      ::close(fd);
      return;
    }

    // Opt-in two-phase response. The header acknowledges that the exact
    // stage exists and can be promoted. The close-delimited JSON body still
    // reports how far decoding got. Never hold the GPU lock during a write.
    bool notify_prefill = false;
    (void)json::get_bool(body_sv, "notify_prefill", notify_prefill);
    if (notify_prefill) {
      constexpr std::string_view hdr =
          "HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nConnection: close\r\n"
          "Access-Control-Allow-Origin: *\r\nX-SparkLive-Stage: ready\r\n\r\n";
      if (!send_all(fd, hdr.data(), hdr.size())) {
        RtGpuGuard lk(st->gpu_lock);
        if (st->staged_speech.seq == my_seq) st->clear_staged_locked();
        ::close(fd);
        return;
      }
    }

    // Slices 1..N: advance Drama 3 1 frame (~17.1 ms) at a time while holding `RtGpuGuard`,
    // yielding immediately via `yield_briefly()` whenever any Hard-RT op (ATD `/v1/turn/step`,
    // idle `next_chunk`, `commit_staged`, `cancel_staged`, `barge_in`) arrives. Holding RT across
    // non-contended frames prevents trailing Q4 Segment-2 decode tokens from stealing GPU slices
    // away from Segment-0 Chunk-0 staging during the ~500-700 ms `eager_end -> turn_end` window!
    std::size_t staged_samples = 0;
    bool drama_still_active = true;
    bool stage_still_valid = true;
    constexpr int kMaxStagedFrames = 48;
    {
      RtGpuGuard lk(st->gpu_lock);
      decoding.arrived();
      for (int fr = 0; fr < kMaxStagedFrames; ++fr) {
        if (st->staged_cancel_seq.load(std::memory_order_acquire) != my_cancel_base ||
            !st->staged_speech.active || st->staged_speech.seq != my_seq) {
          stage_still_valid = false;
          break;
        }
        if (st->speech_active_atomic.load(std::memory_order_acquire) || st->drama_speaking ||
            st->speak_pending.load(std::memory_order_acquire) > 0) {
          stage_still_valid = false;
          break;
        }
        if (is_client_disconnected(fd)) break;

        if (st->gpu_lock.has_rt_waiter()) {
          lk.yield_briefly();
          continue;
        }
        // The caller said more. Another reply comes first, until that turns out to begin the same.
        if (st->replies_asked.load(std::memory_order_acquire) != st->staged_answers.load(std::memory_order_acquire) &&
            st->gpu_lock.has_fg_llm_active_or_waiting()) {
          lk.yield_to_fg_llm(100, st->staged_cancel_seq, my_cancel_base);
          continue;
        }

        std::string step_j, step_err;
        if (!st->host->command(st->drama_id, "step_frames", "{\"max_frames\":1}", &step_j, nullptr,
                               &step_err)) {
          break;
        }
        bool act = false;
        (void)json::get_bool(step_j, "active", act);
        st->staged_speech.drama_active = act;
        int unread_i = 0;
        (void)json::get_int(step_j, "unread_pcm_samples", unread_i);
        if (unread_i > 0 || !act) {
          std::string dj;
          std::vector<std::byte> pcm_b;
          if (st->host->command(st->drama_id, "drain_pcm", "{}", &dj, &pcm_b) && !pcm_b.empty()) {
            const std::size_t n = pcm_b.size() / sizeof(float);
            const auto* fp = reinterpret_cast<const float*>(pcm_b.data());
            st->staged_speech.pcm_44k.insert(st->staged_speech.pcm_44k.end(), fp, fp + n);
          }
          bool d_act = false;
          if (json::get_bool(dj, "active", d_act)) st->staged_speech.drama_active = d_act;
        }
        staged_samples = st->staged_speech.pcm_44k.size();
        drama_still_active = st->staged_speech.drama_active;
        if (!drama_still_active || staged_samples >= target_samples) {
          break;
        }
        if (st->gpu_lock.has_rt_waiter()) {
          lk.yield_briefly();
        }
      }
    }

    const double elapsed_ms = std::chrono::duration<double, std::milli>(
                                  std::chrono::steady_clock::now() - t_stage0)
                                  .count();
    const double staged_pcm_ms =
        (static_cast<double>(staged_samples) * 1000.0) / static_cast<double>(kPcm44Rate);
    std::ostringstream resp;
    resp << "{\"ok\":true,\"staged\":" << (stage_still_valid ? "true" : "false")
         << ",\"stage_id\":\"" << json::escape(stage_id)
         << "\",\"staged_samples\":" << staged_samples
         << ",\"staged_pcm_ms\":" << staged_pcm_ms
         << ",\"drama_active\":" << (drama_still_active ? "true" : "false")
         << ",\"prefill_ms\":" << prefill_ms
         << ",\"prefix_cache_hit\":" << (prefix_hit ? "true" : "false")
         << ",\"voice_key\":\"" << json::escape(used_voice_key)
         << "\",\"elapsed_ms\":" << elapsed_ms << "}";
    if (notify_prefill) {
      const auto body = resp.str();
      (void)send_all(fd, body.data(), body.size());
    } else {
      send_json(fd, 200, resp.str());
    }
    ::close(fd);
    return;
  }

  if (req.method == "POST" && req.path == "/v1/live/commit_staged") {
    std::string req_stage_id, req_text, req_mood, req_gesture;
    (void)json::get_string(body_sv, "stage_id", req_stage_id);
    (void)json::get_string(body_sv, "text", req_text);
    (void)json::get_string(body_sv, "mood", req_mood);
    (void)json::get_string(body_sv, "gesture", req_gesture);

    if (st->drama_id == kInvalidModelId) {
      send_json(fd, 200, "{\"ok\":true,\"committed\":false,\"reason\":\"no_drama\"}");
      ::close(fd);
      return;
    }

    // Stop any in-flight `stage_speak` loop immediately so it yields `gpu_lock` after <= 1 slice.
    st->staged_cancel_seq.fetch_add(1, std::memory_order_acq_rel);
    PriorityGpuLock::NextStep first_block(st->gpu_lock);
    LiveEngineState::SpeakPendingGuard speak_guard(st, true);
    RtGpuGuard lk(st->gpu_lock);

    const bool currently_speaking =
        st->drama_speaking || !st->pending_pcm_44k.empty() || !st->pending_texts.empty();
    if (!st->staged_speech.active || currently_speaking) {
      send_json(fd, 200,
                std::string("{\"ok\":true,\"committed\":false,\"reason\":\"") +
                    (currently_speaking ? "already_speaking" : "not_staged") + "\"}");
      ::close(fd);
      return;
    }
    if (!req_stage_id.empty() && st->staged_speech.stage_id != req_stage_id) {
      send_json(fd, 200, "{\"ok\":true,\"committed\":false,\"reason\":\"stage_id_mismatch\"}");
      ::close(fd);
      return;
    }
    if (!req_text.empty() && st->staged_speech.raw_text != req_text) {
      send_json(fd, 200, "{\"ok\":true,\"committed\":false,\"reason\":\"text_mismatch\"}");
      ::close(fd);
      return;
    }

    // Promote staged Drama 3 state + already-decoded PCM atomically into live queues (< 1 ms!).
    LiveEngineState::StagedSpeechState staged = std::move(st->staged_speech);
    st->staged_speech = LiveEngineState::StagedSpeechState{};

    const std::string eff_mood = !req_mood.empty() ? req_mood : staged.mood;
    const std::string eff_gesture = !req_gesture.empty() ? req_gesture : staged.gesture;
    if ((!eff_mood.empty() || !eff_gesture.empty()) && st->fh_id != kInvalidModelId) {
      std::ostringstream da;
      da << "{\"from_speak\":true";
      if (!eff_mood.empty()) da << ",\"mood\":\"" << json::escape(eff_mood) << "\"";
      if (!eff_gesture.empty()) da << ",\"gesture\":\"" << json::escape(eff_gesture) << "\"";
      da << "}";
      std::string fh_resp;
      if (st->host->command(st->fh_id, "direct", da.str(), &fh_resp)) {
        std::string canon;
        if (json::get_string(fh_resp, "mood", canon) && !canon.empty()) st->mood = canon;
      }
    }
    st->apply_markup_locked(staged.raw_text, eff_gesture.empty());

    std::string rj;
    bool drama_still_active = staged.drama_active;
    // Tell Drama 3 how much staged PCM is already queued (capped at 700 ms) so the scheduler
    // doesn't prematurely synthesize Chunk-1 audio frames BEFORE FlashHead finishes Chunk-0 video!
    const double pre_buf_ms = std::min(
        700.0, (static_cast<double>(staged.pcm_44k.size()) * 1000.0) / static_cast<double>(kPcm44Rate));
    if (st->host->command(st->drama_id, "resume_staged",
                          "{\"buffered_audio_ms\":" + std::to_string(pre_buf_ms) + "}", &rj)) {
      (void)json::get_bool(rj, "active", drama_still_active);
    }
    // Drain any unread PCM produced just before commit so zero samples are lost.
    {
      std::string dj;
      std::vector<std::byte> pcm_b;
      if (st->host->command(st->drama_id, "drain_pcm", "{}", &dj, &pcm_b) && !pcm_b.empty()) {
        const std::size_t n = pcm_b.size() / sizeof(float);
        const auto* fp = reinterpret_cast<const float*>(pcm_b.data());
        staged.pcm_44k.insert(staged.pcm_44k.end(), fp, fp + n);
      }
      bool d_act = false;
      if (json::get_bool(dj, "active", d_act)) drama_still_active = d_act;
    }

    st->barge_epoch.fetch_add(1, std::memory_order_release);
    st->speech_chunk0_done.store(false, std::memory_order_release);
    st->gpu_lock.wake_waiters();
    st->pending_texts.clear();
    st->pending_pcm_44k.clear();
    st->begin_onset_locked(staged.short_onset);
    int hold_ms = 0;
    (void)json::get_int(body_sv, "hold_ms", hold_ms);
    st->line_begins_locked(std::clamp(hold_ms, 0, 5000));
    if (!staged.pcm_44k.empty()) {
      st->pending_pcm_44k.insert(st->pending_pcm_44k.end(), staged.pcm_44k.begin(),
                                 staged.pcm_44k.end());
    }
    for (auto& seg : staged.remaining_texts) {
      st->pending_texts.push_back(std::move(seg));
    }
    st->pending_texts_atomic.store(st->pending_texts.size(), std::memory_order_release);
    st->drama_speaking = drama_still_active;
    st->saying = std::move(staged.saying);
    st->decoder_silence = {};
    (void)st->decoder_silence.append(staged.pcm_44k.data(), staged.pcm_44k.size());
    if (!drama_still_active) st->say_the_rest_locked(true);
    st->live_segment_continued_ = staged.record_history;
    st->settle_chunks_left = 1;
    st->speech_was_active = true;
    st->speech_active_atomic.store(true, std::memory_order_release);
    st->refresh_telemetry_locked();

    const std::size_t staged_samples = staged.pcm_44k.size();
    const double staged_pcm_ms =
        (static_cast<double>(staged_samples) * 1000.0) / static_cast<double>(kPcm44Rate);
    int staged_frames = 0;
    (void)json::get_int(rj, "frames", staged_frames);
    std::ostringstream resp;
    resp << "{\"ok\":true,\"committed\":true,\"stage_id\":\"" << json::escape(staged.stage_id)
         << "\",\"entity\":\"" << json::escape(st->entity)
         << "\",\"voice_register\":\"" << json::escape(staged.voice_register)
         << "\",\"voice_key\":\"" << json::escape(staged.voice_key)
         << "\",\"prefix_cache_hit\":" << (staged.prefix_cache_hit ? "true" : "false")
         << ",\"staged_frames\":" << staged_frames
         << ",\"prefill_ms\":" << staged.prefill_ms
         << ",\"staged_samples\":" << staged_samples
         << ",\"staged_pcm_ms\":" << staged_pcm_ms
         << ",\"drama_active\":" << (drama_still_active ? "true" : "false")
         << ",\"chunks_queued\":" << (1 + st->pending_texts.size())
         << ",\"director\":" << st->direction_json_locked() << "}";
    send_json(fd, 200, resp.str());
    ::close(fd);
    // Her pictures are asked for any moment. Until then her voice goes on.
    while (st->drama_speaking && st->pending_pcm_44k.size() < st->speech_onset.target() && !st->gpu_lock.has_rt_waiter()) {
      st->step_scheduler_once_locked(true, st->speech_onset.target());
    }
    first_block.follows();
    return;
  }

  if (req.method == "POST" && req.path == "/v1/live/keep_staged") {
    st->staged_answers.store(st->replies_asked.load(std::memory_order_acquire), std::memory_order_release);
    send_json(fd, 200, "{\"ok\":true}");
    ::close(fd);
    return;
  }

  if (req.method == "POST" && req.path == "/v1/live/cancel_staged") {
    std::string req_stage_id;
    (void)json::get_string(body_sv, "stage_id", req_stage_id);
    st->staged_cancel_seq.fetch_add(1, std::memory_order_acq_rel);
    RtGpuGuard lk(st->gpu_lock);
    if (!req_stage_id.empty()) {
      st->remember_cancelled_stage_id_locked(req_stage_id);
    }
    bool cancelled = false;
    if (st->staged_speech.active &&
        (req_stage_id.empty() || st->staged_speech.stage_id == req_stage_id)) {
      st->staged_speech = LiveEngineState::StagedSpeechState{};
      if (st->drama_id != kInvalidModelId && !st->drama_speaking &&
          !st->speech_active_atomic.load(std::memory_order_acquire)) {
        (void)st->host->command(st->drama_id, "barge_in", "{\"keep_history\":true}");
      }
      st->refresh_telemetry_locked();
      cancelled = true;
    }
    send_json(fd, 200,
              std::string("{\"ok\":true,\"cancelled\":") + (cancelled ? "true}" : "false}"));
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
      st->clear_staged_locked(/*send_drama_barge_in=*/false);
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
      body_sv.find("\"questions\"") != std::string_view::npos) {
    std::string req_model;
    (void)json::get_string(body_sv, "model", req_model);
    const ModelId sys1_slot = st->effective_systemone_slot(req_model);
    if (sys1_slot != kInvalidModelId) {
      // Ordinary background scores still yield immediately to chat. A single bounded
      // text decision may instead be part of the current foreground interaction.
      std::string priority;
      (void)json::get_string(body_sv, "priority", priority);
      // The caller made a sound while the avatar speaks, and what it means decides whether that stops. The
      // lane is made for a mind that works beside the voice, which has pictures and sound in hand meanwhile.
      // While the reply is still being written the lane is taken, and the reply answers between two words.
      const bool over_speech = priority == "over_speech";
      if (over_speech || priority == "interactive") {
        // Qwen banks share scratch. Queue on the existing yieldable FG lane, never
        // re-enter an active decode via the hard-RT lock. Only one outstanding job.
        auto stopping = +[](void*) noexcept { return g_stop_server.load(std::memory_order_acquire); };
        auto busy = over_speech ? stopping : +[](void* u) noexcept {
          auto* s = static_cast<LiveEngineState*>(u);
          return g_stop_server.load(std::memory_order_acquire) ||
                 s->speech_active_atomic.load(std::memory_order_acquire) ||
                 s->urgent_live_work.load(std::memory_order_acquire) ||
                 s->speak_pending.load(std::memory_order_acquire) > 0;
        };
        bool direct = false;
        (void)json::get_bool(body_sv, "direct", direct);
        if (sys1_slot != st->llm_id || st->llm_arch != "sparkqwen" ||
            body_sv.size() > 2048 || direct) {
          send_json(fd, 400, R"({"ok":false,"error":"invalid_interactive_score"})");
          ::close(fd);
          return;
        }
        const std::chrono::milliseconds patience(over_speech ? 120 : 45);
        std::string out, err;
        bool ok = false;
        std::unique_lock score(st->interactive_score_mu, std::defer_lock);
        if (!busy(st) && (over_speech ? score.try_lock_for(patience) : score.try_lock())) {
          std::optional<PriorityGpuLock::UrgentScore> urgent;
          if (over_speech) {
            urgent.emplace(st->gpu_lock);
            ok = st->host->command(sys1_slot, "systemone_aside", body_sv, &out, nullptr, &err);
            if (err == "unheard") err.clear();
          }
          if (!ok && err.empty() && st->gpu_lock.try_lock_fg_llm_until(std::chrono::steady_clock::now() + patience, over_speech)) {
            struct Release {
              PriorityGpuLock& lock;
              ~Release() { lock.unlock_fg_llm(); }
            } release{st->gpu_lock};
            if (over_speech || (!busy(st) && !st->drama_speaking && !st->staged_speech.active &&
                                st->pending_pcm_44k.empty() && st->pending_texts.empty())) {
              CancelScope scope(busy, st);
              ok = st->host->command(sys1_slot, "systemone_interactive", body_sv, &out, nullptr, &err);
            }
          }
        }
        if (ok) send_json(fd, 200, out);
        else if (err.empty() || err == "cancelled")
          send_json(fd, 503, R"({"ok":false,"error":"interactive_busy"})");
        else send_json(fd, 400, "{\"ok\":false,\"error\":\"" + json::escape(err) + "\"}");
        ::close(fd);
        return;
      }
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
               !st->staged_speech.active && st->pending_pcm_44k.empty() &&
               st->pending_texts.empty();
      };
      auto sys1_cancelled = +[](void* u) noexcept -> bool {
        auto* s = static_cast<LiveEngineState*>(u);
        return g_stop_server.load(std::memory_order_acquire) ||
               s->speech_active_atomic.load(std::memory_order_acquire) ||
               s->speak_pending.load(std::memory_order_acquire) > 0 ||
               s->gpu_lock.has_fg_llm_active_or_waiting();
      };
      if (is_opportunistic) {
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
          CancelScope cscope(sys1_cancelled, st);
          ok = st->host->command(sys1_slot, "systemone", body_sv, &out_j, nullptr, &err);
          if (!ok && err == "cancelled") fg_busy = true;
        }
      } else if (is_pause_priority) {
        RtGpuGuard lk(st->gpu_lock);
        if (!can_run_scorer()) {
          fg_busy = true;
        } else {
          CancelScope cscope(sys1_cancelled, st);
          ok = st->host->command(sys1_slot, "systemone", body_sv, &out_j, nullptr, &err);
          if (!ok && err == "cancelled") fg_busy = true;
        }
      } else {
        BgGpuGuard lk(st->gpu_lock);
        if (!can_run_scorer()) {
          fg_busy = true;
        } else {
          CancelScope cscope(sys1_cancelled, st);
          ok = st->host->command(sys1_slot, "systemone", body_sv, &out_j, nullptr, &err);
          if (!ok && err == "cancelled") fg_busy = true;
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
    st->staged_cancel_seq.fetch_add(1, std::memory_order_acq_rel);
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
    st->clear_staged_locked(/*send_drama_barge_in=*/false);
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
    // Signal abort BEFORE acquiring `gpu_lock` so any in-flight Drama 3 or FlashHead talking chunk
    // cancels within <= 1 step (~18-28 ms) instead of finishing and leaking stale talking frames!
    st->staged_cancel_seq.fetch_add(1, std::memory_order_acq_rel);
    st->barge_interrupt_seq.fetch_add(1, std::memory_order_acq_rel);
    st->notify_urgent_live_work();
    RtGpuGuard lk(st->gpu_lock);
    st->clear_staged_locked(/*send_drama_barge_in=*/false);
    bool standby = false;
    (void)json::get_bool(body_sv, "standby", standby);
    bool keep_history = !standby;
    (void)json::get_bool(body_sv, "keep_history", keep_history);
    if (standby) keep_history = false;
    st->barge_epoch.fetch_add(1, std::memory_order_release);
    st->speech_chunk0_done.store(false, std::memory_order_release);
    st->gpu_lock.wake_waiters();
    const bool was_speaking = st->speech_was_active || st->drama_speaking ||
                              !st->pending_pcm_44k.empty() || !st->pending_texts.empty();
    st->pending_texts.clear();
    st->pending_texts_atomic.store(0, std::memory_order_release);
    st->pending_pcm_44k.clear();
    std::fill(st->rolling_w2v_16k.begin(), st->rolling_w2v_16k.end(), 0.0f);
    st->drama_speaking = false;
    if (!keep_history) st->live_segment_continued_ = false;
    // Immediately exit speaking state (do NOT keep `speech_active_atomic = true` for the return
    // home), so `stage_speak` is unblocked for the user's interrupting turn.
    // The last block home counts as made from when it is asked for. One still being made is lost here.
    const bool coming_home = st->way_left > st->settle_chunks_left;
    const bool rendered = std::exchange(st->speech_was_active, false) || coming_home;
    st->speech_active_atomic.store(false, std::memory_order_release);
    st->settle_chunks_left = 0;
    if (st->speak_pending.load(std::memory_order_acquire) == 0) {
      st->urgent_live_work.store(false, std::memory_order_release);
    }
    if (st->drama_id != kInvalidModelId) {
      (void)st->host->command(st->drama_id, "barge_in",
                              keep_history ? "{\"keep_history\":true}" : "{}");
    }
    const std::string fh_args =
        (was_speaking && !standby) ? "{\"attentive\":true}" : (standby ? "{\"standby\":true}" : "{}");
    // The studio carries on from what was shown. Without a started line, nothing changes.
    bool returns = false;
    if (st->flashhead_id != kInvalidModelId) {
      std::string reply;
      (void)st->host->command(st->flashhead_id, "barge_in", fh_args, &reply);
      st->line_withdrawn = true;
      (void)json::get_bool(reply, "returns", returns);
      returns = returns && st->fh_id == st->flashhead_id && !st->live_world_active;
    }
    // In a place, only the voice stops: its pictures go on where they are.
    if (returns && rendered) st->end_line_locked();
    else {
      st->line_unmade = false;
      if (!returns && !st->live_world_active) st->discard_unsent_idle_slices();
    }
    if (st->ltx23_id != kInvalidModelId) {
      (void)st->host->command(st->ltx23_id, "barge_in", fh_args);
    }
    if (st->fh_id != kInvalidModelId && st->fh_id != st->flashhead_id && st->fh_id != st->ltx23_id) {
      (void)st->host->command(st->fh_id, "barge_in", fh_args);
    }
    if (was_speaking && !standby && !returns && !st->live_world_active) {
      st->next_transition_ms.store(160, std::memory_order_release);
    }
    st->refresh_telemetry_locked();
    send_json(fd, 200,
              std::string("{\"ok\":true,\"keep_history\":") + (keep_history ? "true" : "false") +
                  ",\"attentive\":" + ((was_speaking && !standby) ? "true" : "false") + "}");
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
    LiveEngineState::VoiceGuard lk(*st);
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
    st->last_live_input_ms.store(LiveEngineState::steady_now_ms(), std::memory_order_relaxed);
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
    if (!st->transcribe_audio_bytes(audio_ptr, audio_len, out_j, &err, url_decoded(query_param(req.query, "words")))) {
      send_json(fd, 400, "{\"ok\":false,\"error\":\"" + json::escape(err) + "\"}");
    } else {
      send_json(fd, 200, out_j);
    }
    ::close(fd);
    return;
  }

  if (req.method == "GET" && req.path == "/v1/turn/status") {
    if (st->atd_id == kInvalidModelId) {
      send_json(fd, 503, "{\"ok\":false,\"error\":\"ATD Turn Detector Sparkle not loaded\"}");
      ::close(fd);
      return;
    }
    std::string out_j, err;
    if (!st->host->command(st->atd_id, "status", "{}", &out_j, nullptr, &err)) {
      send_json(fd, 500, "{\"ok\":false,\"error\":\"" + json::escape(err) + "\"}");
    } else {
      send_json(fd, 200, out_j);
    }
    ::close(fd);
    return;
  }

  if (req.method == "POST" && req.path == "/v1/turn/reset") {
    if (st->atd_id == kInvalidModelId) {
      send_json(fd, 503, "{\"ok\":false,\"error\":\"ATD Turn Detector Sparkle not loaded\"}");
      ::close(fd);
      return;
    }
    std::string prefix;
    const bool ctx_only = json::get_string(body_sv, "prefix", prefix) && !prefix.empty();
    std::string out_j, err;
    RtGpuGuard lk(st->gpu_lock);
    const bool ok = st->host->command(st->atd_id, ctx_only ? "reset_context" : "reset",
                                      body_sv.empty() ? "{}" : body_sv, &out_j, nullptr, &err);
    if (!ok) {
      send_json(fd, 400, "{\"ok\":false,\"error\":\"" + json::escape(err) + "\"}");
    } else {
      send_json(fd, 200, out_j);
    }
    ::close(fd);
    return;
  }

  if (req.method == "POST" && req.path == "/v1/turn/step") {
    if (st->atd_id == kInvalidModelId) {
      send_json(fd, 503, "{\"ok\":false,\"error\":\"ATD Turn Detector Sparkle not loaded\"}");
      ::close(fd);
      return;
    }
    const std::string ctype_lo = to_lower_str(req.content_type);
    std::string out_j, err;
    if (ctype_lo.find("application/json") != std::string::npos) {
      RtGpuGuard lk(st->gpu_lock);
      const bool ok = st->host->command(st->atd_id, "step", body_sv, &out_j, nullptr, &err);
      if (!ok) {
        send_json(fd, 400, "{\"ok\":false,\"error\":\"" + json::escape(err) + "\"}");
      } else {
        send_json(fd, 200, out_j);
      }
      ::close(fd);
      return;
    }
    const std::string play_hdr = to_lower_str(
        !req.atd_playing.empty() ? req.atd_playing : query_param(req.query, "playing", "0"));
    const bool playing = (play_hdr == "1" || play_hdr == "true" || play_hdr == "yes");
    if (!st->step_turn_audio_bytes(req.body.data(), req.body.size(), ctype_lo, playing, out_j,
                                   &err)) {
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
      // Reading ahead is for the next turn. The voice of this one is made long before it has been heard,
      // and whatever else interrupts is short: what was read by then is kept, and the rest follows.
      do {
        while (st->gpu_lock.has_fg_llm_active_or_waiting() ||
               st->speech_active_atomic.load(std::memory_order_acquire)) {
          if (is_client_disconnected(fd) || g_stop_server.load(std::memory_order_acquire)) {
            ::close(fd);
            return;
          }
          std::this_thread::sleep_for(std::chrono::milliseconds(10));
        }
        FgLlmGpuGuard lk(st->gpu_lock);
        // Chunked 256-token prefill keeps speculative Bank-0 warm cooperatively yieldable to
        // Hard-RT Drama 3 / FlashHead AND cancellable within ~150 ms if the human speaks!
        CancelScope cscope(check_cancel, &cctx, /*kv_bank=*/0, /*prefill_chunk_override=*/256);
        cctx.preempted = false;
        ok = st->host->command(st->llm_id, "warm", body_sv, &out_j, nullptr, &err);
      } while (cctx.preempted);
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
    if (is_fg && kv_bank == 0) st->replies_asked.fetch_add(1, std::memory_order_acq_rel);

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

    // Step 3: SystemOne mood + gesture direction (dedicated SparkScore or Q4 Bank-2 fallback!)
    std::string scored_mood, scored_gesture;
    const ModelId converse_scorer = st->effective_systemone_slot();
    if (score_mood && converse_scorer != kInvalidModelId && !reply_text.empty()) {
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
        ok = st->host->command(converse_scorer, "systemone", sc_req.str(), &sc_j);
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
      st->line_begins_locked();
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
      if (st.warm_voices(st.entity, warm_j)) {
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
      // Its prompts should not wait for the disk either: the encoder comes in when all is quiet.
      st.ltx_enc_gave_way.store(true, std::memory_order_release);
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
    bool rehearsed = false;
    while (!g_stop_server.load(std::memory_order_acquire)) {
      for (int i = 0; i < 25 && !g_stop_server.load(std::memory_order_acquire); ++i) {
        std::this_thread::sleep_for(std::chrono::milliseconds(200));
      }
      if (g_stop_server.load(std::memory_order_acquire)) break;
      const auto quiet = [&st] {  // taking gigabytes from the driver can hold a call up for seconds
        return !st.on_a_call() &&
               LiveEngineState::steady_now_ms() - st.last_media_activity_ms.load(std::memory_order_acquire) > 1500;
      };
      if (st.ltx23_id != kInvalidModelId && st.ltx_enc_id != kInvalidModelId && quiet() &&
          st.ltx_enc_gave_way.load(std::memory_order_acquire)) {
        bool back = false;
        {
          BgMediaGpuGuard lk(st.gpu_lock);
          // Waiting for a picture to be finished is not quiet: the film made from it comes next.
          if ((back = quiet() && st.ltx_enc_gave_way.exchange(false, std::memory_order_acq_rel)))
            (void)st.host->command(st.ltx_enc_id, "warmup", "{}");
        }
        if (back && !rehearsed) rehearsed = st.rehearse_take();
      }
      st.rest_clips_ready();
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
      if (st.gpu_or_uma_available_gib() < 26.0) continue;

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
      if (st.gpu_or_uma_available_gib() < 26.0) continue;

      CancelScope cscope(is_cancelled, &st);
      std::string resp, err;
      if (st.host->command(st.llm_id, "set_ple_mode", "{\"mode\":\"resident\"}", &resp, nullptr,
                           &err)) {
        st.llm_ple_mode.store(2, std::memory_order_release);
        st.ple_demoted_for_media.store(false, std::memory_order_release);
        st.refresh_telemetry_locked();
        std::fprintf(stderr,
                     "[glitter-uma] Idle cooldown (%ds) elapsed -> re-promoted SparkQwen PLE to "
                     "resident (Avail=%.2f GiB) %s\n",
                     cooldown_sec, st.gpu_or_uma_available_gib(), resp.c_str());
      } else if (err == "cancelled") {
        std::fprintf(stderr,
                     "[glitter-uma] Aborted idle SparkQwen PLE re-promotion for incoming media "
                     "(Avail=%.2f GiB)\n",
                     st.gpu_or_uma_available_gib());
      } else if (!err.empty()) {
        std::fprintf(stderr, "[glitter-uma] Idle SparkQwen PLE re-promotion deferred: %s\n",
                     err.c_str());
        st.note_media_activity_now();
      }
    }
  });

#if GLITTER_HAS_CUDA
  if (host.cuda().ready()) (void)(st.detail.prepare() && st.detail_room.allocate(kDetailRoom, MemKind::HostLocked));
  // Some mobile GPUs take hundreds of milliseconds to resume after even a short pause. Keep it
  // responsive only during a live call. No clock changes, polling kernel or additional CUDA context.
  cudaStream_t pulse_stream = nullptr;
  void* pulse = nullptr;
  std::int64_t next_pulse_ms = 0;
  if (const char* opt = std::getenv("GLITTER_LIVE_KEEP_WARM");
      (!opt || std::string_view(opt) != "0") && host.cuda().ready()) {
    if (cudaStreamCreateWithFlags(&pulse_stream, cudaStreamNonBlocking) != cudaSuccess ||
        cudaMalloc(&pulse, 4096) != cudaSuccess) {
      pulse = nullptr;
      std::fprintf(stderr, "[glitter-live] GPU keep-warm allocation failed\n");
    }
  }
#endif
  // Windows resets the graphics driver now and then, below a Linux guest too. Work that was on the GPU never ends
  // then, nor does whoever waits for it, or for them. Nothing here takes that long, so only a new start helps.
  std::jthread lost_gpu([&](const std::stop_token& stop) {
    while (!stop.stop_requested()) {
      std::this_thread::sleep_for(std::chrono::seconds(1));
      if (st.gpu_lock.held_for() < std::chrono::seconds(60)) continue;
      std::fprintf(stderr, "[glitter-serve] The GPU has not answered for a minute. Ending, to be started anew.\n");
      std::_Exit(EXIT_FAILURE);
    }
  });
  while (!g_stop_server.load()) {
    fd_set rfds;
    FD_ZERO(&rfds);
    FD_SET(srv, &rfds);
    timeval tv{0, 200'000};
#if GLITTER_HAS_CUDA
    const auto now = LiveEngineState::steady_now_ms();
    const auto last_pull = st.last_live_pull_ms.load(std::memory_order_relaxed);
    if (pulse && last_pull > 0 && now - last_pull < 1200) {
      if (now >= next_pulse_ms) {
        // Not a matter of whose turn it is: a picture that waits for the conversation has one, and rests.
        next_pulse_ms = now + 75;
        if (cudaStreamQuery(pulse_stream) == cudaSuccess) (void)cudaMemsetAsync(pulse, 0, 4096, pulse_stream);
      }
      tv.tv_usec = (next_pulse_ms - now) * 1000;
    }
#endif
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
#if GLITTER_HAS_CUDA
  if (pulse) (void)cudaFree(pulse);
  if (pulse_stream) (void)cudaStreamDestroy(pulse_stream);
#endif
  host.set_gpu_yield_hook(nullptr, nullptr);
  return 0;
}

}  // namespace glitter
