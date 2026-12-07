#include "glitter/avatar_server.hpp"

#include <arpa/inet.h>
#include <netinet/in.h>
#include <netinet/tcp.h>
#include <poll.h>
#include <signal.h>
#include <sys/socket.h>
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
#include <vector>

#include "glitter/audio_io.hpp"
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

std::atomic<bool> g_stop_server{false};

void handle_sigint(int) { g_stop_server.store(true); }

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

std::string b64_encode(const std::uint8_t* data, std::size_t len) {
  static constexpr char kTab[] =
      "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
  std::string out;
  out.reserve(((len + 2) / 3) * 4);
  for (std::size_t i = 0; i < len; i += 3) {
    const std::uint32_t b0 = data[i];
    const std::uint32_t b1 = (i + 1 < len) ? data[i + 1] : 0;
    const std::uint32_t b2 = (i + 2 < len) ? data[i + 2] : 0;
    const std::uint32_t v = (b0 << 16) | (b1 << 8) | b2;
    out.push_back(kTab[(v >> 18) & 63]);
    out.push_back(kTab[(v >> 12) & 63]);
    out.push_back((i + 1 < len) ? kTab[(v >> 6) & 63] : '=');
    out.push_back((i + 2 < len) ? kTab[v & 63] : '=');
  }
  return out;
}

std::vector<std::uint8_t> b64_decode(std::string_view s) {
  static const auto kDec = []() {
    std::array<std::int8_t, 256> t{};
    t.fill(-1);
    for (int i = 0; i < 26; ++i) t['A' + i] = static_cast<std::int8_t>(i);
    for (int i = 0; i < 26; ++i) t['a' + i] = static_cast<std::int8_t>(26 + i);
    for (int i = 0; i < 10; ++i) t['0' + i] = static_cast<std::int8_t>(52 + i);
    t['+'] = 62;
    t['/'] = 63;
    return t;
  }();
  std::vector<std::uint8_t> out;
  out.reserve((s.size() * 3) / 4);
  std::uint32_t acc = 0;
  int bits = 0;
  for (unsigned char c : s) {
    if (c == '=') break;
    const int v = kDec[c];
    if (v < 0) continue;
    acc = (acc << 6) | static_cast<std::uint32_t>(v);
    bits += 6;
    if (bits >= 8) {
      bits -= 8;
      out.push_back(static_cast<std::uint8_t>((acc >> bits) & 0xFFu));
    }
  }
  return out;
}

void send_json(int fd, int status, std::string_view json_body,
               const std::vector<std::pair<std::string, std::string>>& extra = {}) {
  const char* reason = (status == 200) ? "OK" :
                       (status == 400) ? "Bad Request" :
                       (status == 404) ? "Not Found" :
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
  ModelId fh_id{kInvalidModelId};
  ModelId stt_id{kInvalidModelId};
  ModelId scorer_id{kInvalidModelId};
  ModelId embed_id{kInvalidModelId};
  ModelId llm_id{kInvalidModelId};
  std::string llm_arch;
  std::string llm_model;
  int llm_max_ctx{65536};
  ModelId image_gen_id{kInvalidModelId};
  ModelId video_gen_id{kInvalidModelId};
  std::string preset_dir;
  double load_secs{0.0};

  void rebind_slots_locked() {
    drama_id = kInvalidModelId;
    fh_id = kInvalidModelId;
    stt_id = kInvalidModelId;
    scorer_id = kInvalidModelId;
    embed_id = kInvalidModelId;
    llm_id = kInvalidModelId;
    llm_arch.clear();
    llm_model.clear();
    llm_max_ctx = 65536;
    image_gen_id = kInvalidModelId;
    video_gen_id = kInvalidModelId;
    if (!host) return;
    auto bind_llm = [&](const LoadedSparkleInfo& s) {
      llm_id = s.id;
      llm_arch = s.arch;
      llm_model = s.name;
    };
    for (const auto& s : host->loaded_slots()) {
      if (s.arch == "drama3") drama_id = s.id;
      else if (s.arch == "flashhead") fh_id = s.id;
      else if (s.arch == "parakeet") stt_id = s.id;
      else if (s.arch == "sparkscore") scorer_id = s.id;
      else if (s.arch == "inkling" || s.arch == "sparkqwen") bind_llm(s);
      else if (s.arch == "qwen") {
        if (s.kind == ModelKind::Scorer) embed_id = s.id;
        else if (llm_id == kInvalidModelId) bind_llm(s);
      } else if (s.arch == "flux2" || s.arch == "qwen_image" || s.arch == "image_gen") {
        image_gen_id = s.id;
      } else if (s.arch == "wan_motion" || s.arch == "ltx2" || s.arch == "video_gen") {
        video_gen_id = s.id;
      } else {
        if (s.kind == ModelKind::Tts && drama_id == kInvalidModelId) drama_id = s.id;
        else if (s.kind == ModelKind::VideoDit && fh_id == kInvalidModelId) fh_id = s.id;
        else if (s.kind == ModelKind::Stt && stt_id == kInvalidModelId) stt_id = s.id;
        else if (s.kind == ModelKind::Scorer && scorer_id == kInvalidModelId) scorer_id = s.id;
        else if (s.kind == ModelKind::Llm && llm_id == kInvalidModelId) bind_llm(s);
      }
    }
    if (llm_id != kInvalidModelId) {
      std::string st_j;
      if (host->command(llm_id, "status", "{}", &st_j)) {
        int mc = 0;
        if (json::get_int(st_j, "max_ctx", mc) && mc > 0) llm_max_ctx = mc;
        std::string mdl;
        if (json::get_string(st_j, "model", mdl) && !mdl.empty()) llm_model = mdl;
      }
    }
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

  /// Sync FlashHead's `[1f, 8f]` causal motion prefix to the EXACT last 9 RGB frames delivered
  /// to the gateway (~4 ms TRT encode) before starting Speech Chunk 0 or a diffusion bridge!
  void sync_flashhead_prefix_locked() {
    if (fh_id == kInvalidModelId || !host) return;
    {
      std::lock_guard<std::mutex> slk(slice_mu);
      if (!need_motion_prefix_sync || last_sent_rgb_9f.size() < 9) return;
      tail9_packed_buf.resize(9 * kRgbFrameBytes);
      for (std::size_t i = 0; i < 9; ++i) {
        std::memcpy(tail9_packed_buf.data() + i * kRgbFrameBytes, last_sent_rgb_9f[i].data(),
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
    (void)host->command(fh_id, "sync_motion_prefix", "{\"topic\":\"video/tail9_rgb\"}");
  }

  // Cached telemetry metrics
  double voice_ms_per_frame{0.0};
  double chunk_ms{0.0};
  double dit_ms{0.0};
  double vae_ms{0.0};
  double aud_ms{0.0};
  double gb10_duty_pct{0.0};
  std::string active_clip{"wander"};
  std::string avail_entities_json{"[]"};
  std::string avail_moods_json{"[\"neutral\",\"warm\"]"};
  std::string gestures_json{"[]"};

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
    (void)json::get_number(f_stat, "chunk_ms", c_ms);
    (void)json::get_number(f_stat, "dit4_ms", d_ms);
    (void)json::get_number(f_stat, "vae_ms", va_ms);
    (void)json::get_number(f_stat, "w2v_ms", w_ms);
    (void)json::get_number(f_stat, "proj_ms", p_ms);
    (void)json::get_number(f_stat, "idle_ms", idle_ms);
    std::string clip, tier;
    if (json::get_string(f_stat, "active_clip", clip) && !clip.empty()) active_clip = clip;
    if (json::get_string(f_stat, "pack_tier", tier) && !tier.empty()) pack_tier = tier;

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

    const bool speaking = d_act || !pending_pcm_44k.empty() || !pending_texts.empty() ||
                          speech_active_atomic.load(std::memory_order_acquire);
    if (v_ms > 0.0) voice_ms_per_frame = v_ms;
    const double rt_factor = (voice_ms_per_frame > 0.0) ? (46.4399 / voice_ms_per_frame) : 0.0;
    const double eff_chunk =
        speaking ? (c_ms > 0.0 ? c_ms : 434.0) : (idle_ms > 0.0 ? idle_ms : 110.0);
    chunk_ms = eff_chunk;
    dit_ms = speaking ? d_ms : 0.0;
    vae_ms = speaking ? va_ms : (idle_ms > 0.0 ? idle_ms : 110.0);
    aud_ms = speaking ? (20.67 * voice_ms_per_frame + w_ms + p_ms) : 0.0;
    gb10_duty_pct = ((dit_ms + vae_ms + aud_ms) / 960.0) * 100.0;

    std::ostringstream ss;
    ss << "{\"ok\":true,\"product\":\"SparkLive\",\"brand\":\"Enntity Labs\""
       << ",\"runtime\":\"glitter-sm121-sparkles\",\"engine\":\"glitter-sm121-sparkles\""
       << ",\"device\":\"" << json::escape(host->cuda().info().name) << "\""
       << ",\"state\":\"" << (speaking ? "speaking" : "idle") << "\""
       << ",\"mode\":\"" << json::escape(mode) << "\""
       << ",\"entity\":\"" << json::escape(entity) << "\""
       << ",\"pack_tier\":\"" << json::escape(pack_tier) << "\""
       << ",\"mood\":\"" << json::escape(mood) << "\""
       << ",\"mood_locked\":" << (mood_locked ? "true" : "false")
       << ",\"active_clip\":\"" << json::escape(active_clip) << "\""
       << ",\"available_entities\":" << avail_entities_json
       << ",\"available_moods\":" << avail_moods_json
       << ",\"wander_gestures\":" << gestures_json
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
       << ",\"audio_underruns\":" << audio_underruns
       << ",\"rt_yields\":" << rt_yields.load(std::memory_order_relaxed)
       << ",\"bg_llm_preempts\":" << bg_llm_preempts.load(std::memory_order_relaxed)
       << ",\"presence_ready\":"
       << ((drama_id != kInvalidModelId && fh_id != kInvalidModelId &&
            stt_id != kInvalidModelId && scorer_id != kInvalidModelId &&
            llm_id != kInvalidModelId)
               ? "true"
               : "false")
       << ",\"capabilities\":{\"tts\":" << (drama_id != kInvalidModelId ? "true" : "false")
       << ",\"video\":" << (fh_id != kInvalidModelId ? "true" : "false")
       << ",\"stt\":" << (stt_id != kInvalidModelId ? "true" : "false")
       << ",\"scorer\":" << (scorer_id != kInvalidModelId ? "true" : "false")
       << ",\"embeddings\":" << (embed_id != kInvalidModelId ? "true" : "false")
       << ",\"llm\":" << (llm_id != kInvalidModelId ? "true" : "false")
       << ",\"image_gen\":" << (image_gen_id != kInvalidModelId ? "true" : "false")
       << ",\"video_gen\":" << (video_gen_id != kInvalidModelId ? "true" : "false") << "}"
       << ",\"weight_arena_gib\":"
       << (static_cast<double>(host->weights().used_bytes()) / (1024.0 * 1024.0 * 1024.0))
       << ",\"weight_arena_cap_gib\":"
       << (static_cast<double>(host->weights().capacity_bytes()) / (1024.0 * 1024.0 * 1024.0))
       << ",\"loaded_sparkles\":[";
    const auto slots = host->loaded_slots();
    for (std::size_t i = 0; i < slots.size(); ++i) {
      if (i > 0) ss << ",";
      ss << "{\"id\":" << slots[i].id << ",\"name\":\"" << json::escape(slots[i].name)
         << "\",\"arch\":\"" << json::escape(slots[i].arch) << "\"}";
    }
    ss << "]}";

    std::lock_guard<std::mutex> tlk(tel_mu);
    cached_health_json = ss.str();
  }

  std::string direction_json_locked() const {
    std::ostringstream ss;
    ss << "{\"sticky_mood\":\"" << json::escape(mood) << "\",\"intensity\":0.88,\"mood_locked\":"
       << (mood_locked ? "true" : "false") << "}";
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

  void step_scheduler_once_locked() {
    ExecContext ctx{&host->cuda(), &host->scratch(), &host->kv_pool(), &host->bus(), sim_clock_us};
    const auto t0 = std::chrono::steady_clock::now();
    const bool ran = host->scheduler().step(ctx);
    const auto dt_us = std::chrono::duration_cast<std::chrono::microseconds>(
                           std::chrono::steady_clock::now() - t0)
                           .count();
    if (ran) {
      sim_clock_us += std::max<std::int64_t>(1, dt_us);
      if (drama_id != kInvalidModelId && drama_speaking) {
        const double ms = static_cast<double>(dt_us) / 1000.0;
        std::string cj;
        (void)host->command(drama_id, "consume_audio", "{\"ms\":" + std::to_string(ms) + "}", &cj);
      }
      drain_drama_pcm_locked();
    } else {
      sim_clock_us += 10'000;
      if (drama_id != kInvalidModelId && drama_speaking) {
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
    std::vector<float> chunk_44k;
    const std::uint64_t pre_epoch = barge_epoch.load(std::memory_order_acquire);
    std::uint64_t epoch0 = 0;

    for (int speak_yield = 0; speak_yield < 2; ++speak_yield) {
      bool yield_to_pending_speak = false;
      {
        LiveChunkGpuGuard lk(gpu_lock, max_bg_wait_ms, urgent_live_work, speech_fg_slice_ms,
                             barge_epoch, pre_epoch);
        epoch0 = barge_epoch.load(std::memory_order_acquire);
        was_speaking_before = speech_was_active;
        drain_drama_pcm_locked();

        // Prime Drama 3 until we have 1 full chunk (960 ms) or all queued segments complete.
        // Never break early and zero-pad a half-filled chunk while `pending_texts` already has
        // the next segment ready: doing so injected 320-480 ms of dead silence + mouth shut
        // right on Segment 1 -> Segment 2 joins! With 15.8 ms/f FP8 Drama 3, continuing straight
        // into the next segment fills the remainder seamlessly well within real-time budget.
        bool prefilled_segment_this_chunk = false;
        while (pending_pcm_44k.size() < kChunkPcm44Samples) {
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
          if (has_speech) {
            speech_was_active = true;
            speech_active_atomic.store(true, std::memory_order_release);
            chunk_44k.assign(kChunkPcm44Samples, 0.0f);
            const std::size_t take = std::min(kChunkPcm44Samples, pending_pcm_44k.size());
            for (std::size_t i = 0; i < take; ++i) {
              chunk_44k[i] = pending_pcm_44k.front();
              pending_pcm_44k.pop_front();
            }
          }

          // Mid-chunk release ONLY if we did NOT already grant a pre-chunk FG Inkling slice
          // (prevents double-yielding on stale `buffered_frames`!) AND Gateway holds >= 38 frames.
          const bool allow_fg_yield = has_speech && was_speaking_before && !prefilled_segment_this_chunk &&
                                      speech_fg_slice_ms == 0 &&
                                      gpu_lock.has_fg_llm_active_or_waiting() &&
                                      (buffered_frames < 0 || buffered_frames >= 38);
          if (!allow_fg_yield) {
            std::vector<std::int16_t> pcm_i16;
            bool is_idle_slice_render = false;
            if (has_speech) {
              discard_unsent_idle_slices();
              sync_flashhead_prefix_locked();
              pcm_i16.resize(kChunkPcm44Samples);
              for (std::size_t i = 0; i < kChunkPcm44Samples; ++i) {
                const float c = std::clamp(chunk_44k[i], -1.0f, 1.0f);
                pcm_i16[i] = static_cast<std::int16_t>(std::lround(c * 32767.0f));
              }
              auto chunk_16k = resample_linear(chunk_44k.data(), chunk_44k.size(), kPcm44Rate, 16000);
              if (chunk_16k.size() < kChunkPcm16kSamples) chunk_16k.resize(kChunkPcm16kSamples, 0.0f);
              const std::size_t keep = kW2vWin16kSamples - kChunkPcm16kSamples;
              std::memmove(rolling_w2v_16k.data(), rolling_w2v_16k.data() + kChunkPcm16kSamples,
                           keep * sizeof(float));
              std::memcpy(rolling_w2v_16k.data() + keep, chunk_16k.data(),
                          kChunkPcm16kSamples * sizeof(float));

              BusTensor bt{};
              bt.topic = "tts/pcm_16k";
              bt.dtype = DType::F32;
              bt.rank = 1;
              bt.shape = {rolling_w2v_16k.size(), 0, 0, 0};
              bt.ptr = rolling_w2v_16k.data();
              bt.byte_size = rolling_w2v_16k.size() * sizeof(float);
              bt.on_device = false;
              host->bus().publish(std::move(bt));

              if (fh_id != kInvalidModelId && mode != "voice_only" && mode != "motion_only") {
                (void)host->command(fh_id, "queue_audio", "{\"topic\":\"tts/pcm_16k\",\"offset\":0}");
              }
            } else if (speech_was_active && settle_chunks_left > 0 && fh_id != kInvalidModelId &&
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

            std::vector<std::byte> rgb_bytes;
            if (fh_id != kInvalidModelId && mode != "voice_only") {
              for (int guard = 0; guard < 128; ++guard) {
                std::string pj;
                if (!host->command(fh_id, "pop_chunk", "{}", &pj, &rgb_bytes, err_out)) return false;
                bool has_c = false;
                (void)json::get_bool(pj, "has_chunk", has_c);
                if (has_c) {
                  (void)json::get_string(pj, "clip", clip_out);
                  break;
                }
                step_scheduler_once_locked();
              }
            }
            refresh_telemetry_locked();
            if (clip_out.empty()) clip_out = active_clip;
            mood_out = mood;

            // Slice 24-frame idle/settle/bridge chunks into 4-frame (160 ms) FIFO slices so Gateway
            // keeps a tight idle cushion with ZERO frame drops or 960 ms settle tail on speech onset!
            if (is_idle_slice_render && rgb_bytes.size() == 24 * kRgbFrameBytes) {
              const std::size_t slice_bytes = kIdleSliceFrames * kRgbFrameBytes;
              {
                std::lock_guard<std::mutex> slk(slice_mu);
                idle_rgb_slices.clear();
                idle_slice_clip = clip_out;
                idle_slice_mood = mood_out;
                for (int s = 1; s < 24 / kIdleSliceFrames; ++s) {
                  std::vector<std::byte> sl(slice_bytes);
                  std::memcpy(sl.data(), rgb_bytes.data() + static_cast<std::size_t>(s) * slice_bytes,
                              slice_bytes);
                  idle_rgb_slices.push_back(std::move(sl));
                }
                record_sent_rgb_locked(rgb_bytes.data(), slice_bytes, false);
              }
              rgb_bytes.resize(slice_bytes);
            } else if (!rgb_bytes.empty()) {
              std::lock_guard<std::mutex> slk(slice_mu);
              record_sent_rgb_locked(rgb_bytes.data(), rgb_bytes.size(), true);
            }

            if (has_speech) {
              speech_chunk0_done.store(true, std::memory_order_release);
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
      if (yield_to_pending_speak) {
        wait_for_pending_speak_ms(500);
        max_bg_wait_ms = 0;
        continue;
      }
      break;
    }

    // Chunk 1+ path: CPU PCM i16 + 44.1k->16k resample OUTSIDE RtGpuGuard so Inkling gets a clean slice!
    std::vector<std::int16_t> pcm_i16(kChunkPcm44Samples);
    for (std::size_t i = 0; i < kChunkPcm44Samples; ++i) {
      const float c = std::clamp(chunk_44k[i], -1.0f, 1.0f);
      pcm_i16[i] = static_cast<std::int16_t>(std::lround(c * 32767.0f));
    }
    auto chunk_16k = resample_linear(chunk_44k.data(), chunk_44k.size(), kPcm44Rate, 16000);
    if (chunk_16k.size() < kChunkPcm16kSamples) chunk_16k.resize(kChunkPcm16kSamples, 0.0f);
    std::this_thread::yield();

    std::vector<std::byte> rgb_bytes;
    bool chunk_valid = true;
    {
      RtGpuGuard lk(gpu_lock);
      if (barge_epoch.load(std::memory_order_acquire) != epoch0) {
        chunk_valid = false;
        pcm_i16.clear();
        if (fh_id != kInvalidModelId && mode != "voice_only") {
          std::fill(rolling_w2v_16k.begin(), rolling_w2v_16k.end(), 0.0f);
          // Smoothly glide mouth shut onto home via settle chunk instead of snapping to idle!
          (void)host->command(fh_id, "request_settle", "{}");
        }
      } else {
        const std::size_t keep = kW2vWin16kSamples - kChunkPcm16kSamples;
        std::memmove(rolling_w2v_16k.data(), rolling_w2v_16k.data() + kChunkPcm16kSamples,
                     keep * sizeof(float));
        std::memcpy(rolling_w2v_16k.data() + keep, chunk_16k.data(),
                    kChunkPcm16kSamples * sizeof(float));

        BusTensor bt{};
        bt.topic = "tts/pcm_16k";
        bt.dtype = DType::F32;
        bt.rank = 1;
        bt.shape = {rolling_w2v_16k.size(), 0, 0, 0};
        bt.ptr = rolling_w2v_16k.data();
        bt.byte_size = rolling_w2v_16k.size() * sizeof(float);
        bt.on_device = false;
        host->bus().publish(std::move(bt));

        if (fh_id != kInvalidModelId && mode != "voice_only" && mode != "motion_only") {
          (void)host->command(fh_id, "queue_audio", "{\"topic\":\"tts/pcm_16k\",\"offset\":0}");
        }
      }

      if (fh_id != kInvalidModelId && mode != "voice_only") {
        for (int guard = 0; guard < 128; ++guard) {
          std::string pj;
          if (!host->command(fh_id, "pop_chunk", "{}", &pj, &rgb_bytes, err_out)) return false;
          bool has_c = false;
          (void)json::get_bool(pj, "has_chunk", has_c);
          if (has_c) {
            (void)json::get_string(pj, "clip", clip_out);
            break;
          }
          step_scheduler_once_locked();
        }
      }
      if (!rgb_bytes.empty()) {
        std::lock_guard<std::mutex> slk(slice_mu);
        record_sent_rgb_locked(rgb_bytes.data(), rgb_bytes.size(), true);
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

    mood_locked = sticky_lock;
    if (!m.empty()) mood = m;
    if (fh_id != kInvalidModelId && (!m.empty() || !g.empty())) {
      std::ostringstream a;
      a << "{";
      bool need_comma = false;
      if (!m.empty()) {
        a << "\"mood\":\"" << json::escape(m) << "\"";
        need_comma = true;
      }
      if (!g.empty()) {
        if (need_comma) a << ",";
        a << "\"gesture\":\"" << json::escape(g) << "\"";
        need_comma = true;
      }
      if (from_speak) {
        if (need_comma) a << ",";
        a << "\"from_speak\":true";
      }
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
    if (st->fh_id != kInvalidModelId) add_model("flashhead", "enntity-glitter");
    if (st->image_gen_id != kInvalidModelId) add_model("glitter-image", "enntity-glitter");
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
        << ",\"loaded\":[";
    const auto slots = st->host->loaded_slots();
    for (std::size_t i = 0; i < slots.size(); ++i) {
      if (i > 0) oss << ",";
      oss << "{\"id\":" << slots[i].id << ",\"name\":\"" << json::escape(slots[i].name)
          << "\",\"arch\":\"" << json::escape(slots[i].arch)
          << "\",\"weight_gib\":"
          << (static_cast<double>(slots[i].weight_bytes) / (1024.0 * 1024.0 * 1024.0)) << "}";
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

  if (req.method == "POST" && req.path == "/v1/live/register_entity") {
    std::string ent, bank_path, man_path, voice_ref_path, mood_opt;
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
    (void)json::get_string(body_sv, "mood", mood_opt);
    if (!json::get_bool(body_sv, "switch_to", switch_to)) {
      (void)json::get_bool(body_sv, "activate", switch_to);
    }
    if (ent.empty() || (bank_path.empty() && voice_ref_path.empty())) {
      send_json(fd, 400,
                "{\"ok\":false,\"error\":\"requires entity and bank_path/manifest_path or voice_ref_path\"}");
      ::close(fd);
      return;
    }
    std::string fh_out = "{}", dr_out = "{}", err;
    bool ok = true;
    {
      RtGpuGuard lk(st->gpu_lock);
      if (!bank_path.empty() && !man_path.empty() && st->fh_id != kInvalidModelId) {
        const std::string fargs = "{\"entity\":\"" + json::escape(ent) + "\",\"bank_path\":\"" +
                                  json::escape(bank_path) + "\",\"manifest_path\":\"" +
                                  json::escape(man_path) + "\"}";
        if (!st->host->command(st->fh_id, "register_entity", fargs, &fh_out, nullptr, &err)) {
          ok = false;
        }
      }
      if (ok && !voice_ref_path.empty() && st->drama_id != kInvalidModelId) {
        const std::string dargs = "{\"entity\":\"" + json::escape(ent) +
                                  "\",\"voice_ref_path\":\"" + json::escape(voice_ref_path) + "\"}";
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
    if (st->image_gen_id == kInvalidModelId) {
      send_json(fd, 503, "{\"ok\":false,\"error\":\"Bootstrap Image Sparkle not loaded\"}");
      ::close(fd);
      return;
    }
    std::string out_j, err;
    bool ok = false;
    {
      BgGpuGuard lk(st->gpu_lock);
      ok = st->host->command(st->image_gen_id, "generate", body_sv, &out_j, nullptr, &err);
    }
    if (!ok) {
      send_json(fd, 400, "{\"ok\":false,\"error\":\"" + json::escape(err) + "\"}");
    } else {
      send_json(fd, 200, out_j);
    }
    ::close(fd);
    return;
  }

  if (req.method == "POST" && req.path == "/v1/videos/generations") {
    if (st->video_gen_id == kInvalidModelId) {
      send_json(fd, 503, "{\"ok\":false,\"error\":\"Bootstrap Video Sparkle not loaded\"}");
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

  if (req.method == "POST" && req.path == "/v1/live/encode_anchor") {
    if (st->fh_id == kInvalidModelId) {
      send_json(fd, 503, "{\"ok\":false,\"error\":\"FlashHead Sparkle not loaded\"}");
      ::close(fd);
      return;
    }
    constexpr std::size_t kExpectRgb = 512ull * 512ull * 3ull;
    std::vector<std::uint8_t> rgb_buf;
    const std::string ctype_lo = to_lower_str(req.content_type);
    if (ctype_lo.find("application/octet-stream") != std::string::npos) {
      rgb_buf.resize(req.body.size());
      if (!req.body.empty()) std::memcpy(rgb_buf.data(), req.body.data(), req.body.size());
    } else {
      std::string rgb_b64;
      (void)json::get_string(body_sv, "rgb512_b64", rgb_b64);
      if (!rgb_b64.empty()) rgb_buf = b64_decode(rgb_b64);
    }
    if (rgb_buf.size() != kExpectRgb) {
      send_json(fd, 400,
                "{\"ok\":false,\"error\":\"requires 512x512x3 RGB (786432 bytes) as octet-stream or rgb512_b64\"}");
      ::close(fd);
      return;
    }
    std::string out_j, err;
    std::vector<std::byte> lat_bin;
    bool ok = false;
    {
      RtGpuGuard lk(st->gpu_lock);
      BusTensor bt{};
      bt.topic = "live/encode_anchor_rgb512";
      bt.dtype = DType::FP8_E4M3;
      bt.rank = 3;
      bt.shape = {512, 512, 3, 0};
      bt.ptr = rgb_buf.data();
      bt.byte_size = rgb_buf.size();
      bt.on_device = false;
      st->host->bus().publish(std::move(bt));
      ok = st->host->command(st->fh_id, "encode_anchor",
                             "{\"topic\":\"live/encode_anchor_rgb512\"}", &out_j, &lat_bin, &err);
    }
    if (!ok || lat_bin.empty()) {
      send_json(fd, 500, "{\"ok\":false,\"error\":\"" + json::escape(err) + "\"}");
      ::close(fd);
      return;
    }
    double enc_ms = 0.0;
    (void)json::get_number(out_j, "encode_ms", enc_ms);
    const std::string lat_b64 =
        b64_encode(reinterpret_cast<const std::uint8_t*>(lat_bin.data()), lat_bin.size());
    std::ostringstream resp;
    resp << "{\"ok\":true,\"shape\":[128,5,16,16],\"dtype\":\"BF16\",\"encode_ms\":" << enc_ms
         << ",\"bytes\":" << lat_bin.size() << ",\"latent_b64\":\"" << lat_b64 << "\"}";
    send_json(fd, 200, resp.str());
    ::close(fd);
    return;
  }

  if (req.method == "GET" && req.path == "/v1/live/next_chunk") {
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
      // when the gateway holds its full idle cushion.
      if (!speaking_now && buffered_frames >= 11) {
        max_bg_wait_ms = std::min(420, (buffered_frames - 10) * 35);
      } else if (speaking_now && st->speech_chunk0_done.load(std::memory_order_acquire) &&
                 st->gpu_lock.has_fg_llm_active_or_waiting()) {
        // Steady 60%-duty speech chunk takes ~640 ms (16f); a long coalesced Segment 2 prefill
        // chunk can take ~920 ms (23f). Reserve >= 24f (960 ms) when steady so FG Inkling starts
        // bursting right after Chunk 0 (~20 tok/s, zero cold restarts!) and >= 32f (1,280 ms)
        // whenever another segment is queued (`pending_texts_atomic`) so Segment 2 prefills NEVER stall!
        const int min_buf = st->pending_texts_atomic.load(std::memory_order_acquire) ? 32 : 24;
        if (buffered_frames > min_buf) {
          speech_fg_slice_ms = std::min(240, (buffered_frames - min_buf) * 36);
        }
      }
    }
    std::vector<std::byte> sal1;
    std::string clip, mood, err;
    if (!st->produce_next_sal1_chunk(sal1, clip, mood, &err, max_bg_wait_ms, buffered_frames,
                                     speech_fg_slice_ms)) {
      send_json(fd, 500, "{\"ok\":false,\"error\":\"" + json::escape(err) + "\"}");
    } else {
      send_http(fd, 200, "OK", "application/octet-stream", sal1.data(), sal1.size(),
                {{"x-sparklive-clip", clip}, {"x-sparklive-mood", mood}});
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
              1, (pcm.size() + kChunkPcm44Samples - 1) / kChunkPcm44Samples);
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
    const bool queue = (q_queue == "true" || q_queue == "1");
    const bool if_idle = (q_if_idle == "true" || q_if_idle == "1");
    const bool want_settle = !(q_settle == "false" || q_settle == "0");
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

    if (!queue) {
      st->barge_epoch.fetch_add(1, std::memory_order_release);
      st->speech_chunk0_done.store(false, std::memory_order_release);
      st->gpu_lock.wake_waiters();
      st->pending_texts.clear();
      st->pending_pcm_44k.clear();
      st->drama_speaking = false;
      st->live_segment_continued_ = false;
      if (st->drama_id != kInvalidModelId) (void)st->host->command(st->drama_id, "barge_in", "{}");
    }
    st->pending_pcm_44k.insert(st->pending_pcm_44k.end(), pcm.begin(), pcm.end());
    st->settle_chunks_left = want_settle ? 1 : 0;
    st->speech_was_active = true;
    st->speech_active_atomic.store(true, std::memory_order_release);
    const std::size_t chunks =
        std::max<std::size_t>(1, (pcm.size() + kChunkPcm44Samples - 1) / kChunkPcm44Samples);
    st->refresh_telemetry_locked();
    send_json(fd, 200, "{\"ok\":true,\"samples\":" + std::to_string(pcm.size()) +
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
    if (st->fh_id != kInvalidModelId) (void)st->host->command(st->fh_id, "barge_in", "{}");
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
         reset_conv = false, return_codes = false;
    if (!json::get_string(body_sv, "input", input)) (void)json::get_string(body_sv, "text", input);
    if (!json::get_string(body_sv, "voice", voice)) (void)json::get_string(body_sv, "entity", voice);
    if (!json::get_string(body_sv, "voice_register", voice_reg)) {
      (void)json::get_string(body_sv, "register", voice_reg);
    }
    (void)json::get_string(body_sv, "extra_refs", extra_refs);
    (void)json::get_string(body_sv, "response_format", fmt);
    (void)json::get_bool(body_sv, "return_codes", return_codes);
    if (fmt == "json") return_codes = true;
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
    if (return_codes) args << ",\"return_codes\":true";
    args << "}";
    if (!st->host->command(st->drama_id, "synth_wav", args.str(), &out_j, &audio_bin, &err)) {
      send_json(fd, 500, "{\"ok\":false,\"error\":\"" + json::escape(err) + "\"}");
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
    if (return_codes) {
      const std::string wav_b64 =
          b64_encode(reinterpret_cast<const std::uint8_t*>(audio_bin.data()), audio_bin.size());
      std::string resp = out_j;
      if (!resp.empty() && resp.back() == '}') {
        resp.pop_back();
        resp += ",\"sample_rate\":44100,\"wav_b64\":\"" + wav_b64 + "\"}";
      } else {
        resp = "{\"ok\":true,\"sample_rate\":44100,\"wav_b64\":\"" + wav_b64 + "\"}";
      }
      send_json(fd, 200, resp);
      ::close(fd);
      return;
    }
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

    // Step 4: Queue Drama 3 + FlashHead live A+V with scored mood/gesture
    if (do_speak && st->drama_id != kInvalidModelId && !reply_text.empty()) {
      RtGpuGuard lk(st->gpu_lock);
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
      for (auto& s : segs) {
        LiveEngineState::QueuedSpeechSeg item;
        item.text = std::move(s);
        st->pending_texts.push_back(std::move(item));
      }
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
  st.rebind_slots_locked();
  st.entity = cfg.default_entity;
  st.mood = cfg.default_mood;
  st.preset_dir = cfg.preset_dir;
  st.load_secs = cfg.load_secs;

  host.set_gpu_yield_hook(&yield_gpu_for_rt, &st);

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
  if (st.fh_id != kInvalidModelId && !st.entity.empty()) {
    (void)host.command(st.fh_id, "switch_entity",
                       "{\"entity\":\"" + json::escape(st.entity) + "\",\"mood\":\"" +
                           json::escape(cfg.default_mood) + "\"}");
  }
  if (st.fh_id != kInvalidModelId && host.cuda().ready()) {
    std::string w_err;
    std::printf("[glitter-presence] Warming up FlashHead 30L DiT CUDA Graph...\n");
    std::fflush(stdout);
    if (!host.command(st.fh_id, "warmup", "{}", nullptr, nullptr, &w_err)) {
      std::fprintf(stderr, "[glitter-presence] FlashHead warmup warning: %s\n", w_err.c_str());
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
      "[glitter-presence] Listening on http://%s:%u (Sparkles: %zu | tts=%d video=%d stt=%d "
      "scorer=%d llm=%d | Arena: %.2f GiB | load: %.2fs)\n",
      cfg.bind_host.c_str(), cfg.port, host.loaded_slots().size(),
      st.drama_id != kInvalidModelId ? 1 : 0, st.fh_id != kInvalidModelId ? 1 : 0,
      st.stt_id != kInvalidModelId ? 1 : 0, st.scorer_id != kInvalidModelId ? 1 : 0,
      st.llm_id != kInvalidModelId ? 1 : 0,
      static_cast<double>(host.weights().used_bytes()) / (1024.0 * 1024.0 * 1024.0), cfg.load_secs);
  std::fflush(stdout);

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
  {
    std::unique_lock<std::mutex> lk(st.join_mu);
    st.join_cv.wait(lk, [&] { return st.active_clients == 0; });
  }
  host.set_gpu_yield_hook(nullptr, nullptr);
  return 0;
}

}  // namespace glitter
