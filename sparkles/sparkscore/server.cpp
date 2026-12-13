// SPDX-License-Identifier: Apache-2.0
#include "server.hpp"

#include <arpa/inet.h>
#include <netinet/in.h>
#include <netinet/tcp.h>
#include <signal.h>
#include <sys/socket.h>
#include <sys/time.h>
#include <unistd.h>

#include <algorithm>
#include <atomic>
#include <cctype>
#include <cerrno>
#include <chrono>
#include <cmath>
#include <condition_variable>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <map>
#include <memory>
#include <mutex>
#include <set>
#include <sstream>
#include <string>
#include <string_view>
#include <thread>
#include <unordered_map>
#include <unordered_set>
#include <vector>

#if defined(GLITTER_HAS_ZLIB) && GLITTER_HAS_ZLIB
#include <zlib.h>
#endif

#include "glitter/cuda_ctx.hpp"
#include "glitter/memory.hpp"
#include "glitter/sparkle.hpp"

namespace glitter::sparkscore {
namespace {

constexpr std::uint32_t kMaxQuestions = 256;
constexpr std::uint32_t kMaxChoiceOptions = 255;
constexpr std::uint32_t kMaxScoreLevels = 10;
constexpr std::size_t kMaxKnowledgeDocs = 64;
constexpr int kMaxJsonNesting = 64;
constexpr const char* kReleaseDate = "2026-12-01";

std::atomic<bool> g_stop_requested{false};
std::atomic<int> g_listen_fd{-1};

void handle_signal(int /*sig*/) {
  g_stop_requested.store(true, std::memory_order_release);
  const int fd = g_listen_fd.exchange(-1, std::memory_order_acq_rel);
  if (fd >= 0) ::shutdown(fd, SHUT_RDWR);
}

// ── Utilities ────────────────────────────────────────────────────────────────

std::string to_lower_ascii(std::string_view s) {
  std::string out(s);
  for (char& c : out) {
    if (c >= 'A' && c <= 'Z') c = static_cast<char>(c - 'A' + 'a');
  }
  return out;
}

std::string_view trim_ws(std::string_view s) {
  while (!s.empty() && (s.front() == ' ' || s.front() == '\t' || s.front() == '\r' || s.front() == '\n')) {
    s.remove_prefix(1);
  }
  while (!s.empty() && (s.back() == ' ' || s.back() == '\t' || s.back() == '\r' || s.back() == '\n')) {
    s.remove_suffix(1);
  }
  return s;
}

bool constant_time_eq(std::string_view a, std::string_view b) noexcept {
  const std::size_t n = std::max(a.size(), b.size());
  unsigned char diff = (a.size() != b.size()) ? 1u : 0u;
  for (std::size_t i = 0; i < n; ++i) {
    const unsigned char ca = i < a.size() ? static_cast<unsigned char>(a[i]) : 0u;
    const unsigned char cb = i < b.size() ? static_cast<unsigned char>(b[i]) : 0u;
    diff |= static_cast<unsigned char>(ca ^ cb);
  }
  return diff == 0u;
}

bool is_valid_utf8(std::string_view s) noexcept {
  const auto* p = reinterpret_cast<const unsigned char*>(s.data());
  const std::size_t n = s.size();
  std::size_t i = 0;
  while (i < n) {
    const unsigned char c = p[i];
    if (c < 0x80) {
      ++i;
    } else if ((c & 0xE0) == 0xC0) {
      if (i + 1 >= n || (p[i + 1] & 0xC0) != 0x80) return false;
      const std::uint32_t cp = ((c & 0x1Fu) << 6) | (p[i + 1] & 0x3Fu);
      if (cp < 0x80u) return false;  // overlong
      i += 2;
    } else if ((c & 0xF0) == 0xE0) {
      if (i + 2 >= n || (p[i + 1] & 0xC0) != 0x80 || (p[i + 2] & 0xC0) != 0x80) return false;
      const std::uint32_t cp =
          ((c & 0x0Fu) << 12) | ((p[i + 1] & 0x3Fu) << 6) | (p[i + 2] & 0x3Fu);
      if (cp < 0x800u || (cp >= 0xD800u && cp <= 0xDFFFu)) return false;
      i += 3;
    } else if ((c & 0xF8) == 0xF0) {
      if (i + 3 >= n || (p[i + 1] & 0xC0) != 0x80 || (p[i + 2] & 0xC0) != 0x80 ||
          (p[i + 3] & 0xC0) != 0x80) {
        return false;
      }
      const std::uint32_t cp = ((c & 0x07u) << 18) | ((p[i + 1] & 0x3Fu) << 12) |
                               ((p[i + 2] & 0x3Fu) << 6) | (p[i + 3] & 0x3Fu);
      if (cp < 0x10000u || cp > 0x10FFFFu) return false;
      i += 4;
    } else {
      return false;
    }
  }
  return true;
}

bool valid_knowledge_name(std::string_view name) noexcept {
  if (name.empty() || name.size() > 64) return false;
  auto is_alnum = [](char c) {
    return (c >= 'a' && c <= 'z') || (c >= 'A' && c <= 'Z') || (c >= '0' && c <= '9');
  };
  if (!is_alnum(name[0])) return false;
  for (std::size_t i = 1; i < name.size(); ++i) {
    const char c = name[i];
    if (!is_alnum(c) && c != '.' && c != '_' && c != '-') return false;
  }
  return true;
}

std::string json_str(std::string_view s) { return "\"" + json::escape(s) + "\""; }

std::string format_double_json(double v) {
  if (!std::isfinite(v)) return "0";
  if (v == 0.0) return "0.0";
  char buf[64];
  std::snprintf(buf, sizeof(buf), "%.12g", v);
  return std::string(buf);
}

// ── Strict RFC-8259 JSON parser (order-preserving, UTF-16 surrogates, nesting <= 64) ─

struct JVal {
  enum Kind { Null, Bool, Number, String, Array, Object } kind{Null};
  bool bval{false};
  double nval{0.0};
  std::string raw_num;
  std::string sval;
  std::vector<JVal> arr;
  std::vector<std::pair<std::string, JVal>> obj;

  const JVal* get(std::string_view key) const {
    if (kind != Object) return nullptr;
    for (const auto& [k, v] : obj) {
      if (k == key) return &v;
    }
    return nullptr;
  }

  /// Serialize matching Python `json.dumps(v, ensure_ascii=False)` (separators `", "` and `": "`).
  std::string to_py_json() const {
    switch (kind) {
      case Null:
        return "null";
      case Bool:
        return bval ? "true" : "false";
      case Number:
        return raw_num.empty() ? format_double_json(nval) : raw_num;
      case String:
        return json_str(sval);
      case Array: {
        std::string s = "[";
        for (std::size_t i = 0; i < arr.size(); ++i) {
          if (i) s += ", ";
          s += arr[i].to_py_json();
        }
        s += "]";
        return s;
      }
      case Object: {
        std::string s = "{";
        for (std::size_t i = 0; i < obj.size(); ++i) {
          if (i) s += ", ";
          s += json_str(obj[i].first) + ": " + obj[i].second.to_py_json();
        }
        s += "}";
        return s;
      }
    }
    return "null";
  }

  std::string describe() const {
    if (kind == String) return sval;
    if (kind == Null) return {};
    return to_py_json();
  }
};

void append_utf8(std::string& out, std::uint32_t cp) {
  if (cp < 0x80u) {
    out.push_back(static_cast<char>(cp));
  } else if (cp < 0x800u) {
    out.push_back(static_cast<char>(0xC0u | (cp >> 6)));
    out.push_back(static_cast<char>(0x80u | (cp & 0x3Fu)));
  } else if (cp < 0x10000u) {
    out.push_back(static_cast<char>(0xE0u | (cp >> 12)));
    out.push_back(static_cast<char>(0x80u | ((cp >> 6) & 0x3Fu)));
    out.push_back(static_cast<char>(0x80u | (cp & 0x3Fu)));
  } else if (cp <= 0x10FFFFu) {
    out.push_back(static_cast<char>(0xF0u | (cp >> 18)));
    out.push_back(static_cast<char>(0x80u | ((cp >> 12) & 0x3Fu)));
    out.push_back(static_cast<char>(0x80u | ((cp >> 6) & 0x3Fu)));
    out.push_back(static_cast<char>(0x80u | (cp & 0x3Fu)));
  }
}

struct StrictJsonParser {
  const char* p;
  const char* end;
  std::string err;

  void ws() {
    while (p < end && (*p == ' ' || *p == '\t' || *p == '\n' || *p == '\r')) ++p;
  }

  static bool parse_hex4(const char* s, std::uint32_t& out) {
    std::uint32_t cp = 0;
    for (int i = 0; i < 4; ++i) {
      const char h = s[i];
      std::uint32_t v = 0;
      if (h >= '0' && h <= '9') v = static_cast<std::uint32_t>(h - '0');
      else if (h >= 'a' && h <= 'f') v = static_cast<std::uint32_t>(10 + h - 'a');
      else if (h >= 'A' && h <= 'F') v = static_cast<std::uint32_t>(10 + h - 'A');
      else return false;
      cp = (cp << 4) | v;
    }
    out = cp;
    return true;
  }

  bool parse_str(std::string& out) {
    ws();
    if (p >= end || *p != '"') {
      err = "invalid JSON: expected string";
      return false;
    }
    ++p;
    out.clear();
    while (p < end) {
      const unsigned char c = static_cast<unsigned char>(*p++);
      if (c == '"') return true;
      if (c < 0x20u) {
        err = "invalid JSON: unescaped control character in string";
        return false;
      }
      if (c == '\\') {
        if (p >= end) {
          err = "invalid JSON: unterminated escape sequence";
          return false;
        }
        const char e = *p++;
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
            if (p + 4 > end) {
              err = "invalid JSON: incomplete \\u escape";
              return false;
            }
            std::uint32_t cp = 0;
            if (!parse_hex4(p, cp)) {
              err = "invalid JSON: invalid hex in \\u escape";
              return false;
            }
            p += 4;
            if (cp >= 0xD800u && cp <= 0xDBFFu) {
              if (p + 6 <= end && p[0] == '\\' && p[1] == 'u') {
                std::uint32_t low = 0;
                if (parse_hex4(p + 2, low) && low >= 0xDC00u && low <= 0xDFFFu) {
                  p += 6;
                  cp = 0x10000u + (((cp - 0xD800u) << 10) | (low - 0xDC00u));
                }
              }
            }
            append_utf8(out, cp);
            break;
          }
          default:
            err = "invalid JSON: bad escape character";
            return false;
        }
      } else {
        out.push_back(static_cast<char>(c));
      }
    }
    err = "invalid JSON: unterminated string";
    return false;
  }

  bool parse_number(JVal& v) {
    const char* start = p;
    if (p < end && *p == '-') ++p;
    if (p >= end) {
      err = "invalid JSON: incomplete number";
      return false;
    }
    if (*p == '0') {
      ++p;
    } else if (*p >= '1' && *p <= '9') {
      while (p < end && *p >= '0' && *p <= '9') ++p;
    } else {
      err = "invalid JSON: bad number";
      return false;
    }
    if (p < end && *p == '.') {
      ++p;
      if (p >= end || *p < '0' || *p > '9') {
        err = "invalid JSON: bad fractional number";
        return false;
      }
      while (p < end && *p >= '0' && *p <= '9') ++p;
    }
    if (p < end && (*p == 'e' || *p == 'E')) {
      ++p;
      if (p < end && (*p == '+' || *p == '-')) ++p;
      if (p >= end || *p < '0' || *p > '9') {
        err = "invalid JSON: bad exponent";
        return false;
      }
      while (p < end && *p >= '0' && *p <= '9') ++p;
    }
    std::string raw(start, static_cast<std::size_t>(p - start));
    errno = 0;
    char* ep = nullptr;
    const double val = std::strtod(raw.c_str(), &ep);
    if (errno == ERANGE || !std::isfinite(val)) {
      err = "JSON numbers must be finite";
      return false;
    }
    v.kind = JVal::Number;
    v.nval = val;
    v.raw_num = std::move(raw);
    return true;
  }

  bool parse_val(JVal& v, int container_depth) {
    ws();
    if (p >= end) {
      err = "invalid JSON: unexpected end of input";
      return false;
    }
    const char c = *p;
    if (c == '"') {
      v.kind = JVal::String;
      return parse_str(v.sval);
    }
    if (c == '{') {
      const int next_depth = container_depth + 1;
      if (next_depth > kMaxJsonNesting) {
        err = "JSON is nested deeper than 64 levels";
        return false;
      }
      ++p;
      v.kind = JVal::Object;
      ws();
      if (p < end && *p == '}') {
        ++p;
        return true;
      }
      while (p < end) {
        std::string k;
        if (!parse_str(k)) return false;
        ws();
        if (p >= end || *p != ':') {
          err = "invalid JSON: expected ':'";
          return false;
        }
        ++p;
        JVal child;
        if (!parse_val(child, next_depth)) return false;
        // Last key wins if duplicate, preserving position if first seen (Python dict semantics).
        bool replaced = false;
        for (auto& [ek, ev] : v.obj) {
          if (ek == k) {
            ev = std::move(child);
            replaced = true;
            break;
          }
        }
        if (!replaced) v.obj.emplace_back(std::move(k), std::move(child));
        ws();
        if (p < end && *p == ',') {
          ++p;
          continue;
        }
        if (p < end && *p == '}') {
          ++p;
          return true;
        }
        err = "invalid JSON: expected ',' or '}'";
        return false;
      }
      err = "invalid JSON: unterminated object";
      return false;
    }
    if (c == '[') {
      const int next_depth = container_depth + 1;
      if (next_depth > kMaxJsonNesting) {
        err = "JSON is nested deeper than 64 levels";
        return false;
      }
      ++p;
      v.kind = JVal::Array;
      ws();
      if (p < end && *p == ']') {
        ++p;
        return true;
      }
      while (p < end) {
        JVal child;
        if (!parse_val(child, next_depth)) return false;
        v.arr.push_back(std::move(child));
        ws();
        if (p < end && *p == ',') {
          ++p;
          continue;
        }
        if (p < end && *p == ']') {
          ++p;
          return true;
        }
        err = "invalid JSON: expected ',' or ']'";
        return false;
      }
      err = "invalid JSON: unterminated array";
      return false;
    }
    if (p + 4 <= end && std::string_view(p, 4) == "true") {
      p += 4;
      v.kind = JVal::Bool;
      v.bval = true;
      return true;
    }
    if (p + 5 <= end && std::string_view(p, 5) == "false") {
      p += 5;
      v.kind = JVal::Bool;
      v.bval = false;
      return true;
    }
    if (p + 4 <= end && std::string_view(p, 4) == "null") {
      p += 4;
      v.kind = JVal::Null;
      return true;
    }
    if ((p + 3 <= end && std::string_view(p, 3) == "NaN") ||
        (p + 8 <= end && std::string_view(p, 8) == "Infinity") ||
        (p + 9 <= end && std::string_view(p, 9) == "-Infinity")) {
      err = "JSON numbers must be finite";
      return false;
    }
    if (c == '-' || (c >= '0' && c <= '9')) return parse_number(v);
    err = "invalid JSON: unexpected token";
    return false;
  }

  bool parse_root(JVal& out) {
    if (!parse_val(out, 0)) return false;
    ws();
    if (p != end) {
      err = "invalid JSON: trailing characters";
      return false;
    }
    return true;
  }
};

// ── FastAPI-style 422 / 400 error builders ───────────────────────────────────

struct ValidationError {
  std::vector<std::string> loc;  // e.g. {"body", "questions", "q", "criteria"}
  std::string msg;
  std::string type{"value_error"};
};

std::string build_422_body(const std::vector<ValidationError>& errs) {
  std::string s = "{\"detail\":[";
  for (std::size_t i = 0; i < errs.size(); ++i) {
    if (i) s += ",";
    s += "{\"loc\":[";
    for (std::size_t j = 0; j < errs[i].loc.size(); ++j) {
      if (j) s += ",";
      s += json_str(errs[i].loc[j]);
    }
    s += "],\"msg\":" + json_str(errs[i].msg) + ",\"type\":" + json_str(errs[i].type) + "}";
  }
  s += "]}";
  return s;
}

std::string build_422_single(std::vector<std::string> loc, std::string msg,
                             std::string type = "value_error") {
  return build_422_body({ValidationError{std::move(loc), std::move(msg), std::move(type)}});
}

std::string build_detail_str(std::string_view msg) { return "{\"detail\":" + json_str(msg) + "}"; }

bool is_text_or_struct(const JVal& v) noexcept {
  return v.kind == JVal::String || v.kind == JVal::Object || v.kind == JVal::Array ||
         v.kind == JVal::Null;
}

// ── Gzip decompression with strict output cap ────────────────────────────────

enum class DecompressStatus { Ok, TooLarge, Invalid };

DecompressStatus gunzip_bounded(const std::string& compressed, std::size_t max_bytes,
                                std::string& out) {
#if defined(GLITTER_HAS_ZLIB) && GLITTER_HAS_ZLIB
  z_stream zs{};
  if (inflateInit2(&zs, 16 + MAX_WBITS) != Z_OK) return DecompressStatus::Invalid;
  zs.next_in = reinterpret_cast<Bytef*>(const_cast<char*>(compressed.data()));
  zs.avail_in = static_cast<uInt>(compressed.size());
  out.clear();
  char buf[16384];
  int rc = Z_OK;
  while (rc == Z_OK) {
    zs.next_out = reinterpret_cast<Bytef*>(buf);
    zs.avail_out = static_cast<uInt>(sizeof(buf));
    rc = inflate(&zs, Z_NO_FLUSH);
    const std::size_t produced = sizeof(buf) - zs.avail_out;
    if (out.size() + produced > max_bytes) {
      inflateEnd(&zs);
      return DecompressStatus::TooLarge;
    }
    if (produced > 0) out.append(buf, produced);
  }
  const bool trailing = (zs.avail_in != 0);
  inflateEnd(&zs);
  if (rc != Z_STREAM_END || trailing) return DecompressStatus::Invalid;
  return DecompressStatus::Ok;
#else
  (void)compressed;
  (void)max_bytes;
  (void)out;
  return DecompressStatus::Invalid;
#endif
}

// ── Socket I/O & HTTP/1.1 framing ────────────────────────────────────────────

bool send_all(int fd, const char* data, std::size_t len) {
  std::size_t sent = 0;
  while (sent < len) {
#ifdef MSG_NOSIGNAL
    const ssize_t n = ::send(fd, data + sent, len - sent, MSG_NOSIGNAL);
#else
    const ssize_t n = ::send(fd, data + sent, len - sent, 0);
#endif
    if (n < 0) {
      if (errno == EINTR) continue;
      return false;
    }
    if (n == 0) return false;
    sent += static_cast<std::size_t>(n);
  }
  return true;
}

const char* reason_phrase(int code) noexcept {
  switch (code) {
    case 200: return "OK";
    case 400: return "Bad Request";
    case 401: return "Unauthorized";
    case 404: return "Not Found";
    case 405: return "Method Not Allowed";
    case 411: return "Length Required";
    case 413: return "Payload Too Large";
    case 415: return "Unsupported Media Type";
    case 422: return "Unprocessable Entity";
    case 500: return "Internal Server Error";
    case 529: return "Service Overloaded";
    default: return "Error";
  }
}

struct HttpRequest {
  std::string method;
  std::string path;
  std::string version;
  std::unordered_map<std::string, std::string> headers;  // lowercased key; duplicates comma-joined
  std::string body;
  bool keep_alive{true};
};

struct HttpResponse {
  int status{200};
  std::vector<std::pair<std::string, std::string>> extra_headers;
  std::string body;
};

bool write_http_response(int fd, const HttpResponse& resp, bool keep_alive) {
  std::string wire;
  wire.reserve(resp.body.size() + 512);
  wire += "HTTP/1.1 ";
  wire += std::to_string(resp.status);
  wire += " ";
  wire += reason_phrase(resp.status);
  wire += "\r\nContent-Type: application/json\r\nContent-Length: ";
  wire += std::to_string(resp.body.size());
  wire += "\r\nConnection: ";
  wire += keep_alive ? "keep-alive" : "close";
  wire += "\r\n";
  for (const auto& [k, v] : resp.extra_headers) {
    wire += k;
    wire += ": ";
    wire += v;
    wire += "\r\n";
  }
  wire += "\r\n";
  wire += resp.body;
  return send_all(fd, wire.data(), wire.size());
}

enum class ReadReqResult { Ok, Closed, BadRequest, LengthRequired, PayloadTooLarge };

ReadReqResult read_http_request(int fd, std::string& carry, std::size_t max_body_bytes,
                                HttpRequest& req) {
  req = HttpRequest{};
  constexpr std::size_t kMaxHeaderBytes = 64 * 1024;
  std::size_t hdr_end = std::string::npos;
  char buf[8192];

  while ((hdr_end = carry.find("\r\n\r\n")) == std::string::npos) {
    if (carry.size() > kMaxHeaderBytes) return ReadReqResult::BadRequest;
    const ssize_t n = ::recv(fd, buf, sizeof(buf), 0);
    if (n < 0) {
      if (errno == EINTR) continue;
      return ReadReqResult::Closed;
    }
    if (n == 0) return ReadReqResult::Closed;
    carry.append(buf, static_cast<std::size_t>(n));
  }

  const std::string_view hdr_block(carry.data(), hdr_end);
  const std::size_t first_crlf = hdr_block.find("\r\n");
  const std::string_view req_line =
      (first_crlf == std::string_view::npos) ? hdr_block : hdr_block.substr(0, first_crlf);

  // Parse "METHOD PATH HTTP/1.x"
  const std::size_t sp1 = req_line.find(' ');
  if (sp1 == std::string_view::npos) return ReadReqResult::BadRequest;
  const std::size_t sp2 = req_line.find(' ', sp1 + 1);
  if (sp2 == std::string_view::npos) return ReadReqResult::BadRequest;
  req.method = std::string(req_line.substr(0, sp1));
  std::string_view raw_target = req_line.substr(sp1 + 1, sp2 - sp1 - 1);
  const std::size_t qpos = raw_target.find('?');
  req.path = std::string(qpos == std::string_view::npos ? raw_target : raw_target.substr(0, qpos));
  req.version = std::string(req_line.substr(sp2 + 1));

  if (first_crlf != std::string_view::npos) {
    std::size_t pos = first_crlf + 2;
    while (pos < hdr_block.size()) {
      std::size_t nl = hdr_block.find("\r\n", pos);
      if (nl == std::string_view::npos) nl = hdr_block.size();
      const std::string_view line = hdr_block.substr(pos, nl - pos);
      const std::size_t colon = line.find(':');
      if (colon != std::string_view::npos) {
        const std::string key = to_lower_ascii(trim_ws(line.substr(0, colon)));
        const std::string val(trim_ws(line.substr(colon + 1)));
        auto it = req.headers.find(key);
        if (it == req.headers.end()) {
          req.headers.emplace(key, val);
        } else {
          it->second += ", " + val;
        }
      }
      pos = nl + 2;
    }
  }

  const auto conn_it = req.headers.find("connection");
  if (req.version == "HTTP/1.0") {
    req.keep_alive = (conn_it != req.headers.end() && to_lower_ascii(conn_it->second).find("keep-alive") != std::string::npos);
  } else {
    req.keep_alive = !(conn_it != req.headers.end() && to_lower_ascii(conn_it->second).find("close") != std::string::npos);
  }

  const std::size_t body_start = hdr_end + 4;
  std::size_t content_len = 0;
  const auto cl_it = req.headers.find("content-length");
  if (cl_it != req.headers.end()) {
    const std::string_view cl_sv = trim_ws(cl_it->second);
    if (cl_sv.empty()) return ReadReqResult::BadRequest;
    std::size_t val = 0;
    for (char c : cl_sv) {
      if (c < '0' || c > '9') return ReadReqResult::BadRequest;
      if (val > (max_body_bytes + 1024) / 10 + 1) {
        // Overflow / too large
        carry.clear();
        return ReadReqResult::PayloadTooLarge;
      }
      val = val * 10u + static_cast<std::size_t>(c - '0');
    }
    content_len = val;
  } else if (req.method == "POST" || req.method == "PUT") {
    carry.erase(0, body_start);
    return ReadReqResult::LengthRequired;
  }

  if (content_len > max_body_bytes) {
    carry.clear();
    return ReadReqResult::PayloadTooLarge;
  }

  const std::size_t total_needed = body_start + content_len;
  while (carry.size() < total_needed) {
    const ssize_t n = ::recv(fd, buf, sizeof(buf), 0);
    if (n < 0) {
      if (errno == EINTR) continue;
      return ReadReqResult::Closed;
    }
    if (n == 0) return ReadReqResult::Closed;
    carry.append(buf, static_cast<std::size_t>(n));
  }

  req.body.assign(carry.data() + body_start, content_len);
  carry.erase(0, total_needed);
  return ReadReqResult::Ok;
}

// ── Knowledge Library & Server Runtime ───────────────────────────────────────

struct KnowledgeDoc {
  std::string name;
  std::string text;
  std::uint32_t pack_tokens{0};
  std::string pack_status;
};

class ConcurrencyGate {
 public:
  explicit ConcurrencyGate(std::uint32_t limit) : avail_(limit) {}

  bool try_acquire() noexcept {
    std::uint32_t cur = avail_.load(std::memory_order_acquire);
    while (cur > 0) {
      if (avail_.compare_exchange_weak(cur, cur - 1, std::memory_order_acq_rel,
                                       std::memory_order_acquire)) {
        return true;
      }
    }
    return false;
  }

  void release() noexcept { avail_.fetch_add(1, std::memory_order_release); }

 private:
  std::atomic<std::uint32_t> avail_;
};

struct GateGuard {
  ConcurrencyGate* gate{nullptr};
  ~GateGuard() {
    if (gate) gate->release();
  }
};

class SparkScoreServer {
 public:
  SparkScoreServer(const HttpServerConfig& cfg, SparkScoreEngine& engine, void* stream)
      : cfg_(cfg), engine_(engine), stream_(stream), gate_(cfg.max_concurrent) {
    accepted_models_.insert(cfg_.model_id);
    for (const auto& a : cfg_.aliases) {
      if (!a.empty()) accepted_models_.insert(a);
    }
  }

  /// Register a knowledge document and synchronously warm its pack.
  bool register_knowledge(const std::string& name, const std::string& text, KnowledgeDoc& out,
                          int& http_status, std::string& err_body) {
    if (!valid_knowledge_name(name)) {
      http_status = 422;
      err_body = build_422_single(
          {"path", "name"}, "knowledge name must match ^[A-Za-z0-9][A-Za-z0-9._-]{0,63}$");
      return false;
    }
    if (trim_ws(text).empty()) {
      http_status = 422;
      err_body = build_422_single({"body", "text"}, "knowledge text must be a nonempty string");
      return false;
    }
    {
      std::lock_guard<std::mutex> lk(kn_mu_);
      if (docs_.find(name) == docs_.end() && docs_.size() >= kMaxKnowledgeDocs) {
        http_status = 422;
        err_body = build_422_single({"path", "name"},
                                    "knowledge library holds at most 64 documents");
        return false;
      }
    }

    // Warm the pack by scoring one dummy question with this knowledge document.
    SystemOneRequest warm;
    warm.model = cfg_.model_id;
    warm.state = "(warm-up)";
    warm.knowledge = text;
    warm.temperature = cfg_.temperature;
    warm.per_question_context = cfg_.per_question_context;
    warm.per_request_context = cfg_.per_request_context;
    SystemOneQuestion wq;
    wq.name = "warm";
    wq.type = "noul";
    wq.instructions = "Warm up knowledge pack.";
    wq.option_keys = {"false", "true"};
    wq.option_texts = {"No / false", "Yes / true"};
    warm.questions.push_back(std::move(wq));

    SystemOneResult wr;
    std::string err;
    if (!engine_.score_systemone(warm, wr, stream_, &err)) {
      if (wr.error_status == 422) {
        http_status = 422;
        err_body = build_422_single({"body", "text"}, err);
      } else if (wr.error_status == 400) {
        http_status = 400;
        err_body = "{\"detail\":{\"type\":" + json_str(wr.error_type) +
                   ",\"msg\":" + json_str(err) + "}}";
      } else {
        http_status = 500;
        err_body = build_detail_str("internal error: " + err);
      }
      return false;
    }

    KnowledgeDoc doc;
    doc.name = name;
    doc.text = text;
    doc.pack_tokens = wr.pack_tokens;
    doc.pack_status = wr.pack_status.empty() ? "off" : wr.pack_status;
    {
      std::lock_guard<std::mutex> lk(kn_mu_);
      docs_[name] = doc;
    }
    out = std::move(doc);
    http_status = 200;
    return true;
  }

  bool load_startup_knowledge(std::string* err_out) {
    std::vector<std::pair<std::string, std::string>> to_load;
    if (!cfg_.knowledge_dir.empty() && std::filesystem::is_directory(cfg_.knowledge_dir)) {
      std::vector<std::filesystem::path> files;
      for (const auto& entry : std::filesystem::directory_iterator(cfg_.knowledge_dir)) {
        if (!entry.is_regular_file()) continue;
        const std::string ext = to_lower_ascii(entry.path().extension().string());
        if (ext == ".md" || ext == ".txt") files.push_back(entry.path());
      }
      std::sort(files.begin(), files.end());
      for (const auto& p : files) {
        to_load.emplace_back(p.stem().string(), p.string());
      }
    }
    for (const auto& spec : cfg_.knowledge_specs) {
      const std::size_t eq = spec.find('=');
      if (eq == std::string::npos || eq == 0 || eq + 1 >= spec.size()) {
        if (err_out) *err_out = "invalid --knowledge spec (expected NAME=PATH): " + spec;
        return false;
      }
      to_load.emplace_back(spec.substr(0, eq), spec.substr(eq + 1));
    }
    for (const auto& [name, path] : to_load) {
      std::ifstream f(path, std::ios::binary);
      if (!f) {
        if (err_out) *err_out = "cannot read knowledge file: " + path;
        return false;
      }
      std::ostringstream oss;
      oss << f.rdbuf();
      KnowledgeDoc doc;
      int st = 0;
      std::string ebody;
      if (!register_knowledge(name, oss.str(), doc, st, ebody)) {
        if (err_out) *err_out = "failed to load knowledge '" + name + "': " + ebody;
        return false;
      }
      if (!cfg_.quiet) {
        std::fprintf(stderr, "[glitter-sparkscore] knowledge '%s': %zu chars, %u pack tokens (%s)\n",
                     doc.name.c_str(), doc.text.size(), doc.pack_tokens, doc.pack_status.c_str());
      }
    }
    return true;
  }

  HttpResponse dispatch(const HttpRequest& req) {
    // 1. Health check requires no auth.
    if (req.method == "GET" && req.path == "/health") {
      return HttpResponse{200, {}, "{\"status\":\"ok\"}"};
    }

    // 2. Bearer authentication (constant-time) on all other routes.
    if (!cfg_.api_key.empty()) {
      const auto it = req.headers.find("authorization");
      bool ok = false;
      if (it != req.headers.end()) {
        std::string_view auth = trim_ws(it->second);
        if (auth.size() > 7 && to_lower_ascii(auth.substr(0, 7)) == "bearer ") {
          ok = constant_time_eq(auth.substr(7), cfg_.api_key);
        }
      }
      if (!ok) return HttpResponse{401, {}, build_detail_str("Unauthorized")};
    }

    // 3. Static GET routes
    if (req.method == "GET" && req.path == "/v1/models") return handle_models();
    if (req.method == "GET" && req.path == "/v1/limits") return handle_limits();
    if (req.method == "GET" && req.path == "/v1/knowledge") return handle_list_knowledge();

    // 4. Named knowledge PUT / DELETE
    constexpr std::string_view kKnPrefix = "/v1/knowledge/";
    if (req.path.size() > kKnPrefix.size() &&
        std::string_view(req.path).substr(0, kKnPrefix.size()) == kKnPrefix) {
      const std::string name = req.path.substr(kKnPrefix.size());
      if (name.find('/') != std::string::npos) {
        return HttpResponse{404, {}, build_detail_str("Not Found")};
      }
      if (req.method == "PUT") return handle_put_knowledge(req, name);
      if (req.method == "DELETE") return handle_delete_knowledge(name);
      return HttpResponse{405, {}, build_detail_str("Method Not Allowed")};
    }

    // 5. Scoring POST routes
    if (req.method == "POST" && req.path == "/v1/systemone") return handle_systemone(req);
    if (req.method == "POST" && req.path == "/v1/score") return handle_score(req);

    return HttpResponse{404, {}, build_detail_str("Not Found")};
  }

 private:
  bool decode_json_body(const HttpRequest& req, JVal& root, HttpResponse& err_resp) {
    std::string raw_body;
    const std::string* body_ptr = &req.body;

    // Content-Encoding validation (single encoding only: identity | gzip | x-gzip)
    const auto ce_it = req.headers.find("content-encoding");
    if (ce_it != req.headers.end()) {
      const std::string ce = to_lower_ascii(trim_ws(ce_it->second));
      if (ce.empty() || ce == "identity") {
        // passthrough
      } else if (ce == "gzip" || ce == "x-gzip") {
        const auto ds = gunzip_bounded(req.body, cfg_.max_body_bytes, raw_body);
        if (ds == DecompressStatus::TooLarge) {
          err_resp = HttpResponse{413, {}, build_detail_str("decompressed body exceeds max_body_bytes")};
          return false;
        }
        if (ds == DecompressStatus::Invalid) {
          err_resp = HttpResponse{400, {}, build_detail_str("invalid gzip request body")};
          return false;
        }
        body_ptr = &raw_body;
      } else {
        err_resp = HttpResponse{
            415, {}, build_detail_str("unsupported Content-Encoding: " + ce_it->second)};
        return false;
      }
    }

    // Reject UTF-8 BOM
    if (body_ptr->size() >= 3 &&
        static_cast<unsigned char>((*body_ptr)[0]) == 0xEFu &&
        static_cast<unsigned char>((*body_ptr)[1]) == 0xBBu &&
        static_cast<unsigned char>((*body_ptr)[2]) == 0xBFu) {
      err_resp = HttpResponse{400, {}, build_detail_str("UTF-8 byte order mark (BOM) is not allowed")};
      return false;
    }

    // Validate strict UTF-8
    if (!is_valid_utf8(*body_ptr)) {
      err_resp = HttpResponse{400, {}, build_detail_str("request body is not valid UTF-8")};
      return false;
    }

    StrictJsonParser jp{body_ptr->data(), body_ptr->data() + body_ptr->size(), {}};
    if (!jp.parse_root(root)) {
      err_resp = HttpResponse{400, {}, build_detail_str(jp.err)};
      return false;
    }
    return true;
  }

  HttpResponse handle_models() {
    std::vector<std::string> names;
    names.push_back(cfg_.model_id);
    for (const auto& a : cfg_.aliases) {
      if (!a.empty() && a != cfg_.model_id) names.push_back(a);
    }
    const std::string desc =
        "SparkScore: native Glitter SM121 engine (d3-ultra" +
        std::string(cfg_.use_w4a8 ? ", w4a8" : ", w4a4") +
        std::string(engine_.has_vision() ? ", vision" : "") + ")";
    std::string out = "{\"models\":[";
    for (std::size_t i = 0; i < names.size(); ++i) {
      if (i) out += ",";
      out += "{\"name\":" + json_str(names[i]) + ",\"description\":" + json_str(desc) +
             ",\"release_date\":" + json_str(kReleaseDate) + "}";
    }
    out += "]}";
    return HttpResponse{200, {}, std::move(out)};
  }

  HttpResponse handle_limits() {
    std::ostringstream oss;
    oss << "{\"max_choice_options\":" << kMaxChoiceOptions
        << ",\"max_score_levels\":" << kMaxScoreLevels
        << ",\"max_body_bytes\":" << cfg_.max_body_bytes
        << ",\"per_question_context\":" << cfg_.per_question_context
        << ",\"per_request_context\":" << cfg_.per_request_context
        << ",\"max_concurrent_requests\":" << cfg_.max_concurrent << "}";
    return HttpResponse{200, {}, oss.str()};
  }

  HttpResponse handle_list_knowledge() {
    std::lock_guard<std::mutex> lk(kn_mu_);
    std::string out = "{\"knowledge\":[";
    bool first = true;
    for (const auto& [name, doc] : docs_) {
      if (!first) out += ",";
      first = false;
      out += "{\"name\":" + json_str(doc.name) + ",\"chars\":" + std::to_string(doc.text.size()) +
             ",\"pack_tokens\":" + std::to_string(doc.pack_tokens) +
             ",\"pack\":" + json_str(doc.pack_status) + "}";
    }
    out += "]}";
    return HttpResponse{200, {}, std::move(out)};
  }

  HttpResponse handle_put_knowledge(const HttpRequest& req, const std::string& name) {
    JVal root;
    HttpResponse err_resp;
    if (!decode_json_body(req, root, err_resp)) return err_resp;
    if (root.kind != JVal::Object) {
      return HttpResponse{422, {}, build_422_single({"body"}, "request body must be a JSON object")};
    }
    const JVal* tv = root.get("text");
    if (!tv || tv->kind != JVal::String) {
      return HttpResponse{422, {},
                          build_422_single({"body", "text"}, "Field required (string)", "missing")};
    }
    KnowledgeDoc doc;
    int st = 200;
    std::string ebody;
    if (!register_knowledge(name, tv->sval, doc, st, ebody)) {
      return HttpResponse{st, {}, std::move(ebody)};
    }
    std::ostringstream oss;
    oss << "{\"name\":" << json_str(doc.name) << ",\"chars\":" << doc.text.size()
        << ",\"pack_tokens\":" << doc.pack_tokens << ",\"pack\":" << json_str(doc.pack_status)
        << "}";
    return HttpResponse{200, {}, oss.str()};
  }

  HttpResponse handle_delete_knowledge(const std::string& name) {
    std::lock_guard<std::mutex> lk(kn_mu_);
    auto it = docs_.find(name);
    if (it == docs_.end()) {
      return HttpResponse{404, {}, build_detail_str("no knowledge named '" + name + "'")};
    }
    docs_.erase(it);
    return HttpResponse{200, {}, "{\"deleted\":" + json_str(name) + "}"};
  }

  HttpResponse handle_score(const HttpRequest& req) {
    if (!gate_.try_acquire()) {
      return HttpResponse{529, {{"Retry-After", "1"}}, build_detail_str("server at capacity")};
    }
    GateGuard gg{&gate_};

    JVal root;
    HttpResponse err_resp;
    if (!decode_json_body(req, root, err_resp)) return err_resp;
    if (root.kind != JVal::Object) {
      return HttpResponse{422, {}, build_422_single({"body"}, "request body must be a JSON object")};
    }

    ScoreBatchRequest sreq;
    const bool has_pack = (root.get("pack") != nullptr && root.get("pack")->kind != JVal::Null);
    const bool has_pack_id =
        (root.get("pack_id") != nullptr && root.get("pack_id")->kind != JVal::Null);
    if ((has_pack || has_pack_id) && !engine_.pack_store().enabled()) {
      return HttpResponse{
          422, {},
          "{\"error\":{\"message\":\"pack: knowledge packs are off on this server (start it with --packs N)\"}}"};
    }
    if (const auto* pk = root.get("pack"); pk && pk->kind == JVal::Array) {
      sreq.pack_tokens.reserve(pk->arr.size());
      for (const auto& x : pk->arr) {
        if (x.kind != JVal::Number || x.nval < 0.0) {
          return HttpResponse{422, {}, build_422_single({"body", "pack"}, "token ids must be non-negative integers")};
        }
        sreq.pack_tokens.push_back(static_cast<std::uint32_t>(x.nval));
      }
    }
    if (const auto* pid = root.get("pack_id"); pid && pid->kind == JVal::String) {
      sreq.pack_id = pid->sval;
    }
    if (const auto* p = root.get("prefix"); p && p->kind == JVal::Array) {
      sreq.prefix.reserve(p->arr.size());
      for (const auto& x : p->arr) {
        if (x.kind != JVal::Number || x.nval < 0.0) {
          return HttpResponse{422, {}, build_422_single({"body", "prefix"}, "token ids must be non-negative integers")};
        }
        sreq.prefix.push_back(static_cast<std::uint32_t>(x.nval));
      }
    }
    if (const auto* brs = root.get("branches"); brs && brs->kind == JVal::Array) {
      sreq.branches.reserve(brs->arr.size());
      for (const auto& b : brs->arr) {
        if (b.kind != JVal::Array) {
          return HttpResponse{422, {}, build_422_single({"body", "branches"}, "each branch must be an array of token ids")};
        }
        std::vector<std::uint32_t> toks;
        toks.reserve(b.arr.size());
        for (const auto& x : b.arr) {
          if (x.kind != JVal::Number || x.nval < 0.0) {
            return HttpResponse{422, {}, build_422_single({"body", "branches"}, "token ids must be non-negative integers")};
          }
          toks.push_back(static_cast<std::uint32_t>(x.nval));
        }
        sreq.branches.push_back(std::move(toks));
      }
    } else {
      return HttpResponse{422, {}, build_422_single({"body", "branches"}, "Field required", "missing")};
    }

    if (const auto* opts = root.get("options"); opts && opts->kind == JVal::Array) {
      if (!opts->arr.empty() && opts->arr[0].kind == JVal::Array) {
        for (const auto& row : opts->arr) {
          std::vector<std::uint32_t> o;
          o.reserve(row.arr.size());
          for (const auto& x : row.arr) o.push_back(static_cast<std::uint32_t>(x.nval));
          sreq.options_per_branch.push_back(std::move(o));
        }
      } else {
        std::vector<std::uint32_t> shared;
        shared.reserve(opts->arr.size());
        for (const auto& x : opts->arr) shared.push_back(static_cast<std::uint32_t>(x.nval));
        sreq.options_per_branch.assign(sreq.branches.size(), shared);
      }
    } else {
      return HttpResponse{422, {}, build_422_single({"body", "options"}, "Field required", "missing")};
    }

    if (const auto* att = root.get("attention"); att && att->kind == JVal::String) {
      sreq.prefix_bidir = (att->sval != "causal");
    }
    if (const auto* rem = root.get("remember"); rem && rem->kind == JVal::Bool) {
      sreq.remember = rem->bval;
    }
    if (const auto* imgs = root.get("images"); imgs && imgs->kind == JVal::Array && !imgs->arr.empty()) {
      if (!engine_.has_vision()) {
        return HttpResponse{422, {}, build_422_single({"body", "images"}, "vision weights are not loaded on this model")};
      }
      if (imgs->arr.size() > engine_.vision_config().max_images) {
        return HttpResponse{422, {}, build_422_single({"body", "images"}, "at most 8 images per request")};
      }
      for (std::size_t idx = 0; idx < imgs->arr.size(); ++idx) {
        const auto& im = imgs->arr[idx];
        std::vector<std::uint8_t> raw;
        std::string fmt, err;
        if (im.kind == JVal::String) {
          if (!parse_image_data_url(im.sval, raw, fmt, engine_.vision_config().max_image_bytes, &err)) {
            return HttpResponse{422, {}, build_422_single({"body", "images", std::to_string(idx)}, err)};
          }
        } else if (im.kind == JVal::Object) {
          const auto* b64 = im.get("data_base64");
          const auto* f = im.get("format");
          if (!b64 || b64->kind != JVal::String) {
            return HttpResponse{422, {}, build_422_single({"body", "images", std::to_string(idx)}, "missing data_base64")};
          }
          if (!decode_base64_strict(b64->sval, raw, engine_.vision_config().max_image_bytes, &err)) {
            return HttpResponse{422, {}, build_422_single({"body", "images", std::to_string(idx)}, err)};
          }
          if (f && f->kind == JVal::String) fmt = f->sval;
        } else {
          return HttpResponse{422, {}, build_422_single({"body", "images", std::to_string(idx)}, "invalid image entry")};
        }
        DecodedImage dec;
        if (!decode_score_image(raw.data(), raw.size(), fmt, engine_.vision_config(), dec, &err)) {
          return HttpResponse{422, {}, build_422_single({"body", "images", std::to_string(idx)}, err)};
        }
        sreq.images.push_back(std::move(dec));
      }
    }

    ScoreBatchResult out;
    std::string err;
    if (!engine_.score_tokens(sreq, out, stream_, &err)) {
      if (out.pack_not_found) {
        return HttpResponse{404, {}, "{\"error\":{\"message\":" + json_str(err) + "}}"};
      }
      return HttpResponse{500, {}, build_detail_str("internal error: " + err)};
    }

    std::ostringstream oss;
    oss << std::setprecision(9);
    oss << "{\"probs\":[";
    for (std::size_t i = 0; i < out.probs.size(); ++i) {
      if (i) oss << ",";
      oss << "[";
      for (std::size_t j = 0; j < out.probs[i].size(); ++j) {
        if (j) oss << ",";
        oss << out.probs[i][j];
      }
      oss << "]";
    }
    oss << "],\"logits\":[";
    for (std::size_t i = 0; i < out.logits.size(); ++i) {
      if (i) oss << ",";
      oss << "[";
      for (std::size_t j = 0; j < out.logits[i].size(); ++j) {
        if (j) oss << ",";
        oss << out.logits[i][j];
      }
      oss << "]";
    }
    oss << "],\"engine_us\":" << static_cast<std::uint64_t>(out.engine_ms * 1000.0)
        << ",\"batched\":" << out.batched << ",\"passes\":" << out.passes
        << ",\"total_tokens\":" << out.total_tokens;
    if (!out.pack_status.empty()) oss << ",\"pack\":" << json_str(out.pack_status);
    if (!out.pack_id.empty()) oss << ",\"pack_id\":" << json_str(out.pack_id);
    if (out.pack_tokens > 0) oss << ",\"pack_tokens\":" << out.pack_tokens;
    oss << "}";
    return HttpResponse{200, {}, oss.str()};
  }

  HttpResponse handle_systemone(const HttpRequest& req) {
    if (!gate_.try_acquire()) {
      return HttpResponse{529, {{"Retry-After", "1"}}, build_detail_str("server at capacity")};
    }
    GateGuard gg{&gate_};

    JVal root;
    HttpResponse err_resp;
    if (!decode_json_body(req, root, err_resp)) return err_resp;
    if (root.kind != JVal::Object) {
      return HttpResponse{422, {}, build_422_single({"body"}, "request body must be a JSON object")};
    }

    std::vector<ValidationError> errs;

    // model
    const JVal* mv = root.get("model");
    if (!mv) {
      errs.push_back({{"body", "model"}, "Field required", "missing"});
    } else if (mv->kind != JVal::String) {
      errs.push_back({{"body", "model"}, "Input should be a valid string", "string_type"});
    } else if (accepted_models_.find(mv->sval) == accepted_models_.end()) {
      errs.push_back({{"body", "model"}, "unknown model: " + mv->sval, "value_error"});
    }

    // state
    const JVal* stv = root.get("state");
    if (!stv) {
      errs.push_back({{"body", "state"}, "Field required", "missing"});
    } else if (stv->kind != JVal::String && stv->kind != JVal::Object && stv->kind != JVal::Array) {
      errs.push_back({{"body", "state"}, "state must be a string, object or array", "value_error"});
    }

    // assets (refused)
    if (const JVal* av = root.get("assets"); av && av->kind != JVal::Null) {
      errs.push_back({{"body", "assets"}, "assets are not supported; send images instead", "value_error"});
    }

    // remember
    bool remember = true;
    if (const JVal* rv = root.get("remember"); rv && rv->kind != JVal::Null) {
      if (rv->kind != JVal::Bool) {
        errs.push_back({{"body", "remember"}, "remember must be a boolean", "bool_type"});
      } else {
        remember = rv->bval;
      }
    }

    // knowledge / knowledge_name
    std::string knowledge_text;
    const JVal* knv = root.get("knowledge");
    const JVal* knn = root.get("knowledge_name");
    const bool has_kn = (knv != nullptr && knv->kind != JVal::Null);
    const bool has_knn = (knn != nullptr && knn->kind != JVal::Null);
    if (has_kn && has_knn) {
      errs.push_back({{"body", "knowledge_name"},
                      "send knowledge or knowledge_name, not both", "value_error"});
    } else if (has_kn) {
      if (knv->kind != JVal::String || trim_ws(knv->sval).empty()) {
        errs.push_back({{"body", "knowledge"}, "knowledge must be a nonempty string", "value_error"});
      } else {
        knowledge_text = knv->sval;
      }
    } else if (has_knn) {
      if (knn->kind != JVal::String) {
        errs.push_back({{"body", "knowledge_name"}, "knowledge_name must be a string", "string_type"});
      } else {
        std::lock_guard<std::mutex> lk(kn_mu_);
        auto it = docs_.find(knn->sval);
        if (it == docs_.end()) {
          errs.push_back({{"body", "knowledge_name"},
                          "no knowledge named '" + knn->sval + "'", "value_error"});
        } else {
          knowledge_text = it->second.text;
        }
      }
    }

    // images
    std::vector<DecodedImage> decoded_images;
    if (const JVal* imv = root.get("images"); imv && imv->kind != JVal::Null) {
      if (imv->kind != JVal::Array) {
        errs.push_back({{"body", "images"}, "images must be an array of data URLs", "list_type"});
      } else if (!imv->arr.empty()) {
        if (!engine_.has_vision()) {
          errs.push_back({{"body", "images"}, "vision is not loaded on this server", "value_error"});
        } else if (imv->arr.size() > engine_.vision_config().max_images) {
          errs.push_back({{"body", "images"}, "at most 8 images per request", "value_error"});
        } else if (!knowledge_text.empty()) {
          errs.push_back({{"body", "images"}, "images cannot be combined with knowledge in one request", "value_error"});
        } else {
          decoded_images.reserve(imv->arr.size());
          for (std::size_t idx = 0; idx < imv->arr.size(); ++idx) {
            const auto& item = imv->arr[idx];
            if (item.kind != JVal::String) {
              errs.push_back({{"body", "images", std::to_string(idx)},
                              "each image must be a data URL string", "string_type"});
              continue;
            }
            std::vector<std::uint8_t> raw;
            std::string fmt, err;
            if (!parse_image_data_url(item.sval, raw, fmt, engine_.vision_config().max_image_bytes,
                                      &err)) {
              errs.push_back({{"body", "images", std::to_string(idx)}, err, "value_error"});
              continue;
            }
            DecodedImage dec;
            if (!decode_score_image(raw.data(), raw.size(), fmt, engine_.vision_config(), dec,
                                    &err)) {
              errs.push_back({{"body", "images", std::to_string(idx)}, err, "value_error"});
              continue;
            }
            decoded_images.push_back(std::move(dec));
          }
        }
      }
    }

    // questions
    const JVal* qsv = root.get("questions");
    std::vector<SystemOneQuestion> parsed_qs;
    if (!qsv) {
      errs.push_back({{"body", "questions"}, "Field required", "missing"});
    } else if (qsv->kind != JVal::Object) {
      errs.push_back({{"body", "questions"}, "questions must be an object", "dict_type"});
    } else if (qsv->obj.empty()) {
      errs.push_back({{"body", "questions"}, "at least 1 question is required", "value_error"});
    } else if (qsv->obj.size() > kMaxQuestions) {
      errs.push_back({{"body", "questions"}, "at most 256 questions per request", "value_error"});
    } else {
      parsed_qs.reserve(qsv->obj.size());
      for (const auto& [qname, qv] : qsv->obj) {
        if (qv.kind != JVal::Object) {
          errs.push_back({{"body", "questions", qname}, "question must be an object", "dict_type"});
          continue;
        }
        const JVal* tv = qv.get("type");
        if (!tv || tv->kind != JVal::String) {
          errs.push_back({{"body", "questions", qname, "type"}, "Field required", "missing"});
          continue;
        }
        const std::string& qtype = tv->sval;
        if (qtype == "box") {
          errs.push_back({{"body", "questions", qname, "type"},
                          "vision box questions are not supported", "value_error"});
          continue;
        }
        if (qtype != "noul" && qtype != "choice" && qtype != "score") {
          errs.push_back({{"body", "questions", qname, "type"},
                          "type must be 'noul', 'choice', or 'score'", "literal_error"});
          continue;
        }

        SystemOneQuestion q;
        q.name = qname;
        q.type = qtype;

        if (const JVal* ins = qv.get("instructions")) {
          if (!is_text_or_struct(*ins)) {
            errs.push_back({{"body", "questions", qname, "instructions"},
                            "instructions must be a string, object, array, or null", "value_error"});
            continue;
          }
          q.instructions = ins->describe();
        }

        const JVal* crit = qv.get("criteria");
        if (qtype == "noul") {
          std::string f_desc = "No / false";
          std::string t_desc = "Yes / true";
          if (crit && crit->kind != JVal::Null) {
            if (crit->kind != JVal::Object) {
              errs.push_back({{"body", "questions", qname, "criteria"},
                              "noul criteria must be an object", "dict_type"});
              continue;
            }
            bool bad = false;
            if (const JVal* fv = crit->get("false")) {
              if (!is_text_or_struct(*fv)) {
                errs.push_back({{"body", "questions", qname, "criteria", "false"},
                                "criterion must be string, object, array, or null", "value_error"});
                bad = true;
              } else {
                const std::string d = fv->describe();
                if (!d.empty()) f_desc = d;
              }
            }
            if (const JVal* tv2 = crit->get("true")) {
              if (!is_text_or_struct(*tv2)) {
                errs.push_back({{"body", "questions", qname, "criteria", "true"},
                                "criterion must be string, object, array, or null", "value_error"});
                bad = true;
              } else {
                const std::string d = tv2->describe();
                if (!d.empty()) t_desc = d;
              }
            }
            if (bad) continue;
          }
          q.option_keys = {"false", "true"};
          q.option_texts = {f_desc, t_desc};
        } else if (qtype == "choice") {
          if (!crit) {
            errs.push_back({{"body", "questions", qname, "criteria"}, "Field required", "missing"});
            continue;
          }
          if (crit->kind != JVal::Object) {
            errs.push_back({{"body", "questions", qname, "criteria"},
                            "choice criteria must be an object", "dict_type"});
            continue;
          }
          if (crit->obj.empty() || crit->obj.size() > kMaxChoiceOptions) {
            errs.push_back({{"body", "questions", qname, "criteria"},
                            "choice requires 1 to 255 options per choice", "value_error"});
            continue;
          }
          bool bad = false;
          for (const auto& [ck, cv] : crit->obj) {
            if (trim_ws(ck).empty()) {
              errs.push_back({{"body", "questions", qname, "criteria", ck},
                              "choice option key must be nonempty", "value_error"});
              bad = true;
              continue;
            }
            if (!is_text_or_struct(cv)) {
              errs.push_back({{"body", "questions", qname, "criteria", ck},
                              "choice option description must be string, object, array, or null",
                              "value_error"});
              bad = true;
              continue;
            }
            q.option_keys.push_back(ck);
            const std::string desc = cv.describe();
            const std::string full = desc.empty() ? ck : (ck + ": " + desc);
            q.option_texts.push_back(full);
            q.header_options.push_back(full);
          }
          if (bad) continue;
        } else if (qtype == "score") {
          if (!crit) {
            errs.push_back({{"body", "questions", qname, "criteria"}, "Field required", "missing"});
            continue;
          }
          if (crit->kind != JVal::Array) {
            errs.push_back({{"body", "questions", qname, "criteria"},
                            "score criteria must be an array", "list_type"});
            continue;
          }
          if (crit->arr.empty() || crit->arr.size() > kMaxScoreLevels) {
            errs.push_back({{"body", "questions", qname, "criteria"},
                            "score requires 1 to 10 levels", "value_error"});
            continue;
          }
          bool bad = false;
          std::unordered_set<std::string> seen_levels;
          for (std::size_t li = 0; li < crit->arr.size(); ++li) {
            const auto& lv = crit->arr[li];
            if (!is_text_or_struct(lv)) {
              errs.push_back({{"body", "questions", qname, "criteria", std::to_string(li)},
                              "score level must be string, object, array, or null", "value_error"});
              bad = true;
              continue;
            }
            const std::string text = lv.describe();
            if (crit->arr.size() >= 2) {
              if (trim_ws(text).empty()) {
                errs.push_back({{"body", "questions", qname, "criteria", std::to_string(li)},
                                "score level text must be nonempty", "value_error"});
                bad = true;
                continue;
              }
              if (!seen_levels.insert(text).second) {
                errs.push_back({{"body", "questions", qname, "criteria", std::to_string(li)},
                                "score level texts must be distinct", "value_error"});
                bad = true;
                continue;
              }
            }
            q.option_keys.push_back(text);
            q.option_texts.push_back(text);
            q.header_options.push_back(text);
            q.score_legend_raw.push_back(lv.to_py_json());
          }
          if (bad) continue;
        }
        parsed_qs.push_back(std::move(q));
      }
    }

    if (!errs.empty()) {
      return HttpResponse{422, {}, build_422_body(errs)};
    }

    SystemOneRequest s1;
    s1.model = cfg_.model_id;
    s1.state = stv->describe();
    s1.state_is_empty = (stv->kind == JVal::String && stv->sval.empty());
    s1.knowledge = std::move(knowledge_text);
    s1.images = std::move(decoded_images);
    s1.remember = remember;
    s1.permutation_average = cfg_.permutation_average;
    s1.temperature = cfg_.temperature;
    s1.per_question_context = cfg_.per_question_context;
    s1.per_request_context = cfg_.per_request_context;
    s1.questions = std::move(parsed_qs);

    SystemOneResult out;
    std::string err;
    if (!engine_.score_systemone(s1, out, stream_, &err)) {
      if (out.error_status == 400) {
        return HttpResponse{
            400, {},
            "{\"detail\":{\"type\":" + json_str(out.error_type) + ",\"msg\":" + json_str(err) +
                "}}"};
      }
      if (out.error_status == 422) {
        return HttpResponse{422, {}, build_422_single({"body", "knowledge"}, err)};
      }
      return HttpResponse{500, {}, build_detail_str("internal error: " + err)};
    }

    std::ostringstream oss;
    oss << std::setprecision(12);
    oss << "{\"model\":" << json_str(cfg_.model_id) << ",\"answers\":{";
    for (std::size_t i = 0; i < out.answers.size(); ++i) {
      if (i) oss << ",";
      const auto& a = out.answers[i];
      oss << json_str(a.name) << ":{\"type\":" << json_str(a.type);
      if (a.type == "noul") {
        oss << ",\"noul\":" << format_double_json(a.noul);
      } else if (a.type == "score") {
        oss << ",\"score\":" << format_double_json(a.score)
            << ",\"confidence\":" << format_double_json(a.confidence) << ",\"legend\":{";
        for (std::size_t j = 0; j < a.legend.size(); ++j) {
          if (j) oss << ",";
          // score_legend_raw already holds valid JSON literal (string/object/array/null)!
          oss << json_str(a.legend[j].first) << ":" << a.legend[j].second;
        }
        oss << "},\"probabilities\":{";
        for (std::size_t j = 0; j < a.probabilities.size(); ++j) {
          if (j) oss << ",";
          oss << json_str(a.probabilities[j].first) << ":"
              << format_double_json(a.probabilities[j].second);
        }
        oss << "}";
      } else {
        oss << ",\"choice\":" << json_str(a.choice)
            << ",\"confidence\":" << format_double_json(a.confidence) << ",\"probabilities\":{";
        for (std::size_t j = 0; j < a.probabilities.size(); ++j) {
          if (j) oss << ",";
          oss << json_str(a.probabilities[j].first) << ":"
              << format_double_json(a.probabilities[j].second);
        }
        oss << "}";
      }
      oss << "}";
    }
    oss << "},\"usage\":{\"input_tokens\":" << out.input_tokens << ",\"output_tokens\":0}}";

    char timing_buf[256];
    if (!out.pack_status.empty()) {
      std::snprintf(timing_buf, sizeof(timing_buf),
                    "render;dur=%.2f, backend;dur=%.2f, answer;dur=%.2f, total;dur=%.2f, pack;desc=%s",
                    out.render_ms, out.engine_ms, out.answer_ms, out.total_ms,
                    out.pack_status.c_str());
    } else {
      std::snprintf(timing_buf, sizeof(timing_buf),
                    "render;dur=%.2f, backend;dur=%.2f, answer;dur=%.2f, total;dur=%.2f",
                    out.render_ms, out.engine_ms, out.answer_ms, out.total_ms);
    }

    HttpResponse resp;
    resp.status = 200;
    resp.body = oss.str();
    resp.extra_headers.emplace_back("Server-Timing", timing_buf);
    resp.extra_headers.emplace_back("X-SparkScore-Passes", std::to_string(out.passes));
    resp.extra_headers.emplace_back("X-SparkScore-Prefix-Tokens",
                                    std::to_string(out.prefix_tokens));
    if (out.pack_tokens > 0 || !out.pack_status.empty()) {
      resp.extra_headers.emplace_back("X-SparkScore-Pack-Tokens", std::to_string(out.pack_tokens));
    }
    return resp;
  }

  HttpServerConfig cfg_;
  SparkScoreEngine& engine_;
  void* stream_{nullptr};
  ConcurrencyGate gate_;
  std::unordered_set<std::string> accepted_models_;

  std::mutex kn_mu_;
  std::map<std::string, KnowledgeDoc> docs_;
};

void serve_connection(int fd, SparkScoreServer* srv, std::size_t max_body_bytes) {
  int one = 1;
  ::setsockopt(fd, IPPROTO_TCP, TCP_NODELAY, &one, sizeof(one));
  struct timeval tv;
  tv.tv_sec = 60;
  tv.tv_usec = 0;
  ::setsockopt(fd, SOL_SOCKET, SO_RCVTIMEO, &tv, sizeof(tv));

  std::string carry;
  while (!g_stop_requested.load(std::memory_order_acquire)) {
    HttpRequest req;
    const auto rr = read_http_request(fd, carry, max_body_bytes, req);
    if (rr == ReadReqResult::Closed) break;
    if (rr == ReadReqResult::BadRequest) {
      (void)write_http_response(fd, HttpResponse{400, {}, build_detail_str("malformed HTTP request")},
                                false);
      break;
    }
    if (rr == ReadReqResult::LengthRequired) {
      (void)write_http_response(
          fd, HttpResponse{411, {}, build_detail_str("Content-Length header is required")}, false);
      break;
    }
    if (rr == ReadReqResult::PayloadTooLarge) {
      (void)write_http_response(
          fd, HttpResponse{413, {}, build_detail_str("request body exceeds max_body_bytes")}, false);
      break;
    }

    const HttpResponse resp = srv->dispatch(req);
    if (!write_http_response(fd, resp, req.keep_alive)) break;
    if (!req.keep_alive) break;
  }
  ::close(fd);
}

void print_serve_usage() {
  std::fprintf(stderr,
               "Usage: glitter serve-sparkscore --model <pack_dir> [options]\n"
               "  --model <dir>                  SparkScore pack directory (sparkle.json)\n"
               "  --host <addr>                  Bind address (default: 0.0.0.0)\n"
               "  --port <port>                  Listen port (default: 8015)\n"
               "  --model-id <id>                Canonical model name (default: sparkscore-d3)\n"
               "  --alias <name>                 Model alias (repeatable; replaces defaults)\n"
               "  --temperature <spec>           Scalar or choice=1.636,noul=2.366,score=1.588\n"
               "  --precision <w4a4|w4a8>        Activation precision (default: w4a4)\n"
               "  --permutation-average          Score forward+reversed option order\n"
               "  --per-question-context <N>     Max tokens per question (default: 32768)\n"
               "  --per-request-context <N>      Max tokens per request (default: 65536)\n"
               "  --max-tokens <N>               Single-pass workspace limit (default: 16384)\n"
               "  --max-branches <N>             Single-pass branch limit (default: 128)\n"
               "  --max-body-bytes <N>           Max HTTP body bytes (default: 33554432)\n"
               "  --max-concurrent <N>           Max concurrent scoring calls (default: 16)\n"
               "  --packs <N>                    Knowledge packs held (0 = off, default: 8)\n"
               "  --store-gb <G>                 Pack store UMA RAM budget in GiB (0 = default)\n"
               "  --store-dir <dir>              NVMe spillover directory for pack store\n"
               "  --store-disk-gb <D>            NVMe spillover budget in GiB\n"
               "  --knowledge <NAME=PATH>        Preload named knowledge document (repeatable)\n"
               "  --knowledge-dir <DIR>          Preload *.md/*.txt knowledge documents\n"
               "  --api-key <key>                Bearer key (default: $SPARKSCORE_API_KEY)\n"
               "  --quiet                        Suppress non-error logs\n");
}

}  // namespace

bool parse_temperature_spec(std::string_view spec, TemperatureConfig& out, std::string* err_out) {
  out = TemperatureConfig{};
  spec = trim_ws(spec);
  if (spec.empty()) return true;

  auto parse_pos = [&](std::string_view sv, double& val) -> bool {
    std::string tmp(trim_ws(sv));
    if (tmp.empty()) return false;
    char* ep = nullptr;
    val = std::strtod(tmp.c_str(), &ep);
    return ep == tmp.c_str() + tmp.size() && std::isfinite(val) && val > 0.0;
  };

  if (spec.find('=') == std::string_view::npos) {
    double v = 1.0;
    if (!parse_pos(spec, v)) {
      if (err_out) *err_out = "invalid --temperature value: " + std::string(spec);
      return false;
    }
    out.star = v;
    return true;
  }

  std::size_t pos = 0;
  while (pos < spec.size()) {
    std::size_t comma = spec.find(',', pos);
    if (comma == std::string_view::npos) comma = spec.size();
    const std::string_view part = trim_ws(spec.substr(pos, comma - pos));
    pos = comma + 1;
    if (part.empty()) continue;
    const std::size_t eq = part.find('=');
    if (eq == std::string_view::npos) {
      if (err_out) *err_out = "invalid --temperature entry: " + std::string(part);
      return false;
    }
    const std::string key = to_lower_ascii(trim_ws(part.substr(0, eq)));
    double v = 1.0;
    if (!parse_pos(part.substr(eq + 1), v)) {
      if (err_out) *err_out = "invalid --temperature number: " + std::string(part);
      return false;
    }
    if (key == "*" || key == "default") out.star = v;
    else if (key == "noul") out.noul = v;
    else if (key == "choice") out.choice = v;
    else if (key == "score") out.score = v;
    else {
      if (err_out) *err_out = "unknown --temperature question type: " + key;
      return false;
    }
  }
  return true;
}

int run_http_server(const HttpServerConfig& cfg) {
  const auto t_start = std::chrono::steady_clock::now();
  std::string err;

  SparklePack pack;
  if (!SparklePack::load(cfg.pack_path, pack, &err)) {
    std::fprintf(stderr, "[glitter-sparkscore] failed to open pack '%s': %s\n",
                 cfg.pack_path.c_str(), err.c_str());
    return 1;
  }
  const std::string tok_path = pack.asset("tokenizer");
  const std::string dec_path = pack.asset("decision_config");
  if (pack.weights_path.empty() || tok_path.empty() || dec_path.empty()) {
    std::fprintf(stderr, "[glitter-sparkscore] pack missing weights/tokenizer/decision_config\n");
    return 1;
  }

  GlitFile gf;
  if (!gf.open(pack.weights_path, &err)) {
    std::fprintf(stderr, "[glitter-sparkscore] failed to open .glit: %s\n", err.c_str());
    return 1;
  }
  const std::size_t arena_bytes = gf.payload_bytes() + 64ull * 1024ull * 1024ull;

  void* stream_ptr = nullptr;
#if GLITTER_HAS_CUDA
  CudaContext cuda;
  if (!cuda.init(0, &err)) {
    std::fprintf(stderr, "[glitter-sparkscore] CUDA init failed: %s\n", err.c_str());
    return 1;
  }
  stream_ptr = static_cast<void*>(cuda.stream());
#endif

  WeightArena arena;
  const MemKind mem_kind = GLITTER_HAS_CUDA ? MemKind::Device : MemKind::HostAligned;
  if (!arena.init(arena_bytes, mem_kind)) {
    std::fprintf(stderr, "[glitter-sparkscore] WeightArena init failed (%.2f GiB)\n",
                 static_cast<double>(arena_bytes) / (1024.0 * 1024.0 * 1024.0));
    return 1;
  }

  SparkScoreEngine engine;
  engine.set_w4a8(cfg.use_w4a8);

  PackStoreConfig pcfg;
  if (cfg.packs <= 0 && cfg.store_gb <= 0.0) {
    pcfg.enabled = false;
  } else {
    pcfg.enabled = true;
    if (cfg.store_gb > 0.0) {
      pcfg.max_ram_bytes = static_cast<std::size_t>(cfg.store_gb * 1024.0 * 1024.0 * 1024.0);
      pcfg.max_entries = 0;  // byte-budget driven (photo library mode)
    } else {
      pcfg.max_ram_bytes = 8ull * 1024ull * 1024ull * 1024ull;
      pcfg.max_entries = static_cast<std::size_t>(cfg.packs);
    }
    if (!cfg.store_dir.empty() && cfg.store_disk_gb > 0.0 && cfg.store_gb > 0.0) {
      pcfg.disk_dir = cfg.store_dir;
      pcfg.max_disk_bytes = static_cast<std::size_t>(cfg.store_disk_gb * 1024.0 * 1024.0 * 1024.0);
    }
  }
  engine.configure_pack_store(pcfg);

  {
    WeightOwnerScope own(arena, ModelId{1});
    if (!engine.load(pack.weights_path, tok_path, dec_path, arena, cfg.max_tokens, cfg.max_branches,
                     &err)) {
      std::fprintf(stderr, "[glitter-sparkscore] engine load failed: %s\n", err.c_str());
      return 1;
    }
  }
  engine.start_scheduler(stream_ptr);

  SparkScoreServer server(cfg, engine, stream_ptr);
  if (!server.load_startup_knowledge(&err)) {
    std::fprintf(stderr, "[glitter-sparkscore] %s\n", err.c_str());
    engine.stop_scheduler();
    return 1;
  }

  const int listen_fd = ::socket(AF_INET, SOCK_STREAM, 0);
  if (listen_fd < 0) {
    std::fprintf(stderr, "[glitter-sparkscore] socket() failed: %s\n", std::strerror(errno));
    engine.stop_scheduler();
    return 1;
  }
  int reuse = 1;
  ::setsockopt(listen_fd, SOL_SOCKET, SO_REUSEADDR, &reuse, sizeof(reuse));
#ifdef SO_REUSEPORT
  ::setsockopt(listen_fd, SOL_SOCKET, SO_REUSEPORT, &reuse, sizeof(reuse));
#endif

  sockaddr_in addr{};
  addr.sin_family = AF_INET;
  addr.sin_port = htons(cfg.port);
  if (cfg.host == "0.0.0.0" || cfg.host.empty()) {
    addr.sin_addr.s_addr = htonl(INADDR_ANY);
  } else if (::inet_pton(AF_INET, cfg.host.c_str(), &addr.sin_addr) != 1) {
    std::fprintf(stderr, "[glitter-sparkscore] invalid bind host: %s\n", cfg.host.c_str());
    ::close(listen_fd);
    engine.stop_scheduler();
    return 1;
  }
  if (::bind(listen_fd, reinterpret_cast<sockaddr*>(&addr), sizeof(addr)) < 0) {
    std::fprintf(stderr, "[glitter-sparkscore] bind(%s:%u) failed: %s\n", cfg.host.c_str(),
                 cfg.port, std::strerror(errno));
    ::close(listen_fd);
    engine.stop_scheduler();
    return 1;
  }
  if (::listen(listen_fd, 128) < 0) {
    std::fprintf(stderr, "[glitter-sparkscore] listen() failed: %s\n", std::strerror(errno));
    ::close(listen_fd);
    engine.stop_scheduler();
    return 1;
  }

  g_stop_requested.store(false, std::memory_order_release);
  g_listen_fd.store(listen_fd, std::memory_order_release);
  ::signal(SIGPIPE, SIG_IGN);
  ::signal(SIGINT, handle_signal);
  ::signal(SIGTERM, handle_signal);

  const double ready_s =
      std::chrono::duration<double>(std::chrono::steady_clock::now() - t_start).count();
  if (!cfg.quiet) {
    std::fprintf(stderr,
                 "[glitter-sparkscore] listening on http://%s:%u in %.2fs "
                 "(model=%s, prec=%s, vision=%s, packs=%s, max_concurrent=%u)\n",
                 cfg.host.c_str(), cfg.port, ready_s, cfg.model_id.c_str(),
                 cfg.use_w4a8 ? "w4a8" : "w4a4", engine.has_vision() ? "on" : "off",
                 pcfg.enabled ? "on" : "off", cfg.max_concurrent);
    std::fflush(stderr);
  }

  while (!g_stop_requested.load(std::memory_order_acquire)) {
    sockaddr_in peer{};
    socklen_t peer_len = sizeof(peer);
    const int client_fd = ::accept(listen_fd, reinterpret_cast<sockaddr*>(&peer), &peer_len);
    if (client_fd < 0) {
      if (errno == EINTR) continue;
      if (g_stop_requested.load(std::memory_order_acquire)) break;
      continue;
    }
    std::thread(serve_connection, client_fd, &server, cfg.max_body_bytes).detach();
  }

  const int fd = g_listen_fd.exchange(-1, std::memory_order_acq_rel);
  if (fd >= 0) ::close(fd);
  engine.stop_scheduler();
  return 0;
}

int serve_cli_main(int argc, char** argv) {
  HttpServerConfig cfg;
  if (const char* k = std::getenv("SPARKSCORE_API_KEY"); k && *k) cfg.api_key = k;
  if (const char* p = std::getenv("SPARKSCORE_PRECISION"); p && *p) {
    cfg.use_w4a8 = (to_lower_ascii(p) == "w4a8");
  }

  bool custom_aliases = false;
  auto need_val = [&](int& i, std::string_view flag) -> const char* {
    if (i + 1 >= argc) {
      std::fprintf(stderr, "[glitter-sparkscore] %.*s requires a value\n",
                   static_cast<int>(flag.size()), flag.data());
      return nullptr;
    }
    return argv[++i];
  };

  for (int i = 0; i < argc; ++i) {
    const std::string_view a(argv[i]);
    if (a == "-h" || a == "--help") {
      print_serve_usage();
      return 0;
    } else if (a == "--model") {
      const char* v = need_val(i, a);
      if (!v) return 2;
      cfg.pack_path = v;
    } else if (a == "--host") {
      const char* v = need_val(i, a);
      if (!v) return 2;
      cfg.host = v;
    } else if (a == "--port") {
      const char* v = need_val(i, a);
      if (!v) return 2;
      cfg.port = static_cast<std::uint16_t>(std::atoi(v));
    } else if (a == "--model-id") {
      const char* v = need_val(i, a);
      if (!v) return 2;
      cfg.model_id = v;
    } else if (a == "--alias") {
      const char* v = need_val(i, a);
      if (!v) return 2;
      if (!custom_aliases) {
        cfg.aliases.clear();
        custom_aliases = true;
      }
      cfg.aliases.emplace_back(v);
    } else if (a == "--temperature") {
      const char* v = need_val(i, a);
      if (!v) return 2;
      std::string err;
      if (!parse_temperature_spec(v, cfg.temperature, &err)) {
        std::fprintf(stderr, "[glitter-sparkscore] %s\n", err.c_str());
        return 2;
      }
    } else if (a == "--precision") {
      const char* v = need_val(i, a);
      if (!v) return 2;
      const std::string pl = to_lower_ascii(v);
      if (pl == "w4a4") cfg.use_w4a8 = false;
      else if (pl == "w4a8") cfg.use_w4a8 = true;
      else {
        std::fprintf(stderr, "[glitter-sparkscore] --precision must be w4a4 or w4a8\n");
        return 2;
      }
    } else if (a == "--permutation-average") {
      cfg.permutation_average = true;
    } else if (a == "--per-question-context") {
      const char* v = need_val(i, a);
      if (!v) return 2;
      cfg.per_question_context = static_cast<std::uint32_t>(std::strtoul(v, nullptr, 10));
    } else if (a == "--per-request-context") {
      const char* v = need_val(i, a);
      if (!v) return 2;
      cfg.per_request_context = static_cast<std::uint32_t>(std::strtoul(v, nullptr, 10));
    } else if (a == "--max-tokens") {
      const char* v = need_val(i, a);
      if (!v) return 2;
      cfg.max_tokens = static_cast<std::uint32_t>(std::strtoul(v, nullptr, 10));
    } else if (a == "--max-branches") {
      const char* v = need_val(i, a);
      if (!v) return 2;
      cfg.max_branches = static_cast<std::uint32_t>(std::strtoul(v, nullptr, 10));
    } else if (a == "--max-body-bytes") {
      const char* v = need_val(i, a);
      if (!v) return 2;
      cfg.max_body_bytes = static_cast<std::size_t>(std::strtoull(v, nullptr, 10));
    } else if (a == "--max-concurrent") {
      const char* v = need_val(i, a);
      if (!v) return 2;
      cfg.max_concurrent = static_cast<std::uint32_t>(std::strtoul(v, nullptr, 10));
    } else if (a == "--packs") {
      const char* v = need_val(i, a);
      if (!v) return 2;
      cfg.packs = std::atoi(v);
    } else if (a == "--no-packs") {
      cfg.packs = 0;
    } else if (a == "--store-gb") {
      const char* v = need_val(i, a);
      if (!v) return 2;
      cfg.store_gb = std::atof(v);
    } else if (a == "--store-dir") {
      const char* v = need_val(i, a);
      if (!v) return 2;
      cfg.store_dir = v;
    } else if (a == "--store-disk-gb") {
      const char* v = need_val(i, a);
      if (!v) return 2;
      cfg.store_disk_gb = std::atof(v);
    } else if (a == "--knowledge") {
      const char* v = need_val(i, a);
      if (!v) return 2;
      cfg.knowledge_specs.emplace_back(v);
    } else if (a == "--knowledge-dir") {
      const char* v = need_val(i, a);
      if (!v) return 2;
      cfg.knowledge_dir = v;
    } else if (a == "--api-key") {
      const char* v = need_val(i, a);
      if (!v) return 2;
      cfg.api_key = v;
    } else if (a == "--quiet") {
      cfg.quiet = true;
    } else if (!a.empty() && a[0] != '-' && cfg.pack_path.empty()) {
      cfg.pack_path = std::string(a);
    } else {
      std::fprintf(stderr, "[glitter-sparkscore] unknown option: %.*s\n",
                   static_cast<int>(a.size()), a.data());
      return 2;
    }
  }

  if (cfg.pack_path.empty()) {
    print_serve_usage();
    return 2;
  }
  return run_http_server(cfg);
}

}  // namespace glitter::sparkscore

extern "C" GLITTER_SPARKLE_EXPORT int glitter_sparkscore_serve_main(int argc, char** argv) {
  return glitter::sparkscore::serve_cli_main(argc, argv);
}

extern "C" GLITTER_SPARKLE_EXPORT int glitter_sparkle_serve_main(int argc, char** argv) {
  return glitter::sparkscore::serve_cli_main(argc, argv);
}
