#include "glitter/sparkle.hpp"

#include <dlfcn.h>

#include <algorithm>
#include <cctype>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <mutex>
#include <sstream>

#if defined(__GLIBC__)
#include <malloc.h>
#endif

#include "glitter/display_carveout.hpp"

namespace fs = std::filesystem;

namespace glitter {

namespace {

#if defined(__APPLE__)
constexpr std::string_view kDsoExt = ".dylib";
#else
constexpr std::string_view kDsoExt = ".so";
#endif
constexpr std::string_view kDsoPrefix = "libglitter_sparkle_";

std::mutex& static_reg_mu() {
  static std::mutex mu;
  return mu;
}

std::vector<const GlitterSparkleV1*>& static_reg() {
  static std::vector<const GlitterSparkleV1*> reg;
  return reg;
}

bool arch_matches_desc(const GlitterSparkleV1* d, std::string_view arch) {
  if (!d || !d->arch) return false;
  if (arch == d->arch) return true;
  if (!d->aliases || d->aliases[0] == '\0') return false;
  std::string_view al(d->aliases);
  while (!al.empty()) {
    const std::size_t comma = al.find(',');
    std::string_view tok = (comma == std::string_view::npos) ? al : al.substr(0, comma);
    while (!tok.empty() && std::isspace(static_cast<unsigned char>(tok.front()))) tok.remove_prefix(1);
    while (!tok.empty() && std::isspace(static_cast<unsigned char>(tok.back()))) tok.remove_suffix(1);
    if (tok == arch) return true;
    if (comma == std::string_view::npos) break;
    al.remove_prefix(comma + 1);
  }
  return false;
}

std::string to_lower_ascii(std::string_view s) {
  std::string out(s);
  for (char& c : out) c = static_cast<char>(std::tolower(static_cast<unsigned char>(c)));
  return out;
}

std::size_t skip_ws(std::string_view s, std::size_t i) {
  while (i < s.size() && std::isspace(static_cast<unsigned char>(s[i]))) ++i;
  return i;
}

void append_utf8_cp(std::string& s, std::uint32_t cp) {
  if (cp < 0x80) {
    s.push_back(static_cast<char>(cp));
  } else if (cp < 0x800) {
    s.push_back(static_cast<char>(0xC0 | (cp >> 6)));
    s.push_back(static_cast<char>(0x80 | (cp & 0x3F)));
  } else if (cp < 0x10000) {
    s.push_back(static_cast<char>(0xE0 | (cp >> 12)));
    s.push_back(static_cast<char>(0x80 | ((cp >> 6) & 0x3F)));
    s.push_back(static_cast<char>(0x80 | (cp & 0x3F)));
  } else if (cp <= 0x10FFFF) {
    s.push_back(static_cast<char>(0xF0 | (cp >> 18)));
    s.push_back(static_cast<char>(0x80 | ((cp >> 12) & 0x3F)));
    s.push_back(static_cast<char>(0x80 | ((cp >> 6) & 0x3F)));
    s.push_back(static_cast<char>(0x80 | (cp & 0x3F)));
  }
}

int json_hex_val(char c) {
  if (c >= '0' && c <= '9') return c - '0';
  if (c >= 'a' && c <= 'f') return 10 + (c - 'a');
  if (c >= 'A' && c <= 'F') return 10 + (c - 'A');
  return -1;
}

bool parse_json_str(std::string_view s, std::size_t& pos, std::string& out) {
  pos = skip_ws(s, pos);
  if (pos >= s.size() || s[pos] != '"') return false;
  ++pos;
  out.clear();
  while (pos < s.size()) {
    const char c = s[pos++];
    if (c == '"') return true;
    if (c == '\\' && pos < s.size()) {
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
          if (pos + 4 <= s.size()) {
            std::uint32_t cp = 0;
            bool ok = true;
            for (int i = 0; i < 4; ++i) {
              const int hv = json_hex_val(s[pos + i]);
              if (hv < 0) {
                ok = false;
                break;
              }
              cp = (cp << 4) | static_cast<std::uint32_t>(hv);
            }
            if (ok) {
              pos += 4;
              // Decode UTF-16 surrogate pair if present.
              if (cp >= 0xD800 && cp <= 0xDBFF && pos + 6 <= s.size() &&
                  s[pos] == '\\' && s[pos + 1] == 'u') {
                std::uint32_t lo = 0;
                bool lo_ok = true;
                for (int i = 0; i < 4; ++i) {
                  const int hv = json_hex_val(s[pos + 2 + i]);
                  if (hv < 0) {
                    lo_ok = false;
                    break;
                  }
                  lo = (lo << 4) | static_cast<std::uint32_t>(hv);
                }
                if (lo_ok && lo >= 0xDC00 && lo <= 0xDFFF) {
                  pos += 6;
                  cp = 0x10000 + (((cp - 0xD800) << 10) | (lo - 0xDC00));
                }
              }
              append_utf8_cp(out, cp);
              break;
            }
          }
          out.push_back('u');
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

std::size_t skip_json_value(std::string_view s, std::size_t pos) {
  pos = skip_ws(s, pos);
  if (pos >= s.size()) return pos;
  const char c = s[pos];
  if (c == '"') {
    std::string dummy;
    (void)parse_json_str(s, pos, dummy);
    return pos;
  }
  if (c == '{' || c == '[') {
    const char close = (c == '{') ? '}' : ']';
    int depth = 0;
    bool in_str = false;
    while (pos < s.size()) {
      const char ch = s[pos++];
      if (in_str) {
        if (ch == '\\' && pos < s.size()) {
          ++pos;
        } else if (ch == '"') {
          in_str = false;
        }
      } else {
        if (ch == '"') {
          in_str = true;
        } else if (ch == c) {
          ++depth;
        } else if (ch == close) {
          --depth;
          if (depth == 0) return pos;
        }
      }
    }
    return pos;
  }
  while (pos < s.size() && s[pos] != ',' && s[pos] != '}' && s[pos] != ']' &&
         !std::isspace(static_cast<unsigned char>(s[pos]))) {
    ++pos;
  }
  return pos;
}

// Find top-level field value start inside a JSON object `{ ... }`.
bool find_top_level_key(std::string_view obj, std::string_view key, std::size_t& val_pos) {
  std::size_t pos = skip_ws(obj, 0);
  if (pos >= obj.size() || obj[pos] != '{') return false;
  ++pos;
  while (pos < obj.size()) {
    pos = skip_ws(obj, pos);
    if (pos >= obj.size() || obj[pos] == '}') return false;
    std::string k;
    if (!parse_json_str(obj, pos, k)) return false;
    pos = skip_ws(obj, pos);
    if (pos >= obj.size() || obj[pos] != ':') return false;
    ++pos;
    pos = skip_ws(obj, pos);
    if (k == key) {
      val_pos = pos;
      return true;
    }
    pos = skip_json_value(obj, pos);
    pos = skip_ws(obj, pos);
    if (pos < obj.size() && obj[pos] == ',') ++pos;
  }
  return false;
}

std::string resolve_rel(const std::string& base_dir, const std::string& p) {
  if (p.empty()) return {};
  fs::path fp(p);
  if (fp.is_absolute() || base_dir.empty()) return fp.lexically_normal().string();
  return (fs::path(base_dir) / fp).lexically_normal().string();
}

double proc_mem_available_gib() noexcept {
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
  return -1.0;
}

}  // namespace

namespace json {

bool get_string(std::string_view obj, std::string_view key, std::string& out) {
  std::size_t pos = 0;
  if (!find_top_level_key(obj, key, pos)) return false;
  return parse_json_str(obj, pos, out);
}

bool get_number(std::string_view obj, std::string_view key, double& out) {
  std::size_t pos = 0;
  if (!find_top_level_key(obj, key, pos)) return false;
  if (pos >= obj.size()) return false;
  std::string tmp(obj.substr(pos, std::min<std::size_t>(64, obj.size() - pos)));
  char* end = nullptr;
  const double v = std::strtod(tmp.c_str(), &end);
  if (end == tmp.c_str()) return false;
  out = v;
  return true;
}

bool get_int(std::string_view obj, std::string_view key, int& out) {
  double v = 0.0;
  if (!get_number(obj, key, v)) return false;
  out = static_cast<int>(v);
  return true;
}

bool get_bool(std::string_view obj, std::string_view key, bool& out) {
  std::size_t pos = 0;
  if (!find_top_level_key(obj, key, pos)) return false;
  if (obj.substr(pos, 4) == "true") {
    out = true;
    return true;
  }
  if (obj.substr(pos, 5) == "false") {
    out = false;
    return true;
  }
  return false;
}

bool get_object(std::string_view obj, std::string_view key, std::string_view& out) {
  std::size_t pos = 0;
  if (!find_top_level_key(obj, key, pos)) return false;
  if (pos >= obj.size() || obj[pos] != '{') return false;
  const std::size_t end = skip_json_value(obj, pos);
  if (end <= pos) return false;
  out = obj.substr(pos, end - pos);
  return true;
}

bool get_string_array(std::string_view obj, std::string_view key, std::vector<std::string>& out) {
  out.clear();
  std::size_t pos = 0;
  if (!find_top_level_key(obj, key, pos) || pos >= obj.size() || obj[pos] != '[') return false;
  ++pos;
  while (true) {
    pos = skip_ws(obj, pos);
    if (pos < obj.size() && obj[pos] == ']') return true;
    std::string item;
    if (!parse_json_str(obj, pos, item)) return false;
    out.push_back(std::move(item));
    pos = skip_ws(obj, pos);
    if (pos < obj.size() && obj[pos] == ',') ++pos;
  }
}

bool parse_flat_map(std::string_view obj, std::unordered_map<std::string, std::string>& out) {
  std::size_t pos = skip_ws(obj, 0);
  if (pos >= obj.size() || obj[pos] != '{') return false;
  ++pos;
  while (pos < obj.size()) {
    pos = skip_ws(obj, pos);
    if (pos >= obj.size() || obj[pos] == '}') return true;
    std::string k;
    if (!parse_json_str(obj, pos, k)) return false;
    pos = skip_ws(obj, pos);
    if (pos >= obj.size() || obj[pos] != ':') return false;
    ++pos;
    pos = skip_ws(obj, pos);
    if (pos < obj.size() && obj[pos] == '"') {
      std::string v;
      if (!parse_json_str(obj, pos, v)) return false;
      out[k] = std::move(v);
    } else {
      const std::size_t start = pos;
      pos = skip_json_value(obj, pos);
      std::string_view raw = obj.substr(start, pos - start);
      while (!raw.empty() && std::isspace(static_cast<unsigned char>(raw.back()))) raw.remove_suffix(1);
      out[k] = std::string(raw);
    }
    pos = skip_ws(obj, pos);
    if (pos < obj.size() && obj[pos] == ',') ++pos;
  }
  return true;
}

std::string escape(std::string_view s) {
  std::string out;
  out.reserve(s.size() + 8);
  for (char c : s) {
    switch (c) {
      case '"': out += "\\\""; break;
      case '\\': out += "\\\\"; break;
      case '\n': out += "\\n"; break;
      case '\r': out += "\\r"; break;
      case '\t': out += "\\t"; break;
      default:
        if (static_cast<unsigned char>(c) < 0x20) {
          out += ' ';
        } else {
          out.push_back(c);
        }
        break;
    }
  }
  return out;
}

}  // namespace json

std::string SparklePack::asset(std::string_view key, std::string def) const {
  auto it = assets.find(std::string(key));
  return (it != assets.end() && !it->second.empty()) ? it->second : def;
}

std::string SparklePack::option(std::string_view key, std::string def) const {
  auto it = options.find(std::string(key));
  return (it != options.end() && !it->second.empty()) ? it->second : def;
}

int SparklePack::option_int(std::string_view key, int def) const {
  auto it = options.find(std::string(key));
  return (it != options.end() && !it->second.empty()) ? std::atoi(it->second.c_str()) : def;
}

float SparklePack::option_float(std::string_view key, float def) const {
  auto it = options.find(std::string(key));
  return (it != options.end() && !it->second.empty())
             ? static_cast<float>(std::atof(it->second.c_str()))
             : def;
}

bool SparklePack::option_bool(std::string_view key, bool def) const {
  auto it = options.find(std::string(key));
  if (it == options.end()) return def;
  const std::string v = to_lower_ascii(it->second);
  if (v == "true" || v == "1" || v == "yes") return true;
  if (v == "false" || v == "0" || v == "no") return false;
  return def;
}

bool SparklePack::load(const std::string& path, SparklePack& out, std::string* err_out) {
  out = SparklePack{};
  out.pack_path = path;

  std::error_code ec;
  const fs::path p(path);
  if (!fs::exists(p, ec)) {
    if (err_out) *err_out = "Sparkle pack not found: " + path;
    return false;
  }

  fs::path manifest_path;
  if (fs::is_directory(p, ec)) {
    out.base_dir = fs::weakly_canonical(p, ec).string();
    manifest_path = p / "sparkle.json";
    if (!fs::exists(manifest_path, ec)) {
      if (err_out) *err_out = "Missing sparkle.json in directory: " + path;
      return false;
    }
  } else if (p.extension() == ".glit") {
    out.base_dir = fs::weakly_canonical(p.parent_path().empty() ? fs::current_path() : p.parent_path(), ec).string();
    out.weights_path = fs::weakly_canonical(p, ec).string();
    out.name = p.stem().string();
    GlitFile gf;
    if (!gf.open(out.weights_path, err_out)) return false;
    std::string arch;
    if (json::get_string(gf.metadata_json(), "arch", arch) ||
        json::get_string(gf.metadata_json(), "architecture", arch) ||
        json::get_string(gf.metadata_json(), "model_type", arch)) {
      out.arch = to_lower_ascii(arch);
    } else if (gf.model_kind() == ModelKind::Tts) {
      out.arch = "drama3";
    } else if (gf.model_kind() == ModelKind::VideoDit) {
      out.arch = "flashhead";
    } else {
      out.arch = "qwen";
    }
    return true;
  } else {
    manifest_path = p;
    out.base_dir = fs::weakly_canonical(p.parent_path().empty() ? fs::current_path() : p.parent_path(), ec).string();
  }

  std::ifstream ifs(manifest_path);
  if (!ifs) {
    if (err_out) *err_out = "Failed to open sparkle manifest: " + manifest_path.string();
    return false;
  }
  std::ostringstream ss;
  ss << ifs.rdbuf();
  const std::string body = ss.str();

  (void)json::get_string(body, "arch", out.arch);
  out.arch = to_lower_ascii(out.arch);
  (void)json::get_string(body, "name", out.name);
  if (out.name.empty()) {
    out.name = fs::is_directory(p, ec) ? p.filename().string() : p.stem().string();
  }

  std::string weights_rel;
  if (json::get_string(body, "weights", weights_rel)) {
    out.weights_path = resolve_rel(out.base_dir, weights_rel);
  }

  std::string_view assets_obj;
  if (json::get_object(body, "assets", assets_obj)) {
    std::unordered_map<std::string, std::string> raw;
    if (json::parse_flat_map(assets_obj, raw)) {
      for (const auto& [k, v] : raw) {
        out.assets[k] = resolve_rel(out.base_dir, v);
      }
    }
  }
  std::string_view opts_obj;
  if (json::get_object(body, "options", opts_obj) || json::get_object(body, "defaults", opts_obj)) {
    (void)json::parse_flat_map(opts_obj, out.options);
  }

  // Fallback: infer `arch` from the referenced `.glit` header if omitted in `sparkle.json`.
  if (out.arch.empty() && !out.weights_path.empty()) {
    GlitFile gf;
    if (gf.open(out.weights_path, err_out)) {
      std::string a;
      if (json::get_string(gf.metadata_json(), "arch", a) ||
          json::get_string(gf.metadata_json(), "model_type", a)) {
        out.arch = to_lower_ascii(a);
      }
    }
  }
  if (out.arch.empty()) {
    if (err_out) *err_out = "Sparkle manifest missing \"arch\": " + manifest_path.string();
    return false;
  }
  return true;
}

void register_static_sparkle(const GlitterSparkleV1* desc) {
  if (!desc || !desc->arch || desc->abi_version != kSparkleAbiVersion) return;
  std::lock_guard<std::mutex> lk(static_reg_mu());
  for (const auto* existing : static_reg()) {
    if (existing == desc || std::strcmp(existing->arch, desc->arch) == 0) return;
  }
  static_reg().push_back(desc);
}

SparkleHost::SparkleHost(SchedulerConfig sched_cfg) : scheduler_(sched_cfg) {}

SparkleHost::~SparkleHost() { unload_all(); }

void SparkleHost::add_search_dir(std::string dir) {
  if (dir.empty()) return;
  for (const auto& d : search_dirs_) {
    if (d == dir) return;
  }
  search_dirs_.push_back(std::move(dir));
}

void SparkleHost::add_default_search_dirs(const char* argv0) {
  if (const char* env = std::getenv("GLITTER_SPARKLE_PATH"); env && env[0] != '\0') {
    std::string_view sv(env);
    while (!sv.empty()) {
      const std::size_t col = sv.find(':');
      const std::string_view part = (col == std::string_view::npos) ? sv : sv.substr(0, col);
      if (!part.empty()) add_search_dir(std::string(part));
      if (col == std::string_view::npos) break;
      sv.remove_prefix(col + 1);
    }
  }
  std::error_code ec;
  if (argv0 && argv0[0] != '\0') {
    fs::path exe(argv0);
    if (exe.has_parent_path()) {
      const fs::path exe_dir = fs::weakly_canonical(exe.parent_path(), ec);
      if (!ec) {
        add_search_dir((exe_dir / "sparkles").string());
        add_search_dir(exe_dir.string());
      }
    }
  }
  const fs::path cwd = fs::current_path(ec);
  if (!ec) {
    add_search_dir((cwd / "build" / "sparkles").string());
    add_search_dir((cwd / "sparkles").string());
  }
}

std::string SparkleHost::canonical_arch_alias(std::string_view arch) {
  const std::string a = to_lower_ascii(arch);
  if (a == "qwen2" || a == "qwen3" || a == "qwen2.5" || a == "qwen3_embedding" ||
      a == "qwen2_llm" || a == "qwen3_llm" || a == "qwen3_scorer") {
    return "qwen";
  }
  if (a == "drama3_nvfp4" || a == "fish_drama3") return "drama3";
  if (a == "flashhead_1.3b" || a == "flashhead_nvfp4" || a == "flashhead_bf16" || a == "wan_dit") {
    return "flashhead";
  }
  if (a == "qwen_image" || a == "qwen_image_21" || a == "qwen_image_2.1" ||
      a == "qwen_image_turbo" || a == "qwen-image-2.1-turbo" || a == "qwen-image") {
    return "qwen_image";
  }
  if (a == "image_gen" || a == "portrait_gen" || a == "flux2_klein") {
    return "flux2";
  }
  if (a == "ltx25_enc" || a == "ltx25_text_enc" || a == "gemma4_ltx_enc") {
    return "ltx25_enc";
  }
  if (a == "ltx25" || a == "ltx2.5" || a == "ltx25_nvfp4" || a == "ltx25_bf16" ||
      a == "ltx25_22b") {
    return "ltx25";
  }
  if (a == "ltx23" || a == "ltx2.3" || a == "ltx23_nvfp4" || a == "ltx23_bf16" ||
      a == "ltx23_22b" || a == "ltx2") {
    return "ltx23";
  }
  if (a == "video_gen" || a == "flf2v" || a == "motion_gen" || a == "wan22") {
    return "wan_motion";
  }
  if (a == "stt" || a == "parakeet_0.6b" || a == "parakeet-0.6b") return "parakeet";
  if (a == "d3_ultra" || a == "sparkscore_d3" || a == "sparkscore-d3") return "sparkscore";
  if (a == "inkling2" || a == "inkling_2_mini" || a == "inkling-2-mini" || a == "sparkinkling") {
    return "inkling";
  }
  if (a == "qwen4" || a == "qwen4_moe" || a == "qwen4_exp" || a == "qwen4-35b-a3b" ||
      a == "qwen4_35b_a3b" || a == "sparkqwen-35b" || a == "sparkqwen_35b") {
    return "sparkqwen";
  }
  return a;
}

std::string SparkleHost::resolve_library_for_arch(std::string_view arch) const {
  const std::string canon = canonical_arch_alias(arch);
  const std::string fname = std::string(kDsoPrefix) + canon + std::string(kDsoExt);
  std::error_code ec;
  for (const auto& dir : search_dirs_) {
    const fs::path cand = fs::path(dir) / fname;
    if (fs::exists(cand, ec)) return cand.string();
  }
  return {};
}

std::vector<DiscoveredSparkle> SparkleHost::discover() const {
  std::vector<DiscoveredSparkle> out;
  std::unordered_map<std::string, bool> seen;

  {
    std::lock_guard<std::mutex> lk(static_reg_mu());
    for (const auto* d : static_reg()) {
      if (!d || !d->arch) continue;
      seen[d->arch] = true;
      out.push_back(DiscoveredSparkle{
          d->arch,
          d->aliases ? d->aliases : "",
          d->version ? d->version : "0.1.0",
          "<static>",
          d->kind,
          d->caps,
          true,
      });
    }
  }

  std::error_code ec;
  for (const auto& dir : search_dirs_) {
    if (!fs::exists(dir, ec) || !fs::is_directory(dir, ec)) continue;
    for (const auto& ent : fs::directory_iterator(dir, ec)) {
      if (!ent.is_regular_file(ec)) continue;
      const std::string fn = ent.path().filename().string();
      if (fn.size() <= kDsoPrefix.size() + kDsoExt.size()) continue;
      if (fn.compare(0, kDsoPrefix.size(), kDsoPrefix) != 0) continue;
      if (fn.compare(fn.size() - kDsoExt.size(), kDsoExt.size(), kDsoExt) != 0) continue;

      int dl_flags = RTLD_LAZY | RTLD_LOCAL;
#if GLITTER_HAS_CUDA
      // Never allow dlclose() to unmap a CUDA Sparkle .so and run __cudaUnregisterFatBinary:
      // under CUDA 13.x a subsequent dlopen() of the same .so leaves its kernel registry broken
      // (cudaErrorSymbolNotFound / 500). RTLD_NODELETE keeps the tiny .text segment registered
      // while 100% of GPU weights/workspaces remain owned & freed by SparkleHost/WeightArena.
      dl_flags |= RTLD_NODELETE;
#endif
      void* h = ::dlopen(ent.path().c_str(), dl_flags);
      if (!h) continue;
      auto fn_ptr = reinterpret_cast<GlitterSparkleEntryFn>(::dlsym(h, "glitter_sparkle_v1"));
      if (fn_ptr) {
        const GlitterSparkleV1* d = fn_ptr();
        if (d && d->abi_version == kSparkleAbiVersion && d->arch && !seen[d->arch]) {
          seen[d->arch] = true;
          out.push_back(DiscoveredSparkle{
              d->arch,
              d->aliases ? d->aliases : "",
              d->version ? d->version : "0.1.0",
              ent.path().string(),
              d->kind,
              d->caps,
              false,
          });
        }
      }
      ::dlclose(h);
    }
  }
  std::sort(out.begin(), out.end(),
            [](const DiscoveredSparkle& a, const DiscoveredSparkle& b) { return a.arch < b.arch; });
  return out;
}

SparkleHost::PluginHandle* SparkleHost::acquire_plugin(std::string_view arch,
                                                       std::string* err_out) {
  const std::string canon = canonical_arch_alias(arch);
  if (auto it = plugins_.find(canon); it != plugins_.end()) {
    ++it->second.ref_count;
    return &it->second;
  }

  // 1. Check static registry first (zero dlopen).
  {
    std::lock_guard<std::mutex> lk(static_reg_mu());
    for (const auto* d : static_reg()) {
      if (arch_matches_desc(d, arch) || arch_matches_desc(d, canon)) {
        PluginHandle ph{};
        ph.canonical_arch = d->arch;
        ph.path = "<static>";
        ph.dl_handle = nullptr;
        ph.desc = d;
        ph.ref_count = 1;
        auto [it, _] = plugins_.emplace(canon, std::move(ph));
        return &it->second;
      }
    }
  }

  // 2. Direct path resolution -> dlopen ONLY the matching Sparkle .so (never touches others!).
  const std::string lib_path = resolve_library_for_arch(canon);
  if (lib_path.empty()) {
    if (err_out) {
      *err_out = "Sparkle plugin not found for arch '" + std::string(arch) + "' (searched " +
                 std::to_string(search_dirs_.size()) + " dirs)";
    }
    return nullptr;
  }

  int dl_flags = RTLD_NOW | RTLD_LOCAL;
#if GLITTER_HAS_CUDA
  // Pin CUDA Sparkle fatbinaries in the process so unload/swap-out (which frees 100% of GPU
  // weights and workspaces) never calls __cudaUnregisterFatBinary and breaks future re-loads.
  dl_flags |= RTLD_NODELETE;
#endif
  void* handle = ::dlopen(lib_path.c_str(), dl_flags);
  if (!handle) {
    if (err_out) {
      const char* de = ::dlerror();
      *err_out = "dlopen(" + lib_path + ") failed: " + (de ? de : "unknown error");
    }
    return nullptr;
  }

  auto entry = reinterpret_cast<GlitterSparkleEntryFn>(::dlsym(handle, "glitter_sparkle_v1"));
  if (!entry) {
    ::dlclose(handle);
    if (err_out) *err_out = "Missing glitter_sparkle_v1 symbol in " + lib_path;
    return nullptr;
  }
  const GlitterSparkleV1* desc = entry();
  if (!desc || desc->abi_version != kSparkleAbiVersion) {
    ::dlclose(handle);
    if (err_out) {
      *err_out = "Sparkle ABI mismatch in " + lib_path + " (expected v" +
                 std::to_string(kSparkleAbiVersion) + ")";
    }
    return nullptr;
  }

  PluginHandle ph{};
  ph.canonical_arch = desc->arch ? desc->arch : canon;
  ph.path = lib_path;
  ph.dl_handle = handle;
  ph.desc = desc;
  ph.ref_count = 1;
  auto [it, _] = plugins_.emplace(canon, std::move(ph));
  return &it->second;
}

void SparkleHost::release_plugin(const std::string& plugin_key) {
  auto it = plugins_.find(plugin_key);
  if (it == plugins_.end()) return;
  --it->second.ref_count;
  if (it->second.ref_count <= 0) {
    if (it->second.pin_open) {
      it->second.ref_count = 0;
      return;
    }
    if (it->second.dl_handle) {
      if (cuda_.ready()) (void)cuda_.sync();
      ::dlclose(it->second.dl_handle);
    }
    plugins_.erase(it);
  }
}

bool SparkleHost::init_device(int device_ordinal, std::string* err_out, bool try_display_carveout) {
#if GLITTER_HAS_CUDA
  if (!cuda_.ready()) {
    if (!cuda_.init(device_ordinal, err_out)) return false;
  }
  // Automatically import DisplayCarveout if inherited from `glitter display-carveout`,
  // GLITTER_DISPLAY_CARVEOUT=1 is set, or caller requested in-process acquire.
  (void)DisplayCarveout::instance().init(try_display_carveout);
  return true;
#else
  (void)device_ordinal;
  (void)err_out;
  (void)try_display_carveout;
  return true;
#endif
}

bool SparkleHost::init_display_carveout(bool allow_in_process_acquire,
                                        const std::string& lock_path, std::string* msg_out) {
  return DisplayCarveout::instance().init(allow_in_process_acquire, lock_path, msg_out);
}

std::size_t SparkleHost::display_carveout_bytes() const noexcept {
  return DisplayCarveout::instance().capacity_bytes();
}

bool SparkleHost::plan(const std::vector<SparklePack>& packs, SparkleAdmissionPlan& plan_out,
                       std::size_t mem_budget_bytes, std::size_t extra_weight_headroom_bytes,
                       std::string* err_out) {
  plan_out = SparkleAdmissionPlan{};
  if (packs.empty()) {
    if (err_out) *err_out = "No Sparkle packs provided to plan()";
    return false;
  }

  std::size_t sum_w = extra_weight_headroom_bytes;
  std::size_t sum_priv = 0;
  std::size_t max_scratch = 16ull * 1024ull * 1024ull;
  std::size_t sum_kv_min = 0;
  std::size_t sum_kv_ideal = 0;

  std::vector<std::string> temp_keys;
  auto cleanup_temp = [&]() {
    for (const auto& k : temp_keys) release_plugin(k);
  };

  for (const auto& pack : packs) {
    PluginHandle* ph = acquire_plugin(pack.arch, err_out);
    if (!ph) {
      cleanup_temp();
      return false;
    }
    const std::string key = canonical_arch_alias(pack.arch);
    temp_keys.push_back(key);

    SparkleFootprint fp{};
    if (ph->desc->probe && !ph->desc->probe(pack, &fp, err_out)) {
      cleanup_temp();
      return false;
    }
    plan_out.entries.push_back(SparklePlanEntry{
        pack,
        ph->canonical_arch,
        ph->desc->kind,
        ph->desc->caps,
        fp,
    });
    sum_w += align_up(fp.weight_bytes, kAlignBytes) + 16ull * 1024ull * 1024ull;  // 16 MiB pad/model
    sum_priv += fp.private_state_bytes;
    max_scratch = std::max(max_scratch, fp.scratch_bytes);
    sum_kv_min += fp.kv_bytes_min;
    sum_kv_ideal += fp.kv_bytes_ideal;
  }
  cleanup_temp();

  std::size_t budget = mem_budget_bytes;
  if (budget == 0) {
    if (cuda_.ready()) {
      const std::size_t free_b = cuda_.free_mem_bytes() + DisplayCarveout::instance().free_bytes();
      constexpr std::size_t kReserve = 2ull * 1024ull * 1024ull * 1024ull;
      budget = (free_b > kReserve) ? (free_b - kReserve) : free_b;
    } else {
      budget = 16ull * 1024ull * 1024ull * 1024ull;
    }
  }

  constexpr std::size_t kPageBytes = 256ull * 1024ull;
  const std::size_t min_kv = std::max<std::size_t>(sum_kv_min, 64ull * 1024ull * 1024ull);
  const std::size_t ideal_kv = std::max(min_kv, sum_kv_ideal);
  const std::size_t base_need = sum_w + sum_priv + max_scratch;

  plan_out.weight_arena_bytes = sum_w;
  plan_out.private_state_bytes = sum_priv;
  plan_out.scratch_bytes = max_scratch;
  plan_out.budget_bytes = budget;

  if (base_need + min_kv > budget) {
    plan_out.kv_pool_bytes = min_kv;
    plan_out.total_estimated_bytes = base_need + min_kv;
    plan_out.fits = false;
    plan_out.message = "Sparkle set exceeds memory budget (" +
                       std::to_string(plan_out.total_estimated_bytes / (1024 * 1024)) +
                       " MiB needed vs " + std::to_string(budget / (1024 * 1024)) + " MiB budget)";
    return true;
  }

  const std::size_t avail_for_kv = budget - base_need;
  const std::size_t kv_alloc = align_up(std::min(avail_for_kv, ideal_kv), kPageBytes);
  plan_out.kv_pool_bytes = std::max(kv_alloc, kPageBytes * 16);
  plan_out.total_estimated_bytes = base_need + plan_out.kv_pool_bytes;
  plan_out.fits = true;
  plan_out.message = "ok";
  return true;
}

bool SparkleHost::init_arenas(std::size_t weight_bytes, std::size_t kv_pages,
                              std::size_t kv_page_bytes, std::size_t scratch_bytes,
                              MemKind mem_kind, std::string* err_out) {
  const MemKind kind = cuda_.ready() ? mem_kind : MemKind::HostAligned;
  const MemKind aux_kind =
      (cuda_.ready() && DisplayCarveout::instance().active() && kind == MemKind::Device)
          ? MemKind::DevicePreferCarveout
          : kind;
  // Place Scratchpad and KvPagePool in the reclaimed GB10 DisplayCarveout first so they consume
  // ZERO Linux system RAM when display carveout is active!
  if (!scratch_.init(std::max<std::size_t>(scratch_bytes, 4096), aux_kind)) {
    if (err_out) *err_out = "Failed to allocate shared Scratchpad";
    return false;
  }
  if (!kv_pool_.init(static_cast<std::uint32_t>(std::max<std::size_t>(kv_pages, 16)),
                     kv_page_bytes ? kv_page_bytes : (256ull * 1024ull), aux_kind)) {
    if (err_out) *err_out = "Failed to allocate shared KvPagePool";
    return false;
  }
  // Only subtract DisplayCarveout capacity from the primary WeightArena slab when we are NOT
  // shrinking below the largest single-pack allocation (otherwise a single huge model would miss
  // the primary slab and trigger dynamic spillover while leaving the primary slab unused!).
  std::size_t primary_w = std::max<std::size_t>(weight_bytes, 4096);
  if (!weights_.init(primary_w, kind)) {
    if (err_out) *err_out = "Failed to allocate shared WeightArena";
    return false;
  }
  arenas_ready_ = true;
  return true;
}

bool SparkleHost::init_and_load(const std::vector<SparklePack>& packs,
                                std::size_t mem_budget_bytes,
                                std::size_t extra_weight_headroom_bytes, std::string* err_out) {
  if (!init_device(0, err_out)) return false;

  SparkleAdmissionPlan ap;
  if (!plan(packs, ap, mem_budget_bytes, extra_weight_headroom_bytes, err_out)) return false;
  if (!ap.fits) {
    if (err_out) *err_out = ap.message;
    return false;
  }

  constexpr std::size_t kPageBytes = 256ull * 1024ull;
  const std::size_t kv_pages = std::max<std::size_t>(64, ap.kv_pool_bytes / kPageBytes);
  std::size_t primary_w = ap.weight_arena_bytes;
  if (cuda_.ready() && DisplayCarveout::instance().active()) {
    // Scratchpad + KvPagePool go into DisplayCarveout first; compute remaining carveout space
    // and only subtract what smaller per-tensor/smaller-pack allocations can actually absorb!
    const std::size_t carv_cap = DisplayCarveout::instance().free_bytes();
    const std::size_t aux_est =
        align_up(std::max<std::size_t>(ap.scratch_bytes, 4096), kAlignBytes) +
        align_up(kv_pages * kPageBytes, kAlignBytes);
    const std::size_t carv_rem = (carv_cap > aux_est) ? (carv_cap - aux_est) : 0;
    std::size_t max_single_pack = 0;
    for (const auto& e : ap.entries) {
      max_single_pack = std::max(max_single_pack, align_up(e.footprint.weight_bytes, kAlignBytes));
    }
    if (carv_rem > 128ull * 1024ull * 1024ull && ap.entries.size() > 1 &&
        primary_w > max_single_pack + carv_rem) {
      primary_w -= (carv_rem - 128ull * 1024ull * 1024ull);
    }
  }
  if (!init_arenas(primary_w, kv_pages, kPageBytes, ap.scratch_bytes, MemKind::Device,
                   err_out)) {
    return false;
  }

  for (const auto& pack : packs) {
    if (!load_sparkle(pack, nullptr, err_out)) return false;
  }
  return true;
}

bool SparkleHost::load_sparkle(const SparklePack& pack, ModelId* id_out, std::string* err_out,
                               bool ephemeral) {
  if (!arenas_ready_) {
    if (err_out) *err_out = "SparkleHost arenas not initialized";
    return false;
  }
  const std::string key = canonical_arch_alias(pack.arch);
  PluginHandle* ph = acquire_plugin(pack.arch, err_out);
  if (!ph) return false;

  if (cuda_.ready() && ph->dl_handle) {
    ph->pin_open = true;
  }

  const ModelId id = next_id_++;
  const std::string slot_name = pack.name.empty() ? (ph->canonical_arch + "-" + std::to_string(id))
                                                  : pack.name;
  ModelSlot* slot_ptr = ph->desc->create(id, slot_name.c_str());
  if (!slot_ptr) {
    release_plugin(key);
    if (err_out) *err_out = "Sparkle create() returned null for " + pack.arch;
    return false;
  }

  SparkleRuntime rt = runtime();
  {
    WeightOwnerScope owner_guard(weights_, id, ephemeral);
    if (!slot_ptr->load_pack(pack, rt, err_out)) {
      slot_ptr->unload(rt);
      ph->desc->destroy(slot_ptr);
      (void)weights_.free_owner(id);
      (void)kv_pool_.purge_model(id);
      release_plugin(key);
      return false;
    }
  }

  if (ephemeral) {
    swap_stats_.peak_ephemeral_bytes =
        std::max(swap_stats_.peak_ephemeral_bytes, weights_.ephemeral_bytes());
  }

  scheduler_.register_model(slot_ptr);
  loaded_.push_back(LoadedSlot{id, slot_name, ph->canonical_arch, key, slot_ptr, ephemeral});
  if (id_out) *id_out = id;
  return true;
}

bool SparkleHost::unload_sparkle(ModelId id) {
  auto it = std::find_if(loaded_.begin(), loaded_.end(),
                         [id](const LoadedSlot& s) { return s.id == id; });
  if (it == loaded_.end()) return false;

  const auto t0 = std::chrono::steady_clock::now();
  const bool was_ephemeral = it->ephemeral;
  const std::string slot_name = it->name;
  const std::string slot_arch = it->arch;
  scheduler_.unregister_model(id);
  SparkleRuntime rt = runtime();
  it->slot->unload(rt);

  auto pit = plugins_.find(it->plugin_key);
  if (pit != plugins_.end() && pit->second.desc && pit->second.desc->destroy) {
    pit->second.desc->destroy(it->slot);
  }
  const std::size_t reclaimed = weights_.free_owner(id);
  (void)kv_pool_.purge_model(id);
  if (was_ephemeral) {
    ++swap_stats_.total_swap_outs;
    swap_stats_.last_reclaimed_bytes = reclaimed;
    if (cuda_.ready()) (void)cuda_.sync();
#if defined(__GLIBC__)
    (void)::malloc_trim(0);
#endif
  }
  for (auto& d : dormant_) {
    if (d.active_id == id) d.active_id = kInvalidModelId;
  }

  const std::string key = it->plugin_key;
  loaded_.erase(it);
  release_plugin(key);
  if (was_ephemeral) {
    const double ms =
        std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
    const double avail = proc_mem_available_gib();
    std::fprintf(stderr,
                 "[glitter-swap] Unloaded ephemeral '%s' (%s) in %.0f ms | reclaimed=%.2f GiB | "
                 "MemAvail=%.2f GiB\n",
                 slot_name.c_str(), slot_arch.c_str(), ms,
                 static_cast<double>(reclaimed) / (1024.0 * 1024.0 * 1024.0), avail);
  }
  return true;
}

bool SparkleHost::register_dormant(SparklePack pack, bool keep_warm_after_use) {
  if (pack.arch.empty()) return false;
  const std::string canon = canonical_arch_alias(pack.arch);
  for (auto& d : dormant_) {
    if (d.canonical_arch == canon && d.pack.name == pack.name) {
      d.pack = std::move(pack);
      d.keep_warm_after_use = keep_warm_after_use;
      return true;
    }
  }
  dormant_.push_back(
      DormantEntry{std::move(pack), canon, keep_warm_after_use, kInvalidModelId, 0, 0.0});
  return true;
}

bool SparkleHost::prefetch_dormant(std::string_view arch_or_name) const noexcept {
  const std::string canon = canonical_arch_alias(arch_or_name);
  for (const auto& d : dormant_) {
    if (d.canonical_arch == canon || d.pack.name == arch_or_name) {
      bool any = false;
      if (!d.pack.weights_path.empty()) {
        any |= GlitFile::warm_nvme_cache(d.pack.weights_path);
      }
      for (const auto& [k, p] : d.pack.assets) {
        if (p.size() >= 5 && p.compare(p.size() - 5, 5, ".glit") == 0) {
          any |= GlitFile::warm_nvme_cache(p);
        }
      }
      return any;
    }
  }
  return false;
}

bool SparkleHost::acquire_on_demand(std::string_view arch_or_name, ModelId* id_out,
                                    bool* was_swapped_in, std::string* err_out) {
  if (was_swapped_in) *was_swapped_in = false;
  const std::string canon = canonical_arch_alias(arch_or_name);

  // 1. Check already-loaded Sparkles first (zero latency).
  for (const auto& s : loaded_) {
    if (s.arch == canon || s.name == arch_or_name) {
      if (id_out) *id_out = s.id;
      return true;
    }
  }

  // 2. Look up dormant catalog entry and stream from NVMe into an ephemeral slab!
  for (auto& d : dormant_) {
    if (d.canonical_arch == canon || d.pack.name == arch_or_name) {
      const auto t0 = std::chrono::steady_clock::now();
      ModelId loaded_id = kInvalidModelId;
      if (!load_sparkle(d.pack, &loaded_id, err_out, /*ephemeral=*/true)) {
        return false;
      }
      const double ms = std::chrono::duration<double, std::milli>(
                            std::chrono::steady_clock::now() - t0)
                            .count();
      d.active_id = loaded_id;
      ++d.swap_in_count;
      d.last_swap_in_ms = ms;
      ++swap_stats_.total_swap_ins;
      swap_stats_.last_swap_in_ms = ms;
      swap_stats_.total_swap_in_ms += ms;
      if (was_swapped_in) *was_swapped_in = true;
      if (id_out) *id_out = loaded_id;
      const double avail = proc_mem_available_gib();
      std::fprintf(stderr,
                   "[glitter-swap] Swapped in '%s' (%s) in %.0f ms | ephemeral=%.2f GiB | "
                   "MemAvail=%.2f GiB\n",
                   d.pack.name.c_str(), d.canonical_arch.c_str(), ms,
                   static_cast<double>(weights_.ephemeral_bytes()) / (1024.0 * 1024.0 * 1024.0),
                   avail);
      return true;
    }
  }

  if (err_out) {
    *err_out = "Sparkle '" + std::string(arch_or_name) + "' is neither loaded nor registered dormant";
  }
  return false;
}

bool SparkleHost::release_on_demand(ModelId id) {
  if (id == kInvalidModelId) return false;
  bool keep_warm = false;
  for (const auto& d : dormant_) {
    if (d.active_id == id) {
      keep_warm = d.keep_warm_after_use;
      break;
    }
  }
  if (keep_warm) return true;
  auto it = std::find_if(loaded_.begin(), loaded_.end(),
                         [id](const LoadedSlot& s) { return s.id == id; });
  if (it == loaded_.end() || !it->ephemeral) return false;
  return unload_sparkle(id);
}

std::vector<DormantSparkleInfo> SparkleHost::dormant_slots() const {
  std::vector<DormantSparkleInfo> out;
  out.reserve(dormant_.size());
  for (const auto& d : dormant_) {
    out.push_back(DormantSparkleInfo{
        d.pack.name,
        d.canonical_arch,
        d.pack.pack_path,
        d.keep_warm_after_use,
        d.active_id,
        d.swap_in_count,
        d.last_swap_in_ms,
    });
  }
  return out;
}

const SparklePack* SparkleHost::find_dormant_pack(std::string_view arch_or_name) const noexcept {
  const std::string canon = canonical_arch_alias(arch_or_name);
  for (const auto& d : dormant_) {
    if (d.canonical_arch == canon || d.pack.name == arch_or_name) {
      return &d.pack;
    }
  }
  return nullptr;
}

void SparkleHost::unload_all() {
  while (!loaded_.empty()) {
    (void)unload_sparkle(loaded_.back().id);
  }
}

bool SparkleHost::command(ModelId id, std::string_view cmd, std::string_view json_args,
                          std::string* json_out, std::vector<std::byte>* bin_out,
                          std::string* err_out) {
  ModelSlot* s = slot(id);
  if (!s) {
    if (err_out) *err_out = "Unknown Sparkle ModelId " + std::to_string(id);
    return false;
  }
  return s->command(cmd, json_args, json_out, bin_out, err_out);
}

ModelSlot* SparkleHost::slot(ModelId id) const noexcept {
  for (const auto& s : loaded_) {
    if (s.id == id) return s.slot;
  }
  return nullptr;
}

ModelId SparkleHost::find_by_kind(ModelKind kind) const noexcept {
  for (const auto& s : loaded_) {
    if (s.slot && s.slot->kind() == kind) return s.id;
  }
  return kInvalidModelId;
}

ModelId SparkleHost::find_by_arch(std::string_view arch) const noexcept {
  const std::string canon = canonical_arch_alias(arch);
  for (const auto& s : loaded_) {
    if (s.arch == canon) return s.id;
  }
  return kInvalidModelId;
}

ModelId SparkleHost::find_by_name(std::string_view name) const noexcept {
  for (const auto& s : loaded_) {
    if (s.name == name) return s.id;
  }
  return kInvalidModelId;
}

std::vector<LoadedSparkleInfo> SparkleHost::loaded_slots() const {
  std::vector<LoadedSparkleInfo> out;
  out.reserve(loaded_.size());
  for (const auto& s : loaded_) {
    out.push_back(LoadedSparkleInfo{
        s.id,
        s.name,
        s.arch,
        s.slot ? s.slot->kind() : ModelKind::Custom,
        s.slot ? s.slot->resident_weight_bytes() : 0,
        s.slot,
        s.ephemeral,
    });
  }
  return out;
}

std::vector<std::string> SparkleHost::loaded_plugin_paths() const {
  std::vector<std::string> out;
  for (const auto& [k, ph] : plugins_) {
    if (ph.ref_count > 0) out.push_back(ph.path);
  }
  std::sort(out.begin(), out.end());
  return out;
}

namespace {

thread_local StreamSink g_thread_stream_sink{};
thread_local CancelHook g_thread_cancel_hook{};

}  // namespace

StreamSink current_thread_stream_sink() noexcept { return g_thread_stream_sink; }

StreamSinkScope::StreamSinkScope(bool (*emit)(void*, const char*, std::size_t) noexcept,
                                 void* user) noexcept
    : prev_(g_thread_stream_sink) {
  g_thread_stream_sink = StreamSink{emit, user};
}

StreamSinkScope::~StreamSinkScope() noexcept { g_thread_stream_sink = prev_; }

CancelHook current_thread_cancel_hook() noexcept { return g_thread_cancel_hook; }

CancelScope::CancelScope(bool (*is_cancelled)(void*) noexcept, void* user, int kv_bank,
                         std::uint32_t prefill_chunk_override) noexcept
    : prev_(g_thread_cancel_hook) {
  g_thread_cancel_hook = CancelHook{is_cancelled, user, kv_bank, prefill_chunk_override};
}

CancelScope::~CancelScope() noexcept { g_thread_cancel_hook = prev_; }

}  // namespace glitter
