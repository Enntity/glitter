#include "glitter/install.hpp"

#include <fcntl.h>
#include <spawn.h>
#include <sys/file.h>
#include <sys/wait.h>
#include <unistd.h>

#include <algorithm>
#include <cctype>
#include <cerrno>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <sstream>

#include "glitter/sparkle.hpp"

extern char** environ;

namespace fs = std::filesystem;

namespace glitter {

namespace {

constexpr std::uint64_t kMaxManifestBytes = 1 << 20;

/// Text on its way to a terminal: a manifest's words may not carry control characters there.
void make_printable(std::string& s) {
  std::replace_if(s.begin(), s.end(), [](unsigned char c) { return std::iscntrl(c); }, ' ');
}

bool fail(std::string* err_out, std::string msg) {
  make_printable(msg);
  if (err_out) *err_out = std::move(msg);
  return false;
}

std::string slurp(const fs::path& p) {
  std::ifstream f(p, std::ios::binary);
  std::ostringstream ss;
  ss << f.rdbuf();
  return ss.str();
}

std::string human_bytes(std::uint64_t n) {
  char buf[32];
  const double gib = static_cast<double>(n) / (1024.0 * 1024.0 * 1024.0);
  if (gib >= 1.0) {
    std::snprintf(buf, sizeof(buf), "%.1f GiB", gib);
  } else {
    std::snprintf(buf, sizeof(buf), "%.1f MiB", gib * 1024.0);
  }
  return buf;
}

/// A manifest's own words, made safe to show on a terminal.
bool get_text(std::string_view obj, std::string_view key, std::string& out) {
  if (!json::get_string(obj, key, out)) return false;
  make_printable(out);
  return true;
}

/// A pack or folder name: letters, digits, '.', '_' and '-', not starting with a dot.
bool is_plain_name(std::string_view s) {
  if (s.empty() || s.front() == '.') return false;
  return std::all_of(s.begin(), s.end(), [](unsigned char c) {
    return std::isalnum(c) || c == '.' || c == '_' || c == '-';
  });
}

/// A file inside a pack: plain names joined by '/', so it stays in the folder and needs no
/// quoting in a URL. `sparkle.json` is the manifest itself and is never a listed file, under any
/// capitals (some disks do not tell them apart); `.part` is what a file is called while it arrives.
bool is_pack_path(std::string_view s) {
  std::string lower(s);
  std::transform(lower.begin(), lower.end(), lower.begin(), [](unsigned char c) { return std::tolower(c); });
  const std::string_view part = ".part";
  if (s.empty() || lower == "sparkle.json") return false;
  if (lower.size() >= part.size() && lower.compare(lower.size() - part.size(), part.size(), part) == 0) return false;
  while (true) {
    const std::size_t slash = s.find('/');
    if (!is_plain_name(s.substr(0, slash))) return false;
    if (slash == std::string_view::npos) return true;
    s.remove_prefix(slash + 1);
  }
}

/// Run a program from the PATH and wait for it. `stdin_path` becomes its input; `out` collects
/// what it prints.
bool run(std::vector<std::string> args, const char* stdin_path = nullptr, std::string* out = nullptr,
         int* exit_code = nullptr) {
  std::vector<char*> argv;
  for (auto& a : args) argv.push_back(a.data());
  argv.push_back(nullptr);

  int out_pipe[2] = {-1, -1};
  if (out && pipe(out_pipe) != 0) return false;
  posix_spawn_file_actions_t fa;
  posix_spawn_file_actions_init(&fa);
  if (stdin_path) posix_spawn_file_actions_addopen(&fa, STDIN_FILENO, stdin_path, O_RDONLY, 0);
  if (out) {
    posix_spawn_file_actions_adddup2(&fa, out_pipe[1], STDOUT_FILENO);
    posix_spawn_file_actions_addclose(&fa, out_pipe[0]);
    posix_spawn_file_actions_addclose(&fa, out_pipe[1]);
  }
  pid_t pid = 0;
  const bool spawned = posix_spawnp(&pid, argv[0], &fa, nullptr, argv.data(), environ) == 0;
  posix_spawn_file_actions_destroy(&fa);
  if (out) {
    close(out_pipe[1]);
    char buf[256];
    for (ssize_t n; spawned && (n = read(out_pipe[0], buf, sizeof(buf))) > 0;) out->append(buf, n);
    close(out_pipe[0]);
  }
  if (!spawned) return false;
  int status = 0;
  while (waitpid(pid, &status, 0) < 0) {
    if (errno != EINTR) return false;
  }
  if (exit_code) *exit_code = WIFEXITED(status) ? WEXITSTATUS(status) : -1;
  return WIFEXITED(status) && WEXITSTATUS(status) == 0;
}

constexpr int kCurlCannotResume = 33;  // the server does not serve a file from the middle

/// Fetch `url` to a file, giving up if it turns out to be more than `max_bytes`.
bool fetch(const std::string& url, const fs::path& to, std::uint64_t max_bytes, bool resume,
           int* exit_code = nullptr) {
  // curl holds a redirect's own short body to the same limit, and a host's redirect notice can be
  // bigger than a pack's smallest file. The size and checksum of what arrives are checked after.
  constexpr std::uint64_t kRoomForARedirect = 64 * 1024;
  max_bytes = std::max(max_bytes, kRoomForARedirect);
  // What is asked for over https stays on https, redirects included.
  const char* schemes = url.rfind("https://", 0) == 0 ? "=https" : "=https,http,file";
  std::vector<std::string> args = {"curl", "--fail", "--location", "--retry", "3", "--globoff",
                                   "--proto", schemes, "--proto-redir", schemes,
                                   "--max-filesize", std::to_string(max_bytes), "--output", to.string()};
  if (resume) args.insert(args.end(), {"--continue-at", "-"});
  args.insert(args.end(), {isatty(STDERR_FILENO) ? "--progress-bar" : "--silent", "--show-error", "--url", url});
  return run(std::move(args), nullptr, nullptr, exit_code);
}

bool file_matches(const fs::path& p, const PackFile& f) {
  std::error_code ec;
  if (fs::file_size(p, ec) != f.bytes || ec) return false;
  std::string hex;
  return sha256_file(p.string(), hex) && hex == f.sha256;
}

}  // namespace

std::uint64_t PackListing::total_bytes() const noexcept {
  std::uint64_t n = 0;
  for (const auto& f : files) n += f.bytes;
  return n;
}

bool PackListing::parse(std::string_view body, PackListing& out, std::string* err_out) {
  out = PackListing{};
  (void)json::get_string(body, "name", out.name);
  (void)get_text(body, "version", out.version);
  (void)get_text(body, "arch", out.arch);
  (void)get_text(body, "source", out.source);
  if (!is_plain_name(out.name)) return fail(err_out, "pack manifest has no usable \"name\"");

  std::string_view obj;
  if (json::get_object(body, "license", obj)) {
    (void)get_text(obj, "name", out.license_name);
    (void)get_text(obj, "file", out.license_file);
    (void)get_text(obj, "use", out.license_use);
  }
  if (json::get_object(body, "requires", obj)) {
    (void)get_text(obj, "glitter", out.requires_glitter);
    (void)get_text(obj, "tensorrt", out.requires_tensorrt);
  }
  if (out.requires_glitter.find_first_not_of("0123456789.") != std::string::npos) {
    return fail(err_out, "pack \"" + out.name + "\" needs Glitter \"" + out.requires_glitter +
                             "\", which is not a version number");
  }

  std::unordered_map<std::string, std::string> raw;
  if (!json::get_object(body, "files", obj) || !json::parse_flat_map(obj, raw) || raw.empty()) {
    return fail(err_out, "pack \"" + out.name + "\" lists no \"files\", so it cannot be installed");
  }
  for (const auto& [path, entry] : raw) {
    PackFile f;
    f.path = path;
    double bytes = -1.0;
    const bool hex_ok = json::get_string(entry, "sha256", f.sha256) && f.sha256.size() == 64 &&
                        std::all_of(f.sha256.begin(), f.sha256.end(), [](unsigned char c) {
                          return std::isdigit(c) || (c >= 'a' && c <= 'f');
                        });
    // A size is a whole number of bytes a disk could hold; NaN and infinity fail the comparisons.
    constexpr double kMaxFileBytes = 17592186044416.0;  // 16 TiB
    if (!is_pack_path(path) || !hex_ok || !json::get_number(entry, "bytes", bytes) ||
        !(bytes >= 1 && bytes <= kMaxFileBytes) || bytes != std::floor(bytes)) {
      return fail(err_out, "pack \"" + out.name + "\" lists a file it cannot install: " + path);
    }
    f.bytes = static_cast<std::uint64_t>(bytes);
    out.files.push_back(std::move(f));
  }
  std::sort(out.files.begin(), out.files.end(),
            [](const PackFile& a, const PackFile& b) { return a.path < b.path; });

  // The pack has to load wherever it lands, so everything its manifest points at comes with it.
  std::unordered_map<std::string, std::string> needs;
  if (json::get_object(body, "assets", obj)) (void)json::parse_flat_map(obj, needs);
  std::string weights;
  if (json::get_string(body, "weights", weights)) needs["weights"] = weights;
  for (const auto& [key, path] : needs) {
    if (!raw.count(path)) {
      return fail(err_out, "pack \"" + out.name + "\" is not self-contained: \"" + key +
                               "\" points at " + path + ", which is not one of its files");
    }
  }
  return true;
}

std::string install_source_url(std::string_view source) {
  std::string url;
  if (source.rfind("hf:", 0) == 0) {
    source.remove_prefix(3);
    const std::size_t at = source.find('@');
    url = "https://huggingface.co/" + std::string(source.substr(0, at)) + "/resolve/" +
          (at == std::string_view::npos ? "main" : std::string(source.substr(at + 1)));
  } else if (source.find("://") != std::string_view::npos) {
    url = std::string(source);
  } else {
    // A folder: its path, with whatever a URL would read as something else written as %XX.
    std::error_code ec;
    url = "file://";
    for (const unsigned char c : fs::weakly_canonical(fs::path(source), ec).string()) {
      if (std::isalnum(c) || c == '/' || c == '.' || c == '_' || c == '-' || c == '~') {
        url.push_back(static_cast<char>(c));
      } else {
        char hex[4];
        std::snprintf(hex, sizeof(hex), "%%%02X", c);
        url += hex;
      }
    }
  }
  if (url.back() != '/') url.push_back('/');
  return url;
}

bool sha256_file(const std::string& path, std::string& hex_out) {
  // The system's tool uses the CPU's SHA instructions: 8 s for a 17 GB file on a DGX Spark.
#if defined(__APPLE__)
  const std::vector<std::string> tool = {"shasum", "-a", "256"};
#else
  const std::vector<std::string> tool = {"sha256sum"};
#endif
  std::string out;
  if (!run(tool, path.c_str(), &out) || out.size() < 64) return false;
  hex_out = out.substr(0, 64);
  return true;
}

bool version_at_least(std::string_view have, std::string_view want) {
  const auto next = [](std::string_view& s) {
    const std::size_t dot = s.find('.');
    const int part = std::atoi(std::string(s.substr(0, dot)).c_str());
    s = (dot == std::string_view::npos) ? std::string_view{} : s.substr(dot + 1);
    return part;
  };
  while (!have.empty() || !want.empty()) {
    const int h = next(have), w = next(want);
    if (h != w) return h > w;
  }
  return true;
}

bool install_pack(std::string_view source, const std::string& packs_dir, InstallReport& out,
                  std::string* err_out) {
  out = InstallReport{};
  const std::string base = install_source_url(source);
  std::error_code ec;
  fs::create_directories(packs_dir, ec);
  if (ec) return fail(err_out, "cannot create " + packs_dir + ": " + ec.message());

  const fs::path incoming = fs::path(packs_dir) / (".incoming-" + std::to_string(getpid()) + ".json");
  bool got_manifest = fetch(base + "sparkle.json", incoming, kMaxManifestBytes, /*resume=*/false);
  got_manifest = got_manifest && fs::file_size(incoming, ec) <= kMaxManifestBytes && !ec;
  const std::string manifest = got_manifest ? slurp(incoming) : std::string{};
  fs::remove(incoming, ec);
  if (!got_manifest) return fail(err_out, "no sparkle.json at " + base);

  PackListing& l = out.listing;
  if (!PackListing::parse(manifest, l, err_out)) return false;
  if (!version_at_least(GLITTER_VERSION, l.requires_glitter)) {
    return fail(err_out, "pack \"" + l.name + "\" needs Glitter " + l.requires_glitter +
                             " or newer; this is " GLITTER_VERSION);
  }

  const fs::path dir = fs::path(packs_dir) / l.name;
  out.pack_dir = dir.string();

  // One install of a pack at a time. The lock goes when this process does, however it ends.
  const int lock = ::open((fs::path(packs_dir) / ("." + l.name + ".lock")).c_str(), O_CREAT | O_RDWR | O_CLOEXEC, 0644);
  struct Unlock {
    int fd;
    ~Unlock() { if (fd >= 0) ::close(fd); }
  } unlock{lock};
  if (lock < 0 || ::flock(lock, LOCK_EX | LOCK_NB) != 0) {
    return fail(err_out, "another install of " + l.name + " is running in " + packs_dir);
  }

  std::vector<const PackFile*> todo;
  std::uint64_t todo_bytes = 0;
  for (const auto& f : l.files) {
    if (file_matches(dir / f.path, f)) {
      ++out.kept;
    } else {
      todo.push_back(&f);
      todo_bytes += f.bytes;
    }
  }
  std::printf("%s %s: %zu files, %s", l.name.c_str(), l.version.c_str(), l.files.size(),
              human_bytes(l.total_bytes()).c_str());
  if (out.kept) std::printf(" (%d already here)", out.kept);
  std::printf("\n");
  const std::string installed = slurp(dir / "sparkle.json");
  if (!installed.empty() && installed != manifest) std::printf("  replaces the %s installed here\n", l.name.c_str());
  if (const auto space = fs::space(packs_dir, ec); !ec && space.available < todo_bytes) {
    return fail(err_out, "not enough room in " + packs_dir + ": " + l.name + " needs " +
                             human_bytes(todo_bytes) + ", " + human_bytes(space.available) + " free");
  }

  for (const PackFile* f : todo) {
    const fs::path dest = dir / f->path;
    const fs::path part = dest.string() + ".part";
    fs::create_directories(dest.parent_path(), ec);
    std::printf("  %s (%s)\n", f->path.c_str(), human_bytes(f->bytes).c_str());
    std::fflush(stdout);
    // Carry on from a part-fetched file. One that is already whole is only checked; one that is
    // too long is not this file.
    const std::uint64_t have = fs::exists(part, ec) ? fs::file_size(part, ec) : 0;
    if (have > f->bytes) fs::remove(part, ec);
    int curl_said = 0;
    if (have != f->bytes && !fetch(base + f->path, part, f->bytes, /*resume=*/true, &curl_said)) {
      // A source that cannot carry on from the middle gets asked for the whole file, once.
      if (curl_said == kCurlCannotResume) fs::remove(part, ec);
      if (curl_said != kCurlCannotResume || !fetch(base + f->path, part, f->bytes, /*resume=*/false)) {
        return fail(err_out, "could not fetch " + base + f->path);
      }
    }
    if (!file_matches(part, *f)) {
      fs::remove(part, ec);
      return fail(err_out, f->path + " from " + base + " does not match the checksum in the pack's manifest");
    }
    // The earlier manifest goes just before the first file changes: from here until the new one
    // is written the folder is not a pack, which is the truth while its files are changing.
    fs::remove(dir / "sparkle.json", ec);
    fs::rename(part, dest, ec);
    if (ec) return fail(err_out, "cannot write " + dest.string() + ": " + ec.message());
    ++out.fetched;
  }

  const fs::path manifest_part = dir / "sparkle.json.part";
  fs::create_directories(dir, ec);
  std::ofstream written(manifest_part, std::ios::binary);
  written << manifest;
  written.close();
  if (written.fail()) return fail(err_out, "cannot write " + manifest_part.string());
  fs::rename(manifest_part, dir / "sparkle.json", ec);
  if (ec) return fail(err_out, "cannot write " + (dir / "sparkle.json").string() + ": " + ec.message());
  return true;
}

bool verify_pack(const std::string& pack_dir, std::string* err_out) {
  const fs::path manifest = fs::path(pack_dir) / "sparkle.json";
  if (!fs::exists(manifest)) return fail(err_out, "no sparkle.json in " + pack_dir + ": not an installed pack");
  PackListing l;
  if (!PackListing::parse(slurp(manifest), l, err_out)) return false;
  for (const auto& f : l.files) {
    if (!file_matches(fs::path(pack_dir) / f.path, f)) {
      return fail(err_out, f.path + " in " + pack_dir + " is missing or does not match its checksum");
    }
  }
  return true;
}

bool Catalog::load(const std::string& path, Catalog& out, std::string* err_out) {
  out = Catalog{};
  const std::string body = slurp(path);
  std::string_view obj;
  if (!json::get_object(body, "sparkles", obj) || !json::parse_flat_map(obj, out.sparkles)) {
    return fail(err_out, "no catalog of Sparkles at " + path);
  }
  if (json::get_object(body, "bundles", obj)) (void)json::parse_flat_map(obj, out.bundles);
  return true;
}

bool Catalog::install(std::string_view what, const std::string& packs_dir,
                      std::vector<InstallReport>& out, std::string* err_out) const {
  out.clear();
  const std::string key(what);
  const auto install_one = [&](const std::string& name) {
    const auto it = sparkles.find(name);
    const bool is_source = name.find_first_of(":/") != std::string::npos;
    if (it == sparkles.end() && !is_source) {
      return fail(err_out, "\"" + name + "\" is not in the catalog. Name a pack or bundle from "
                               "`glitter install`, or give a source: hf:org/repo, a URL or a folder");
    }
    out.emplace_back();
    return install_pack(it != sparkles.end() ? it->second : name, packs_dir, out.back(), err_out);
  };

  const auto bundle = bundles.find(key);
  if (bundle == bundles.end()) return install_one(key);

  // A bundle: install each pack, then write the bundle file with the folders they landed in.
  std::string json_out = "{\n  \"schema\": \"glitter.bundle.v1\",\n  \"name\": \"" + json::escape(key) + "\"";
  std::string profile;
  if (json::get_string(bundle->second, "profile", profile)) {
    json_out += ",\n  \"profile\": \"" + json::escape(profile) + "\"";
  }
  for (const char* list : {"sparkles", "on_demand_sparkles"}) {
    std::vector<std::string> names;
    if (!json::get_string_array(bundle->second, list, names)) continue;
    json_out += std::string(",\n  \"") + list + "\": [";
    for (std::size_t i = 0; i < names.size(); ++i) {
      if (!install_one(names[i])) return false;
      json_out += (i ? ", \"" : "\"") + json::escape(out.back().listing.name) + "\"";
    }
    json_out += "]";
  }
  json_out += "\n}\n";
  const fs::path bundle_path = fs::path(packs_dir) / (key + ".json");
  std::ofstream f(bundle_path, std::ios::binary);
  f << json_out;
  if (!f.flush()) return fail(err_out, "cannot write " + bundle_path.string());
  return true;
}

}  // namespace glitter
