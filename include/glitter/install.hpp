#pragma once

#include <cstdint>
#include <string>
#include <string_view>
#include <unordered_map>
#include <vector>

/// Installing Sparkle packs: `glitter install <name>` fetches a pack's files into a folder, checks
/// every one against the checksum its manifest lists, and leaves a pack that loads where it sits.

namespace glitter {

/// One file of a pack, as listed under "files" in its `sparkle.json`.
struct PackFile {
  std::string path;  // relative to the pack folder
  std::uint64_t bytes{0};
  std::string sha256;  // lower-case hex
};

/// What installing reads from a pack's `sparkle.json`.
struct PackListing {
  std::string name;
  std::string version;
  std::string arch;
  std::string source;             // upstream model the pack was converted from
  std::string license_name;       // "license": {"name", "file", "use"}
  std::string license_file;
  std::string license_use;        // one line on what the licence allows
  std::string requires_glitter;   // lowest engine version that loads it
  std::string requires_tensorrt;  // TensorRT the pack's `.plan` engines were built with
  std::vector<PackFile> files;

  [[nodiscard]] std::uint64_t total_bytes() const noexcept;

  /// Refuses a manifest that could not be installed safely or would not load where it lands: no
  /// name, no files, a path that leaves the pack folder, or weights and assets that are not among
  /// the listed files.
  [[nodiscard]] static bool parse(std::string_view manifest_json, PackListing& out,
                                  std::string* err_out = nullptr);
};

/// Where a pack is fetched from, as a URL ending in '/': `hf:org/repo[@revision]`, an http(s)
/// URL, or a folder on this machine.
[[nodiscard]] std::string install_source_url(std::string_view source);

[[nodiscard]] bool sha256_file(const std::string& path, std::string& hex_out);

/// Dotted version compare: is `have` the same as or newer than `want`?
[[nodiscard]] bool version_at_least(std::string_view have, std::string_view want);

struct InstallReport {
  std::string pack_dir;
  PackListing listing;
  int fetched{0};
  int kept{0};  // already there with the right checksum
};

/// Fetch one pack into `<packs_dir>/<its name>`. Safe to run again: files that are already right
/// are kept, a part-fetched file carries on, and `sparkle.json` is written last, so a folder that
/// has one is complete.
[[nodiscard]] bool install_pack(std::string_view source, const std::string& packs_dir,
                                InstallReport& out, std::string* err_out = nullptr);

/// Check an installed pack's files against the checksums in its `sparkle.json`.
[[nodiscard]] bool verify_pack(const std::string& pack_dir, std::string* err_out = nullptr);

/// Short names for packs, and bundles of them (`sparkles/catalog.json`).
struct Catalog {
  std::unordered_map<std::string, std::string> sparkles;  // name -> source
  std::unordered_map<std::string, std::string> bundles;   // name -> its JSON object

  [[nodiscard]] static bool load(const std::string& path, Catalog& out,
                                 std::string* err_out = nullptr);

  /// Install a bundle, a named pack, or a source. A bundle installs each of its packs and writes
  /// `<packs_dir>/<bundle>.json`, ready for `glitter serve-presence --bundle`.
  [[nodiscard]] bool install(std::string_view what, const std::string& packs_dir,
                             std::vector<InstallReport>& out, std::string* err_out = nullptr) const;
};

}  // namespace glitter
