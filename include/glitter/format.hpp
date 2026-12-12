#pragma once

#include <array>
#include <cstddef>
#include <cstdint>
#include <string>
#include <string_view>
#include <vector>

#include "glitter/dtype.hpp"

namespace glitter {

inline constexpr std::array<char, 8> kGlitMagic = {'G', 'L', 'I', 'T', 'T', 'E', 'R', '\0'};
inline constexpr std::uint32_t kGlitVersion = 1;
inline constexpr std::size_t kGlitMaxNameLen = 96;
inline constexpr std::size_t kGlitMaxRank = 4;

enum class ModelKind : std::uint8_t {
  Llm = 0,
  Tts = 1,
  Stt = 2,
  VideoDit = 3,
  VideoVae = 4,
  Scorer = 5,
  Custom = 255,
};

[[nodiscard]] constexpr std::string_view model_kind_name(ModelKind kind) noexcept {
  switch (kind) {
    case ModelKind::Llm:
      return "llm";
    case ModelKind::Tts:
      return "tts";
    case ModelKind::Stt:
      return "stt";
    case ModelKind::VideoDit:
      return "video_dit";
    case ModelKind::VideoVae:
      return "video_vae";
    case ModelKind::Scorer:
      return "scorer";
    case ModelKind::Custom:
      return "custom";
  }
  return "custom";
}

/// 64-byte fixed binary header at byte offset 0 of a `.glit` pack.
struct alignas(8) GlitHeader {
  char magic[8];
  std::uint32_t version;
  std::uint32_t flags;
  std::uint64_t num_tensors;
  std::uint64_t data_offset;     // 256-byte aligned start of tensor payload slab
  std::uint64_t metadata_offset; // Optional JSON metadata blob offset (0 if none)
  std::uint64_t metadata_bytes;
  std::uint8_t model_kind;
  std::uint8_t reserved[15];
};
static_assert(sizeof(GlitHeader) == 64, "GlitHeader must be 64 bytes");

/// 160-byte fixed tensor directory record.
struct alignas(8) GlitTensorDesc {
  char name[kGlitMaxNameLen];
  std::uint8_t dtype;
  std::uint8_t rank;
  std::uint8_t reserved[6];
  std::uint64_t shape[kGlitMaxRank];
  std::uint64_t data_offset;  // Relative to GlitHeader::data_offset (256-byte aligned)
  std::uint64_t byte_size;
  float tensor_scale;         // Per-tensor scale (1.0f when unused; NVFP4 global scale)
  std::uint32_t flags;
};
static_assert(sizeof(GlitTensorDesc) == 160, "GlitTensorDesc must be 160 bytes");

struct TensorView {
  std::string_view name;
  DType dtype{DType::BF16};
  std::uint8_t rank{0};
  std::array<std::uint64_t, kGlitMaxRank> shape{};
  const void* data{nullptr};
  std::size_t rel_offset{0};  // Byte offset within contiguous 256B-aligned payload slab
  std::size_t byte_size{0};
  float tensor_scale{1.0f};

  [[nodiscard]] std::uint64_t num_elements() const noexcept {
    if (rank == 0) return 0;
    std::uint64_t n = 1;
    for (std::uint8_t i = 0; i < rank; ++i) n *= shape[i];
    return n;
  }
};

/// Zero-copy mmap reader for `.glit` canonical SM121 model packs.
class GlitFile {
 public:
  GlitFile() = default;
  ~GlitFile();

  GlitFile(const GlitFile&) = delete;
  GlitFile& operator=(const GlitFile&) = delete;
  GlitFile(GlitFile&& other) noexcept;
  GlitFile& operator=(GlitFile&& other) noexcept;

  /// Memory-map a `.glit` file read-only and validate header + alignment.
  [[nodiscard]] bool open(const std::string& path, std::string* err_out = nullptr);
  void close() noexcept;

  [[nodiscard]] bool is_open() const noexcept { return mapped_ != nullptr; }
  [[nodiscard]] ModelKind model_kind() const noexcept {
    return static_cast<ModelKind>(header_.model_kind);
  }
  [[nodiscard]] std::size_t num_tensors() const noexcept { return tensors_.size(); }
  [[nodiscard]] std::size_t total_file_bytes() const noexcept { return file_bytes_; }
  [[nodiscard]] std::string_view metadata_json() const noexcept { return metadata_; }

  [[nodiscard]] const TensorView* find(std::string_view name) const noexcept;
  [[nodiscard]] const std::vector<TensorView>& tensors() const noexcept { return tensors_; }
  [[nodiscard]] std::size_t payload_offset() const noexcept {
    return static_cast<std::size_t>(header_.data_offset);
  }
  [[nodiscard]] std::size_t payload_bytes() const noexcept {
    return file_bytes_ > header_.data_offset
               ? (file_bytes_ - static_cast<std::size_t>(header_.data_offset))
               : 0;
  }
  [[nodiscard]] const std::string& path() const noexcept { return path_; }

  /// Stream the entire 256B-aligned payload slab directly into a single contiguous WeightArena
  /// region via double-buffered parallel NVMe pread + async pinned H2D DMA.
  [[nodiscard]] bool load_payload_into(std::byte* dst, bool dst_is_device,
                                       std::string* err_out = nullptr) const;

  /// Stream a byte sub-range `[rel_offset, rel_offset + bytes)` of the payload slab into `dst`.
  /// Ideal for multi-stage on-demand Sparkles streaming individual stages from NVMe.
  [[nodiscard]] bool load_range_into(std::size_t rel_offset, std::size_t bytes, std::byte* dst,
                                     bool dst_is_device, std::string* err_out = nullptr) const;

  /// Non-blocking OS page-cache read-ahead hint (`POSIX_FADV_WILLNEED`) so an upcoming
  /// on-demand Sparkle swap-in hits RAM page cache at ~20+ GB/s instead of cold NVMe.
  static bool warm_nvme_cache(const std::string& path, std::size_t offset = 0,
                              std::size_t bytes = 0) noexcept;

  /// Advise OS that cached pages for `path` can be evicted (`POSIX_FADV_DONTNEED`).
  static bool drop_page_cache(const std::string& path) noexcept;

 private:
  std::string path_{};
  void* mapped_{nullptr};
  std::size_t file_bytes_{0};
  GlitHeader header_{};
  std::string_view metadata_{};
  std::vector<TensorView> tensors_{};
};

/// Simple streaming writer to pack tensors into a 256B-aligned `.glit` file.
class GlitWriter {
 public:
  struct PendingTensor {
    std::string name;
    DType dtype;
    std::vector<std::uint64_t> shape;
    const void* data;
    std::size_t byte_size;
    float tensor_scale{1.0f};
  };

  explicit GlitWriter(ModelKind kind = ModelKind::Custom) : kind_(kind) {}

  void set_metadata_json(std::string json) { metadata_json_ = std::move(json); }
  bool add_tensor(std::string name, DType dtype, std::vector<std::uint64_t> shape,
                  const void* data, std::size_t byte_size, float tensor_scale = 1.0f);

  [[nodiscard]] bool write(const std::string& path, std::string* err_out = nullptr) const;

 private:
  ModelKind kind_;
  std::string metadata_json_;
  std::vector<PendingTensor> entries_;
};

}  // namespace glitter
