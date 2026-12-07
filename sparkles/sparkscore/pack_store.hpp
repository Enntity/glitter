// SPDX-License-Identifier: Apache-2.0
#pragma once

#include <atomic>
#include <condition_variable>
#include <cstddef>
#include <cstdint>
#include <deque>
#include <list>
#include <memory>
#include <mutex>
#include <string>
#include <string_view>
#include <thread>
#include <unordered_map>
#include <vector>

namespace glitter::sparkscore {

/// Compute a 16-hex-char SHA-256 content-addressed pack ID over prefix tokens,
/// attention mode, and optional image content hashes.
[[nodiscard]] std::string compute_pack_id(const std::vector<std::uint32_t>& tokens,
                                          bool prefix_bidir,
                                          const std::vector<std::string>& image_sha256s = {});

/// Compute full 64-hex-char SHA-256 digest of raw bytes.
[[nodiscard]] std::string sha256_hex(const void* data, std::size_t len);

/// One compressed FP8 knowledge or image pack stored in UMA pinned host memory
/// (directly GPU-readable on GB10 without staging!) and optionally evicted to NVMe.
///
/// Layout inside the single 4096-byte page-aligned slab (ready for `O_DIRECT` I/O):
///   - GDN `h_fp8`:     [num_gdn_layers, nv, vd, kd]  uint8 (FP8 E4M3)
///   - GDN `h_scale`:   [num_gdn_layers, nv]          float32
///   - GDN `conv_bf16`: [num_gdn_layers, conv_dim, 3] uint16 (BF16)
///   - Attn `kv_fp8`:   [num_attn_layers, 2, num_tokens, nkv, hd] uint8 (FP8 E4M3)
///   - Attn `kv_scale`: [num_attn_layers, 2, num_tokens, nkv]     float32
struct PackLayout {
  std::uint32_t num_gdn_layers{48};
  std::uint32_t num_attn_layers{16};
  std::uint32_t nv{48};
  std::uint32_t vd{128};
  std::uint32_t kd{128};
  std::uint32_t conv_dim{10240};
  std::uint32_t nkv{4};
  std::uint32_t hd{256};
  std::uint32_t num_tokens{0};

  std::size_t off_h_fp8{0};
  std::size_t off_h_scale{0};
  std::size_t off_conv_bf16{0};
  std::size_t off_kv_fp8{0};
  std::size_t off_kv_scale{0};
  std::size_t total_bytes{0};

  static PackLayout compute(std::uint32_t num_tokens, std::uint32_t num_gdn_layers = 48,
                            std::uint32_t num_attn_layers = 16, std::uint32_t nv = 48,
                            std::uint32_t vd = 128, std::uint32_t kd = 128,
                            std::uint32_t conv_dim = 10240, std::uint32_t nkv = 4,
                            std::uint32_t hd = 256) noexcept;

  std::size_t gdn_h_layer_elems() const noexcept {
    return static_cast<std::size_t>(nv) * vd * kd;
  }
  std::size_t gdn_conv_layer_elems() const noexcept {
    return static_cast<std::size_t>(conv_dim) * 3u;
  }
  std::size_t attn_kv_layer_elems() const noexcept {
    return static_cast<std::size_t>(num_tokens) * nkv * hd;
  }
  std::size_t attn_scale_layer_elems() const noexcept {
    return static_cast<std::size_t>(num_tokens) * nkv;
  }
};

struct PackSlabPool;

struct PackEntry {
  std::string id;
  std::uint32_t num_tokens{0};
  std::uint32_t end_pos{0};  // Next MRoPE position after pack (== num_tokens for text)
  bool prefix_bidir{true};
  bool is_image_pack{false};
  PackLayout layout{};

  // 4096-byte page-aligned UMA pinned RAM buffer (`host_ptr` and `dev_ptr` map the same memory).
  void* host_ptr{nullptr};
  void* dev_ptr{nullptr};
  std::size_t slab_capacity{0};
  bool cuda_pinned{false};
  std::shared_ptr<PackSlabPool> slab_pool;

  ~PackEntry();
  PackEntry() = default;
  PackEntry(const PackEntry&) = delete;
  PackEntry& operator=(const PackEntry&) = delete;

  // Device-accessible sub-pointers for layer `gdn_idx` (0..47) and `attn_idx` (0..15)
  unsigned char* dev_h_fp8(std::uint32_t gdn_idx) const noexcept {
    return static_cast<unsigned char*>(dev_ptr) + layout.off_h_fp8 +
           static_cast<std::size_t>(gdn_idx) * layout.gdn_h_layer_elems();
  }
  float* dev_h_scale(std::uint32_t gdn_idx) const noexcept {
    return reinterpret_cast<float*>(static_cast<unsigned char*>(dev_ptr) + layout.off_h_scale) +
           static_cast<std::size_t>(gdn_idx) * layout.nv;
  }
  std::uint16_t* dev_conv_bf16(std::uint32_t gdn_idx) const noexcept {
    return reinterpret_cast<std::uint16_t*>(static_cast<unsigned char*>(dev_ptr) +
                                            layout.off_conv_bf16) +
           static_cast<std::size_t>(gdn_idx) * layout.gdn_conv_layer_elems();
  }
  unsigned char* dev_k_fp8(std::uint32_t attn_idx) const noexcept {
    return static_cast<unsigned char*>(dev_ptr) + layout.off_kv_fp8 +
           static_cast<std::size_t>(attn_idx) * 2u * layout.attn_kv_layer_elems();
  }
  unsigned char* dev_v_fp8(std::uint32_t attn_idx) const noexcept {
    return dev_k_fp8(attn_idx) + layout.attn_kv_layer_elems();
  }
  float* dev_k_scale(std::uint32_t attn_idx) const noexcept {
    return reinterpret_cast<float*>(static_cast<unsigned char*>(dev_ptr) + layout.off_kv_scale) +
           static_cast<std::size_t>(attn_idx) * 2u * layout.attn_scale_layer_elems();
  }
  float* dev_v_scale(std::uint32_t attn_idx) const noexcept {
    return dev_k_scale(attn_idx) + layout.attn_scale_layer_elems();
  }
};

struct PackStoreConfig {
  bool enabled{true};
  std::size_t max_ram_bytes{8ull * 1024ull * 1024ull * 1024ull};  // 8 GiB UMA RAM budget
  std::size_t max_entries{256};                                   // Soft count cap (0 = budget only)
  std::string disk_dir;                                           // Optional NVMe spillover dir
  std::size_t max_disk_bytes{0};                                  // NVMe spillover byte budget
  int read_threads{4};                                            // Parallel pread threads
};

struct PackStoreStats {
  std::size_t ram_entries{0};
  std::size_t ram_bytes{0};
  std::size_t disk_entries{0};
  std::size_t disk_bytes{0};
  std::uint64_t ram_hits{0};
  std::uint64_t disk_hits{0};
  std::uint64_t misses{0};
  std::uint64_t evictions{0};
};

/// Thread-safe, zero-copy UMA + async NVMe `O_DIRECT` content-addressed FP8 pack store.
class PackStore {
 public:
  PackStore() = default;
  ~PackStore();

  PackStore(const PackStore&) = delete;
  PackStore& operator=(const PackStore&) = delete;

  void configure(const PackStoreConfig& cfg);
  void shutdown();

  [[nodiscard]] bool enabled() const noexcept { return cfg_.enabled; }

  /// Allocate an unpopulated PackEntry slab (4096-byte page-aligned UMA pinned RAM).
  [[nodiscard]] std::shared_ptr<PackEntry> allocate_entry(const std::string& id,
                                                          std::uint32_t num_tokens,
                                                          std::uint32_t end_pos, bool prefix_bidir,
                                                          bool is_image_pack,
                                                          const PackLayout& layout,
                                                          std::string* err_out = nullptr);

  /// Look up pack in RAM or reload from NVMe tier. Returns nullptr on miss.
  [[nodiscard]] std::shared_ptr<PackEntry> get(const std::string& id, bool* from_disk = nullptr);

  /// Fast check without loading from disk.
  [[nodiscard]] bool contains(const std::string& id) const;

  /// Insert a freshly built PackEntry into RAM LRU (evicting older entries to NVMe if configured).
  void put(std::shared_ptr<PackEntry> entry);

  /// Remove a pack from RAM and NVMe.
  bool erase(const std::string& id);

  [[nodiscard]] PackStoreStats stats() const;
  [[nodiscard]] int active_disk_reads() const noexcept {
    return active_disk_reads_.load(std::memory_order_acquire);
  }

 private:
  struct DiskMeta {
    std::string path;
    std::uint32_t num_tokens{0};
    std::uint32_t end_pos{0};
    bool prefix_bidir{true};
    bool is_image_pack{false};
    PackLayout layout{};
    std::size_t file_bytes{0};
  };

  void start_writer_thread();
  void writer_loop();
  void evict_ram_locked(std::size_t reserve_bytes);
  void evict_disk_locked(std::size_t reserve_bytes);
  [[nodiscard]] bool write_entry_disk(const PackEntry& e, const std::string& path);
  [[nodiscard]] std::shared_ptr<PackEntry> load_entry_disk(const std::string& id,
                                                           const DiskMeta& dm);

  PackStoreConfig cfg_{};
  mutable std::mutex mu_;
  std::list<std::string> ram_lru_;  // front = MRU, back = LRU
  struct RamSlot {
    std::shared_ptr<PackEntry> entry;
    std::list<std::string>::iterator lru_it;
  };
  std::unordered_map<std::string, RamSlot> ram_map_;
  std::size_t ram_bytes_{0};

  std::list<std::string> disk_lru_;
  struct DiskSlot {
    DiskMeta meta;
    std::list<std::string>::iterator lru_it;
  };
  std::unordered_map<std::string, DiskSlot> disk_map_;
  std::size_t disk_bytes_{0};

  // Pending async NVMe writes (kept accessible by ID until flushed to disk!)
  std::unordered_map<std::string, std::shared_ptr<PackEntry>> pending_writes_;
  std::deque<std::shared_ptr<PackEntry>> write_queue_;
  std::condition_variable write_cv_;
  std::thread writer_thread_;
  bool stop_writer_{false};

  std::uint64_t ram_hits_{0};
  std::uint64_t disk_hits_{0};
  std::uint64_t misses_{0};
  std::uint64_t evictions_{0};

  std::shared_ptr<PackSlabPool> slab_pool_;
  std::atomic<int> active_disk_reads_{0};
};

}  // namespace glitter::sparkscore
