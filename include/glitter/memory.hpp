#pragma once

#include <cstddef>
#include <cstdint>
#include <vector>

#include "glitter/dtype.hpp"

namespace glitter {

using ModelId = std::uint32_t;
inline constexpr ModelId kInvalidModelId = UINT32_MAX;

/// Backing memory mode for allocations.
enum class MemKind : std::uint8_t {
  HostAligned = 0,          // 256B-aligned host allocation (macOS / CPU / test mode)
  Device = 1,               // Dedicated CUDA device allocation (cudaMalloc)
  Unified = 2,              // CUDA unified / managed memory (GB10 LPDDR5X preferred GPU)
  DisplayCarveout = 3,      // GB10 2 GiB L2-cached DISPLAY_FRM scanout heap (fails if unavailable)
  DevicePreferCarveout = 4, // Try DisplayCarveout first, transparently fall back to Device
  HostLocked = 5,           // For copies: one from or to other host memory waits for those of every other thread
};

/// Raw contiguous aligned memory slab owned by Glitter.
class MemorySlab {
 public:
  MemorySlab() = default;
  ~MemorySlab();

  MemorySlab(const MemorySlab&) = delete;
  MemorySlab& operator=(const MemorySlab&) = delete;
  MemorySlab(MemorySlab&& other) noexcept;
  MemorySlab& operator=(MemorySlab&& other) noexcept;

  [[nodiscard]] bool allocate(std::size_t bytes, MemKind kind);
  /// As it is if it is large enough. Gigabytes from the driver hold up whoever else asks it for something.
  [[nodiscard]] bool at_least(std::size_t bytes, MemKind kind) {
    return (kind_ == kind && size_bytes_ >= bytes) || allocate(bytes, kind);
  }
  void release() noexcept;

  [[nodiscard]] std::byte* data() noexcept { return ptr_; }
  [[nodiscard]] const std::byte* data() const noexcept { return ptr_; }
  [[nodiscard]] std::size_t size_bytes() const noexcept { return size_bytes_; }
  [[nodiscard]] MemKind kind() const noexcept { return kind_; }
  [[nodiscard]] bool valid() const noexcept { return ptr_ != nullptr; }

 private:
  std::byte* ptr_{nullptr};
  std::size_t size_bytes_{0};
  MemKind kind_{MemKind::HostAligned};
};

/// Resident weight arena holding N models in one contiguous slab with per-model live load/unload,
/// plus automatic GB10 DisplayCarveout spillover and ephemeral dynamic slabs for on-demand Sparkles
/// (100% released back to CUDA/Linux UMA immediately on `free_owner()`).
class WeightArena {
 public:
  [[nodiscard]] bool init(std::size_t capacity_bytes, MemKind kind);

  /// Allocate 256B-aligned weight memory tagged with `current_owner_` (or explicit `owner`).
  [[nodiscard]] std::byte* alloc(std::size_t bytes, std::size_t alignment = kAlignBytes) noexcept;
  [[nodiscard]] std::byte* alloc_for(ModelId owner, std::size_t bytes,
                                     std::size_t alignment = kAlignBytes) noexcept;

  /// Allocate a dedicated detachable slab tagged with `owner` (never reserves primary slab space;
  /// immediately freed back to CUDA/UMA on `free_owner(owner)`). Ideal for on-demand NVMe Sparkles.
  [[nodiscard]] std::byte* alloc_ephemeral_for(ModelId owner, std::size_t bytes,
                                               std::size_t alignment = kAlignBytes) noexcept;

  /// Free all regions & ephemeral slabs owned by `owner` and coalesce adjacent free space.
  std::size_t free_owner(ModelId owner) noexcept;

  void set_current_owner(ModelId owner) noexcept { current_owner_ = owner; }
  [[nodiscard]] ModelId current_owner() const noexcept { return current_owner_; }
  void set_current_ephemeral(bool ephemeral) noexcept { current_ephemeral_ = ephemeral; }
  [[nodiscard]] bool current_ephemeral() const noexcept { return current_ephemeral_; }
  void set_allow_dynamic_growth(bool allow) noexcept { allow_dynamic_growth_ = allow; }
  void set_use_display_carveout(bool enable) noexcept { use_display_carveout_ = enable; }

  [[nodiscard]] std::size_t used_bytes() const noexcept { return used_bytes_; }
  [[nodiscard]] std::size_t ephemeral_bytes() const noexcept { return ephemeral_bytes_; }
  [[nodiscard]] std::size_t carveout_bytes() const noexcept { return carveout_bytes_; }
  [[nodiscard]] std::size_t total_allocated_bytes() const noexcept {
    return used_bytes_ + ephemeral_bytes_ + carveout_bytes_;
  }
  [[nodiscard]] std::size_t capacity_bytes() const noexcept { return slab_.size_bytes(); }
  [[nodiscard]] std::size_t free_bytes() const noexcept { return slab_.size_bytes() - used_bytes_; }
  [[nodiscard]] std::size_t largest_free_block() const noexcept;
  [[nodiscard]] std::byte* base() noexcept { return slab_.data(); }
  [[nodiscard]] MemKind mem_kind() const noexcept { return slab_.kind(); }

 private:
  struct Region {
    std::size_t offset{0};
    std::size_t size{0};
    ModelId owner{kInvalidModelId};
    bool free{true};
  };

  struct EphemeralAlloc {
    ModelId owner{kInvalidModelId};
    MemorySlab slab;
    std::size_t aligned_offset{0};
    std::size_t size{0};
    bool is_carveout{false};
  };

  MemorySlab slab_;
  std::vector<Region> regions_;
  std::vector<EphemeralAlloc> ephemeral_;
  std::size_t used_bytes_{0};
  std::size_t ephemeral_bytes_{0};
  std::size_t carveout_bytes_{0};
  ModelId current_owner_{kInvalidModelId};
  bool current_ephemeral_{false};
  bool allow_dynamic_growth_{true};
  bool use_display_carveout_{true};
};

/// RAII helper that tags all `WeightArena::alloc` calls within a scope to `owner`.
class WeightOwnerScope {
 public:
  WeightOwnerScope(WeightArena& arena, ModelId owner, bool ephemeral = false) noexcept
      : arena_(arena),
        prev_(arena.current_owner()),
        prev_ephemeral_(arena.current_ephemeral()) {
    arena_.set_current_owner(owner);
    arena_.set_current_ephemeral(ephemeral);
  }
  ~WeightOwnerScope() {
    arena_.set_current_owner(prev_);
    arena_.set_current_ephemeral(prev_ephemeral_);
  }

  WeightOwnerScope(const WeightOwnerScope&) = delete;
  WeightOwnerScope& operator=(const WeightOwnerScope&) = delete;

 private:
  WeightArena& arena_;
  ModelId prev_;
  bool prev_ephemeral_{false};
};

/// Shared transient activation workspace reset between serial micro-quanta.
/// N models share ONE max-sized scratchpad instead of N static workspaces.
class Scratchpad {
 public:
  [[nodiscard]] bool init(std::size_t capacity_bytes, MemKind kind);

  [[nodiscard]] std::byte* alloc(std::size_t bytes, std::size_t alignment = kAlignBytes) noexcept;
  void reset() noexcept { offset_ = 0; }

  [[nodiscard]] std::size_t used_bytes() const noexcept { return offset_; }
  [[nodiscard]] std::size_t high_water_bytes() const noexcept { return high_water_; }
  [[nodiscard]] std::size_t capacity_bytes() const noexcept { return slab_.size_bytes(); }

 private:
  MemorySlab slab_;
  std::size_t offset_{0};
  std::size_t high_water_{0};
};

/// Global physical KV / recurrent-state page pool shared across ALL resident models.
///
/// Every page is a uniform byte block (e.g., 64 KiB or 256 KiB, 256B aligned).
/// Heterogeneous models (GQA LLM, MLA LLM, Drama3 TTS, streaming STT) map their
/// logical KV blocks onto physical page IDs from this single slab:
///   - Active pages are pinned (`ref_count > 0`) and cannot be evicted.
///   - Unpinned warm prefix pages stay resident until another model needs capacity,
///     at which point the global LRU page is reclaimed transparently.
class KvPagePool {
 public:
  static constexpr std::uint32_t kInvalidPage = UINT32_MAX;

  struct PageMeta {
    ModelId owner{kInvalidModelId};
    std::uint64_t prefix_hash{0};
    std::uint64_t last_touch_tick{0};
    std::uint32_t ref_count{0};
    bool allocated{false};
  };

  struct Stats {
    std::uint32_t total_pages{0};
    std::uint32_t free_pages{0};
    std::uint32_t pinned_pages{0};
    std::uint32_t evictable_pages{0};
    std::uint64_t evictions{0};
    std::size_t page_bytes{0};
  };

  [[nodiscard]] bool init(std::uint32_t num_pages, std::size_t page_bytes, MemKind kind);

  /// Allocate a physical page for `owner` (pinned with ref_count = 1).
  /// If free list is empty, evicts the least-recently-used unpinned page across any model.
  /// Returns `kInvalidPage` only if every page in the pool is currently pinned.
  [[nodiscard]] std::uint32_t alloc_page(ModelId owner, std::uint64_t prefix_hash = 0) noexcept;

  /// Increment ref count / refresh LRU timestamp on an existing page (e.g., prefix cache hit).
  bool pin_page(std::uint32_t page_id) noexcept;

  /// Decrement ref count. If `keep_warm` is true and ref_count hits 0, page remains cached
  /// as evictable LRU; otherwise it returns immediately to the free list.
  bool release_page(std::uint32_t page_id, bool keep_warm = true) noexcept;

  /// Immediately free all pages owned by `owner` (used when unloading a model).
  std::uint32_t purge_model(ModelId owner) noexcept;

  /// Look up a warm (or pinned) cached prefix page for `(owner, prefix_hash)`.
  [[nodiscard]] std::uint32_t find_prefix(ModelId owner, std::uint64_t prefix_hash) const noexcept;

  [[nodiscard]] std::byte* page_ptr(std::uint32_t page_id) noexcept {
    return slab_.data() + static_cast<std::size_t>(page_id) * page_bytes_;
  }
  [[nodiscard]] const std::byte* page_ptr(std::uint32_t page_id) const noexcept {
    return slab_.data() + static_cast<std::size_t>(page_id) * page_bytes_;
  }
  [[nodiscard]] std::byte* base_ptr() noexcept { return slab_.data(); }
  [[nodiscard]] std::size_t page_bytes() const noexcept { return page_bytes_; }
  [[nodiscard]] Stats stats() const noexcept;

 private:
  MemorySlab slab_;
  std::size_t page_bytes_{0};
  std::uint64_t tick_{1};
  std::uint64_t evictions_{0};
  std::vector<PageMeta> meta_;
  std::vector<std::uint32_t> free_list_;
};

}  // namespace glitter
