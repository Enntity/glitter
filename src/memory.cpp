#include "glitter/memory.hpp"

#include <algorithm>
#include <cstdlib>
#include <cstring>

#include "glitter/display_carveout.hpp"

namespace glitter {

#if GLITTER_HAS_CUDA
namespace detail {
std::byte* cuda_alloc_slab(std::size_t bytes, MemKind kind);
void cuda_free_slab(std::byte* ptr, MemKind kind) noexcept;
}  // namespace detail
#endif

MemorySlab::~MemorySlab() { release(); }

MemorySlab::MemorySlab(MemorySlab&& other) noexcept
    : ptr_(other.ptr_), size_bytes_(other.size_bytes_), kind_(other.kind_) {
  other.ptr_ = nullptr;
  other.size_bytes_ = 0;
}

MemorySlab& MemorySlab::operator=(MemorySlab&& other) noexcept {
  if (this != &other) {
    release();
    ptr_ = other.ptr_;
    size_bytes_ = other.size_bytes_;
    kind_ = other.kind_;
    other.ptr_ = nullptr;
    other.size_bytes_ = 0;
  }
  return *this;
}

bool MemorySlab::allocate(std::size_t bytes, MemKind kind) {
  release();
  if (bytes == 0) return false;

  const std::size_t aligned = align_up(bytes, kAlignBytes);

  if (kind == MemKind::HostAligned) {
    void* p = nullptr;
    if (::posix_memalign(&p, kAlignBytes, aligned) != 0 || p == nullptr) {
      return false;
    }
    ptr_ = static_cast<std::byte*>(p);
    size_bytes_ = aligned;
    kind_ = kind;
    return true;
  }

  if (kind == MemKind::DisplayCarveout || kind == MemKind::DevicePreferCarveout) {
    std::byte* p = DisplayCarveout::instance().alloc(aligned, kAlignBytes);
    if (p) {
      ptr_ = p;
      size_bytes_ = aligned;
      kind_ = MemKind::DisplayCarveout;
      return true;
    }
    if (kind == MemKind::DisplayCarveout) {
      return false;
    }
    kind = MemKind::Device;
  }

#if GLITTER_HAS_CUDA
  std::byte* p = detail::cuda_alloc_slab(aligned, kind);
  if (!p) return false;
  ptr_ = p;
  size_bytes_ = aligned;
  kind_ = kind;
  return true;
#else
  (void)aligned;
  return false;
#endif
}

void MemorySlab::release() noexcept {
  if (!ptr_) return;
  if (kind_ == MemKind::HostAligned) {
    std::free(ptr_);
  } else if (kind_ == MemKind::DisplayCarveout) {
    (void)DisplayCarveout::instance().free(ptr_);
  } else {
#if GLITTER_HAS_CUDA
    detail::cuda_free_slab(ptr_, kind_);
#endif
  }
  ptr_ = nullptr;
  size_bytes_ = 0;
}

bool WeightArena::init(std::size_t capacity_bytes, MemKind kind) {
  used_bytes_ = 0;
  ephemeral_bytes_ = 0;
  carveout_bytes_ = 0;
  current_owner_ = kInvalidModelId;
  current_ephemeral_ = false;
  regions_.clear();
  ephemeral_.clear();
  if (!slab_.allocate(capacity_bytes, kind)) return false;
  regions_.push_back(Region{0, slab_.size_bytes(), kInvalidModelId, true});
  return true;
}

std::byte* WeightArena::alloc(std::size_t bytes, std::size_t alignment) noexcept {
  if (current_ephemeral_) {
    return alloc_ephemeral_for(current_owner_, bytes, alignment);
  }
  return alloc_for(current_owner_, bytes, alignment);
}

std::byte* WeightArena::alloc_ephemeral_for(ModelId owner, std::size_t bytes,
                                            std::size_t alignment) noexcept {
  if (bytes == 0) return nullptr;
  const std::size_t align = std::max(alignment, kAlignBytes);
  const std::size_t size_aligned = align_up(bytes, kAlignBytes);
  const std::size_t alloc_bytes = size_aligned + (align > kAlignBytes ? align : 0);

  MemKind target_kind = slab_.valid() ? slab_.kind() : MemKind::HostAligned;
  if (target_kind == MemKind::DisplayCarveout) target_kind = MemKind::Device;
  if (use_display_carveout_ && target_kind == MemKind::Device) {
    target_kind = MemKind::DevicePreferCarveout;
  }

  MemorySlab s;
  if (!s.allocate(alloc_bytes, target_kind)) return nullptr;

  const auto base_addr = reinterpret_cast<std::uintptr_t>(s.data());
  const std::uintptr_t aligned_addr = align_up(base_addr, align);
  const std::size_t off = static_cast<std::size_t>(aligned_addr - base_addr);
  const bool is_carv = (s.kind() == MemKind::DisplayCarveout);
  const std::size_t slab_sz = s.size_bytes();

  if (is_carv) {
    carveout_bytes_ += slab_sz;
  } else {
    ephemeral_bytes_ += slab_sz;
  }
  ephemeral_.push_back(EphemeralAlloc{owner, std::move(s), off, slab_sz, is_carv});
  return ephemeral_.back().slab.data() + off;
}

std::byte* WeightArena::alloc_for(ModelId owner, std::size_t bytes, std::size_t alignment) noexcept {
  if (!slab_.valid() || bytes == 0) return nullptr;
  const std::size_t align = std::max(alignment, kAlignBytes);
  const std::size_t size_aligned = align_up(bytes, kAlignBytes);

  // If GB10 DisplayCarveout is active and can satisfy this allocation directly, place it in the
  // 2 GiB L2-cached scanout heap first to save real system RAM!
  if (use_display_carveout_ && slab_.kind() != MemKind::HostAligned &&
      DisplayCarveout::instance().active() &&
      DisplayCarveout::instance().largest_free_block() >= size_aligned) {
    MemorySlab carv;
    if (carv.allocate(size_aligned, MemKind::DisplayCarveout)) {
      const std::size_t slab_sz = carv.size_bytes();
      carveout_bytes_ += slab_sz;
      ephemeral_.push_back(EphemeralAlloc{owner, std::move(carv), 0, slab_sz, true});
      return ephemeral_.back().slab.data();
    }
  }

  for (std::size_t i = 0; i < regions_.size(); ++i) {
    if (!regions_[i].free) continue;
    const std::size_t reg_off = regions_[i].offset;
    const std::size_t reg_end = reg_off + regions_[i].size;
    const std::size_t start = align_up(reg_off, align);
    if (start > reg_end || size_aligned > reg_end - start) continue;

    const std::size_t lead = start - reg_off;
    const std::size_t trail = reg_end - (start + size_aligned);
    std::vector<Region> repl;
    if (lead > 0) repl.push_back(Region{reg_off, lead, kInvalidModelId, true});
    repl.push_back(Region{start, size_aligned, owner, false});
    if (trail > 0) repl.push_back(Region{start + size_aligned, trail, kInvalidModelId, true});

    regions_.erase(regions_.begin() + static_cast<std::ptrdiff_t>(i));
    regions_.insert(regions_.begin() + static_cast<std::ptrdiff_t>(i), repl.begin(), repl.end());
    used_bytes_ += size_aligned;
    return slab_.data() + start;
  }

  if (allow_dynamic_growth_) {
    return alloc_ephemeral_for(owner, bytes, alignment);
  }
  return nullptr;
}

std::size_t WeightArena::free_owner(ModelId owner) noexcept {
  if (owner == kInvalidModelId) return 0;
  std::size_t reclaimed = 0;
  for (auto& r : regions_) {
    if (!r.free && r.owner == owner) {
      r.free = true;
      r.owner = kInvalidModelId;
      reclaimed += r.size;
    }
  }
  if (reclaimed > 0) {
    used_bytes_ -= reclaimed;
    // Coalesce adjacent free regions in one linear pass.
    std::size_t write = 0;
    for (std::size_t read = 0; read < regions_.size(); ++read) {
      if (write > 0 && regions_[write - 1].free && regions_[read].free) {
        regions_[write - 1].size += regions_[read].size;
      } else {
        regions_[write++] = regions_[read];
      }
    }
    regions_.resize(write);
  }

  // Immediately release any ephemeral or DisplayCarveout slabs owned by `owner` back to CUDA/UMA.
  std::size_t eph_write = 0;
  for (std::size_t i = 0; i < ephemeral_.size(); ++i) {
    if (ephemeral_[i].owner == owner) {
      reclaimed += ephemeral_[i].size;
      if (ephemeral_[i].is_carveout) {
        carveout_bytes_ -= ephemeral_[i].size;
      } else {
        ephemeral_bytes_ -= ephemeral_[i].size;
      }
      ephemeral_[i].slab.release();
    } else {
      if (eph_write != i) ephemeral_[eph_write] = std::move(ephemeral_[i]);
      ++eph_write;
    }
  }
  ephemeral_.resize(eph_write);
  return reclaimed;
}

std::size_t WeightArena::largest_free_block() const noexcept {
  std::size_t best = 0;
  for (const auto& r : regions_) {
    if (r.free && r.size > best) best = r.size;
  }
  return best;
}

bool Scratchpad::init(std::size_t capacity_bytes, MemKind kind) {
  offset_ = 0;
  high_water_ = 0;
  return slab_.allocate(capacity_bytes, kind);
}

std::byte* Scratchpad::alloc(std::size_t bytes, std::size_t alignment) noexcept {
  if (!slab_.valid() || bytes == 0) return nullptr;
  const std::size_t start = align_up(offset_, alignment);
  if (start > slab_.size_bytes() || bytes > slab_.size_bytes() - start) {
    return nullptr;
  }
  offset_ = start + bytes;
  if (offset_ > high_water_) high_water_ = offset_;
  return slab_.data() + start;
}

bool KvPagePool::init(std::uint32_t num_pages, std::size_t page_bytes, MemKind kind) {
  if (num_pages == 0 || page_bytes == 0 || (page_bytes % kAlignBytes) != 0) {
    return false;
  }
  const std::size_t total = static_cast<std::size_t>(num_pages) * page_bytes;
  if (!slab_.allocate(total, kind)) {
    return false;
  }

  page_bytes_ = page_bytes;
  tick_ = 1;
  evictions_ = 0;
  meta_.assign(num_pages, PageMeta{});
  free_list_.clear();
  free_list_.reserve(num_pages);
  for (std::uint32_t i = num_pages; i > 0; --i) {
    free_list_.push_back(i - 1);
  }
  return true;
}

std::uint32_t KvPagePool::alloc_page(ModelId owner, std::uint64_t prefix_hash) noexcept {
  std::uint32_t pid = kInvalidPage;

  if (!free_list_.empty()) {
    pid = free_list_.back();
    free_list_.pop_back();
  } else {
    // Evict global LRU unpinned page across all resident models.
    std::uint64_t oldest_tick = UINT64_MAX;
    for (std::uint32_t i = 0; i < meta_.size(); ++i) {
      const PageMeta& m = meta_[i];
      if (m.allocated && m.ref_count == 0 && m.last_touch_tick < oldest_tick) {
        oldest_tick = m.last_touch_tick;
        pid = i;
      }
    }
    if (pid == kInvalidPage) {
      return kInvalidPage;  // All pages are currently pinned.
    }
    ++evictions_;
  }

  PageMeta& m = meta_[pid];
  m.owner = owner;
  m.prefix_hash = prefix_hash;
  m.last_touch_tick = ++tick_;
  m.ref_count = 1;
  m.allocated = true;
  return pid;
}

bool KvPagePool::pin_page(std::uint32_t page_id) noexcept {
  if (page_id >= meta_.size() || !meta_[page_id].allocated) return false;
  ++meta_[page_id].ref_count;
  meta_[page_id].last_touch_tick = ++tick_;
  return true;
}

bool KvPagePool::release_page(std::uint32_t page_id, bool keep_warm) noexcept {
  if (page_id >= meta_.size() || !meta_[page_id].allocated || meta_[page_id].ref_count == 0) {
    return false;
  }
  PageMeta& m = meta_[page_id];
  --m.ref_count;
  m.last_touch_tick = ++tick_;
  if (m.ref_count == 0 && !keep_warm) {
    m = PageMeta{};
    free_list_.push_back(page_id);
  }
  return true;
}

std::uint32_t KvPagePool::purge_model(ModelId owner) noexcept {
  std::uint32_t freed = 0;
  for (std::uint32_t i = 0; i < meta_.size(); ++i) {
    if (meta_[i].allocated && meta_[i].owner == owner) {
      meta_[i] = PageMeta{};
      free_list_.push_back(i);
      ++freed;
    }
  }
  return freed;
}

std::uint32_t KvPagePool::find_prefix(ModelId owner, std::uint64_t prefix_hash) const noexcept {
  if (prefix_hash == 0) return kInvalidPage;
  for (std::uint32_t i = 0; i < meta_.size(); ++i) {
    const PageMeta& m = meta_[i];
    if (m.allocated && m.owner == owner && m.prefix_hash == prefix_hash) {
      return i;
    }
  }
  return kInvalidPage;
}

KvPagePool::Stats KvPagePool::stats() const noexcept {
  Stats s{};
  s.total_pages = static_cast<std::uint32_t>(meta_.size());
  s.free_pages = static_cast<std::uint32_t>(free_list_.size());
  s.evictions = evictions_;
  s.page_bytes = page_bytes_;
  for (const auto& m : meta_) {
    if (!m.allocated) continue;
    if (m.ref_count > 0) {
      ++s.pinned_pages;
    } else {
      ++s.evictable_pages;
    }
  }
  return s;
}

}  // namespace glitter
