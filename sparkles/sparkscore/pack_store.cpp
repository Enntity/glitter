// SPDX-License-Identifier: Apache-2.0
#include "pack_store.hpp"

#include <fcntl.h>
#include <sys/stat.h>
#include <unistd.h>

#include <algorithm>
#include <array>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>

#if GLITTER_HAS_CUDA
#include <cuda_runtime.h>
#endif

namespace glitter::sparkscore {

namespace {

constexpr std::size_t kPageAlign = 4096u;
constexpr std::size_t kAlign256 = 256u;

inline std::size_t align_up(std::size_t n, std::size_t a) noexcept {
  return (n + a - 1u) & ~(a - 1u);
}

// Self-contained FIPS 180-4 SHA-256 (zero external OpenSSL dependency)
struct Sha256 {
  std::uint32_t h[8] = {0x6a09e667u, 0xbb67ae85u, 0x3c6ef372u, 0xa54ff53au,
                        0x510e527fu, 0x9b05688cu, 0x1f83d9abu, 0x5be0cd19u};
  std::uint64_t total_len{0};
  std::uint8_t buf[64]{};
  std::size_t buf_len{0};

  static inline std::uint32_t rotr(std::uint32_t x, unsigned n) noexcept {
    return (x >> n) | (x << (32u - n));
  }

  void compress(const std::uint8_t blk[64]) noexcept {
    static constexpr std::uint32_t k[64] = {
        0x428a2f98u, 0x71374491u, 0xb5c0fbcfu, 0xe9b5dba5u, 0x3956c25bu, 0x59f111f1u, 0x923f82a4u,
        0xab1c5ed5u, 0xd807aa98u, 0x12835b01u, 0x243185beu, 0x550c7dc3u, 0x72be5d74u, 0x80deb1feu,
        0x9bdc06a7u, 0xc19bf174u, 0xe49b69c1u, 0xefbe4786u, 0x0fc19dc6u, 0x240ca1ccu, 0x2de92c6fu,
        0x4a7484aau, 0x5cb0a9dcu, 0x76f988dau, 0x983e5152u, 0xa831c66du, 0xb00327c8u, 0xbf597fc7u,
        0xc6e00bf3u, 0xd5a79147u, 0x06ca6351u, 0x14292967u, 0x27b70a85u, 0x2e1b2138u, 0x4d2c6dfcu,
        0x53380d13u, 0x650a7354u, 0x766a0abbu, 0x81c2c92eu, 0x92722c85u, 0xa2bfe8a1u, 0xa81a664bu,
        0xc24b8b70u, 0xc76c51a3u, 0xd192e819u, 0xd6990624u, 0xf40e3585u, 0x106aa070u, 0x19a4c116u,
        0x1e376c08u, 0x2748774cu, 0x34b0bcb5u, 0x391c0cb3u, 0x4ed8aa4au, 0x5b9cca4fu, 0x682e6ff3u,
        0x748f82eeu, 0x78a5636fu, 0x84c87814u, 0x8cc70208u, 0x90befffau, 0xa4506cebu, 0xbef9a3f7u,
        0xc67178f2u};
    std::uint32_t w[64];
    for (int i = 0; i < 16; ++i) {
      w[i] = (static_cast<std::uint32_t>(blk[4 * i]) << 24) |
             (static_cast<std::uint32_t>(blk[4 * i + 1]) << 16) |
             (static_cast<std::uint32_t>(blk[4 * i + 2]) << 8) |
             static_cast<std::uint32_t>(blk[4 * i + 3]);
    }
    for (int i = 16; i < 64; ++i) {
      const std::uint32_t s0 = rotr(w[i - 15], 7) ^ rotr(w[i - 15], 18) ^ (w[i - 15] >> 3);
      const std::uint32_t s1 = rotr(w[i - 2], 17) ^ rotr(w[i - 2], 19) ^ (w[i - 2] >> 10);
      w[i] = w[i - 16] + s0 + w[i - 7] + s1;
    }
    std::uint32_t a = h[0], b = h[1], c = h[2], d = h[3];
    std::uint32_t e = h[4], f = h[5], g = h[6], hh = h[7];
    for (int i = 0; i < 64; ++i) {
      const std::uint32_t S1 = rotr(e, 6) ^ rotr(e, 11) ^ rotr(e, 25);
      const std::uint32_t ch = (e & f) ^ ((~e) & g);
      const std::uint32_t t1 = hh + S1 + ch + k[i] + w[i];
      const std::uint32_t S0 = rotr(a, 2) ^ rotr(a, 13) ^ rotr(a, 22);
      const std::uint32_t maj = (a & b) ^ (a & c) ^ (b & c);
      const std::uint32_t t2 = S0 + maj;
      hh = g;
      g = f;
      f = e;
      e = d + t1;
      d = c;
      c = b;
      b = a;
      a = t1 + t2;
    }
    h[0] += a;
    h[1] += b;
    h[2] += c;
    h[3] += d;
    h[4] += e;
    h[5] += f;
    h[6] += g;
    h[7] += hh;
  }

  void update(const void* data, std::size_t len) noexcept {
    const auto* p = static_cast<const std::uint8_t*>(data);
    total_len += len;
    if (buf_len > 0) {
      const std::size_t take = std::min(64u - buf_len, len);
      std::memcpy(buf + buf_len, p, take);
      buf_len += take;
      p += take;
      len -= take;
      if (buf_len == 64u) {
        compress(buf);
        buf_len = 0;
      }
    }
    while (len >= 64u) {
      compress(p);
      p += 64u;
      len -= 64u;
    }
    if (len > 0) {
      std::memcpy(buf, p, len);
      buf_len = len;
    }
  }

  std::array<std::uint8_t, 32> finish() noexcept {
    const std::uint64_t bit_len = total_len * 8ull;
    const std::uint8_t one = 0x80u;
    update(&one, 1);
    const std::uint8_t zero = 0u;
    while (buf_len != 56u) update(&zero, 1);
    std::uint8_t len_be[8];
    for (int i = 0; i < 8; ++i) {
      len_be[i] = static_cast<std::uint8_t>((bit_len >> (56 - 8 * i)) & 0xFFu);
    }
    update(len_be, 8);
    std::array<std::uint8_t, 32> out{};
    for (int i = 0; i < 8; ++i) {
      out[4 * i] = static_cast<std::uint8_t>((h[i] >> 24) & 0xFFu);
      out[4 * i + 1] = static_cast<std::uint8_t>((h[i] >> 16) & 0xFFu);
      out[4 * i + 2] = static_cast<std::uint8_t>((h[i] >> 8) & 0xFFu);
      out[4 * i + 3] = static_cast<std::uint8_t>(h[i] & 0xFFu);
    }
    return out;
  }
};

std::string bytes_to_hex(const std::uint8_t* p, std::size_t n) {
  static constexpr char kHex[] = "0123456789abcdef";
  std::string out;
  out.resize(n * 2u);
  for (std::size_t i = 0; i < n; ++i) {
    out[2 * i] = kHex[(p[i] >> 4) & 0xFu];
    out[2 * i + 1] = kHex[p[i] & 0xFu];
  }
  return out;
}

bool pwrite_all(int fd, const void* buf, std::size_t len, std::size_t off) {
  const auto* p = static_cast<const unsigned char*>(buf);
  std::size_t done = 0;
  while (done < len) {
    const ssize_t w = ::pwrite(fd, p + done, len - done, static_cast<off_t>(off + done));
    if (w <= 0) return false;
    done += static_cast<std::size_t>(w);
  }
  return true;
}

bool pread_all(int fd, void* buf, std::size_t len, std::size_t off) {
  auto* p = static_cast<unsigned char*>(buf);
  std::size_t done = 0;
  while (done < len) {
    const ssize_t r = ::pread(fd, p + done, len - done, static_cast<off_t>(off + done));
    if (r <= 0) return false;
    done += static_cast<std::size_t>(r);
  }
  return true;
}

}  // namespace

std::string sha256_hex(const void* data, std::size_t len) {
  Sha256 s;
  s.update(data, len);
  const auto dig = s.finish();
  return bytes_to_hex(dig.data(), dig.size());
}

std::string compute_pack_id(const std::vector<std::uint32_t>& tokens, bool prefix_bidir,
                            const std::vector<std::string>& image_sha256s) {
  Sha256 s;
  const char tag[] = "glitter-sspk-v1";
  s.update(tag, sizeof(tag) - 1);
  const std::uint8_t bidir = prefix_bidir ? 1u : 0u;
  s.update(&bidir, 1);
  const std::uint64_t ntok = tokens.size();
  s.update(&ntok, sizeof(ntok));
  if (!tokens.empty()) {
    s.update(tokens.data(), tokens.size() * sizeof(std::uint32_t));
  }
  const std::uint64_t nimg = image_sha256s.size();
  s.update(&nimg, sizeof(nimg));
  for (const auto& h : image_sha256s) {
    const std::uint64_t hl = h.size();
    s.update(&hl, sizeof(hl));
    s.update(h.data(), h.size());
  }
  const auto dig = s.finish();
  return bytes_to_hex(dig.data(), 8u);  // 16 hex chars
}

PackLayout PackLayout::compute(std::uint32_t num_tokens, std::uint32_t num_gdn_layers,
                               std::uint32_t num_attn_layers, std::uint32_t nv, std::uint32_t vd,
                               std::uint32_t kd, std::uint32_t conv_dim, std::uint32_t nkv,
                               std::uint32_t hd) noexcept {
  PackLayout l;
  l.num_gdn_layers = num_gdn_layers;
  l.num_attn_layers = num_attn_layers;
  l.nv = nv;
  l.vd = vd;
  l.kd = kd;
  l.conv_dim = conv_dim;
  l.nkv = nkv;
  l.hd = hd;
  l.num_tokens = num_tokens;

  std::size_t off = 0;
  l.off_h_fp8 = off;
  off = align_up(off + static_cast<std::size_t>(num_gdn_layers) * l.gdn_h_layer_elems(), kAlign256);

  l.off_h_scale = off;
  off = align_up(off + static_cast<std::size_t>(num_gdn_layers) * nv * sizeof(float), kAlign256);

  l.off_conv_bf16 = off;
  off = align_up(
      off + static_cast<std::size_t>(num_gdn_layers) * l.gdn_conv_layer_elems() * sizeof(std::uint16_t),
      kAlign256);

  l.off_kv_fp8 = off;
  off = align_up(off + static_cast<std::size_t>(num_attn_layers) * 2u * l.attn_kv_layer_elems(),
                 kAlign256);

  l.off_kv_scale = off;
  off = align_up(
      off + static_cast<std::size_t>(num_attn_layers) * 2u * l.attn_scale_layer_elems() * sizeof(float),
      kAlign256);

  l.total_bytes = align_up(off, kPageAlign);
  return l;
}

namespace {

void free_pack_slab(void* host_ptr, bool cuda_pinned) noexcept {
  if (!host_ptr) return;
#if GLITTER_HAS_CUDA
  if (cuda_pinned) {
    cudaFreeHost(host_ptr);
    return;
  }
#else
  (void)cuda_pinned;
#endif
  std::free(host_ptr);
}

}  // namespace

struct PackSlabPool {
  struct Slab {
    void* host_ptr{nullptr};
    void* dev_ptr{nullptr};
    std::size_t cap{0};
    bool cuda_pinned{false};
  };

  std::mutex mu;
  bool open{true};
  std::size_t max_bytes{0};
  std::size_t max_slabs{24};
  std::size_t cur_bytes{0};
  std::vector<Slab> free_list;

  explicit PackSlabPool(std::size_t max_b, std::size_t max_s = 24)
      : max_bytes(max_b), max_slabs(max_s) {}

  ~PackSlabPool() { close(); }

  bool acquire(std::size_t need, Slab& out) {
    constexpr std::size_t kMaxSlack = 16ull * 1024ull * 1024ull;
    std::lock_guard<std::mutex> lk(mu);
    if (!open || free_list.empty()) return false;
    std::size_t best_idx = free_list.size();
    std::size_t best_cap = SIZE_MAX;
    for (std::size_t i = 0; i < free_list.size(); ++i) {
      const std::size_t c = free_list[i].cap;
      if (c >= need && c <= need + kMaxSlack && c < best_cap) {
        best_cap = c;
        best_idx = i;
      }
    }
    if (best_idx == free_list.size()) return false;
    out = free_list[best_idx];
    free_list[best_idx] = free_list.back();
    free_list.pop_back();
    cur_bytes -= out.cap;
    return true;
  }

  bool recycle(const Slab& s) {
    std::lock_guard<std::mutex> lk(mu);
    if (!open || s.cap == 0 || free_list.size() >= max_slabs || cur_bytes + s.cap > max_bytes) {
      return false;
    }
    free_list.push_back(s);
    cur_bytes += s.cap;
    return true;
  }

  void close() {
    std::vector<Slab> to_free;
    {
      std::lock_guard<std::mutex> lk(mu);
      open = false;
      to_free.swap(free_list);
      cur_bytes = 0;
    }
    for (const auto& s : to_free) {
      free_pack_slab(s.host_ptr, s.cuda_pinned);
    }
  }
};

PackEntry::~PackEntry() {
  if (!host_ptr) return;
  if (slab_pool && slab_capacity > 0 &&
      slab_pool->recycle(PackSlabPool::Slab{host_ptr, dev_ptr, slab_capacity, cuda_pinned})) {
    host_ptr = nullptr;
    dev_ptr = nullptr;
    return;
  }
  free_pack_slab(host_ptr, cuda_pinned);
  host_ptr = nullptr;
  dev_ptr = nullptr;
}

PackStore::~PackStore() { shutdown(); }

void PackStore::configure(const PackStoreConfig& cfg) {
  shutdown();
  std::lock_guard<std::mutex> lk(mu_);
  cfg_ = cfg;
  if (cfg_.read_threads < 1) cfg_.read_threads = 1;
  if (cfg_.read_threads > 8) cfg_.read_threads = 8;
  const std::size_t pool_cap =
      (!cfg_.disk_dir.empty() && cfg_.max_disk_bytes > 0)
          ? std::min<std::size_t>(std::max<std::size_t>(cfg_.max_ram_bytes, 512ull << 20),
                                  1536ull << 20)
          : std::min<std::size_t>(cfg_.max_ram_bytes / 4u, 512ull << 20);
  slab_pool_ = std::make_shared<PackSlabPool>(pool_cap, 24u);
  if (!cfg_.disk_dir.empty() && cfg_.max_disk_bytes > 0) {
    std::error_code ec;
    std::filesystem::create_directories(cfg_.disk_dir, ec);
    stop_writer_ = false;
    start_writer_thread();
  }
}

void PackStore::shutdown() {
  {
    std::lock_guard<std::mutex> lk(mu_);
    stop_writer_ = true;
    if (slab_pool_) slab_pool_->close();
  }
  write_cv_.notify_all();
  if (writer_thread_.joinable()) writer_thread_.join();

  std::shared_ptr<PackSlabPool> old_pool;
  {
    std::lock_guard<std::mutex> lk(mu_);
    for (const auto& [id, slot] : disk_map_) {
      std::error_code ec;
      std::filesystem::remove(slot.meta.path, ec);
    }
    ram_map_.clear();
    ram_lru_.clear();
    ram_bytes_ = 0;
    disk_map_.clear();
    disk_lru_.clear();
    disk_bytes_ = 0;
    pending_writes_.clear();
    write_queue_.clear();
    old_pool = std::move(slab_pool_);
  }
  if (old_pool) old_pool->close();
}

void PackStore::start_writer_thread() {
  writer_thread_ = std::thread([this]() { writer_loop(); });
}

std::shared_ptr<PackEntry> PackStore::allocate_entry(const std::string& id,
                                                     std::uint32_t num_tokens,
                                                     std::uint32_t end_pos, bool prefix_bidir,
                                                     bool is_image_pack, const PackLayout& layout,
                                                     std::string* err_out) {
  auto e = std::make_shared<PackEntry>();
  e->id = id;
  e->num_tokens = num_tokens;
  e->end_pos = end_pos;
  e->prefix_bidir = prefix_bidir;
  e->is_image_pack = is_image_pack;
  e->layout = layout;

  std::shared_ptr<PackSlabPool> pool;
  {
    std::lock_guard<std::mutex> lk(mu_);
    pool = slab_pool_;
  }
  if (pool) {
    PackSlabPool::Slab recycled;
    if (pool->acquire(layout.total_bytes, recycled)) {
      e->host_ptr = recycled.host_ptr;
      e->dev_ptr = recycled.dev_ptr;
      e->slab_capacity = recycled.cap;
      e->cuda_pinned = recycled.cuda_pinned;
      e->slab_pool = std::move(pool);
      return e;
    }
  }

#if GLITTER_HAS_CUDA
  // Page-aligned pinned memory (`cudaHostAllocMapped`) gives zero-copy GPU access on GB10 UMA
  // AND 4096-byte page alignment for `O_DIRECT` NVMe spillover.
  void* ptr = nullptr;
  cudaError_t ce = cudaHostAlloc(&ptr, layout.total_bytes, cudaHostAllocMapped);
  if (ce == cudaSuccess && ptr != nullptr) {
    void* dptr = nullptr;
    if (cudaHostGetDevicePointer(&dptr, ptr, 0) == cudaSuccess && dptr != nullptr) {
      e->host_ptr = ptr;
      e->dev_ptr = dptr;
      e->slab_capacity = layout.total_bytes;
      e->cuda_pinned = true;
      e->slab_pool = std::move(pool);
      return e;
    }
    cudaFreeHost(ptr);
  }
  if (err_out) {
    *err_out = "PackStore: cudaHostAlloc failed (" + std::to_string(layout.total_bytes) +
               " bytes): " + cudaGetErrorString(ce);
  }
  return nullptr;
#else
  void* ptr = nullptr;
  if (posix_memalign(&ptr, kPageAlign, layout.total_bytes) != 0 || ptr == nullptr) {
    if (err_out) *err_out = "PackStore: posix_memalign failed";
    return nullptr;
  }
  std::memset(ptr, 0, layout.total_bytes);
  e->host_ptr = ptr;
  e->dev_ptr = ptr;
  e->slab_capacity = layout.total_bytes;
  e->cuda_pinned = false;
  e->slab_pool = std::move(pool);
  return e;
#endif
}

bool PackStore::contains(const std::string& id) const {
  std::lock_guard<std::mutex> lk(mu_);
  return ram_map_.count(id) > 0 || pending_writes_.count(id) > 0 || disk_map_.count(id) > 0;
}

std::shared_ptr<PackEntry> PackStore::get(const std::string& id, bool* from_disk) {
  if (from_disk) *from_disk = false;
  DiskMeta disk_hit_meta;
  bool need_disk_load = false;

  {
    std::lock_guard<std::mutex> lk(mu_);
    auto it = ram_map_.find(id);
    if (it != ram_map_.end()) {
      ram_lru_.splice(ram_lru_.begin(), ram_lru_, it->second.lru_it);
      ++ram_hits_;
      return it->second.entry;
    }
    // Check in-flight async eviction queue (still resident in RAM!)
    auto pit = pending_writes_.find(id);
    if (pit != pending_writes_.end()) {
      auto entry = pit->second;
      ++ram_hits_;
      // Promote back into RAM LRU
      evict_ram_locked(entry->layout.total_bytes);
      ram_lru_.push_front(id);
      ram_map_.emplace(id, RamSlot{entry, ram_lru_.begin()});
      ram_bytes_ += entry->layout.total_bytes;
      return entry;
    }
    auto dit = disk_map_.find(id);
    if (dit != disk_map_.end()) {
      disk_lru_.splice(disk_lru_.begin(), disk_lru_, dit->second.lru_it);
      disk_hit_meta = dit->second.meta;
      need_disk_load = true;
    } else {
      ++misses_;
      return nullptr;
    }
  }

  if (!need_disk_load) return nullptr;
  auto loaded = load_entry_disk(id, disk_hit_meta);
  if (!loaded) {
    std::lock_guard<std::mutex> lk(mu_);
    ++misses_;
    return nullptr;
  }
  if (from_disk) *from_disk = true;
  {
    std::lock_guard<std::mutex> lk(mu_);
    ++disk_hits_;
    if (ram_map_.find(id) == ram_map_.end() && loaded->layout.total_bytes <= cfg_.max_ram_bytes) {
      evict_ram_locked(loaded->layout.total_bytes);
      ram_lru_.push_front(id);
      ram_map_.emplace(id, RamSlot{loaded, ram_lru_.begin()});
      ram_bytes_ += loaded->layout.total_bytes;
    }
  }
  return loaded;
}

void PackStore::put(std::shared_ptr<PackEntry> entry) {
  if (!entry || !cfg_.enabled) return;
  const std::size_t sz = entry->layout.total_bytes;
  if (cfg_.max_ram_bytes > 0 && sz > cfg_.max_ram_bytes) {
    // Entry larger than entire RAM cap: spill straight to disk if configured
    if (!cfg_.disk_dir.empty() && cfg_.max_disk_bytes >= sz) {
      std::lock_guard<std::mutex> lk(mu_);
      pending_writes_[entry->id] = entry;
      write_queue_.push_back(entry);
      write_cv_.notify_one();
    }
    return;
  }

  std::lock_guard<std::mutex> lk(mu_);
  auto it = ram_map_.find(entry->id);
  if (it != ram_map_.end()) {
    ram_bytes_ -= it->second.entry->layout.total_bytes;
    it->second.entry = std::move(entry);
    ram_bytes_ += it->second.entry->layout.total_bytes;
    ram_lru_.splice(ram_lru_.begin(), ram_lru_, it->second.lru_it);
    return;
  }
  evict_ram_locked(sz);
  ram_lru_.push_front(entry->id);
  const std::string id = entry->id;
  ram_map_.emplace(id, RamSlot{std::move(entry), ram_lru_.begin()});
  ram_bytes_ += sz;
}

bool PackStore::erase(const std::string& id) {
  std::lock_guard<std::mutex> lk(mu_);
  bool found = false;
  if (auto it = ram_map_.find(id); it != ram_map_.end()) {
    ram_bytes_ -= it->second.entry->layout.total_bytes;
    ram_lru_.erase(it->second.lru_it);
    ram_map_.erase(it);
    found = true;
  }
  if (pending_writes_.erase(id) > 0) found = true;
  if (auto dit = disk_map_.find(id); dit != disk_map_.end()) {
    std::error_code ec;
    std::filesystem::remove(dit->second.meta.path, ec);
    disk_bytes_ -= dit->second.meta.file_bytes;
    disk_lru_.erase(dit->second.lru_it);
    disk_map_.erase(dit);
    found = true;
  }
  return found;
}

PackStoreStats PackStore::stats() const {
  std::lock_guard<std::mutex> lk(mu_);
  return PackStoreStats{ram_map_.size(), ram_bytes_, disk_map_.size(), disk_bytes_,
                        ram_hits_,       disk_hits_, misses_,          evictions_};
}

void PackStore::evict_ram_locked(std::size_t reserve_bytes) {
  const bool has_disk = (!cfg_.disk_dir.empty() && cfg_.max_disk_bytes > 0);
  while (!ram_lru_.empty() &&
         ((cfg_.max_ram_bytes > 0 && ram_bytes_ + reserve_bytes > cfg_.max_ram_bytes) ||
          (cfg_.max_entries > 0 && ram_map_.size() >= cfg_.max_entries))) {
    const std::string victim_id = ram_lru_.back();
    ram_lru_.pop_back();
    auto it = ram_map_.find(victim_id);
    if (it == ram_map_.end()) continue;
    auto victim = std::move(it->second.entry);
    ram_bytes_ -= victim->layout.total_bytes;
    ram_map_.erase(it);
    ++evictions_;

    if (has_disk && disk_map_.find(victim_id) == disk_map_.end() &&
        pending_writes_.find(victim_id) == pending_writes_.end() &&
        victim->layout.total_bytes <= cfg_.max_disk_bytes) {
      pending_writes_[victim_id] = victim;
      write_queue_.push_back(std::move(victim));
      write_cv_.notify_one();
    }
  }
}

void PackStore::evict_disk_locked(std::size_t reserve_bytes) {
  while (!disk_lru_.empty() && cfg_.max_disk_bytes > 0 &&
         disk_bytes_ + reserve_bytes > cfg_.max_disk_bytes) {
    const std::string victim_id = disk_lru_.back();
    disk_lru_.pop_back();
    auto it = disk_map_.find(victim_id);
    if (it == disk_map_.end()) continue;
    std::error_code ec;
    std::filesystem::remove(it->second.meta.path, ec);
    disk_bytes_ -= it->second.meta.file_bytes;
    disk_map_.erase(it);
  }
}

bool PackStore::write_entry_disk(const PackEntry& e, const std::string& path) {
  const std::string tmp_path = path + ".tmp";
  auto try_write = [&](bool direct) -> bool {
    int flags = O_WRONLY | O_CREAT | O_TRUNC;
#ifdef O_DIRECT
    if (direct) flags |= O_DIRECT;
#else
    (void)direct;
#endif
    int fd = ::open(tmp_path.c_str(), flags, 0600);
    if (fd < 0) return false;
    const bool ok = pwrite_all(fd, e.host_ptr, e.layout.total_bytes, 0);
    ::close(fd);
    return ok;
  };

  bool ok = false;
#ifdef O_DIRECT
  const bool aligned = (!e.cuda_pinned) &&
                       (reinterpret_cast<std::uintptr_t>(e.host_ptr) % kPageAlign == 0) &&
                       (e.layout.total_bytes % kPageAlign == 0);
  if (aligned) ok = try_write(true);
#endif
  if (!ok) ok = try_write(false);
  if (!ok) {
    std::error_code ec;
    std::filesystem::remove(tmp_path, ec);
    return false;
  }
  std::error_code ec;
  std::filesystem::rename(tmp_path, path, ec);
  if (ec) {
    std::error_code ec2;
    std::filesystem::remove(tmp_path, ec2);
    return false;
  }
  return true;
}

std::shared_ptr<PackEntry> PackStore::load_entry_disk(const std::string& id, const DiskMeta& dm) {
  struct ActiveReadGuard {
    std::atomic<int>& counter;
    int concurrent;
    explicit ActiveReadGuard(std::atomic<int>& c)
        : counter(c), concurrent(c.fetch_add(1, std::memory_order_acq_rel) + 1) {}
    ~ActiveReadGuard() { counter.fetch_sub(1, std::memory_order_release); }
  } guard{active_disk_reads_};

  auto e = allocate_entry(id, dm.num_tokens, dm.end_pos, dm.prefix_bidir, dm.is_image_pack,
                          dm.layout, nullptr);
  if (!e) return nullptr;

  auto try_read = [&](bool direct) -> bool {
    int flags = O_RDONLY;
#ifdef O_DIRECT
    if (direct) flags |= O_DIRECT;
#else
    (void)direct;
#endif
    int fd = ::open(dm.path.c_str(), flags);
    if (fd < 0) return false;
    // Use parallel pread when solo; read directly on caller thread when multiple callers overlap
    const int nt = (guard.concurrent <= 1 && dm.file_bytes >= 16u * 1024u * 1024u)
                       ? cfg_.read_threads
                       : 1;
    std::atomic<bool> ok{true};
    if (nt <= 1) {
      if (!pread_all(fd, e->host_ptr, dm.file_bytes, 0)) ok.store(false);
    } else {
      const std::size_t chunk = align_up(
          (dm.file_bytes + static_cast<std::size_t>(nt) - 1u) / static_cast<std::size_t>(nt),
          kPageAlign);
      std::vector<std::thread> workers;
      workers.reserve(static_cast<std::size_t>(nt));
      for (int t = 0; t < nt; ++t) {
        const std::size_t off = static_cast<std::size_t>(t) * chunk;
        if (off >= dm.file_bytes) break;
        const std::size_t len = std::min(chunk, dm.file_bytes - off);
        workers.emplace_back([fd, ptr = static_cast<unsigned char*>(e->host_ptr) + off, len, off,
                              &ok]() {
          if (!pread_all(fd, ptr, len, off)) ok.store(false, std::memory_order_relaxed);
        });
      }
      for (auto& w : workers) w.join();
    }
#if defined(__linux__) && defined(POSIX_FADV_DONTNEED)
    if (!direct) (void)::posix_fadvise(fd, 0, 0, POSIX_FADV_DONTNEED);
#endif
    ::close(fd);
    return ok.load();
  };

  bool ok = false;
#ifdef O_DIRECT
  const bool aligned = (!e->cuda_pinned) &&
                       (reinterpret_cast<std::uintptr_t>(e->host_ptr) % kPageAlign == 0) &&
                       (dm.file_bytes % kPageAlign == 0);
  if (aligned) ok = try_read(true);
#endif
  if (!ok) ok = try_read(false);
  return ok ? e : nullptr;
}

void PackStore::writer_loop() {
  for (;;) {
    std::shared_ptr<PackEntry> job;
    {
      std::unique_lock<std::mutex> lk(mu_);
      write_cv_.wait(lk, [&]() { return stop_writer_ || !write_queue_.empty(); });
      if (stop_writer_ && write_queue_.empty()) break;
      job = std::move(write_queue_.front());
      write_queue_.pop_front();
    }
    if (!job) continue;

    const std::string path = cfg_.disk_dir + "/" + job->id + ".sspk";
    const bool ok = write_entry_disk(*job, path);
    {
      std::lock_guard<std::mutex> lk(mu_);
      pending_writes_.erase(job->id);
      if (ok && !stop_writer_) {
        evict_disk_locked(job->layout.total_bytes);
        DiskMeta dm;
        dm.path = path;
        dm.num_tokens = job->num_tokens;
        dm.end_pos = job->end_pos;
        dm.prefix_bidir = job->prefix_bidir;
        dm.is_image_pack = job->is_image_pack;
        dm.layout = job->layout;
        dm.file_bytes = job->layout.total_bytes;
        disk_lru_.push_front(job->id);
        disk_map_.emplace(job->id, DiskSlot{std::move(dm), disk_lru_.begin()});
        disk_bytes_ += job->layout.total_bytes;
      }
    }
  }
}

}  // namespace glitter::sparkscore
