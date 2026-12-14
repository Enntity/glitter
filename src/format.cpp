#include "glitter/format.hpp"

#include <fcntl.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>

#include <algorithm>
#include <atomic>
#include <cstdio>
#include <cstring>
#include <mutex>
#include <thread>
#include <vector>

#if GLITTER_HAS_CUDA
#include <cuda_runtime.h>
#endif

namespace glitter {

namespace {

bool write_all(FILE* f, const void* buf, std::size_t n) {
  return n == 0 || std::fwrite(buf, 1, n, f) == n;
}

bool write_zeros(FILE* f, std::size_t n) {
  static constexpr std::byte kZeros[kAlignBytes]{};
  while (n > 0) {
    const std::size_t chunk = n < kAlignBytes ? n : kAlignBytes;
    if (!write_all(f, kZeros, chunk)) return false;
    n -= chunk;
  }
  return true;
}

#if GLITTER_HAS_CUDA
struct ReusablePinnedIoPool {
  static constexpr std::size_t kMaxWorkers = 8u;
  static constexpr std::size_t kChunkBytes = 8ull * 1024ull * 1024ull;  // 8*2*8 MiB = 128 MiB reusable
  std::mutex mu;
  bool initialized{false};
  std::vector<void*> pinned_bufs;
  std::vector<std::vector<std::byte>> fallback_bufs;
  std::vector<std::byte*> stage_ptrs;
  std::vector<cudaStream_t> streams;
  std::vector<cudaEvent_t> events;

  void ensure_init_locked() {
    if (initialized) return;
    pinned_bufs.assign(kMaxWorkers * 2u, nullptr);
    fallback_bufs.resize(kMaxWorkers * 2u);
    stage_ptrs.assign(kMaxWorkers * 2u, nullptr);
    streams.assign(kMaxWorkers, nullptr);
    events.assign(kMaxWorkers * 2u, nullptr);
    for (std::size_t t = 0; t < kMaxWorkers; ++t) {
      for (std::size_t b = 0; b < 2u; ++b) {
        const std::size_t idx = t * 2u + b;
        if (cudaMallocHost(&pinned_bufs[idx], kChunkBytes) == cudaSuccess &&
            pinned_bufs[idx] != nullptr) {
          stage_ptrs[idx] = static_cast<std::byte*>(pinned_bufs[idx]);
        } else {
          fallback_bufs[idx].resize(kChunkBytes);
          stage_ptrs[idx] = fallback_bufs[idx].data();
        }
        (void)cudaEventCreateWithFlags(&events[idx], cudaEventDisableTiming);
      }
      (void)cudaStreamCreateWithFlags(&streams[t], cudaStreamNonBlocking);
    }
    initialized = true;
  }
};

ReusablePinnedIoPool& shared_pinned_io_pool() {
  // Intentionally leaked process-lifetime pool so CUDA driver teardown never races static dtors.
  static ReusablePinnedIoPool* pool = new ReusablePinnedIoPool();
  return *pool;
}
#endif

}  // namespace

GlitFile::~GlitFile() { close(); }

GlitFile::GlitFile(GlitFile&& other) noexcept
    : path_(std::move(other.path_)),
      mapped_(other.mapped_),
      file_bytes_(other.file_bytes_),
      header_(other.header_),
      metadata_(other.metadata_),
      tensors_(std::move(other.tensors_)) {
  other.mapped_ = nullptr;
  other.file_bytes_ = 0;
  other.metadata_ = {};
}

GlitFile& GlitFile::operator=(GlitFile&& other) noexcept {
  if (this != &other) {
    close();
    path_ = std::move(other.path_);
    mapped_ = other.mapped_;
    file_bytes_ = other.file_bytes_;
    header_ = other.header_;
    metadata_ = other.metadata_;
    tensors_ = std::move(other.tensors_);
    other.mapped_ = nullptr;
    other.file_bytes_ = 0;
    other.metadata_ = {};
  }
  return *this;
}

void GlitFile::close() noexcept {
  if (mapped_ != nullptr) {
    ::munmap(mapped_, file_bytes_);
    mapped_ = nullptr;
    file_bytes_ = 0;
  }
  metadata_ = {};
  tensors_.clear();
}

bool GlitFile::open(const std::string& path, std::string* err_out) {
  close();

  const int fd = ::open(path.c_str(), O_RDONLY);
  if (fd < 0) {
    if (err_out) *err_out = "failed to open .glit file: " + path;
    return false;
  }

  struct stat st {};
  if (::fstat(fd, &st) != 0 || st.st_size < static_cast<off_t>(sizeof(GlitHeader))) {
    ::close(fd);
    if (err_out) *err_out = "file too small to be a valid .glit pack: " + path;
    return false;
  }

  const std::size_t total = static_cast<std::size_t>(st.st_size);
  void* ptr = ::mmap(nullptr, total, PROT_READ, MAP_PRIVATE, fd, 0);
  ::close(fd);
  if (ptr == MAP_FAILED) {
    if (err_out) *err_out = "mmap failed for .glit file: " + path;
    return false;
  }

  mapped_ = ptr;
  file_bytes_ = total;
  path_ = path;

  const auto* base = static_cast<const std::byte*>(mapped_);
  std::memcpy(&header_, base, sizeof(GlitHeader));

  if (std::memcmp(header_.magic, kGlitMagic.data(), kGlitMagic.size()) != 0) {
    close();
    if (err_out) *err_out = "invalid .glit magic bytes";
    return false;
  }
  if (header_.version != kGlitVersion) {
    close();
    if (err_out) *err_out = "unsupported .glit version";
    return false;
  }
  if ((header_.data_offset % kAlignBytes) != 0 || header_.data_offset > file_bytes_) {
    close();
    if (err_out) *err_out = "invalid or misaligned .glit data_offset";
    return false;
  }

  const std::size_t dir_bytes =
      static_cast<std::size_t>(header_.num_tensors) * sizeof(GlitTensorDesc);
  if (sizeof(GlitHeader) + dir_bytes > header_.data_offset) {
    close();
    if (err_out) *err_out = "tensor directory overlaps payload slab";
    return false;
  }

  if (header_.metadata_bytes > 0) {
    if (header_.metadata_offset + header_.metadata_bytes > header_.data_offset) {
      close();
      if (err_out) *err_out = "metadata blob out of bounds";
      return false;
    }
    metadata_ = std::string_view(
        reinterpret_cast<const char*>(base + header_.metadata_offset),
        static_cast<std::size_t>(header_.metadata_bytes));
  }

  tensors_.reserve(static_cast<std::size_t>(header_.num_tensors));
  const auto* descs = reinterpret_cast<const GlitTensorDesc*>(base + sizeof(GlitHeader));

  for (std::uint64_t i = 0; i < header_.num_tensors; ++i) {
    const GlitTensorDesc& d = descs[i];
    if (d.rank > kGlitMaxRank) {
      close();
      if (err_out) *err_out = "tensor rank exceeds kGlitMaxRank";
      return false;
    }
    if ((d.data_offset % kAlignBytes) != 0) {
      close();
      if (err_out) *err_out = "tensor payload is not 256B aligned";
      return false;
    }
    const std::uint64_t abs_off = header_.data_offset + d.data_offset;
    if (abs_off > file_bytes_ || d.byte_size > file_bytes_ - abs_off) {
      close();
      if (err_out) *err_out = "tensor payload extends past EOF";
      return false;
    }

    const std::size_t name_len = ::strnlen(d.name, kGlitMaxNameLen);
    TensorView tv{};
    tv.name = std::string_view(d.name, name_len);
    tv.dtype = static_cast<DType>(d.dtype);
    tv.rank = d.rank;
    for (std::size_t r = 0; r < kGlitMaxRank; ++r) tv.shape[r] = d.shape[r];
    tv.data = base + abs_off;
    tv.rel_offset = static_cast<std::size_t>(d.data_offset);
    tv.byte_size = static_cast<std::size_t>(d.byte_size);
    tv.tensor_scale = d.tensor_scale;
    tensors_.push_back(tv);
  }

  return true;
}

const TensorView* GlitFile::find(std::string_view name) const noexcept {
  for (const auto& t : tensors_) {
    if (t.name == name) return &t;
  }
  return nullptr;
}

bool GlitFile::warm_nvme_cache(const std::string& path, std::size_t offset,
                               std::size_t bytes) noexcept {
#ifdef POSIX_FADV_WILLNEED
  const int fd = ::open(path.c_str(), O_RDONLY);
  if (fd < 0) return false;
  const int rc = ::posix_fadvise(fd, static_cast<off_t>(offset), static_cast<off_t>(bytes),
                                 POSIX_FADV_WILLNEED);
  ::close(fd);
  return rc == 0;
#else
  (void)path;
  (void)offset;
  (void)bytes;
  return false;
#endif
}

bool GlitFile::drop_page_cache(const std::string& path) noexcept {
#ifdef POSIX_FADV_DONTNEED
  const int fd = ::open(path.c_str(), O_RDONLY);
  if (fd < 0) return false;
  const int rc = ::posix_fadvise(fd, 0, 0, POSIX_FADV_DONTNEED);
  ::close(fd);
  return rc == 0;
#else
  (void)path;
  return false;
#endif
}

bool GlitFile::load_payload_into(std::byte* dst, bool dst_is_device, std::string* err_out) const {
  return load_range_into(0, payload_bytes(), dst, dst_is_device, err_out);
}

bool GlitFile::load_range_into(std::size_t rel_offset, std::size_t bytes, std::byte* dst,
                               bool dst_is_device, std::string* err_out) const {
  if (!mapped_ || !dst) {
    if (err_out) *err_out = "GlitFile not open or null dst";
    return false;
  }
  const std::size_t pbytes = payload_bytes();
  if (rel_offset > pbytes || bytes > pbytes - rel_offset) {
    if (err_out) *err_out = "GlitFile load_range_into out of bounds";
    return false;
  }
  const std::size_t total = bytes;
  if (total == 0) return true;
  const std::size_t file_base = payload_offset() + rel_offset;

  const int fd = ::open(path_.c_str(), O_RDONLY);
  if (fd < 0) {
    if (err_out) *err_out = "failed to reopen .glit for bulk stream: " + path_;
    return false;
  }
#ifdef POSIX_FADV_SEQUENTIAL
  (void)::posix_fadvise(fd, static_cast<off_t>(file_base), static_cast<off_t>(total),
                        POSIX_FADV_SEQUENTIAL);
#endif
  // Do NOT call POSIX_FADV_WILLNEED for the entire multi-GiB payload on UMA hosts (GB10):
  // pre-faulting 11-20 GiB into Linux page cache while cudaMalloc allocates the same bytes
  // doubles UMA RAM pressure and triggers kernel direct reclaim / OOM kills. Instead, drop
  // each streamed chunk via POSIX_FADV_DONTNEED immediately after pread completes.

#if GLITTER_HAS_CUDA
  if (dst_is_device) {
    // Reusable double-buffered pinned staging pool (4 workers x 2 x 8 MiB = 64 MiB) overlapped
    // with persistent non-blocking H2D CUDA streams. Eliminates repeated 256 MiB cudaMallocHost /
    // cudaFreeHost OS page-pinning churn across chunked Gemma-4 & Qwen-Image NVMe reads!
    auto& pool = shared_pinned_io_pool();
    std::lock_guard<std::mutex> pool_lk(pool.mu);
    pool.ensure_init_locked();

    constexpr std::size_t kChunk = ReusablePinnedIoPool::kChunkBytes;
    const std::size_t num_chunks = (total + kChunk - 1) / kChunk;
    const unsigned hw = std::thread::hardware_concurrency();
    const std::size_t n_threads = std::min<std::size_t>(
        num_chunks,
        std::max<std::size_t>(
            1u, std::min<std::size_t>(ReusablePinnedIoPool::kMaxWorkers, hw ? hw : 4u)));

    std::atomic<std::size_t> next_chunk{0};
    std::atomic<bool> failed{false};
    std::vector<std::thread> workers;
    workers.reserve(n_threads);

    for (std::size_t t = 0; t < n_threads; ++t) {
      workers.emplace_back([&, t]() {
        cudaStream_t st = pool.streams[t];
        bool slot_in_flight[2] = {false, false};
        std::size_t slot = 0;
        while (!failed.load(std::memory_order_relaxed)) {
          const std::size_t ci = next_chunk.fetch_add(1, std::memory_order_relaxed);
          if (ci >= num_chunks) break;
          const std::size_t off = ci * kChunk;
          const std::size_t want = std::min(kChunk, total - off);
          const std::size_t idx = t * 2u + slot;
          if (slot_in_flight[slot] && pool.events[idx]) {
            if (cudaEventSynchronize(pool.events[idx]) != cudaSuccess) {
              failed.store(true, std::memory_order_relaxed);
              break;
            }
            slot_in_flight[slot] = false;
          }
          std::byte* stage = pool.stage_ptrs[idx];
          std::size_t got = 0;
          while (got < want) {
            const ssize_t n =
                ::pread(fd, stage + got, want - got, static_cast<off_t>(file_base + off + got));
            if (n <= 0) {
              failed.store(true, std::memory_order_relaxed);
              break;
            }
            got += static_cast<std::size_t>(n);
          }
          if (failed.load(std::memory_order_relaxed)) break;
#ifdef POSIX_FADV_DONTNEED
          (void)::posix_fadvise(fd, static_cast<off_t>(file_base + off), static_cast<off_t>(want),
                                POSIX_FADV_DONTNEED);
#endif
          const cudaError_t ce =
              st ? cudaMemcpyAsync(dst + off, stage, want, cudaMemcpyHostToDevice, st)
                 : cudaMemcpy(dst + off, stage, want, cudaMemcpyHostToDevice);
          if (ce != cudaSuccess) {
            failed.store(true, std::memory_order_relaxed);
            break;
          }
          if (st && pool.events[idx]) {
            (void)cudaEventRecord(pool.events[idx], st);
            slot_in_flight[slot] = true;
          }
          slot ^= 1u;
        }
        if (st && cudaStreamSynchronize(st) != cudaSuccess) {
          failed.store(true, std::memory_order_relaxed);
        }
      });
    }

    for (auto& w : workers) w.join();
#ifdef POSIX_FADV_DONTNEED
    (void)::posix_fadvise(fd, static_cast<off_t>(file_base), static_cast<off_t>(total),
                          POSIX_FADV_DONTNEED);
#endif
    ::close(fd);
    if (failed.load(std::memory_order_relaxed)) {
      if (err_out) *err_out = "parallel .glit bulk stream/H2D failed";
      return false;
    }
    return true;
  }
#else
  (void)dst_is_device;
#endif
  std::size_t pos = 0;
  while (pos < total) {
    const ssize_t n = ::pread(fd, dst + pos, total - pos, static_cast<off_t>(file_base + pos));
    if (n <= 0) {
      ::close(fd);
      if (err_out) *err_out = "pread failed on .glit payload";
      return false;
    }
    pos += static_cast<std::size_t>(n);
  }
#ifdef POSIX_FADV_DONTNEED
  (void)::posix_fadvise(fd, static_cast<off_t>(file_base), static_cast<off_t>(total),
                        POSIX_FADV_DONTNEED);
#endif
  ::close(fd);
  return true;
}

bool GlitWriter::add_tensor(std::string name, DType dtype, std::vector<std::uint64_t> shape,
                            const void* data, std::size_t byte_size, float tensor_scale) {
  if (name.empty() || name.size() >= kGlitMaxNameLen || shape.size() > kGlitMaxRank ||
      (byte_size > 0 && data == nullptr)) {
    return false;
  }
  entries_.push_back(PendingTensor{
      std::move(name), dtype, std::move(shape), data, byte_size, tensor_scale,
  });
  return true;
}

bool GlitWriter::write(const std::string& path, std::string* err_out) const {
  FILE* f = std::fopen(path.c_str(), "wb");
  if (!f) {
    if (err_out) *err_out = "failed to open output file: " + path;
    return false;
  }

  const std::size_t dir_offset = sizeof(GlitHeader);
  const std::size_t dir_bytes = entries_.size() * sizeof(GlitTensorDesc);
  const std::size_t meta_offset = dir_offset + dir_bytes;
  const std::size_t meta_bytes = metadata_json_.size();
  const std::size_t data_offset = align_up(meta_offset + meta_bytes, kAlignBytes);

  GlitHeader hdr{};
  std::memcpy(hdr.magic, kGlitMagic.data(), kGlitMagic.size());
  hdr.version = kGlitVersion;
  hdr.flags = 0;
  hdr.num_tensors = entries_.size();
  hdr.data_offset = data_offset;
  hdr.metadata_offset = meta_bytes > 0 ? meta_offset : 0;
  hdr.metadata_bytes = meta_bytes;
  hdr.model_kind = static_cast<std::uint8_t>(kind_);

  std::vector<GlitTensorDesc> descs(entries_.size());
  std::uint64_t rel_off = 0;
  for (std::size_t i = 0; i < entries_.size(); ++i) {
    const auto& e = entries_[i];
    GlitTensorDesc& d = descs[i];
    std::memset(&d, 0, sizeof(GlitTensorDesc));
    std::memcpy(d.name, e.name.data(), e.name.size());
    d.dtype = static_cast<std::uint8_t>(e.dtype);
    d.rank = static_cast<std::uint8_t>(e.shape.size());
    for (std::size_t r = 0; r < e.shape.size(); ++r) d.shape[r] = e.shape[r];
    d.data_offset = rel_off;
    d.byte_size = e.byte_size;
    d.tensor_scale = e.tensor_scale;
    d.flags = 0;
    rel_off = align_up(static_cast<std::size_t>(rel_off + e.byte_size), kAlignBytes);
  }

  bool ok = write_all(f, &hdr, sizeof(GlitHeader)) &&
            write_all(f, descs.data(), dir_bytes) &&
            write_all(f, metadata_json_.data(), meta_bytes) &&
            write_zeros(f, data_offset - (meta_offset + meta_bytes));

  for (std::size_t i = 0; ok && i < entries_.size(); ++i) {
    const auto& e = entries_[i];
    const std::size_t padded = align_up(e.byte_size, kAlignBytes);
    ok = write_all(f, e.data, e.byte_size) && write_zeros(f, padded - e.byte_size);
  }

  if (std::fclose(f) != 0) ok = false;
  if (!ok && err_out) *err_out = "failed writing .glit pack: " + path;
  return ok;
}

}  // namespace glitter
