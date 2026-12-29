#include "qwen4_ple.hpp"

#include <fcntl.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>

#include <algorithm>
#include <atomic>
#include <chrono>
#include <condition_variable>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <mutex>
#include <thread>

#if GLITTER_HAS_CUDA
#include <cuda_runtime.h>
#endif

namespace glitter::sparkqwen {

namespace {

constexpr std::uint64_t kSplitMixGamma = 0x9E3779B97F4A7C15ull;
constexpr std::uint64_t kSplitMixM1 = 0xBF58476D1CE4E5B9ull;
constexpr std::uint64_t kSplitMixM2 = 0x94D049BB133111EBull;
constexpr std::uint64_t kSeedStride = 10007ull;

std::uint64_t splitmix64(std::uint64_t value) noexcept {
  value += kSplitMixGamma;
  value = (value ^ (value >> 30)) * kSplitMixM1;
  value = (value ^ (value >> 27)) * kSplitMixM2;
  return value ^ (value >> 31);
}

bool is_prime_u64(std::uint64_t v) noexcept {
  if (v < 2) return false;
  if ((v & 1ull) == 0) return v == 2;
  if (v % 3 == 0) return v == 3;
  for (std::uint64_t d = 5; d <= v / d; d += 6) {
    if (v % d == 0 || v % (d + 2) == 0) return false;
  }
  return true;
}

std::uint64_t nth_prime_after(std::uint64_t start, std::size_t count) noexcept {
  std::uint64_t p = start;
  for (std::size_t i = 0; i < count; ++i) {
    ++p;
    while (!is_prime_u64(p)) ++p;
  }
  return p;
}

std::vector<std::uint32_t> shift_right_ignore_eos_fill(const std::uint32_t* ctx, std::size_t len,
                                                       std::size_t n, std::uint32_t eos,
                                                       std::uint32_t fill) {
  if (n == 0) return std::vector<std::uint32_t>(ctx, ctx + len);
  std::vector<std::uint32_t> out(len, fill);
  std::size_t prev = 0;
  for (std::size_t pos = 0; pos < len; ++pos) {
    if (ctx[pos] == eos) {
      const std::size_t end = pos + 1;
      if (end - prev > n) {
        std::memcpy(out.data() + prev + n, ctx + prev, (end - prev - n) * sizeof(std::uint32_t));
      }
      prev = end;
    }
  }
  if (len - prev > n) {
    std::memcpy(out.data() + prev + n, ctx + prev, (len - prev - n) * sizeof(std::uint32_t));
  }
  return out;
}

}  // namespace

bool Qwen4PleGeometry::init_derived(std::string* err_out) {
  if (ngram_size < 2) {
    if (err_out) *err_out = "PLE ngram_size must be >= 2";
    return false;
  }
  if (heads_per_ngram < 1 || unigram_vocab_size < 1 || ngram_vocab_size_base < 2) {
    if (err_out) *err_out = "PLE invalid geometry parameters";
    return false;
  }
  const std::uint32_t nh = num_heads();
  if (nh == 0 || (embed_dim % nh) != 0) {
    if (err_out) *err_out = "PLE embed_dim must divide evenly by num_heads";
    return false;
  }

  const std::uint64_t i64_max = static_cast<std::uint64_t>(std::numeric_limits<std::int64_t>::max());
  const std::uint64_t mult_max = i64_max / std::max<std::uint64_t>(unigram_vocab_size, 1ull);
  const std::uint64_t half_bound = std::max<std::uint64_t>(mult_max / 2ull, 1ull);
  const std::uint64_t base_seed = seed + kSeedStride * static_cast<std::uint64_t>(ple_layer_index);

  if (multipliers.empty()) {
    multipliers.resize(ngram_size);
    for (std::uint32_t idx = 0; idx < ngram_size; ++idx) {
      const std::uint64_t draw = base_seed + kSplitMixGamma * static_cast<std::uint64_t>(idx + 1u);
      multipliers[idx] = 2ull * (splitmix64(draw) % half_bound) + 1ull;
    }
  }
  if (multipliers.size() != ngram_size) {
    if (err_out) *err_out = "PLE multipliers length mismatch";
    return false;
  }
  const std::uint64_t max_tok = unigram_vocab_size - 1ull;
  for (std::uint64_t m : multipliers) {
    if (max_tok > 0 && m > i64_max / max_tok) {
      if (err_out) *err_out = "PLE multiplier overflows i64 at vocab_size";
      return false;
    }
  }

  if (head_vocab_sizes.empty()) {
    head_vocab_sizes.resize(nh);
    const std::size_t first = static_cast<std::size_t>(ple_layer_index) * nh;
    std::uint64_t cur_prime = ngram_vocab_size_base - 1ull;
    if (first > 0) cur_prime = nth_prime_after(cur_prime, first);
    for (std::uint32_t h = 0; h < nh; ++h) {
      cur_prime = nth_prime_after(cur_prime, 1);
      head_vocab_sizes[h] = cur_prime;
    }
  }
  if (head_vocab_sizes.size() != nh) {
    if (err_out) *err_out = "PLE head_vocab_sizes length mismatch";
    return false;
  }

  if (head_offsets.empty()) {
    head_offsets.resize(nh);
    std::uint64_t acc = 0;
    for (std::uint32_t h = 0; h < nh; ++h) {
      head_offsets[h] = acc;
      acc += head_vocab_sizes[h];
    }
  }
  if (head_offsets.size() != nh) {
    if (err_out) *err_out = "PLE head_offsets length mismatch";
    return false;
  }

  const std::uint64_t rows = padded_rows();
  if (rows > static_cast<std::uint64_t>(std::numeric_limits<std::uint32_t>::max())) {
    if (err_out) *err_out = "PLE padded_rows exceeds uint32_t range";
    return false;
  }
  return true;
}

std::uint64_t Qwen4PleGeometry::padded_rows() const noexcept {
  std::uint64_t total = 0;
  for (std::uint64_t sz : head_vocab_sizes) total += sz;
  const std::uint64_t div = std::max<std::uint64_t>(vocab_divisor, 1ull);
  return ((total + div - 1ull) / div) * div;
}

std::vector<std::uint32_t> Qwen4PleGeometry::compute_row_ids(const std::uint32_t* ctx,
                                                             std::size_t len) const {
  const std::uint32_t nh = num_heads();
  std::vector<std::uint32_t> out(len * nh, 0u);
  if (len == 0 || nh == 0 || multipliers.size() < ngram_size || head_vocab_sizes.size() < nh ||
      head_offsets.size() < nh) {
    return out;
  }

  // Clamp out-of-vocab token IDs defensively so `tok * mult` never overflows signed 64-bit.
  std::vector<std::uint32_t> safe_ctx(len);
  const std::uint32_t max_tok =
      (unigram_vocab_size > 0) ? static_cast<std::uint32_t>(unigram_vocab_size - 1ull) : 0u;
  for (std::size_t i = 0; i < len; ++i) {
    safe_ctx[i] = std::min(ctx[i], max_tok);
  }

  std::vector<std::vector<std::uint32_t>> shifts(ngram_size);
  for (std::uint32_t d = 0; d < ngram_size; ++d) {
    shifts[d] = shift_right_ignore_eos_fill(safe_ctx.data(), len, d, eos_token_id, eos_token_id);
  }

  for (std::uint32_t ng = 2; ng <= ngram_size; ++ng) {
    for (std::size_t pos = 0; pos < len; ++pos) {
      std::uint64_t mixed = 0;
      for (std::uint32_t d = 0; d < ng; ++d) {
        mixed ^= static_cast<std::uint64_t>(shifts[d][pos]) * multipliers[d];
      }
      const std::uint32_t base_head = (ng - 2u) * heads_per_ngram;
      std::uint32_t* dst = out.data() + pos * nh + base_head;
      for (std::uint32_t h = 0; h < heads_per_ngram; ++h) {
        const std::uint32_t idx = base_head + h;
        dst[h] = static_cast<std::uint32_t>((mixed % head_vocab_sizes[idx]) + head_offsets[idx]);
      }
    }
  }
  return out;
}

std::vector<std::uint32_t> Qwen4PleGeometry::compute_chunk_row_ids(const std::uint32_t* carry,
                                                                   std::size_t carry_len,
                                                                   const std::uint32_t* tokens,
                                                                   std::size_t count) const {
  const std::uint32_t nh = num_heads();
  if (count == 0 || nh == 0) return {};
  const std::size_t need_carry = (ngram_size > 1) ? static_cast<std::size_t>(ngram_size - 1u) : 0u;
  std::vector<std::uint32_t> window;
  window.reserve(need_carry + count);
  if (carry_len < need_carry) {
    window.insert(window.end(), need_carry - carry_len, eos_token_id);
    if (carry && carry_len > 0) window.insert(window.end(), carry, carry + carry_len);
  } else if (carry && need_carry > 0) {
    const std::size_t off = carry_len - need_carry;
    window.insert(window.end(), carry + off, carry + carry_len);
  }
  window.insert(window.end(), tokens, tokens + count);

  const auto full = compute_row_ids(window.data(), window.size());
  return std::vector<std::uint32_t>(full.begin() + static_cast<std::ptrdiff_t>(need_carry * nh),
                                    full.end());
}

void Qwen4PleGeometry::compute_chunk_row_ids_into(const std::uint32_t* carry, std::size_t carry_len,
                                                  const std::uint32_t* tokens, std::size_t count,
                                                  std::uint32_t* out_row_ids) const noexcept {
  const std::uint32_t nh = num_heads();
  if (count == 0 || nh == 0 || !out_row_ids || multipliers.size() < ngram_size ||
      head_vocab_sizes.size() < nh || head_offsets.size() < nh) {
    return;
  }
  const std::size_t need_carry = (ngram_size > 1) ? static_cast<std::size_t>(ngram_size - 1u) : 0u;
  if (count > 32u || ngram_size > 4u || need_carry > 3u) {
    const auto vec = compute_chunk_row_ids(carry, carry_len, tokens, count);
    std::memcpy(out_row_ids, vec.data(), vec.size() * sizeof(std::uint32_t));
    return;
  }

  std::uint32_t win[36];
  const std::uint32_t max_tok =
      (unigram_vocab_size > 0) ? static_cast<std::uint32_t>(unigram_vocab_size - 1ull) : 0u;
  std::size_t wlen = 0;
  if (carry_len < need_carry) {
    for (std::size_t i = 0; i < need_carry - carry_len; ++i) win[wlen++] = std::min(eos_token_id, max_tok);
    for (std::size_t i = 0; i < carry_len; ++i) win[wlen++] = std::min(carry[i], max_tok);
  } else {
    const std::size_t off = carry_len - need_carry;
    for (std::size_t i = 0; i < need_carry; ++i) win[wlen++] = std::min(carry[off + i], max_tok);
  }
  for (std::size_t i = 0; i < count; ++i) win[wlen++] = std::min(tokens[i], max_tok);

  std::uint32_t shifts[4][36];
  const std::uint32_t eos_c = std::min(eos_token_id, max_tok);
  for (std::uint32_t d = 0; d < ngram_size; ++d) {
    for (std::size_t p = 0; p < wlen; ++p) shifts[d][p] = eos_c;
    if (d == 0) {
      std::memcpy(shifts[0], win, wlen * sizeof(std::uint32_t));
    } else {
      std::size_t prev = 0;
      for (std::size_t p = 0; p < wlen; ++p) {
        if (win[p] == eos_c) {
          const std::size_t end = p + 1;
          if (end - prev > d) {
            std::memcpy(shifts[d] + prev + d, win + prev, (end - prev - d) * sizeof(std::uint32_t));
          }
          prev = end;
        }
      }
      if (wlen - prev > d) {
        std::memcpy(shifts[d] + prev + d, win + prev, (wlen - prev - d) * sizeof(std::uint32_t));
      }
    }
  }

  for (std::uint32_t ng = 2; ng <= ngram_size; ++ng) {
    const std::uint32_t base_head = (ng - 2u) * heads_per_ngram;
    for (std::size_t i = 0; i < count; ++i) {
      const std::size_t p = need_carry + i;
      std::uint64_t mixed = 0;
      for (std::uint32_t d = 0; d < ng; ++d) {
        mixed ^= static_cast<std::uint64_t>(shifts[d][p]) * multipliers[d];
      }
      std::uint32_t* dst = out_row_ids + i * nh + base_head;
      for (std::uint32_t h = 0; h < heads_per_ngram; ++h) {
        const std::uint32_t idx = base_head + h;
        dst[h] = static_cast<std::uint32_t>((mixed % head_vocab_sizes[idx]) + head_offsets[idx]);
      }
    }
  }
}

struct Qwen4PleTable::GatherPool {
  struct Job {
    const std::uint32_t* row_ids{nullptr};
    std::uint8_t* dst_fp8{nullptr};
    const std::uint8_t* mapped{nullptr};
    std::uint64_t total_rows{0};
    std::size_t head_dim{128};
    std::size_t total{0};
    std::size_t chunk{4};
  };

  std::vector<std::thread> workers;
  std::mutex mu;
  std::condition_variable cv_start;
  std::condition_variable cv_done;
  std::atomic<std::size_t> next_idx{0};
  Job job{};
  std::uint64_t gen{0};
  std::size_t finished{0};
  bool stop{false};

  explicit GatherPool(unsigned n_workers) {
    workers.reserve(n_workers);
    for (unsigned wi = 0; wi < n_workers; ++wi) {
      workers.emplace_back([this]() { worker_loop(); });
    }
  }

  ~GatherPool() {
    {
      std::lock_guard<std::mutex> lk(mu);
      stop = true;
    }
    cv_start.notify_all();
    for (auto& t : workers) {
      if (t.joinable()) t.join();
    }
  }

  /// Starts reading a row from disk without waiting for it.
  static void announce(const std::uint8_t* row) noexcept {
    static const auto page = static_cast<std::uintptr_t>(::sysconf(_SC_PAGESIZE));
    (void)::madvise(reinterpret_cast<void*>(reinterpret_cast<std::uintptr_t>(row) & ~(page - 1)), page,
                    MADV_WILLNEED);
  }

  /// A job without a destination announces its rows.
  static void exec_chunk(const Job& j, std::atomic<std::size_t>& cursor) noexcept {
    const std::size_t hd = j.head_dim;
    const std::size_t total = j.total;
    const std::size_t step = j.chunk;
    for (;;) {
      const std::size_t beg = cursor.fetch_add(step, std::memory_order_relaxed);
      if (beg >= total) break;
      const std::size_t end = std::min(total, beg + step);
      for (std::size_t i = beg; i < end; ++i) {
        const std::uint64_t rid = j.row_ids[i];
        if (!j.dst_fp8) {
          if (rid < j.total_rows) announce(j.mapped + rid * hd);
          continue;
        }
        std::uint8_t* dst = j.dst_fp8 + i * hd;
        if (rid < j.total_rows) {
          std::memcpy(dst, j.mapped + rid * hd, hd);
        } else {
          std::memset(dst, 0, hd);
        }
      }
    }
  }

  void worker_loop() noexcept {
    std::uint64_t seen_gen = 0;
    for (;;) {
      Job local{};
      {
        std::unique_lock<std::mutex> lk(mu);
        cv_start.wait(lk, [&]() { return stop || gen != seen_gen; });
        if (stop) return;
        seen_gen = gen;
        local = job;
      }
      exec_chunk(local, next_idx);
      {
        std::lock_guard<std::mutex> lk(mu);
        ++finished;
        if (finished >= workers.size()) cv_done.notify_one();
      }
    }
  }

  void run(const Job& j) noexcept {
    {
      std::lock_guard<std::mutex> lk(mu);
      job = j;
      next_idx.store(0, std::memory_order_relaxed);
      finished = 0;
      ++gen;
    }
    cv_start.notify_all();
    exec_chunk(j, next_idx);
    std::unique_lock<std::mutex> lk(mu);
    cv_done.wait(lk, [&]() { return finished >= workers.size(); });
  }
};

Qwen4PleTable::Qwen4PleTable() = default;
Qwen4PleTable::~Qwen4PleTable() { close(); }

Qwen4PleTable::Qwen4PleTable(Qwen4PleTable&& other) noexcept { swap(other); }

Qwen4PleTable& Qwen4PleTable::operator=(Qwen4PleTable&& other) noexcept {
  if (this != &other) {
    close();
    swap(other);
  }
  return *this;
}

void Qwen4PleTable::swap(Qwen4PleTable& other) noexcept {
  std::swap(mode_, other.mode_);
  std::swap(fd_, other.fd_);
  std::swap(mapped_, other.mapped_);
  std::swap(mapped_bytes_, other.mapped_bytes_);
  std::swap(dev_ptr_, other.dev_ptr_);
  std::swap(owns_dev_ptr_, other.owns_dev_ptr_);
  std::swap(total_rows_, other.total_rows_);
  std::swap(head_dim_, other.head_dim_);
  std::swap(weight_scale_, other.weight_scale_);
  std::swap(gather_pool_, other.gather_pool_);
}

void Qwen4PleTable::close() noexcept {
  gather_pool_.reset();
#if GLITTER_HAS_CUDA
  if (owns_dev_ptr_ && dev_ptr_) {
    cudaFree(const_cast<void*>(dev_ptr_));
  }
#endif
  if (mapped_ && mapped_ != MAP_FAILED) {
    ::munmap(const_cast<std::uint8_t*>(mapped_), mapped_bytes_);
  }
  if (fd_ >= 0) {
#if defined(POSIX_FADV_DONTNEED)
    if (mode_ == Mode::Mmap) {
      (void)::posix_fadvise(fd_, 0, 0, POSIX_FADV_DONTNEED);
    }
#endif
    ::close(fd_);
  }
  mapped_ = nullptr;
  mapped_bytes_ = 0;
  fd_ = -1;
  dev_ptr_ = nullptr;
  owns_dev_ptr_ = false;
  total_rows_ = 0;
  mode_ = Mode::None;
}

bool Qwen4PleTable::open_mmap(const std::string& path, std::uint64_t expected_rows,
                              std::uint32_t head_dim, float weight_scale, std::string* err_out) {
  close();
  const int fd = ::open(path.c_str(), O_RDONLY);
  if (fd < 0) {
    if (err_out) *err_out = "Failed to open PLE n-gram table: " + path;
    return false;
  }
  struct stat st{};
  if (::fstat(fd, &st) != 0 || st.st_size <= 0) {
    ::close(fd);
    if (err_out) *err_out = "Invalid PLE n-gram table file size: " + path;
    return false;
  }
  const std::size_t fsz = static_cast<std::size_t>(st.st_size);
  const std::size_t need = static_cast<std::size_t>(expected_rows) * static_cast<std::size_t>(head_dim);
  if (fsz < need) {
    ::close(fd);
    if (err_out) {
      *err_out = "PLE n-gram table too small (" + std::to_string(fsz) + " B < expected " +
                 std::to_string(need) + " B): " + path;
    }
    return false;
  }
  void* p = ::mmap(nullptr, fsz, PROT_READ, MAP_PRIVATE, fd, 0);
  if (p == MAP_FAILED) {
    ::close(fd);
    if (err_out) *err_out = "mmap failed for PLE n-gram table: " + path;
    return false;
  }
#if defined(MADV_RANDOM)
  (void)::madvise(p, fsz, MADV_RANDOM);
#endif
  fd_ = fd;
  mapped_ = static_cast<const std::uint8_t*>(p);
  mapped_bytes_ = fsz;
  total_rows_ = expected_rows;
  head_dim_ = head_dim;
  weight_scale_ = weight_scale;
  mode_ = Mode::Mmap;
  unsigned n_threads = std::max(4u, std::min(16u, std::thread::hardware_concurrency()));
  if (const char* env_t = std::getenv("GLITTER_PLE_GATHER_THREADS"); env_t && env_t[0] != '\0') {
    const int parsed = std::atoi(env_t);
    if (parsed >= 1) n_threads = static_cast<unsigned>(std::min(parsed, 32));
  }
  if (n_threads > 1u) {
    gather_pool_ = std::make_unique<GatherPool>(n_threads - 1u);
  }
  return true;
}

void Qwen4PleTable::bind_resident(const void* dev_fp8_ptr, std::uint64_t total_rows,
                                  std::uint32_t head_dim, float weight_scale) noexcept {
  close();
  dev_ptr_ = dev_fp8_ptr;
  owns_dev_ptr_ = false;
  total_rows_ = total_rows;
  head_dim_ = head_dim;
  weight_scale_ = weight_scale;
  mapped_bytes_ = static_cast<std::size_t>(total_rows) * static_cast<std::size_t>(head_dim);
  mode_ = Mode::Resident;
}

bool Qwen4PleTable::load_resident_file(const std::string& path, std::uint64_t expected_rows,
                                       std::uint32_t head_dim, float weight_scale,
                                       std::string* err_out,
                                       bool (*cancel_fn)(void*) noexcept, void* cancel_user) {
#if !GLITTER_HAS_CUDA
  (void)path;
  (void)expected_rows;
  (void)head_dim;
  (void)weight_scale;
  (void)cancel_fn;
  (void)cancel_user;
  if (err_out) *err_out = "Resident PLE table requires CUDA build";
  return false;
#else
  close();
  auto is_cancelled = [&]() noexcept { return cancel_fn && cancel_fn(cancel_user); };
  if (is_cancelled()) {
    if (err_out) *err_out = "cancelled";
    return false;
  }
  const auto t0 = std::chrono::steady_clock::now();
  const int fd = ::open(path.c_str(), O_RDONLY);
  if (fd < 0) {
    if (err_out) *err_out = "Failed to open PLE n-gram table: " + path;
    return false;
  }
  struct stat st{};
  if (::fstat(fd, &st) != 0 || st.st_size <= 0) {
    ::close(fd);
    if (err_out) *err_out = "Invalid PLE n-gram table file size: " + path;
    return false;
  }
  const std::size_t fsz = static_cast<std::size_t>(st.st_size);
  const std::size_t need =
      static_cast<std::size_t>(expected_rows) * static_cast<std::size_t>(head_dim);
  if (fsz < need) {
    ::close(fd);
    if (err_out) {
      *err_out = "PLE n-gram table too small (" + std::to_string(fsz) + " B < expected " +
                 std::to_string(need) + " B): " + path;
    }
    return false;
  }
#if defined(POSIX_FADV_SEQUENTIAL)
  // Avoid whole-file POSIX_FADV_WILLNEED on UMA hosts so the kernel doesn't speculatively
  // duplicate 19 GiB into Linux page cache alongside the GPU allocation.
  (void)::posix_fadvise(fd, 0, static_cast<off_t>(need), POSIX_FADV_SEQUENTIAL);
#endif

  void* d_buf = nullptr;
  if (cudaMalloc(&d_buf, need) != cudaSuccess) {
    ::close(fd);
    if (err_out) *err_out = "cudaMalloc failed for resident PLE table";
    return false;
  }

  const std::size_t kChunk =
      cancel_fn ? (32ull * 1024ull * 1024ull) : (64ull * 1024ull * 1024ull);
  void* h_stage[2] = {nullptr, nullptr};
  cudaStream_t copy_s = nullptr;
  cudaEvent_t done_ev[2] = {nullptr, nullptr};
  bool pinned_ok = (cudaMallocHost(&h_stage[0], kChunk) == cudaSuccess) &&
                   (cudaMallocHost(&h_stage[1], kChunk) == cudaSuccess) &&
                   (cudaStreamCreateWithFlags(&copy_s, cudaStreamNonBlocking) == cudaSuccess) &&
                   (cudaEventCreateWithFlags(&done_ev[0], cudaEventDisableTiming) == cudaSuccess) &&
                   (cudaEventCreateWithFlags(&done_ev[1], cudaEventDisableTiming) == cudaSuccess);

  std::vector<std::uint8_t> fallback_buf;
  if (!pinned_ok) {
    if (done_ev[0]) cudaEventDestroy(done_ev[0]);
    if (done_ev[1]) cudaEventDestroy(done_ev[1]);
    if (copy_s) cudaStreamDestroy(copy_s);
    if (h_stage[0]) cudaFreeHost(h_stage[0]);
    if (h_stage[1]) cudaFreeHost(h_stage[1]);
    h_stage[0] = h_stage[1] = nullptr;
    copy_s = nullptr;
    done_ev[0] = done_ev[1] = nullptr;
    fallback_buf.resize(kChunk);
  }

  auto* dst_base = static_cast<std::uint8_t*>(d_buf);
  std::size_t off = 0;
  int slot = 0;
  bool ok = true;
  bool cancelled = false;
  bool inflight[2] = {false, false};
  while (off < need) {
    if (is_cancelled()) {
      cancelled = true;
      ok = false;
      break;
    }
    if (pinned_ok && inflight[slot]) {
      cudaEventSynchronize(done_ev[slot]);
      inflight[slot] = false;
    }
    const std::size_t want = std::min(kChunk, need - off);
    auto* buf = pinned_ok ? static_cast<std::uint8_t*>(h_stage[slot]) : fallback_buf.data();
    std::size_t got = 0;
    while (got < want) {
      const ssize_t r = ::read(fd, buf + got, want - got);
      if (r <= 0) {
        ok = false;
        break;
      }
      got += static_cast<std::size_t>(r);
    }
    if (!ok) break;
#if defined(POSIX_FADV_DONTNEED)
    // Release streamed file pages from Linux page cache so 19 GiB isn't duplicated in host RAM.
    (void)::posix_fadvise(fd, static_cast<off_t>(off), static_cast<off_t>(want),
                          POSIX_FADV_DONTNEED);
#endif
    if (pinned_ok) {
      if (cudaMemcpyAsync(dst_base + off, buf, want, cudaMemcpyHostToDevice, copy_s) !=
          cudaSuccess) {
        ok = false;
        break;
      }
      cudaEventRecord(done_ev[slot], copy_s);
      inflight[slot] = true;
      slot ^= 1;
    } else {
      if (cudaMemcpy(dst_base + off, buf, want, cudaMemcpyHostToDevice) != cudaSuccess) {
        ok = false;
        break;
      }
    }
    off += want;
  }

  if (pinned_ok) {
    cudaStreamSynchronize(copy_s);
    cudaEventDestroy(done_ev[0]);
    cudaEventDestroy(done_ev[1]);
    cudaStreamDestroy(copy_s);
    cudaFreeHost(h_stage[0]);
    cudaFreeHost(h_stage[1]);
  }
#if defined(POSIX_FADV_DONTNEED)
  (void)::posix_fadvise(fd, 0, 0, POSIX_FADV_DONTNEED);
#endif
  ::close(fd);
  if (!ok) {
    cudaFree(d_buf);
    if (err_out) {
      *err_out = cancelled ? "cancelled"
                           : ("Failed streaming resident PLE table into GPU memory: " + path);
    }
    return false;
  }

  dev_ptr_ = d_buf;
  owns_dev_ptr_ = true;
  total_rows_ = expected_rows;
  head_dim_ = head_dim;
  weight_scale_ = weight_scale;
  mapped_bytes_ = need;
  mode_ = Mode::Resident;
  const double ms =
      std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
  std::fprintf(stderr,
               "[glitter-sparkqwen] Resident PLE table loaded into GPU (%.2f GiB in %.0f ms, %.1f GB/s)\n",
               static_cast<double>(need) / (1024.0 * 1024.0 * 1024.0), ms,
               (ms > 0.0) ? (static_cast<double>(need) / (ms * 1e6)) : 0.0);
  return true;
#endif
}

bool Qwen4PleTable::gather_mmap_rows(const std::uint32_t* row_ids, std::size_t count,
                                     std::uint32_t num_heads,
                                     std::uint8_t* dst_fp8) const noexcept {
  if (mode_ != Mode::Mmap || !mapped_ || !row_ids || !dst_fp8) return false;
  const std::size_t hd = head_dim_;
  const std::size_t total = count * static_cast<std::size_t>(num_heads);
  static const std::size_t kMinParallelItems = []() -> std::size_t {
    if (const char* e = std::getenv("GLITTER_PLE_GATHER_MIN_ITEMS"); e && e[0] != '\0') {
      const int v = std::atoi(e);
      if (v >= 1) return static_cast<std::size_t>(v);
    }
    return 32u;
  }();
  if (gather_pool_ && total >= kMinParallelItems) {
    const std::size_t n_all = gather_pool_->workers.size() + 1u;
    const std::size_t chunk = std::clamp<std::size_t>(total / (n_all * 4u), 1u, 16u);
    // Three times as fast from disk as waiting for one row after another.
    if (total >= 256u) gather_pool_->run({row_ids, nullptr, mapped_, total_rows_, hd, total, chunk});
    GatherPool::Job j{row_ids, dst_fp8, mapped_, total_rows_, hd, total, chunk};
    gather_pool_->run(j);
    return true;
  }
  for (std::size_t i = 0; i < total; ++i) {
    const std::uint64_t rid = row_ids[i];
    std::uint8_t* dst = dst_fp8 + i * hd;
    if (rid < total_rows_) {
      std::memcpy(dst, mapped_ + rid * hd, hd);
    } else {
      std::memset(dst, 0, hd);
    }
  }
  return true;
}

}  // namespace glitter::sparkqwen
