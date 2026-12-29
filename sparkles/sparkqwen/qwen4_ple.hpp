#pragma once

#include <cstddef>
#include <cstdint>
#include <memory>
#include <string>
#include <vector>

namespace glitter::sparkqwen {

/// Qwen4 (`qwen4_exp`) Per-Layer Embedding (PLE) n-gram geometry and table reader.
///
/// Matches HuggingFace `Qwen4ExpTextNGramEmbedding` and Atlas `ngram_qwen4exp.rs`
/// bit-for-bit:
///   - `layer_multipliers`: seeded SplitMix64 odd draws bounded by `(2^63-1)/vocab`.
///   - `head_vocab_sizes`: consecutive primes strictly above `base - 1`.
///   - `head_offsets`: prefix sum of `head_vocab_sizes`.
///   - `shift_right_ignore_eos_fill`: shifts reset at `eos_token_id`, filled with `eos_token_id`.
///   - `ngram_ids`: XOR of `shifts[d] * multipliers[d]`, modulo `sizes[h]`, plus `offsets[h]`.
struct Qwen4PleGeometry {
  std::uint32_t ngram_size{3};
  std::uint32_t heads_per_ngram{8};
  std::uint64_t unigram_vocab_size{248320};
  std::uint32_t embed_dim{2048};
  std::uint32_t ple_layer_index{0};
  std::uint64_t vocab_divisor{512};
  std::uint64_t ngram_vocab_size_base{10000000};
  std::uint32_t eos_token_id{248044};
  std::uint64_t seed{1234};

  // Optional explicit buffers loaded from checkpoint metadata (validated against derivation).
  std::vector<std::uint64_t> multipliers;
  std::vector<std::uint64_t> head_vocab_sizes;
  std::vector<std::uint64_t> head_offsets;

  [[nodiscard]] std::uint32_t num_heads() const noexcept {
    return heads_per_ngram * (ngram_size > 1 ? (ngram_size - 1) : 0);
  }
  [[nodiscard]] std::uint32_t head_dim() const noexcept {
    const std::uint32_t h = num_heads();
    return h > 0 ? (embed_dim / h) : 0;
  }

  /// Derive `multipliers`, `head_vocab_sizes`, and `head_offsets` deterministically from config.
  [[nodiscard]] bool init_derived(std::string* err_out = nullptr);

  /// Total rows in the flat concatenated table (padded up to `vocab_divisor`).
  [[nodiscard]] std::uint64_t padded_rows() const noexcept;

  /// Compute global row IDs for `ctx` (length T).
  /// Output layout is row-major `[T, num_heads]` so row `t`'s `num_heads` IDs are contiguous!
  [[nodiscard]] std::vector<std::uint32_t> compute_row_ids(const std::uint32_t* ctx,
                                                           std::size_t len) const;

  /// Compute global row IDs for a chunk `tokens[0..count)` preceded by up to `ngram_size - 1`
  /// carry tokens (`carry[0..carry_len)` — caller passes EOS-padded carry at sequence start!).
  /// Output layout is `[count, num_heads]`.
  [[nodiscard]] std::vector<std::uint32_t> compute_chunk_row_ids(const std::uint32_t* carry,
                                                                 std::size_t carry_len,
                                                                 const std::uint32_t* tokens,
                                                                 std::size_t count) const;

  /// Zero-allocation fast path for decode/verify (`count <= 32`): writes `[count, num_heads]`
  /// directly into `out_row_ids` without any heap allocations.
  void compute_chunk_row_ids_into(const std::uint32_t* carry, std::size_t carry_len,
                                  const std::uint32_t* tokens, std::size_t count,
                                  std::uint32_t* out_row_ids) const noexcept;
};

/// Backing store for the FP8 E4M3 PLE n-gram table (`~19.07 GiB` for Qwen4-35B-A3B).
///
/// Supports two zero-copy storage modes:
///   1. `Mmap` (default for all-in-one Glitter presence stack): mmaps external `ple_ngram.bin`
///      read-only on CPU (0 GiB GPU WeightArena!). Gathers `num_heads * head_dim` = `2 KiB/token`
///      on demand and uploads only the gathered slice `[rows, 2048]` FP8 via H2D.
///   2. `Resident`: table lives directly in Glitter's shared GPU `WeightArena` (`19.07 GiB`)
///      for direct on-GPU gather with zero host page-faults.
class Qwen4PleTable {
 public:
  enum class Mode : std::uint8_t {
    None = 0,
    Mmap = 1,
    Resident = 2,
  };

  Qwen4PleTable();
  ~Qwen4PleTable();

  Qwen4PleTable(const Qwen4PleTable&) = delete;
  Qwen4PleTable& operator=(const Qwen4PleTable&) = delete;
  Qwen4PleTable(Qwen4PleTable&& other) noexcept;
  Qwen4PleTable& operator=(Qwen4PleTable&& other) noexcept;

  void swap(Qwen4PleTable& other) noexcept;

  [[nodiscard]] bool open_mmap(const std::string& path, std::uint64_t expected_rows,
                               std::uint32_t head_dim, float weight_scale,
                               std::string* err_out = nullptr);

  /// Stream `ple_ngram.bin` directly into a single GPU-resident `cudaMalloc` slab so every
  /// prefill and decode gather runs on GPU in microseconds with ZERO NVMe page faults.
  /// Optional `cancel_fn(cancel_user)` is polled every 32 MiB chunk for fast abort.
  [[nodiscard]] bool load_resident_file(const std::string& path, std::uint64_t expected_rows,
                                        std::uint32_t head_dim, float weight_scale,
                                        std::string* err_out = nullptr,
                                        bool (*cancel_fn)(void*) noexcept = nullptr,
                                        void* cancel_user = nullptr);

  void bind_resident(const void* dev_fp8_ptr, std::uint64_t total_rows, std::uint32_t head_dim,
                     float weight_scale) noexcept;

  void close() noexcept;

  [[nodiscard]] Mode mode() const noexcept { return mode_; }
  [[nodiscard]] bool ready() const noexcept { return mode_ != Mode::None; }
  [[nodiscard]] bool owns_resident() const noexcept {
    return mode_ == Mode::Resident && owns_dev_ptr_ && dev_ptr_ != nullptr;
  }
  [[nodiscard]] std::uint64_t total_rows() const noexcept { return total_rows_; }
  [[nodiscard]] std::uint32_t head_dim() const noexcept { return head_dim_; }
  [[nodiscard]] float weight_scale() const noexcept { return weight_scale_; }
  [[nodiscard]] std::size_t byte_size() const noexcept { return mapped_bytes_; }
  [[nodiscard]] const void* resident_dev_ptr() const noexcept { return dev_ptr_; }

  /// Gather `[count, num_heads]` row IDs from the mmap'd FP8 table into `dst_fp8`
  /// (`count * num_heads * head_dim` bytes).
  [[nodiscard]] bool gather_mmap_rows(const std::uint32_t* row_ids, std::size_t count,
                                      std::uint32_t num_heads, std::uint8_t* dst_fp8) const noexcept;

 private:
  Mode mode_{Mode::None};
  int fd_{-1};
  const std::uint8_t* mapped_{nullptr};
  std::size_t mapped_bytes_{0};
  const void* dev_ptr_{nullptr};
  bool owns_dev_ptr_{false};
  std::uint64_t total_rows_{0};
  std::uint32_t head_dim_{128};
  float weight_scale_{1.0f};
  struct GatherPool;
  std::unique_ptr<GatherPool> gather_pool_;
};

}  // namespace glitter::sparkqwen
