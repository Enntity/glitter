#pragma once

#include <cstddef>
#include <cstdint>
#include <string>
#include <string_view>
#include <unordered_map>
#include <vector>

#include "glitter/cuda_ctx.hpp"
#include "glitter/format.hpp"
#include "glitter/memory.hpp"
#include "glitter/model.hpp"
#include "glitter/scheduler.hpp"
#include "glitter/tensor_bus.hpp"

#if defined(_WIN32)
#define GLITTER_SPARKLE_EXPORT __declspec(dllexport)
#else
#define GLITTER_SPARKLE_EXPORT __attribute__((visibility("default")))
#endif

namespace glitter {

inline constexpr std::uint32_t kSparkleAbiVersion = 2;

enum SparkleCap : std::uint32_t {
  kSparkleCapNone = 0,
  kSparkleCapCudaGraph = 1u << 0,
  kSparkleCapTrt = 1u << 1,
  kSparkleCapCutlass = 1u << 2,
  kSparkleCapKvPool = 1u << 3,
  kSparkleCapLiveSwitch = 1u << 4,
};

/// Tiny zero-dependency JSON helpers shared by SparkleHost, plugins, and servers.
namespace json {
[[nodiscard]] bool get_string(std::string_view obj, std::string_view key, std::string& out);
[[nodiscard]] bool get_number(std::string_view obj, std::string_view key, double& out);
[[nodiscard]] bool get_int(std::string_view obj, std::string_view key, int& out);
[[nodiscard]] bool get_bool(std::string_view obj, std::string_view key, bool& out);
[[nodiscard]] bool get_object(std::string_view obj, std::string_view key, std::string_view& out);
[[nodiscard]] bool get_string_array(std::string_view obj, std::string_view key,
                                    std::vector<std::string>& out);
[[nodiscard]] bool parse_flat_map(std::string_view obj,
                                  std::unordered_map<std::string, std::string>& out);
[[nodiscard]] std::string escape(std::string_view s);
}  // namespace json

/// Self-describing model bundle loaded from `<dir>/sparkle.json`, `<file>.json`, or bare `<file>.glit`.
struct SparklePack {
  std::string pack_path;
  std::string base_dir;
  std::string arch;
  std::string name;
  std::string weights_path;
  std::unordered_map<std::string, std::string> assets;
  std::unordered_map<std::string, std::string> options;

  [[nodiscard]] std::string asset(std::string_view key, std::string def = {}) const;
  [[nodiscard]] std::string option(std::string_view key, std::string def = {}) const;
  [[nodiscard]] int option_int(std::string_view key, int def) const;
  [[nodiscard]] float option_float(std::string_view key, float def) const;
  [[nodiscard]] bool option_bool(std::string_view key, bool def) const;

  [[nodiscard]] static bool load(const std::string& path, SparklePack& out,
                                 std::string* err_out = nullptr);
};

/// Exact memory footprint reported by a Sparkle plugin BEFORE Glitter allocates shared arenas.
struct SparkleFootprint {
  std::size_t weight_bytes{0};
  std::size_t private_state_bytes{0};
  std::size_t scratch_bytes{0};
  std::size_t kv_bytes_min{0};
  std::size_t kv_bytes_ideal{0};
};

/// Optional cooperative preemption hook so background Sparkles (LLM/scorer/media) yield the single
/// shared GPU stream between micro-quanta whenever a Hard-RT audio/video chunk or foreground LLM
/// turn is waiting, and release GPU ownership across multi-second NVMe weight streaming / TRT load.
struct GpuYieldHook {
  bool (*fn)(void* user) noexcept{nullptr};  // false: what is being made is not wanted any more
  void* user{nullptr};
  void (*begin_io)(void* user) noexcept{nullptr};
  void (*end_io)(void* user) noexcept{nullptr};
};

inline constexpr const char* kGaveWay = "it made way for another picture or film";

struct ScopedGpuIoSuspend {
  const GpuYieldHook* hook{nullptr};
  bool active{false};
  explicit ScopedGpuIoSuspend(const GpuYieldHook* h) noexcept : hook(h) {
    if (hook && hook->begin_io && hook->end_io) {
      hook->begin_io(hook->user);
      active = true;
    }
  }
  ~ScopedGpuIoSuspend() noexcept {
    if (active && hook && hook->end_io) {
      hook->end_io(hook->user);
    }
  }
  ScopedGpuIoSuspend(const ScopedGpuIoSuspend&) = delete;
  ScopedGpuIoSuspend& operator=(const ScopedGpuIoSuspend&) = delete;
};

/// Optional per-thread streaming callback so HTTP SSE handlers receive live JSON/SSE chunks from
/// a Sparkle command (e.g. token-by-token OpenAI deltas) without buffering full generations.
struct StreamSink {
  bool (*emit)(void* user, const char* data, std::size_t len) noexcept{nullptr};
  void* user{nullptr};
};

StreamSink current_thread_stream_sink() noexcept;

class StreamSinkScope {
 public:
  StreamSinkScope(bool (*emit)(void*, const char*, std::size_t) noexcept, void* user) noexcept;
  ~StreamSinkScope() noexcept;
  StreamSinkScope(const StreamSinkScope&) = delete;
  StreamSinkScope& operator=(const StreamSinkScope&) = delete;

 private:
  StreamSink prev_;
};

/// Optional per-thread cancellation & KV-bank routing context handed to LLM Sparkles so background
/// thinking/synthesis runs in an isolated KV bank and aborts in <= 15-40 ms on disconnect or
/// foreground preemption without evicting the live voice KV cache.
struct CancelHook {
  bool (*is_cancelled)(void* user) noexcept{nullptr};
  void* user{nullptr};
  int kv_bank{0};                        // 0 = foreground/live, 1 = background/presence
  std::uint32_t prefill_chunk_override{0};  // 0 = engine default; >0 caps prefill chunk for fast cancel
};

CancelHook current_thread_cancel_hook() noexcept;

class CancelScope {
 public:
  CancelScope(bool (*is_cancelled)(void*) noexcept, void* user, int kv_bank = 0,
              std::uint32_t prefill_chunk_override = 0) noexcept;
  ~CancelScope() noexcept;
  CancelScope(const CancelScope&) = delete;
  CancelScope& operator=(const CancelScope&) = delete;

 private:
  CancelHook prev_;
};

/// Shared single-process, single-stream GPU/memory runtime handed to every loaded Sparkle.
struct SparkleRuntime {
  CudaContext* cuda{nullptr};
  WeightArena* weights{nullptr};
  KvPagePool* kv_pool{nullptr};
  Scratchpad* scratch{nullptr};
  TensorBus* bus{nullptr};
  const GpuYieldHook* gpu_yield{nullptr};
};

/// Versioned C ABI exported by every `libglitter_sparkle_<arch>.{so,dylib}` via `glitter_sparkle_v1()`.
struct GlitterSparkleV1 {
  std::uint32_t abi_version;
  const char* arch;     // Canonical arch name ("drama3", "flashhead", "qwen")
  const char* aliases;  // Optional comma-separated aliases ("qwen2,qwen3,qwen3_embedding")
  const char* version;
  ModelKind kind;
  std::uint32_t caps;
  bool (*probe)(const SparklePack& pack, SparkleFootprint* out, std::string* err_out);
  ModelSlot* (*create)(ModelId id, const char* name);
  void (*destroy)(ModelSlot* slot);
};

using GlitterSparkleEntryFn = const GlitterSparkleV1* (*)();

/// Register a statically linked Sparkle (used when `-DGLITTER_STATIC_SPARKLES=ON` or in tests).
void register_static_sparkle(const GlitterSparkleV1* desc);

/// Metadata returned when scanning installed Sparkles (`glitter sparkles`).
struct DiscoveredSparkle {
  std::string arch;
  std::string aliases;
  std::string version;
  std::string library_path;
  ModelKind kind{ModelKind::Custom};
  std::uint32_t caps{0};
  bool is_static{false};
};

struct SparklePlanEntry {
  SparklePack pack;
  std::string resolved_arch;
  ModelKind kind{ModelKind::Custom};
  std::uint32_t caps{0};
  SparkleFootprint footprint{};
};

/// Result of upfront multi-model memory admission planning.
struct SparkleAdmissionPlan {
  std::vector<SparklePlanEntry> entries;
  std::size_t weight_arena_bytes{0};
  std::size_t private_state_bytes{0};
  std::size_t scratch_bytes{0};
  std::size_t kv_pool_bytes{0};
  std::size_t total_estimated_bytes{0};
  std::size_t budget_bytes{0};
  bool fits{true};
  std::string message;
};

struct LoadedSparkleInfo {
  ModelId id{kInvalidModelId};
  std::string name;
  std::string arch;
  ModelKind kind{ModelKind::Custom};
  std::size_t weight_bytes{0};
  ModelSlot* slot{nullptr};
  bool ephemeral{false};
};

struct DormantSparkleInfo {
  std::string name;
  std::string arch;
  std::string pack_path;
  bool keep_warm_after_use{false};
  ModelId active_id{kInvalidModelId};
  std::uint64_t swap_in_count{0};
  double last_swap_in_ms{0.0};
};

struct DynamicSwapStats {
  std::uint64_t total_swap_ins{0};
  std::uint64_t total_swap_outs{0};
  double last_swap_in_ms{0.0};
  double total_swap_in_ms{0.0};
  std::size_t last_reclaimed_bytes{0};
  std::size_t peak_ephemeral_bytes{0};
};

/// Dynamic Sparkle host: discovers, dlopens ONLY required model plugins, plans unified memory,
/// manages live load/unload (`WeightArena::free_owner` + `KvPagePool::purge_model`), and drives
/// all co-resident models through ONE `CudaContext` and ONE `QuantumScheduler`.
class SparkleHost {
 public:
  explicit SparkleHost(SchedulerConfig sched_cfg = {});
  ~SparkleHost();

  SparkleHost(const SparkleHost&) = delete;
  SparkleHost& operator=(const SparkleHost&) = delete;

  void add_search_dir(std::string dir);
  void add_default_search_dirs(const char* argv0 = nullptr);

  /// Discover all installed Sparkle plugins (NOTE: only used for listing/inspection; normal
  /// `plan`/`load` only `dlopen()`s the exact `.so`s needed for the requested models!).
  [[nodiscard]] std::vector<DiscoveredSparkle> discover() const;

  /// Initialize single CUDA context (if CUDA enabled; gracefully stays host-only if unavailable).
  /// Also attaches GB10 2 GiB DisplayCarveout automatically when inherited via env or enabled.
  [[nodiscard]] bool init_device(int device_ordinal = 0, std::string* err_out = nullptr,
                                 bool try_display_carveout = false);

  /// Explicitly try to acquire/map the GB10 2 GiB display carveout (safe no-op if unavailable).
  bool init_display_carveout(bool allow_in_process_acquire = true,
                             const std::string& lock_path = {},
                             std::string* msg_out = nullptr);

  /// Reclaimed GB10 display carveout capacity in bytes (0 if inactive).
  [[nodiscard]] std::size_t display_carveout_bytes() const noexcept;

  /// Plan exact memory allocation for an arbitrary set of Sparkle packs BEFORE allocating arenas.
  /// `mem_budget_bytes == 0` auto-detects free GPU/UMA memory minus a 2 GiB safety margin.
  /// `extra_weight_headroom_bytes` reserves space in `WeightArena` for later live hot-swaps.
  [[nodiscard]] bool plan(const std::vector<SparklePack>& packs, SparkleAdmissionPlan& plan_out,
                          std::size_t mem_budget_bytes = 0,
                          std::size_t extra_weight_headroom_bytes = 0,
                          std::string* err_out = nullptr);

  /// Initialize unified arenas directly with explicit sizes (useful for tests or custom hosts).
  [[nodiscard]] bool init_arenas(std::size_t weight_bytes, std::size_t kv_pages,
                                 std::size_t kv_page_bytes, std::size_t scratch_bytes,
                                 MemKind mem_kind = MemKind::Device,
                                 std::string* err_out = nullptr);

  /// Plan, allocate right-sized unified arenas, and load all requested Sparkle packs on 1 stream.
  [[nodiscard]] bool init_and_load(const std::vector<SparklePack>& packs,
                                   std::size_t mem_budget_bytes = 0,
                                   std::size_t extra_weight_headroom_bytes = 0,
                                   std::string* err_out = nullptr);

  /// Live-load one Sparkle into the active arenas & scheduler.
  /// When `ephemeral == true`, its weights allocate dedicated detachable GPU/UMA slabs so
  /// `unload_sparkle()` immediately returns 100% of those bytes to CUDA/Linux page cache.
  [[nodiscard]] bool load_sparkle(const SparklePack& pack, ModelId* id_out = nullptr,
                                  std::string* err_out = nullptr, bool ephemeral = false);

  /// Live-unload a Sparkle: unregisters from scheduler, releases KV pages & WeightArena slice,
  /// destroys slot, and `dlclose()`s the plugin `.so` when no slots of that arch remain.
  bool unload_sparkle(ModelId id);

  /// Register an occasional Sparkle pack as dormant (0 bytes of GPU RAM until invoked).
  /// When requested via `acquire_on_demand()`, Glitter streams it from read-only NVMe into an
  /// ephemeral slab and frees 100% of its GPU RAM on `release_on_demand()` (unless `keep_warm`).
  bool register_dormant(SparklePack pack, bool keep_warm_after_use = false);

  /// Non-blocking OS page-cache prefetch (`POSIX_FADV_WILLNEED`) for a dormant Sparkle's files.
  bool prefetch_dormant(std::string_view arch_or_name) const noexcept;

  /// Ensure a dormant (or already-loaded) Sparkle is resident in GPU memory.
  /// Sets `was_swapped_in` to true when this call loaded it from NVMe on demand.
  [[nodiscard]] bool acquire_on_demand(std::string_view arch_or_name, ModelId* id_out,
                                       bool* was_swapped_in = nullptr,
                                       std::string* err_out = nullptr);

  /// Release an on-demand Sparkle: if ephemeral and not marked `keep_warm_after_use`, unloads it
  /// immediately so 100% of its GPU memory returns to UMA/Linux page cache.
  bool release_on_demand(ModelId id);

  [[nodiscard]] std::vector<DormantSparkleInfo> dormant_slots() const;
  [[nodiscard]] const SparklePack* find_dormant_pack(std::string_view arch_or_name) const noexcept;
  [[nodiscard]] DynamicSwapStats dynamic_swap_stats() const noexcept { return swap_stats_; }

  /// Unload all active Sparkles cleanly.
  void unload_all();

  /// Model-agnostic control-plane dispatch to a loaded Sparkle slot.
  [[nodiscard]] bool command(ModelId id, std::string_view cmd, std::string_view json_args,
                             std::string* json_out = nullptr,
                             std::vector<std::byte>* bin_out = nullptr,
                             std::string* err_out = nullptr);

  [[nodiscard]] ModelSlot* slot(ModelId id) const noexcept;
  [[nodiscard]] ModelId find_by_kind(ModelKind kind) const noexcept;
  [[nodiscard]] ModelId find_by_arch(std::string_view arch) const noexcept;
  [[nodiscard]] ModelId find_by_name(std::string_view name) const noexcept;
  [[nodiscard]] std::vector<LoadedSparkleInfo> loaded_slots() const;
  [[nodiscard]] std::vector<std::string> loaded_plugin_paths() const;

  [[nodiscard]] CudaContext& cuda() noexcept { return cuda_; }
  [[nodiscard]] const CudaContext& cuda() const noexcept { return cuda_; }
  [[nodiscard]] WeightArena& weights() noexcept { return weights_; }
  [[nodiscard]] KvPagePool& kv_pool() noexcept { return kv_pool_; }
  [[nodiscard]] Scratchpad& scratch() noexcept { return scratch_; }
  [[nodiscard]] TensorBus& bus() noexcept { return bus_; }
  [[nodiscard]] QuantumScheduler& scheduler() noexcept { return scheduler_; }
  void set_gpu_yield_hook(bool (*fn)(void* user) noexcept, void* user,
                          void (*begin_io)(void* user) noexcept = nullptr,
                          void (*end_io)(void* user) noexcept = nullptr) noexcept {
    gpu_yield_.fn = fn;
    gpu_yield_.user = user;
    gpu_yield_.begin_io = begin_io;
    gpu_yield_.end_io = end_io;
  }

  [[nodiscard]] SparkleRuntime runtime() noexcept {
    return SparkleRuntime{&cuda_, &weights_, &kv_pool_, &scratch_, &bus_, &gpu_yield_};
  }

  [[nodiscard]] static std::string canonical_arch_alias(std::string_view arch);

 private:
  struct PluginHandle {
    std::string canonical_arch;
    std::string path;
    void* dl_handle{nullptr};  // nullptr if statically registered
    const GlitterSparkleV1* desc{nullptr};
    int ref_count{0};
    bool pin_open{false};  // Never dlclose() a CUDA plugin after kernels/cuBLASLt have executed
  };

  struct LoadedSlot {
    ModelId id{kInvalidModelId};
    std::string name;
    std::string arch;
    std::string plugin_key;
    ModelSlot* slot{nullptr};
    bool ephemeral{false};
  };

  struct DormantEntry {
    SparklePack pack;
    std::string canonical_arch;
    bool keep_warm_after_use{false};
    ModelId active_id{kInvalidModelId};
    std::uint64_t swap_in_count{0};
    double last_swap_in_ms{0.0};
  };

  PluginHandle* acquire_plugin(std::string_view arch, std::string* err_out);
  void release_plugin(const std::string& plugin_key);
  std::string resolve_library_for_arch(std::string_view arch) const;

  std::vector<std::string> search_dirs_;
  std::unordered_map<std::string, PluginHandle> plugins_;
  std::vector<LoadedSlot> loaded_;
  std::vector<DormantEntry> dormant_;
  DynamicSwapStats swap_stats_{};
  ModelId next_id_{1};

  CudaContext cuda_;
  WeightArena weights_;
  KvPagePool kv_pool_;
  Scratchpad scratch_;
  TensorBus bus_;
  QuantumScheduler scheduler_;
  GpuYieldHook gpu_yield_{};
  bool arenas_ready_{false};
};

}  // namespace glitter
