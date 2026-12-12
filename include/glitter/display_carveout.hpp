#pragma once

#include <cstddef>
#include <cstdint>
#include <functional>
#include <mutex>
#include <string>
#include <vector>

namespace glitter {

/// GB10 2 GiB display scanout carveout (`DISPLAY_FRM`) reclaim & CUDA VMM sub-allocator.
///
/// On headless DGX Spark (GB10, PCI 10de:2e12) with NVIDIA open kernel modules >= 580.76.05,
/// firmware reserves ~2046 MiB for `DISPLAY_FRM` outside Linux RAM. This allocator requests the
/// largest free 2 MiB-aligned GPU-cacheable range from the driver's scanout heap (unprivileged
/// RM ioctl), imports it via CUDA VMM (`cuMemImportFromShareableHandle` / `cuMemMap`), and
/// hands out 256B-aligned device slabs — reclaiming ~2 GiB of real system memory at full L2 speed.
class DisplayCarveout {
 public:
  static constexpr const char* kFdEnv = "GLITTER_DISPLAY_CARVEOUT_FD";
  static constexpr const char* kSizeEnv = "GLITTER_DISPLAY_CARVEOUT_SIZE";
  static constexpr const char* kEnableEnv = "GLITTER_DISPLAY_CARVEOUT";
  static constexpr const char* kDefaultLockPath = "/run/lock/glitter/display-carveout.lock";
  static constexpr const char* kFallbackLockPath = "/tmp/glitter-display-carveout.lock";

  struct Stats {
    bool active{false};
    std::size_t capacity_bytes{0};
    std::size_t used_bytes{0};
    std::size_t free_bytes{0};
    std::size_t region_bytes{0};
    std::uint64_t base_va{0};
    std::string driver_version;
    std::string status_message;
  };

  static DisplayCarveout& instance() noexcept;

  /// Launcher mode (`glitter display-carveout [--lock=PATH] -- <cmd...>`):
  /// acquires flock, exports `DISPLAY_FRM` fd into env, drops CAP_SYS_ADMIN, and execs `argv`.
  /// Returns exit code on exec failure; never returns on success.
  static int export_and_exec(const std::string& lock_path,
                             const std::vector<std::string>& command_argv,
                             std::string* err_out = nullptr);

  /// Pure helper (unit-testable): verify `/dev/nvidia0` PCI ID is GB10 (`10de:2e12`).
  [[nodiscard]] static bool check_gb10_device_minor0(const std::string& proc_gpus_dir,
                                                     const std::string& pci_devices_dir,
                                                     std::string* err_out = nullptr);

  /// Pure helper (unit-testable): find largest 2 MiB-aligned fit in `[region/2, region]` while
  /// proving `(top + 2 MiB)` fails (proves scanout heap, not plain system RAM).
  [[nodiscard]] static bool largest_fit_2mib(
      std::uint64_t region_bytes,
      const std::function<bool(std::uint64_t, bool& fit_out, std::string* err_out)>& try_alloc,
      std::uint64_t& size_out, std::string* err_out = nullptr);

  /// Initialize/map carveout if either:
  ///   - inherited via `GLITTER_DISPLAY_CARVEOUT_FD` / `GLITTER_DISPLAY_CARVEOUT_SIZE`, or
  ///   - `allow_in_process_acquire` is true (or `GLITTER_DISPLAY_CARVEOUT=1`) on a headless GB10.
  /// Safe to call multiple times; never fails host startup (returns false cleanly if unavailable).
  bool init(bool allow_in_process_acquire = false,
            const std::string& lock_path = {},
            std::string* msg_out = nullptr);

  /// Allocate a 256B-aligned device pointer from the mapped carveout, or nullptr if full/inactive.
  [[nodiscard]] std::byte* alloc(std::size_t bytes, std::size_t alignment = 256) noexcept;

  /// Free a pointer previously returned by `alloc()`. Returns true if `ptr` belonged to carveout.
  bool free(std::byte* ptr) noexcept;

  /// True if `ptr` lies within the mapped carveout VA range.
  [[nodiscard]] bool owns(const std::byte* ptr) const noexcept;

  /// Unmap and release lock (safe at process shutdown).
  void shutdown() noexcept;

  [[nodiscard]] bool active() const noexcept;
  [[nodiscard]] std::size_t capacity_bytes() const noexcept;
  [[nodiscard]] std::size_t free_bytes() const noexcept;
  [[nodiscard]] std::size_t largest_free_block() const noexcept;
  [[nodiscard]] Stats stats() const;

 private:
  DisplayCarveout() = default;
  ~DisplayCarveout();

  struct Region {
    std::size_t offset{0};
    std::size_t size{0};
    bool free{true};
  };

  mutable std::mutex mu_;
  bool initialized_attempted_{false};
  bool active_{false};
#if defined(__linux__) && GLITTER_HAS_CUDA
  int lock_fd_{-1};
#endif
  std::uint64_t base_va_{0};
  std::size_t capacity_{0};
  std::size_t used_{0};
  std::size_t region_bytes_{0};
  std::string driver_version_;
  std::string status_message_{"disabled"};
  std::vector<Region> regions_;
};

}  // namespace glitter
