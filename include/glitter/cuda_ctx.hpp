// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 Enntity Labs
#pragma once

#include <cstddef>
#include <cstdint>
#include <string>

#if GLITTER_HAS_CUDA
#include <cuda_runtime.h>
#endif

namespace glitter {

struct DeviceInfo {
  int ordinal{0};
  std::string name{"host-cpu"};
  int sm_major{0};
  int sm_minor{0};
  int sm_count{0};
  std::size_t l2_cache_bytes{0};
  std::size_t total_mem_bytes{0};
  bool unified_addressing{false};
  bool managed_memory{false};
};

/// Single-context, single-stream CUDA runtime owned by the Glitter host process.
class CudaContext {
 public:
  CudaContext() = default;
  ~CudaContext();

  CudaContext(const CudaContext&) = delete;
  CudaContext& operator=(const CudaContext&) = delete;

  [[nodiscard]] bool init(int device_ordinal = 0, std::string* err_out = nullptr);
  void shutdown() noexcept;

  [[nodiscard]] bool ready() const noexcept { return initialized_; }
  [[nodiscard]] const DeviceInfo& info() const noexcept { return info_; }
  [[nodiscard]] std::size_t free_mem_bytes() const noexcept;
  [[nodiscard]] bool sync() const noexcept;

#if GLITTER_HAS_CUDA
  [[nodiscard]] cudaStream_t stream() const noexcept { return stream_; }
#endif

 private:
  bool initialized_{false};
  DeviceInfo info_{};
#if GLITTER_HAS_CUDA
  cudaStream_t stream_{nullptr};
#endif
};

#if !GLITTER_HAS_CUDA
inline CudaContext::~CudaContext() = default;
inline bool CudaContext::init(int /*device_ordinal*/, std::string* err_out) {
  initialized_ = false;
  if (err_out) *err_out = "built without CUDA (GLITTER_HAS_CUDA=0)";
  return false;
}
inline void CudaContext::shutdown() noexcept { initialized_ = false; }
inline std::size_t CudaContext::free_mem_bytes() const noexcept { return 0; }
inline bool CudaContext::sync() const noexcept { return true; }
#endif

#if GLITTER_HAS_CUDA
/// Lightweight CUDA Graph slot for ~2-3 us zero-overhead micro-quantum replay.
class CudaGraphSlot {
 public:
  CudaGraphSlot() = default;
  ~CudaGraphSlot();

  CudaGraphSlot(const CudaGraphSlot&) = delete;
  CudaGraphSlot& operator=(const CudaGraphSlot&) = delete;

  [[nodiscard]] bool begin_capture(cudaStream_t stream);
  [[nodiscard]] bool end_capture(cudaStream_t stream);
  [[nodiscard]] bool launch(cudaStream_t stream) const;
  void reset() noexcept;

  [[nodiscard]] bool captured() const noexcept { return exec_ != nullptr; }

 private:
  cudaGraph_t graph_{nullptr};
  cudaGraphExec_t exec_{nullptr};
};

/// CUDA event timer for microsecond-accurate kernel profiling on SM121.
class CudaTimer {
 public:
  CudaTimer();
  ~CudaTimer();

  CudaTimer(const CudaTimer&) = delete;
  CudaTimer& operator=(const CudaTimer&) = delete;

  void start(cudaStream_t stream);
  [[nodiscard]] float stop_ms(cudaStream_t stream);

 private:
  cudaEvent_t start_{nullptr};
  cudaEvent_t stop_{nullptr};
};
#endif

}  // namespace glitter
