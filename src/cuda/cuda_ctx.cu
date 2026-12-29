#include "glitter/cuda_ctx.hpp"
#include "glitter/memory.hpp"

#include <algorithm>
#include <cstdio>
#include <cstring>
#include <cuda_runtime.h>

namespace glitter {

namespace detail {

std::byte* cuda_alloc_slab(std::size_t bytes, MemKind kind) {
  void* ptr = nullptr;
  if (kind == MemKind::Device) {
    if (cudaMalloc(&ptr, bytes) != cudaSuccess) return nullptr;
    return static_cast<std::byte*>(ptr);
  }
  if (kind == MemKind::Unified) {
    if (cudaMallocManaged(&ptr, bytes, cudaMemAttachGlobal) != cudaSuccess) return nullptr;
    int dev = 0;
    if (cudaGetDevice(&dev) == cudaSuccess) {
#if CUDART_VERSION >= 13000
      cudaMemLocation loc{};
      loc.type = cudaMemLocationTypeDevice;
      loc.id = dev;
      cudaMemAdvise(ptr, bytes, cudaMemAdviseSetPreferredLocation, loc);
#else
      cudaMemAdvise(ptr, bytes, cudaMemAdviseSetPreferredLocation, dev);
#endif
    }
    return static_cast<std::byte*>(ptr);
  }
  if (kind == MemKind::HostLocked) {
    if (cudaMallocHost(&ptr, bytes) != cudaSuccess) return nullptr;
    return static_cast<std::byte*>(ptr);
  }
  return nullptr;
}

void cuda_free_slab(std::byte* ptr, MemKind kind) noexcept {
  if (ptr) {
    kind == MemKind::HostLocked ? cudaFreeHost(ptr) : cudaFree(ptr);
  }
}

}  // namespace detail

CudaContext::~CudaContext() { shutdown(); }

bool CudaContext::init(int device_ordinal, std::string* err_out) {
  shutdown();

  int count = 0;
  cudaError_t err = cudaGetDeviceCount(&count);
  if (err != cudaSuccess || count <= 0 || device_ordinal < 0 || device_ordinal >= count) {
    if (err_out) *err_out = "no matching CUDA device found";
    return false;
  }

  err = cudaSetDevice(device_ordinal);
  if (err != cudaSuccess) {
    if (err_out) *err_out = cudaGetErrorString(err);
    return false;
  }

  cudaDeviceProp prop{};
  err = cudaGetDeviceProperties(&prop, device_ordinal);
  if (err != cudaSuccess) {
    if (err_out) *err_out = cudaGetErrorString(err);
    return false;
  }

  err = cudaStreamCreateWithFlags(&stream_, cudaStreamNonBlocking);
  if (err != cudaSuccess) {
    if (err_out) *err_out = cudaGetErrorString(err);
    return false;
  }

  info_.ordinal = device_ordinal;
  info_.name = prop.name;
  info_.sm_major = prop.major;
  info_.sm_minor = prop.minor;
  info_.sm_count = prop.multiProcessorCount;
  info_.l2_cache_bytes = static_cast<std::size_t>(prop.l2CacheSize);
  info_.total_mem_bytes = prop.totalGlobalMem;
  info_.unified_addressing = prop.unifiedAddressing != 0;
  info_.managed_memory = prop.managedMemory != 0;

  initialized_ = true;
  return true;
}

void CudaContext::shutdown() noexcept {
  if (stream_) {
    cudaStreamSynchronize(stream_);
    cudaStreamDestroy(stream_);
    stream_ = nullptr;
  }
  initialized_ = false;
}

std::size_t CudaContext::free_mem_bytes() const noexcept {
  if (!initialized_) return 0;
  std::size_t free_b = 0, total_b = 0;
  if (cudaMemGetInfo(&free_b, &total_b) != cudaSuccess) return 0;
#ifdef __linux__
  // On GB10 / Tegra unified memory, cudaMemGetInfo excludes reclaimable Linux page cache.
  int integrated = 0;
  if (cudaDeviceGetAttribute(&integrated, cudaDevAttrIntegrated, info_.ordinal) == cudaSuccess &&
      integrated != 0) {
    if (FILE* fp = std::fopen("/proc/meminfo", "r")) {
      char line[256];
      std::size_t avail_kb = 0;
      while (std::fgets(line, sizeof(line), fp)) {
        if (std::strncmp(line, "MemAvailable:", 13) == 0) {
          std::sscanf(line + 13, "%zu", &avail_kb);
          break;
        }
      }
      std::fclose(fp);
      if (avail_kb > 0) {
        const std::size_t avail_b = avail_kb * 1024ull;
        free_b = std::min(total_b, std::max(free_b, avail_b));
      }
    }
  }
#endif
  return free_b;
}

bool CudaContext::sync() const noexcept {
  if (!initialized_) return true;
  return cudaStreamSynchronize(stream_) == cudaSuccess;
}

CudaGraphSlot::~CudaGraphSlot() { reset(); }

bool CudaGraphSlot::begin_capture(cudaStream_t stream) {
  reset();
  return cudaStreamBeginCapture(stream, cudaStreamCaptureModeRelaxed) == cudaSuccess;
}

bool CudaGraphSlot::end_capture(cudaStream_t stream) {
  if (cudaStreamEndCapture(stream, &graph_) != cudaSuccess || !graph_) {
    reset();
    return false;
  }
  if (cudaGraphInstantiate(&exec_, graph_, 0) != cudaSuccess || !exec_) {
    reset();
    return false;
  }
  return true;
}

bool CudaGraphSlot::launch(cudaStream_t stream) const {
  if (!exec_) return false;
  return cudaGraphLaunch(exec_, stream) == cudaSuccess;
}

void CudaGraphSlot::reset() noexcept {
  if (exec_) {
    cudaGraphExecDestroy(exec_);
    exec_ = nullptr;
  }
  if (graph_) {
    cudaGraphDestroy(graph_);
    graph_ = nullptr;
  }
}

CudaTimer::CudaTimer() {
  cudaEventCreate(&start_);
  cudaEventCreate(&stop_);
}

CudaTimer::~CudaTimer() {
  if (start_) cudaEventDestroy(start_);
  if (stop_) cudaEventDestroy(stop_);
}

void CudaTimer::start(cudaStream_t stream) { cudaEventRecord(start_, stream); }

float CudaTimer::stop_ms(cudaStream_t stream) {
  cudaEventRecord(stop_, stream);
  cudaEventSynchronize(stop_);
  float ms = 0.0f;
  cudaEventElapsedTime(&ms, start_, stop_);
  return ms;
}

}  // namespace glitter
