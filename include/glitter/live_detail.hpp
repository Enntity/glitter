#pragma once

#include "glitter/cuda_ctx.hpp"

#if GLITTER_HAS_CUDA
namespace glitter {
// Display-only reconstruction. The live engine retains the original RGB for
// motion handoff and audio always remains in the original time base.
// All calls use the host's primary stream, under its realtime GPU guard.
class LiveDetail {
 public:
  static constexpr std::size_t frame_bytes = 512 * 512 * 3;
  LiveDetail() = default;
  LiveDetail(const LiveDetail&) = delete;
  LiveDetail& operator=(const LiveDetail&) = delete;
  ~LiveDetail();
  bool prepare();  // before the first call, which would wait for it
  /// Both in `HostLocked` memory, which the GPU reads and writes as it is. Copying a block there and back takes a
  /// hundred submissions, and five times as long.
  bool run(cudaStream_t stream, const void* src, void* dst, int frames, float& kernel_ms);

 private:
  cudaEvent_t start_{}, end_{};
};
} // namespace glitter
#endif
