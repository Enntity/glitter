// SPDX-License-Identifier: Apache-2.0
#pragma once

#include <cuda_runtime.h>

#include <cstdlib>
#include <cstring>

namespace glitter::sparkqwen {

inline bool pdl_enabled() noexcept {
  static const bool enabled = []() {
    const char* env = std::getenv("GLITTER_SPARKQWEN_PDL");
    return !(env && std::strcmp(env, "0") == 0);
  }();
  return enabled;
}

template <typename KernelFn, typename... Args>
inline void launch_pdl(KernelFn fn, dim3 grid, dim3 block, std::size_t smem, cudaStream_t stream,
                       Args... args) {
#if defined(CUDART_VERSION) && (CUDART_VERSION >= 12000)
  if (pdl_enabled()) {
    cudaLaunchConfig_t cfg{};
    cfg.gridDim = grid;
    cfg.blockDim = block;
    cfg.dynamicSmemBytes = smem;
    cfg.stream = stream;

    cudaLaunchAttribute attr{};
    attr.id = cudaLaunchAttributeProgrammaticStreamSerialization;
    attr.val.programmaticStreamSerializationAllowed = 1;
    cfg.attrs = &attr;
    cfg.numAttrs = 1;

    cudaError_t err = cudaLaunchKernelEx(&cfg, fn, args...);
    if (err == cudaSuccess) return;
    // Clear sticky error and fall back to plain launch if device/stream rejects PDL.
    (void)cudaGetLastError();
  }
#endif
  fn<<<grid, block, smem, stream>>>(args...);
}

}  // namespace glitter::sparkqwen
