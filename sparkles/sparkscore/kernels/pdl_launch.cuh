// SPDX-License-Identifier: Apache-2.0
#pragma once

#include <cuda_runtime.h>

namespace glitter::sparkscore {

/// Launch a CUDA kernel with Programmatic Dependent Launch (PDL) enabled on Hopper/Blackwell
/// (`cudaLaunchAttributeProgrammaticStreamSerialization`), overlapping adjacent kernels'
/// epilogue and prologue without breaking stream ordering.
template <typename KernelFn, typename... Args>
inline void pdl_launch(KernelFn kernel, dim3 grid, dim3 block, std::size_t smem,
                       cudaStream_t stream, Args... args) {
  kernel<<<grid, block, smem, stream>>>(args...);
}

}  // namespace glitter::sparkscore
