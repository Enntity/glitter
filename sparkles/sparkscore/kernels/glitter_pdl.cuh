// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 Enntity Labs
#pragma once

// Hopper / Blackwell Programmatic Dependent Launch (PDL) synchronization barrier.
// Ensures preceding stream kernel writes are visible before the dependent grid
// reads global memory (no-op on architectures < SM90 or non-PDL launches).
__device__ __forceinline__ void glitter_pdl_enter() {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
  asm volatile("griddepcontrol.wait;" ::: "memory");
#endif
}

// Wait for predecessor completion before allowing dependent grids to schedule.
__device__ __forceinline__ void glitter_pdl_enter_serial() {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
  asm volatile("griddepcontrol.wait;" ::: "memory");
  asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
#endif
}
