// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 Enntity Labs
#pragma once

#include <cstddef>
#include <cstdint>
#include <string_view>

namespace glitter {

/// Blackwell TMA & coalesced 128-bit load alignment (256 bytes).
inline constexpr std::size_t kAlignBytes = 256;

/// NVFP4 microscaling group size on SM121 (16 elements share 1 FP8 E4M3 scale).
inline constexpr std::size_t kNvfp4BlockSize = 16;

/// Canonical SM121 data types supported by Glitter.
/// All resident models standardize onto this small set so every model shares
/// the same SM121 kernel suite, global KV pool, and transient scratchpad.
enum class DType : std::uint8_t {
  F32 = 0,         // Accumulators, RoPE frequencies, tensor scales
  BF16 = 1,        // Canonical activations, norms, embeddings, sensitive acoustic/scorer layers
  FP8_E4M3 = 2,    // Row/block-scaled weights, NVFP4 micro-scales, optional quantized KV cache
  NVFP4_E2M1 = 3,  // Packed 4-bit E2M1 weights (2 elements/byte, low nibble first; pairs with FP8_E4M3 scales)
  I32 = 4,         // Token IDs, block tables, positions
  U32 = 5,         // Codec tokens, sequence IDs, masks
};

[[nodiscard]] constexpr std::size_t align_up(std::size_t value,
                                             std::size_t alignment = kAlignBytes) noexcept {
  return (value + alignment - 1) & ~(alignment - 1);
}

[[nodiscard]] constexpr std::size_t dtype_bits(DType dt) noexcept {
  switch (dt) {
    case DType::F32:
    case DType::I32:
    case DType::U32:
      return 32;
    case DType::BF16:
      return 16;
    case DType::FP8_E4M3:
      return 8;
    case DType::NVFP4_E2M1:
      return 4;
  }
  return 0;
}

[[nodiscard]] constexpr std::size_t dtype_bytes(DType dt, std::size_t num_elems) noexcept {
  if (dt == DType::NVFP4_E2M1) {
    return (num_elems + 1) / 2;
  }
  return num_elems * (dtype_bits(dt) / 8);
}

[[nodiscard]] constexpr std::string_view dtype_name(DType dt) noexcept {
  switch (dt) {
    case DType::F32:
      return "f32";
    case DType::BF16:
      return "bf16";
    case DType::FP8_E4M3:
      return "fp8_e4m3";
    case DType::NVFP4_E2M1:
      return "nvfp4_e2m1";
    case DType::I32:
      return "i32";
    case DType::U32:
      return "u32";
  }
  return "unknown";
}

/// Host-side E2M1 magnitude lookup table (signed 4-bit NVFP4 nibble -> float).
/// Matches IEEE/OCP MXFP4 & Blackwell NVFP4 encoding:
///   bit 3 = sign, bits [2:1] = exponent, bit 0 = mantissa.
inline constexpr float kNvfp4Lut[16] = {
    0.0f,  0.5f,  1.0f,  1.5f,  2.0f,  3.0f,  4.0f,  6.0f,
    -0.0f, -0.5f, -1.0f, -1.5f, -2.0f, -3.0f, -4.0f, -6.0f,
};

}  // namespace glitter
