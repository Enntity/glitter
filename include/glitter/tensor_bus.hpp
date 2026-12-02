// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 Enntity Labs
#pragma once

#include <array>
#include <cstddef>
#include <cstdint>
#include <string>
#include <string_view>
#include <vector>

#include "glitter/dtype.hpp"

namespace glitter {

/// Non-owning view of a resident or transient tensor passed between models in-process.
struct BusTensor {
  std::string topic;  // e.g. "stt/tokens", "tts/pcm_16k", "scorer/mood", "llm/hidden"
  DType dtype{DType::BF16};
  std::uint8_t rank{0};
  std::array<std::uint64_t, 4> shape{};
  void* ptr{nullptr};
  std::size_t byte_size{0};
  std::uint64_t seq{0};
  bool on_device{false};
};

/// Zero-copy in-process tensor bus connecting co-located models on one Spark box.
/// Replaces HTTP/WebSocket/IPC serialization between STT, Scorer, LLM, TTS, and Video.
class TensorBus {
 public:
  void publish(BusTensor tensor) {
    for (auto& slot : slots_) {
      if (slot.topic == tensor.topic) {
        tensor.seq = slot.seq + 1;
        slot = std::move(tensor);
        return;
      }
    }
    tensor.seq = 1;
    slots_.push_back(std::move(tensor));
  }

  [[nodiscard]] const BusTensor* latest(std::string_view topic) const noexcept {
    for (const auto& slot : slots_) {
      if (slot.topic == topic) return &slot;
    }
    return nullptr;
  }

  void clear() noexcept { slots_.clear(); }

 private:
  std::vector<BusTensor> slots_;
};

}  // namespace glitter
