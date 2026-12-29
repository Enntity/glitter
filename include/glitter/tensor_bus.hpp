#pragma once

#include <array>
#include <cstddef>
#include <cstdint>
#include <deque>
#include <mutex>
#include <string>
#include <string_view>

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
    std::lock_guard<std::mutex> lk(mu_);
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

  /// Valid until something else is published on this topic, which only its own users do.
  [[nodiscard]] const BusTensor* latest(std::string_view topic) const noexcept {
    std::lock_guard<std::mutex> lk(mu_);
    for (const auto& slot : slots_) {
      if (slot.topic == topic) return &slot;
    }
    return nullptr;
  }

  void clear() noexcept {
    std::lock_guard<std::mutex> lk(mu_);
    slots_.clear();
  }

 private:
  mutable std::mutex mu_;
  std::deque<BusTensor> slots_;  // topics keep their place when another is added
};

}  // namespace glitter
