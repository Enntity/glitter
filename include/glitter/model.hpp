// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 Enntity Labs
#pragma once

#include <cstddef>
#include <cstdint>
#include <string>
#include <string_view>
#include <vector>

#include "glitter/format.hpp"
#include "glitter/memory.hpp"
#include "glitter/tensor_bus.hpp"

namespace glitter {

class CudaContext;
struct SparklePack;
struct SparkleRuntime;

/// Scheduling priority tier for heterogeneous models sharing one GB10 stream.
enum class PriorityClass : std::uint8_t {
  HardRt = 0,       // Strict playback/frame deadlines (TTS voice frames, Video DiT/VAE)
  Interactive = 1,  // Low-latency reactive work (STT streaming chunk, turn/mood Scorer)
  Background = 2,   // Fill-the-gaps throughput work (LLM decode steps, chunked prefill)
};

/// Description of the next atomic, bounded GPU micro-quantum a model wants to run.
struct QuantumWork {
  bool ready{false};
  PriorityClass priority{PriorityClass::Background};
  std::uint32_t est_duration_us{0};     // Estimated GPU time for this single quantum
  std::int64_t deadline_us{INT64_MAX};  // Absolute scheduler clock deadline (HardRt/Interactive)
  std::uint32_t max_burst_quanta{1};    // Preferred consecutive L2-warm burst length
  std::uint32_t work_tag{0};            // Model-defined sub-op (e.g. 0=prefill, 1=decode, 2=vae)
};

/// Shared per-quantum execution environment passed to every model.
struct ExecContext {
  CudaContext* cuda{nullptr};
  Scratchpad* scratch{nullptr};
  KvPagePool* kv_pool{nullptr};
  TensorBus* bus{nullptr};
  std::int64_t now_us{0};
};

/// Result reported after one atomic quantum completes.
struct QuantumOutcome {
  std::uint32_t actual_duration_us{0};
  std::uint32_t units_produced{0};  // Tokens, audio frames, video frames, etc.
  bool ok{true};
};

/// Model-agnostic interface implemented by every resident model in Glitter.
class ModelSlot {
 public:
  virtual ~ModelSlot() = default;

  [[nodiscard]] virtual ModelId id() const noexcept = 0;
  [[nodiscard]] virtual std::string_view name() const noexcept = 0;
  [[nodiscard]] virtual ModelKind kind() const noexcept = 0;

  /// Inspect whether this model currently has a runnable micro-quantum and its deadline.
  [[nodiscard]] virtual QuantumWork peek_work(std::int64_t now_us) const noexcept = 0;

  /// Execute one bounded micro-quantum on the shared primary GPU stream.
  [[nodiscard]] virtual QuantumOutcome execute_quantum(ExecContext& ctx,
                                                       const QuantumWork& work) = 0;

  /// Optional Sparkle lifecycle + model-agnostic control plane (keeps Glitter core decoupled).
  [[nodiscard]] virtual bool load_pack(const SparklePack& /*pack*/, SparkleRuntime& /*rt*/,
                                       std::string* err_out) {
    if (err_out) *err_out = "load_pack not implemented for this ModelSlot";
    return false;
  }

  virtual void unload(SparkleRuntime& /*rt*/) noexcept {}

  [[nodiscard]] virtual bool command(std::string_view /*cmd*/, std::string_view /*json_args*/,
                                     std::string* /*json_out*/, std::vector<std::byte>* /*bin_out*/,
                                     std::string* err_out) {
    if (err_out) *err_out = "command not supported by this ModelSlot";
    return false;
  }

  [[nodiscard]] virtual std::size_t resident_weight_bytes() const noexcept { return 0; }
};

}  // namespace glitter
