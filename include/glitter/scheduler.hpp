// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 Enntity Labs
#pragma once

#include <cstdint>
#include <string>
#include <vector>

#include "glitter/model.hpp"

namespace glitter {

struct SchedulerConfig {
  /// Extra safety cushion (us) added when checking if a non-HardRt or long quantum
  /// would push any HardRt model past its deadline.
  std::uint32_t rt_guard_margin_us{5'000};
  /// Maximum consecutive quanta from the same model for L2 weight locality before
  /// re-checking same-priority peers.
  std::uint32_t default_max_burst{4};
};

struct ModelTelemetry {
  ModelId id{kInvalidModelId};
  std::string name;
  ModelKind kind{ModelKind::Custom};
  std::uint64_t quanta_executed{0};
  std::uint64_t total_gpu_us{0};
  std::uint64_t deadline_misses{0};
};

struct SchedulerTelemetry {
  std::uint64_t total_quanta{0};
  std::uint64_t total_gpu_us{0};
  std::uint64_t total_idle_us{0};
  std::uint64_t guard_deferrals{0};  // Times a long quantum deferred to protect a HardRt deadline
  std::vector<ModelTelemetry> per_model;
};

struct DispatchDecision {
  ModelSlot* slot{nullptr};
  QuantumWork work{};
  bool deferred_for_rt_guard{false};
};

/// Single-stream L2-warm deadline micro-quantum scheduler for 1x GB10 (SM121).
///
/// Key invariants proven on GB10 hardware:
///   1. Never run spatial SM partitions concurrently — serial micro-quanta on one stream
///      avoid the 12-24% L2 thrashing penalty on unified LPDDR5X.
///   2. Hard-RT guard window: before dispatching any candidate quantum of length `D`,
///      verify that no other ready Hard-RT model has slack `< D + rt_guard_margin_us`.
///      If one does, preemptively run the threatened Hard-RT model first.
///   3. L2-warm burst coalescing: keep running the same model up to `max_burst_quanta`
///      as long as no tighter deadline is threatened, amortizing weight reads.
class QuantumScheduler {
 public:
  explicit QuantumScheduler(SchedulerConfig cfg = {});

  void register_model(ModelSlot* slot);
  void unregister_model(ModelId id);

  /// Pick the next atomic micro-quantum to dispatch at `now_us`.
  [[nodiscard]] DispatchDecision select_next(std::int64_t now_us);

  /// Select and execute one micro-quantum, resetting the shared Scratchpad automatically.
  /// Returns true if a quantum ran, false if all models were idle.
  bool step(ExecContext& ctx);

  void record_idle(std::uint64_t idle_us) noexcept { idle_us_ += idle_us; }
  [[nodiscard]] SchedulerTelemetry telemetry() const;

 private:
  struct Entry {
    ModelSlot* slot{nullptr};
    std::uint64_t quanta_executed{0};
    std::uint64_t total_gpu_us{0};
    std::uint64_t deadline_misses{0};
  };

  SchedulerConfig cfg_;
  std::vector<Entry> entries_;
  ModelId last_model_{kInvalidModelId};
  std::uint32_t current_burst_{0};
  std::size_t rr_cursor_{0};
  std::uint64_t total_quanta_{0};
  std::uint64_t total_gpu_us_{0};
  std::uint64_t idle_us_{0};
  std::uint64_t guard_deferrals_{0};
};

}  // namespace glitter
