// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 Enntity Labs
#include "glitter/scheduler.hpp"

#include <algorithm>
#include <limits>

namespace glitter {

namespace {

struct Candidate {
  std::size_t entry_idx{0};
  ModelSlot* slot{nullptr};
  QuantumWork work{};
  std::int64_t slack_us{INT64_MAX};
};

std::int64_t compute_slack(std::int64_t now_us, const QuantumWork& w) noexcept {
  if (w.deadline_us == INT64_MAX) return INT64_MAX;
  return w.deadline_us - now_us - static_cast<std::int64_t>(w.est_duration_us);
}

}  // namespace

QuantumScheduler::QuantumScheduler(SchedulerConfig cfg) : cfg_(cfg) {}

void QuantumScheduler::register_model(ModelSlot* slot) {
  if (!slot) return;
  for (const auto& e : entries_) {
    if (e.slot->id() == slot->id()) return;
  }
  entries_.push_back(Entry{slot, 0, 0, 0});
}

void QuantumScheduler::unregister_model(ModelId id) {
  entries_.erase(
      std::remove_if(entries_.begin(), entries_.end(),
                     [id](const Entry& e) { return e.slot->id() == id; }),
      entries_.end());
  if (last_model_ == id) {
    last_model_ = kInvalidModelId;
    current_burst_ = 0;
  }
  if (!entries_.empty()) {
    rr_cursor_ %= entries_.size();
  } else {
    rr_cursor_ = 0;
  }
}

DispatchDecision QuantumScheduler::select_next(std::int64_t now_us) {
  DispatchDecision out{};
  if (entries_.empty()) return out;

  std::vector<Candidate> ready;
  ready.reserve(entries_.size());

  std::uint8_t highest_prio = static_cast<std::uint8_t>(PriorityClass::Background);
  for (std::size_t i = 0; i < entries_.size(); ++i) {
    ModelSlot* slot = entries_[i].slot;
    const QuantumWork w = slot->peek_work(now_us);
    if (!w.ready) continue;
    const auto p = static_cast<std::uint8_t>(w.priority);
    if (p < highest_prio) highest_prio = p;
    ready.push_back(Candidate{i, slot, w, compute_slack(now_us, w)});
  }
  if (ready.empty()) return out;

  // Helper: find the most urgent HardRt candidate that would have its deadline endangered
  // if we ran a quantum of duration `cand_dur_us` on `cand_id`.
  auto find_endangered_rt = [&](ModelId cand_id, std::uint32_t cand_dur_us) -> const Candidate* {
    const Candidate* worst = nullptr;
    for (const auto& c : ready) {
      if (c.slot->id() == cand_id || c.work.priority != PriorityClass::HardRt) continue;
      if (c.work.deadline_us == INT64_MAX) continue;
      const std::int64_t post_slack =
          c.work.deadline_us - (now_us + static_cast<std::int64_t>(cand_dur_us)) -
          static_cast<std::int64_t>(c.work.est_duration_us);
      if (post_slack < static_cast<std::int64_t>(cfg_.rt_guard_margin_us)) {
        if (!worst || c.slack_us < worst->slack_us) {
          worst = &c;
        }
      }
    }
    return worst;
  };

  // 1. L2-warm burst continuation: keep running `last_model_` if it is in the highest ready
  //    priority class, still within its burst budget, and does not endanger any HardRt peer.
  const Candidate* chosen = nullptr;
  if (last_model_ != kInvalidModelId) {
    for (const auto& c : ready) {
      if (c.slot->id() != last_model_) continue;
      const std::uint32_t burst_cap =
          c.work.max_burst_quanta > 0 ? c.work.max_burst_quanta : cfg_.default_max_burst;
      if (static_cast<std::uint8_t>(c.work.priority) == highest_prio &&
          current_burst_ < burst_cap &&
          find_endangered_rt(c.slot->id(), c.work.est_duration_us) == nullptr) {
        chosen = &c;
      }
      break;
    }
  }

  // 2. Otherwise select within the highest ready priority tier.
  if (!chosen) {
    if (highest_prio == static_cast<std::uint8_t>(PriorityClass::HardRt) ||
        highest_prio == static_cast<std::uint8_t>(PriorityClass::Interactive)) {
      // Earliest Deadline First (tie-break on tighter slack).
      for (const auto& c : ready) {
        if (static_cast<std::uint8_t>(c.work.priority) != highest_prio) continue;
        if (!chosen || c.work.deadline_us < chosen->work.deadline_us ||
            (c.work.deadline_us == chosen->work.deadline_us && c.slack_us < chosen->slack_us)) {
          chosen = &c;
        }
      }
    } else {
      // Background tier: fair round-robin across ready models.
      const std::size_t n = entries_.size();
      for (std::size_t off = 0; off < n && !chosen; ++off) {
        const std::size_t idx = (rr_cursor_ + off) % n;
        for (const auto& c : ready) {
          if (c.entry_idx == idx && c.work.priority == PriorityClass::Background) {
            chosen = &c;
            rr_cursor_ = (idx + 1) % n;
            break;
          }
        }
      }
    }
  }

  // 3. Global Hard-RT Guard Window: never launch a long quantum (e.g. VAE decode or chunked
  //    prefill) that would push another HardRt model past its deadline + margin.
  if (chosen) {
    if (const Candidate* endangered =
            find_endangered_rt(chosen->slot->id(), chosen->work.est_duration_us)) {
      chosen = endangered;
      out.deferred_for_rt_guard = true;
      ++guard_deferrals_;
    }
  }

  if (chosen) {
    out.slot = chosen->slot;
    out.work = chosen->work;
  }
  return out;
}

bool QuantumScheduler::step(ExecContext& ctx) {
  const DispatchDecision decision = select_next(ctx.now_us);
  if (!decision.slot) return false;

  if (ctx.scratch) {
    ctx.scratch->reset();
  }

  const ModelId mid = decision.slot->id();
  if (mid == last_model_) {
    ++current_burst_;
  } else {
    last_model_ = mid;
    current_burst_ = 1;
  }

  const QuantumOutcome outcome = decision.slot->execute_quantum(ctx, decision.work);
  const std::uint32_t dur =
      outcome.actual_duration_us > 0 ? outcome.actual_duration_us : decision.work.est_duration_us;

  ++total_quanta_;
  total_gpu_us_ += dur;

  for (auto& e : entries_) {
    if (e.slot->id() == mid) {
      ++e.quanta_executed;
      e.total_gpu_us += dur;
      if (decision.work.deadline_us != INT64_MAX &&
          ctx.now_us + static_cast<std::int64_t>(dur) > decision.work.deadline_us) {
        ++e.deadline_misses;
      }
      break;
    }
  }

  return true;
}

SchedulerTelemetry QuantumScheduler::telemetry() const {
  SchedulerTelemetry t{};
  t.total_quanta = total_quanta_;
  t.total_gpu_us = total_gpu_us_;
  t.total_idle_us = idle_us_;
  t.guard_deferrals = guard_deferrals_;
  t.per_model.reserve(entries_.size());
  for (const auto& e : entries_) {
    t.per_model.push_back(ModelTelemetry{
        e.slot->id(),
        std::string(e.slot->name()),
        e.slot->kind(),
        e.quanta_executed,
        e.total_gpu_us,
        e.deadline_misses,
    });
  }
  return t;
}

}  // namespace glitter
