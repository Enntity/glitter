#pragma once

#include <atomic>
#include <chrono>
#include <condition_variable>
#include <cstdint>
#include <mutex>

namespace glitter {

/// Priority GPU lock separating two distinct invariants:
/// 1. `gpu_busy_` protects physical GPU / single CUDA stream execution.
/// 2. `non_rt_owner_active_` guarantees strict single-owner exclusivity across
///    yieldable non-RT workloads (foreground LLM, background LLM, embeddings,
///    scorer-BG, image/video gen) EVEN WHILE the current owner yields `gpu_busy_`
///    to let Hard-RT Drama 3 / FlashHead / Parakeet / idle-SparkScore run!
///
/// Without `non_rt_owner_active_`, yielding `gpu_busy_` for Hard-RT allowed a
/// second LLM/embedding thread (e.g., foreground voice arriving while background
/// synthesis was mid-decode, or two overlapping background synthesis jobs) to
/// enter InklingEngine concurrently, corrupting active_bank_, scratch buffers,
/// and KV state across turns.
class PriorityGpuLock {
 public:
  void lock_rt() {
    rt_waiters_atomic_.fetch_add(1, std::memory_order_acq_rel);
    std::unique_lock<std::mutex> lk(mu_);
    ++rt_waiters_;
    cv_.wait(lk, [&] { return !gpu_busy_; });
    --rt_waiters_;
    rt_waiters_atomic_.fetch_sub(1, std::memory_order_acq_rel);
    gpu_busy_ = true;
  }

  void unlock_rt() {
    {
      std::lock_guard<std::mutex> lk(mu_);
      gpu_busy_ = false;
    }
    cv_.notify_all();
  }

  /// Acquire GPU lock for an idle video chunk without preempting Inkling/SparkScore while the
  /// gateway still holds plenty of buffered idle frames (`max_bg_wait_ms > 0`). If non-RT work
  /// is still running after `max_bg_wait_ms` OR urgent speech/gesture work arrives, escalate
  /// immediately to Hard-RT (`lock_rt`) so video never underruns and speech onset never stalls.
  void lock_idle_or_escalate(int max_bg_wait_ms, const std::atomic<bool>& urgent_flag) {
    if (max_bg_wait_ms <= 0 || urgent_flag.load(std::memory_order_acquire)) {
      lock_rt();
      return;
    }
    {
      std::unique_lock<std::mutex> lk(mu_);
      const auto deadline =
          std::chrono::steady_clock::now() + std::chrono::milliseconds(max_bg_wait_ms);
      const bool ready = cv_.wait_until(lk, deadline, [&] {
        return (!gpu_busy_ && !non_rt_owner_active_ && rt_waiters_ == 0) ||
               urgent_flag.load(std::memory_order_acquire);
      });
      if (ready && !gpu_busy_ && !non_rt_owner_active_ && rt_waiters_ == 0) {
        gpu_busy_ = true;
        return;
      }
    }
    // Either non-RT work exceeded our idle cushion budget or urgent speech/gesture arrived -> Hard-RT!
    lock_rt();
  }

  /// While speech is active and Gateway holds surplus buffered frames (`fg_slice_ms > 0`),
  /// let an active or waiting foreground LLM turn run uninterrupted for up to `fg_slice_ms`
  /// (so Inkling decodes a burst of tokens at full speed instead of starving behind back-to-back
  /// speech chunks), waking early the instant foreground LLM finishes OR `epoch` advances
  /// (barge-in / new speak) OR another Hard-RT op arrives.
  void lock_rt_after_fg_slice(int fg_slice_ms, const std::atomic<std::uint64_t>& epoch,
                              std::uint64_t expected_epoch) {
    if (fg_slice_ms > 0 && has_fg_llm_active_or_waiting() &&
        epoch.load(std::memory_order_acquire) == expected_epoch) {
      std::unique_lock<std::mutex> lk(mu_);
      const auto deadline =
          std::chrono::steady_clock::now() + std::chrono::milliseconds(fg_slice_ms);
      const bool ready = cv_.wait_until(lk, deadline, [&] {
        return (!gpu_busy_ && !has_fg_llm_active_or_waiting() && rt_waiters_ == 0) ||
               rt_waiters_ > 0 ||
               epoch.load(std::memory_order_acquire) != expected_epoch;
      });
      if (ready && !gpu_busy_ && !has_fg_llm_active_or_waiting() && rt_waiters_ == 0) {
        gpu_busy_ = true;
        return;
      }
    }
    lock_rt();
  }

  /// Release an already-held Hard-RT lock briefly between long LTX-2.5 DiT slices so an active
  /// or waiting foreground Bank-0 LLM turn can decode a burst at full speed instead of starving
  /// behind multi-second video chunks. Wakes early if FG LLM finishes, `epoch` advances
  /// (barge-in/new speak), or another Hard-RT op arrives, then cleanly re-acquires `lock_rt()`.
  void yield_rt_to_fg_llm(int max_ms, const std::atomic<std::uint64_t>& epoch,
                          std::uint64_t expected_epoch) {
    if (max_ms <= 0 || !has_fg_llm_active_or_waiting()) return;
    unlock_rt();
    {
      std::unique_lock<std::mutex> lk(mu_);
      const auto deadline =
          std::chrono::steady_clock::now() + std::chrono::milliseconds(max_ms);
      (void)cv_.wait_until(lk, deadline, [&] {
        return (!gpu_busy_ && !has_fg_llm_active_or_waiting() && rt_waiters_ == 0) ||
               rt_waiters_ > 0 ||
               epoch.load(std::memory_order_acquire) != expected_epoch;
      });
    }
    lock_rt();
  }

  /// Briefly yield an already-held Hard-RT lock so a waiting `/v1/live/speak` or barge-in
  /// (`rt_waiters_ > 0`) can enter immediately without waiting for the rest of an idle chunk.
  void yield_rt_briefly() {
    unlock_rt();
    {
      std::unique_lock<std::mutex> lk(mu_);
      const auto deadline = std::chrono::steady_clock::now() + std::chrono::milliseconds(4);
      (void)cv_.wait_until(lk, deadline, [&] { return !gpu_busy_ && rt_waiters_ == 0; });
    }
    lock_rt();
  }

  void wake_waiters() { cv_.notify_all(); }

  /// Acquire exclusive GPU + non-RT ownership for foreground interactive LLM / warm / embed.
  /// Signals background preemption immediately (`fg_llm_waiters_atomic_`), waits until both
  /// the physical GPU AND any suspended non-RT owner have completely unwound, and holds
  /// `fg_llm_active_atomic_` + `non_rt_owner_active_` until `unlock_fg_llm()`.
  void lock_fg_llm() {
    fg_llm_waiters_atomic_.fetch_add(1, std::memory_order_acq_rel);
    std::unique_lock<std::mutex> lk(mu_);
    ++fg_llm_waiters_;
    cv_.notify_all();
    cv_.wait(lk, [&] { return !gpu_busy_ && !non_rt_owner_active_ && rt_waiters_ == 0; });
    --fg_llm_waiters_;
    fg_llm_waiters_atomic_.fetch_sub(1, std::memory_order_acq_rel);
    fg_llm_active_atomic_.fetch_add(1, std::memory_order_acq_rel);
    gpu_busy_ = true;
    non_rt_owner_active_ = true;
    t_holding_non_rt_ = true;
  }

  void unlock_fg_llm() {
    t_holding_non_rt_ = false;
    fg_llm_active_atomic_.fetch_sub(1, std::memory_order_acq_rel);
    {
      std::lock_guard<std::mutex> lk(mu_);
      gpu_busy_ = false;
      non_rt_owner_active_ = false;
    }
    cv_.notify_all();
  }

  /// Acquire exclusive GPU + non-RT ownership for structural operations (sparkle load/unload).
  /// Interrupts cancellable background LLM cleanly and waits for both LLM and BG media owners
  /// to finish without deadlocking yielded background media.
  void lock_exclusive() {
    interrupt_bg_llm();
    std::unique_lock<std::mutex> lk(mu_);
    cv_.wait(lk, [&] {
      return !gpu_busy_ && !non_rt_owner_active_ && !bg_media_active_ && rt_waiters_ == 0 &&
             fg_llm_waiters_ == 0;
    });
    gpu_busy_ = true;
    non_rt_owner_active_ = true;
    bg_media_active_ = true;
    t_holding_non_rt_ = false;
    t_holding_bg_media_ = false;
  }

  void unlock_exclusive() {
    {
      std::lock_guard<std::mutex> lk(mu_);
      gpu_busy_ = false;
      non_rt_owner_active_ = false;
      bg_media_active_ = false;
    }
    cv_.notify_all();
  }

  void lock_bg() {
    std::unique_lock<std::mutex> lk(mu_);
    cv_.wait(lk, [&] {
      return !gpu_busy_ && !non_rt_owner_active_ && !bg_media_active_ && bg_media_waiters_ == 0 &&
             rt_waiters_ == 0 && fg_llm_waiters_ == 0;
    });
    gpu_busy_ = true;
    non_rt_owner_active_ = true;
    t_holding_non_rt_ = true;
  }

  /// Acquire serialized ownership for background media (Qwen-Image, LTX-2.5, Gemma-4 prompt
  /// encoder) WITHOUT setting `non_rt_owner_active_`, so foreground Bank-0 LLM AND Hard-RT
  /// Drama 3 / FlashHead can BOTH preempt media workloads between layers (~15-35 ms) AND run
  /// concurrently during multi-second NVMe weight reads!
  void lock_bg_media() {
    bg_media_waiters_atomic_.fetch_add(1, std::memory_order_acq_rel);
    bg_interrupt_epoch_.fetch_add(1, std::memory_order_acq_rel);
    std::unique_lock<std::mutex> lk(mu_);
    ++bg_media_waiters_;
    cv_.notify_all();
    cv_.wait(lk, [&] {
      return !gpu_busy_ && !non_rt_owner_active_ && !bg_media_active_ && rt_waiters_ == 0 &&
             fg_llm_waiters_ == 0 && fg_llm_active_atomic_.load(std::memory_order_acquire) == 0;
    });
    --bg_media_waiters_;
    bg_media_waiters_atomic_.fetch_sub(1, std::memory_order_acq_rel);
    bg_media_active_atomic_.fetch_add(1, std::memory_order_acq_rel);
    gpu_busy_ = true;
    bg_media_active_ = true;
    t_holding_bg_media_ = true;
  }

  void unlock_bg_media() {
    t_holding_bg_media_ = false;
    bg_media_active_atomic_.fetch_sub(1, std::memory_order_acq_rel);
    {
      std::lock_guard<std::mutex> lk(mu_);
      gpu_busy_ = false;
      bg_media_active_ = false;
    }
    cv_.notify_all();
  }

  /// Temporarily release physical GPU access (`gpu_busy_`) during pure NVMe weight streaming or
  /// TRT deserialization while retaining `bg_media_active_` exclusivity against other media jobs.
  template <typename SyncFn>
  bool suspend_bg_media_for_io(SyncFn&& sync_gpu) noexcept {
    if (!t_holding_bg_media_ || t_io_suspended_) return false;
    sync_gpu();
    {
      std::lock_guard<std::mutex> lk(mu_);
      gpu_busy_ = false;
    }
    t_io_suspended_ = true;
    cv_.notify_all();
    return true;
  }

  void resume_bg_media_after_io() noexcept {
    if (!t_holding_bg_media_ || !t_io_suspended_) return;
    std::unique_lock<std::mutex> lk(mu_);
    cv_.wait(lk, [&] {
      return !gpu_busy_ && !non_rt_owner_active_ && rt_waiters_ == 0 && fg_llm_waiters_ == 0 &&
             fg_llm_active_atomic_.load(std::memory_order_acquire) == 0;
    });
    gpu_busy_ = true;
    t_io_suspended_ = false;
  }

  /// Non-blocking acquire for opportunistic SparkScore judgements (e.g., background vision
  /// perception): succeeds ONLY when the GPU is completely idle with zero active or queued
  /// RT/FG/BG work, returning false in <1 us otherwise so critical paths never see any stall.
  bool try_lock_bg_immediate() {
    std::lock_guard<std::mutex> lk(mu_);
    if (gpu_busy_ || non_rt_owner_active_ || bg_media_active_ || bg_media_waiters_ > 0 ||
        rt_waiters_ > 0 || fg_llm_waiters_ > 0) {
      return false;
    }
    gpu_busy_ = true;
    non_rt_owner_active_ = true;
    t_holding_non_rt_ = true;
    return true;
  }

  /// Acquire GPU + non-RT ownership for background work, aborting early if preempted by
  /// foreground LLM, explicit interrupt, or client disconnect.
  template <typename IsDisconnectedFn>
  bool try_lock_bg_cancellable(std::uint64_t my_epoch, IsDisconnectedFn&& is_disconnected) {
    std::unique_lock<std::mutex> lk(mu_);
    while (gpu_busy_ || non_rt_owner_active_ || bg_media_active_ || bg_media_waiters_ > 0 ||
           rt_waiters_ > 0 || fg_llm_waiters_ > 0) {
      if (is_bg_preempted(my_epoch) || is_disconnected()) return false;
      cv_.wait_for(lk, std::chrono::milliseconds(15));
    }
    if (is_bg_preempted(my_epoch) || is_disconnected()) return false;
    gpu_busy_ = true;
    non_rt_owner_active_ = true;
    t_holding_non_rt_ = true;
    return true;
  }

  void unlock_bg() {
    t_holding_non_rt_ = false;
    {
      std::lock_guard<std::mutex> lk(mu_);
      gpu_busy_ = false;
      non_rt_owner_active_ = false;
    }
    cv_.notify_all();
  }

  std::uint64_t bg_epoch() const noexcept {
    return bg_interrupt_epoch_.load(std::memory_order_acquire);
  }

  bool has_fg_llm_waiter() const noexcept {
    return fg_llm_waiters_atomic_.load(std::memory_order_acquire) > 0;
  }

  bool has_fg_llm_active_or_waiting() const noexcept {
    return fg_llm_waiters_atomic_.load(std::memory_order_acquire) > 0 ||
           fg_llm_active_atomic_.load(std::memory_order_acquire) > 0;
  }

  bool is_bg_preempted(std::uint64_t my_epoch) const noexcept {
    return fg_llm_waiters_atomic_.load(std::memory_order_acquire) > 0 ||
           fg_llm_active_atomic_.load(std::memory_order_acquire) > 0 ||
           bg_media_waiters_atomic_.load(std::memory_order_acquire) > 0 ||
           bg_media_active_atomic_.load(std::memory_order_acquire) > 0 ||
           bg_interrupt_epoch_.load(std::memory_order_acquire) != my_epoch;
  }

  void interrupt_bg_llm() noexcept {
    bg_interrupt_epoch_.fetch_add(1, std::memory_order_acq_rel);
    cv_.notify_all();
  }

  /// Cooperatively yield physical GPU access (`gpu_busy_`):
  /// - For `non_rt` owners (Inkling/embed/scorer): yields ONLY to Hard-RT while keeping
  ///   `non_rt_owner_active_ = true` so no other Inkling thread corrupts KV state.
  /// - For `bg_media` owners (Qwen-Image/LTX-2.5/Gemma-4): yields to BOTH Hard-RT AND Foreground
  ///   Bank-0 LLM so live voice + LLM never stall during image/video/prompt synthesis!
  template <typename SyncFn>
  bool yield_bg_if_rt_waiting(SyncFn&& sync_gpu) noexcept {
    if (t_holding_bg_media_ && !t_io_suspended_) {
      if (rt_waiters_atomic_.load(std::memory_order_acquire) == 0 &&
          fg_llm_waiters_atomic_.load(std::memory_order_acquire) == 0 &&
          fg_llm_active_atomic_.load(std::memory_order_acquire) == 0) {
        return false;
      }
      sync_gpu();
      {
        std::unique_lock<std::mutex> lk(mu_);
        gpu_busy_ = false;
        cv_.notify_all();
        cv_.wait(lk, [&] {
          return !gpu_busy_ && !non_rt_owner_active_ && rt_waiters_ == 0 && fg_llm_waiters_ == 0 &&
                 fg_llm_active_atomic_.load(std::memory_order_acquire) == 0;
        });
        gpu_busy_ = true;
      }
      return true;
    }
    if (!t_holding_non_rt_) return false;
    if (rt_waiters_atomic_.load(std::memory_order_acquire) == 0) return false;
    sync_gpu();
    {
      std::unique_lock<std::mutex> lk(mu_);
      gpu_busy_ = false;
      cv_.notify_all();
      cv_.wait(lk, [&] { return !gpu_busy_ && rt_waiters_ == 0; });
      gpu_busy_ = true;
    }
    return true;
  }

 private:
  static inline thread_local bool t_holding_non_rt_{false};
  static inline thread_local bool t_holding_bg_media_{false};
  static inline thread_local bool t_io_suspended_{false};
  std::mutex mu_;
  std::condition_variable cv_;
  bool gpu_busy_{false};
  bool non_rt_owner_active_{false};
  bool bg_media_active_{false};
  int rt_waiters_{0};
  int fg_llm_waiters_{0};
  int bg_media_waiters_{0};
  std::atomic<int> rt_waiters_atomic_{0};
  std::atomic<int> fg_llm_waiters_atomic_{0};
  std::atomic<int> fg_llm_active_atomic_{0};
  std::atomic<int> bg_media_waiters_atomic_{0};
  std::atomic<int> bg_media_active_atomic_{0};
  std::atomic<std::uint64_t> bg_interrupt_epoch_{0};
};

struct RtGpuGuard {
  PriorityGpuLock& lock;
  explicit RtGpuGuard(PriorityGpuLock& l) : lock(l) { lock.lock_rt(); }
  ~RtGpuGuard() { lock.unlock_rt(); }
  void yield_to_fg_llm(int max_ms, const std::atomic<std::uint64_t>& epoch,
                       std::uint64_t expected_epoch) {
    lock.yield_rt_to_fg_llm(max_ms, epoch, expected_epoch);
  }
  void yield_briefly() { lock.yield_rt_briefly(); }
  RtGpuGuard(const RtGpuGuard&) = delete;
  RtGpuGuard& operator=(const RtGpuGuard&) = delete;
};

struct FgLlmGpuGuard {
  PriorityGpuLock& lock;
  explicit FgLlmGpuGuard(PriorityGpuLock& l) : lock(l) { lock.lock_fg_llm(); }
  ~FgLlmGpuGuard() { lock.unlock_fg_llm(); }
  FgLlmGpuGuard(const FgLlmGpuGuard&) = delete;
  FgLlmGpuGuard& operator=(const FgLlmGpuGuard&) = delete;
};

struct ExclusiveGpuGuard {
  PriorityGpuLock& lock;
  explicit ExclusiveGpuGuard(PriorityGpuLock& l) : lock(l) { lock.lock_exclusive(); }
  ~ExclusiveGpuGuard() { lock.unlock_exclusive(); }
  ExclusiveGpuGuard(const ExclusiveGpuGuard&) = delete;
  ExclusiveGpuGuard& operator=(const ExclusiveGpuGuard&) = delete;
};

struct IdleEscalatingGpuGuard {
  PriorityGpuLock& lock;
  IdleEscalatingGpuGuard(PriorityGpuLock& l, int max_bg_wait_ms,
                         const std::atomic<bool>& urgent_flag)
      : lock(l) {
    lock.lock_idle_or_escalate(max_bg_wait_ms, urgent_flag);
  }
  ~IdleEscalatingGpuGuard() { lock.unlock_rt(); }
  IdleEscalatingGpuGuard(const IdleEscalatingGpuGuard&) = delete;
  IdleEscalatingGpuGuard& operator=(const IdleEscalatingGpuGuard&) = delete;
};

struct LiveChunkGpuGuard {
  PriorityGpuLock& lock;
  LiveChunkGpuGuard(PriorityGpuLock& l, int max_bg_wait_ms, const std::atomic<bool>& urgent_flag,
                    int speech_fg_slice_ms, const std::atomic<std::uint64_t>& epoch,
                    std::uint64_t expected_epoch)
      : lock(l) {
    if (speech_fg_slice_ms > 0) {
      lock.lock_rt_after_fg_slice(speech_fg_slice_ms, epoch, expected_epoch);
    } else {
      lock.lock_idle_or_escalate(max_bg_wait_ms, urgent_flag);
    }
  }
  ~LiveChunkGpuGuard() { lock.unlock_rt(); }
  void yield_to_fg_llm(int max_ms, const std::atomic<std::uint64_t>& epoch,
                       std::uint64_t expected_epoch) {
    lock.yield_rt_to_fg_llm(max_ms, epoch, expected_epoch);
  }
  void yield_briefly() { lock.yield_rt_briefly(); }
  LiveChunkGpuGuard(const LiveChunkGpuGuard&) = delete;
  LiveChunkGpuGuard& operator=(const LiveChunkGpuGuard&) = delete;
};

struct BgGpuGuard {
  PriorityGpuLock& lock;
  explicit BgGpuGuard(PriorityGpuLock& l) : lock(l) { lock.lock_bg(); }
  ~BgGpuGuard() { lock.unlock_bg(); }
  BgGpuGuard(const BgGpuGuard&) = delete;
  BgGpuGuard& operator=(const BgGpuGuard&) = delete;
};

struct BgMediaGpuGuard {
  PriorityGpuLock& lock;
  explicit BgMediaGpuGuard(PriorityGpuLock& l) : lock(l) { lock.lock_bg_media(); }
  ~BgMediaGpuGuard() { lock.unlock_bg_media(); }
  BgMediaGpuGuard(const BgMediaGpuGuard&) = delete;
  BgMediaGpuGuard& operator=(const BgMediaGpuGuard&) = delete;
};

}  // namespace glitter
