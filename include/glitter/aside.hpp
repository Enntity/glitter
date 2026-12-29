// SPDX-License-Identifier: Apache-2.0
#pragma once

#include <atomic>
#include <chrono>
#include <condition_variable>
#include <functional>
#include <mutex>
#include <string>
#include <string_view>
#include <utility>

namespace glitter {

/// A small question put to a mind that is in the middle of a reply. The reply holds the GPU lane and the
/// scratch space until its last word, so the thread that writes it answers, between two words.
class Aside {
 public:
  using Answer = std::function<bool(std::string_view question, std::string& answer, std::string* err)>;
  enum class Outcome { kUnheard, kFailed, kAnswered };

  /// Held for as long as a reply is being written.
  class Writer {
   public:
    Writer(Aside& aside, Answer answer) : aside_(aside) { aside_.writes(std::move(answer)); }
    ~Writer() { aside_.writes(nullptr); }
    Writer(const Writer&) = delete;
    Writer& operator=(const Writer&) = delete;

   private:
    Aside& aside_;
  };

  /// One question at a time. `kUnheard`: nobody is writing, or no word ended before the deadline.
  Outcome ask(std::string_view question, std::string* answer, std::string* err,
              std::chrono::steady_clock::time_point deadline) {
    std::unique_lock<std::mutex> lk(mu_);
    if (!answer_ || asking_) return Outcome::kUnheard;
    asking_ = true;
    question_ = &question;
    reply_to_ = answer;
    err_ = err;
    outcome_ = Outcome::kUnheard;
    waiting_.store(true, std::memory_order_release);
    (void)cv_.wait_until(lk, deadline, [&] { return taken_ || !question_; });
    // Once it is being answered, the strings belong to the writer until it is done.
    cv_.wait(lk, [&] { return !taken_; });
    waiting_.store(false, std::memory_order_release);
    question_ = nullptr;
    asking_ = false;
    return outcome_;
  }

  [[nodiscard]] bool waiting() const noexcept { return waiting_.load(std::memory_order_acquire); }

  /// The writer, between two words and with its own work settled.
  void answer() {
    std::unique_lock<std::mutex> lk(mu_);
    if (!question_ || !answer_ || !waiting()) return;
    waiting_.store(false, std::memory_order_release);
    taken_ = true;
    lk.unlock();
    std::string text;
    const bool ok = answer_(*question_, text, err_);
    lk.lock();
    if (ok && reply_to_) *reply_to_ = std::move(text);
    outcome_ = ok ? Outcome::kAnswered : Outcome::kFailed;
    taken_ = false;
    question_ = nullptr;
    cv_.notify_all();
  }

 private:
  void writes(Answer answer) {
    {
      std::lock_guard<std::mutex> lk(mu_);
      answer_ = std::move(answer);
      if (!answer_) question_ = nullptr;
    }
    cv_.notify_all();
  }

  std::mutex mu_;
  std::condition_variable cv_;
  Answer answer_;
  const std::string_view* question_{nullptr};
  std::string* reply_to_{nullptr};
  std::string* err_{nullptr};
  Outcome outcome_{Outcome::kUnheard};
  bool asking_{false};
  bool taken_{false};
  std::atomic<bool> waiting_{false};
};

}  // namespace glitter
