// SPDX-License-Identifier: Apache-2.0
#pragma once

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <unordered_map>
#include <vector>

namespace glitter::sparkqwen {

/// Zero-GPU-cost longest-suffix copy drafter over prompt + generated tokens.
///
/// Maintains a rolling hash-chained 4-gram table (`kSeedN = 4`) over the active
/// token stream. At each speculative step, walks up to `kMaxHops` prior
/// occurrences of the current 4-token suffix, extends each match backwards up
/// to `kMaxSuffixExtend` tokens, and selects the longest suffix match
/// (preferring full `k`-token continuations, breaking ties by most recent).
///
/// When a match is found, target verification runs directly without launching
/// DFlash2 (saving ~0.9 ms + 1 host sync per step while preserving exact
/// lossless speculative verification). A brief miss cooldown prevents false
/// 4-gram collisions from hurting high-entropy prose.
class DualSamCopyDrafter {
 public:
  static constexpr std::uint32_t kSeedN = 4u;
  static constexpr std::uint32_t kMaxHops = 256u;
  static constexpr std::uint32_t kMaxSuffixExtend = 64u;
  static constexpr std::uint32_t kMinDraftTokens = 3u;
  static constexpr std::size_t kMaxPromptSeed = 65536u;
  static constexpr std::uint32_t kNone = 0xFFFFFFFFu;

  void reset(const std::vector<std::uint32_t>& prompt_ids) {
    tokens_.clear();
    prev_.clear();
    head_.clear();
    consec_zero_accept_ = 0u;
    cooldown_steps_ = 0u;

    const std::size_t start =
        (prompt_ids.size() > kMaxPromptSeed) ? (prompt_ids.size() - kMaxPromptSeed) : 0u;
    const std::size_t count = prompt_ids.size() - start;
    tokens_.reserve(count + 512u);
    prev_.reserve(count + 512u);
    head_.reserve(std::min<std::size_t>(count + 512u, 65536u));
    for (std::size_t i = start; i < prompt_ids.size(); ++i) {
      push(prompt_ids[i]);
    }
  }

  void push(std::uint32_t tok) {
    const std::uint32_t pos = static_cast<std::uint32_t>(tokens_.size());
    tokens_.push_back(tok);
    if (pos + 1u >= kSeedN) {
      const std::uint64_t key = hash4(pos);
      auto it = head_.find(key);
      const std::uint32_t old = (it != head_.end()) ? it->second : kNone;
      prev_.push_back(old);
      head_[key] = pos;
    } else {
      prev_.push_back(kNone);
    }
  }

  /// Propose `[anchor, d_1, ..., d_{k-1}]` into `out_block` (with `out_block[0] == anchor`).
  /// Returns total block size `verify_k` in `[kMinDraftTokens + 1, max_verify_k]`, or `0` if
  /// no suitable copy match is available (caller falls back to DFlash2).
  std::uint32_t propose(std::uint32_t anchor, std::uint32_t max_verify_k,
                        std::uint32_t* out_block) {
    if (cooldown_steps_ > 0u) {
      --cooldown_steps_;
      return 0u;
    }
    if (max_verify_k <= kMinDraftTokens || tokens_.size() <= kSeedN) return 0u;
    if (tokens_.back() != anchor) return 0u;

    const std::uint32_t tail = static_cast<std::uint32_t>(tokens_.size() - 1u);
    const std::uint32_t want_drafts = max_verify_k - 1u;
    const std::uint64_t key = hash4(tail);
    auto it = head_.find(key);
    if (it == head_.end()) return 0u;

    // head_[key] is `tail` itself (pushed via `push(anchor)`); start walking from its predecessor.
    std::uint32_t cur = (it->second == tail) ? prev_[tail] : it->second;

    std::uint32_t best_full_len = 0u;
    std::uint32_t best_full_at = kNone;
    std::uint32_t best_short_len = 0u;
    std::uint32_t best_short_at = kNone;

    for (std::uint32_t hops = 0u; hops < kMaxHops && cur != kNone; ++hops) {
      if (cur + 1u < tail && cur >= kSeedN - 1u && match4(cur, tail)) {
        std::uint32_t mlen = kSeedN;
        while (mlen < kMaxSuffixExtend && cur >= mlen && tail >= mlen &&
               tokens_[cur - mlen] == tokens_[tail - mlen]) {
          ++mlen;
        }
        const std::uint32_t avail = tail - cur;
        if (avail >= want_drafts) {
          if (mlen > best_full_len) {
            best_full_len = mlen;
            best_full_at = cur;
            if (mlen >= kMaxSuffixExtend) break;
          }
        } else if (avail >= kMinDraftTokens && mlen > best_short_len) {
          best_short_len = mlen;
          best_short_at = cur;
        }
      }
      cur = prev_[cur];
    }

    const std::uint32_t chosen = (best_full_at != kNone) ? best_full_at : best_short_at;
    if (chosen == kNone) return 0u;

    const std::uint32_t avail = tail - chosen;
    const std::uint32_t n_draft = std::min(want_drafts, avail);
    if (n_draft < kMinDraftTokens) return 0u;

    out_block[0] = anchor;
    for (std::uint32_t i = 0u; i < n_draft; ++i) {
      out_block[1u + i] = tokens_[chosen + 1u + i];
    }
    return n_draft + 1u;
  }

  void observe_result(std::uint32_t accepted_drafts) {
    if (accepted_drafts == 0u) {
      ++consec_zero_accept_;
      if (consec_zero_accept_ >= 2u) {
        cooldown_steps_ = 4u;
        consec_zero_accept_ = 0u;
      }
    } else {
      consec_zero_accept_ = 0u;
    }
  }

 private:
  std::uint64_t hash4(std::uint32_t end_pos) const noexcept {
    // SplitMix64-mixed 4-gram key over tokens_[end_pos - 3 .. end_pos].
    std::uint64_t h = 0x9E3779B97F4A7C15ull;
    for (std::uint32_t i = 0u; i < kSeedN; ++i) {
      std::uint64_t x = static_cast<std::uint64_t>(tokens_[end_pos - (kSeedN - 1u - i)]);
      h ^= x + 0x9E3779B97F4A7C15ull + (h << 6) + (h >> 2);
      h = (h ^ (h >> 30)) * 0xBF58476D1CE4E5B9ull;
    }
    return h ^ (h >> 31);
  }

  bool match4(std::uint32_t a, std::uint32_t b) const noexcept {
    return tokens_[a] == tokens_[b] && tokens_[a - 1u] == tokens_[b - 1u] &&
           tokens_[a - 2u] == tokens_[b - 2u] && tokens_[a - 3u] == tokens_[b - 3u];
  }

  std::vector<std::uint32_t> tokens_;
  std::vector<std::uint32_t> prev_;
  std::unordered_map<std::uint64_t, std::uint32_t> head_;
  std::uint32_t consec_zero_accept_{0u};
  std::uint32_t cooldown_steps_{0u};
};

}  // namespace glitter::sparkqwen
