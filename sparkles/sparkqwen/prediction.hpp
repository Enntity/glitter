#pragma once

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <utility>
#include <vector>

namespace glitter::sparkqwen {

/// What the next token can be, and how likely each is. Empty when there was no choice.
using Odds = std::vector<std::pair<std::uint32_t, double>>;

inline double odds_of(std::uint32_t token, const Odds& odds) noexcept {
  const auto found = std::find_if(odds.begin(), odds.end(), [&](const auto& one) { return one.first == token; });
  return found == odds.end() ? 0.0 : found->second;
}

/// A token drawn from `odds` that is the guess as often as can be, though each token still comes up exactly as
/// often as its odds say. The guess was itself drawn from `drawn`, or was no matter of chance if that is empty.
template <class Random>
std::uint32_t draw(const Odds& odds, std::uint32_t guess, const Odds& drawn, Random&& random) {
  const auto before = [&](std::uint32_t token) {
    return drawn.empty() ? (token == guess ? 1.0 : 0.0) : odds_of(token, drawn);
  };
  const double now = odds_of(guess, odds);
  if (now > 0.0 && random() * before(guess) < now) return guess;
  // It came up too often before, so what came up too seldom makes up for that.
  double lacking = 0.0;
  for (const auto& [token, likely] : odds) lacking += std::max(0.0, likely - before(token));
  double at = random() * lacking;
  for (const auto& [token, likely] : odds) {
    const double share = std::max(0.0, likely - before(token));
    if (share > 0.0 && (at -= share) <= 0.0) return token;
  }
  return odds.front().first;
}

/// How a reply began when fewer of the caller's words were known. The new reply keeps as much of it as chance
/// allows, so what was made of it, such as its voice, need not be thrown away. Checking it takes a step for
/// every few words, where writing takes one for each.
class Prediction {
 public:
  /// A token of a reply, and what it was drawn from.
  struct Token {
    std::uint32_t id;
    Odds drawn;
  };

  Prediction() = default;
  /// The text may stop in the middle of a word, so its last token means nothing. `written` is the last reply.
  Prediction(const std::vector<std::uint32_t>& text, std::vector<Token> written) : tokens_(std::move(written)) {
    const std::size_t whole = text.empty() ? 0u : text.size() - 1u;
    std::size_t same = 0;
    while (same < std::min(whole, tokens_.size()) && tokens_[same].id == text[same]) ++same;
    tokens_.resize(same);
    for (std::size_t i = same; i < whole; ++i) tokens_.push_back({text[i], {}});
  }

  [[nodiscard]] bool pending() const noexcept { return missed_ == 0u && at_ < tokens_.size(); }
  [[nodiscard]] const Token& next() const noexcept { return tokens_[at_]; }

  /// Every token of the reply. After one that differs, such as another tone, the rest may still fit: it goes on
  /// where the reply comes back to it.
  void said(std::uint32_t id) noexcept {
    const auto here = tokens_.begin() + static_cast<std::ptrdiff_t>(at_);
    const auto end = here + static_cast<std::ptrdiff_t>(std::min(tokens_.size() - at_, kApart));
    const auto found = std::find_if(here, end, [&](const Token& token) { return token.id == id; });
    if (found != end) {
      at_ = static_cast<std::size_t>(found - tokens_.begin()) + 1u;
      missed_ = 0u;
    } else if (++missed_ > kApart) {
      at_ = tokens_.size();
    }
  }

  /// `block[0]` is the last token said. Returns how many the block holds, 0 when there is nothing to check.
  std::uint32_t propose(std::uint32_t last, std::uint32_t max, std::uint32_t* block) const {
    if (!pending() || max < 2u) return 0u;
    const auto n = std::min<std::size_t>(max - 1u, tokens_.size() - at_);
    block[0] = last;
    for (std::size_t i = 0; i < n; ++i) block[i + 1u] = tokens_[at_ + i].id;
    return static_cast<std::uint32_t>(n) + 1u;
  }

 private:
  static constexpr std::size_t kApart = 6;
  std::vector<Token> tokens_;
  std::size_t at_{0};
  std::size_t missed_{0};  // how many it has said since it left this text
};

}  // namespace glitter::sparkqwen
