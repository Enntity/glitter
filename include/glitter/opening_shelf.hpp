#pragma once

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <vector>

namespace glitter {

// How prompts begin: the instructions and tools an entity has on every call. A bank holds one, so the next entity's,
// or one other question in between, pushes it out. Reading it again takes seconds, putting it back milliseconds.
template <class State, std::size_t kPlaces = 3, std::size_t kWorthIt = 1024>
class OpeningShelf {
 public:
  struct Opening {
    std::vector<std::uint32_t> tokens;
    State state{};
    std::uint64_t used{0};
  };

  /// The longest one this prompt begins with, if it is longer than what is at hand.
  Opening* find(const std::vector<std::uint32_t>& prompt, std::size_t at_hand) {
    Opening* best = nullptr;
    for (auto& o : places_) {
      if (o.tokens.size() > at_hand && o.tokens.size() < prompt.size() &&
          std::equal(o.tokens.begin(), o.tokens.end(), prompt.begin())) {
        best = &o;
        at_hand = o.tokens.size();
      }
    }
    if (best) best->used = ++clock_;
    return best;
  }

  /// Where to put one: in place of the one that was needed the longest time ago. It counts once its tokens are set.
  /// Nowhere if it is quickly read, or here already.
  Opening* place(const std::vector<std::uint32_t>& tokens) {
    if (tokens.size() < kWorthIt) return nullptr;
    for (auto& o : places_) {
      if (o.tokens == tokens) {
        o.used = ++clock_;
        return nullptr;
      }
    }
    auto& o = *std::min_element(places_.begin(), places_.end(),
                                [](const Opening& a, const Opening& b) { return a.used < b.used; });
    o.tokens.clear();
    o.used = ++clock_;
    return &o;
  }

 private:
  std::array<Opening, kPlaces> places_{};
  std::uint64_t clock_{0};
};

}  // namespace glitter
