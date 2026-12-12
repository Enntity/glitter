#pragma once

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <string>
#include <vector>

namespace glitter {

/// How fast an avatar at rest uses up its run of base presence before its next accent, for an
/// energy from 0 (withdrawn) to 1 (excited). At the even 0.5 the run is its nominal 45-75 s; a
/// lively moment uses it up 2.5 times faster and a quiet one 2.5 times slower.
inline double accent_pace(double energy) {
  return std::pow(2.5, 2.0 * std::clamp(energy, 0.0, 1.0) - 1.0);
}

/// The next number of a small pseudo-random sequence (xorshift64*), for pacing and shuffling. Its
/// high bits are the well-mixed ones, so that is what is returned.
inline std::uint32_t next_random(std::uint64_t& state) {
  std::uint64_t x = state ? state : 0x9E3779B97F4A7C15ULL;
  x ^= x >> 12;
  x ^= x << 25;
  x ^= x >> 27;
  state = x;
  return static_cast<std::uint32_t>((x * 0x2545F4914F6CDD1DULL) >> 32);
}

/// A shuffled bag of idle clips: each clip of the pool once per pass, never the same clip twice
/// running, also from one pass to the next, and never the same order two passes running. A fixed
/// order, however long, is a loop a viewer learns.
struct ClipBag {
  std::vector<std::string> left;   // still to play this pass, last first
  std::vector<std::string> order;  // this pass, as dealt
  std::string last;

  const std::string& next(const std::vector<std::string>& pool, std::uint64_t& rng) {
    std::erase_if(left, [&](const std::string& id) {
      return std::find(pool.begin(), pool.end(), id) == pool.end();
    });
    if (left.empty()) {
      left = pool;
      for (std::size_t i = left.size(); i > 1; --i) std::swap(left[i - 1], left[next_random(rng) % i]);
      if (left.size() > 1 && left.back() == last) std::swap(left.back(), left.front());
      // Three clips or more can be dealt in another order than last time: swap the two played last.
      if (left.size() > 2 && left == order) std::swap(left[0], left[1]);
      order = left;
    }
    if (left.empty()) return last = {};
    last = std::move(left.back());
    left.pop_back();
    return last;
  }
};

}  // namespace glitter
