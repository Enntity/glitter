#pragma once

#include <algorithm>
#include <vector>

#if defined(__CUDACC__)
#define GLITTER_HD __host__ __device__
#else
#define GLITTER_HD
#endif

namespace glitter {

/// One stretch of a side that is worked through in pieces: [from, to) is read, and [keep_from, keep_to) of the
/// result counts. The rest is what a piece needs to see of its surroundings.
struct Tile {
  int from, to, keep_from, keep_to;

  /// How much the result at `at` counts. Two neighbours fade into each other over `fade` on both sides of the
  /// edge they share, and add up to 1. `whole` is the length of the side.
  [[nodiscard]] GLITTER_HD float weight(int at, int whole, int fade) const {
    const float in = keep_from == 0 ? 1.0f : (static_cast<float>(at - keep_from + fade) + 0.5f) / static_cast<float>(2 * fade);
    const float out = keep_to == whole ? 1.0f : (static_cast<float>(keep_to + fade - at) - 0.5f) / static_cast<float>(2 * fade);
    const float w = in < out ? in : out;
    return w < 0.0f ? 0.0f : w > 1.0f ? 1.0f : w;
  }

  [[nodiscard]] Tile scaled(int by) const { return {from * by, to * by, keep_from * by, keep_to * by}; }
};

/// Pieces that keep about `most` each and see `margin` around it.
inline std::vector<Tile> tiles_along(int whole, int most, int margin) {
  const int n = whole <= most + 2 * margin ? 1 : (whole + most - 1) / most;
  std::vector<Tile> tiles;
  for (int i = 0; i < n; ++i) {
    const int from = whole * i / n, to = whole * (i + 1) / n;
    tiles.push_back({std::max(0, from - margin), std::min(whole, to + margin), from, to});
  }
  return tiles;
}

}  // namespace glitter
