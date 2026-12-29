// SPDX-License-Identifier: Apache-2.0
#pragma once

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <vector>

namespace glitter::studio {

// A cut includes the first frame and whole groups of eight generated frames.
// A slightly variable bridge makes the completed clip an exact number of
// FlashHead chunks without padding, retiming or dropping the landing.
struct Cut {
  int keep;
  int bridge;
  double score;
};

// The legacy fade needs a lead-in. A clean take must still be approaching
// the portrait at the last displayed sample, not leaving it again.
constexpr int landing_index(int bridge, int blend) {
  return bridge - (blend > 0 ? 12 : 1);
}

inline int bridge_length(int keep, bool accent) {
  const int budget = accent ? 63 : 87;
  return budget - (keep + budget) % 24;
}

// Mean absolute luma change over the face and shoulders of a centered
// portrait. Use the same sampling grid for large and small inputs.
inline double change(const std::uint8_t* a, const std::uint8_t* b, int w, int h) {
  double d = 0;
  int n = 0;
  for (int y = h / 8; y < 7 * h / 8; y += std::max(1, h / 64)) {
    for (int x = w / 5; x < 4 * w / 5; x += std::max(1, w / 64)) {
      const int i = (y * w + x) * 3;
      d += std::abs((a[i] - b[i]) + 2 * (a[i+1] - b[i+1]) + (a[i+2] - b[i+2]));
      n++;
    }
  }
  return d / std::max(1, 4 * n);
}

inline std::vector<Cut> rank_cuts(const std::vector<std::uint8_t>& rgb, int w, int h,
                                  bool accent) {
  const auto bytes = static_cast<std::size_t>(w) * h * 3;
  const int frames = static_cast<int>(rgb.size() / bytes);
  auto frame = [&](int i) { return rgb.data() + i * bytes; };
  std::vector<Cut> cuts;
  double peak = 0.0;
  int peak_at = 0;
  for (int i = 8; i + 8 < frames; i += 8) {
    const double distance = change(frame(0), frame(i), w, h);
    if (distance > peak) {
      peak = distance;
      peak_at = i;
    }
    if (i < (accent ? 40 : (frames <= 105 ? 32 : 64))) continue;
    const double velocity = (change(frame(i-5), frame(i), w, h) +
                             change(frame(i), frame(i+5), w, h)) / 2;
    // Avoid clipping an expression while it is still growing. For quiet
    // listening, favor a longer hold when two endpoints are equally good.
    const double penalty = accent && i - peak_at < 16 ? 0.4 * peak : 0;
    const double early = accent ? 0 : 0.04 * std::max(0, 152 - i);
    cuts.push_back({i + 1, bridge_length(i + 1, accent),
                    distance + 2.5 * velocity + penalty + early});
  }
  std::stable_sort(cuts.begin(), cuts.end(), [](auto a, auto b) { return a.score < b.score; });
  if (!cuts.empty()) {
    const int best = cuts.front().keep;
    cuts.erase(std::remove_if(cuts.begin() + 1, cuts.end(), [=](auto c) {
      return std::abs(c.keep - best) < 24;
    }), cuts.end());
  }
  if (cuts.size() > 2) cuts.resize(2);
  return cuts;
}

}  // namespace glitter::studio
