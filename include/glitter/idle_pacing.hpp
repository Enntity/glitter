#pragma once

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <string>
#include <vector>

namespace glitter {

/// Keep distinctive takes out of rotation across changes of mood family.
/// Only filter optional accents. A small bank always retains its base idles.
struct RecentIdles {
  std::vector<std::string> ids;
  bool contains(const std::string& id) const {
    return std::find(ids.begin(), ids.end(), id) != ids.end();
  }
  std::string record(std::string id) {
    if (ids.size() == 3) ids.erase(ids.begin());
    ids.push_back(id);
    return id;
  }
};

/// How many blocks of an avatar's own clips to keep decoded on a machine with this much memory, in bytes. A block
/// is 24 pictures, or 18 MiB. One that is decoded while it plays takes the GPU for up to 180 ms, from a reply if
/// one is on its way. So a pack is kept whole, with what its avatar has learned, in up to a fifth of the memory.
inline int idle_cache_for(double memory) {
  return static_cast<int>(memory / 5 / (18 << 20));
}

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

// Sum visible change over a complete performance. Use the same center crop and
// cadence for every clip within a bank; no absolute skin or brightness targets.
struct IdleActivity {
  double travel{};
  int blocks{};

  void observe(const std::uint8_t* rgb, int width, int height, int frames) {
    if (!rgb || width < 16 || height < 16 || frames < 7) return;
    const auto stride = std::size_t(width) * height * 3;
    std::uint64_t delta = 0, samples = 0;
    for (int f = 6; f < frames; f += 6) {
      const auto* before = rgb + (f - 6) * stride;
      const auto* after = rgb + f * stride;
      for (int y = height / 8; y < 7 * height / 8; y += 6) {
        for (int x = width / 6; x < 5 * width / 6; x += 6) {
          for (int c = 0; c < 3; ++c) {
            const int i = (y * width + x) * 3 + c;
            delta += std::abs(int(before[i]) - int(after[i]));
            ++samples;
          }
        }
      }
    }
    travel += static_cast<double>(delta) / samples;
    ++blocks;
  }
};

// Demote at most one clear outlier, and only if the remaining performances
// have motion of their own. A longer, quieter take is still a base idle.
inline std::size_t idle_accent(const std::vector<IdleActivity>& clips) {
  const auto n = clips.size();
  if (n < 3) return n;
  std::vector<double> totals, rates;
  std::size_t peak = 0;
  for (std::size_t i = 0; i < n; ++i) {
    if (clips[i].blocks <= 0) return n;
    if (clips[i].travel > clips[peak].travel) peak = i;
    totals.push_back(clips[i].travel);
    rates.push_back(clips[i].travel / clips[i].blocks);
  }
  const double peak_rate = rates[peak];
  const auto median = [n](auto& xs) {
    std::sort(xs.begin(), xs.end());
    return (xs[(n - 1) / 2] + xs[n / 2]) / 2;
  };
  const double typical = median(rates);
  if (typical < 2 || peak_rate < typical || clips[peak].travel < 1.45 * median(totals) ||
      clips[peak].travel < 1.15 * totals[n - 2]) return n;
  return peak;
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
