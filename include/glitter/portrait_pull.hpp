#pragma once
/// Keeps a face in a scene looking like its portrait. FlashHead makes each block from the end of the
/// one before, so small flaws add up while nothing returns her to a clean picture: hair turns to
/// noise, skin goes flat. They show as latent channels that vary more, or less, than the portrait's.

#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <vector>

namespace glitter {

[[nodiscard]] inline float from_bf16(std::uint16_t v) {
  const std::uint32_t bits = static_cast<std::uint32_t>(v) << 16;
  float x;
  std::memcpy(&x, &bits, sizeof(x));
  return x;
}

[[nodiscard]] inline std::uint16_t to_bf16(float x) {
  std::uint32_t bits;
  std::memcpy(&bits, &x, sizeof(bits));
  return static_cast<std::uint16_t>((bits + 0x7FFFu + ((bits >> 16) & 1u)) >> 16);
}

/// Both are [channels, steps, cells]. From step `first` on, each channel's mean and spread go half
/// the way back to the portrait's. The steps before it are already on screen and stay as they are.
inline void pull_to_portrait(std::uint16_t* block, const std::uint16_t* portrait, int channels, int steps,
                             int cells, int first) {
  struct Spread {
    double mean{0.0}, dev{0.0};
  };
  const int n = (steps - first) * cells;
  const auto measure = [n](const std::uint16_t* p) {
    double sum = 0.0, squares = 0.0;
    for (int i = 0; i < n; ++i) {
      const double x = from_bf16(p[i]);
      sum += x;
      squares += x * x;
    }
    const double mean = sum / n;
    return Spread{mean, std::sqrt(std::fmax(squares / n - mean * mean, 0.0))};
  };
  for (int c = 0; c < channels; ++c) {
    const std::size_t at = (static_cast<std::size_t>(c) * steps + first) * cells;
    const Spread now = measure(block + at), home = measure(portrait + at);
    const double scale = now.dev > 1e-4 && home.dev > 1e-4 ? std::sqrt(home.dev / now.dev) : 1.0;
    const double mean = 0.5 * (now.mean + home.mean);
    for (int i = 0; i < n; ++i) {
      block[at + i] = to_bf16(static_cast<float>((from_bf16(block[at + i]) - now.mean) * scale + mean));
    }
  }
}

}  // namespace glitter
