#pragma once
/// Lets a FlashHead block take over the tones on screen. Each block starts from a copy of the last
/// one that went through the video encoder and back, which shifts its colors a little, a different
/// little in the hair than on the wall. Once per second that shows as a flicker. Only broad tones
/// are carried over and fade out: no edge, and so nothing of the old face, is mixed into the new one.

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <vector>

namespace glitter {

inline constexpr int kToneCell = 32;     // pixels; must divide the picture
inline constexpr int kToneFrames = 14;   // the last nine frames of a block start the next one
inline constexpr float kToneLimit = 12;  // levels; more than this is not a shift of color

/// `last` is the picture on screen, `rgb` the `frames` pictures that follow it.
inline void carry_tones(const std::uint8_t* last, std::uint8_t* rgb, int frames, int w, int h) {
  if (frames < 2) return;
  const int gw = w / kToneCell, gh = h / kToneCell;
  const std::size_t bytes = static_cast<std::size_t>(w) * h * 3;
  std::vector<float> cell(static_cast<std::size_t>(gw) * gh * 3, 0.0f);
  // What moves goes on moving: compare with where the new pictures say she was a moment before.
  for (int y = 0; y < h; ++y) {
    for (int x = 0; x < w; ++x) {
      const std::size_t p = (static_cast<std::size_t>(y) * w + x) * 3;
      const std::size_t c = (static_cast<std::size_t>(y / kToneCell) * gw + x / kToneCell) * 3;
      for (int k = 0; k < 3; ++k) cell[c + k] += last[p + k] - 2.0f * rgb[p + k] + rgb[bytes + p + k];
    }
  }
  for (auto& v : cell) v = std::clamp(v / (kToneCell * kToneCell), -kToneLimit, kToneLimit);
  std::vector<float> shift(bytes);
  for (int y = 0; y < h; ++y) {
    const float fy = std::clamp((y + 0.5f) / kToneCell - 0.5f, 0.0f, static_cast<float>(gh - 1));
    const int y0 = std::min(static_cast<int>(fy), gh - 2);
    for (int x = 0; x < w; ++x) {
      const float fx = std::clamp((x + 0.5f) / kToneCell - 0.5f, 0.0f, static_cast<float>(gw - 1));
      const int x0 = std::min(static_cast<int>(fx), gw - 2);
      const float u = fx - x0, v = fy - y0;
      const float* a = cell.data() + (static_cast<std::size_t>(y0) * gw + x0) * 3;
      const float* b = a + static_cast<std::size_t>(gw) * 3;
      float* out = shift.data() + (static_cast<std::size_t>(y) * w + x) * 3;
      for (int k = 0; k < 3; ++k) {
        out[k] = (1 - v) * ((1 - u) * a[k] + u * a[3 + k]) + v * ((1 - u) * b[k] + u * b[3 + k]);
      }
    }
  }
  for (int f = 0; f < std::min(frames, kToneFrames); ++f) {
    const float t = static_cast<float>(f + 1) / (kToneFrames + 1);
    const float left = 1.0f - t * t * (3.0f - 2.0f * t);
    std::uint8_t* out = rgb + static_cast<std::size_t>(f) * bytes;
    for (std::size_t i = 0; i < bytes; ++i) {
      out[i] = static_cast<std::uint8_t>(std::clamp(out[i] + left * shift[i] + 0.5f, 0.0f, 255.0f));
    }
  }
}

}  // namespace glitter
