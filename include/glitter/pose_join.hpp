// SPDX-License-Identifier: Apache-2.0
#pragma once
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <vector>

namespace glitter::pose_join {
// Align a generated settle to the entering clip in the native 512px
// coordinate system. Only touch the first few frames of the playback copy.
// Each vector points from the outgoing surface to the incoming one.
constexpr int side = 512, bytes = side * side * 3, small = 128, cells = 16;
struct Shift {
  float x{}, y{};
  Shift operator+(Shift b) const { return {x + b.x, y + b.y}; }
  Shift operator*(float w) const { return {x * w, y * w}; }
};
using Luma = std::array<int, small * small>;
using Grid = std::array<Shift, (cells + 1) * (cells + 1)>;

inline Luma luma(const std::uint8_t* rgb) {
  Luma out{};
  for (int y = 0; y < small; ++y)
    for (int x = 0; x < small; ++x) {
      int sum = 0;
      for (int j = 0; j < 4; ++j)
        for (int i = 0; i < 4; ++i) {
          const auto* p = rgb + ((y * 4 + j) * side + x * 4 + i) * 3;
          sum += p[0] + 2 * p[1] + p[2];
        }
      out[y * small + x] = sum / 64;
    }
  return out;
}

inline Grid estimate(const Luma& a, const Luma& b) {
  Grid field{};
  constexpr int stride = cells + 1;
  for (int j = 1; j < cells; ++j)
    for (int i = 1; i < cells; ++i) {
      const int x = i * 8, y = j * 8;
      // Regularize towards zero on flat backgrounds and ambiguous hair.
      int bx = 0, by = 0, best = 1000000;
      for (int step : {3, 1}) {
        const int radius = step == 3 ? 12 : 2;
        const int cx = bx, cy = by;
        for (int dy = cy - radius; dy <= cy + radius; dy += step) {
          if (y + dy < 6 || y + dy > small - 6) continue;
          for (int dx = cx - radius; dx <= cx + radius; dx += step) {
            if (x + dx < 6 || x + dx > small - 6) continue;
            int cost = 2 * (dx * dx + dy * dy);
            for (int k = -6; k < 6 && cost < best; ++k) {
              int p = (y+k) * small + x - 6;
              for (int l = p; l < p+12; ++l)
                cost += std::abs(a[l] - b[l + dy * small + dx]);
            }
            if (cost < best) { best = cost; bx = dx; by = dy; }
          }
        }
      }
      field[j*stride+i] = {float(bx * 4), float(by * 4)};
    }
  // Smoothing prevents individual patches pulling an eye or lip.
  {
    const auto original = field;
    for (int j = 1; j < cells; ++j)
      for (int i = 1; i < cells; ++i) {
        int p = j * stride + i;
        Shift sum{};
        for (int k = -1; k <= 1; ++k)
          for (int l = -1; l <= 1; ++l)
            sum = sum + original[p+k*stride+l] * ((k ? 1.f : 2.f) * (l ? 1.f : 2.f));
        field[p] = sum * (1.f / 16.f);
      }
  }
  return field;
}

inline void sample(const std::uint8_t* frame, float x, float y, float* out) {
  x = std::clamp(x, 0.f, float(side-1));
  y = std::clamp(y, 0.f, float(side-1));
  int i = std::min(int(x), side-2), j = std::min(int(y), side-2);
  x -= i; y -= j;
  const auto* a = frame + 3 * (j * side + i);
  const auto* b = a + side * 3;
  for (int c = 0; c < 3; ++c)
    out[c] = (a[c] + x * (a[c+3] - a[c])) * (1-y) + (b[c] + x * (b[c+3] - b[c])) * y;
}

// Small seams use the existing inexpensive feather. A large, coherent
// displacement needs time to travel, but never extends the clip or touches
// the last nine motion-reference frames.
inline bool join(const std::uint8_t* prev, std::vector<std::uint8_t>& rgb) {
  if (!prev || rgb.size() < 17 * bytes) return false;
  const auto a = luma(prev), b = luma(rgb.data());
  int error = 0;
  for (int i=0; i<small*small; ++i) error += std::abs(a[i]-b[i]);
  if (error < 3 * small * small) return false;
  const auto field = estimate(a,b);
  int matched = 0;
  for (auto d : field) if (d.x*d.x+d.y*d.y > 16) ++matched;
  if (matched < 12) return false;
  // Reject unrelated scenes and incoherent motion before warping pixels.
  int residual = 0, initial = 0;
  for (int j = 1; j < cells; ++j)
    for (int i = 1; i < cells; ++i) {
      const auto d = field[j * (cells + 1) + i];
      const int x = i * 8, y = j * 8;
      const int u = std::clamp(x + int(std::round(d.x / 4)), 2, small - 3);
      const int v = std::clamp(y + int(std::round(d.y / 4)), 2, small - 3);
      for (int k = -2; k <= 2; ++k)
        for (int l = -2; l <= 2; ++l) {
          int p = (y+k)*small + x+l;
          initial += std::abs(a[p] - b[p]);
          residual += std::abs(a[p] - b[(v+k)*small + u+l]);
        }
    }
  if (residual >= initial * .90f) return false;
  std::vector<std::uint8_t> tmp(bytes);
  for (int f = 0; f < 8; ++f) {
    float t = (f+1) / 9.f;
    t = t*t*(3-2*t);
    const float mix = std::min(1.f, (f+1) / 4.f);
    auto* frame = rgb.data() + f*bytes;
    for (int y=0; y<side; ++y) {
      float fy = (y%32)/32.f;
      for (int x=0; x<side; ++x) {
        float fx = (x%32)/32.f;
        int i = (y/32)*(cells+1)+x/32;
        auto row = [&](int p) { return field[p]*(1-fx)+field[p+1]*fx; };
        Shift d = row(i)*(1-fy)+row(i+cells+1)*fy;
        float old[3], next[3];
        if (mix < 1.f) sample(prev,x-t*d.x,y-t*d.y,old);
        sample(frame,x+(1-t)*d.x,y+(1-t)*d.y,next);
        for (int c=0; c<3; ++c)
          tmp[3*(y*side+x)+c] = std::uint8_t((mix < 1.f ? old[c] + mix*(next[c]-old[c]) : next[c]) + .5f);
      }
    }
    std::copy(tmp.begin(),tmp.end(),frame);
  }
  return true;
}
}  // namespace glitter::pose_join
