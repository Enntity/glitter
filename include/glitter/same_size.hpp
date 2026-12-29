#pragma once
// A painter moves back to fit in what a figure holds. A film that goes from the figure's own picture through
// such a painting and home again has to change its size on the way, and fades between the two instead.

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <functional>
#include <numeric>
#include <vector>

namespace glitter {

/// A square part of a picture, in shares of its width.
struct Part {
  double x{0}, y{0}, size{1};
};

/// `part` of a w x h picture as `n` x `n` averages of `channels` values each.
[[nodiscard]] inline std::vector<int> averages(const std::uint8_t* rgb, int w, int h, int channels, int n, Part part = {}) {
  std::vector<int> out(static_cast<std::size_t>(n) * n * channels);
  const auto edge = [&](double at, int i, int of) {
    return std::clamp(static_cast<int>(std::lround((at + part.size * i / n) * of)), 0, of);
  };
  for (int y = 0; y < n; ++y) {
    const int y0 = std::min(edge(part.y, y, h), h - 1), y1 = std::max(edge(part.y, y + 1, h), y0 + 1);
    for (int x = 0; x < n; ++x) {
      const int x0 = std::min(edge(part.x, x, w), w - 1), x1 = std::max(edge(part.x, x + 1, w), x0 + 1);
      for (int c = 0; c < channels; ++c) {
        std::int64_t sum = 0;
        for (int v = y0; v < y1; ++v) {
          for (int u = x0; u < x1; ++u) sum += rgb[(static_cast<std::size_t>(v) * w + u) * channels + c];
        }
        out[(static_cast<std::size_t>(y) * n + x) * channels + c] = static_cast<int>(sum / ((y1 - y0) * (x1 - x0)));
      }
    }
  }
  return out;
}

/// The part of the painting `b` in which its figure is as large as in `a`, and in the same place. Only the upper
/// half of the picture tells: hands and what they hold come up from below. Never less than half of `b`.
[[nodiscard]] inline Part same_size(const std::uint8_t* a, int aw, int ah, const std::uint8_t* b, int bw, int bh, int channels) {
  Part best;
  // Every size and place on a coarse grid first, then around the best of them on a finer one.
  for (const int n : {32, 128}) {
    const auto own = averages(a, aw, ah, channels, n);
    const Part near = best;
    std::int64_t least = -1;
    for (int m = n; m <= 2 * n; ++m) {
      const double size = static_cast<double>(n) / m;
      const bool fine = n > 32;
      if (fine && std::abs(size - near.size) > .03) continue;
      const auto whole = averages(b, bw, bh, channels, m);
      const int x_at = static_cast<int>(std::lround(near.x * m)), y_at = static_cast<int>(std::lround(near.y * m));
      for (int y = fine ? std::max(0, y_at - 5) : 0; y <= (fine ? std::min(m - n, y_at + 5) : m - n); ++y) {
        for (int x = fine ? std::max(0, x_at - 5) : 0; x <= (fine ? std::min(m - n, x_at + 5) : m - n); ++x) {
          std::int64_t off = 0;
          for (int v = 0; v < n / 2; ++v) {
            const int* p = own.data() + static_cast<std::size_t>(v) * n * channels;
            const int* q = whole.data() + (static_cast<std::size_t>(y + v) * m + x) * channels;
            int row = 0;
            for (int u = 0; u < n * channels; ++u) row += std::abs(p[u] - q[u]);
            off += row;
          }
          if (least < 0 || off < least) {
            least = off;
            best = {static_cast<double>(x) / m, static_cast<double>(y) / m, size};
          }
        }
      }
    }
  }
  return best;
}

/// The part of the painting `b` in which the face is as large as in the portrait `a`, and in the same place, whatever
/// else is different about it; all of `b` where the face is no smaller there, or not to be seen. The face is looked
/// for as nine pieces, each in its own light, and the best five tell: glasses or a beard hide only some of them.
[[nodiscard]] inline Part same_face(const std::uint8_t* a, int aw, int ah, const std::uint8_t* b, int bw, int bh, int channels) {
  constexpr double kLeft = .33, kTop = .22, kWide = .34, kHigh = .44;  // where a portrait has its face
  constexpr double kSmallest = .4, kLargest = 1.12, kSeen = .6;
  constexpr float kFlat = 60;  // what a pixel of a piece varies by with nothing on it
  constexpr int kColours = 3, kPieces = 9, kTelling = 5;
  Part best;
  double most = 0;
  // Every size and place on a coarse grid first, then around the best of them on a finer one.
  for (const int n : {32, 96}) {
    const bool fine = n > 32;
    const Part near = best;
    most = 0;
    std::array<int, 4> across, down;
    for (int i = 0; i < 4; ++i) {
      across[i] = static_cast<int>(std::lround((kLeft + kWide * i / 3) * n));
      down[i] = static_cast<int>(std::lround((kTop + kHigh * i / 3) * n));
    }
    // Every piece of the portrait, less its own light.
    auto own = averages(a, aw, ah, channels, n);
    std::array<float, kPieces> own_varies{};
    const auto in_piece = [&](int k, const auto& each) {
      for (int v = down[k / 3]; v < down[k / 3 + 1]; ++v) {
        for (int u = across[k % 3]; u < across[k % 3 + 1]; ++u) each(u, v);
      }
    };
    const auto cells = [&](int k) {
      return static_cast<float>((down[k / 3 + 1] - down[k / 3]) * (across[k % 3 + 1] - across[k % 3]));
    };
    std::vector<float> face(static_cast<std::size_t>(n) * n * kColours);
    for (int k = 0; k < kPieces; ++k) {
      for (int c = 0; c < kColours; ++c) {
        float light = 0;
        in_piece(k, [&](int u, int v) { light += static_cast<float>(own[(v * n + u) * channels + c]) / cells(k); });
        in_piece(k, [&](int u, int v) {
          const float p = face[(v * n + u) * kColours + c] = static_cast<float>(own[(v * n + u) * channels + c]) - light;
          own_varies[k] += p * p;
        });
      }
    }
    for (int m = static_cast<int>(n / kLargest); m <= static_cast<int>(n / kSmallest); ++m) {
      const double size = static_cast<double>(n) / m;
      if (fine && std::abs(size - near.size) > .04) continue;
      const auto whole = averages(b, bw, bh, channels, m);
      std::array<std::vector<float>, kColours> plane;
      for (int c = 0; c < kColours; ++c) {
        plane[c].resize(static_cast<std::size_t>(m) * m);
        for (std::size_t i = 0; i < plane[c].size(); ++i) plane[c][i] = static_cast<float>(whole[i * channels + c]);
      }
      // Where the portrait's corner may be: its face is inside the painting.
      int x0 = -across[0], x1 = m - across[3], y0 = -down[0], y1 = m - down[3];
      if (fine) {
        const int x_at = static_cast<int>(std::lround(near.x * m)), y_at = static_cast<int>(std::lround(near.y * m));
        x0 = std::max(x0, x_at - 5), x1 = std::min(x1, x_at + 5), y0 = std::max(y0, y_at - 5), y1 = std::min(y1, y_at + 5);
      }
      const int places = x1 - x0 + 1;
      if (places < 1) continue;
      std::array<std::vector<float>, kPieces> like;
      std::vector<float> square(places), sum(places), varies(places);
      for (int y = y0; y <= y1; ++y) {
        for (int k = 0; k < kPieces; ++k) {
          like[k].assign(places, 0.0f);
          std::fill(varies.begin(), varies.end(), 0.0f);
          float* const agrees = like[k].data();
          for (int c = 0; c < kColours; ++c) {
            std::fill(square.begin(), square.end(), 0.0f);
            std::fill(sum.begin(), sum.end(), 0.0f);
            in_piece(k, [&](int u, int v) {
              const float p = face[(v * n + u) * kColours + c];
              const float* q = plane[c].data() + static_cast<std::ptrdiff_t>(y + v) * m + x0 + u;
              for (int x = 0; x < places; ++x) {
                agrees[x] += p * q[x];
                square[x] += q[x] * q[x];
                sum[x] += q[x];
              }
            });
            for (int x = 0; x < places; ++x) varies[x] += square[x] - sum[x] * sum[x] / cells(k);
          }
          const float flat = kFlat * cells(k);
          for (int x = 0; x < places; ++x) agrees[x] /= std::sqrt((own_varies[k] + flat) * (std::max(varies[x], 0.0f) + flat));
        }
        for (int x = 0; x < places; ++x) {
          std::array<float, kPieces> all;
          for (int k = 0; k < kPieces; ++k) all[k] = like[k][x];
          std::nth_element(all.begin(), all.begin() + kTelling - 1, all.end(), std::greater<>());
          const double seen = std::accumulate(all.begin(), all.begin() + kTelling, 0.0) / kTelling;
          if (seen > most) {
            most = seen;
            best = {static_cast<double>(x0 + x) / m, static_cast<double>(y) / m, size};
          }
        }
      }
    }
  }
  if (most < kSeen || best.size >= 1) return {};
  best.x = std::clamp(best.x, 0.0, 1 - best.size);
  best.y = std::clamp(best.y, 0.0, 1 - best.size);
  return best;
}

/// `part` of a w x h picture, enlarged to the size of the whole.
[[nodiscard]] inline std::vector<std::uint8_t> enlarged(const std::uint8_t* rgb, int w, int h, int channels, Part part) {
  std::vector<std::uint8_t> out(static_cast<std::size_t>(w) * h * channels);
  for (int y = 0; y < h; ++y) {
    const double v = std::clamp(part.y * h + (y + .5) * part.size - .5, 0.0, h - 1.0);
    const int v0 = static_cast<int>(v), v1 = std::min(v0 + 1, h - 1);
    for (int x = 0; x < w; ++x) {
      const double u = std::clamp(part.x * w + (x + .5) * part.size - .5, 0.0, w - 1.0);
      const int u0 = static_cast<int>(u), u1 = std::min(u0 + 1, w - 1);
      const auto at = [&](int yy, int xx, int c) { return rgb[(static_cast<std::size_t>(yy) * w + xx) * channels + c]; };
      for (int c = 0; c < channels; ++c) {
        const double top = at(v0, u0, c) + (u - u0) * (at(v0, u1, c) - at(v0, u0, c));
        const double low = at(v1, u0, c) + (u - u0) * (at(v1, u1, c) - at(v1, u0, c));
        out[(static_cast<std::size_t>(y) * w + x) * channels + c] = static_cast<std::uint8_t>(std::lround(top + (v - v0) * (low - top)));
      }
    }
  }
  return out;
}

}  // namespace glitter
