// SPDX-License-Identifier: Apache-2.0
#pragma once
/// The way from one picture of somebody to another. Mixing the two shows two faces at once, so each part of
/// the picture is followed to where it is in the other one, and moved there.

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <future>
#include <thread>
#include <utility>
#include <vector>

namespace glitter {

class WayBetween {
 public:
  static constexpr int kSide = 512;

  /// Both are kSide x kSide RGB, and have to outlive this.
  WayBetween(const std::uint8_t* from, const std::uint8_t* to) : from_(from), to_(to) {
    std::vector<Picture> a{shrunk(from)}, b{shrunk(to)};
    // What moves is told by the contrast of the picture, which is less in the dark.
    level(a[0], b[0]);
    while (a.back().side > 8) a.push_back(half(a.back())), b.push_back(half(b.back()));
    there_ = follow(a, b), back_ = follow(b, a);
  }

  /// All of it in `count` pictures, the last `still` + 1 of which are the end. It starts and stops softly.
  [[nodiscard]] std::vector<std::uint8_t> pictures(int count, int still) const {
    constexpr int kHands = 8;
    constexpr std::size_t kPicture = static_cast<std::size_t>(kSide) * kSide * 3;
    std::vector<std::uint8_t> out(count * kPicture);
    std::vector<std::jthread> hands;
    for (int hand = 0; hand < kHands; ++hand) hands.emplace_back([&, hand] {
      for (int i = hand; i < count; i += kHands) {
        const float t = std::min(1.0f, (i + 1.0f) / static_cast<float>(count - still));
        at(t * t * t * (10.0f + t * (6.0f * t - 15.0f)), out.data() + i * kPicture);
      }
    });
    hands.clear();  // when all are done
    return out;
  }

  /// The picture this far along, from 0 to 1.
  void at(float t, std::uint8_t* rgb) const {
    for (int y = 0; y < kSide; ++y) {
      const Row there(there_, y), back(back_, y);
      for (int x = 0; x < kSide; ++x, rgb += 3) {
        float a[3], b[3], fx, fy;
        back.at(x, fx, fy), look(from_, x + t * fx, y + t * fy, a);
        there.at(x, fx, fy), look(to_, x + (1.0f - t) * fx, y + (1.0f - t) * fy, b);
        for (int c = 0; c < 3; ++c) rgb[c] = static_cast<std::uint8_t>(a[c] + t * (b[c] - a[c]) + 0.5f);
      }
    }
  }

 private:
  static constexpr int kShrink = 4;
  static constexpr int kWarps = 4, kRounds = 40;
  // How much a part goes where the parts around it go. Less of it and a face tears, more and it stays behind.
  static constexpr float kStiff = 100.0f;

  struct Picture {
    int side = 0;
    std::vector<float> rgb;  // one channel after the other
  };
  struct Flow {
    int side = 0;
    std::vector<float> x, y;
    explicit Flow(int n = 0) : side(n), x(static_cast<std::size_t>(n) * n), y(x.size()) {}
  };

  /// One row of a flow, seen from the full picture.
  struct Row {
    Row(const Flow& f, int y) : flow(f) {
      const float v = std::clamp((y + 0.5f) / kShrink - 0.5f, 0.0f, f.side - 1.0f);
      top = std::min(static_cast<int>(v), f.side - 2), down = v - top;
    }
    void at(int x, float& fx, float& fy) const {
      const float u = std::clamp((x + 0.5f) / kShrink - 0.5f, 0.0f, flow.side - 1.0f);
      const int left = std::min(static_cast<int>(u), flow.side - 2), i = top * flow.side + left, j = i + flow.side;
      const float right = u - left;
      const auto of = [&](const std::vector<float>& p) {
        const float above = p[i] + right * (p[i + 1] - p[i]), below = p[j] + right * (p[j + 1] - p[j]);
        return kShrink * (above + down * (below - above));
      };
      fx = of(flow.x), fy = of(flow.y);
    }
    const Flow& flow;
    int top;
    float down;
  };

  static void look(const std::uint8_t* rgb, float x, float y, float* out) {
    x = std::clamp(x, 0.0f, kSide - 1.001f), y = std::clamp(y, 0.0f, kSide - 1.001f);
    const int i = static_cast<int>(x), j = static_cast<int>(y);
    const float u = x - i, v = y - j;
    const std::uint8_t *a = rgb + (j * kSide + i) * 3, *b = a + kSide * 3;
    for (int c = 0; c < 3; ++c) {
      const float above = a[c] + u * (a[c + 3] - a[c]), below = b[c] + u * (b[c + 3] - b[c]);
      out[c] = above + v * (below - above);
    }
  }

  static Picture shrunk(const std::uint8_t* rgb) {
    Picture out{kSide / kShrink, {}};
    const int n = out.side;
    out.rgb.resize(static_cast<std::size_t>(3) * n * n);
    for (int y = 0; y < kSide; ++y)
      for (int x = 0; x < kSide; ++x)
        for (int c = 0; c < 3; ++c)
          out.rgb[(c * n + y / kShrink) * n + x / kShrink] += rgb[(y * kSide + x) * 3 + c] * (1.0f / (kShrink * kShrink));
    return out;
  }

  static void level(Picture& a, Picture& b) {
    double sum = 0.0, squares = 0.0;
    for (const float v : b.rgb) sum += v, squares += double(v) * v;
    const double n = static_cast<double>(b.rgb.size()), mean = sum / n;
    const float scale = static_cast<float>(55.0 / std::max(12.0, std::sqrt(std::max(0.0, squares / n - mean * mean))));
    for (auto* p : {&a, &b})
      for (float& v : p->rgb) v *= scale;
  }

  static Picture half(const Picture& in) {
    const int n = in.side / 2;
    Picture out{n, std::vector<float>(static_cast<std::size_t>(3) * n * n)};
    for (int c = 0; c < 3; ++c)
      for (int y = 0; y < n; ++y)
        for (int x = 0; x < n; ++x) {
          const float* p = in.rgb.data() + (c * in.side + 2 * y) * in.side + 2 * x;
          out.rgb[(c * n + y) * n + x] = 0.25f * (p[0] + p[1] + p[in.side] + p[in.side + 1]);
        }
    return out;
  }

  static Flow twice(const Flow& in) {
    Flow out(in.side * 2);
    for (int y = 0; y < out.side; ++y)
      for (int x = 0; x < out.side; ++x) {
        const float u = std::clamp((x + 0.5f) / 2 - 0.5f, 0.0f, in.side - 1.0f), v = std::clamp((y + 0.5f) / 2 - 0.5f, 0.0f, in.side - 1.0f);
        const int i = std::min(static_cast<int>(u), in.side - 2), j = std::min(static_cast<int>(v), in.side - 2), at = j * in.side + i;
        const float r = u - i, d = v - j;
        const auto of = [&](const std::vector<float>& p) {
          const float above = p[at] + r * (p[at + 1] - p[at]), below = p[at + in.side] + r * (p[at + in.side + 1] - p[at + in.side]);
          return 2.0f * (above + d * (below - above));
        };
        out.x[y * out.side + x] = of(in.x), out.y[y * out.side + x] = of(in.y);
      }
    return out;
  }

  /// Each value and the four around it, the middle one counting four times.
  static void smooth(const std::vector<float>& in, std::vector<float>& out, int n) {
    for (int y = 0; y < n; ++y) {
      const float *mid = in.data() + y * n, *up = mid - (y ? n : 0), *down = mid + (y + 1 < n ? n : 0);
      float* to = out.data() + y * n;
      to[0] = 0.125f * (4 * mid[0] + up[0] + down[0] + mid[0] + mid[1]);
      for (int x = 1; x + 1 < n; ++x) to[x] = 0.125f * (4 * mid[x] + up[x] + down[x] + mid[x - 1] + mid[x + 1]);
      to[n - 1] = 0.125f * (4 * mid[n - 1] + up[n - 1] + down[n - 1] + mid[n - 2] + mid[n - 1]);
    }
  }

  /// Where in `b` each part of `a` is: first in a picture of 8 x 8, then in ever finer ones.
  static Flow follow(const std::vector<Picture>& a, const std::vector<Picture>& b) {
    Flow f(a.back().side);
    for (std::size_t level = a.size(); level-- > 0;) {
      if (f.side != a[level].side) f = twice(f);
      for (int i = 0; i < kWarps; ++i) refine(a[level], b[level], f);
    }
    return f;
  }

  static void refine(const Picture& a, const Picture& b, Flow& f) {
    const int n = a.side, size = n * n;
    std::vector<float> seen(static_cast<std::size_t>(3) * size);  // `b` as far as it is followed
    for (int y = 0; y < n; ++y)
      for (int x = 0; x < n; ++x) {
        const int k = y * n + x;
        const float u = std::clamp(x + f.x[k], 0.0f, n - 1.001f), v = std::clamp(y + f.y[k], 0.0f, n - 1.001f);
        const int i = static_cast<int>(u), j = static_cast<int>(v);
        for (int c = 0; c < 3; ++c) {
          const float* p = b.rgb.data() + (c * n + j) * n + i;
          const float above = p[0] + (u - i) * (p[1] - p[0]), below = p[n] + (u - i) * (p[n + 1] - p[n]);
          seen[c * size + k] = above + (v - j) * (below - above);
        }
      }
    std::vector<float> xx(size), yy(size), xy(size), to_x(size), to_y(size), once(size), mx(size), my(size);
    for (int y = 0; y < n; ++y)
      for (int x = 0; x < n; ++x) {
        const int k = y * n + x, l = x ? k - 1 : k, r = x + 1 < n ? k + 1 : k, u = y ? k - n : k, d = y + 1 < n ? k + n : k;
        float sxx = 0, syy = 0, sxy = 0, ex = 0, ey = 0, off = 25.0f;
        for (int c = 0; c < 3; ++c) {
          const float *p = a.rgb.data() + c * size, *q = seen.data() + c * size;
          const float gx = 0.25f * (p[r] + q[r] - p[l] - q[l]), gy = 0.25f * (p[d] + q[d] - p[u] - q[u]), e = q[k] - p[k];
          sxx += gx * gx, syy += gy * gy, sxy += gx * gy, ex += gx * e, ey += gy * e, off += e * e;
        }
        const float w = 1.0f / std::sqrt(off);  // what is only in one of the two counts for little
        const float axx = sxx * w + kStiff, ayy = syy * w + kStiff, axy = sxy * w, det = 1.0f / (axx * ayy - axy * axy);
        const float bx = (axx - kStiff) * f.x[k] + axy * f.y[k] - ex * w, by = (ayy - kStiff) * f.y[k] + axy * f.x[k] - ey * w;
        xx[k] = kStiff * ayy * det, yy[k] = kStiff * axx * det, xy[k] = -kStiff * axy * det;
        to_x[k] = (ayy * bx - axy * by) * det, to_y[k] = (axx * by - axy * bx) * det;
      }
    for (int round = 0; round < kRounds; ++round) {
      smooth(f.x, once, n), smooth(once, mx, n);
      smooth(f.y, once, n), smooth(once, my, n);
      for (int k = 0; k < size; ++k) {
        f.x[k] = to_x[k] + xx[k] * mx[k] + xy[k] * my[k];
        f.y[k] = to_y[k] + yy[k] * my[k] + xy[k] * mx[k];
      }
    }
  }

  const std::uint8_t *from_, *to_;
  Flow there_, back_;
};

/// The pictures of a way, worked out while something else is made.
class WayAhead {
 public:
  void begin(std::vector<std::uint8_t> from, std::vector<std::uint8_t> to, int count, int still) {
    pictures_ = {};  // waits for one that is still at work
    from_ = std::move(from), to_ = std::move(to);
    pictures_ = std::async(std::launch::async, [a = from_.data(), b = to_.data(), count, still] {
      return WayBetween(a, b).pictures(count, still);
    });
  }

  /// Those begun, if they are of this way, though there may be fewer: she is there then. Else they are made now.
  [[nodiscard]] std::vector<std::uint8_t> take(const std::uint8_t* from, const std::uint8_t* to, int count, int still) {
    if (pictures_.valid() && std::equal(from_.begin(), from_.end(), from) && std::equal(to_.begin(), to_.end(), to)) {
      return pictures_.get();
    }
    return WayBetween(from, to).pictures(count, still);
  }

 private:
  std::vector<std::uint8_t> from_, to_;
  std::future<std::vector<std::uint8_t>> pictures_;  // reads the two above, so it ends first
};

}  // namespace glitter
