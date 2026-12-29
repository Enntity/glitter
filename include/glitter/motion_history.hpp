// SPDX-License-Identifier: Apache-2.0
#pragma once
#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <deque>
#include <utility>
#include <vector>

namespace glitter {

/// Mean change between two RGB pictures in levels of 255, on every fifth green pixel.
inline double picture_change(const std::byte* a, const std::byte* b, std::size_t bytes) {
  std::uint64_t sum = 0, n = 0;
  for (std::size_t i = 1; i < bytes; i += 15, ++n) sum += std::abs(int(a[i]) - int(b[i]));
  return n ? double(sum) / double(n) : 0.0;
}

/// How much one picture varies, in the same levels and pixels. The same move changes a bright cartoon by twice as
/// many levels as a face in a dim room, so what counts as a jump is a share of this. Never less than a
/// foggy picture has, or its noise would be a jump.
inline double picture_contrast(const std::byte* a, std::size_t bytes) {
  double sum = 0, squares = 0, n = 0;
  for (std::size_t i = 1; i < bytes; i += 15, ++n) sum += int(a[i]), squares += double(int(a[i])) * int(a[i]);
  return n ? std::max(24.0, std::sqrt(std::max(0.0, squares / n - (sum / n) * (sum / n)))) : 24.0;
}

// The render cursor may be an entire block ahead of the published video.
// Keep only frames committed to the ordered output, including partial blocks.
class MotionHistory {
 public:
  static constexpr std::size_t window = 9;
  static constexpr std::size_t reach = 72;  // a full speech queue can go unshown
  // Let FlashHead finish the last mouth shape before handing a generated
  // clip back to the silent renderer. The already-rendered block has zero
  // PCM after the final samples. This never extends an onset or a live word.
  static constexpr int closing_frames(int voiced, int block) {
    return std::min(block, std::max(int(window), voiced + 3));
  }

  // Quiet blocks in which she comes home after a line of which `shown` frames were seen, if that is known. A line
  // that barely began leaves her far from home. One nobody saw leaves her on the way she was on, with `before` to go.
  static constexpr int blocks_home(int shown, int block, int before) {
    return shown == 0 ? before : shown > 0 && shown < block ? 3 : 2;
  }

  explicit MotionHistory(std::size_t bytes) : bytes_(bytes) {}

  void clear() { frames_.clear(), since_action_ = 0; }
  std::size_t size() const { return frames_.size(); }
  // Frames after the last one of a gesture. Whoever joins an earlier frame leaves the gesture whole.
  int since_action() const { return int(since_action_); }

  bool append(const std::byte* rgb, std::size_t len, bool native_tail, bool action = false) {
    const auto count = len / bytes_;
    since_action_ = action ? 0 : since_action_ + count;
    for (auto i = count - std::min(count, window + reach); i < count; ++i) {
      if (frames_.size() == window + reach) frames_.pop_front();
      auto& frame = frames_.emplace_back(bytes_);
      std::memcpy(frame.data(), rgb + i * bytes_, bytes_);
    }
    // A short final block has no independent nine-frame native prefix.
    return count && (!native_tail || count < window);
  }

  bool pack(std::vector<std::uint8_t>& out) const {
    if (frames_.empty()) return false;
    out.resize(window * bytes_);
    for (std::size_t i = 0; i < window; ++i) {
      const auto at = frames_.size() + i;
      std::memcpy(out.data() + i * bytes_, frames_[at > window ? at - window : 0].data(), bytes_);
    }
    return true;
  }

  // Change from the last frame. Beside the contrast of the picture, a good join stays below `jump` and a
  // visible one above it.
  static constexpr double jump = 0.15;
  double step(const std::byte* next) const {
    return frames_.empty() ? 0.0 : picture_change(reinterpret_cast<const std::byte*>(frames_.back().data()), next, bytes_);
  }

  // The largest such change from the last frame to the end of a block. She can snap in the middle of one.
  double largest_step(const std::byte* rgb, std::size_t count) const {
    double most = count ? step(rgb) : 0.0;
    for (std::size_t i = 1; i < count; ++i) most = std::max(most, picture_change(rgb + (i - 1) * bytes_, rgb + i * bytes_, bytes_));
    return most;
  }

  // Whether she jumps on the way into a block or within it. In front of a busy place even another face is a small part of
  // the contrast. But it comes from one picture to the next, and a move takes several.
  bool snaps(const std::byte* rgb, std::size_t count) const {
    if (frames_.empty()) return false;
    const auto* last = reinterpret_cast<const std::byte*>(frames_.back().data());
    const double most = jump * picture_contrast(last, bytes_);
    double before = frames_.size() > 1 ? picture_change(reinterpret_cast<const std::byte*>(frames_[frames_.size() - 2].data()), last, bytes_) : 0.0;
    double now = count ? step(rgb) : 0.0;
    for (std::size_t i = 1; i < count; ++i) {
      const double next = picture_change(rgb + (i - 1) * bytes_, rgb + i * bytes_, bytes_);
      if (now > most || (now > most / 3 && now > 3 * std::max(before, next))) return true;
      before = std::exchange(now, next);
    }
    return now > most;
  }

  // Two renders of one moment differ a little in their light, here lighter and there darker, and that shows when one
  // takes over from the other. A block begins in the light of the last frame, and softly turns to its own.
  void carry_light(std::byte* rgb, std::size_t count) const {
    if (frames_.empty() || !count) return;
    constexpr int cells = 8, most = 12;  // levels. What differs by more has moved
    const int side = int(std::lround(std::sqrt(double(bytes_ / 3)))), cell = side / cells;
    const auto* last = frames_.back().data();
    std::array<float, cells * cells * 3> light{};
    for (int y = 0; y < side; ++y)
      for (int x = 0; x < side; x += cell) {
        const auto at = (std::size_t(y) * side + x) * 3;
        int sum[3]{};
        for (int i = 0; i < cell * 3; i += 3)
          for (int c = 0; c < 3; ++c) sum[c] += std::clamp(int(last[at + i + c]) - int(rgb[at + i + c]), -most, most);
        for (int c = 0; c < 3; ++c) light[(y / cell * cells + x / cell) * 3 + c] += float(sum[c]) / float(cell * cell);
      }
    std::vector<int> from(side);  // between the middles of two cells
    std::vector<float> part(side);
    for (int i = 0; i < side; ++i) {
      const float v = std::clamp((float(i) + 0.5f) / float(cell) - 0.5f, 0.0f, cells - 1.0f);
      from[i] = std::min(int(v), cells - 2), part[i] = v - float(from[i]);
    }
    std::vector<std::int16_t> more(bytes_);  // in 1/64 of a level
    for (int y = 0; y < side; ++y) {
      std::array<float, cells * 3> row;
      for (int i = 0; i < cells * 3; ++i) {
        const float above = light[from[y] * cells * 3 + i];
        row[i] = above + part[y] * (light[(from[y] + 1) * cells * 3 + i] - above);
      }
      auto* to = more.data() + std::size_t(y) * side * 3;
      for (int x = 0; x < side; ++x)
        for (int c = 0; c < 3; ++c) {
          const float a = row[from[x] * 3 + c];
          *to++ = std::int16_t(64.0f * (a + part[x] * (row[from[x] * 3 + 3 + c] - a)));
        }
    }
    for (std::size_t n = 0; n < count; ++n) {
      const float t = float(n) / float(count);
      const int left = int(std::lround(64.0f * (1.0f - t * t * (3.0f - 2.0f * t))));
      auto* to = reinterpret_cast<std::uint8_t*>(rgb) + n * bytes_;
      const auto* by = more.data();
      for (std::size_t i = 0, all = more.size(); i < all; ++i)
        to[i] = std::uint8_t(std::clamp(int(to[i]) + ((by[i] * left + 2048) >> 12), 0, 255));
    }
  }

  // Whether a film leaves its first picture with a jump. She is at rest there, so it never means a quick move, but
  // that the film goes on with her face larger or somewhere else.
  bool leaps(const std::byte* film, std::size_t count) const {
    return count > 1 && picture_change(film, film + bytes_, bytes_) > jump * picture_contrast(film, bytes_);
  }

  // Whether a film cuts to another picture somewhere, or melts into it within a frame or two, instead
  // of moving there. Over 116 films of six avatars the liveliest gesture changed by 0.53 of its picture's
  // contrast in that time. After its end she is as at its start.
  bool cuts(const std::byte* film, std::size_t count) const {
    if (leaps(film, count)) return true;
    const double most = count ? 0.6 * picture_contrast(film, bytes_) : 0.0;
    for (std::size_t i = 2; i <= count; ++i)
      if (picture_change(film + (i - 2) * bytes_, film + i % count * bytes_, bytes_) > most) return true;
    return false;
  }

  // Join an earlier frame. The caller must drop as many unplayed frames.
  // They go to `taken` in playing order when it is given.
  int rewind(int count, std::vector<std::byte>* taken = nullptr) {
    const auto spare = frames_.size() - std::min(frames_.size(), window);
    const auto n = std::min(spare, std::size_t(std::max(count, 0)));
    if (taken) taken->resize(n * bytes_);
    for (auto i = n; i-- > 0; frames_.pop_back())
      if (taken) std::memcpy(taken->data() + i * bytes_, frames_.back().data(), bytes_);
    since_action_ -= std::min(since_action_, n);
    return int(n);
  }

  // Join the first of the last `count` frames that a clip starting with `picture` can follow. The caller
  // must drop as many unplayed frames as this returns. -1: there is none.
  int rewind_to(const std::byte* picture, int count) {
    const double alike = 0.1 * picture_contrast(picture, bytes_);
    const auto spare = std::min(frames_.size() - std::min(frames_.size(), window), since_action_);
    for (int n = std::min(int(spare), std::max(count, 0)); n >= 0 && !frames_.empty(); --n)
      if (picture_change(reinterpret_cast<const std::byte*>(frames_[frames_.size() - 1 - std::size_t(n)].data()), picture, bytes_) < alike)
        return rewind(n);
    return -1;
  }

 private:
  std::size_t bytes_;
  std::deque<std::vector<std::uint8_t>> frames_;
  std::size_t since_action_ = 0;
};

// Compare the face and shoulders at the entry to each complete rest block.
// On a tie preserve forward playback. Never seek within a gesture.
inline int closest_rest_entry(const std::uint8_t* prev, const std::uint8_t* rgb,
                              int width, int height, int frames, int count, int cursor) {
  if (!prev || !rgb || count < 2) return cursor;
  std::uint64_t best = UINT64_MAX;
  int choice = cursor;
  for (int k = 0; k < count; ++k) {
    const int idx = (cursor + k) % count;
    const auto* first = rgb + std::size_t(idx) * frames * width * height * 3;
    std::uint64_t cost = 0;
    for (int y = height / 8; y < 7 * height / 8; y += 6)
      for (int x = width / 6; x < 5 * width / 6; x += 6) {
        const int p = (y * width + x) * 3;
        for (int c = 0; c < 3; ++c) {
          const int diff = int(first[p+c]) - int(prev[p+c]);
          cost += diff * diff;
        }
      }
    if (cost < best) { best = cost; choice = idx; }
  }
  return choice;
}
}  // namespace glitter
