#pragma once

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <vector>

namespace glitter {

/// Brings every frame of a filmed clip onto the tones of the portrait it was filmed from.
///
/// A video model's renders differ in exposure and contrast (a clip's return to the portrait comes
/// out darker than its performance), which plays as the light in the room changing. Each frame
/// gets one gain and offset per channel, fitted over the 16x16 blocks that have not moved since
/// the portrait: flat in both and near the same level, or the same structure in both. What has
/// moved takes the same correction, so a hand passing through does not dim the room. A frame with
/// too little standing still, or a fit no exposure change explains, keeps the correction of the
/// frame before it.
///
/// `frames` is `count` RGB24 frames of `width` x `height`; `portrait` is one such frame.
inline void match_clip_tone(std::uint8_t* frames, int count, int width, int height,
                            const std::uint8_t* portrait) {
  constexpr int kBlock = 16;
  constexpr float kFlat = 6.0f;          // a block whose grey varies less than this has no structure
  constexpr float kSameLevel = 40.0f;     // no change of exposure moves a flat block's grey further
  constexpr float kSameStructure = 0.8f;  // correlation of a block with the portrait's
  constexpr float kKeep = 0.7f;           // share of still blocks a fit keeps, closest first
  constexpr float kMinGain = 0.75f, kMaxGain = 1.35f;
  const int bx = width / kBlock, by = height / kBlock, blocks = bx * by;
  if (count <= 0 || blocks < 16) return;
  const std::size_t frame_bytes = static_cast<std::size_t>(width) * height * 3;

  struct Block {
    std::array<float, 3> mean{};
    float grey_mean = 0, grey_dev = 0;
  };
  // Channel means and grey spread of each block; with `against`, also its correlation with that
  // frame's block.
  const auto measure = [&](const std::uint8_t* rgb, const std::uint8_t* against,
                           const std::vector<Block>* against_blocks, std::vector<Block>& out,
                           std::vector<float>* corr) {
    out.assign(blocks, {});
    for (int b = 0; b < blocks; ++b) {
      const int x0 = (b % bx) * kBlock, y0 = (b / bx) * kBlock;
      double sum[3] = {0, 0, 0}, g1 = 0, g2 = 0, cross = 0;
      for (int y = y0; y < y0 + kBlock; ++y) {
        const std::size_t row = (static_cast<std::size_t>(y) * width + x0) * 3;
        for (int x = 0; x < kBlock * 3; x += 3) {
          const std::uint8_t* p = rgb + row + x;
          sum[0] += p[0], sum[1] += p[1], sum[2] += p[2];
          const double g = (p[0] + p[1] + p[2]) / 3.0;
          g1 += g, g2 += g * g;
          if (against) {
            const std::uint8_t* q = against + row + x;
            cross += g * ((q[0] + q[1] + q[2]) / 3.0);
          }
        }
      }
      constexpr double n = kBlock * kBlock;
      Block& o = out[b];
      for (int c = 0; c < 3; ++c) o.mean[c] = static_cast<float>(sum[c] / n);
      o.grey_mean = static_cast<float>(g1 / n);
      o.grey_dev = static_cast<float>(std::sqrt(std::max(0.0, g2 / n - (g1 / n) * (g1 / n))));
      if (corr) {
        const Block& h = (*against_blocks)[b];
        (*corr)[b] = static_cast<float>((cross / n - (g1 / n) * h.grey_mean) /
                                        std::max(1e-3f, o.grey_dev * h.grey_dev));
      }
    }
  };

  std::vector<Block> home, now;
  measure(portrait, nullptr, nullptr, home, nullptr);
  std::vector<float> corr(blocks), xs, ys, miss;
  std::vector<int> still;
  std::array<std::array<float, 2>, 3> tone{{{1, 0}, {1, 0}, {1, 0}}};  // gain, offset per channel

  for (int f = 0; f < count; ++f) {
    std::uint8_t* frame = frames + static_cast<std::size_t>(f) * frame_bytes;
    measure(frame, portrait, &home, now, &corr);
    still.clear();
    for (int b = 0; b < blocks; ++b) {
      const bool flat = now[b].grey_dev < kFlat && home[b].grey_dev < kFlat &&
                        std::fabs(now[b].grey_mean - home[b].grey_mean) < kSameLevel;
      if (flat || corr[b] > kSameStructure) {
        still.push_back(b);
      }
    }
    auto fitted = tone;
    bool ok = static_cast<int>(still.size()) >= std::max(8, blocks / 10);
    for (int c = 0; c < 3 && ok; ++c) {
      xs.clear(), ys.clear();
      for (const int b : still) xs.push_back(now[b].mean[c]), ys.push_back(home[b].mean[c]);
      float gain = 1, offset = 0;
      // Least squares, twice more over the blocks the fit before explained best: a block where
      // something moved across a flat background falls out.
      for (int round = 0; round < 3 && ok; ++round) {
        double sx = 0, sy = 0, sxx = 0, sxy = 0;
        for (std::size_t i = 0; i < xs.size(); ++i) {
          sx += xs[i], sy += ys[i], sxx += xs[i] * xs[i], sxy += xs[i] * ys[i];
        }
        const double n = static_cast<double>(xs.size());
        const double spread = sxx - sx * sx / n;
        if (xs.size() < 4 || spread < n) {  // nothing to tell gain from offset
          ok = false;
          break;
        }
        gain = static_cast<float>((sxy - sx * sy / n) / spread);
        offset = static_cast<float>((sy - gain * sx) / n);
        if (round == 2) break;
        miss.resize(xs.size());
        for (std::size_t i = 0; i < xs.size(); ++i) miss[i] = std::fabs(gain * xs[i] + offset - ys[i]);
        auto sorted = miss;
        const std::size_t cut = static_cast<std::size_t>(kKeep * (sorted.size() - 1));
        std::nth_element(sorted.begin(), sorted.begin() + cut, sorted.end());
        std::size_t kept = 0;
        for (std::size_t i = 0; i < xs.size(); ++i) {
          if (miss[i] <= sorted[cut]) xs[kept] = xs[i], ys[kept] = ys[i], ++kept;
        }
        xs.resize(kept), ys.resize(kept);
      }
      ok = ok && gain >= kMinGain && gain <= kMaxGain;
      fitted[c] = {gain, offset};
    }
    if (ok) tone = fitted;

    std::array<std::array<std::uint8_t, 256>, 3> lut;
    for (int c = 0; c < 3; ++c) {
      for (int v = 0; v < 256; ++v) {
        lut[c][v] = static_cast<std::uint8_t>(
            std::clamp(std::lround(tone[c][0] * v + tone[c][1]), 0L, 255L));
      }
    }
    for (std::size_t p = 0; p < frame_bytes; p += 3) {
      frame[p] = lut[0][frame[p]], frame[p + 1] = lut[1][frame[p + 1]], frame[p + 2] = lut[2][frame[p + 2]];
    }
  }
}

}  // namespace glitter
