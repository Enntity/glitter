#pragma once

#include <algorithm>
#include <array>
#include <atomic>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <thread>
#include <vector>

namespace glitter {

/// Runs `work(frame)` for every frame of a clip, on several cores at once.
template <typename Work>
void each_frame(int count, const Work& work) {
  const int cores = static_cast<int>(std::thread::hardware_concurrency()) / 2;
  std::atomic<int> next{0};
  const auto run = [&] {
    for (int f; (f = next++) < count;) work(f);
  };
  std::vector<std::thread> others;
  for (int i = 1; i < std::min({cores, count, 8}); ++i) others.emplace_back(run);
  run();
  for (auto& t : others) t.join();
}

/// Brings every frame of a filmed clip onto the tones of the portrait it was filmed from.
///
/// A video model's renders differ in exposure and contrast (a clip's return to the portrait comes
/// out darker than its performance), which plays as the light in the room changing. Each frame
/// gets one gain, and an offset per channel, fitted over the 16x16 blocks that have not moved since
/// the portrait: flat in both and near the same level, or the same structure in both. The gain is
/// shared because a dark wall and dark clothes say little about it: were each channel to have its
/// own, their small errors would turn a bright face green or yellow for a frame. What has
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

  std::vector<Block> home;
  measure(portrait, nullptr, nullptr, home, nullptr);
  struct Fit {
    std::array<std::array<float, 2>, 3> tone{{{1, 0}, {1, 0}, {1, 0}}};  // gain, offset per channel
    bool ok = false;
  };
  std::vector<Fit> fits(count);

  each_frame(count, [&](int f) {
    std::vector<Block> now;
    std::vector<float> corr(blocks), miss;
    std::vector<int> still;
    measure(frames + static_cast<std::size_t>(f) * frame_bytes, portrait, &home, now, &corr);
    for (int b = 0; b < blocks; ++b) {
      const bool flat = now[b].grey_dev < kFlat && home[b].grey_dev < kFlat &&
                        std::fabs(now[b].grey_mean - home[b].grey_mean) < kSameLevel;
      if (flat || corr[b] > kSameStructure) {
        still.push_back(b);
      }
    }
    auto& fitted = fits[f].tone;
    bool ok = static_cast<int>(still.size()) >= std::max(8, blocks / 10);
    float gain = 1;
    // Least squares, twice more over the blocks the fit before explained best: a block where
    // something moved across a flat background falls out.
    for (int round = 0; round < 3 && ok; ++round) {
      const double n = static_cast<double>(still.size());
      double spread = 0, along = 0;
      std::array<double, 3> from{}, to{};
      for (int c = 0; c < 3; ++c) {
        for (const int b : still) from[c] += now[b].mean[c] / n, to[c] += home[b].mean[c] / n;
        for (const int b : still) {
          const double x = now[b].mean[c] - from[c];
          spread += x * x, along += x * (home[b].mean[c] - to[c]);
        }
      }
      if (still.size() < 4 || spread < 3 * n) {  // nothing to tell gain from offset
        ok = false;
        break;
      }
      gain = static_cast<float>(along / spread);
      for (int c = 0; c < 3; ++c) fitted[c] = {gain, static_cast<float>(to[c] - gain * from[c])};
      if (round == 2) break;
      miss.assign(still.size(), 0);
      for (std::size_t i = 0; i < still.size(); ++i) {
        for (int c = 0; c < 3; ++c) {
          miss[i] += std::fabs(gain * now[still[i]].mean[c] + fitted[c][1] - home[still[i]].mean[c]);
        }
      }
      auto sorted = miss;
      const std::size_t cut = static_cast<std::size_t>(kKeep * (sorted.size() - 1));
      std::nth_element(sorted.begin(), sorted.begin() + cut, sorted.end());
      std::size_t kept = 0;
      for (std::size_t i = 0; i < still.size(); ++i) {
        if (miss[i] <= sorted[cut]) still[kept++] = still[i];
      }
      still.resize(kept);
    }
    ok = ok && gain >= kMinGain && gain <= kMaxGain;
    fits[f].ok = ok;
  });
  for (int f = 0; f < count; ++f) {
    if (!fits[f].ok) fits[f].tone = f ? fits[f - 1].tone : Fit{}.tone;
  }
  // The middle one of the frames around: a cut stays where it is, and one odd fit does not flash.
  const auto steady = [&fits, count](int f, int c, int part) {
    std::array<float, 5> of{};
    for (int k = 0; k < 5; ++k) of[k] = fits[std::clamp(f + k - 2, 0, count - 1)].tone[c][part];
    std::nth_element(of.begin(), of.begin() + 2, of.end());
    return of[2];
  };

  each_frame(count, [&](int f) {
    std::uint8_t* frame = frames + static_cast<std::size_t>(f) * frame_bytes;
    std::array<std::array<std::uint8_t, 256>, 3> lut;
    for (int c = 0; c < 3; ++c) {
      const float gain = steady(f, c, 0), offset = steady(f, c, 1);
      for (int v = 0; v < 256; ++v) {
        lut[c][v] = static_cast<std::uint8_t>(
            std::clamp(std::lround(gain * v + offset), 0L, 255L));
      }
    }
    for (std::size_t p = 0; p < frame_bytes; p += 3) {
      frame[p] = lut[0][frame[p]], frame[p + 1] = lut[1][frame[p + 1]], frame[p + 2] = lut[2][frame[p + 2]];
    }
  });
}

/// Keeps the face the colour it has in the portrait. What stands still says nothing about skin,
/// which a video model lets drift to grey, pink or yellow within a clip. The colour a face centres
/// on is followed from frame to frame, and pixels near it are shifted by what it strayed. Their
/// brightness stays, and so does every other colour. The colour in the upper corners of the portrait
/// is the backdrop's, and no skin, however warm a wall may be.
inline void match_skin_tone(std::uint8_t* frames, int count, int width, int height,
                            const std::uint8_t* portrait) {
  using Colour = std::array<float, 2>;     // blue and red difference
  constexpr float kNear = 7.0f;            // how far around the centre a colour still counts for it
  constexpr float kShift = 9.0f;           // and is shifted with it
  constexpr float kWall = 4.0f;            // how far around the backdrop's colour nothing is taken for skin
  constexpr float kLost = 16.0f;           // further than any drift: something else fills the view
  constexpr int kSmooth = 3;               // frames to either side, so the shift does not flicker
  if (count <= 0 || width < 64 || height < 64) return;
  const std::size_t frame_bytes = static_cast<std::size_t>(width) * height * 3;
  const auto split = [](const std::uint8_t* p, float& y) {
    y = 0.299f * p[0] + 0.587f * p[1] + 0.114f * p[2];
    return Colour{0.564f * (p[2] - y), 0.713f * (p[0] - y)};
  };
  // Darker than this is hair, a pupil or a shadow, which says little about colour. Half the light on the
  // face is enough for one that is dark itself.
  float dark = 35.0f;
  const auto middle = [](std::vector<float> of) {
    std::nth_element(of.begin(), of.begin() + of.size() / 2, of.end());
    return of[of.size() / 2];
  };
  Colour wall{};
  {
    std::vector<float> blue, red;
    for (int y = 0; y < height / 8; y += 2) {
      for (int x = 0; x < width / 5; x += 2) {
        for (const int at : {x, width - 1 - x}) {
          float light = 0;
          const Colour c = split(portrait + (static_cast<std::size_t>(y) * width + at) * 3, light);
          blue.push_back(c[0]), red.push_back(c[1]);
        }
      }
    }
    wall = {middle(blue), middle(red)};
  }
  const auto near = [](const Colour& c, const Colour& at, float how) {
    const float db = c[0] - at[0], dr = c[1] - at[1];
    return std::exp(-(db * db + dr * dr) / (2 * how * how));
  };
  // The centre of the colours around `at`, within the given part of a frame.
  const auto centre = [&](const std::uint8_t* rgb, float x0, float x1, float y0, float y1, Colour& at) {
    std::vector<Colour> seen;
    for (int y = static_cast<int>(height * y0); y < static_cast<int>(height * y1); y += 2) {
      for (int x = static_cast<int>(width * x0); x < static_cast<int>(width * x1); x += 2) {
        float light = 0;
        const Colour c = split(rgb + (static_cast<std::size_t>(y) * width + x) * 3, light);
        if (light > dark) seen.push_back(c);
      }
    }
    for (int round = 0; round < 6; ++round) {
      double total = 0, blue = 0, red = 0;
      for (const Colour& c : seen) {
        const double w = near(c, at, kNear) * (1 - near(c, wall, kWall));
        total += w, blue += w * c[0], red += w * c[1];
      }
      if (total < seen.size() * 0.05 || total < 50) return false;
      at = {static_cast<float>(blue / total), static_cast<float>(red / total)};
    }
    return true;
  };

  // Start from the middle colour of the middle of the portrait's face.
  Colour home{};
  {
    std::vector<Colour> face;
    std::vector<float> lights, blue, red;
    for (int y = height * 22 / 100; y < height * 55 / 100; y += 2) {
      for (int x = width * 38 / 100; x < width * 62 / 100; x += 2) {
        face.push_back(split(portrait + (static_cast<std::size_t>(y) * width + x) * 3, lights.emplace_back()));
      }
    }
    dark = std::clamp(middle(lights) / 2, 4.0f, dark);
    for (std::size_t i = 0; i < face.size(); ++i) {
      if (lights[i] > dark) blue.push_back(face[i][0]), red.push_back(face[i][1]);
    }
    if (blue.empty()) return;
    home = {middle(blue), middle(red)};
    if (!centre(portrait, 0.38f, 0.62f, 0.22f, 0.55f, home)) return;
  }
  std::vector<Colour> track(count);
  Colour at = home;
  for (int f = 0; f < count; ++f) {
    Colour found = at;
    if (centre(frames + f * frame_bytes, 0.28f, 0.72f, 0.15f, 0.65f, found) &&
        std::hypot(found[0] - home[0], found[1] - home[1]) < kLost) {
      at = found;
    }
    track[f] = at;
  }
  each_frame(count, [&](int f) {
    Colour now{};
    for (int k = -kSmooth; k <= kSmooth; ++k) {
      const Colour& c = track[std::clamp(f + k, 0, count - 1)];
      now[0] += c[0] / (2 * kSmooth + 1), now[1] += c[1] / (2 * kSmooth + 1);
    }
    const float blue = home[0] - now[0], red = home[1] - now[1];
    if (std::hypot(blue, red) < 0.5f) return;
    std::vector<float> weight(256 * 256);  // of a colour difference, each from -128 to 127
    for (int b = 0; b < 256; ++b) {
      for (int r = 0; r < 256; ++r) {
        const Colour c{b - 128.0f, r - 128.0f};
        weight[b * 256 + r] = near(c, now, kShift) * (1 - near(c, wall, kWall));
      }
    }
    std::uint8_t* frame = frames + f * frame_bytes;
    for (std::size_t i = 0; i < frame_bytes; i += 3) {
      std::uint8_t* p = frame + i;
      float light = 0;
      const Colour c = split(p, light);
      const int bin = (static_cast<int>(std::lround(c[0])) + 128) * 256 + static_cast<int>(std::lround(c[1])) + 128;
      const float w = weight[bin] * std::clamp((light / dark - 0.57f) / 0.86f, 0.0f, 1.0f);
      const float db = w * blue / 0.564f, dr = w * red / 0.713f;
      const float dg = -(0.299f * dr + 0.114f * db) / 0.587f;
      p[0] = static_cast<std::uint8_t>(std::clamp(std::lround(p[0] + dr), 0L, 255L));
      p[1] = static_cast<std::uint8_t>(std::clamp(std::lround(p[1] + dg), 0L, 255L));
      p[2] = static_cast<std::uint8_t>(std::clamp(std::lround(p[2] + db), 0L, 255L));
    }
  });
}

}  // namespace glitter
