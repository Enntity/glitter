#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <vector>

#include "parakeet.hpp"

#define CHECK(cond)                                                                      \
  do {                                                                                   \
    if (!(cond)) {                                                                       \
      std::fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__, #cond);               \
      std::exit(1);                                                                      \
    }                                                                                    \
  } while (0)

int main() {
  constexpr int kSr = 16000;
  constexpr double kPi = 3.14159265358979323846;

  // 1. Steady baritone 130 Hz voiced signal -> accurate F0 median, high voicing, low range, dark brightness
  {
    std::vector<float> pcm(kSr * 2, 0.0f);
    for (int i = 0; i < static_cast<int>(pcm.size()); ++i) {
      const double t = static_cast<double>(i) / kSr;
      pcm[static_cast<std::size_t>(i)] =
          0.18f * static_cast<float>(std::sin(2.0 * kPi * 130.0 * t) +
                                     0.4 * std::sin(2.0 * kPi * 260.0 * t));
    }
    const auto p = glitter::analyze_speech_prosody(pcm.data(), pcm.size(), kSr,
                                                   "Just checking in on how the stack sounds.");
    CHECK(std::fabs(p.f0_median_hz - 130.0) < 3.5);
    CHECK(p.voicing_pct > 90.0);
    CHECK(p.f0_range_st < 1.0);
    CHECK(p.brightness_db < -12.0);
    CHECK(p.words_per_sec > 3.0 && p.words_per_sec < 5.0);
  }

  // 2. Rising English question contour (140 Hz -> 220 Hz in final 0.35s) -> positive f0_end_rise_st
  {
    const int n = static_cast<int>(kSr * 1.4);
    std::vector<float> pcm(static_cast<std::size_t>(n), 0.0f);
    double phase = 0.0;
    for (int i = 0; i < n; ++i) {
      const double t = static_cast<double>(i) / kSr;
      const double f0 = (t < 1.0) ? 140.0 : (140.0 + (t - 1.0) / 0.4 * 80.0);
      phase += 2.0 * kPi * f0 / kSr;
      pcm[static_cast<std::size_t>(i)] =
          0.15f * static_cast<float>(std::sin(phase) + 0.35 * std::sin(2.0 * phase));
    }
    const auto p = glitter::analyze_speech_prosody(pcm.data(), pcm.size(), kSr,
                                                   "Are you sure it took?");
    CHECK(p.f0_end_rise_st > 4.0);
    CHECK(p.f0_range_st > 3.5);
  }

  // 3. Unvoiced breathy whisper (white noise at -32 dBFS) -> very low voicing_pct, high spectral brightness
  {
    std::vector<float> pcm(kSr, 0.0f);
    std::uint32_t rng = 0x12345678u;
    for (auto& s : pcm) {
      rng = rng * 1664525u + 1013904223u;
      const float u = static_cast<float>((rng >> 8) & 0xFFFFFFu) / 8388608.0f - 1.0f;
      s = 0.04f * u;
    }
    const auto p = glitter::analyze_speech_prosody(pcm.data(), pcm.size(), kSr, "hey quiet");
    CHECK(p.voicing_pct < 15.0);
    CHECK(p.rms_db < -25.0);
    CHECK(p.brightness_db > -2.0);
  }

  // 4. Higher-formant bright/animated tone vs warm low tone -> brightness_db discriminates spectral lift
  {
    std::vector<float> bright_pcm(kSr, 0.0f);
    std::vector<float> dark_pcm(kSr, 0.0f);
    for (int i = 0; i < kSr; ++i) {
      const double t = static_cast<double>(i) / kSr;
      bright_pcm[static_cast<std::size_t>(i)] =
          0.15f * static_cast<float>(std::sin(2.0 * kPi * 220.0 * t) +
                                     0.7 * std::sin(2.0 * kPi * 2200.0 * t));
      dark_pcm[static_cast<std::size_t>(i)] =
          0.15f * static_cast<float>(std::sin(2.0 * kPi * 220.0 * t) +
                                     0.1 * std::sin(2.0 * kPi * 660.0 * t));
    }
    const auto pb = glitter::analyze_speech_prosody(bright_pcm.data(), bright_pcm.size(), kSr, "wow yes");
    const auto pd = glitter::analyze_speech_prosody(dark_pcm.data(), dark_pcm.size(), kSr, "okay sure");
    CHECK(pb.brightness_db > pd.brightness_db + 8.0);
  }

  std::printf("ALL PARAKEET PROSODY TESTS PASSED\n");
  return 0;
}
