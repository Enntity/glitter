#include "ltx23.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#ifndef _WIN32
#include <fcntl.h>
#include <sys/wait.h>
#include <unistd.h>
#endif

#include "glitter/audio_io.hpp"
#include "kernels_ltx23.hpp"

namespace glitter {

namespace {

constexpr double kPi = 3.14159265358979323846;

inline std::size_t align256(std::size_t x) { return (x + 255u) & ~std::size_t{255u}; }

struct Bump {
  std::byte* cur{nullptr};
  std::byte* end{nullptr};
  template <typename T>
  T* take(std::size_t n) {
    const std::size_t bytes = align256(n * sizeof(T));
    if (cur + bytes > end) return nullptr;
    auto* p = reinterpret_cast<T*>(cur);
    cur += bytes;
    return p;
  }
};

bool extract_num(std::string_view json, std::string_view key, double& out) {
  const std::string pat = "\"" + std::string(key) + "\":";
  const std::size_t pos = json.find(pat);
  if (pos == std::string_view::npos) return false;
  const char* p = json.data() + pos + pat.size();
  while (p < json.data() + json.size() && (*p == ' ' || *p == '\t')) ++p;
  char* end = nullptr;
  out = std::strtod(p, &end);
  return end != p;
}

#if GLITTER_HAS_CUDA
bool ltx23_fp8_attn_enabled() {
  static const bool enabled = []() {
    const char* e = std::getenv("GLITTER_LTX23_FP8_ATTN");
    if (e && e[0] == '0') return false;
    return true;
  }();
  return enabled;
}

bool ltx23_fp4_gate_enabled() {
  static const bool enabled = []() {
    const char* e = std::getenv("GLITTER_LTX23_FP4_GATE");
    if (e && e[0] == '1') return true;
    // Default OFF: quantizing the tiny [32, 4096] per-head attention gate to NVFP4 corrupts
    // fine eye/mouth attention gates; exact BF16 gate costs only +18 ms per 56f chunk!
    return false;
  }();
  return enabled;
}

inline float bf16_bits_to_f32(std::uint16_t h) {
  std::uint32_t u = static_cast<std::uint32_t>(h) << 16;
  float v = 0.0f;
  std::memcpy(&v, &u, 4);
  return v;
}

inline std::uint16_t f32_to_bf16_bits(float v) {
  std::uint32_t bits = 0;
  std::memcpy(&bits, &v, 4);
  return static_cast<std::uint16_t>((bits + 0x7FFFu + ((bits >> 16) & 1u)) >> 16);
}

// Exact PixArtAlphaCombinedTimestepSizeEmbeddings:
//   num_channels=256, flip_sin_to_cos=True, downscale_freq_shift=0, max_period=10000
std::vector<std::uint16_t> sinusoidal_ltx23_bf16(float t_scaled) {
  constexpr int kDim = 256;
  constexpr int kHalf = 128;
  std::vector<std::uint16_t> out(kDim);
  const double log_max = std::log(10000.0);
  const double td = static_cast<double>(t_scaled);
  for (int i = 0; i < kHalf; ++i) {
    const double freq = std::exp(-log_max * static_cast<double>(i) / static_cast<double>(kHalf));
    const double ang = td * freq;
    // flip_sin_to_cos = True => [cos, sin]
    out[static_cast<std::size_t>(i)] = f32_to_bf16_bits(static_cast<float>(std::cos(ang)));
    out[static_cast<std::size_t>(kHalf + i)] = f32_to_bf16_bits(static_cast<float>(std::sin(ang)));
  }
  return out;
}
#endif

// In-place iterative radix-2 Cooley-Tukey FFT (N = power of 2, e.g. 1024).
void fft_radix2_inplace(float* re, float* im, int n) {
  int j = 0;
  for (int i = 1; i < n; ++i) {
    int bit = n >> 1;
    for (; j & bit; bit >>= 1) j ^= bit;
    j ^= bit;
    if (i < j) {
      std::swap(re[i], re[j]);
      std::swap(im[i], im[j]);
    }
  }
  for (int len = 2; len <= n; len <<= 1) {
    const double ang = -2.0 * kPi / static_cast<double>(len);
    const float wlen_r = static_cast<float>(std::cos(ang));
    const float wlen_i = static_cast<float>(std::sin(ang));
    const int half = len >> 1;
    for (int i = 0; i < n; i += len) {
      float wr = 1.0f, wi = 0.0f;
      for (int k = 0; k < half; ++k) {
        const float ur = re[i + k], ui = im[i + k];
        const float vr = re[i + k + half] * wr - im[i + k + half] * wi;
        const float vi = re[i + k + half] * wi + im[i + k + half] * wr;
        re[i + k] = ur + vr;
        im[i + k] = ui + vi;
        re[i + k + half] = ur - vr;
        im[i + k + half] = ui - vi;
        const float nwr = wr * wlen_r - wi * wlen_i;
        wi = wr * wlen_i + wi * wlen_r;
        wr = nwr;
      }
    }
  }
}

inline int reflect_index(int idx, int len) {
  if (len <= 1) return 0;
  while (idx < 0 || idx >= len) {
    if (idx < 0) idx = -idx;
    if (idx >= len) idx = 2 * len - 2 - idx;
  }
  return idx;
}

}  // namespace

// ---------------------------------------------------------------------------
// Static pure-CPU math utilities (tested in host-only CPU builds too!)
// ---------------------------------------------------------------------------
std::vector<float> Ltx23ModelSlot::default_sigmas(int num_steps) {
  if (num_steps <= 3) {
    return {1.0f, 0.725f, 0.421875f, 0.0f};
  }
  if (num_steps == 4) {
    return {1.0f, 0.975f, 0.725f, 0.421875f, 0.0f};
  }
  if (num_steps == 5) {
    return {1.0f, 0.975f, 0.909375f, 0.725f, 0.421875f, 0.0f};
  }
  if (num_steps == 6) {
    return {1.0f, 0.990f, 0.975f, 0.909375f, 0.725f, 0.421875f, 0.0f};
  }
  // Canonical LTX-2.3 / LTX-2.5 8-step distilled schedule
  return {1.0f, 0.99375f, 0.9875f, 0.98125f, 0.975f, 0.909375f, 0.725f, 0.421875f, 0.0f};
}

std::vector<float> Ltx23ModelSlot::guided_sigmas(int steps, int tokens) {
  // LTX's own: shifted by the token count, then stretched to end at `kLast`.
  constexpr double kBase = 0.95, kMax = 2.05, kLast = 0.1;
  const double shift = std::exp(kBase + (kMax - kBase) * (tokens - 1024) / (4096.0 - 1024.0));
  const auto shifted = [&](int s) { return shift / (shift + static_cast<double>(s) / (steps - s)); };
  const double stretch = (1.0 - kLast) / (1.0 - shifted(steps - 1));
  std::vector<float> out;
  for (int s = 0; s < steps; ++s) out.push_back(static_cast<float>(1.0 - (1.0 - shifted(s)) * stretch));
  out.push_back(0.0f);
  return out;
}

std::vector<float> Ltx23ModelSlot::guided_sigmas(int steps, int tokens, int finish, int& guided) {
  std::vector<float> out = guided_sigmas(steps, tokens);
  guided = steps;
  if (finish <= 0) return out;
  const auto quick = default_sigmas(8);  // its shorter schedules end the same way
  const auto from = quick.end() - 1 - finish;
  guided = static_cast<int>(std::find_if(out.begin(), out.end(), [&](float s) { return s <= *from; }) - out.begin());
  out.resize(static_cast<std::size_t>(guided));
  out.insert(out.end(), from, quick.end());
  return out;
}

int Ltx23ModelSlot::decide_adaptive_steps(int current_steps, int max_steps, int min_steps,
                                          bool adaptive_enabled, int buffered_frames,
                                          double ema_chunk_ms, double chunk_budget_ms,
                                          int& high_runway_streak, bool& degraded_out,
                                          bool& recovered_out, int* low_step_streak_io) noexcept {
  degraded_out = false;
  recovered_out = false;
  const int hi = std::max(1, max_steps);
  const int lo = std::clamp(min_steps, 1, hi);
  int cur = std::clamp(current_steps, lo, hi);
  if (!adaptive_enabled || hi <= lo || hi != 4 || lo > 3) {
    high_runway_streak = 0;
    if (low_step_streak_io) *low_step_streak_io = 0;
    return hi;
  }

  // Low-runway OR over-budget trigger: keep crisp full 4-step quality as the primary path!
  // Only drop 4 -> 3 when Gateway's runway is genuinely tight (<24f = <0.96s left) or sustained
  // EMA exceeds 96% budget while runway is below 40f — never prematurely degrade to 3-step!
  const bool low_runway = (buffered_frames >= 0 && buffered_frames < 24);
  const bool heavy_duty = (ema_chunk_ms > 0.0 && chunk_budget_ms > 0.0 &&
                           ema_chunk_ms > 0.96 * chunk_budget_ms &&
                           (buffered_frames < 0 || buffered_frames < 40));
  if (cur > lo && (low_runway || heavy_duty)) {
    high_runway_streak = 0;
    if (low_step_streak_io) *low_step_streak_io = 1;
    degraded_out = true;
    return lo;
  }

  // Recovery from 3 -> 4:
  //   1. Full sustained recovery after >=2 consecutive healthy chunks (>=40f + <=0.92 duty).
  //   2. Periodic 4-step detail polish after 3 consecutive 3-step chunks whenever runway >=32f.
  if (cur < hi) {
    if (low_step_streak_io) {
      if (*low_step_streak_io >= 3 && (buffered_frames < 0 || buffered_frames >= 32)) {
        *low_step_streak_io = 0;
        high_runway_streak = 0;
        recovered_out = true;
        return hi;
      }
      ++(*low_step_streak_io);
    }
    const bool good_runway = (buffered_frames < 0 || buffered_frames >= 40);
    const bool good_duty = (ema_chunk_ms <= 0.0 || chunk_budget_ms <= 0.0 ||
                            ema_chunk_ms <= 0.92 * chunk_budget_ms);
    if (good_runway && good_duty) {
      ++high_runway_streak;
      if (high_runway_streak >= 2) {
        high_runway_streak = 0;
        if (low_step_streak_io) *low_step_streak_io = 0;
        recovered_out = true;
        return hi;
      }
    } else {
      high_runway_streak = 0;
    }
  } else {
    high_runway_streak = 0;
    if (low_step_streak_io) *low_step_streak_io = 0;
  }
  return cur;
}

void Ltx23ModelSlot::compute_mel_spectrogram(const float* pcm_16k, std::size_t n_samples,
                                             const float* hann_win, const float* mel_fb, int n_fft,
                                             int hop, int n_mels, std::vector<float>& out_tm,
                                             int& out_t_mel) {
  // Matches torch.stft(..., center=True, pad_mode="reflect").abs() -> matmul(mel_fb, spec) -> log(clamp(1e-5))
  const int n_len = static_cast<int>(n_samples);
  const int pad = n_fft / 2;
  const int padded_len = n_len + 2 * pad;
  const int t_frames = (padded_len >= n_fft) ? ((padded_len - n_fft) / hop + 1) : 1;
  const int n_bins = n_fft / 2 + 1;
  out_t_mel = t_frames;
  out_tm.resize(static_cast<std::size_t>(t_frames) * n_mels);

  std::vector<float> re(static_cast<std::size_t>(n_fft));
  std::vector<float> im(static_cast<std::size_t>(n_fft));
  std::vector<float> mag(static_cast<std::size_t>(n_bins));

  // Precompute sparse non-zero bin range per Mel filter (Slaney filters are ~95% zeros!)
  std::vector<int> mel_lo(static_cast<std::size_t>(n_mels), n_bins);
  std::vector<int> mel_hi(static_cast<std::size_t>(n_mels), 0);
  for (int m = 0; m < n_mels; ++m) {
    const float* fb_row = mel_fb + static_cast<std::size_t>(m) * n_bins;
    for (int b = 0; b < n_bins; ++b) {
      if (fb_row[b] != 0.0f) {
        if (b < mel_lo[static_cast<std::size_t>(m)]) mel_lo[static_cast<std::size_t>(m)] = b;
        mel_hi[static_cast<std::size_t>(m)] = b + 1;
      }
    }
  }

  // Subtle constant open-mic studio room-tone floor (~-48 dBFS across all 64 mel bins, ONLY
  // for the AudioEncoder mel input — never alters played-back PCM!):
  // Dead digital 0.0f silence produces a flat log(1e-5) cliff that triggers LTX-2.3's cinematic
  // "fade to black" ending prior; constant gentle pink+white studio air sits ~30 dB below normal
  // speech (zero lip-sync impact, zero noise-gate step transients) while keeping pauses well-lit.
  std::vector<float> cond_pcm(static_cast<std::size_t>(std::max(1, n_len)), 0.0f);
  if (n_len > 0) {
    float room_gain = 0.015f;
    if (const char* env_rt = std::getenv("GLITTER_LTX23_ROOM_TONE")) {
      room_gain = std::max(0.0f, static_cast<float>(std::atof(env_rt)));
    }
    std::uint32_t rng = 0x9E3779B9u ^ static_cast<std::uint32_t>(n_len);
    float lp = 0.0f;
    for (int i = 0; i < n_len; ++i) {
      rng = rng * 1664525u + 1013904223u;
      const float u = static_cast<float>(static_cast<std::int32_t>(rng)) * (1.0f / 2147483648.0f);
      lp = 0.72f * lp + 0.28f * u;
      const float room = (0.75f * lp + 0.25f * u) * room_gain;
      cond_pcm[static_cast<std::size_t>(i)] = pcm_16k[i] + room;
    }
  }

  for (int t = 0; t < t_frames; ++t) {
    const int center_start = t * hop - pad;
    for (int i = 0; i < n_fft; ++i) {
      const int si = reflect_index(center_start + i, n_len);
      re[static_cast<std::size_t>(i)] =
          (n_len > 0 ? cond_pcm[static_cast<std::size_t>(si)] : 0.0f) * hann_win[i];
      im[static_cast<std::size_t>(i)] = 0.0f;
    }
    fft_radix2_inplace(re.data(), im.data(), n_fft);
    for (int b = 0; b < n_bins; ++b) {
      const float r = re[static_cast<std::size_t>(b)];
      const float m = im[static_cast<std::size_t>(b)];
      mag[static_cast<std::size_t>(b)] = std::sqrt(r * r + m * m);
    }
    float* dst = out_tm.data() + static_cast<std::size_t>(t) * n_mels;
    for (int m = 0; m < n_mels; ++m) {
      const float* fb_row = mel_fb + static_cast<std::size_t>(m) * n_bins;
      const int b0 = mel_lo[static_cast<std::size_t>(m)];
      const int b1 = mel_hi[static_cast<std::size_t>(m)];
      float acc = 0.0f;
      for (int b = b0; b < b1; ++b) acc += fb_row[b] * mag[static_cast<std::size_t>(b)];
      dst[m] = std::log(std::max(acc, 1e-5f));
    }
  }
}

void Ltx23ModelSlot::build_video_split_rope_cs(int t_lat, int h_lat, int w_lat, float fps, int dim,
                                               float theta, const int max_pos[3],
                                               std::vector<float>& out_cs_f2, float spatial_step) {
  // Exact match to LTX-2.3 generate_freq_grid_np (FP64) + generate_freqs + split_freqs_cis!
  const int n_pos_dims = 3;
  const int n_elem = 2 * n_pos_dims;  // 6
  const int n_fpd = dim / n_elem;     // 682 for dim=4096
  const int half_dim = dim / 2;       // 2048
  const int pad_size = half_dim - n_fpd * n_pos_dims;  // 2

  std::vector<float> indices(static_cast<std::size_t>(n_fpd));
  for (int k = 0; k < n_fpd; ++k) {
    const double frac = (n_fpd > 1) ? (static_cast<double>(k) / static_cast<double>(n_fpd - 1)) : 0.0;
    const double val = std::pow(static_cast<double>(theta), frac) * (kPi / 2.0);
    indices[static_cast<std::size_t>(k)] = static_cast<float>(val);
  }

  const int seq = t_lat * h_lat * w_lat;
  out_cs_f2.resize(static_cast<std::size_t>(seq) * half_dim * 2);

  int tok = 0;
  for (int f = 0; f < t_lat; ++f) {
    // causal_fix = True, scale_factors = (8, 32, 32), positions[:, 0] /= fps
    const float f_start = static_cast<float>(std::max(0, f * 8 + 1 - 8)) / fps;
    const float f_end = static_cast<float>(std::max(0, (f + 1) * 8 + 1 - 8)) / fps;
    const float f_mid = 0.5f * (f_start + f_end);
    const float fp0 = (f_mid / static_cast<float>(max_pos[0])) * 2.0f - 1.0f;

    for (int h = 0; h < h_lat; ++h) {
      const float h_mid = (static_cast<float>(h) + 0.5f) * spatial_step;
      const float fp1 = (h_mid / static_cast<float>(max_pos[1])) * 2.0f - 1.0f;

      for (int w = 0; w < w_lat; ++w) {
        const float w_mid = (static_cast<float>(w) + 0.5f) * spatial_step;
        const float fp2 = (w_mid / static_cast<float>(max_pos[2])) * 2.0f - 1.0f;

        float* dst = out_cs_f2.data() + static_cast<std::size_t>(tok) * half_dim * 2;
        for (int p = 0; p < pad_size; ++p) {
          dst[2 * p + 0] = 1.0f;
          dst[2 * p + 1] = 0.0f;
        }
        // Interleaved across (t, h, w) per frequency index k (matching .transpose(-1,-2).flatten(2)!)
        for (int k = 0; k < n_fpd; ++k) {
          const float ind = indices[static_cast<std::size_t>(k)];
          const int base = pad_size + k * 3;
          const float a0 = ind * fp0;
          const float a1 = ind * fp1;
          const float a2 = ind * fp2;
          dst[2 * (base + 0) + 0] = std::cos(a0);
          dst[2 * (base + 0) + 1] = std::sin(a0);
          dst[2 * (base + 1) + 0] = std::cos(a1);
          dst[2 * (base + 1) + 1] = std::sin(a1);
          dst[2 * (base + 2) + 0] = std::cos(a2);
          dst[2 * (base + 2) + 1] = std::sin(a2);
        }
        ++tok;
      }
    }
  }
}

void Ltx23ModelSlot::build_video_frame_split_rope_cs(float t_sec, int h_lat, int w_lat, int dim,
                                                     float theta, const int max_pos[3],
                                                     std::vector<float>& out_cs_f2) {
  constexpr int n_pos_dims = 3;
  constexpr int n_elem = 2 * n_pos_dims;
  const int n_fpd = dim / n_elem;
  const int half_dim = dim / 2;
  const int pad_size = half_dim - n_fpd * n_pos_dims;

  std::vector<float> indices(static_cast<std::size_t>(n_fpd));
  for (int k = 0; k < n_fpd; ++k) {
    const double frac =
        (n_fpd > 1) ? (static_cast<double>(k) / static_cast<double>(n_fpd - 1)) : 0.0;
    const double val = std::pow(static_cast<double>(theta), frac) * (kPi / 2.0);
    indices[static_cast<std::size_t>(k)] = static_cast<float>(val);
  }

  const int seq = h_lat * w_lat;
  out_cs_f2.resize(static_cast<std::size_t>(seq) * half_dim * 2);
  const float fp0 = (t_sec / static_cast<float>(max_pos[0])) * 2.0f - 1.0f;

  int tok = 0;
  for (int h = 0; h < h_lat; ++h) {
    const float h_mid = (static_cast<float>(h) + 0.5f) * 32.0f;
    const float fp1 = (h_mid / static_cast<float>(max_pos[1])) * 2.0f - 1.0f;
    for (int w = 0; w < w_lat; ++w) {
      const float w_mid = (static_cast<float>(w) + 0.5f) * 32.0f;
      const float fp2 = (w_mid / static_cast<float>(max_pos[2])) * 2.0f - 1.0f;
      float* dst = out_cs_f2.data() + static_cast<std::size_t>(tok) * half_dim * 2;
      for (int p = 0; p < pad_size; ++p) {
        dst[2 * p + 0] = 1.0f;
        dst[2 * p + 1] = 0.0f;
      }
      for (int k = 0; k < n_fpd; ++k) {
        const float ind = indices[static_cast<std::size_t>(k)];
        const int base = pad_size + k * 3;
        const float a0 = ind * fp0;
        const float a1 = ind * fp1;
        const float a2 = ind * fp2;
        dst[2 * (base + 0) + 0] = std::cos(a0);
        dst[2 * (base + 0) + 1] = std::sin(a0);
        dst[2 * (base + 1) + 0] = std::cos(a1);
        dst[2 * (base + 1) + 1] = std::sin(a1);
        dst[2 * (base + 2) + 0] = std::cos(a2);
        dst[2 * (base + 2) + 1] = std::sin(a2);
      }
      ++tok;
    }
  }
}

void Ltx23ModelSlot::build_1d_split_rope_cs(const std::vector<float>& midpoints, int dim,
                                            float theta, int max_pos,
                                            std::vector<float>& out_cs_f2) {
  const int half_dim = dim / 2;  // 1024 for dim=2048
  std::vector<float> indices(static_cast<std::size_t>(half_dim));
  for (int k = 0; k < half_dim; ++k) {
    const double frac = (half_dim > 1) ? (static_cast<double>(k) / static_cast<double>(half_dim - 1)) : 0.0;
    const double val = std::pow(static_cast<double>(theta), frac) * (kPi / 2.0);
    indices[static_cast<std::size_t>(k)] = static_cast<float>(val);
  }
  const int seq = static_cast<int>(midpoints.size());
  out_cs_f2.resize(static_cast<std::size_t>(seq) * half_dim * 2);
  for (int t = 0; t < seq; ++t) {
    const float fp = (midpoints[static_cast<std::size_t>(t)] / static_cast<float>(max_pos)) * 2.0f - 1.0f;
    float* dst = out_cs_f2.data() + static_cast<std::size_t>(t) * half_dim * 2;
    for (int k = 0; k < half_dim; ++k) {
      const float ang = indices[static_cast<std::size_t>(k)] * fp;
      dst[2 * k + 0] = std::cos(ang);
      dst[2 * k + 1] = std::sin(ang);
    }
  }
}

void Ltx23ModelSlot::blend_overlap_rgb24(const std::uint8_t* tail_a, const std::uint8_t* head_b,
                                         std::uint8_t* out, int num_frames,
                                         std::size_t frame_bytes) {
  if (!tail_a || !head_b || !out || num_frames <= 0 || frame_bytes == 0) return;
  for (int f = 0; f < num_frames; ++f) {
    const int w_b =
        static_cast<int>(std::lround(256.0 * static_cast<double>(f + 1) / static_cast<double>(num_frames + 1)));
    const int w_a = 256 - w_b;
    const std::uint8_t* pa = tail_a + static_cast<std::size_t>(f) * frame_bytes;
    const std::uint8_t* pb = head_b + static_cast<std::size_t>(f) * frame_bytes;
    std::uint8_t* pd = out + static_cast<std::size_t>(f) * frame_bytes;
    for (std::size_t i = 0; i < frame_bytes; ++i) {
      pd[i] = static_cast<std::uint8_t>((static_cast<int>(pa[i]) * w_a +
                                         static_cast<int>(pb[i]) * w_b + 128) >>
                                        8);
    }
  }
}

void Ltx23ModelSlot::apply_seam_residual_rgb24(const std::uint8_t* prev_last,
                                               const std::uint8_t* cur_seam_ref,
                                               std::uint8_t* emit_frames, int num_emit_frames,
                                               std::size_t frame_bytes, int decay_frames) {
  if (!prev_last || !cur_seam_ref || !emit_frames || num_emit_frames <= 0 || frame_bytes == 0 ||
      decay_frames <= 0) {
    return;
  }
  const int n_f = std::min(decay_frames, num_emit_frames);
  for (int f = 0; f < n_f; ++f) {
    const int w256 =
        static_cast<int>(std::lround(256.0 * static_cast<double>(n_f - f) / static_cast<double>(n_f + 1)));
    std::uint8_t* dst = emit_frames + static_cast<std::size_t>(f) * frame_bytes;
    for (std::size_t i = 0; i < frame_bytes; ++i) {
      const int raw_d = static_cast<int>(prev_last[i]) - static_cast<int>(cur_seam_ref[i]);
      const int clamped_d = std::clamp(raw_d, -40, 40);
      const int adj = (clamped_d * w256 + (clamped_d >= 0 ? 128 : -128)) / 256;
      dst[i] = static_cast<std::uint8_t>(std::clamp(static_cast<int>(dst[i]) + adj, 0, 255));
    }
  }
}

void Ltx23ModelSlot::resize_center_crop_rgb24(const std::uint8_t* rgb_in, int w, int h, int dst_w,
                                              int dst_h, std::vector<std::uint8_t>& rgb_out) {
  if (!rgb_in || w <= 0 || h <= 0 || dst_w <= 0 || dst_h <= 0) return;
  const std::size_t out_bytes =
      static_cast<std::size_t>(dst_w) * static_cast<std::size_t>(dst_h) * 3u;
  rgb_out.resize(out_bytes);
  if (w == dst_w && h == dst_h) {
    std::memcpy(rgb_out.data(), rgb_in, out_bytes);
    return;
  }
  // Exact match to LTX-2.3 resize_and_center_crop (scale to cover + center crop, bilinear)
  const double scale =
      std::max(static_cast<double>(dst_w) / static_cast<double>(w),
               static_cast<double>(dst_h) / static_cast<double>(h));
  const double crop_w = static_cast<double>(dst_w) / scale;
  const double crop_h = static_cast<double>(dst_h) / scale;
  const double off_x = 0.5 * (static_cast<double>(w) - crop_w);
  const double off_y = 0.5 * (static_cast<double>(h) - crop_h);
  for (int y = 0; y < dst_h; ++y) {
    const double sy = off_y + (static_cast<double>(y) + 0.5) / scale - 0.5;
    const int y0 = std::clamp(static_cast<int>(std::floor(sy)), 0, h - 1);
    const int y1 = std::clamp(y0 + 1, 0, h - 1);
    const double wy = std::clamp(sy - static_cast<double>(y0), 0.0, 1.0);
    for (int x = 0; x < dst_w; ++x) {
      const double sx = off_x + (static_cast<double>(x) + 0.5) / scale - 0.5;
      const int x0 = std::clamp(static_cast<int>(std::floor(sx)), 0, w - 1);
      const int x1 = std::clamp(x0 + 1, 0, w - 1);
      const double wx = std::clamp(sx - static_cast<double>(x0), 0.0, 1.0);
      const std::uint8_t* p00 = rgb_in + (static_cast<std::size_t>(y0) * w + x0) * 3u;
      const std::uint8_t* p01 = rgb_in + (static_cast<std::size_t>(y0) * w + x1) * 3u;
      const std::uint8_t* p10 = rgb_in + (static_cast<std::size_t>(y1) * w + x0) * 3u;
      const std::uint8_t* p11 = rgb_in + (static_cast<std::size_t>(y1) * w + x1) * 3u;
      std::uint8_t* dst = rgb_out.data() + (static_cast<std::size_t>(y) * dst_w + x) * 3u;
      for (int c = 0; c < 3; ++c) {
        const double top = p00[c] * (1.0 - wx) + p01[c] * wx;
        const double bot = p10[c] * (1.0 - wx) + p11[c] * wx;
        const double val = top * (1.0 - wy) + bot * wy;
        dst[c] = static_cast<std::uint8_t>(std::clamp(std::lround(val), 0L, 255L));
      }
    }
  }
}

bool Ltx23ModelSlot::preprocess_rgb24_crf(const std::uint8_t* rgb_in, int w, int h, int crf,
                                          std::vector<std::uint8_t>& rgb_out, int dst_w,
                                          int dst_h) const {
  if (!rgb_in || w < 2 || h < 2) return false;
  const ScopedGpuIoSuspend no_gpu(gpu_yield_);
  const int out_w = (dst_w > 0) ? dst_w : w;
  const int out_h = (dst_h > 0) ? dst_h : h;
  const std::size_t expected_out =
      static_cast<std::size_t>(out_w) * static_cast<std::size_t>(out_h) * 3u;
  if (crf <= 0) {
    resize_center_crop_rgb24(rgb_in, w, h, out_w, out_h, rgb_out);
    return true;
  }
#ifndef _WIN32
  auto run_exec = [](const std::vector<std::string>& argv_str) -> bool {
    std::vector<char*> argv;
    argv.reserve(argv_str.size() + 1);
    for (const auto& s : argv_str) argv.push_back(const_cast<char*>(s.c_str()));
    argv.push_back(nullptr);
    const pid_t pid = fork();
    if (pid < 0) return false;
    if (pid == 0) {
      const int devnull = open("/dev/null", O_RDWR);
      if (devnull >= 0) {
        dup2(devnull, STDIN_FILENO);
        dup2(devnull, STDOUT_FILENO);
        dup2(devnull, STDERR_FILENO);
        if (devnull > 2) close(devnull);
      }
      execvp(argv[0], argv.data());
      _exit(127);
    }
    int status = 0;
    if (waitpid(pid, &status, 0) < 0) return false;
    return WIFEXITED(status) && WEXITSTATUS(status) == 0;
  };

  // Round native source dimensions down to even for yuv420p (matches LTX-2.3 encode_single_frame)
  const int w2 = w & ~1;
  const int h2 = h & ~1;
  char t_in[] = "/tmp/glitter_crf_in_XXXXXX";
  char t_mp4[] = "/tmp/glitter_crf_mp4_XXXXXX";
  char t_out[] = "/tmp/glitter_crf_out_XXXXXX";
  const int fd_in = mkstemp(t_in);
  const int fd_mp4 = mkstemp(t_mp4);
  const int fd_out = mkstemp(t_out);
  if (fd_in < 0 || fd_mp4 < 0 || fd_out < 0) {
    if (fd_in >= 0) { close(fd_in); unlink(t_in); }
    if (fd_mp4 >= 0) { close(fd_mp4); unlink(t_mp4); }
    if (fd_out >= 0) { close(fd_out); unlink(t_out); }
    return false;
  }
  close(fd_mp4);
  close(fd_out);

  bool ok = true;
  {
    const std::size_t row_bytes = static_cast<std::size_t>(w2) * 3u;
    for (int y = 0; y < h2 && ok; ++y) {
      const std::uint8_t* row = rgb_in + static_cast<std::size_t>(y) * static_cast<std::size_t>(w) * 3u;
      std::size_t off = 0;
      while (off < row_bytes) {
        const ssize_t wr = write(fd_in, row + off, row_bytes - off);
        if (wr <= 0) { ok = false; break; }
        off += static_cast<std::size_t>(wr);
      }
    }
    close(fd_in);
  }
  const std::string dims = std::to_string(w2) + "x" + std::to_string(h2);
  const std::string crf_s = std::to_string(crf);
  std::string ffmpeg_bin = "ffmpeg";
  if (const char* env_ff = std::getenv("GLITTER_FFMPEG"); env_ff && env_ff[0]) {
    ffmpeg_bin = env_ff;
  } else {
    auto is_exec = [](const std::string& p) { return access(p.c_str(), X_OK) == 0; };
    if (const char* home = std::getenv("HOME"); home && home[0]) {
      const std::string local_ff = std::string(home) + "/.local/bin/ffmpeg";
      if (is_exec(local_ff)) ffmpeg_bin = local_ff;
    }
    if (ffmpeg_bin == "ffmpeg" && is_exec("/host/.local/bin/ffmpeg")) {
      ffmpeg_bin = "/host/.local/bin/ffmpeg";
    }
    if (ffmpeg_bin == "ffmpeg" && is_exec("/hosthome/.local/bin/ffmpeg")) {
      ffmpeg_bin = "/hosthome/.local/bin/ffmpeg";
    }
    if (ffmpeg_bin == "ffmpeg" && is_exec("/usr/local/bin/ffmpeg")) {
      ffmpeg_bin = "/usr/local/bin/ffmpeg";
    }
  }
  if (ok) {
    // Matches LTX-2.3 encode_single_frame(libx264, crf=33, preset=veryfast, yuv420p) at native res!
    ok = run_exec({ffmpeg_bin, "-y", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", dims, "-r", "1",
                   "-i", t_in, "-c:v", "libx264", "-crf", crf_s, "-preset", "veryfast",
                   "-pix_fmt", "yuv420p", "-f", "mp4", t_mp4});
  }
  if (ok) {
    std::vector<std::string> dec_cmd = {ffmpeg_bin, "-y", "-i", t_mp4};
    if (out_w != w2 || out_h != h2) {
      // Matches LTX-2.3 SdrStill.tensor(height, width): bilinear scale-to-cover + center-crop
      dec_cmd.push_back("-vf");
      dec_cmd.push_back("scale=" + std::to_string(out_w) + ":" + std::to_string(out_h) +
                        ":force_original_aspect_ratio=increase:flags=bilinear,crop=" +
                        std::to_string(out_w) + ":" + std::to_string(out_h));
    }
    dec_cmd.insert(dec_cmd.end(), {"-f", "rawvideo", "-pix_fmt", "rgb24", t_out});
    ok = run_exec(dec_cmd);
  }
  if (ok) {
    std::ifstream ifs(t_out, std::ios::binary);
    rgb_out.resize(expected_out);
    if (!ifs.read(reinterpret_cast<char*>(rgb_out.data()),
                  static_cast<std::streamsize>(expected_out))) {
      ok = false;
    }
  }
  unlink(t_in);
  unlink(t_mp4);
  unlink(t_out);
  return ok;
#else
  (void)crf;
  resize_center_crop_rgb24(rgb_in, w, h, out_w, out_h, rgb_out);
  return false;
#endif
}

void Ltx23ModelSlot::compute_latent_channel_stats_f32(const float* seq_tc, int n_tokens,
                                                      int channels, float* mu_out,
                                                      float* std_out) {
  if (!seq_tc || !mu_out || !std_out || n_tokens <= 0 || channels <= 0) return;
  const double inv_n = 1.0 / static_cast<double>(n_tokens);
  for (int c = 0; c < channels; ++c) {
    double s1 = 0.0;
    double s2 = 0.0;
    for (int t = 0; t < n_tokens; ++t) {
      const double v = static_cast<double>(seq_tc[static_cast<std::size_t>(t) * channels + c]);
      s1 += v;
      s2 += v * v;
    }
    const double mu = s1 * inv_n;
    const double var = std::max(s2 * inv_n - mu * mu, 1e-8);
    mu_out[c] = static_cast<float>(mu);
    std_out[c] = static_cast<float>(std::sqrt(var));
  }
}

void Ltx23ModelSlot::anchor_carry_latent_f32(float* carry_fhwc, const float* anchor_mu,
                                             const float* anchor_std, int n_frames, int hw_lat,
                                             int channels, float mean_alpha, float std_alpha,
                                             float min_gain, float max_gain,
                                             float max_mu_shift_sigma) {
  if (!carry_fhwc || !anchor_mu || !anchor_std || n_frames <= 0 || hw_lat <= 0 || channels <= 0) {
    return;
  }
  const float ma = std::clamp(mean_alpha, 0.0f, 1.0f);
  const float sa = (std_alpha < 0.0f) ? (0.25f * ma) : std::clamp(std_alpha, 0.0f, 1.0f);
  if (ma <= 0.0f && sa <= 0.0f) return;
  const double inv_hw = 1.0 / static_cast<double>(hw_lat);
  for (int f = 0; f < n_frames; ++f) {
    float* fptr = carry_fhwc + static_cast<std::size_t>(f) * hw_lat * channels;
    for (int c = 0; c < channels; ++c) {
      double s1 = 0.0;
      double s2 = 0.0;
      for (int p = 0; p < hw_lat; ++p) {
        const double v = static_cast<double>(fptr[static_cast<std::size_t>(p) * channels + c]);
        s1 += v;
        s2 += v * v;
      }
      const float mu_cur = static_cast<float>(s1 * inv_hw);
      const float std_cur = static_cast<float>(std::sqrt(std::max(s2 * inv_hw - mu_cur * mu_cur, 1e-8)));
      const float a_std = anchor_std[c];
      const float raw_dmu = ma * (anchor_mu[c] - mu_cur);
      const float max_dmu = max_mu_shift_sigma * std::max(a_std, 0.25f);
      const float mu_tgt = mu_cur + std::clamp(raw_dmu, -max_dmu, max_dmu);
      const float std_tgt = (1.0f - sa) * std_cur + sa * a_std;
      const float raw_gain = (std_cur > 1e-4f) ? (std_tgt / std_cur) : 1.0f;
      const float gain = std::clamp(raw_gain, min_gain, max_gain);
      for (int p = 0; p < hw_lat; ++p) {
        const std::size_t idx = static_cast<std::size_t>(p) * channels + c;
        fptr[idx] = (fptr[idx] - mu_cur) * gain + mu_tgt;
      }
    }
  }
}

// ---------------------------------------------------------------------------
// Ltx23ModelSlot lifecycle & loading
// ---------------------------------------------------------------------------
Ltx23ModelSlot::Ltx23ModelSlot(ModelId id, std::string name)
    : id_(id), name_(std::move(name)) {}

QuantumWork Ltx23ModelSlot::peek_work(std::int64_t now_us) const noexcept {
  QuantumWork w{};
  if (live_hold_ || (live_stage_ == LiveStage::Idle && pending_live_chunks_.empty())) return w;
  w.ready = true;
  w.priority = PriorityClass::Interactive;
  w.max_burst_quanta = 1;  // Always yield back to Drama 3 voice deadlines after every ~33 ms slice!
  const int runway_f = std::max(0, live_buffered_frames_);
  w.deadline_us = now_us + static_cast<std::int64_t>(runway_f) * 40'000;

  if (live_stage_ == LiveStage::DitSlice) {
    w.est_duration_us = 34'000;  // 8-layer CUDA graph slice (~33 ms on GB10)
    w.work_tag = 2;
  } else if (live_stage_ == LiveStage::VaeDecode) {
    w.est_duration_us = 155'000;  // TRT FP8/BF16 Video VAE decode
    w.work_tag = 3;
  } else {
    w.est_duration_us = 14'000;  // Audio mel + TRT Audio VAE + noise/prefix prep
    w.work_tag = 1;
  }
  return w;
}

QuantumOutcome Ltx23ModelSlot::execute_quantum(ExecContext& ctx, const QuantumWork& work) {
  QuantumOutcome out{};
#if !GLITTER_HAS_CUDA
  (void)ctx;
  (void)work;
  out.ok = false;
  return out;
#else
  if (!ctx.cuda || !ctx.cuda->ready()) {
    out.ok = false;
    return out;
  }
  const auto t0 = std::chrono::steady_clock::now();
  cudaStream_t stream = ctx.cuda->stream();
  std::string err;
  bool ok = true;

  const int h_lat = rcfg_.height / 32;
  const int w_lat = rcfg_.width / 32;
  const int hw_lat = h_lat * w_lat;
  const int f_pix = 1 + 8 * (rcfg_.t_lat - 1);
  const int new_f_steady = std::max(8, (rcfg_.t_lat - std::max(1, rcfg_.carry_lat)) * 8);
  const int carry_f_steady = f_pix - new_f_steady;
  const double chunk_budget_ms = static_cast<double>(new_f_steady) * 1000.0 / cfg_.fps;

  if (work.work_tag == 1 && live_stage_ == LiveStage::Idle && !pending_live_chunks_.empty()) {
    LiveQueuedAudio job = std::move(pending_live_chunks_.front());
    pending_live_chunks_.pop_front();

    // Adaptive 4-step <-> 3-step decision at the start of every live chunk!
    // Speech Chunk 0 & avatar idle Chunk 0 ALWAYS run full 4-step to establish razor-sharp identity.
    // On steady Bank-1 chunks (with CRF-33 + carry_anchor_alpha keeping both 4-step and 3-step crisp):
    //   - When Drama 3 synthesis (`live_drama_busy_`) or Bank-0 foreground LLM (`live_fg_llm_busy_`)
    //     shares the single GB10 GPU, run 3-step (~1.55-1.80s per 64f chunk vs 2.56s playback!) so
    //     speech never freezes AND Bank-0 SparkQwen runs at 20-80 tok/s with zero 2s+ stalls!
    //   - On live avatar scenes (`!live_world_mode_`), periodically polish with a full 4-step chunk
    //     every 3rd chunk when runway is healthy (>=40f) and recover immediately to full 4-step as
    //     soon as Drama 3 and Bank-0 LLM finish!
    bool deg = false, rec = false;
    const bool force_full_anchor_chunk =
        job.reset_carry || !has_carry_latent_ ||
        (job.is_idle_gen && !live_world_mode_ && !non_face_scene_);
    const bool is_cold_speech_ch0 =
        !force_full_anchor_chunk && !job.is_idle_gen && !live_world_mode_ && !non_face_scene_ &&
        (!has_emitted_live_chunk_ || live_buffered_frames_ == 0);
    int chosen_steps = rcfg_.num_steps;
    if (force_full_anchor_chunk || is_cold_speech_ch0) {
      high_runway_streak_ = 0;
      low_step_streak_ = 0;
      chosen_steps = rcfg_.num_steps;
    } else if (rcfg_.adaptive_steps && rcfg_.num_steps == 5 && rcfg_.min_steps <= 4) {
      // Zero-overhead 5 <-> 4 ancestral sig909 scheduling for LTX-2.5 (`33.6 fps` @ 4-step sig909
      // leaves +574 ms/chunk headroom for Drama 3 TTS / FG LLM, recovering to full 5-step 28.8 fps
      // whenever GPU contention clears — NEVER dropping to blurry 3-step!).
      const bool need_headroom =
          live_drama_busy_ || live_fg_llm_busy_ ||
          ((live_world_mode_ || non_face_scene_) &&
           (!job.is_idle_gen || (live_buffered_frames_ >= 0 && live_buffered_frames_ < 80))) ||
          (live_buffered_frames_ >= 0 && live_buffered_frames_ < 56);
      // Only run alternating 5-step identity polish on avatar Dreams when neither Drama 3 nor
      // Bank-0 FG LLM is actively competing for the single GB10 GPU!
      const bool want_5s_polish =
          !live_world_mode_ && !non_face_scene_ && !live_drama_busy_ && !live_fg_llm_busy_ &&
          low_step_streak_ >= 1 && (live_buffered_frames_ < 0 || live_buffered_frames_ >= 36);
      if (need_headroom && !want_5s_polish) {
        chosen_steps = 4;
        deg = (active_steps_ >= 5);
        ++low_step_streak_;
        high_runway_streak_ = 0;
      } else {
        chosen_steps = 5;
        rec = (active_steps_ < 5);
        low_step_streak_ = 0;
        ++high_runway_streak_;
      }
    } else if (rcfg_.adaptive_steps && rcfg_.num_steps == 4 && rcfg_.min_steps <= 3 &&
               (live_drama_busy_ || live_fg_llm_busy_)) {
      // Periodic 4-step identity polish on avatar scenes when runway is healthy and Drama 3 is idle
      const bool want_avatar_polish =
          !live_world_mode_ && !live_drama_busy_ && low_step_streak_ >= 3 &&
          (live_buffered_frames_ < 0 || live_buffered_frames_ >= 40);
      if (want_avatar_polish) {
        chosen_steps = 4;
        low_step_streak_ = 0;
        rec = (active_steps_ < 4);
      } else {
        chosen_steps = 3;
        deg = (active_steps_ >= 4);
        ++low_step_streak_;
      }
      high_runway_streak_ = 0;
    } else {
      chosen_steps = decide_adaptive_steps(
          active_steps_, rcfg_.num_steps, rcfg_.min_steps, rcfg_.adaptive_steps,
          live_buffered_frames_, ema_chunk_ms_, chunk_budget_ms, high_runway_streak_, deg, rec,
          &low_step_streak_);
      // When neither Drama 3 nor Bank-0 LLM is competing and runway is healthy, recover immediately!
      if (chosen_steps < rcfg_.num_steps && !live_drama_busy_ && !live_fg_llm_busy_ &&
          (live_buffered_frames_ < 0 || live_buffered_frames_ >= 32)) {
        chosen_steps = rcfg_.num_steps;
        low_step_streak_ = 0;
        high_runway_streak_ = 0;
        rec = (active_steps_ < rcfg_.num_steps);
      }
    }
    if (deg) ++adaptive_degrades_;
    if (rec) ++adaptive_recoveries_;
    active_steps_ = chosen_steps;

    live_cur_is_idle_gen_ = job.is_idle_gen;
    live_cur_is_settle_ = job.is_settle;
    live_cur_clip_ = job.clip_label;
    live_cur_new_shot_ = job.reset_carry && has_emitted_live_chunk_;
    saved_talk_prompt_.clear();
    // Only use generic studio `*_idle` prompt when in default studio; custom scenes and pure-T2V
    // live worlds MUST keep their own live scene prompt so they stay vibrant and animated!
    const bool is_generic_studio_scene =
        active_scene_.empty() || active_scene_ == "default" || active_scene_ == "studio";
    if (live_cur_is_idle_gen_ && !live_world_mode_ && is_generic_studio_scene) {
      const std::string ent_idle = active_entity_ + "_idle";
      const std::string idle_p =
          (prompts_.count(ent_idle) > 0) ? ent_idle : (prompts_.count("idle") > 0 ? "idle" : "");
      if (!idle_p.empty() && idle_p != active_prompt_) {
        saved_talk_prompt_ = active_prompt_;
        (void)set_prompt(idle_p, *ctx.cuda, nullptr);
      }
    }
    live_cur_timings_ = Ltx23ChunkTimings{};
    live_cur_timings_.steps_used = chosen_steps;
    live_steps_in_chunk_ = chosen_steps;

    // Map chosen steps onto precomputed AdaLN/prompt-KV schedule slots (zero extra VRAM/graphs!)
    if (rcfg_.num_steps == 5 && chosen_steps == 4) {
      // Exact 4-step ancestral sig909 subset of 5-step schedule: skips slot 1 (0.975), reusing
      // Bank-1 captured graphs [0, 2, 3, 4] directly at 33.6 fps with eta=1.0!
      live_sched_slots_[0] = 0;  // sigma 1.0
      live_sched_slots_[1] = 2;  // sigma 0.909375
      live_sched_slots_[2] = 3;  // sigma 0.725
      live_sched_slots_[3] = 4;  // sigma 0.421875
      live_sigmas_[0] = sigmas_[0];
      live_sigmas_[1] = sigmas_[2];
      live_sigmas_[2] = sigmas_[3];
      live_sigmas_[3] = sigmas_[4];
      live_sigmas_[4] = 0.0f;
    } else if (rcfg_.num_steps == 4 && chosen_steps == 3) {
      live_sched_slots_[0] = 0;  // sigma 1.0
      live_sched_slots_[1] = 2;  // sigma 0.725
      live_sched_slots_[2] = 3;  // sigma 0.421875
      live_sigmas_[0] = 1.0f;
      live_sigmas_[1] = 0.725f;
      live_sigmas_[2] = 0.421875f;
      live_sigmas_[3] = 0.0f;
    } else {
      for (int s = 0; s < chosen_steps; ++s) {
        live_sched_slots_[s] = s;
        live_sigmas_[s] = sigmas_[static_cast<std::size_t>(s)];
      }
      live_sigmas_[chosen_steps] = 0.0f;
    }

    const std::uint64_t seed = rng_seed_++;
    live_chunk_seed_ = seed;
    double m_ms = 0.0, av_ms = 0.0, pre_ms = 0.0;
    ok = prepare_chunk_gpu(job.pcm_16k.data(), nullptr, job.pcm_16k.size(),
                           static_cast<std::uint32_t>(cfg_.audio_sr), job.reset_carry, seed,
                           job.lookback_16k.empty() ? nullptr : job.lookback_16k.data(), nullptr,
                           job.lookback_16k.size(), /*use_ref=*/(!live_world_mode_ && has_ref_latent_),
                           chosen_steps, m_ms, av_ms, pre_ms, stream, &err);
    if (ok) {
      live_cur_timings_.audio_mel_ms = m_ms;
      live_cur_timings_.audio_vae_ms = av_ms;
      live_cur_timings_.audio_prepass_ms = pre_ms;
      live_clean_bank_ = (rcfg_.carry_lat >= 2 && cur_n_clean_ >= rcfg_.carry_lat * hw_lat) ? 1 : 0;
      live_step_idx_ = 0;
      live_slice_idx_ = 0;
      live_stage_ = LiveStage::DitSlice;
    }
  } else if (work.work_tag == 2 && live_stage_ == LiveStage::DitSlice) {
    const auto ts0 = std::chrono::steady_clock::now();
    const int s = live_step_idx_;
    const int sl = live_slice_idx_;
    const int sched_slot = live_sched_slots_[s];
    const bool is_adaptive_3_step0 = (rcfg_.num_steps == 4 && live_steps_in_chunk_ == 3 && s == 0);
    const int graph_slot = is_adaptive_3_step0 ? kMaxSteps : sched_slot;
    const bool force_cap =
        is_adaptive_3_step0 && (rcfg_.kv_carry_from_step == 1 || rcfg_.kv_carry_from_step == 2);
    const bool force_v2a = is_adaptive_3_step0;

    ok = run_dit_slice_cached(live_clean_bank_, graph_slot, sched_slot, sl, force_cap, force_v2a,
                              stream, &err);
    if (ok) {
      ++live_slice_idx_;
      if (live_slice_idx_ >= kDitSlices) {
        live_slice_idx_ = 0;
        const float eff_eta = (live_steps_in_chunk_ >= 4) ? rcfg_.ancestral_eta : 0.0f;
        if (eff_eta > 0.0f) {
          const std::uint64_t step_noise_seed =
              live_chunk_seed_ + 10000ULL + static_cast<std::uint64_t>(s) * 0x517cc1b727220a95ULL;
          kernels::ltx23::launch_euler_ancestral_rf_step_bf16(
              v_lat_seq_, v_vel_seq_, live_sigmas_[s], live_sigmas_[s + 1], eff_eta,
              rcfg_.ancestral_s_noise, step_noise_seed, cur_n_clean_, cur_s_v_, cfg_.v_in_ch,
              stream);
        } else {
          kernels::ltx23::launch_euler_rf_step_bf16(
              v_lat_seq_, v_vel_seq_, live_sigmas_[s], live_sigmas_[s + 1], cur_n_clean_, cur_s_v_,
              cfg_.v_in_ch, stream);
        }
        ++live_step_idx_;
        if (live_step_idx_ >= live_steps_in_chunk_) {
          if (!graphs_warmed_[live_clean_bank_]) graphs_warmed_[live_clean_bank_] = true;
          // Apply gentle per-frame latent exposure/color anchor on newly denoised latents
          // BEFORE VAE decode and carry copy so neither single-chunk fade-to-black nor multi-chunk
          // darkening drift can ever occur while leaving spatial pose/lips 100% free!
          if (rcfg_.carry_lat > 0 && rcfg_.carry_lat < rcfg_.t_lat) {
            const int guide_off = cur_guides_ * hw_lat;
            const int src_tok = guide_off + (rcfg_.t_lat - rcfg_.carry_lat) * hw_lat;
            const auto* src_ptr = static_cast<const std::byte*>(v_lat_seq_) +
                                  static_cast<std::size_t>(src_tok) * cfg_.v_in_ch * 2;
            if (!has_carry_anchor_ || live_clean_bank_ == 0) {
              // Capture fresh Chunk-0 temporal carry-latent channel stats (domain-matched to t_lat>=1!).
              cudaMemcpyAsync(v_carry_seq_, src_ptr,
                              static_cast<std::size_t>(rcfg_.carry_lat) * hw_lat * cfg_.v_in_ch * 2,
                              cudaMemcpyDeviceToDevice, stream);
              kernels::ltx23::launch_compute_latent_channel_stats_bf16(
                  v_carry_seq_, v_anchor_mu_, v_anchor_std_, rcfg_.carry_lat * hw_lat,
                  cfg_.v_in_ch, stream);
              has_carry_anchor_ = true;
            } else {
              if (rcfg_.carry_anchor_alpha > 0.0f) {
                float eff_alpha = rcfg_.carry_anchor_alpha;
                if (live_cur_is_settle_) {
                  eff_alpha = std::min(0.75f, eff_alpha * 1.35f);
                } else if (live_steps_in_chunk_ < rcfg_.num_steps) {
                  eff_alpha = std::min(0.75f, eff_alpha * 1.25f);
                }
                const float std_alpha = 0.50f * eff_alpha;
                const int new_lat = rcfg_.t_lat - rcfg_.carry_lat;
                auto* new_ptr = static_cast<std::byte*>(v_lat_seq_) +
                                static_cast<std::size_t>(guide_off + rcfg_.carry_lat * hw_lat) *
                                    cfg_.v_in_ch * 2;
                kernels::ltx23::launch_anchor_carry_latent_bf16(
                    new_ptr, v_anchor_mu_, v_anchor_std_, new_lat, hw_lat, cfg_.v_in_ch,
                    eff_alpha, std_alpha, 0.88f, 1.25f, 0.80f, stream);
                ++drift_anchor_applies_;
              }
              cudaMemcpyAsync(v_carry_seq_, src_ptr,
                              static_cast<std::size_t>(rcfg_.carry_lat) * hw_lat * cfg_.v_in_ch * 2,
                              cudaMemcpyDeviceToDevice, stream);
            }
            has_carry_latent_ = true;
            carry_valid_lat_ = rcfg_.carry_lat;
          }
          live_stage_ = LiveStage::VaeDecode;
        }
      }
      cudaStreamSynchronize(stream);
      live_cur_timings_.dit_ms +=
          std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - ts0).count();
    }
  } else if (work.work_tag == 3 && live_stage_ == LiveStage::VaeDecode) {
    std::vector<std::uint8_t> full_rgb;
    double vae_ms = 0.0;
    ok = finish_chunk_vae_gpu(full_rgb, vae_ms, stream, &err);
    if (ok) {
      live_cur_timings_.vae_dec_ms = vae_ms;
      live_cur_timings_.dit_step_ms =
          live_cur_timings_.dit_ms / static_cast<double>(std::max(1, live_steps_in_chunk_));
      live_cur_timings_.total_ms = live_cur_timings_.audio_mel_ms + live_cur_timings_.audio_vae_ms +
                                   live_cur_timings_.audio_prepass_ms + live_cur_timings_.dit_ms +
                                   live_cur_timings_.vae_dec_ms;
      live_cur_timings_.new_frames = new_f_steady;

      const std::size_t frame_bytes = static_cast<std::size_t>(rcfg_.width) * rcfg_.height * 3;
      // Zero-lag A/V alignment:
      // `queue_audio` right-aligns this chunk's `new_f_steady` frames of speech into the trailing
      // frames `[carry_f_steady .. f_pix - 1]` of `job.pcm_16k` (e.g. frames 9..40 for t_lat=6,
      // carry_lat=2), while `[0 .. carry_f_steady - 1]` holds the previous chunk's trailing audio.
      // Emit `[carry_f_steady .. f_pix - 1]` directly (0 ms lip-sync lag on Chunk 0 and Chunks 1+)
      // and absorb any tiny VAE seam delta between `prev_last` and `cur[carry_f_steady - 1]` via
      // a 3-frame zero-lag residual decay (zero temporal lag, zero ghosting!).
      const int emit_start = std::min(carry_f_steady, std::max(0, f_pix - new_f_steady));
      std::vector<std::uint8_t> emit_rgb(static_cast<std::size_t>(new_f_steady) * frame_bytes);
      std::memcpy(emit_rgb.data(),
                  full_rgb.data() + static_cast<std::size_t>(emit_start) * frame_bytes,
                  emit_rgb.size());
      if (has_emitted_live_chunk_ && !live_cur_new_shot_ && rcfg_.overlap_blend > 0 && emit_start >= 1 &&
          live_prev_tail_.size() == frame_bytes) {
        apply_seam_residual_rgb24(
            live_prev_tail_.data(),
            full_rgb.data() + static_cast<std::size_t>(emit_start - 1) * frame_bytes,
            emit_rgb.data(), new_f_steady, frame_bytes, std::min(rcfg_.overlap_blend, 3));
      }
      live_prev_tail_.resize(frame_bytes);
      std::memcpy(live_prev_tail_.data(),
                  emit_rgb.data() + static_cast<std::size_t>(new_f_steady - 1) * frame_bytes,
                  frame_bytes);
      has_emitted_live_chunk_ = true;

      // Optional GPU-only on-manifold slot-0 VAE re-encode:
      // Encodes frame `f_pix - carry_f_steady` (frame 32, right before v_lat_seq_[5] = frames 33..40!)
      // through the 1-frame TRT Video VAE Encoder (~12 ms, zero PCIe copy!) into v_carry_seq_[0],
      // keeping v_carry_seq_[1] = prev_v_lat_seq_[5] intact so BOTH t_lat=0 (1f still) and t_lat=1
      // (8f temporal) stay 100% in their exact native causal VAE latent domains!
      if (rcfg_.pixel_bridge_carry && rcfg_.carry_lat >= 2 && f_pix >= carry_f_steady &&
          vae_enc_trt_.valid()) {
        const int seam_f = f_pix - carry_f_steady;
        const int hw = rcfg_.width * rcfg_.height;
        const auto* frame_dev = rgb_u8_dev_ + static_cast<std::size_t>(seam_f) * frame_bytes;
        kernels::ltx23::launch_rgb_u8_thwc_to_f32_cthw(frame_dev, trt_venc_in_, 1, hw, stream);
        std::vector<std::int64_t> cur_dims;
        if (vae_enc_trt_.get_tensor_shape("rgb", cur_dims) && cur_dims.size() >= 5 &&
            (cur_dims[2] != 1 || cur_dims[3] != rcfg_.height || cur_dims[4] != rcfg_.width)) {
          (void)vae_enc_trt_.set_input_shape("rgb", {1, 3, 1, rcfg_.height, rcfg_.width});
        }
        if (vae_enc_trt_.set_tensor("rgb", trt_venc_in_) &&
            vae_enc_trt_.set_tensor("latents", trt_venc_out_) &&
            vae_enc_trt_.enqueue(stream)) {
          kernels::ltx23::launch_f32_to_bf16(trt_venc_out_, gemm_tmp_, cfg_.v_in_ch * hw_lat,
                                             stream);
          kernels::ltx23::launch_video_patchify_bf16(gemm_tmp_, v_carry_seq_, cfg_.v_in_ch, hw_lat,
                                                     stream);
          cudaStreamSynchronize(stream);
        }
      }

      // Only cache a finite static idle loop when explicitly opted in (`cache_idle_loop=true`);
      // default false keeps live Dreams continuously moving forward with zero snap-back loops!
      if (live_cur_is_idle_gen_) {
        if (!live_world_mode_ && !non_face_scene_ && rcfg_.cache_idle_loop) {
          cached_idle_chunk_ = emit_rgb;
          cached_idle_valid_ = true;
        }
        if (!saved_talk_prompt_.empty()) {
          (void)set_prompt(saved_talk_prompt_, *ctx.cuda, nullptr);
          saved_talk_prompt_.clear();
        }
      }

      // Update adaptive EMA chunk latency only on steady-state graphed speech chunks
      // (ignore cold Chunk-0 1f-ref/warmup timing so Chunk 1 doesn't prematurely drop to 3-step!).
      if (!live_cur_is_idle_gen_ && live_clean_bank_ == 1 && graphs_warmed_[1]) {
        ema_chunk_ms_ = (ema_chunk_ms_ <= 0.0)
                            ? live_cur_timings_.total_ms
                            : (0.65 * ema_chunk_ms_ + 0.35 * live_cur_timings_.total_ms);
      }

      ++chunks_rendered_;
      sum_chunk_ms_ += live_cur_timings_.total_ms;
      sum_dit_ms_ += live_cur_timings_.dit_ms;
      sum_vae_ms_ += live_cur_timings_.vae_dec_ms;
      sum_pre_ms_ += live_cur_timings_.audio_prepass_ms;
      last_live_timings_ = live_cur_timings_;
      active_clip_name_ = live_cur_clip_;

      if ((live_world_mode_ || non_face_scene_) && new_f_steady >= 32 && (new_f_steady % 2) == 0) {
        shot_blocks_ = live_cur_new_shot_ ? 1 : shot_blocks_ + 1;
        // Non-face live worlds & photo I2V need zero lip-sync: when Drama 3 speech, Bank-0 FG LLM,
        // or low buffer runway (<88f) is active, expand the 64f chunk via smooth midpoint frame
        // blending into 128f (4 x 32f sub-chunks, ~36% GB10 GPU duty) so voiceover + LLM never
        // underrun while keeping full 4-step LTX-2.5 visual crispness!
        const bool use_2x = live_drama_busy_ || live_fg_llm_busy_ || !live_cur_is_idle_gen_ ||
                            (live_buffered_frames_ >= 0 && live_buffered_frames_ < 88);
        const std::size_t nf = static_cast<std::size_t>(new_f_steady);
        const std::size_t out_total = use_2x ? (nf * 2u) : nf;
        const std::size_t sub_f = 32u;
        const std::size_t n_subs = (out_total + sub_f - 1u) / sub_f;
        std::vector<std::uint8_t> expanded;
        const std::uint8_t* src_buf = emit_rgb.data();
        if (use_2x) {
          expanded.resize(out_total * frame_bytes);
          for (std::size_t fi = 0; fi < nf; ++fi) {
            const std::uint8_t* cur = emit_rgb.data() + fi * frame_bytes;
            const std::uint8_t* nxt =
                (fi + 1 < nf) ? (emit_rgb.data() + (fi + 1) * frame_bytes) : cur;
            std::uint8_t* d0 = expanded.data() + (2 * fi) * frame_bytes;
            std::uint8_t* d1 = expanded.data() + (2 * fi + 1) * frame_bytes;
            std::memcpy(d0, cur, frame_bytes);
            for (std::size_t k = 0; k < frame_bytes; ++k) {
              d1[k] = static_cast<std::uint8_t>((static_cast<unsigned>(cur[k]) +
                                                 static_cast<unsigned>(nxt[k]) + 1u) >>
                                                1);
            }
          }
          src_buf = expanded.data();
        }
        for (std::size_t si = 0; si < n_subs; ++si) {
          const std::size_t f0 = si * sub_f;
          const std::size_t cnt = std::min(sub_f, out_total - f0);
          std::vector<std::uint8_t> sub(cnt * frame_bytes);
          std::memcpy(sub.data(), src_buf + f0 * frame_bytes, cnt * frame_bytes);
          Ltx23ChunkTimings tm_sub = (si == 0) ? live_cur_timings_ : Ltx23ChunkTimings{};
          tm_sub.new_frames = static_cast<int>(cnt);
          if (si > 0) tm_sub.steps_used = 0;
          tm_sub.new_shot = si == 0 && live_cur_new_shot_;
          rendered_chunks_.push_back(std::move(sub));
          rendered_timings_.push_back(tm_sub);
          rendered_clips_.push_back(live_cur_clip_);
          rendered_is_speech_.push_back(si == 0 && !live_cur_is_idle_gen_ && !live_cur_is_settle_);
        }
        if (live_buffered_frames_ >= 0) live_buffered_frames_ += static_cast<int>(out_total);
      } else {
        rendered_chunks_.push_back(std::move(emit_rgb));
        rendered_timings_.push_back(live_cur_timings_);
        rendered_clips_.push_back(live_cur_clip_);
        rendered_is_speech_.push_back(!live_cur_is_idle_gen_ && !live_cur_is_settle_);
        if (live_buffered_frames_ >= 0) live_buffered_frames_ += new_f_steady;
      }
      live_stage_ = LiveStage::Idle;
      const double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
      decode_step_ms_ = std::max(ms, 0.9 * decode_step_ms_);
    }
  }

  out.actual_duration_us = static_cast<std::uint32_t>(
      std::chrono::duration_cast<std::chrono::microseconds>(std::chrono::steady_clock::now() - t0)
          .count());
  out.units_produced = ok ? 1u : 0u;
  out.ok = ok;
  if (!ok) {
    std::fprintf(stderr, "[glitter-ltx23] execute_quantum error: %s\n", err.c_str());
    live_stage_ = LiveStage::Idle;
  }
  return out;
#endif
}

bool Ltx23ModelSlot::load_finisher(const std::string& glit_path, WeightArena& arena,
                                   const CudaContext& cuda, std::string* err_out) {
  if (!load(glit_path, "", "", "", "", arena, cuda, err_out, /*init_default_prompt=*/false)) return false;
  if (cfg_.is_nvfp4) {
    if (err_out) *err_out = "The model that finishes a guided film must be mxfp8 or bf16";
    return false;
  }
  finisher_ = std::exchange(static_cast<Ltx23DitWeights&>(*this), {});
  return true;
}

bool Ltx23ModelSlot::load(const std::string& glit_path, const std::string& prompts_glit_path,
                          const std::string& vae_dec_plan, const std::string& vae_enc_plan,
                          const std::string& audio_enc_plan, WeightArena& arena,
                          const CudaContext& cuda, std::string* err_out,
                          bool init_default_prompt) {
  GlitFile gf;
  if (!gf.open(glit_path, err_out)) return false;

  const std::string_view mj = gf.metadata_json();
  auto rd_i = [&](const char* k, int& dst) {
    double v = 0;
    if (extract_num(mj, k, v)) dst = static_cast<int>(std::llround(v));
  };
  auto rd_f = [&](const char* k, float& dst) {
    double v = 0;
    if (extract_num(mj, k, v)) dst = static_cast<float>(v);
  };
  rd_i("num_layers", cfg_.num_layers);
  rd_i("v_dim", cfg_.v_dim);
  rd_i("v_heads", cfg_.v_heads);
  rd_i("v_head_dim", cfg_.v_head_dim);
  rd_i("v_ffn", cfg_.v_ffn);
  rd_i("v_in_ch", cfg_.v_in_ch);
  rd_i("v_out_ch", cfg_.v_out_ch);
  rd_i("a_dim", cfg_.a_dim);
  rd_i("a_heads", cfg_.a_heads);
  rd_i("a_head_dim", cfg_.a_head_dim);
  rd_i("a_ffn", cfg_.a_ffn);
  rd_i("a_in_ch", cfg_.a_in_ch);
  rd_i("a_out_ch", cfg_.a_out_ch);
  rd_f("norm_eps", cfg_.norm_eps);
  rd_f("rope_theta", cfg_.rope_theta);
  rd_f("timestep_scale", cfg_.timestep_scale);
  rd_f("av_ca_timestep_scale", cfg_.av_ca_timestep_scale);
  rd_f("fps", cfg_.fps);
  rd_i("audio_sr", cfg_.audio_sr);
  rd_i("audio_n_fft", cfg_.audio_n_fft);
  rd_i("audio_hop", cfg_.audio_hop);
  rd_i("audio_n_mels", cfg_.audio_n_mels);
  rd_i("audio_ds", cfg_.audio_ds);
  cfg_.is_nvfp4 = (mj.find("\"nvfp4\"") != std::string_view::npos);
  cfg_.is_mxfp8 = (mj.find("\"mxfp8\"") != std::string_view::npos);
  cfg_.is_ltx25 = (mj.find("\"ltx25\"") != std::string_view::npos ||
                   mj.find("\"2.5.") != std::string_view::npos);
  cfg_.model_version = cfg_.is_ltx25 ? "2.5.0" : "2.3.0";

  // Copy host audio frontend tables directly from mmap BEFORE uploading payload!
  if (const TensorView* tv_fb = gf.find("audio_mel_fb"); tv_fb && tv_fb->data) {
    audio_mel_fb_.resize(tv_fb->byte_size / sizeof(float));
    std::memcpy(audio_mel_fb_.data(), tv_fb->data, tv_fb->byte_size);
  }
  if (const TensorView* tv_hw = gf.find("audio_hann_win"); tv_hw && tv_hw->data) {
    audio_hann_win_.resize(tv_hw->byte_size / sizeof(float));
    std::memcpy(audio_hann_win_.data(), tv_hw->data, tv_hw->byte_size);
  }

#if GLITTER_HAS_CUDA
  if (cuda.ready() && !kernels::ltx23::init_blas()) {
    if (err_out) *err_out = "cuBLAS init failed for LTX-2.3";
    return false;
  }
#endif

  // Bulk-stream the entire 256B-aligned .glit payload into ONE contiguous WeightArena slab!
  const std::size_t arena_start = arena.used_bytes();
  std::byte* slab_base = arena.alloc(gf.payload_bytes());
  if (!slab_base) {
    if (err_out) *err_out = "WeightArena exhausted allocating LTX-2.3 payload slab";
    return false;
  }
  {
    ScopedGpuIoSuspend io_guard(gpu_yield_);
    if (!gf.load_payload_into(slab_base, cuda.ready(), err_out)) return false;
  }

  auto upload = [&](const std::string& name, const TensorView** tv_out = nullptr) -> const void* {
    const TensorView* tv = gf.find(name);
    if (!tv) {
      if (err_out) *err_out = "LTX-2.3 .glit missing tensor: " + name;
      return nullptr;
    }
    if (tv_out) *tv_out = tv;
    return slab_base + tv->rel_offset;
  };

  auto load_bf16_lin = [&](const std::string& pref, Bf16Lin& l) -> bool {
    const TensorView* tw = nullptr;
    l.w = upload(pref + ".w", &tw);
    l.b = upload(pref + ".b");
    if (!l.w || !l.b || !tw || tw->rank < 2) return false;
    l.n = static_cast<int>(tw->shape[0]);
    l.k = static_cast<int>(tw->shape[1]);
    return true;
  };

  auto load_adaln = [&](const std::string& pref, AdaLnWeights& a) -> bool {
    return load_bf16_lin(pref + ".l1", a.l1) && load_bf16_lin(pref + ".l2", a.l2) &&
           load_bf16_lin(pref + ".lin", a.lin);
  };

  auto load_quant_lin = [&](const std::string& pref, QuantLin& l) -> bool {
    const TensorView* tw = nullptr;
    l.w = upload(pref + ".w", &tw);
    l.b = upload(pref + ".b");
    if (!l.w || !l.b || !tw || tw->rank < 2) return false;
    l.is_nvfp4 = (tw->dtype == DType::NVFP4_E2M1);
    l.is_mxfp8 = (tw->dtype == DType::FP8_E4M3);
    l.s2 = tw->tensor_scale;
    l.n = static_cast<int>(tw->shape[0]);
    l.k = l.is_nvfp4 ? static_cast<int>(tw->shape[1] * 2) : static_cast<int>(tw->shape[1]);
    if (l.is_nvfp4 || l.is_mxfp8) {
      const TensorView* ts = gf.find(pref + ".s");
      if (!ts) {
        if (err_out) *err_out = "LTX-2.3 missing scales: " + pref + ".s";
        return false;
      }
#if GLITTER_HAS_CUDA
      if (cuda.ready()) {
        const int scale_k = l.is_mxfp8 ? l.k / 2 : l.k;  // one scale for 32 values, not for 16
        const std::size_t sfb_bytes = kernels::ltx23::nvfp4_swizzled_sf_bytes(l.n, scale_k);
        std::byte* sfb_dst = arena.alloc(sfb_bytes);
        if (!sfb_dst) {
          if (err_out) *err_out = "WeightArena exhausted allocating LTX-2.3 NVFP4 SFB";
          return false;
        }
        const auto* src_scales_dev =
            reinterpret_cast<const std::uint8_t*>(slab_base + ts->rel_offset);
        kernels::ltx23::launch_swizzle_sf_nvfp4(
            src_scales_dev, reinterpret_cast<std::uint8_t*>(sfb_dst), l.n, scale_k, cuda.stream());
        l.sfb = reinterpret_cast<const std::uint8_t*>(sfb_dst);
      }
#else
      l.sfb = reinterpret_cast<const std::uint8_t*>(slab_base + ts->rel_offset);
#endif
    }
#if GLITTER_HAS_CUDA
    if (motion_guide_ && l.is_nvfp4) motion_guide_->bind(pref, l.w, l.k, l.n);
#endif
    return true;
  };

  auto load_self_attn = [&](const std::string& pref, AttnWeights& a) -> bool {
    a.qn = upload(pref + ".qn");
    a.kn = upload(pref + ".kn");
    return a.qn && a.kn && load_quant_lin(pref + ".qkv", a.qkv) &&
           load_quant_lin(pref + ".o", a.o) && load_bf16_lin(pref + ".g", a.g);
  };

  auto load_cross_attn = [&](const std::string& pref, AttnWeights& a) -> bool {
    a.qn = upload(pref + ".qn");
    a.kn = upload(pref + ".kn");
    return a.qn && a.kn && load_quant_lin(pref + ".q", a.q) &&
           load_quant_lin(pref + ".k", a.k) && load_quant_lin(pref + ".v", a.v) &&
           load_quant_lin(pref + ".o", a.o) && load_bf16_lin(pref + ".g", a.g);
  };

  if (!load_bf16_lin("v_patch", v_patch_) || !load_bf16_lin("v_proj_out", v_proj_out_) ||
      !load_bf16_lin("a_patch", a_patch_) || !load_bf16_lin("a_proj_out", a_proj_out_))
    return false;
  v_out_sst_ = upload("v_out_sst");
  a_out_sst_ = upload("a_out_sst");
  if (!v_out_sst_ || !a_out_sst_) return false;
  v_keyframe_emb_ = nullptr;
  if (const TensorView* tv_ke = gf.find("v_keyframe_emb"); tv_ke) {
    v_keyframe_emb_ = slab_base + tv_ke->rel_offset;
  }

  if (!load_adaln("v_adaln", v_adaln_) || !load_adaln("v_p_adaln", v_p_adaln_) ||
      !load_adaln("v_cass_adaln", v_cass_adaln_) || !load_adaln("v_cag_adaln", v_cag_adaln_) ||
      !load_adaln("a_adaln", a_adaln_) || !load_adaln("a_p_adaln", a_p_adaln_) ||
      !load_adaln("a_cass_adaln", a_cass_adaln_) || !load_adaln("a_cag_adaln", a_cag_adaln_))
    return false;

  blocks_.resize(static_cast<std::size_t>(cfg_.num_layers));
#if GLITTER_HAS_CUDA
  void* gate_tmp_dev = nullptr;
  std::vector<std::uint16_t> gate_pad_host;
  const bool quant_video_gates =
      cuda.ready() && cfg_.is_nvfp4 && ltx23_fp4_gate_enabled() &&
      kernels::ltx23::nvfp4_cublaslt_available();
  if (quant_video_gates) {
    gate_pad_host.resize(static_cast<std::size_t>(128) * cfg_.v_dim, 0u);
    (void)cudaMalloc(&gate_tmp_dev, gate_pad_host.size() * sizeof(std::uint16_t));
  }
  auto quant_gate_nvfp4 = [&](const std::string& pref, AttnWeights& a) -> bool {
    if (!quant_video_gates || !gate_tmp_dev || a.g.n != 32 || a.g.k != cfg_.v_dim) return true;
    const TensorView* tw = gf.find(pref + ".g.w");
    if (!tw || !tw->data) return true;
    const auto* src = reinterpret_cast<const std::uint16_t*>(tw->data);
    const std::size_t n_elems = static_cast<std::size_t>(a.g.n) * a.g.k;
    float amax = 0.0f;
    for (std::size_t idx = 0; idx < n_elems; ++idx) {
      amax = std::max(amax, std::fabs(bf16_bits_to_f32(src[idx])));
    }
    const float scale2 = std::max(amax, 1e-6f) / (448.0f * 6.0f);
    const float inv_s2 = 1.0f / scale2;
    std::fill(gate_pad_host.begin(), gate_pad_host.end(), std::uint16_t{0});
    for (std::size_t idx = 0; idx < n_elems; ++idx) {
      gate_pad_host[idx] = f32_to_bf16_bits(bf16_bits_to_f32(src[idx]) * inv_s2);
    }
    const std::size_t q_bytes = static_cast<std::size_t>(128) * (a.g.k >> 1);
    const std::size_t sf_bytes = kernels::ltx23::nvfp4_swizzled_sf_bytes(128, a.g.k);
    std::byte* q_dst = arena.alloc(q_bytes);
    std::byte* sf_dst = arena.alloc(sf_bytes);
    if (!q_dst || !sf_dst) {
      if (err_out) *err_out = "WeightArena exhausted allocating LTX-2.3 NVFP4 gate weights";
      return false;
    }
    cudaMemcpyAsync(gate_tmp_dev, gate_pad_host.data(),
                    gate_pad_host.size() * sizeof(std::uint16_t), cudaMemcpyHostToDevice,
                    cuda.stream());
    kernels::ltx23::launch_quant_fp4_swizzled_bf16(
        gate_tmp_dev, reinterpret_cast<std::uint8_t*>(q_dst),
        reinterpret_cast<std::uint8_t*>(sf_dst), 128, a.g.k, cuda.stream());
    cudaStreamSynchronize(cuda.stream());
    a.g_q.w = q_dst;
    a.g_q.sfb = reinterpret_cast<const std::uint8_t*>(sf_dst);
    a.g_q.b = a.g.b;
    a.g_q.s2 = scale2;
    a.g_q.n = 128;
    a.g_q.k = a.g.k;
    a.g_q.is_nvfp4 = true;
    return true;
  };
#endif
  for (int i = 0; i < cfg_.num_layers; ++i) {
    auto& b = blocks_[static_cast<std::size_t>(i)];
    const std::string p = "b" + std::to_string(i);
    b.v_sst = upload(p + ".v_sst");
    b.v_psst = upload(p + ".v_psst");
    b.v_avsst = upload(p + ".v_avsst");
    b.a_sst = upload(p + ".a_sst");
    b.a_psst = upload(p + ".a_psst");
    b.a_avsst = upload(p + ".a_avsst");
    if (!b.v_sst || !b.v_psst || !b.v_avsst || !b.a_sst || !b.a_psst || !b.a_avsst) return false;
    if (!load_self_attn(p + ".v1", b.v1) || !load_cross_attn(p + ".v2", b.v2) ||
        !load_quant_lin(p + ".vff.0", b.vff0) || !load_quant_lin(p + ".vff.2", b.vff2) ||
        !load_cross_attn(p + ".a2v", b.a2v) || !load_self_attn(p + ".a1", b.a1) ||
        !load_cross_attn(p + ".a2", b.a2) || !load_cross_attn(p + ".v2a", b.v2a) ||
        !load_quant_lin(p + ".aff.0", b.aff0) || !load_quant_lin(p + ".aff.2", b.aff2))
      return false;
#if GLITTER_HAS_CUDA
    if (!quant_gate_nvfp4(p + ".v1", b.v1) || !quant_gate_nvfp4(p + ".v2", b.v2) ||
        !quant_gate_nvfp4(p + ".a2v", b.a2v)) {
      if (gate_tmp_dev) cudaFree(gate_tmp_dev);
      return false;
    }
    if ((i & 3) == 3) maybe_yield_rt();
#endif
  }
#if GLITTER_HAS_CUDA
  if (gate_tmp_dev) cudaFree(gate_tmp_dev);
#endif

  weight_bytes_ += arena.used_bytes() - arena_start;

  // Load named prompts from prompts.glit (host memory; uploaded when prompt is selected)
  prompts_.clear();
  if (!prompts_glit_path.empty()) {
    ScopedGpuIoSuspend io_guard(gpu_yield_);
    if (!load_prompts_glit(prompts_glit_path, /*replace=*/true, nullptr, err_out)) return false;
  }

#if GLITTER_HAS_CUDA
  if (cuda.ready()) {
    use_cublaslt_nvfp4_ = cfg_.is_nvfp4 && kernels::ltx23::nvfp4_cublaslt_available();
    {
      ScopedGpuIoSuspend io_guard(gpu_yield_);
      if (!vae_dec_plan.empty() && !vae_dec_trt_.load(vae_dec_plan, err_out)) return false;
      if (!vae_enc_plan.empty() && !vae_enc_trt_.load(vae_enc_plan, err_out)) return false;
      if (!audio_enc_plan.empty() && !audio_enc_trt_.load(audio_enc_plan, err_out)) return false;
    }
    cudaStreamSynchronize(cuda.stream());
  }
#else
  (void)vae_dec_plan;
  (void)vae_enc_plan;
  (void)audio_enc_plan;
#endif

  if (!configure(rcfg_, cuda, err_out)) return false;
  if (init_default_prompt && !prompts_.empty()) {
    if (!set_prompt(prompts_.begin()->first, cuda, err_out)) return false;
  }
  return true;
}

#if GLITTER_HAS_CUDA
void Ltx23ModelSlot::invalidate_graphs() noexcept {
  audio_prepass_graph_.reset();
  for (int b = 0; b < 2; ++b) {
    graphs_warmed_[b] = false;
    bank_n_clean_[b] = -1;
    bank_s_v_[b] = -1;
    bank_guides_[b] = 0;
    bank_has_ref_kv_[b] = false;
    for (int s = 0; s <= kMaxSteps; ++s) {
      for (int sl = 0; sl < kDitSlices; ++sl) {
        dit_slice_graphs_[b][s][sl].reset();
      }
    }
  }
}
#endif

bool Ltx23ModelSlot::configure(const Ltx23RunConfig& rcfg, const CudaContext& cuda,
                               std::string* err_out) {
  rcfg_ = rcfg;
  if (rcfg_.num_steps < 1) rcfg_.num_steps = 4;
  if (rcfg_.num_steps > kMaxSteps) rcfg_.num_steps = kMaxSteps;
  if (rcfg_.guided_steps > 0) {
    // One slot for each prompt, filled anew for every step. Nothing is carried from the one to the other.
    rcfg_.num_steps = rcfg_.v2a_steps = 2;
    rcfg_.kv_carry_from_step = 0;
    rcfg_.ref_kv_sink = false;
    rcfg_.adaptive_steps = false;
  }
  negative_ctx_len_ = 0;
  active_steps_ = rcfg_.num_steps;
  high_runway_streak_ = 0;
  sigmas_ = default_sigmas(rcfg_.num_steps);
  if (const char* env_sig = std::getenv("GLITTER_LTX23_SIGMAS"); env_sig && env_sig[0]) {
    std::vector<float> parsed;
    const char* p = env_sig;
    while (*p) {
      while (*p == ' ' || *p == ',') ++p;
      if (!*p) break;
      char* end = nullptr;
      const float v = std::strtof(p, &end);
      if (end == p) break;
      parsed.push_back(v);
      p = end;
    }
    if (static_cast<int>(parsed.size()) == rcfg_.num_steps + 1) {
      sigmas_ = std::move(parsed);
    }
  }

  const int h_lat = rcfg_.height / 32;
  const int w_lat = rcfg_.width / 32;
  const int hw_lat = h_lat * w_lat;
  // Guide tokens do not occupy time in the audio encoder or the output video.
#if GLITTER_HAS_CUDA
  const int prefix = motion_guide_ ? motion_guide_->prefix : 0;
#else
  constexpr int prefix = 0;
#endif
  const int target_t = rcfg_.t_lat - prefix;
  const int decode_frames = 1 + 8 * (std::min(target_t, 16) - 1);
  const int f_pix = 1 + 8 * (target_t - 1);
  base_s_v_ = rcfg_.t_lat * hw_lat;
  const int guide_tok_alloc = rcfg_.ref_guide_neg1 ? rcfg_.guides * hw_lat : 0;
  max_s_v_ = base_s_v_ + guide_tok_alloc;
  cur_s_v_ = base_s_v_;
  cur_guides_ = 0;
  cur_s_a_ = f_pix;  // 25 Hz audio latent rate matches 25 fps video frames!
  cur_t_mel_ = f_pix * cfg_.audio_ds;
  cur_n_clean_ = rcfg_.carry_lat * hw_lat;

  const int max_ctx = [&]() {
    int cap = rcfg_.max_ctx;
    if (const char* env_ctx = std::getenv("GLITTER_LTX23_MAX_CTX")) {
      const int parsed = std::atoi(env_ctx);
      if (parsed > 0) cap = parsed;
    }
    // Always reserve at least `cap` (default 256) tokens even when `prompts_` is initially empty
    // (packs relying on on-the-fly Gemma-4 prompt encoding), preventing GPU slab overflow on first
    // dynamic prompt!
    int m = std::max(128, cap > 0 ? cap : 256);
    for (const auto& [_, pe] : prompts_) m = std::max(m, pe.s_ctx);
    if (cap > 0 && cap < m) m = cap;
    return m;
  }();
  allocated_max_ctx_ = max_ctx;

  const std::size_t sv = static_cast<std::size_t>(max_s_v_);
  const std::size_t sa = static_cast<std::size_t>(cur_s_a_);
  const std::size_t sc = static_cast<std::size_t>(max_ctx);
  const std::size_t vd = static_cast<std::size_t>(cfg_.v_dim);
  const std::size_t ad = static_cast<std::size_t>(cfg_.a_dim);
  const std::size_t vffn = static_cast<std::size_t>(cfg_.v_ffn);
  const std::size_t max_m = std::max({sv, sa, sc});
  const std::size_t act_fp4_bytes = align256(max_m * (cfg_.is_mxfp8 ? vffn : vffn >> 1));
  const std::size_t act_sf_bytes = align256(static_cast<std::size_t>((max_m + 127) & ~127u) *
                                            static_cast<std::size_t>(((vffn >> 4) + 3) & ~3u));

  const std::size_t n_steps = static_cast<std::size_t>(rcfg_.num_steps);
  const std::size_t nl = static_cast<std::size_t>(cfg_.num_layers);
  const int carry_tok_alloc =
      (rcfg_.kv_carry_from_step > 0 && rcfg_.carry_lat >= 2 && rcfg_.carry_lat < rcfg_.t_lat)
          ? ((rcfg_.carry_lat + (rcfg_.ref_guide_neg1 ? 1 : 0)) * hw_lat)
          : 0;
  cur_max_carry_tok_ = carry_tok_alloc;
  const std::size_t carry_kv_bytes =
      (carry_tok_alloc > 0)
          ? align256(nl * static_cast<std::size_t>(carry_tok_alloc) * vd * 2) * 2
          : 0u;
  cur_ref_kv_tok_ = rcfg_.ref_kv_sink ? hw_lat : 0;
  const std::size_t ref_kv_bytes =
      (cur_ref_kv_tok_ > 0)
          ? align256(nl * static_cast<std::size_t>(cur_ref_kv_tok_) * vd * 2) * 2
          : 0u;
  const std::size_t ref_rope_bytes =
      (cur_ref_kv_tok_ > 0)
          ? align256(static_cast<std::size_t>(cur_ref_kv_tok_) * (vd / 2) * 2 * 4)
          : 0u;

  // Exact per-block FP8 vs BF16 prompt K/V layout: FP8 layers (42/48 on SM121) use ~50.1% of BF16
  // bytes -> saves ~400 MiB inside `work_slab_` with zero runtime overhead!
  bool all_prompts_mod64 = true;
  for (const auto& [_, pe] : prompts_) {
    const int eff_sc = (rcfg_.max_ctx > 0 && rcfg_.max_ctx < pe.s_ctx) ? rcfg_.max_ctx : pe.s_ctx;
    if ((eff_sc % 64) != 0) {
      all_prompts_mod64 = false;
      break;
    }
  }
  bool pack_v_prompt_fp8 = false;
#if GLITTER_HAS_CUDA
  pack_v_prompt_fp8 =
      all_prompts_mod64 && use_cublaslt_nvfp4_ && rcfg_.use_fp8_attn &&
      ltx23_fp8_attn_enabled() && cfg_.v_dim == 4096 && cfg_.v_heads == 32 && ((sc % 64) == 0) &&
      (base_s_v_ & 127) == 0 && (max_s_v_ & 127) == 0 && blocks_.size() == nl;
#else
  (void)all_prompts_mod64;
#endif
  v_prompt_blk_off_.resize(nl, 0u);
  v_prompt_packed_fp8_ = pack_v_prompt_fp8;
  std::size_t vp_step_acc = 0u;
  const std::size_t vp_fp8_blk_bytes =
      align256(sc * vd) +
      align256(std::max<std::size_t>(1u, sc / 64u) * static_cast<std::size_t>(cfg_.v_heads) *
               sizeof(float));
  const std::size_t vp_bf16_blk_bytes = align256(sc * vd * 2u);
  for (std::size_t bi = 0; bi < nl; ++bi) {
    v_prompt_blk_off_[bi] = vp_step_acc;
    const bool blk_fp8 =
        pack_v_prompt_fp8 && blocks_[bi].v1.qkv.is_nvfp4 && blocks_[bi].v2.q.is_nvfp4;
    vp_step_acc += blk_fp8 ? vp_fp8_blk_bytes : vp_bf16_blk_bytes;
  }
  v_prompt_step_bytes_ = align256(vp_step_acc);

  const std::size_t total_work =
      align256(sv * cfg_.v_in_ch * 2) * 3 +
      align256(hw_lat * cfg_.v_in_ch * 2) +
      align256(static_cast<std::size_t>(std::max(rcfg_.carry_lat, 3)) * hw_lat * cfg_.v_in_ch * 2) +
      align256(sa * cfg_.a_in_ch * 2) +
      align256(sv * vd * 2) * 7 +  // vx, vx_pre_av, norm_v, q, k, v, attn_out
      align256(sa * ad * 2) * 2 +  // ax, norm_a
      align256(max_m * std::max(vffn, 3 * vd) * 2) +  // gemm_tmp
      align256(max_m * std::max(cfg_.v_heads, 128) * 2) +  // gate_logits (128-stride for NVFP4 TC!)
      align256(4 * vd * 2) +                // adaln_tmp
      align256(4 * 256 * 2) +               // sin_t_buf
      act_fp4_bytes + act_sf_bytes +
      // Precomputed per-step AdaLN tables
      n_steps * (align256(2 * 9 * vd * 2) + align256(2 * vd * 2) + align256(2 * vd * 2) +
                 align256(2 * 4 * vd * 2) + align256(ad * 2)) +
      align256(vd * 2) + align256(9 * ad * 2) + align256(ad * 2) + align256(2 * ad * 2) +
      align256(4 * ad * 2) +
      // RoPE tables
      align256(sv * (vd / 2) * 2 * 4) + ref_rope_bytes + align256(sv * (ad / 2) * 2 * 4) +
      align256(sa * (ad / 2) * 2 * 4) +
      // Prompt ctx + cached K/V
      align256(sc * vd * 2) + align256(sc * ad * 2) +
      align256(n_steps * v_prompt_step_bytes_) * 2 +
      align256(nl * sc * ad * 2) * 2 +
      // Per-chunk A2V cached K/V + Clean-Prefix Video KV Cache + Permanent Seed-Frame Ref KV Sink
      align256(nl * sa * ad * 2) * 2 + carry_kv_bytes + ref_kv_bytes +
      // TRT I/O buffers
      align256(sv * cfg_.v_in_ch * 4) +
      align256(static_cast<std::size_t>(3) * decode_frames * rcfg_.height * rcfg_.width * 4) +
      align256(static_cast<std::size_t>(3) * 17 * rcfg_.height * rcfg_.width * 4) +
      align256(static_cast<std::size_t>(3) * hw_lat * cfg_.v_in_ch * 4) +
      align256(static_cast<std::size_t>(2) * 512 * cfg_.audio_n_mels * 4) +
      align256(static_cast<std::size_t>(8) * 128 * 16 * 4) +
      align256(static_cast<std::size_t>(decode_frames) * rcfg_.height * rcfg_.width * 3) +
      align256(static_cast<std::size_t>(cfg_.v_in_ch) * 4) * 2 + 65536;

  const MemKind mkind = cuda.ready() ? MemKind::Device : MemKind::HostAligned;
  {
    const ScopedGpuIoSuspend no_gpu(gpu_yield_);
    if (!work_slab_.at_least(total_work, mkind)) {
      if (err_out) *err_out = "failed to allocate LTX-2.3 GPU workspace slab";
      return false;
    }
  }

  Bump ba{work_slab_.data(), work_slab_.data() + work_slab_.size_bytes()};
  v_lat_seq_ = ba.take<std::uint16_t>(sv * cfg_.v_in_ch);
  v_ref_seq_ = ba.take<std::uint16_t>(sv * cfg_.v_in_ch);
  v_end_ref_seq_ = ba.take<std::uint16_t>(hw_lat * cfg_.v_in_ch);
  v_vel_seq_ = ba.take<std::uint16_t>(sv * cfg_.v_in_ch);
  v_carry_seq_ = ba.take<std::uint16_t>(static_cast<std::size_t>(std::max(rcfg_.carry_lat, 3)) * hw_lat * cfg_.v_in_ch);
  v_anchor_mu_ = ba.take<float>(cfg_.v_in_ch);
  v_anchor_std_ = ba.take<float>(cfg_.v_in_ch);
  a_lat_seq_ = ba.take<std::uint16_t>(sa * cfg_.a_in_ch);
  vx_ = ba.take<std::uint16_t>(sv * vd);
  vx_pre_av_ = ba.take<std::uint16_t>(sv * vd);
  norm_v_ = ba.take<std::uint16_t>(sv * vd);
  q_buf_ = ba.take<std::uint16_t>(sv * vd);
  k_buf_ = ba.take<std::uint16_t>(sv * vd);
  v_buf_ = ba.take<std::uint16_t>(sv * vd);
  attn_out_ = ba.take<std::uint16_t>(sv * vd);
  ax_ = ba.take<std::uint16_t>(sa * ad);
  norm_a_ = ba.take<std::uint16_t>(sa * ad);
  gemm_tmp_ = ba.take<std::uint16_t>(max_m * std::max(vffn, 3 * vd));
  gate_logits_ = ba.take<std::uint16_t>(max_m * std::max(cfg_.v_heads, 128));
  adaln_tmp_ = ba.take<std::uint16_t>(4 * vd);
  sin_t_buf_ = ba.take<std::uint16_t>(4 * 256);
  act_fp4_ws_ = ba.take<std::uint8_t>(act_fp4_bytes);
  act_sf_ws_ = ba.take<std::uint8_t>(act_sf_bytes);

  for (int s = 0; s < rcfg_.num_steps; ++s) {
    v_t_mod_steps_[s] = ba.take<std::uint16_t>(2 * 9 * vd);
    v_t_emb_steps_[s] = ba.take<std::uint16_t>(2 * vd);
    v_pt_mod_steps_[s] = ba.take<std::uint16_t>(2 * vd);
    v_cass_mod_steps_[s] = ba.take<std::uint16_t>(2 * 4 * vd);
    a_cag_mod_steps_[s] = ba.take<std::uint16_t>(ad);
  }
  v_cag_mod_zero_ = ba.take<std::uint16_t>(vd);
  a_t_mod_zero_ = ba.take<std::uint16_t>(9 * ad);
  a_t_emb_zero_ = ba.take<std::uint16_t>(ad);
  a_pt_mod_zero_ = ba.take<std::uint16_t>(2 * ad);
  a_cass_mod_zero_ = ba.take<std::uint16_t>(4 * ad);

  v_rope3d_cs_ = ba.take<float>(sv * (vd / 2) * 2);
  v_ref_rope3d_cs_ =
      (cur_ref_kv_tok_ > 0) ? ba.take<float>(static_cast<std::size_t>(cur_ref_kv_tok_) * (vd / 2) * 2)
                            : nullptr;
  v_cross_rope1d_cs_ = ba.take<float>(sv * (ad / 2) * 2);
  a_rope1d_cs_ = ba.take<float>(sa * (ad / 2) * 2);

  v_ctx_dev_ = ba.take<std::uint16_t>(sc * vd);
  a_ctx_dev_ = ba.take<std::uint16_t>(sc * ad);
  v_prompt_k_cache_ = ba.take<std::uint8_t>(n_steps * v_prompt_step_bytes_);
  v_prompt_v_cache_ = ba.take<std::uint8_t>(n_steps * v_prompt_step_bytes_);
  a_prompt_k_cache_ = ba.take<std::uint16_t>(nl * sc * ad);
  a_prompt_v_cache_ = ba.take<std::uint16_t>(nl * sc * ad);

  a2v_k_cache_ = ba.take<std::uint16_t>(nl * sa * ad);
  a2v_v_cache_ = ba.take<std::uint16_t>(nl * sa * ad);
  if (carry_tok_alloc > 0) {
    v_carry_k_cache_ = ba.take<std::uint16_t>(nl * static_cast<std::size_t>(carry_tok_alloc) * vd);
    v_carry_v_cache_ = ba.take<std::uint16_t>(nl * static_cast<std::size_t>(carry_tok_alloc) * vd);
  } else {
    v_carry_k_cache_ = nullptr;
    v_carry_v_cache_ = nullptr;
  }
  if (cur_ref_kv_tok_ > 0) {
    v_ref_k_cache_ = ba.take<std::uint16_t>(nl * static_cast<std::size_t>(cur_ref_kv_tok_) * vd);
    v_ref_v_cache_ = ba.take<std::uint16_t>(nl * static_cast<std::size_t>(cur_ref_kv_tok_) * vd);
  } else {
    v_ref_k_cache_ = nullptr;
    v_ref_v_cache_ = nullptr;
  }
  has_ref_kv_ = false;
  has_speech_ref_kv_ = false;

  trt_vdec_in_ = ba.take<float>(static_cast<std::size_t>(base_s_v_) * cfg_.v_in_ch);
  trt_vdec_out_ = ba.take<float>(static_cast<std::size_t>(3) * decode_frames * rcfg_.height * rcfg_.width);
  trt_venc_in_ = ba.take<float>(static_cast<std::size_t>(3) * 17 * rcfg_.height * rcfg_.width);
  trt_venc_out_ = ba.take<float>(static_cast<std::size_t>(3) * hw_lat * cfg_.v_in_ch);
  trt_aenc_in_ = ba.take<float>(static_cast<std::size_t>(2) * 512 * cfg_.audio_n_mels);
  trt_aenc_out_ = ba.take<float>(static_cast<std::size_t>(8) * 128 * 16);
  rgb_u8_dev_ = ba.take<std::uint8_t>(static_cast<std::size_t>(decode_frames) * rcfg_.height * rcfg_.width * 3);

  if (!rgb_u8_dev_) {
    if (err_out) *err_out = "LTX-2.3 workspace slab bump overflow";
    return false;
  }

  // Precompute exact FP64 Split-RoPE tables on host and upload once!
  // When ref_guide_neg1=true, slot 0 holds the out-of-clip ImageGuide(frame_idx=-1) plane at
  // exact t_mid = -0.5 / fps (-0.02s), followed by slots 1..t_lat for the chunk's video latents!
  std::vector<float> v3d_base;
  // A guided pass packs the 8x8 guide tokens before the 16x16 target.
  // Both start at t=0 and cover the same spatial extent.
  build_video_split_rope_cs(target_t, h_lat, w_lat, cfg_.fps, cfg_.v_dim, cfg_.rope_theta,
                            cfg_.v_max_pos, v3d_base);
  if (prefix) {
    std::vector<float> guide;
    build_video_split_rope_cs(target_t, h_lat / 2, w_lat / 2, cfg_.fps, cfg_.v_dim,
                              cfg_.rope_theta, cfg_.v_max_pos, guide, 64.0f);
    v3d_base.insert(v3d_base.begin(), guide.begin(), guide.end());
  }
  std::vector<float> v3d_cs;
  if (rcfg_.ref_guide_neg1) {
    std::vector<float> guide_cs;
    build_video_frame_split_rope_cs(-0.5f / cfg_.fps, h_lat, w_lat, cfg_.v_dim, cfg_.rope_theta,
                                    cfg_.v_max_pos, guide_cs);
    v3d_cs.reserve(rcfg_.guides * guide_cs.size() + v3d_base.size());
    for (int g = 0; g < rcfg_.guides; ++g) v3d_cs.insert(v3d_cs.end(), guide_cs.begin(), guide_cs.end());
    v3d_cs.insert(v3d_cs.end(), v3d_base.begin(), v3d_base.end());
  } else {
    v3d_cs = std::move(v3d_base);
  }

  // Video cross-RoPE 1D: temporal midpoints repeated per spatial token
  std::vector<float> v_t_mids;
  v_t_mids.reserve(sv);
  if (rcfg_.ref_guide_neg1) {
    const float g_mid = -0.5f / cfg_.fps;
    v_t_mids.insert(v_t_mids.end(), guide_tok_alloc, g_mid);
  }
  const auto append_times = [&](int pixels) {
    for (int f = 0; f < target_t; ++f) {
      const float fs = static_cast<float>(std::max(0, f * 8 + 1 - 8)) / cfg_.fps;
      const float fe = static_cast<float>(f * 8 + 1) / cfg_.fps;
      v_t_mids.insert(v_t_mids.end(), pixels, 0.5f * (fs + fe));
    }
  };
  if (prefix) append_times(hw_lat / 4);
  append_times(hw_lat);
  std::vector<float> vc1d_cs;
  build_1d_split_rope_cs(v_t_mids, cfg_.a_dim, cfg_.rope_theta, cfg_.cross_max_pos, vc1d_cs);

  // Audio 1D RoPE: causal audio timings in seconds
  std::vector<float> a_t_mids(sa);
  for (int t = 0; t < cur_s_a_; ++t) {
    const float ts = static_cast<float>(std::max(0, t * cfg_.audio_ds + 1 - cfg_.audio_ds)) *
                     static_cast<float>(cfg_.audio_hop) / static_cast<float>(cfg_.audio_sr);
    const float te = static_cast<float>(std::max(0, (t + 1) * cfg_.audio_ds + 1 - cfg_.audio_ds)) *
                     static_cast<float>(cfg_.audio_hop) / static_cast<float>(cfg_.audio_sr);
    a_t_mids[static_cast<std::size_t>(t)] = 0.5f * (ts + te);
  }
  std::vector<float> a1d_cs;
  build_1d_split_rope_cs(a_t_mids, cfg_.a_dim, cfg_.rope_theta, cfg_.a_max_pos, a1d_cs);

#if GLITTER_HAS_CUDA
  if (cuda.ready()) {
    invalidate_graphs();
    cudaStream_t stream = cuda.stream();
    cudaMemcpyAsync(v_rope3d_cs_, v3d_cs.data(), v3d_cs.size() * sizeof(float),
                    cudaMemcpyHostToDevice, stream);
    cudaMemcpyAsync(v_cross_rope1d_cs_, vc1d_cs.data(), vc1d_cs.size() * sizeof(float),
                    cudaMemcpyHostToDevice, stream);
    cudaMemcpyAsync(a_rope1d_cs_, a1d_cs.data(), a1d_cs.size() * sizeof(float),
                    cudaMemcpyHostToDevice, stream);
    cur_guide_frame_.fill(-1);

    // Pre-warm cuBLASLt NVFP4 top-16 autotuner for ALL active DiT shapes (base + guide + noisy KV-carry)!
    if (use_cublaslt_nvfp4_ || cfg_.is_mxfp8) {
      std::vector<std::array<int, 4>> shapes;
      auto push_v_shapes = [&](int m_tok) {
        shapes.push_back({m_tok, 3 * cfg_.v_dim, cfg_.v_dim, 0});
        shapes.push_back({m_tok, 3 * cfg_.v_dim, cfg_.v_dim, 1});
        shapes.push_back({m_tok, cfg_.v_dim, cfg_.v_dim, 0});
        shapes.push_back({m_tok, cfg_.v_ffn, cfg_.v_dim, 0});
        shapes.push_back({m_tok, cfg_.v_ffn, cfg_.v_dim, 2});
        shapes.push_back({m_tok, cfg_.v_dim, cfg_.v_ffn, 0});
        shapes.push_back({m_tok, cfg_.a_dim, cfg_.v_dim, 0});
        shapes.push_back({m_tok, cfg_.a_dim, cfg_.v_dim, 1});
        shapes.push_back({m_tok, cfg_.v_dim, cfg_.a_dim, 0});
        shapes.push_back({m_tok, 128, cfg_.v_dim, 0});
      };
      push_v_shapes(base_s_v_);
      if (max_s_v_ != base_s_v_) push_v_shapes(max_s_v_);
      shapes.push_back({cur_s_a_, 3 * cfg_.a_dim, cfg_.a_dim, 0});
      shapes.push_back({cur_s_a_, cfg_.a_dim, cfg_.a_dim, 0});
      shapes.push_back({cur_s_a_, cfg_.a_ffn, cfg_.a_dim, 0});
      shapes.push_back({cur_s_a_, cfg_.a_ffn, cfg_.a_dim, 2});
      shapes.push_back({cur_s_a_, cfg_.a_dim, cfg_.a_ffn, 0});
      shapes.push_back({max_ctx, cfg_.v_dim, cfg_.v_dim, 0});
      shapes.push_back({max_ctx, cfg_.a_dim, cfg_.a_dim, 0});
      if (carry_tok_alloc > 0 && max_s_v_ > carry_tok_alloc) {
        push_v_shapes(max_s_v_ - carry_tok_alloc);
      }
      if (rcfg_.ref_guide_neg1 && max_s_v_ > 2 * hw_lat && 2 * hw_lat != carry_tok_alloc) {
        push_v_shapes(max_s_v_ - 2 * hw_lat);
      }
      if (cfg_.is_mxfp8) {  // bias and GELU come after it, so there is one kind of each shape
        std::erase_if(shapes, [](const auto& s) { return s[3] != 0; });
        for (auto& s : shapes) s[3] = 0x80;
      }
      int raw_shapes[64][4]{};
      const std::size_t n_sh = std::min<std::size_t>(shapes.size(), 64);
      for (std::size_t i = 0; i < n_sh; ++i) {
        for (int j = 0; j < 4; ++j) raw_shapes[i][j] = shapes[i][j];
      }
      // Pre-warm one shape at a time with cooperative RT/FG-LLM yielding so even a cold
      // dormant LTX-2.5 swap-in never stalls live voice/video/LLM!
      for (std::size_t i = 0; i < n_sh; ++i) {
        kernels::ltx23::nvfp4_cublaslt_prewarm(&raw_shapes[i], 1, stream);
        maybe_yield_rt();
      }
    }

    if (!precompute_schedule_adaln(stream)) {
      if (err_out) *err_out = "LTX-2.3 schedule AdaLN precompute failed";
      return false;
    }
    prompt_kv_valid_ = false;
    if (!active_prompt_.empty()) {
      if (!set_prompt(active_prompt_, cuda, err_out)) return false;
    }
    cudaStreamSynchronize(stream);
  }
#endif
  return true;
}

#if GLITTER_HAS_CUDA
bool Ltx23ModelSlot::run_bf16_lin(const void* in, const Bf16Lin& l, void* dst, int m, int act_mode,
                                  cudaStream_t stream) {
  if (!kernels::ltx23::gemm_bf16_tn(in, l.w, gemm_tmp_, m, l.n, l.k, stream)) return false;
  kernels::ltx23::launch_epilogue_bf16(gemm_tmp_, l.b, nullptr, nullptr, dst, m, l.n, 0, 1, 1,
                                       act_mode, 0, 0, stream);
  return true;
}

bool Ltx23ModelSlot::run_adaln_mlp(const void* sin_t_bf16, const AdaLnWeights& w, void* mod_out,
                                   void* emb_out, int rows, cudaStream_t stream) {
  // h1 = SiLU(l1(sin_t)); emb = l2(h1); mod = lin(SiLU(emb))
  if (!run_bf16_lin(sin_t_bf16, w.l1, adaln_tmp_, rows, 3, stream)) return false;
  if (!run_bf16_lin(adaln_tmp_, w.l2, emb_out, rows, 0, stream)) return false;
  kernels::ltx23::launch_epilogue_bf16(emb_out, nullptr, nullptr, nullptr, adaln_tmp_, rows, w.l2.n,
                                       0, 1, 1, 3, 0, 0, stream);
  return run_bf16_lin(adaln_tmp_, w.lin, mod_out, rows, 0, stream);
}

bool Ltx23ModelSlot::run_quant_lin_prequant(const std::uint8_t* act_fp4, const std::uint8_t* act_sf,
                                            const void* act_bf16_fallback, const QuantLin& l,
                                            void* out_bf16, int m, cudaStream_t stream,
                                            const void* bias_opt) {
  if (l.is_nvfp4 && use_cublaslt_nvfp4_) {
    const bool ok = kernels::ltx23::nvfp4_cublaslt_gemm_prequant_bias_tn(
        act_fp4, act_sf, static_cast<const std::uint8_t*>(l.w), l.sfb, l.s2, bias_opt, out_bf16, m,
        l.n, l.k, stream);
    if (!ok || !motion_guide_) return ok;
    return motion_guide_->apply(act_fp4, act_sf, l.w, out_bf16, m, l.k, l.n, stream);
  }
  if (l.is_mxfp8) {
    return kernels::ltx23::mxfp8_cublaslt_gemm_tn(act_bf16_fallback, act_fp4_ws_, act_sf_ws_,
                                                  static_cast<const std::uint8_t*>(l.w), l.sfb,
                                                  out_bf16, m, l.n, l.k, stream);
  }
  return kernels::ltx23::gemm_bf16_tn(act_bf16_fallback, l.w, out_bf16, m, l.n, l.k, stream);
}

bool Ltx23ModelSlot::precompute_schedule_adaln(cudaStream_t stream) {
  // Precompute ALL AdaLN MLP outputs for [t=0.0, t=sigma_s] ONCE per schedule!
  const auto sin_zero = sinusoidal_ltx23_bf16(0.0f);

  // Audio-side AdaLN (audio is frozen at sigma_a = 0.0)
  cudaMemcpyAsync(sin_t_buf_, sin_zero.data(), 256 * 2, cudaMemcpyHostToDevice, stream);
  if (!run_adaln_mlp(sin_t_buf_, a_adaln_, a_t_mod_zero_, a_t_emb_zero_, 1, stream)) return false;
  if (!run_adaln_mlp(sin_t_buf_, a_p_adaln_, a_pt_mod_zero_, adaln_tmp_, 1, stream)) return false;
  if (!run_adaln_mlp(sin_t_buf_, a_cass_adaln_, a_cass_mod_zero_, adaln_tmp_, 1, stream))
    return false;
  // Video A2V cross-gate receives cross_modality.sigma = audio.sigma = 0.0!
  if (!run_adaln_mlp(sin_t_buf_, v_cag_adaln_, v_cag_mod_zero_, adaln_tmp_, 1, stream))
    return false;

  for (int s = 0; s < rcfg_.num_steps; ++s) {
    if (!precompute_step_adaln(s, sigmas_[static_cast<std::size_t>(s)], stream)) return false;
  }
  return true;
}

bool Ltx23ModelSlot::precompute_step_adaln(int slot, float sigma, cudaStream_t stream) {
  const auto sin_zero = sinusoidal_ltx23_bf16(0.0f);
  const auto sin_sig = sinusoidal_ltx23_bf16(sigma * cfg_.timestep_scale);
  std::vector<std::uint16_t> two_t(512);
  std::memcpy(two_t.data(), sin_zero.data(), 256 * 2);
  std::memcpy(two_t.data() + 256, sin_sig.data(), 256 * 2);
  cudaMemcpyAsync(sin_t_buf_, two_t.data(), 512 * 2, cudaMemcpyHostToDevice, stream);

  if (!run_adaln_mlp(sin_t_buf_, v_adaln_, v_t_mod_steps_[slot], v_t_emb_steps_[slot], 2, stream))
    return false;
  if (!run_adaln_mlp(sin_t_buf_, v_cass_adaln_, v_cass_mod_steps_[slot], adaln_tmp_, 2, stream))
    return false;

  // Prompt AdaLN receives scalar modality.sigma (row 1 = sin_sig)
  const void* sin_sig_dev = static_cast<const std::byte*>(sin_t_buf_) + 256 * 2;
  if (!run_adaln_mlp(sin_sig_dev, v_p_adaln_, v_pt_mod_steps_[slot], adaln_tmp_, 1, stream))
    return false;

  const auto sin_av_sig = sinusoidal_ltx23_bf16(sigma * cfg_.av_ca_timestep_scale);
  cudaMemcpyAsync(sin_t_buf_, sin_av_sig.data(), 256 * 2, cudaMemcpyHostToDevice, stream);
  if (!run_adaln_mlp(sin_t_buf_, a_cag_adaln_, a_cag_mod_steps_[slot], adaln_tmp_, 1, stream))
    return false;
  return true;
}

bool Ltx23ModelSlot::precompute_prompt_kv(cudaStream_t stream, int only_step) {
  if (active_ctx_len_ <= 0) return false;
  const int sc = active_ctx_len_;
  const int nl = cfg_.num_layers;
  const std::size_t a_slot = static_cast<std::size_t>(sc) * cfg_.a_dim * 2;

  // 1. Audio attn2 K/V (1 copy at sigma_a = 0.0)
  for (int bi = 0; bi < nl; ++bi) {
    const auto& blk = blocks_[static_cast<std::size_t>(bi)];
    const bool a2_fp4 = use_cublaslt_nvfp4_ && blk.a2.k.is_nvfp4 && blk.a2.v.is_nvfp4;
    auto* k_dst = static_cast<std::byte*>(a_prompt_k_cache_) + static_cast<std::size_t>(bi) * a_slot;
    auto* v_dst = static_cast<std::byte*>(a_prompt_v_cache_) + static_cast<std::size_t>(bi) * a_slot;
    kernels::ltx23::launch_prompt_adaln_quant_fp4_bf16(
        a_ctx_dev_, blk.a_psst, a_pt_mod_zero_, a2_fp4 ? nullptr : norm_a_,
        a2_fp4 ? act_fp4_ws_ : nullptr, a2_fp4 ? act_sf_ws_ : nullptr,
        sc, cfg_.a_dim, stream);
    if (!run_quant_lin_prequant(act_fp4_ws_, act_sf_ws_, norm_a_, blk.a2.k, gemm_tmp_, sc, stream))
      return false;
    kernels::ltx23::launch_bias_rmsnorm_splitrope_bf16(gemm_tmp_, blk.a2.k.b, blk.a2.kn, nullptr,
                                                       k_dst, sc, cfg_.a_dim, cfg_.a_heads,
                                                       cfg_.a_head_dim, cfg_.norm_eps, stream);
    if (!run_quant_lin_prequant(act_fp4_ws_, act_sf_ws_, norm_a_, blk.a2.v, gemm_tmp_, sc, stream))
      return false;
    kernels::ltx23::launch_epilogue_bf16(gemm_tmp_, blk.a2.v.b, nullptr, nullptr, v_dst, sc,
                                         cfg_.a_dim, 0, 1, 1, 0, 0, 0, stream);
  }
  maybe_yield_rt();

  // 2. Video attn2 K/V (1 copy per schedule step -> 0.00 ms during every frame!)
  // When SM121 FP8 attention is active, pre-quantize K (per-BC64-tile) and transposed V right into
  // the existing cache slots (only 50.1% of BF16 bytes -> zero extra VRAM, zero runtime KV cost!).
  // Full-BF16 mixed-precision blocks (e.g. blocks 42..47) always keep exact BF16 prompt K/V!
  const bool quant_v_prompt_fp8 = use_cublaslt_nvfp4_ && rcfg_.use_fp8_attn &&
                                  ltx23_fp8_attn_enabled() && cfg_.v_dim == 4096 &&
                                  cfg_.v_heads == 32 && (sc % 64) == 0 &&
                                  (base_s_v_ & 127) == 0 && (max_s_v_ & 127) == 0;
  if (v_prompt_packed_fp8_ && !quant_v_prompt_fp8) {
    return false;
  }
  const std::size_t v_fp8_bytes = align256(static_cast<std::size_t>(sc) * cfg_.v_dim);
  const int first = std::max(0, only_step);
  const int last = only_step < 0 ? rcfg_.num_steps : only_step + 1;
  for (int s = first; s < last; ++s) {
    const std::size_t step_off = static_cast<std::size_t>(s) * v_prompt_step_bytes_;
    for (int bi = 0; bi < nl; ++bi) {
      const auto& blk = blocks_[static_cast<std::size_t>(bi)];
      const bool v2_fp4 = use_cublaslt_nvfp4_ && blk.v2.k.is_nvfp4 && blk.v2.v.is_nvfp4;
      const bool blk_prompt_fp8 = quant_v_prompt_fp8 && blk.v1.qkv.is_nvfp4 && blk.v2.q.is_nvfp4;
      const std::size_t blk_off = v_prompt_blk_off_[static_cast<std::size_t>(bi)];
      auto* k_dst = static_cast<std::byte*>(v_prompt_k_cache_) + step_off + blk_off;
      auto* v_dst = static_cast<std::byte*>(v_prompt_v_cache_) + step_off + blk_off;
      kernels::ltx23::launch_prompt_adaln_quant_fp4_bf16(
          v_ctx_dev_, blk.v_psst, v_pt_mod_steps_[s], v2_fp4 ? nullptr : norm_v_,
          v2_fp4 ? act_fp4_ws_ : nullptr, v2_fp4 ? act_sf_ws_ : nullptr,
          sc, cfg_.v_dim, stream);
      if (!run_quant_lin_prequant(act_fp4_ws_, act_sf_ws_, norm_v_, blk.v2.k, gemm_tmp_, sc,
                                  stream))
        return false;
      if (blk_prompt_fp8) {
        kernels::ltx23::launch_bias_rmsnorm_splitrope_bf16(gemm_tmp_, blk.v2.k.b, blk.v2.kn,
                                                           nullptr, gemm_tmp_, sc, cfg_.v_dim,
                                                           cfg_.v_heads, cfg_.v_head_dim,
                                                           cfg_.norm_eps, stream);
        auto* k_fp8 = reinterpret_cast<std::uint8_t*>(k_dst);
        auto* k_sc = reinterpret_cast<float*>(k_dst + v_fp8_bytes);
        kernels::ltx23::launch_quant_k_fp8_per_tile64(gemm_tmp_, k_fp8, k_sc, sc, cfg_.v_heads,
                                                      stream);
      } else {
        kernels::ltx23::launch_bias_rmsnorm_splitrope_bf16(gemm_tmp_, blk.v2.k.b, blk.v2.kn,
                                                           nullptr, k_dst, sc, cfg_.v_dim,
                                                           cfg_.v_heads, cfg_.v_head_dim,
                                                           cfg_.norm_eps, stream);
      }
      if (!run_quant_lin_prequant(act_fp4_ws_, act_sf_ws_, norm_v_, blk.v2.v, gemm_tmp_, sc,
                                  stream))
        return false;
      if (blk_prompt_fp8) {
        kernels::ltx23::launch_epilogue_bf16(gemm_tmp_, blk.v2.v.b, nullptr, nullptr, gemm_tmp_, sc,
                                             cfg_.v_dim, 0, 1, 1, 0, 0, 0, stream);
        auto* vt_fp8 = reinterpret_cast<std::uint8_t*>(v_dst);
        auto* v_sc = reinterpret_cast<float*>(v_dst + v_fp8_bytes);
        kernels::ltx23::launch_quant_transpose_v_fp8_tile64(gemm_tmp_, cfg_.v_dim, sc, cfg_.v_heads,
                                                            vt_fp8, v_sc, stream);
      } else {
        kernels::ltx23::launch_epilogue_bf16(gemm_tmp_, blk.v2.v.b, nullptr, nullptr, v_dst, sc,
                                             cfg_.v_dim, 0, 1, 1, 0, 0, 0, stream);
      }
    }
    maybe_yield_rt();
  }
  prompt_kv_is_fp8_ = quant_v_prompt_fp8;
  prompt_kv_valid_ = true;
  return true;
}

bool Ltx23ModelSlot::precompute_ref_kv(cudaStream_t stream, bool use_existing_a2v) {
  const int h_lat = rcfg_.height / 32;
  const int w_lat = rcfg_.width / 32;
  const int m = h_lat * w_lat;
  const int vd = cfg_.v_dim;
  const int vh = cfg_.v_heads;
  const int vhd = cfg_.v_head_dim;
  const int sc = active_ctx_len_;
  const float eps = cfg_.norm_eps;

  // The reference cache is consumed only by continuation chunks. Long
  // single shots never need it and exceed the one-window mel buffer.
  if (cur_t_mel_ > 512) {
    has_ref_kv_ = false;
    has_speech_ref_kv_ = false;
    return true;
  }
  if (!has_ref_latent_ || !prompt_kv_valid_ || !v_ref_k_cache_ || !v_ref_v_cache_ ||
      !v_ref_rope3d_cs_ || blocks_.empty() || m != cur_ref_kv_tok_ || m <= 0) {
    return true;
  }
  const bool all_nvfp4 = !blocks_.empty() && blocks_.front().v1.qkv.is_nvfp4 &&
                         blocks_.back().v1.qkv.is_nvfp4;
  const bool use_fused = use_cublaslt_nvfp4_ && all_nvfp4 && ((m & 127) == 0) && vd == 4096 && vh == 32;
  if (!use_fused) {
    has_ref_kv_ = false;
    has_speech_ref_kv_ = false;
    return true;
  }

  std::vector<float> ref_cs;
  build_video_frame_split_rope_cs(rcfg_.ref_kv_t_pos, h_lat, w_lat, vd, cfg_.rope_theta,
                                  cfg_.v_max_pos, ref_cs);
  cudaMemcpyAsync(v_ref_rope3d_cs_, ref_cs.data(), ref_cs.size() * sizeof(float),
                  cudaMemcpyHostToDevice, stream);

  const bool use_fp8_v1 = rcfg_.use_fp8_attn && ltx23_fp8_attn_enabled() && ((m % 64) == 0);
  const bool use_fp8_v2 = prompt_kv_is_fp8_ && ((sc % 64) == 0);
  const bool use_fp4_gate = ltx23_fp4_gate_enabled() && blocks_[0].v1.g_q.is_nvfp4;
  const int v_gate_stride = use_fp4_gate ? 128 : vh;
  const int a2v_gate_stride = use_fp4_gate ? 128 : cfg_.a_heads;
  const void* v_t_mod = v_t_mod_steps_[0];      // Row 0 = sigma=0 clean AdaLN modulation!
  const void* v_cass_mod = v_cass_mod_steps_[0];  // Row 0 = sigma=0 clean cross-modality modulation!
  const int eff_n_clean = m;
  const int eff_k_ts = 1;
  const int sa = cur_s_a_;
  const int ad = cfg_.a_dim;
  const int ah = cfg_.a_heads;
  const int ahd = cfg_.a_head_dim;

  // Populate audio K/V (`a2v_k_cache_` / `a2v_v_cache_`) ONCE (or reuse live Chunk-0 speech A2V
  // when `use_existing_a2v` is true!) so v_ref traverses the 100% exact LTX-2.3 full-DiT block
  // (v1 + v2 + a2v + vff) with ZERO Gaussian noise and ZERO leaked Chunk-0 blink/expression!
  bool use_silent_a2v = use_existing_a2v && a2v_k_cache_ && a2v_v_cache_ && sa > 0;
  if (!use_existing_a2v && audio_enc_trt_.valid() && a2v_k_cache_ && a2v_v_cache_ && sa > 0 &&
      cur_t_mel_ > 0) {
    const std::size_t ch_elems = static_cast<std::size_t>(cur_t_mel_) * cfg_.audio_n_mels;
    std::vector<float> sil_mel(2 * ch_elems, std::log(1e-5f));
    cudaMemcpyAsync(trt_aenc_in_, sil_mel.data(), sil_mel.size() * sizeof(float),
                    cudaMemcpyHostToDevice, stream);
    if (audio_enc_trt_.set_input_shape("mel", {1, 2, cur_t_mel_, cfg_.audio_n_mels}) &&
        audio_enc_trt_.set_tensor("mel", trt_aenc_in_) &&
        audio_enc_trt_.set_tensor("audio_latents", trt_aenc_out_) &&
        audio_enc_trt_.enqueue(stream)) {
      std::vector<std::int64_t> a_out_dims;
      (void)audio_enc_trt_.get_tensor_shape("audio_latents", a_out_dims);
      const int enc_ta = (a_out_dims.size() >= 3 && a_out_dims[2] > 0)
                             ? static_cast<int>(a_out_dims[2])
                             : sa;
      const int out_ta = std::min(sa, enc_ta);
      cudaMemsetAsync(a_lat_seq_, 0, static_cast<std::size_t>(sa) * cfg_.a_in_ch * 2, stream);
      kernels::ltx23::launch_audio_patchify_slice_bf16(trt_aenc_out_, a_lat_seq_, 8, enc_ta, 0,
                                                       out_ta, 16, stream);
      cudaStreamSynchronize(stream);  // ensure sil_mel stays alive until H2D finishes
      if (run_audio_prepass_body(stream)) {
        use_silent_a2v = true;
      }
    }
  }

  const std::size_t ref_kv_slot = static_cast<std::size_t>(cur_ref_kv_tok_) * vd * 2;
  const std::size_t ref_fp8_bytes = align256(static_cast<std::size_t>(cur_ref_kv_tok_) * vd);
  const std::size_t m_fp8_bytes = align256(static_cast<std::size_t>(m) * vd);
  const std::size_t vp_fp8_bytes = align256(static_cast<std::size_t>(sc) * vd);
  const std::size_t a2v_slot = static_cast<std::size_t>(sa) * ad * 2;

  auto* q_fp8_buf = static_cast<std::uint8_t*>(q_buf_);
  auto* q_sc_buf = reinterpret_cast<float*>(q_fp8_buf + m_fp8_bytes);
  auto* k_fp8_buf = static_cast<std::uint8_t*>(k_buf_);
  auto* k_sc_buf = reinterpret_cast<float*>(k_fp8_buf + m_fp8_bytes);
  auto* vt_fp8_buf = static_cast<std::uint8_t*>(v_buf_);
  auto* v_sc_buf = reinterpret_cast<float*>(vt_fp8_buf + m_fp8_bytes);

  if (!run_bf16_lin(v_ref_seq_, v_patch_, vx_, m, 0, stream)) return false;
  if (v_keyframe_emb_) {
    kernels::ltx23::launch_add_row_bias_bf16(vx_, v_keyframe_emb_, m, vd, stream);
  }

  if (use_fp4_gate) {
    kernels::ltx23::launch_rmsnorm_adaln_dual_bf16_fp4(
        vx_, blocks_[0].v_sst, v_t_mod, nullptr, act_fp4_ws_, act_sf_ws_, m, vd, eff_n_clean,
        eff_k_ts, 9, /*shift=*/0, /*scale=*/1, eps, stream);
    if (!run_quant_lin_prequant(act_fp4_ws_, act_sf_ws_, nullptr, blocks_[0].v1.g_q, gate_logits_,
                                m, stream))
      return false;
  } else {
    kernels::ltx23::launch_rmsnorm_adaln_fp4_gate(
        vx_, blocks_[0].v_sst, v_t_mod, blocks_[0].v1.g.w, gate_logits_, act_fp4_ws_, act_sf_ws_, m,
        vd, vh, eff_n_clean, eff_k_ts, 9, /*shift=*/0, /*scale=*/1, eps, stream);
  }

  for (int bi = 0; bi < cfg_.num_layers; ++bi) {
    const auto& blk = blocks_[static_cast<std::size_t>(bi)];
    if (!run_quant_lin_prequant(act_fp4_ws_, act_sf_ws_, nullptr, blk.v1.qkv, gemm_tmp_, m, stream,
                                blk.v1.qkv.b))
      return false;

    const void* v1 =
        static_cast<const std::byte*>(gemm_tmp_) + static_cast<std::size_t>(2 * vd) * 2;
    auto* rk_slot = static_cast<std::uint8_t*>(v_ref_k_cache_) +
                    static_cast<std::size_t>(bi) * ref_kv_slot;
    auto* rv_slot = static_cast<std::uint8_t*>(v_ref_v_cache_) +
                    static_cast<std::size_t>(bi) * ref_kv_slot;

    if (use_fp8_v1) {
      kernels::ltx23::launch_qk_rmsnorm_splitrope_strided_to_fp8(
          gemm_tmp_, blk.v1.qn, blk.v1.kn, v_ref_rope3d_cs_, q_fp8_buf, q_sc_buf, k_fp8_buf,
          k_sc_buf, m, vd, vh, vhd, eps, stream, rk_slot,
          reinterpret_cast<float*>(rk_slot + ref_fp8_bytes), m);
      kernels::ltx23::launch_quant_transpose_v_fp8_tile64(
          v1, 3 * vd, m, vh, vt_fp8_buf, v_sc_buf, stream, rv_slot,
          reinterpret_cast<float*>(rv_slot + ref_fp8_bytes), m / 64);
      if (bi + 1 == cfg_.num_layers) break;
      kernels::ltx23::launch_flash_attn_d128_full_fp8_gated_fp4(
          q_fp8_buf, q_sc_buf, k_fp8_buf, k_sc_buf, vt_fp8_buf, v_sc_buf, gate_logits_, blk.v1.g.b,
          act_fp4_ws_, act_sf_ws_, m, m, vh, /*per_tile_k_scale=*/false, nullptr, nullptr, nullptr,
          nullptr, 0, stream, 0, 0.0f, v_gate_stride);
    } else {
      kernels::ltx23::launch_qk_rmsnorm_splitrope_strided_bf16(
          gemm_tmp_, blk.v1.qn, blk.v1.kn, v_ref_rope3d_cs_, m, vd, vh, vhd, eps, stream, rk_slot,
          rv_slot, m);
      if (bi + 1 == cfg_.num_layers) break;
      const void* k1 = static_cast<const std::byte*>(gemm_tmp_) + static_cast<std::size_t>(vd) * 2;
      kernels::ltx23::launch_flash_attn_d128_gated_fp4(
          gemm_tmp_, k1, v1, 3 * vd, 3 * vd, gate_logits_, blk.v1.g.b, act_fp4_ws_, act_sf_ws_, m,
          m, vh, nullptr, nullptr, 0, stream, 0, 0.0f, v_gate_stride);
    }

    if (!run_quant_lin_prequant(act_fp4_ws_, act_sf_ws_, nullptr, blk.v1.o, gemm_tmp_, m, stream))
      return false;

    // Fused v1.o resid + v2 norm/gate
    if (use_fp4_gate) {
      kernels::ltx23::launch_resid_gate_rmsnorm_adaln_fp4(
          gemm_tmp_, blk.v1.o.b, blk.v_sst, v_t_mod, vx_, /*resid_mode=*/2, /*resid_slots=*/9,
          /*resid_gate=*/2, blk.v_sst, v_t_mod, /*next_slots=*/9, /*next_shift=*/6,
          /*next_scale=*/7, nullptr, act_fp4_ws_, act_sf_ws_, m, vd, eff_n_clean, eff_k_ts, eps,
          stream);
      if (!run_quant_lin_prequant(act_fp4_ws_, act_sf_ws_, nullptr, blk.v2.g_q, gate_logits_, m,
                                  stream))
        return false;
    } else {
      kernels::ltx23::launch_resid_gate_rmsnorm_adaln_fp4_gate(
          gemm_tmp_, blk.v1.o.b, blk.v_sst, v_t_mod, vx_, /*resid_mode=*/2, /*resid_slots=*/9,
          /*resid_gate=*/2, blk.v_sst, v_t_mod, /*next_slots=*/9, /*next_shift=*/6,
          /*next_scale=*/7, blk.v2.g.w, gate_logits_, act_fp4_ws_, act_sf_ws_, m, vd, vh,
          eff_n_clean, eff_k_ts, eps, stream);
    }

    // v2 prompt cross-attention (against cached step-0 prompt K/V)
    if (!run_quant_lin_prequant(act_fp4_ws_, act_sf_ws_, nullptr, blk.v2.q, gemm_tmp_, m, stream))
      return false;
    const std::size_t vp_blk_off = v_prompt_blk_off_[static_cast<std::size_t>(bi)];
    const auto* vpk_base = static_cast<const std::uint8_t*>(v_prompt_k_cache_) + vp_blk_off;
    const auto* vpv_base = static_cast<const std::uint8_t*>(v_prompt_v_cache_) + vp_blk_off;
    if (use_fp8_v2) {
      kernels::ltx23::launch_bias_rmsnorm_splitrope_to_fp8(
          gemm_tmp_, blk.v2.q.b, blk.v2.qn, nullptr, q_fp8_buf, q_sc_buf, m, vd, vh, vhd, eps,
          stream);
      kernels::ltx23::launch_flash_attn_d128_full_fp8_gated_fp4(
          q_fp8_buf, q_sc_buf, vpk_base, reinterpret_cast<const float*>(vpk_base + vp_fp8_bytes),
          vpv_base, reinterpret_cast<const float*>(vpv_base + vp_fp8_bytes), gate_logits_,
          blk.v2.g.b, act_fp4_ws_, act_sf_ws_, m, sc, vh, /*per_tile_k_scale=*/true, nullptr,
          nullptr, nullptr, nullptr, 0, stream, active_ctx_reg_start_, active_ctx_reg_log2_bias_,
          v_gate_stride);
    } else {
      kernels::ltx23::launch_bias_rmsnorm_splitrope_bf16(gemm_tmp_, blk.v2.q.b, blk.v2.qn, nullptr,
                                                         gemm_tmp_, m, vd, vh, vhd, eps, stream);
      kernels::ltx23::launch_flash_attn_d128_gated_fp4(
          gemm_tmp_, vpk_base, vpv_base, vd, vd, gate_logits_, blk.v2.g.b, act_fp4_ws_, act_sf_ws_,
          m, sc, vh, nullptr, nullptr, 0, stream, active_ctx_reg_start_, active_ctx_reg_log2_bias_,
          v_gate_stride);
    }
    if (!run_quant_lin_prequant(act_fp4_ws_, act_sf_ws_, nullptr, blk.v2.o, gemm_tmp_, m, stream))
      return false;

    if (use_silent_a2v) {
      // Exact silent a2v sub-block (preserves full LTX-2.3 DiT audio-to-mouth subspace cleanly!)
      if (use_fp4_gate) {
        kernels::ltx23::launch_resid_gate_rmsnorm_adaln_fp4(
            gemm_tmp_, blk.v2.o.b, blk.v_sst, v_t_mod, vx_, /*resid_mode=*/2, /*resid_slots=*/9,
            /*resid_gate=*/8, blk.v_avsst, v_cass_mod, /*next_slots=*/4, /*next_shift=*/1,
            /*next_scale=*/0, nullptr, act_fp4_ws_, act_sf_ws_, m, vd, eff_n_clean, eff_k_ts, eps,
            stream);
        if (!run_quant_lin_prequant(act_fp4_ws_, act_sf_ws_, nullptr, blk.a2v.g_q, gate_logits_, m,
                                    stream))
          return false;
      } else {
        kernels::ltx23::launch_resid_gate_rmsnorm_adaln_fp4_gate(
            gemm_tmp_, blk.v2.o.b, blk.v_sst, v_t_mod, vx_, /*resid_mode=*/2, /*resid_slots=*/9,
            /*resid_gate=*/8, blk.v_avsst, v_cass_mod, /*next_slots=*/4, /*next_shift=*/1,
            /*next_scale=*/0, blk.a2v.g.w, gate_logits_, act_fp4_ws_, act_sf_ws_, m, vd, ah,
            eff_n_clean, eff_k_ts, eps, stream);
      }
      if (!run_quant_lin_prequant(act_fp4_ws_, act_sf_ws_, nullptr, blk.a2v.q, gemm_tmp_, m,
                                  stream))
        return false;
      kernels::ltx23::launch_bias_rmsnorm_splitrope_bf16(gemm_tmp_, blk.a2v.q.b, blk.a2v.qn,
                                                         v_cross_rope1d_cs_, gemm_tmp_, m, ad, ah,
                                                         ahd, eps, stream);
      const void* ak =
          static_cast<const std::byte*>(a2v_k_cache_) + static_cast<std::size_t>(bi) * a2v_slot;
      const void* av =
          static_cast<const std::byte*>(a2v_v_cache_) + static_cast<std::size_t>(bi) * a2v_slot;
      kernels::ltx23::launch_flash_attn_d64_gated_fp4(gemm_tmp_, ak, av, ad, ad, gate_logits_,
                                                      blk.a2v.g.b, act_fp4_ws_, act_sf_ws_, m, sa,
                                                      ah, nullptr, nullptr, 0, stream,
                                                      a2v_gate_stride);
      if (!run_quant_lin_prequant(act_fp4_ws_, act_sf_ws_, nullptr, blk.a2v.o, gemm_tmp_, m,
                                  stream))
        return false;
      kernels::ltx23::launch_resid_gate_rmsnorm_adaln_fp4(
          gemm_tmp_, blk.a2v.o.b, blk.v_avsst, v_cag_mod_zero_, vx_, /*resid_mode=*/3,
          /*resid_slots=*/5, /*resid_gate=*/4, blk.v_sst, v_t_mod, /*next_slots=*/9,
          /*next_shift=*/3, /*next_scale=*/4, nullptr, act_fp4_ws_, act_sf_ws_, m, vd, eff_n_clean,
          eff_k_ts, eps, stream);
    } else {
      // Fallback without audio encoder: fuse v2.o resid + vff norm directly
      kernels::ltx23::launch_resid_gate_rmsnorm_adaln_fp4(
          gemm_tmp_, blk.v2.o.b, blk.v_sst, v_t_mod, vx_, /*resid_mode=*/2, /*resid_slots=*/9,
          /*resid_gate=*/8, blk.v_sst, v_t_mod, /*next_slots=*/9, /*next_shift=*/3,
          /*next_scale=*/4, nullptr, act_fp4_ws_, act_sf_ws_, m, vd, eff_n_clean, eff_k_ts, eps,
          stream);
    }

    // vff (4096 -> 16384 -> 4096)
    const std::size_t q_ff_bytes = align256(static_cast<std::size_t>(m) * (cfg_.v_ffn >> 1));
    auto* ff_fp4 = static_cast<std::uint8_t*>(gemm_tmp_);
    auto* ff_sf = ff_fp4 + q_ff_bytes;
    void* ff_out_bf16 = q_buf_;
    // The adapter adds a residual before GeLU, so it needs the unfused path.
    if (!motion_guide_ && blk.vff0.is_nvfp4 && blk.vff2.is_nvfp4 &&
        kernels::ltx23::nvfp4_cublaslt_gemm_prequant_gelu_bias_fp4out_tn(
            act_fp4_ws_, act_sf_ws_, static_cast<const std::uint8_t*>(blk.vff0.w), blk.vff0.sfb,
            blk.vff0.s2, blk.vff0.b, ff_out_bf16, ff_fp4, ff_sf, m, cfg_.v_ffn, vd, stream)) {
      if (!run_quant_lin_prequant(ff_fp4, ff_sf, nullptr, blk.vff2, ff_out_bf16, m, stream))
        return false;
    } else {
      if (!run_quant_lin_prequant(act_fp4_ws_, act_sf_ws_, nullptr, blk.vff0, gemm_tmp_, m, stream))
        return false;
      kernels::ltx23::launch_bias_gelu_quant_fp4_bf16(gemm_tmp_, blk.vff0.b, act_fp4_ws_,
                                                      act_sf_ws_, m, cfg_.v_ffn, stream);
      if (!run_quant_lin_prequant(act_fp4_ws_, act_sf_ws_, nullptr, blk.vff2, ff_out_bf16, m,
                                  stream))
        return false;
    }

    // Fused vff2 resid + next block v1 norm/gate
    const auto& nblk = blocks_[static_cast<std::size_t>(bi + 1)];
    if (use_fp4_gate) {
      kernels::ltx23::launch_resid_gate_rmsnorm_adaln_fp4(
          ff_out_bf16, blk.vff2.b, blk.v_sst, v_t_mod, vx_, /*resid_mode=*/2, /*resid_slots=*/9,
          /*resid_gate=*/5, nblk.v_sst, v_t_mod, /*next_slots=*/9, /*next_shift=*/0,
          /*next_scale=*/1, nullptr, act_fp4_ws_, act_sf_ws_, m, vd, eff_n_clean, eff_k_ts, eps,
          stream);
      if (!run_quant_lin_prequant(act_fp4_ws_, act_sf_ws_, nullptr, nblk.v1.g_q, gate_logits_, m,
                                  stream))
        return false;
    } else {
      kernels::ltx23::launch_resid_gate_rmsnorm_adaln_fp4_gate(
          ff_out_bf16, blk.vff2.b, blk.v_sst, v_t_mod, vx_, /*resid_mode=*/2, /*resid_slots=*/9,
          /*resid_gate=*/5, nblk.v_sst, v_t_mod, /*next_slots=*/9, /*next_shift=*/0,
          /*next_scale=*/1, nblk.v1.g.w, gate_logits_, act_fp4_ws_, act_sf_ws_, m, vd, vh,
          eff_n_clean, eff_k_ts, eps, stream);
    }
  }

  cudaStreamSynchronize(stream);
  const bool was_valid = has_ref_kv_;
  const bool was_fp8 = ref_kv_is_fp8_;
  has_ref_kv_ = true;
  ref_kv_is_fp8_ = use_fp8_v1;
  if (!was_valid || was_fp8 != ref_kv_is_fp8_) {
    invalidate_graphs();
  }
  return true;
}

bool Ltx23ModelSlot::run_audio_prepass_body(cudaStream_t stream) {
  // Runs pure audio branch ONCE per chunk -> populates a2v_k_cache_[48] and a2v_v_cache_[48]!
  const int sa = cur_s_a_;
  const int sc = active_ctx_len_;
  const int ad = cfg_.a_dim;
  const int ah = cfg_.a_heads;
  const int ahd = cfg_.a_head_dim;
  const float eps = cfg_.norm_eps;
  const std::size_t ap_slot = static_cast<std::size_t>(sc) * ad * 2;
  const std::size_t a2v_slot = static_cast<std::size_t>(sa) * ad * 2;

  // Patchify audio latent [S_a, 128] -> ax [S_a, 2048]
  if (!run_bf16_lin(a_lat_seq_, a_patch_, ax_, sa, 0, stream)) return false;

  for (int bi = 0; bi < cfg_.num_layers; ++bi) {
    const auto& blk = blocks_[static_cast<std::size_t>(bi)];
    const bool a1_qkv_fp4 = use_cublaslt_nvfp4_ && blk.a1.qkv.is_nvfp4;
    const bool a1_o_fp4 = use_cublaslt_nvfp4_ && blk.a1.o.is_nvfp4;
    const bool a2_q_fp4 = use_cublaslt_nvfp4_ && blk.a2.q.is_nvfp4;
    const bool a2_o_fp4 = use_cublaslt_nvfp4_ && blk.a2.o.is_nvfp4;
    const bool a2v_kv_fp4 = use_cublaslt_nvfp4_ && blk.a2v.k.is_nvfp4 && blk.a2v.v.is_nvfp4;
    const bool aff0_fp4 = use_cublaslt_nvfp4_ && blk.aff0.is_nvfp4;

    // 1. Audio Self-Attention (`audio_attn1`)
    kernels::ltx23::launch_rmsnorm_adaln_dual_bf16_fp4(
        ax_, blk.a_sst, a_t_mod_zero_, norm_a_, a1_qkv_fp4 ? act_fp4_ws_ : nullptr,
        a1_qkv_fp4 ? act_sf_ws_ : nullptr, sa, ad, sa, 1, 9, 0, 1, eps, stream);
    if (!run_quant_lin_prequant(act_fp4_ws_, act_sf_ws_, norm_a_, blk.a1.qkv, gemm_tmp_, sa,
                                stream))
      return false;
    if (!kernels::ltx23::gemm_bf16_tn(norm_a_, blk.a1.g.w, gate_logits_, sa, ah, ad, stream))
      return false;
    kernels::ltx23::launch_qkv_split_rmsnorm_splitrope_bf16(
        gemm_tmp_, blk.a1.qkv.b, blk.a1.qn, blk.a1.kn, a_rope1d_cs_, q_buf_, k_buf_, v_buf_, sa,
        ad, ah, ahd, eps, stream);
    kernels::ltx23::launch_flash_attn_d64_bf16(q_buf_, k_buf_, v_buf_, attn_out_, sa, sa, ah,
                                               nullptr, nullptr, 0, stream);
    kernels::ltx23::launch_head_gate_quant_fp4_bf16(
        attn_out_, gate_logits_, blk.a1.g.b, a1_o_fp4 ? nullptr : norm_a_,
        a1_o_fp4 ? act_fp4_ws_ : nullptr, a1_o_fp4 ? act_sf_ws_ : nullptr,
        sa, ad, ah, ahd, stream);
    if (!run_quant_lin_prequant(act_fp4_ws_, act_sf_ws_, norm_a_, blk.a1.o, gemm_tmp_, sa, stream))
      return false;
    kernels::ltx23::launch_epilogue_bf16(gemm_tmp_, blk.a1.o.b, blk.a_sst, a_t_mod_zero_, ax_, sa,
                                         ad, sa, 1, 9, 0, 2, 2, stream);

    // 2. Audio Text Cross-Attention (`audio_attn2`, using cached prompt K/V!)
    kernels::ltx23::launch_rmsnorm_adaln_dual_bf16_fp4(
        ax_, blk.a_sst, a_t_mod_zero_, norm_a_, a2_q_fp4 ? act_fp4_ws_ : nullptr,
        a2_q_fp4 ? act_sf_ws_ : nullptr, sa, ad, sa, 1, 9, 6, 7, eps, stream);
    if (!run_quant_lin_prequant(act_fp4_ws_, act_sf_ws_, norm_a_, blk.a2.q, gemm_tmp_, sa, stream))
      return false;
    if (!kernels::ltx23::gemm_bf16_tn(norm_a_, blk.a2.g.w, gate_logits_, sa, ah, ad, stream))
      return false;
    kernels::ltx23::launch_bias_rmsnorm_splitrope_bf16(gemm_tmp_, blk.a2.q.b, blk.a2.qn, nullptr,
                                                       q_buf_, sa, ad, ah, ahd, eps, stream);
    const void* apk = static_cast<const std::byte*>(a_prompt_k_cache_) +
                      static_cast<std::size_t>(bi) * ap_slot;
    const void* apv = static_cast<const std::byte*>(a_prompt_v_cache_) +
                      static_cast<std::size_t>(bi) * ap_slot;
    kernels::ltx23::launch_flash_attn_d64_bf16(q_buf_, apk, apv, attn_out_, sa, sc, ah, nullptr,
                                               nullptr, 0, stream, active_ctx_reg_start_,
                                               active_ctx_reg_log2_bias_);
    kernels::ltx23::launch_head_gate_quant_fp4_bf16(
        attn_out_, gate_logits_, blk.a2.g.b, a2_o_fp4 ? nullptr : norm_a_,
        a2_o_fp4 ? act_fp4_ws_ : nullptr, a2_o_fp4 ? act_sf_ws_ : nullptr,
        sa, ad, ah, ahd, stream);
    if (!run_quant_lin_prequant(act_fp4_ws_, act_sf_ws_, norm_a_, blk.a2.o, gemm_tmp_, sa, stream))
      return false;
    kernels::ltx23::launch_epilogue_bf16(gemm_tmp_, blk.a2.o.b, blk.a_sst, a_t_mod_zero_, ax_, sa,
                                         ad, sa, 1, 9, 0, 2, 8, stream);

    // 3. Cache A2V K/V from pre-AV audio state!
    // NOTE: scale_shift_table_a2v_ca_audio order is (scale=0, shift=1)!
    kernels::ltx23::launch_rmsnorm_adaln_dual_bf16_fp4(
        ax_, blk.a_avsst, a_cass_mod_zero_, a2v_kv_fp4 ? nullptr : norm_a_,
        a2v_kv_fp4 ? act_fp4_ws_ : nullptr, a2v_kv_fp4 ? act_sf_ws_ : nullptr,
        sa, ad, sa, 1, 4, /*shift=*/1, /*scale=*/0, eps, stream);
    auto* a2v_k_dst = static_cast<std::byte*>(a2v_k_cache_) + static_cast<std::size_t>(bi) * a2v_slot;
    auto* a2v_v_dst = static_cast<std::byte*>(a2v_v_cache_) + static_cast<std::size_t>(bi) * a2v_slot;
    if (!run_quant_lin_prequant(act_fp4_ws_, act_sf_ws_, norm_a_, blk.a2v.k, gemm_tmp_, sa, stream))
      return false;
    kernels::ltx23::launch_bias_rmsnorm_splitrope_bf16(gemm_tmp_, blk.a2v.k.b, blk.a2v.kn,
                                                       a_rope1d_cs_, a2v_k_dst, sa, ad, ah, ahd,
                                                       eps, stream);
    if (!run_quant_lin_prequant(act_fp4_ws_, act_sf_ws_, norm_a_, blk.a2v.v, gemm_tmp_, sa, stream))
      return false;
    kernels::ltx23::launch_epilogue_bf16(gemm_tmp_, blk.a2v.v.b, nullptr, nullptr, a2v_v_dst, sa,
                                         ad, 0, 1, 1, 0, 0, 0, stream);

    // 4. Audio FFN (skip last layer's audio_ff since nothing reads ax after layer 47!)
    if (bi + 1 < cfg_.num_layers) {
      kernels::ltx23::launch_rmsnorm_adaln_dual_bf16_fp4(
          ax_, blk.a_sst, a_t_mod_zero_, aff0_fp4 ? nullptr : norm_a_,
          aff0_fp4 ? act_fp4_ws_ : nullptr, aff0_fp4 ? act_sf_ws_ : nullptr,
          sa, ad, sa, 1, 9, 3, 4, eps, stream);
      if (!run_quant_lin_prequant(act_fp4_ws_, act_sf_ws_, norm_a_, blk.aff0, gemm_tmp_, sa,
                                  stream))
        return false;
      void* aff_out = gemm_tmp_;
      if (use_cublaslt_nvfp4_ && blk.aff2.is_nvfp4) {
        kernels::ltx23::launch_bias_gelu_quant_fp4_bf16(gemm_tmp_, blk.aff0.b, act_fp4_ws_,
                                                        act_sf_ws_, sa, cfg_.a_ffn, stream);
        if (!run_quant_lin_prequant(act_fp4_ws_, act_sf_ws_, nullptr, blk.aff2, gemm_tmp_, sa,
                                    stream))
          return false;
      } else {
        kernels::ltx23::launch_epilogue_bf16(gemm_tmp_, blk.aff0.b, nullptr, nullptr, gemm_tmp_, sa,
                                             cfg_.a_ffn, 0, 1, 1, 1, 0, 0, stream);
        aff_out = q_buf_;
        if (!run_quant_lin_prequant(nullptr, nullptr, gemm_tmp_, blk.aff2, aff_out, sa, stream))
          return false;
      }
      kernels::ltx23::launch_epilogue_bf16(aff_out, blk.aff2.b, blk.a_sst, a_t_mod_zero_, ax_, sa,
                                           ad, sa, 1, 9, 0, 2, 5, stream);
    }
  }
  return true;
}

bool Ltx23ModelSlot::run_block_audio_and_v2a(int bi, int step_idx, int m, int eff_n_clean,
                                             int eff_k_ts, const void* v_cass_mod,
                                             const float* v_cross_rope1d, bool do_v2a_and_aff,
                                             cudaStream_t stream,
                                             const std::uint8_t* pre_v2a_fp4,
                                             const std::uint8_t* pre_v2a_sf) {
  // Executes exact LTX-2.3 audio block + A2V K/V cache update + live video_to_audio_attn (`v2a`)
  // + audio FFN (`aff`), using `vx_` (untouched `vx_pre_av`) as read-only V2A key/value source!
  const auto& blk = blocks_[static_cast<std::size_t>(bi)];
  const int sa = cur_s_a_;
  const int sc = active_ctx_len_;
  const int vd = cfg_.v_dim;
  const int ad = cfg_.a_dim;
  const int ah = cfg_.a_heads;
  const int ahd = cfg_.a_head_dim;
  const float eps = cfg_.norm_eps;
  const std::size_t ap_slot = static_cast<std::size_t>(sc) * ad * 2;
  const std::size_t a2v_slot = static_cast<std::size_t>(sa) * ad * 2;

  const bool a1_qkv_fp4 = use_cublaslt_nvfp4_ && blk.a1.qkv.is_nvfp4;
  const bool a1_o_fp4 = use_cublaslt_nvfp4_ && blk.a1.o.is_nvfp4;
  const bool a2_q_fp4 = use_cublaslt_nvfp4_ && blk.a2.q.is_nvfp4;
  const bool a2_o_fp4 = use_cublaslt_nvfp4_ && blk.a2.o.is_nvfp4;
  const bool a2v_kv_fp4 = use_cublaslt_nvfp4_ && blk.a2v.k.is_nvfp4 && blk.a2v.v.is_nvfp4;
  const bool v2a_kv_fp4 = use_cublaslt_nvfp4_ && blk.v2a.k.is_nvfp4 && blk.v2a.v.is_nvfp4;
  const bool v2a_q_fp4 = use_cublaslt_nvfp4_ && blk.v2a.q.is_nvfp4;
  const bool v2a_o_fp4 = use_cublaslt_nvfp4_ && blk.v2a.o.is_nvfp4;
  const bool aff0_fp4 = use_cublaslt_nvfp4_ && blk.aff0.is_nvfp4;

  // 1. Audio Self-Attention (`audio_attn1`)
  kernels::ltx23::launch_rmsnorm_adaln_dual_bf16_fp4(
      ax_, blk.a_sst, a_t_mod_zero_, norm_a_, a1_qkv_fp4 ? act_fp4_ws_ : nullptr,
      a1_qkv_fp4 ? act_sf_ws_ : nullptr, sa, ad, sa, 1, 9, 0, 1, eps, stream);
  if (!run_quant_lin_prequant(act_fp4_ws_, act_sf_ws_, norm_a_, blk.a1.qkv, gemm_tmp_, sa, stream))
    return false;
  if (!kernels::ltx23::gemm_bf16_tn(norm_a_, blk.a1.g.w, gate_logits_, sa, ah, ad, stream))
    return false;
  kernels::ltx23::launch_qkv_split_rmsnorm_splitrope_bf16(
      gemm_tmp_, blk.a1.qkv.b, blk.a1.qn, blk.a1.kn, a_rope1d_cs_, q_buf_, k_buf_, v_buf_, sa, ad,
      ah, ahd, eps, stream);
  kernels::ltx23::launch_flash_attn_d64_bf16(q_buf_, k_buf_, v_buf_, attn_out_, sa, sa, ah, nullptr,
                                             nullptr, 0, stream);
  kernels::ltx23::launch_head_gate_quant_fp4_bf16(
      attn_out_, gate_logits_, blk.a1.g.b, a1_o_fp4 ? nullptr : norm_a_,
      a1_o_fp4 ? act_fp4_ws_ : nullptr, a1_o_fp4 ? act_sf_ws_ : nullptr, sa,
      ad, ah, ahd, stream);
  if (!run_quant_lin_prequant(act_fp4_ws_, act_sf_ws_, norm_a_, blk.a1.o, gemm_tmp_, sa, stream))
    return false;
  kernels::ltx23::launch_epilogue_bf16(gemm_tmp_, blk.a1.o.b, blk.a_sst, a_t_mod_zero_, ax_, sa, ad,
                                       sa, 1, 9, 0, 2, 2, stream);

  // 2. Audio Text Cross-Attention (`audio_attn2`, cached prompt K/V)
  kernels::ltx23::launch_rmsnorm_adaln_dual_bf16_fp4(
      ax_, blk.a_sst, a_t_mod_zero_, norm_a_, a2_q_fp4 ? act_fp4_ws_ : nullptr,
      a2_q_fp4 ? act_sf_ws_ : nullptr, sa, ad, sa, 1, 9, 6, 7, eps, stream);
  if (!run_quant_lin_prequant(act_fp4_ws_, act_sf_ws_, norm_a_, blk.a2.q, gemm_tmp_, sa, stream))
    return false;
  if (!kernels::ltx23::gemm_bf16_tn(norm_a_, blk.a2.g.w, gate_logits_, sa, ah, ad, stream))
    return false;
  kernels::ltx23::launch_bias_rmsnorm_splitrope_bf16(gemm_tmp_, blk.a2.q.b, blk.a2.qn, nullptr,
                                                     q_buf_, sa, ad, ah, ahd, eps, stream);
  const void* apk =
      static_cast<const std::byte*>(a_prompt_k_cache_) + static_cast<std::size_t>(bi) * ap_slot;
  const void* apv =
      static_cast<const std::byte*>(a_prompt_v_cache_) + static_cast<std::size_t>(bi) * ap_slot;
  kernels::ltx23::launch_flash_attn_d64_bf16(q_buf_, apk, apv, attn_out_, sa, sc, ah, nullptr,
                                             nullptr, 0, stream, active_ctx_reg_start_,
                                             active_ctx_reg_log2_bias_);
  kernels::ltx23::launch_head_gate_quant_fp4_bf16(
      attn_out_, gate_logits_, blk.a2.g.b, a2_o_fp4 ? nullptr : norm_a_,
      a2_o_fp4 ? act_fp4_ws_ : nullptr, a2_o_fp4 ? act_sf_ws_ : nullptr, sa,
      ad, ah, ahd, stream);
  if (!run_quant_lin_prequant(act_fp4_ws_, act_sf_ws_, norm_a_, blk.a2.o, gemm_tmp_, sa, stream))
    return false;
  kernels::ltx23::launch_epilogue_bf16(gemm_tmp_, blk.a2.o.b, blk.a_sst, a_t_mod_zero_, ax_, sa, ad,
                                       sa, 1, 9, 0, 2, 8, stream);

  // 3. Populate A2V K/V cache from `ax_pre_av` (read by this layer's `a2v` AND later cached steps!)
  kernels::ltx23::launch_rmsnorm_adaln_dual_bf16_fp4(
      ax_, blk.a_avsst, a_cass_mod_zero_, a2v_kv_fp4 ? nullptr : norm_a_,
      a2v_kv_fp4 ? act_fp4_ws_ : nullptr, a2v_kv_fp4 ? act_sf_ws_ : nullptr, sa,
      ad, sa, 1, 4, /*shift=*/1, /*scale=*/0, eps, stream);
  auto* a2v_k_dst = static_cast<std::byte*>(a2v_k_cache_) + static_cast<std::size_t>(bi) * a2v_slot;
  auto* a2v_v_dst = static_cast<std::byte*>(a2v_v_cache_) + static_cast<std::size_t>(bi) * a2v_slot;
  if (!run_quant_lin_prequant(act_fp4_ws_, act_sf_ws_, norm_a_, blk.a2v.k, gemm_tmp_, sa, stream))
    return false;
  kernels::ltx23::launch_bias_rmsnorm_splitrope_bf16(gemm_tmp_, blk.a2v.k.b, blk.a2v.kn,
                                                     a_rope1d_cs_, a2v_k_dst, sa, ad, ah, ahd, eps,
                                                     stream);
  if (!run_quant_lin_prequant(act_fp4_ws_, act_sf_ws_, norm_a_, blk.a2v.v, gemm_tmp_, sa, stream))
    return false;
  kernels::ltx23::launch_epilogue_bf16(gemm_tmp_, blk.a2v.v.b, nullptr, nullptr, a2v_v_dst, sa, ad,
                                       0, 1, 1, 0, 0, 0, stream);

  if (!do_v2a_and_aff) return true;

  // 4. Video-to-Audio Cross-Attention (`video_to_audio_attn`, `v2a`!):
  //    Video K/V uses `vx_pre_av` with `v_avsst` slice(2, 4): scale=2, shift=3!
  const std::uint8_t* v2a_fp4 = pre_v2a_fp4;
  const std::uint8_t* v2a_sf = pre_v2a_sf;
  if (!v2a_kv_fp4 || !v2a_fp4 || !v2a_sf) {
    kernels::ltx23::launch_rmsnorm_adaln_dual_bf16_fp4(
        vx_, blk.v_avsst, v_cass_mod, v2a_kv_fp4 ? nullptr : norm_v_,
        v2a_kv_fp4 ? act_fp4_ws_ : nullptr, v2a_kv_fp4 ? act_sf_ws_ : nullptr, m,
        vd, eff_n_clean, eff_k_ts, 4, /*shift=*/3, /*scale=*/2, eps, stream);
    v2a_fp4 = act_fp4_ws_;
    v2a_sf = act_sf_ws_;
  }
  if (!run_quant_lin_prequant(v2a_fp4, v2a_sf, norm_v_, blk.v2a.k, k_buf_, m, stream))
    return false;
  kernels::ltx23::launch_bias_rmsnorm_splitrope_bf16(k_buf_, blk.v2a.k.b, blk.v2a.kn,
                                                     v_cross_rope1d, k_buf_, m, ad, ah, ahd, eps,
                                                     stream);
  if (use_cublaslt_nvfp4_ && blk.v2a.v.is_nvfp4) {
    if (!run_quant_lin_prequant(v2a_fp4, v2a_sf, nullptr, blk.v2a.v, v_buf_, m, stream,
                                blk.v2a.v.b))
      return false;
  } else {
    if (!run_quant_lin_prequant(v2a_fp4, v2a_sf, norm_v_, blk.v2a.v, gemm_tmp_, m, stream))
      return false;
    kernels::ltx23::launch_epilogue_bf16(gemm_tmp_, blk.v2a.v.b, nullptr, nullptr, v_buf_, m, ad, 0,
                                         1, 1, 0, 0, 0, stream);
  }

  //    Audio Q uses `ax_pre_av` with `a_avsst` slice(2, 4): scale=2, shift=3!
  kernels::ltx23::launch_rmsnorm_adaln_dual_bf16_fp4(
      ax_, blk.a_avsst, a_cass_mod_zero_, norm_a_, v2a_q_fp4 ? act_fp4_ws_ : nullptr,
      v2a_q_fp4 ? act_sf_ws_ : nullptr, sa, ad, sa, 1, 4, /*shift=*/3, /*scale=*/2, eps,
      stream);
  if (!run_quant_lin_prequant(act_fp4_ws_, act_sf_ws_, norm_a_, blk.v2a.q, gemm_tmp_, sa, stream))
    return false;
  if (!kernels::ltx23::gemm_bf16_tn(norm_a_, blk.v2a.g.w, gate_logits_, sa, ah, ad, stream))
    return false;
  kernels::ltx23::launch_bias_rmsnorm_splitrope_bf16(gemm_tmp_, blk.v2a.q.b, blk.v2a.qn,
                                                     a_rope1d_cs_, q_buf_, sa, ad, ah, ahd, eps,
                                                     stream);
  kernels::ltx23::launch_flash_attn_d64_bf16(q_buf_, k_buf_, v_buf_, attn_out_, sa, m, ah, nullptr,
                                             nullptr, 0, stream);
  kernels::ltx23::launch_head_gate_quant_fp4_bf16(
      attn_out_, gate_logits_, blk.v2a.g.b, v2a_o_fp4 ? nullptr : norm_a_,
      v2a_o_fp4 ? act_fp4_ws_ : nullptr, v2a_o_fp4 ? act_sf_ws_ : nullptr, sa,
      ad, ah, ahd, stream);
  if (!run_quant_lin_prequant(act_fp4_ws_, act_sf_ws_, norm_a_, blk.v2a.o, gemm_tmp_, sa, stream))
    return false;
  kernels::ltx23::launch_epilogue_bf16(gemm_tmp_, blk.v2a.o.b, blk.a_avsst,
                                       a_cag_mod_steps_[step_idx], ax_, sa, ad, sa, 1, 5, 0,
                                       /*resid_mode=*/3, /*gate=*/4, stream);

  // 5. Audio FFN (`audio_ff`)
  kernels::ltx23::launch_rmsnorm_adaln_dual_bf16_fp4(
      ax_, blk.a_sst, a_t_mod_zero_, aff0_fp4 ? nullptr : norm_a_,
      aff0_fp4 ? act_fp4_ws_ : nullptr, aff0_fp4 ? act_sf_ws_ : nullptr, sa,
      ad, sa, 1, 9, 3, 4, eps, stream);
  if (!run_quant_lin_prequant(act_fp4_ws_, act_sf_ws_, norm_a_, blk.aff0, gemm_tmp_, sa, stream))
    return false;
  void* aff_out = gemm_tmp_;
  if (use_cublaslt_nvfp4_ && blk.aff2.is_nvfp4) {
    kernels::ltx23::launch_bias_gelu_quant_fp4_bf16(gemm_tmp_, blk.aff0.b, act_fp4_ws_, act_sf_ws_,
                                                    sa, cfg_.a_ffn, stream);
    if (!run_quant_lin_prequant(act_fp4_ws_, act_sf_ws_, nullptr, blk.aff2, gemm_tmp_, sa, stream))
      return false;
  } else {
    kernels::ltx23::launch_epilogue_bf16(gemm_tmp_, blk.aff0.b, nullptr, nullptr, gemm_tmp_, sa,
                                         cfg_.a_ffn, 0, 1, 1, 1, 0, 0, stream);
    aff_out = q_buf_;
    if (!run_quant_lin_prequant(nullptr, nullptr, gemm_tmp_, blk.aff2, aff_out, sa, stream))
      return false;
  }
  kernels::ltx23::launch_epilogue_bf16(aff_out, blk.aff2.b, blk.a_sst, a_t_mod_zero_, ax_, sa, ad,
                                       sa, 1, 9, 0, 2, 5, stream);
  return true;
}

bool Ltx23ModelSlot::run_dit_slice_body(int sched_slot, int slice_idx, bool force_capture_kv,
                                        bool force_live_v2a, cudaStream_t stream) {
  const int step_idx = sched_slot;
  const int layers_per_slice = (cfg_.num_layers + kDitSlices - 1) / kDitSlices;
  const int bi_start = slice_idx * layers_per_slice;
  const int bi_end = std::min(cfg_.num_layers, bi_start + layers_per_slice);
  const bool is_first_slice = (slice_idx == 0);
  const bool is_last_slice = (slice_idx == kDitSlices - 1);

  const int sv = cur_s_v_;
  const int sa = cur_s_a_;
  const int sc = active_ctx_len_;
  const int n_clean = cur_n_clean_;
  const int hw_lat = (rcfg_.height / 32) * (rcfg_.width / 32);
  const int s_noisy = sv - n_clean;
  const bool can_kv_carry =
      (rcfg_.kv_carry_from_step > 0 && v_carry_k_cache_ && v_carry_v_cache_ &&
       n_clean >= 2 * hw_lat && n_clean <= cur_max_carry_tok_ && s_noisy > 0 &&
       (s_noisy & 127) == 0);
  const bool capture_kv =
      can_kv_carry && (force_capture_kv || (step_idx == rcfg_.kv_carry_from_step - 1));
  const bool use_kv_cache =
      can_kv_carry && !force_capture_kv && (step_idx >= rcfg_.kv_carry_from_step);
  const int eff_v2a_steps = (rcfg_.audio_mode == 1) ? rcfg_.num_steps : rcfg_.v2a_steps;
  const bool live_v2a =
      (force_live_v2a || ((eff_v2a_steps > 0) && (step_idx < eff_v2a_steps))) && !use_kv_cache;

  const int m = use_kv_cache ? s_noisy : sv;
  const int eff_n_clean = use_kv_cache ? 0 : n_clean;
  const int eff_k_ts = use_kv_cache ? 1 : ((n_clean > 0 && n_clean < sv) ? 2 : 1);
  const int vd = cfg_.v_dim;
  const int vh = cfg_.v_heads;
  const int vhd = cfg_.v_head_dim;
  const int ad = cfg_.a_dim;
  const int ah = cfg_.a_heads;
  const int ahd = cfg_.a_head_dim;
  const float eps = cfg_.norm_eps;

  const char* env_prof = std::getenv("GLITTER_LTX23_PROFILE");
  const int clean_bank = (rcfg_.carry_lat >= 2 && n_clean >= rcfg_.carry_lat * hw_lat) ? 1 : 0;
  const bool do_prof =
      (env_prof && env_prof[0] == '1' && step_idx == 0 && !graphs_warmed_[clean_bank]);
  double p_v1_gemm = 0, p_v1_attn = 0, p_v2_gemm = 0, p_v2_attn = 0, p_a2v_gemm = 0,
         p_a2v_attn = 0, p_ff_gemm = 0, p_gates = 0, p_norms_epi = 0, p_v2a = 0;
  cudaEvent_t pe0 = nullptr, pe1 = nullptr;
  if (do_prof) {
    cudaEventCreate(&pe0);
    cudaEventCreate(&pe1);
  }
  auto tic = [&]() {
    if (do_prof) cudaEventRecord(pe0, stream);
  };
  auto toc = [&](double& acc) {
    if (do_prof) {
      cudaEventRecord(pe1, stream);
      cudaEventSynchronize(pe1);
      float ms = 0.0f;
      cudaEventElapsedTime(&ms, pe0, pe1);
      acc += ms;
    }
  };

  // When using cached clean-prefix KV (or pure T2V n_clean==0), point AdaLN directly to row 1 (sigma_s)!
  const bool single_noisy_ts = use_kv_cache || (n_clean == 0);
  const void* v_lat_in =
      use_kv_cache ? (static_cast<const std::byte*>(v_lat_seq_) +
                      static_cast<std::size_t>(n_clean) * cfg_.v_in_ch * 2)
                   : v_lat_seq_;
  void* v_vel_out =
      use_kv_cache
          ? (static_cast<std::byte*>(v_vel_seq_) + static_cast<std::size_t>(n_clean) * cfg_.v_in_ch * 2)
          : v_vel_seq_;
  const void* v_t_mod =
      single_noisy_ts ? (static_cast<const std::byte*>(v_t_mod_steps_[step_idx]) +
                         static_cast<std::size_t>(9 * vd) * 2)
                      : v_t_mod_steps_[step_idx];
  const void* v_t_emb =
      single_noisy_ts ? (static_cast<const std::byte*>(v_t_emb_steps_[step_idx]) +
                         static_cast<std::size_t>(vd) * 2)
                      : v_t_emb_steps_[step_idx];
  const void* v_cass_mod =
      single_noisy_ts ? (static_cast<const std::byte*>(v_cass_mod_steps_[step_idx]) +
                         static_cast<std::size_t>(4 * vd) * 2)
                      : v_cass_mod_steps_[step_idx];
  const int rope_tok_off = rcfg_.ref_guide_neg1 ? (rcfg_.guides - cur_guides_) * hw_lat : 0;
  const int rope_start_tok = rope_tok_off + (use_kv_cache ? n_clean : 0);
  const float* v_rope3d =
      v_rope3d_cs_ + static_cast<std::size_t>(rope_start_tok) * (vd / 2) * 2;
  const float* v_cross_rope1d =
      v_cross_rope1d_cs_ + static_cast<std::size_t>(rope_start_tok) * (ad / 2) * 2;
  const std::size_t vp_step_off = static_cast<std::size_t>(step_idx) * v_prompt_step_bytes_;
  const std::size_t a2v_slot = static_cast<std::size_t>(sa) * ad * 2;
  const std::size_t carry_kv_slot = static_cast<std::size_t>(cur_max_carry_tok_) * vd * 2;
  const std::size_t ref_kv_slot = static_cast<std::size_t>(cur_ref_kv_tok_) * vd * 2;

  // 1. Video Patchify Proj: [m, 128] -> vx [m, 4096] (+ LTX-2.5 keyframe pos emb on t_lat=0 + Audio Patchify) — slice 0 only!
  if (is_first_slice) {
    if (!run_bf16_lin(v_lat_in, v_patch_, vx_, m, 0, stream)) return false;
    if (v_keyframe_emb_ && !use_kv_cache) {
      // LTX-2.5 marks target frame t_lat=0 (`hw_lat` tokens) unconditionally with `keyframes_abs_pos_embedding`.
      // The stills that lead a pass come before it and are not marked.
      const int kf_tok_off = motion_guide_ ? motion_guide_->prefix * hw_lat : cur_guides_ * hw_lat;
      if (kf_tok_off + hw_lat <= m) {
        auto* kf_dst = static_cast<std::byte*>(vx_) + static_cast<std::size_t>(kf_tok_off) * vd * 2;
        kernels::ltx23::launch_add_row_bias_bf16(kf_dst, v_keyframe_emb_, hw_lat, vd, stream);
      }
    }
    if (live_v2a) {
      if (!run_bf16_lin(a_lat_seq_, a_patch_, ax_, sa, 0, stream)) return false;
    }
  }

  // 2. Slice of Transformer Blocks [bi_start .. bi_end) (~8 blocks = ~33 ms quantum!)
  // Supports homogeneous NVFP4, homogeneous BF16, AND mixed-precision (e.g. blocks 0..41 NVFP4 +
  // blocks 42..47 full BF16 matching Lightricks' official LTX-2.5 NVFP4 checkpoint!).
  const bool use_fused_avail = use_cublaslt_nvfp4_ && ((m & 127) == 0) && !blocks_.empty() &&
                               vd == 4096 && vh == 32 && ah == 32;
  auto is_blk_fused = [&](int idx) -> bool {
    if (!use_fused_avail || idx < 0 || idx >= cfg_.num_layers) return false;
    const auto& b = blocks_[static_cast<std::size_t>(idx)];
    return b.v1.qkv.is_nvfp4 && b.v1.o.is_nvfp4 && b.v2.q.is_nvfp4 && b.v2.o.is_nvfp4 &&
           b.a2v.q.is_nvfp4 && b.a2v.o.is_nvfp4;
  };
  const bool use_fp8_v1 = use_fused_avail && rcfg_.use_fp8_attn && ltx23_fp8_attn_enabled() &&
                          ((m % 64) == 0) && (!can_kv_carry || (n_clean % 64) == 0);
  const bool use_fp8_v2 = use_fused_avail && prompt_kv_is_fp8_ && ((sc % 64) == 0);
  const bool use_fp4_gate =
      use_fused_avail && ltx23_fp4_gate_enabled() && blocks_[0].v1.g_q.is_nvfp4;
  const int v_gate_stride = use_fp4_gate ? 128 : vh;
  const int a2v_gate_stride = use_fp4_gate ? 128 : ah;

  // Carve unused `norm_v_` (m * 4096 * 2 = 2.0 B/elem) into scratch for fused live_v2a (1.13 B/elem!)
  const std::size_t q_v_bytes = align256(static_cast<std::size_t>(m) * (vd >> 1));
  const std::size_t sf_v_bytes = align256(kernels::ltx23::nvfp4_swizzled_sf_bytes(m, vd));
  auto* nv_base = static_cast<std::uint8_t*>(norm_v_);
  auto* v2a_fp4_buf = nv_base;
  auto* v2a_sf_buf = v2a_fp4_buf + q_v_bytes;
  auto* a2v_fp4_buf = v2a_sf_buf + sf_v_bytes;
  auto* a2v_sf_buf = a2v_fp4_buf + q_v_bytes;
  void* a2v_gate_buf = a2v_sf_buf + sf_v_bytes;

  // FP8 attention scratch inside existing q_buf_/k_buf_/v_buf_ (each m*4096*2 >= 2x FP8 size!)
  const std::size_t m_fp8_bytes = align256(static_cast<std::size_t>(m) * vd);
  const std::size_t carry_fp8_bytes = align256(static_cast<std::size_t>(cur_max_carry_tok_) * vd);
  const std::size_t ref_fp8_bytes = align256(static_cast<std::size_t>(cur_ref_kv_tok_) * vd);
  const std::size_t vp_fp8_bytes = align256(static_cast<std::size_t>(sc) * vd);
  const bool capture_ref_kv =
      rcfg_.ref_kv_sink && rcfg_.ref_kv_from_chunk0 && (rcfg_.ref_kv_cap_step >= 0) &&
      (clean_bank == 0) && (n_clean == hw_lat) && (step_idx == rcfg_.ref_kv_cap_step) &&
      !capture_kv && v_ref_k_cache_ && v_ref_v_cache_ && (cur_ref_kv_tok_ == hw_lat) &&
      ((hw_lat % 64) == 0);
  // Chunk 0 (`clean_bank == 0`) already carries `v_ref_seq_` directly as clean token 0 in
  // `v_lat_seq_` (`n_clean == hw_lat`), so only steady Bank-1 chunks (`clean_bank == 1`) attach
  // the permanent Seed-Frame K/V Sink (avoids double-pinning Chunk 0 gestures like jazz-hands!).
  const bool use_ref_kv =
      rcfg_.ref_kv_sink && has_ref_kv_ && (n_clean > 0) && !capture_ref_kv &&
      (clean_bank == 1 && step_idx >= rcfg_.ref_kv_min_step) &&
      (step_idx <= rcfg_.ref_kv_max_step) &&
      v_ref_k_cache_ && v_ref_v_cache_ && (ref_kv_is_fp8_ == use_fp8_v1) &&
      (cur_ref_kv_tok_ == hw_lat) && ((hw_lat % 64) == 0);
  const int n_kv_ref = use_ref_kv ? hw_lat : 0;
  const int skip_ref_lat = std::clamp(rcfg_.ref_kv_skip_lat, 0, std::max(0, rcfg_.t_lat - rcfg_.carry_lat - 1));
  const int eff_ref_q_start = eff_n_clean + skip_ref_lat * hw_lat;
  auto* q_fp8_buf = static_cast<std::uint8_t*>(q_buf_);
  auto* q_sc_buf = reinterpret_cast<float*>(q_fp8_buf + m_fp8_bytes);
  auto* k_fp8_buf = static_cast<std::uint8_t*>(k_buf_);
  auto* k_sc_buf = reinterpret_cast<float*>(k_fp8_buf + m_fp8_bytes);
  auto* vt_fp8_buf = static_cast<std::uint8_t*>(v_buf_);
  auto* v_sc_buf = reinterpret_cast<float*>(vt_fp8_buf + m_fp8_bytes);

  for (int bi = bi_start; bi < bi_end; ++bi) {
    const auto& blk = blocks_[static_cast<std::size_t>(bi)];
    if (is_blk_fused(bi)) {
      if (bi == 0 || !is_blk_fused(bi - 1)) {
        if (use_fp4_gate) {
          tic();
          kernels::ltx23::launch_rmsnorm_adaln_dual_bf16_fp4(
              vx_, blk.v_sst, v_t_mod, nullptr, act_fp4_ws_, act_sf_ws_, m, vd, eff_n_clean,
              eff_k_ts, 9, /*shift=*/0, /*scale=*/1, eps, stream);
          toc(p_norms_epi);
          tic();
          if (!run_quant_lin_prequant(act_fp4_ws_, act_sf_ws_, nullptr, blk.v1.g_q,
                                      gate_logits_, m, stream))
            return false;
          toc(p_gates);
        } else {
          tic();
          kernels::ltx23::launch_rmsnorm_adaln_fp4_gate(
              vx_, blk.v_sst, v_t_mod, blk.v1.g.w, gate_logits_, act_fp4_ws_, act_sf_ws_,
              m, vd, vh, eff_n_clean, eff_k_ts, 9, /*shift=*/0, /*scale=*/1, eps, stream);
          toc(p_norms_epi);
        }
      }

      // 2a. Video Self-Attention (`attn1`): bias-fused QKV + SM121 FULL-FP8 (or BF16) FA2 -> FP4!
      tic();
      if (!run_quant_lin_prequant(act_fp4_ws_, act_sf_ws_, nullptr, blk.v1.qkv, gemm_tmp_, m,
                                  stream, blk.v1.qkv.b))
        return false;
      toc(p_v1_gemm);

      const void* v1 =
          static_cast<const std::byte*>(gemm_tmp_) + static_cast<std::size_t>(2 * vd) * 2;
      const int n_kv_carry = use_kv_cache ? n_clean : 0;
      if (use_fp8_v1) {
        auto* ck_slot = static_cast<std::uint8_t*>(v_carry_k_cache_) +
                        static_cast<std::size_t>(bi) * carry_kv_slot;
        auto* cv_slot = static_cast<std::uint8_t*>(v_carry_v_cache_) +
                        static_cast<std::size_t>(bi) * carry_kv_slot;
        auto* rk_slot = static_cast<std::uint8_t*>(v_ref_k_cache_) +
                        static_cast<std::size_t>(bi) * ref_kv_slot;
        auto* rv_slot = static_cast<std::uint8_t*>(v_ref_v_cache_) +
                        static_cast<std::size_t>(bi) * ref_kv_slot;
        std::uint8_t* k_cap_dst = capture_kv ? ck_slot : (capture_ref_kv ? rk_slot : nullptr);
        float* k_cap_sc =
            capture_kv
                ? reinterpret_cast<float*>(ck_slot + carry_fp8_bytes)
                : (capture_ref_kv ? reinterpret_cast<float*>(rk_slot + ref_fp8_bytes) : nullptr);
        std::uint8_t* v_cap_dst = capture_kv ? cv_slot : (capture_ref_kv ? rv_slot : nullptr);
        float* v_cap_sc =
            capture_kv
                ? reinterpret_cast<float*>(cv_slot + carry_fp8_bytes)
                : (capture_ref_kv ? reinterpret_cast<float*>(rv_slot + ref_fp8_bytes) : nullptr);
        const int cap_tok = (capture_kv || capture_ref_kv) ? n_clean : 0;
        tic();
        kernels::ltx23::launch_qk_rmsnorm_splitrope_strided_to_fp8(
            gemm_tmp_, blk.v1.qn, blk.v1.kn, v_rope3d, q_fp8_buf, q_sc_buf, k_fp8_buf, k_sc_buf, m,
            vd, vh, vhd, eps, stream, k_cap_dst, k_cap_sc, cap_tok);
        kernels::ltx23::launch_quant_transpose_v_fp8_tile64(
            v1, 3 * vd, m, vh, vt_fp8_buf, v_sc_buf, stream, v_cap_dst, v_cap_sc, cap_tok / 64);
        toc(p_norms_epi);

        tic();
        kernels::ltx23::launch_flash_attn_d128_full_fp8_gated_fp4(
            q_fp8_buf, q_sc_buf, k_fp8_buf, k_sc_buf, vt_fp8_buf, v_sc_buf, gate_logits_,
            blk.v1.g.b, act_fp4_ws_, act_sf_ws_, m, m, vh, /*per_tile_k_scale=*/false,
            use_kv_cache ? ck_slot : nullptr,
            use_kv_cache ? reinterpret_cast<const float*>(ck_slot + carry_fp8_bytes) : nullptr,
            use_kv_cache ? cv_slot : nullptr,
            use_kv_cache ? reinterpret_cast<const float*>(cv_slot + carry_fp8_bytes) : nullptr,
            n_kv_carry, stream, 0, 0.0f, v_gate_stride, use_ref_kv ? rk_slot : nullptr,
            use_ref_kv ? reinterpret_cast<const float*>(rk_slot + ref_fp8_bytes) : nullptr,
            use_ref_kv ? rv_slot : nullptr,
            use_ref_kv ? reinterpret_cast<const float*>(rv_slot + ref_fp8_bytes) : nullptr,
            n_kv_ref, rcfg_.ref_kv_log2_bias, eff_ref_q_start, rcfg_.ref_kv_ramp_span);
        toc(p_v1_attn);
      } else {
        tic();
        void* ck_cap = capture_kv
                           ? (static_cast<std::byte*>(v_carry_k_cache_) +
                              static_cast<std::size_t>(bi) * carry_kv_slot)
                           : (capture_ref_kv ? (static_cast<std::byte*>(v_ref_k_cache_) +
                                                static_cast<std::size_t>(bi) * ref_kv_slot)
                                             : nullptr);
        void* cv_cap = capture_kv
                           ? (static_cast<std::byte*>(v_carry_v_cache_) +
                              static_cast<std::size_t>(bi) * carry_kv_slot)
                           : (capture_ref_kv ? (static_cast<std::byte*>(v_ref_v_cache_) +
                                                static_cast<std::size_t>(bi) * ref_kv_slot)
                                             : nullptr);
        kernels::ltx23::launch_qk_rmsnorm_splitrope_strided_bf16(
            gemm_tmp_, blk.v1.qn, blk.v1.kn, v_rope3d, m, vd, vh, vhd, eps, stream, ck_cap, cv_cap,
            (capture_kv || capture_ref_kv) ? n_clean : 0);
        toc(p_norms_epi);

        const void* k1 = static_cast<const std::byte*>(gemm_tmp_) + static_cast<std::size_t>(vd) * 2;
        const void* ck_ptr = use_kv_cache
                                 ? (static_cast<const std::byte*>(v_carry_k_cache_) +
                                    static_cast<std::size_t>(bi) * carry_kv_slot)
                                 : nullptr;
        const void* cv_ptr = use_kv_cache
                                 ? (static_cast<const std::byte*>(v_carry_v_cache_) +
                                    static_cast<std::size_t>(bi) * carry_kv_slot)
                                 : nullptr;
        const void* rk_ptr = use_ref_kv
                                 ? (static_cast<const std::byte*>(v_ref_k_cache_) +
                                    static_cast<std::size_t>(bi) * ref_kv_slot)
                                 : nullptr;
        const void* rv_ptr = use_ref_kv
                                 ? (static_cast<const std::byte*>(v_ref_v_cache_) +
                                    static_cast<std::size_t>(bi) * ref_kv_slot)
                                 : nullptr;
        tic();
        kernels::ltx23::launch_flash_attn_d128_gated_fp4(
            gemm_tmp_, k1, v1, 3 * vd, 3 * vd, gate_logits_, blk.v1.g.b, act_fp4_ws_, act_sf_ws_, m,
            m, vh, ck_ptr, cv_ptr, n_kv_carry, stream, 0, 0.0f, v_gate_stride, rk_ptr, rv_ptr,
            n_kv_ref, rcfg_.ref_kv_log2_bias, eff_ref_q_start, rcfg_.ref_kv_ramp_span);
        toc(p_v1_attn);
      }

      tic();
      if (!run_quant_lin_prequant(act_fp4_ws_, act_sf_ws_, nullptr, blk.v1.o, gemm_tmp_, m,
                                  stream))
        return false;
      toc(p_v1_gemm);

      // Fused v1.o resid-gate -> vx_ + v2 RMSNorm/AdaLN -> act_fp4_ws_ + exact BF16 (or NVFP4) v2.g!
      if (use_fp4_gate) {
        tic();
        kernels::ltx23::launch_resid_gate_rmsnorm_adaln_fp4(
            gemm_tmp_, blk.v1.o.b, blk.v_sst, v_t_mod, vx_, /*resid_mode=*/2, /*resid_slots=*/9,
            /*resid_gate=*/2, blk.v_sst, v_t_mod, /*next_slots=*/9, /*next_shift=*/6,
            /*next_scale=*/7, nullptr, act_fp4_ws_, act_sf_ws_, m, vd, eff_n_clean, eff_k_ts, eps,
            stream);
        toc(p_norms_epi);
        tic();
        if (!run_quant_lin_prequant(act_fp4_ws_, act_sf_ws_, nullptr, blk.v2.g_q, gate_logits_, m,
                                    stream))
          return false;
        toc(p_gates);
      } else {
        tic();
        kernels::ltx23::launch_resid_gate_rmsnorm_adaln_fp4_gate(
            gemm_tmp_, blk.v1.o.b, blk.v_sst, v_t_mod, vx_, /*resid_mode=*/2, /*resid_slots=*/9,
            /*resid_gate=*/2, blk.v_sst, v_t_mod, /*next_slots=*/9, /*next_shift=*/6,
            /*next_scale=*/7, blk.v2.g.w, gate_logits_, act_fp4_ws_, act_sf_ws_, m, vd, vh,
            eff_n_clean, eff_k_ts, eps, stream);
        toc(p_norms_epi);
      }

      // 2b. Video Text Cross-Attention (`attn2`) — Pre-quantized FP8 (or BF16) Prompt K/V!
      tic();
      if (!run_quant_lin_prequant(act_fp4_ws_, act_sf_ws_, nullptr, blk.v2.q, gemm_tmp_, m,
                                  stream))
        return false;
      toc(p_v2_gemm);

      const std::size_t vp_blk_off = v_prompt_blk_off_[static_cast<std::size_t>(bi)];
      const auto* vpk_base =
          static_cast<const std::uint8_t*>(v_prompt_k_cache_) + vp_step_off + vp_blk_off;
      const auto* vpv_base =
          static_cast<const std::uint8_t*>(v_prompt_v_cache_) + vp_step_off + vp_blk_off;
      if (use_fp8_v2) {
        tic();
        kernels::ltx23::launch_bias_rmsnorm_splitrope_to_fp8(
            gemm_tmp_, blk.v2.q.b, blk.v2.qn, nullptr, q_fp8_buf, q_sc_buf, m, vd, vh, vhd, eps,
            stream);
        toc(p_norms_epi);

        tic();
        kernels::ltx23::launch_flash_attn_d128_full_fp8_gated_fp4(
            q_fp8_buf, q_sc_buf, vpk_base, reinterpret_cast<const float*>(vpk_base + vp_fp8_bytes),
            vpv_base, reinterpret_cast<const float*>(vpv_base + vp_fp8_bytes), gate_logits_,
            blk.v2.g.b, act_fp4_ws_, act_sf_ws_, m, sc, vh, /*per_tile_k_scale=*/true, nullptr,
            nullptr, nullptr, nullptr, 0, stream, active_ctx_reg_start_, active_ctx_reg_log2_bias_,
            v_gate_stride);
        toc(p_v2_attn);
      } else {
        tic();
        kernels::ltx23::launch_bias_rmsnorm_splitrope_bf16(gemm_tmp_, blk.v2.q.b, blk.v2.qn,
                                                           nullptr, gemm_tmp_, m, vd, vh, vhd, eps,
                                                           stream);
        toc(p_norms_epi);

        tic();
        kernels::ltx23::launch_flash_attn_d128_gated_fp4(
            gemm_tmp_, vpk_base, vpv_base, vd, vd, gate_logits_, blk.v2.g.b, act_fp4_ws_,
            act_sf_ws_, m, sc, vh, nullptr, nullptr, 0, stream, active_ctx_reg_start_,
            active_ctx_reg_log2_bias_, v_gate_stride);
        toc(p_v2_attn);
      }

      tic();
      if (!run_quant_lin_prequant(act_fp4_ws_, act_sf_ws_, nullptr, blk.v2.o, gemm_tmp_, m,
                                  stream))
        return false;
      toc(p_v2_gemm);

      // Fused v2.o resid-gate -> vx_pre_av + A2V FP4/gate (+ V2A FP4 on live_v2a) in ONE pass!
      const std::uint8_t* a2v_q_fp4 = act_fp4_ws_;
      const std::uint8_t* a2v_q_sf = act_sf_ws_;
      const void* a2v_gate_ptr = gate_logits_;
      if (live_v2a) {
        const bool need_v2a = (bi + 1 < cfg_.num_layers);
        if (use_fp4_gate) {
          tic();
          kernels::ltx23::launch_resid_gate_rmsnorm_adaln_fp4(
              gemm_tmp_, blk.v2.o.b, blk.v_sst, v_t_mod, vx_, /*resid_mode=*/2, /*resid_slots=*/9,
              /*resid_gate=*/8, blk.v_avsst, v_cass_mod, /*next_slots=*/4, /*next_shift=*/1,
              /*next_scale=*/0, nullptr, a2v_fp4_buf, a2v_sf_buf, m, vd, eff_n_clean, eff_k_ts, eps,
              stream, need_v2a ? v2a_fp4_buf : nullptr, need_v2a ? v2a_sf_buf : nullptr,
              /*aux_shift=*/3, /*aux_scale=*/2);
          toc(p_norms_epi);
          tic();
          if (!run_quant_lin_prequant(a2v_fp4_buf, a2v_sf_buf, nullptr, blk.a2v.g_q, a2v_gate_buf,
                                      m, stream))
            return false;
          toc(p_gates);
        } else {
          tic();
          kernels::ltx23::launch_resid_gate_rmsnorm_adaln_fp4_gate(
              gemm_tmp_, blk.v2.o.b, blk.v_sst, v_t_mod, vx_, /*resid_mode=*/2, /*resid_slots=*/9,
              /*resid_gate=*/8, blk.v_avsst, v_cass_mod, /*next_slots=*/4, /*next_shift=*/1,
              /*next_scale=*/0, blk.a2v.g.w, a2v_gate_buf, a2v_fp4_buf, a2v_sf_buf, m, vd, ah,
              eff_n_clean, eff_k_ts, eps, stream, need_v2a ? v2a_fp4_buf : nullptr,
              need_v2a ? v2a_sf_buf : nullptr, /*aux_shift=*/3, /*aux_scale=*/2);
          toc(p_norms_epi);
        }

        tic();
        if (!run_block_audio_and_v2a(bi, step_idx, m, eff_n_clean, eff_k_ts, v_cass_mod,
                                     v_cross_rope1d, need_v2a, stream,
                                     need_v2a ? v2a_fp4_buf : nullptr,
                                     need_v2a ? v2a_sf_buf : nullptr))
          return false;
        toc(p_v2a);

        a2v_q_fp4 = a2v_fp4_buf;
        a2v_q_sf = a2v_sf_buf;
        a2v_gate_ptr = a2v_gate_buf;
      } else {
        if (use_fp4_gate) {
          tic();
          kernels::ltx23::launch_resid_gate_rmsnorm_adaln_fp4(
              gemm_tmp_, blk.v2.o.b, blk.v_sst, v_t_mod, vx_, /*resid_mode=*/2, /*resid_slots=*/9,
              /*resid_gate=*/8, blk.v_avsst, v_cass_mod, /*next_slots=*/4, /*next_shift=*/1,
              /*next_scale=*/0, nullptr, act_fp4_ws_, act_sf_ws_, m, vd, eff_n_clean, eff_k_ts, eps,
              stream);
          toc(p_norms_epi);
          tic();
          if (!run_quant_lin_prequant(act_fp4_ws_, act_sf_ws_, nullptr, blk.a2v.g_q, gate_logits_,
                                      m, stream))
            return false;
          toc(p_gates);
        } else {
          tic();
          kernels::ltx23::launch_resid_gate_rmsnorm_adaln_fp4_gate(
              gemm_tmp_, blk.v2.o.b, blk.v_sst, v_t_mod, vx_, /*resid_mode=*/2, /*resid_slots=*/9,
              /*resid_gate=*/8, blk.v_avsst, v_cass_mod, /*next_slots=*/4, /*next_shift=*/1,
              /*next_scale=*/0, blk.a2v.g.w, gate_logits_, act_fp4_ws_, act_sf_ws_, m, vd, ah,
              eff_n_clean, eff_k_ts, eps, stream);
          toc(p_norms_epi);
        }
      }

      // 2c. Audio-to-Video Cross-Attention (`audio_to_video_attn`, in-place Q norm + FA2 d=64 -> FP4!)
      tic();
      if (!run_quant_lin_prequant(a2v_q_fp4, a2v_q_sf, nullptr, blk.a2v.q, gemm_tmp_, m, stream))
        return false;
      toc(p_a2v_gemm);

      tic();
      kernels::ltx23::launch_bias_rmsnorm_splitrope_bf16(gemm_tmp_, blk.a2v.q.b, blk.a2v.qn,
                                                         v_cross_rope1d, gemm_tmp_, m, ad, ah, ahd,
                                                         eps, stream);
      toc(p_norms_epi);

      const void* ak =
          static_cast<const std::byte*>(a2v_k_cache_) + static_cast<std::size_t>(bi) * a2v_slot;
      const void* av =
          static_cast<const std::byte*>(a2v_v_cache_) + static_cast<std::size_t>(bi) * a2v_slot;
      tic();
      kernels::ltx23::launch_flash_attn_d64_gated_fp4(
          gemm_tmp_, ak, av, ad, ad, a2v_gate_ptr, blk.a2v.g.b, act_fp4_ws_, act_sf_ws_, m, sa, ah,
          nullptr, nullptr, 0, stream, a2v_gate_stride);
      toc(p_a2v_attn);

      tic();
      if (!run_quant_lin_prequant(act_fp4_ws_, act_sf_ws_, nullptr, blk.a2v.o, gemm_tmp_, m,
                                  stream))
        return false;
      toc(p_a2v_gemm);

      // Fused a2v.o resid-gate (mode=3 broadcast!) -> vx_ + vff RMSNorm/AdaLN -> act_fp4_ws_ (no gate!)
      tic();
      kernels::ltx23::launch_resid_gate_rmsnorm_adaln_fp4(
          gemm_tmp_, blk.a2v.o.b, blk.v_avsst, v_cag_mod_zero_, vx_, /*resid_mode=*/3,
          /*resid_slots=*/5, /*resid_gate=*/4, blk.v_sst, v_t_mod, /*next_slots=*/9,
          /*next_shift=*/3, /*next_scale=*/4, /*norm_bf16_opt=*/nullptr, act_fp4_ws_, act_sf_ws_, m,
          vd, eff_n_clean, eff_k_ts, eps, stream);
      toc(p_norms_epi);

      // 2d. Video FFN (4096 -> 16384 -> 4096): SM121 hardware-fused GELU_BIAS + NVFP4_OUT!
      tic();
      const std::size_t q_ff_bytes = align256(static_cast<std::size_t>(m) * (cfg_.v_ffn >> 1));
      auto* ff_fp4 = static_cast<std::uint8_t*>(gemm_tmp_);
      auto* ff_sf = ff_fp4 + q_ff_bytes;
      void* ff_out_bf16 = q_buf_;
      // The adapter adds a residual before GeLU, so it needs the unfused path.
      if (!motion_guide_ && blk.vff0.is_nvfp4 && blk.vff2.is_nvfp4 &&
          kernels::ltx23::nvfp4_cublaslt_gemm_prequant_gelu_bias_fp4out_tn(
              act_fp4_ws_, act_sf_ws_, static_cast<const std::uint8_t*>(blk.vff0.w), blk.vff0.sfb,
              blk.vff0.s2, blk.vff0.b, ff_out_bf16, ff_fp4, ff_sf, m, cfg_.v_ffn, vd, stream)) {
        if (!run_quant_lin_prequant(ff_fp4, ff_sf, nullptr, blk.vff2, ff_out_bf16, m, stream))
          return false;
        toc(p_ff_gemm);
      } else {
        if (!run_quant_lin_prequant(act_fp4_ws_, act_sf_ws_, nullptr, blk.vff0, gemm_tmp_, m,
                                    stream))
          return false;
        toc(p_ff_gemm);

        tic();
        kernels::ltx23::launch_bias_gelu_quant_fp4_bf16(gemm_tmp_, blk.vff0.b, act_fp4_ws_,
                                                        act_sf_ws_, m, cfg_.v_ffn, stream);
        toc(p_norms_epi);

        tic();
        if (!run_quant_lin_prequant(act_fp4_ws_, act_sf_ws_, nullptr, blk.vff2, ff_out_bf16, m,
                                    stream))
          return false;
        toc(p_ff_gemm);
      }

      // Fused vff2 resid-gate -> vx_ (+ NEXT fused block's v1 RMSNorm/AdaLN + gate when next block is also fused!)
      if (is_blk_fused(bi + 1)) {
        const auto& nblk = blocks_[static_cast<std::size_t>(bi + 1)];
        if (use_fp4_gate) {
          tic();
          kernels::ltx23::launch_resid_gate_rmsnorm_adaln_fp4(
              ff_out_bf16, blk.vff2.b, blk.v_sst, v_t_mod, vx_, /*resid_mode=*/2, /*resid_slots=*/9,
              /*resid_gate=*/5, nblk.v_sst, v_t_mod, /*next_slots=*/9, /*next_shift=*/0,
              /*next_scale=*/1, nullptr, act_fp4_ws_, act_sf_ws_, m, vd, eff_n_clean, eff_k_ts, eps,
              stream);
          toc(p_norms_epi);
          tic();
          if (!run_quant_lin_prequant(act_fp4_ws_, act_sf_ws_, nullptr, nblk.v1.g_q, gate_logits_,
                                      m, stream))
            return false;
          toc(p_gates);
        } else {
          tic();
          kernels::ltx23::launch_resid_gate_rmsnorm_adaln_fp4_gate(
              ff_out_bf16, blk.vff2.b, blk.v_sst, v_t_mod, vx_, /*resid_mode=*/2, /*resid_slots=*/9,
              /*resid_gate=*/5, nblk.v_sst, v_t_mod, /*next_slots=*/9, /*next_shift=*/0,
              /*next_scale=*/1, nblk.v1.g.w, gate_logits_, act_fp4_ws_, act_sf_ws_, m, vd, vh,
              eff_n_clean, eff_k_ts, eps, stream);
          toc(p_norms_epi);
        }
      } else {
        tic();
        kernels::ltx23::launch_epilogue_bf16(ff_out_bf16, blk.vff2.b, blk.v_sst, v_t_mod, vx_, m,
                                             vd, eff_n_clean, eff_k_ts, 9, 0, 2, /*gate=*/5,
                                             stream);
        toc(p_norms_epi);
      }
    } else {
      // Full-BF16 (or unaligned-M) block path: zero quantization in weights, gates, or attention!
      const bool v1_qkv_fp4 = use_cublaslt_nvfp4_ && blk.v1.qkv.is_nvfp4;
      const bool v1_o_fp4 = use_cublaslt_nvfp4_ && blk.v1.o.is_nvfp4;
      const bool v2_q_fp4 = use_cublaslt_nvfp4_ && blk.v2.q.is_nvfp4;
      const bool v2_o_fp4 = use_cublaslt_nvfp4_ && blk.v2.o.is_nvfp4;
      const bool a2v_q_fp4 = use_cublaslt_nvfp4_ && blk.a2v.q.is_nvfp4;
      const bool a2v_o_fp4 = use_cublaslt_nvfp4_ && blk.a2v.o.is_nvfp4;
      const bool vff0_fp4 = use_cublaslt_nvfp4_ && blk.vff0.is_nvfp4;

      // 2a. Video Self-Attention (`attn1`)
      tic();
      kernels::ltx23::launch_rmsnorm_adaln_dual_bf16_fp4(
          vx_, blk.v_sst, v_t_mod, norm_v_, v1_qkv_fp4 ? act_fp4_ws_ : nullptr,
          v1_qkv_fp4 ? act_sf_ws_ : nullptr, m, vd, eff_n_clean, eff_k_ts, 9, /*shift=*/0,
          /*scale=*/1, eps, stream);
      toc(p_norms_epi);

      tic();
      if (!run_quant_lin_prequant(act_fp4_ws_, act_sf_ws_, norm_v_, blk.v1.qkv, gemm_tmp_, m,
                                  stream))
        return false;
      toc(p_v1_gemm);

      tic();
      if (!kernels::ltx23::gemm_bf16_tn(norm_v_, blk.v1.g.w, gate_logits_, m, vh, vd, stream))
        return false;
      toc(p_gates);

      tic();
      kernels::ltx23::launch_qkv_split_rmsnorm_splitrope_bf16(
          gemm_tmp_, blk.v1.qkv.b, blk.v1.qn, blk.v1.kn, v_rope3d, q_buf_, k_buf_, v_buf_, m,
          vd, vh, vhd, eps, stream);
      if (capture_kv) {
        void* ck_dst =
            static_cast<std::byte*>(v_carry_k_cache_) + static_cast<std::size_t>(bi) * carry_kv_slot;
        void* cv_dst =
            static_cast<std::byte*>(v_carry_v_cache_) + static_cast<std::size_t>(bi) * carry_kv_slot;
        cudaMemcpyAsync(ck_dst, k_buf_, static_cast<std::size_t>(n_clean) * vd * 2,
                        cudaMemcpyDeviceToDevice, stream);
        cudaMemcpyAsync(cv_dst, v_buf_, static_cast<std::size_t>(n_clean) * vd * 2,
                        cudaMemcpyDeviceToDevice, stream);
      }
      toc(p_norms_epi);

      const void* ck_ptr = use_kv_cache
                               ? (static_cast<const std::byte*>(v_carry_k_cache_) +
                                  static_cast<std::size_t>(bi) * carry_kv_slot)
                               : nullptr;
      const void* cv_ptr = use_kv_cache
                               ? (static_cast<const std::byte*>(v_carry_v_cache_) +
                                  static_cast<std::size_t>(bi) * carry_kv_slot)
                               : nullptr;
      const int n_kv_carry = use_kv_cache ? n_clean : 0;
      tic();
      kernels::ltx23::launch_flash_attn_d128_bf16(q_buf_, k_buf_, v_buf_, attn_out_, m, m, vh,
                                                  ck_ptr, cv_ptr, n_kv_carry, stream);
      toc(p_v1_attn);

      tic();
      kernels::ltx23::launch_head_gate_quant_fp4_bf16(
          attn_out_, gate_logits_, blk.v1.g.b, v1_o_fp4 ? nullptr : norm_v_,
          v1_o_fp4 ? act_fp4_ws_ : nullptr, v1_o_fp4 ? act_sf_ws_ : nullptr,
          m, vd, vh, vhd, stream);
      toc(p_norms_epi);

      tic();
      if (!run_quant_lin_prequant(act_fp4_ws_, act_sf_ws_, norm_v_, blk.v1.o, gemm_tmp_, m, stream))
        return false;
      toc(p_v1_gemm);

      tic();
      kernels::ltx23::launch_epilogue_bf16(gemm_tmp_, blk.v1.o.b, blk.v_sst, v_t_mod, vx_, m, vd,
                                           eff_n_clean, eff_k_ts, 9, 0, 2, /*gate=*/2, stream);
      toc(p_norms_epi);

      // 2b. Video Text Cross-Attention (`attn2`) — Exact BF16 Cached Prompt K/V!
      tic();
      kernels::ltx23::launch_rmsnorm_adaln_dual_bf16_fp4(
          vx_, blk.v_sst, v_t_mod, norm_v_, v2_q_fp4 ? act_fp4_ws_ : nullptr,
          v2_q_fp4 ? act_sf_ws_ : nullptr, m, vd, eff_n_clean, eff_k_ts, 9, /*shift=*/6,
          /*scale=*/7, eps, stream);
      toc(p_norms_epi);

      tic();
      if (!run_quant_lin_prequant(act_fp4_ws_, act_sf_ws_, norm_v_, blk.v2.q, gemm_tmp_, m, stream))
        return false;
      toc(p_v2_gemm);

      tic();
      if (!kernels::ltx23::gemm_bf16_tn(norm_v_, blk.v2.g.w, gate_logits_, m, vh, vd, stream))
        return false;
      toc(p_gates);

      tic();
      kernels::ltx23::launch_bias_rmsnorm_splitrope_bf16(gemm_tmp_, blk.v2.q.b, blk.v2.qn, nullptr,
                                                         q_buf_, m, vd, vh, vhd, eps, stream);
      toc(p_norms_epi);

      const std::size_t vp_blk_off = v_prompt_blk_off_[static_cast<std::size_t>(bi)];
      const void* vpk = static_cast<const std::byte*>(v_prompt_k_cache_) + vp_step_off + vp_blk_off;
      const void* vpv = static_cast<const std::byte*>(v_prompt_v_cache_) + vp_step_off + vp_blk_off;
      tic();
      kernels::ltx23::launch_flash_attn_d128_bf16(q_buf_, vpk, vpv, attn_out_, m, sc, vh, nullptr,
                                                  nullptr, 0, stream, active_ctx_reg_start_,
                                                  active_ctx_reg_log2_bias_);
      toc(p_v2_attn);

      tic();
      kernels::ltx23::launch_head_gate_quant_fp4_bf16(
          attn_out_, gate_logits_, blk.v2.g.b, v2_o_fp4 ? nullptr : norm_v_,
          v2_o_fp4 ? act_fp4_ws_ : nullptr, v2_o_fp4 ? act_sf_ws_ : nullptr,
          m, vd, vh, vhd, stream);
      toc(p_norms_epi);

      tic();
      if (!run_quant_lin_prequant(act_fp4_ws_, act_sf_ws_, norm_v_, blk.v2.o, gemm_tmp_, m, stream))
        return false;
      toc(p_v2_gemm);

      tic();
      kernels::ltx23::launch_epilogue_bf16(gemm_tmp_, blk.v2.o.b, blk.v_sst, v_t_mod, vx_, m, vd,
                                           eff_n_clean, eff_k_ts, 9, 0, 2, /*gate=*/8, stream);
      toc(p_norms_epi);

      if (live_v2a) {
        tic();
        if (!run_block_audio_and_v2a(bi, step_idx, m, eff_n_clean, eff_k_ts, v_cass_mod,
                                     v_cross_rope1d, bi + 1 < cfg_.num_layers, stream))
          return false;
        toc(p_v2a);
      }

      // 2c. Audio-to-Video Cross-Attention (`audio_to_video_attn`, FA2 d=64)
      tic();
      kernels::ltx23::launch_rmsnorm_adaln_dual_bf16_fp4(
          vx_, blk.v_avsst, v_cass_mod, norm_v_, a2v_q_fp4 ? act_fp4_ws_ : nullptr,
          a2v_q_fp4 ? act_sf_ws_ : nullptr, m, vd, eff_n_clean, eff_k_ts, 4, /*shift=*/1,
          /*scale=*/0, eps, stream);
      toc(p_norms_epi);

      tic();
      if (!run_quant_lin_prequant(act_fp4_ws_, act_sf_ws_, norm_v_, blk.a2v.q, gemm_tmp_, m, stream))
        return false;
      toc(p_a2v_gemm);

      tic();
      if (!kernels::ltx23::gemm_bf16_tn(norm_v_, blk.a2v.g.w, gate_logits_, m, ah, vd, stream))
        return false;
      toc(p_gates);

      tic();
      kernels::ltx23::launch_bias_rmsnorm_splitrope_bf16(gemm_tmp_, blk.a2v.q.b, blk.a2v.qn,
                                                         v_cross_rope1d, q_buf_, m, ad, ah, ahd,
                                                         eps, stream);
      toc(p_norms_epi);

      const void* ak =
          static_cast<const std::byte*>(a2v_k_cache_) + static_cast<std::size_t>(bi) * a2v_slot;
      const void* av =
          static_cast<const std::byte*>(a2v_v_cache_) + static_cast<std::size_t>(bi) * a2v_slot;
      tic();
      kernels::ltx23::launch_flash_attn_d64_bf16(q_buf_, ak, av, attn_out_, m, sa, ah, nullptr,
                                                 nullptr, 0, stream);
      toc(p_a2v_attn);

      tic();
      kernels::ltx23::launch_head_gate_quant_fp4_bf16(
          attn_out_, gate_logits_, blk.a2v.g.b, a2v_o_fp4 ? nullptr : norm_v_,
          a2v_o_fp4 ? act_fp4_ws_ : nullptr, a2v_o_fp4 ? act_sf_ws_ : nullptr,
          m, ad, ah, ahd, stream);
      toc(p_norms_epi);

      tic();
      if (!run_quant_lin_prequant(act_fp4_ws_, act_sf_ws_, norm_v_, blk.a2v.o, gemm_tmp_, m, stream))
        return false;
      toc(p_a2v_gemm);

      tic();
      kernels::ltx23::launch_epilogue_bf16(gemm_tmp_, blk.a2v.o.b, blk.v_avsst, v_cag_mod_zero_, vx_,
                                           m, vd, eff_n_clean, eff_k_ts, 5, 0, 3, /*gate=*/4, stream);
      toc(p_norms_epi);

      // 2d. Video FFN (4096 -> 16384 -> 4096) — non-aliasing output buffer (`q_buf_`) in BF16!
      tic();
      kernels::ltx23::launch_rmsnorm_adaln_dual_bf16_fp4(
          vx_, blk.v_sst, v_t_mod, vff0_fp4 ? nullptr : norm_v_,
          vff0_fp4 ? act_fp4_ws_ : nullptr, vff0_fp4 ? act_sf_ws_ : nullptr,
          m, vd, eff_n_clean, eff_k_ts, 9, /*shift=*/3, /*scale=*/4, eps, stream);
      toc(p_norms_epi);

      tic();
      if (!run_quant_lin_prequant(act_fp4_ws_, act_sf_ws_, norm_v_, blk.vff0, gemm_tmp_, m, stream))
        return false;
      toc(p_ff_gemm);

      void* ff_out = q_buf_;
      if (use_cublaslt_nvfp4_ && blk.vff2.is_nvfp4) {
        tic();
        kernels::ltx23::launch_bias_gelu_quant_fp4_bf16(gemm_tmp_, blk.vff0.b, act_fp4_ws_,
                                                        act_sf_ws_, m, cfg_.v_ffn, stream);
        toc(p_norms_epi);
        tic();
        if (!run_quant_lin_prequant(act_fp4_ws_, act_sf_ws_, nullptr, blk.vff2, ff_out, m, stream))
          return false;
        toc(p_ff_gemm);
      } else {
        tic();
        kernels::ltx23::launch_epilogue_bf16(gemm_tmp_, blk.vff0.b, nullptr, nullptr, gemm_tmp_, m,
                                             cfg_.v_ffn, 0, 1, 1, 1, 0, 0, stream);
        toc(p_norms_epi);
        tic();
        if (!run_quant_lin_prequant(nullptr, nullptr, gemm_tmp_, blk.vff2, ff_out, m, stream))
          return false;
        toc(p_ff_gemm);
      }

      tic();
      kernels::ltx23::launch_epilogue_bf16(ff_out, blk.vff2.b, blk.v_sst, v_t_mod, vx_, m, vd,
                                           eff_n_clean, eff_k_ts, 9, 0, 2, /*gate=*/5, stream);
      toc(p_norms_epi);
    }
  }

  if (do_prof) {
    cudaEventDestroy(pe0);
    cudaEventDestroy(pe1);
    const double sum = p_v1_gemm + p_v1_attn + p_v2_gemm + p_v2_attn + p_a2v_gemm + p_a2v_attn +
                       p_ff_gemm + p_gates + p_norms_epi + p_v2a;
    std::fprintf(stderr,
                 "[ltx23-prof] 48L step=%d (m=%d, carry=%d, S_ctx=%d, S_a=%d, v2a=%d) sum=%.2f ms:\n"
                 "  v1_gemm=%.2f  v2_gemm=%.2f  a2v_gemm=%.2f  ff_gemm=%.2f (tot_nvfp4=%.2f)\n"
                 "  v1_attn=%.2f  v2_attn=%.2f  a2v_attn=%.2f (tot_attn=%.2f)\n"
                 "  gates_bf16=%.2f  norms_quants_rope_epi=%.2f  audio_v2a=%.2f\n",
                 step_idx, m, use_kv_cache ? n_clean : 0, sc, sa, live_v2a ? 1 : 0, sum, p_v1_gemm,
                 p_v2_gemm, p_a2v_gemm, p_ff_gemm, p_v1_gemm + p_v2_gemm + p_a2v_gemm + p_ff_gemm,
                 p_v1_attn, p_v2_attn, p_a2v_attn, p_v1_attn + p_v2_attn + p_a2v_attn, p_gates,
                 p_norms_epi, p_v2a);
  }

  // 3. Output Head: LayerNorm(no affine) + AdaLN(out_sst + embedded_t) -> proj_out [m, 128] (last slice!)
  if (is_last_slice) {
    kernels::ltx23::launch_layernorm_out_adaln_bf16(vx_, v_out_sst_, v_t_emb, norm_v_, m, vd,
                                                    eff_n_clean, eff_k_ts, eps, stream);
    return run_bf16_lin(norm_v_, v_proj_out_, v_vel_out, m, 0, stream);
  }
  return true;
}

bool Ltx23ModelSlot::run_dit_slice_cached(int clean_bank, int graph_slot, int sched_slot,
                                          int slice_idx, bool force_capture_kv, bool force_live_v2a,
                                          cudaStream_t stream, std::string* err_out) {
  const int b = (clean_bank == 1) ? 1 : 0;
  const int gs = std::clamp(graph_slot, 0, kMaxSteps);
  const int sl = std::clamp(slice_idx, 0, kDitSlices - 1);
  auto& slot = dit_slice_graphs_[b][gs][sl];
  if (slot.captured()) {
    if (!slot.launch(stream)) {
      if (err_out) *err_out = "LTX-2.3 DiT sub-step graph launch failed";
      return false;
    }
    return true;
  }
  if (!graphs_warmed_[b]) {
    if (!run_dit_slice_body(sched_slot, sl, force_capture_kv, force_live_v2a, stream)) {
      if (err_out) *err_out = "LTX-2.3 DiT sub-step warmup failed";
      return false;
    }
    return true;
  }
  if (slot.begin_capture(stream)) {
    const bool ok = run_dit_slice_body(sched_slot, sl, force_capture_kv, force_live_v2a, stream);
    if (ok && slot.end_capture(stream)) {
      if (!slot.launch(stream)) {
        if (err_out) *err_out = "LTX-2.3 DiT sub-step graph launch after capture failed";
        return false;
      }
      return true;
    }
    if (!ok) {
      if (err_out) *err_out = "LTX-2.3 DiT sub-step failed during graph capture";
      return false;
    }
  }
  return run_dit_slice_body(sched_slot, sl, force_capture_kv, force_live_v2a, stream);
}

bool Ltx23ModelSlot::run_dit_step_body(int step_idx, cudaStream_t stream) {
  for (int sl = 0; sl < kDitSlices; ++sl) {
    if (!run_dit_slice_body(step_idx, sl, false, false, stream)) return false;
  }
  return true;
}
#endif

bool Ltx23ModelSlot::load_prompts_glit(const std::string& prompts_glit_path, bool replace,
                                       int* added_out, std::string* err_out) {
  if (prompts_glit_path.empty()) {
    if (err_out) *err_out = "prompts_glit_path is empty";
    return false;
  }
  GlitFile pf;
  if (!pf.open(prompts_glit_path, err_out)) return false;
  if (replace) prompts_.clear();
  const std::size_t base_off = pf.payload_offset();
  int added = 0;
  for (const auto& tv : pf.tensors()) {
    if (tv.name.size() > 2 && tv.name.compare(tv.name.size() - 2, 2, ".v") == 0) {
      const std::string pname(tv.name.substr(0, tv.name.size() - 2));
      const TensorView* ta = pf.find(pname + ".a");
      if (!ta || tv.byte_size == 0 || ta->byte_size == 0) continue;
      // Index disk offsets lazily (0 B host RAM until set_prompt reads the active prompt!).
      PromptEntry pe;
      pe.s_ctx = static_cast<int>(tv.shape[0]);
      pe.glit_path = prompts_glit_path;
      pe.v_file_off = base_off + tv.rel_offset;
      pe.v_bytes = tv.byte_size;
      pe.a_file_off = base_off + ta->rel_offset;
      pe.a_bytes = ta->byte_size;
      prompts_[pname] = std::move(pe);
      ++added;
    }
  }
  pf.close();
  if (added_out) *added_out = added;
  return true;
}

bool Ltx23ModelSlot::register_prompt(const std::string& name, int s_ctx,
                                     std::vector<std::uint16_t> v_ctx,
                                     std::vector<std::uint16_t> a_ctx, std::string* err_out) {
  if (name.empty() || s_ctx <= 0) {
    if (err_out) *err_out = "register_prompt requires non-empty name and s_ctx > 0";
    return false;
  }
  const std::size_t expect_v = static_cast<std::size_t>(s_ctx) * static_cast<std::size_t>(cfg_.v_dim);
  const std::size_t expect_a = static_cast<std::size_t>(s_ctx) * static_cast<std::size_t>(cfg_.a_dim);
  if (v_ctx.size() != expect_v || a_ctx.size() != expect_a) {
    if (err_out) *err_out = "register_prompt tensor dimensions do not match model v_dim/a_dim";
    return false;
  }
  PromptEntry pe;
  pe.s_ctx = s_ctx;
  pe.v_ctx = std::move(v_ctx);
  pe.a_ctx = std::move(a_ctx);
  prompts_[name] = std::move(pe);
  return true;
}

std::vector<std::string> Ltx23ModelSlot::prompt_names() const {
  std::vector<std::string> out;
  out.reserve(prompts_.size());
  for (const auto& [k, _] : prompts_) out.push_back(k);
  std::sort(out.begin(), out.end());
  return out;
}

bool Ltx23ModelSlot::set_prompt(const std::string& prompt_name, const CudaContext& cuda,
                                std::string* err_out) {
  auto it = prompts_.find(prompt_name);
  if (it == prompts_.end()) {
    if (err_out) *err_out = "LTX-2.3 prompt not found: " + prompt_name;
    return false;
  }
  active_prompt_ = prompt_name;
  int eff_max_ctx = rcfg_.max_ctx;
  if (const char* env_ctx = std::getenv("GLITTER_LTX23_MAX_CTX")) {
    const int parsed = std::atoi(env_ctx);
    if (parsed > 0) eff_max_ctx = parsed;
  }
#if GLITTER_HAS_CUDA
  const int prev_sc = active_ctx_len_;
  const int prev_reg_start = active_ctx_reg_start_;
  const float prev_reg_bias = active_ctx_reg_log2_bias_;
#endif
  const int full_sc = it->second.s_ctx;
  int sc = (eff_max_ctx > 0 && eff_max_ctx < full_sc) ? eff_max_ctx : full_sc;
  if (allocated_max_ctx_ > 0 && sc > allocated_max_ctx_) sc = allocated_max_ctx_;
  active_ctx_len_ = sc;
  active_ctx_reg_start_ = 0;
  active_ctx_reg_log2_bias_ = 0.0f;
#if GLITTER_HAS_CUDA
  if (cuda.ready()) {
    const bool fold = (sc >= 256 && sc < full_sc && (sc % 128 == 0) && (full_sc % 128 == 0));
    if (fold) {
      const int reg_start = sc - 128;
      const int n_copies = (full_sc - reg_start) / 128;
      active_ctx_reg_start_ = reg_start;
      active_ctx_reg_log2_bias_ = std::log2(static_cast<float>(n_copies));
    }
    // `v_prompt_k_cache_` / `v_prompt_v_cache_` live at fixed pointers in `work_slab_`:
    // switching between same-shape prompts (e.g. pixel_talk <-> pixel_idle <-> pixel_dream)
    // updates the KV caches in place WITHOUT invalidating the 24 captured CUDA Graphs!
    if (prev_sc != active_ctx_len_ || prev_reg_start != active_ctx_reg_start_ ||
        std::fabs(prev_reg_bias - active_ctx_reg_log2_bias_) > 1e-6f) {
      invalidate_graphs();
    }
    cudaStream_t stream = cuda.stream();
    // Materialize disk-backed prompt on demand via pread + POSIX_FADV_DONTNEED (~4-8 MiB transient).
    std::vector<std::uint16_t> v_disk_buf, a_disk_buf;
    const std::vector<std::uint16_t>* v_src = &it->second.v_ctx;
    const std::vector<std::uint16_t>* a_src = &it->second.a_ctx;
    if (v_src->empty() && !it->second.glit_path.empty()) {
      auto read_slice = [&](const std::string& path, std::size_t off, std::size_t nbytes,
                            std::vector<std::uint16_t>& dst) -> bool {
        dst.resize(nbytes / sizeof(std::uint16_t));
#ifndef _WIN32
        const int fd = ::open(path.c_str(), O_RDONLY);
        if (fd < 0) return false;
        auto* out_b = reinterpret_cast<std::uint8_t*>(dst.data());
        std::size_t got = 0;
        while (got < nbytes) {
          const ssize_t r =
              ::pread(fd, out_b + got, nbytes - got, static_cast<off_t>(off + got));
          if (r <= 0) {
            ::close(fd);
            return false;
          }
          got += static_cast<std::size_t>(r);
        }
#if defined(POSIX_FADV_DONTNEED)
        (void)::posix_fadvise(fd, static_cast<off_t>(off), static_cast<off_t>(nbytes),
                              POSIX_FADV_DONTNEED);
#endif
        ::close(fd);
        return true;
#else
        std::ifstream ifs(path, std::ios::binary);
        if (!ifs) return false;
        ifs.seekg(static_cast<std::streamoff>(off), std::ios::beg);
        return static_cast<bool>(ifs.read(reinterpret_cast<char*>(dst.data()),
                                          static_cast<std::streamsize>(nbytes)));
#endif
      };
      if (!read_slice(it->second.glit_path, it->second.v_file_off, it->second.v_bytes,
                      v_disk_buf) ||
          !read_slice(it->second.glit_path, it->second.a_file_off, it->second.a_bytes,
                      a_disk_buf)) {
        if (err_out) *err_out = "Failed reading lazy LTX prompt from " + it->second.glit_path;
        return false;
      }
      v_src = &v_disk_buf;
      a_src = &a_disk_buf;
    }
    // Register-Sink Multiplicity Folding:
    // LTX-2.3 Embeddings1DConnector places valid text tokens at [0..N_valid-1] and tiles
    // 128 learnable registers across [128..full_sc-1] as softmax attention sinks.
    // Folding the K=(full_sc-reg_start)/128 register copies into 128 averaged register tokens
    // with logit bias +log2(K) preserves the exact 1024-token softmax mass at 4x speed!
    if (fold) {
      const int reg_start = active_ctx_reg_start_;
      const int n_copies = (full_sc - reg_start) / 128;

      auto fold_ctx = [&](const std::vector<std::uint16_t>& src, int dim,
                          std::vector<std::uint16_t>& dst) {
        dst.resize(static_cast<std::size_t>(sc) * dim);
        std::memcpy(dst.data(), src.data(),
                    static_cast<std::size_t>(reg_start) * dim * sizeof(std::uint16_t));
        const float inv_n = 1.0f / static_cast<float>(n_copies);
        for (int r = 0; r < 128; ++r) {
          for (int d = 0; d < dim; ++d) {
            float acc = 0.0f;
            for (int c = 0; c < n_copies; ++c) {
              const std::size_t idx =
                  static_cast<std::size_t>(reg_start + c * 128 + r) * dim + d;
              const std::uint32_t bits = static_cast<std::uint32_t>(src[idx]) << 16;
              float fv = 0.0f;
              std::memcpy(&fv, &bits, sizeof(float));
              acc += fv;
            }
            const float avg = acc * inv_n;
            std::uint32_t bits = 0;
            std::memcpy(&bits, &avg, sizeof(float));
            bits += 0x7FFFu + ((bits >> 16) & 1u);
            dst[static_cast<std::size_t>(reg_start + r) * dim + d] =
                static_cast<std::uint16_t>(bits >> 16);
          }
        }
      };
      std::vector<std::uint16_t> v_folded, a_folded;
      fold_ctx(*v_src, cfg_.v_dim, v_folded);
      fold_ctx(*a_src, cfg_.a_dim, a_folded);
      cudaMemcpyAsync(v_ctx_dev_, v_folded.data(), v_folded.size() * 2, cudaMemcpyHostToDevice,
                      stream);
      cudaMemcpyAsync(a_ctx_dev_, a_folded.data(), a_folded.size() * 2, cudaMemcpyHostToDevice,
                      stream);
      cudaStreamSynchronize(stream);
    } else {
      cudaMemcpyAsync(v_ctx_dev_, v_src->data(),
                      static_cast<std::size_t>(sc) * cfg_.v_dim * 2, cudaMemcpyHostToDevice,
                      stream);
      cudaMemcpyAsync(a_ctx_dev_, a_src->data(),
                      static_cast<std::size_t>(sc) * cfg_.a_dim * 2, cudaMemcpyHostToDevice,
                      stream);
      if (!v_disk_buf.empty()) cudaStreamSynchronize(stream);
    }
    if (!precompute_prompt_kv(stream)) {
      if (err_out) *err_out = "LTX-2.3 precompute_prompt_kv failed";
      return false;
    }
    has_speech_ref_kv_ = false;
    if (has_ref_latent_ && rcfg_.ref_kv_sink) {
      if (!precompute_ref_kv(stream)) {
        if (err_out) *err_out = "LTX-2.3 precompute_ref_kv failed";
        return false;
      }
    }
    cudaStreamSynchronize(stream);
  }
#else
  (void)cuda;
#endif
  return true;
}

bool Ltx23ModelSlot::set_reference_rgb24(const std::uint8_t* rgb_hwc, int w, int h,
                                         const CudaContext& cuda, std::string* err_out,
                                         int crf_override) {
#if !GLITTER_HAS_CUDA
  (void)rgb_hwc; (void)w; (void)h; (void)cuda; (void)crf_override;
  if (err_out) *err_out = "LTX-2.3 requires CUDA";
  return false;
#else
  if (!rgb_hwc || w < 2 || h < 2) {
    if (err_out) *err_out = "reference RGB24 dimensions must be at least 2x2";
    return false;
  }
  if (!vae_enc_trt_.valid()) {
    if (err_out) *err_out = "LTX-2.3 Video VAE Encoder TRT plan not loaded";
    return false;
  }
  const int dst_w = rcfg_.width;
  const int dst_h = rcfg_.height;
  const int eff_crf = (crf_override >= 0) ? crf_override : rcfg_.ref_crf;
  std::vector<std::uint8_t> crf_buf;
  const std::uint8_t* src_rgb = rgb_hwc;
  const std::array<int, 5> as{w, h, eff_crf, dst_w, dst_h};
  const std::size_t n_bytes = static_cast<std::size_t>(w) * h * 3;
  if (eff_crf > 0 && as == ref_made_as_ && ref_made_from_.size() == n_bytes &&
      std::memcmp(ref_made_from_.data(), rgb_hwc, n_bytes) == 0) {
    src_rgb = ref_made_.data();  // an avatar's takes all start from the same portrait
  } else if (eff_crf > 0 || w != dst_w || h != dst_h) {
    if (preprocess_rgb24_crf(rgb_hwc, w, h, eff_crf, crf_buf, dst_w, dst_h)) {
      ref_made_as_ = as;
      ref_made_from_.assign(rgb_hwc, rgb_hwc + n_bytes);
      ref_made_ = std::move(crf_buf);
      src_rgb = ref_made_.data();
    } else {
      if (eff_crf > 0) {
        std::fprintf(stderr,
                     "[glitter-ltx23] warning: CRF-%d still preprocessing unavailable (ffmpeg/libx264); "
                     "using bilinear resized reference RGB24\n",
                     eff_crf);
      }
      resize_center_crop_rgb24(rgb_hwc, w, h, dst_w, dst_h, crf_buf);
      src_rgb = crf_buf.data();
    }
  }
  cudaStream_t stream = cuda.stream();
  const int hw = dst_w * dst_h;
  const int hw_lat = (dst_h / 32) * (dst_w / 32);
  cudaMemcpyAsync(rgb_u8_dev_, src_rgb, static_cast<std::size_t>(hw) * 3, cudaMemcpyHostToDevice,
                  stream);
  kernels::ltx23::launch_rgb_u8_thwc_to_f32_cthw(rgb_u8_dev_, trt_venc_in_, 1, hw, stream);
  {
    std::vector<std::int64_t> cur_dims;
    if (vae_enc_trt_.get_tensor_shape("rgb", cur_dims) && cur_dims.size() >= 5 &&
        (cur_dims[2] != 1 || cur_dims[3] != dst_h || cur_dims[4] != dst_w)) {
      if (!vae_enc_trt_.set_input_shape("rgb", {1, 3, 1, dst_h, dst_w}, err_out))
        return false;
    }
  }
  if (!vae_enc_trt_.set_tensor("rgb", trt_venc_in_, err_out) ||
      !vae_enc_trt_.set_tensor("latents", trt_venc_out_, err_out) ||
      !vae_enc_trt_.enqueue(stream, err_out))
    return false;
  // Convert [1, 128, 1, H_lat, W_lat] F32 -> [H_lat*W_lat, 128] BF16 (via gemm_tmp_ scratch -> patchify)
  kernels::ltx23::launch_f32_to_bf16(trt_venc_out_, gemm_tmp_, cfg_.v_in_ch * hw_lat, stream);
  kernels::ltx23::launch_video_patchify_bf16(gemm_tmp_, v_ref_seq_, cfg_.v_in_ch, hw_lat, stream);
  cudaStreamSynchronize(stream);
  has_ref_latent_ = true;
  has_speech_ref_kv_ = false;
  has_carry_latent_ = false;
  has_carry_anchor_ = false;
  carry_valid_lat_ = 0;
  cached_idle_valid_ = false;
  live_prev_tail_.clear();
  has_emitted_live_chunk_ = false;
  ema_chunk_ms_ = 0.0;
  high_runway_streak_ = 0;
  low_step_streak_ = 0;
  active_steps_ = rcfg_.num_steps;
  if (prompt_kv_valid_ && rcfg_.ref_kv_sink) {
    if (!precompute_ref_kv(stream)) {
      if (err_out) *err_out = "LTX-2.3 precompute_ref_kv failed";
      return false;
    }
  }
  return true;
#endif
}

bool Ltx23ModelSlot::set_end_reference_rgb24(const std::uint8_t* rgb_hwc, int w, int h,
                                             const CudaContext& cuda, std::string* err_out,
                                             int crf_override) {
#if !GLITTER_HAS_CUDA
  (void)rgb_hwc; (void)w; (void)h; (void)cuda; (void)crf_override;
  if (err_out) *err_out = "LTX-2.3 requires CUDA";
  return false;
#else
  if (!rgb_hwc || w < 2 || h < 2) {
    if (err_out) *err_out = "end reference RGB24 dimensions must be at least 2x2";
    return false;
  }
  if (!vae_enc_trt_.valid() || !v_end_ref_seq_) {
    if (err_out) *err_out = "LTX-2.3 Video VAE Encoder TRT plan or end-ref buffer not ready";
    return false;
  }
  const int dst_w = rcfg_.width;
  const int dst_h = rcfg_.height;
  const int eff_crf = (crf_override >= 0) ? crf_override : rcfg_.ref_crf;
  std::vector<std::uint8_t> crf_buf;
  const std::uint8_t* src_rgb = rgb_hwc;
  if (eff_crf > 0 || w != dst_w || h != dst_h) {
    if (preprocess_rgb24_crf(rgb_hwc, w, h, eff_crf, crf_buf, dst_w, dst_h)) {
      src_rgb = crf_buf.data();
    } else {
      resize_center_crop_rgb24(rgb_hwc, w, h, dst_w, dst_h, crf_buf);
      src_rgb = crf_buf.data();
    }
  }
  cudaStream_t stream = cuda.stream();
  const int hw = dst_w * dst_h;
  const int hw_lat = (dst_h / 32) * (dst_w / 32);
  cudaMemcpyAsync(rgb_u8_dev_, src_rgb, static_cast<std::size_t>(hw) * 3, cudaMemcpyHostToDevice,
                  stream);
  kernels::ltx23::launch_rgb_u8_thwc_to_f32_cthw(rgb_u8_dev_, trt_venc_in_, 1, hw, stream);
  {
    std::vector<std::int64_t> cur_dims;
    if (vae_enc_trt_.get_tensor_shape("rgb", cur_dims) && cur_dims.size() >= 5 &&
        (cur_dims[2] != 1 || cur_dims[3] != dst_h || cur_dims[4] != dst_w)) {
      if (!vae_enc_trt_.set_input_shape("rgb", {1, 3, 1, dst_h, dst_w}, err_out)) return false;
    }
  }
  if (!vae_enc_trt_.set_tensor("rgb", trt_venc_in_, err_out) ||
      !vae_enc_trt_.set_tensor("latents", trt_venc_out_, err_out) ||
      !vae_enc_trt_.enqueue(stream, err_out))
    return false;
  kernels::ltx23::launch_f32_to_bf16(trt_venc_out_, gemm_tmp_, cfg_.v_in_ch * hw_lat, stream);
  kernels::ltx23::launch_video_patchify_bf16(gemm_tmp_, v_end_ref_seq_, cfg_.v_in_ch, hw_lat,
                                             stream);
  cudaStreamSynchronize(stream);
  has_end_ref_latent_ = true;
  return true;
#endif
}

bool Ltx23ModelSlot::sync_motion_prefix_rgb24(const std::uint8_t* rgb_thwc, int num_frames, int w,
                                              int h, const CudaContext& cuda,
                                              std::string* err_out) {
#if !GLITTER_HAS_CUDA
  (void)rgb_thwc;
  (void)num_frames;
  (void)w;
  (void)h;
  (void)cuda;
  if (err_out) *err_out = "LTX-2.3 requires CUDA";
  return false;
#else
  if (!rgb_thwc || num_frames < 1 || w < 2 || h < 2) {
    if (err_out) *err_out = "invalid sync_motion_prefix RGB24 input";
    return false;
  }
  if (!vae_enc_trt_.valid()) {
    if (err_out) *err_out = "LTX-2.3 Video VAE Encoder TRT plan not loaded";
    return false;
  }

  const int dst_w = rcfg_.width;
  const int dst_h = rcfg_.height;
  const int hw = dst_w * dst_h;
  const int hw_lat = (dst_h / 32) * (dst_w / 32);
  const std::size_t in_fb = static_cast<std::size_t>(w) * h * 3;
  const std::size_t dst_fb = static_cast<std::size_t>(dst_w) * dst_h * 3;

  // Determine how many frames TRT VideoEncoder supports (dynamic T=1..17 vs static T=1).
  // Note: once set_input_shape() has been called on a TRT context, get_tensor_shape() returns
  // the last bound positive shape (e.g. T=1 or T=9) rather than -1, so probe set_input_shape directly.
  int encode_f = 1;
  if (num_frames >= 17 && rcfg_.carry_lat >= 3) encode_f = 17;
  else if (num_frames >= 9 && rcfg_.carry_lat >= 2) encode_f = 9;
  std::string probe_err;
  if (!vae_enc_trt_.set_input_shape("rgb", {1, 3, encode_f, dst_h, dst_w}, &probe_err)) {
    encode_f = 1;
    std::vector<std::int64_t> cur_dims;
    if (vae_enc_trt_.get_tensor_shape("rgb", cur_dims) && cur_dims.size() >= 5 &&
        (cur_dims[2] != 1 || cur_dims[3] != dst_h || cur_dims[4] != dst_w)) {
      if (!vae_enc_trt_.set_input_shape("rgb", {1, 3, 1, dst_h, dst_w}, err_out)) return false;
    }
  }

  // Take trailing `encode_f` frames and resize if needed
  std::vector<std::uint8_t> packed;
  const std::uint8_t* src_ptr = rgb_thwc + static_cast<std::size_t>(num_frames - encode_f) * in_fb;
  if (w != dst_w || h != dst_h) {
    packed.resize(static_cast<std::size_t>(encode_f) * dst_fb);
    std::vector<std::uint8_t> tmp;
    for (int f = 0; f < encode_f; ++f) {
      resize_center_crop_rgb24(src_ptr + static_cast<std::size_t>(f) * in_fb, w, h, dst_w, dst_h,
                               tmp);
      std::memcpy(packed.data() + static_cast<std::size_t>(f) * dst_fb, tmp.data(), dst_fb);
    }
    src_ptr = packed.data();
  }

  cudaStream_t stream = cuda.stream();
  cudaMemcpyAsync(rgb_u8_dev_, src_ptr, static_cast<std::size_t>(encode_f) * dst_fb,
                  cudaMemcpyHostToDevice, stream);
  kernels::ltx23::launch_rgb_u8_thwc_to_f32_cthw(rgb_u8_dev_, trt_venc_in_, encode_f, hw, stream);

  const int final_t_lat = 1 + (encode_f - 1) / 8;
  if (!vae_enc_trt_.set_tensor("rgb", trt_venc_in_, err_out) ||
      !vae_enc_trt_.set_tensor("latents", trt_venc_out_, err_out) ||
      !vae_enc_trt_.enqueue(stream, err_out)) {
    return false;
  }

  const int n_tok = final_t_lat * hw_lat;
  kernels::ltx23::launch_f32_to_bf16(trt_venc_out_, gemm_tmp_, cfg_.v_in_ch * n_tok, stream);
  kernels::ltx23::launch_video_patchify_bf16(gemm_tmp_, v_carry_seq_, cfg_.v_in_ch, n_tok, stream);
  if (!has_carry_anchor_ && final_t_lat >= 2) {
    // Capture temporal anchor stats from the causal t_lat>=1 slice of the synced idle prefix.
    const auto* t1_ptr =
        static_cast<const std::byte*>(v_carry_seq_) + static_cast<std::size_t>(hw_lat) * cfg_.v_in_ch * 2;
    kernels::ltx23::launch_compute_latent_channel_stats_bf16(
        t1_ptr, v_anchor_mu_, v_anchor_std_, (final_t_lat - 1) * hw_lat, cfg_.v_in_ch, stream);
    has_carry_anchor_ = true;
  } else if (has_carry_anchor_ && rcfg_.carry_anchor_alpha > 0.0f && final_t_lat >= 2) {
    auto* t1_ptr =
        static_cast<std::byte*>(v_carry_seq_) + static_cast<std::size_t>(hw_lat) * cfg_.v_in_ch * 2;
    const float std_alpha = 0.25f * rcfg_.carry_anchor_alpha;
    kernels::ltx23::launch_anchor_carry_latent_bf16(
        t1_ptr, v_anchor_mu_, v_anchor_std_, final_t_lat - 1, hw_lat, cfg_.v_in_ch,
        rcfg_.carry_anchor_alpha, std_alpha, 0.95f, 1.05f, 0.10f, stream);
    ++drift_anchor_applies_;
  }
  cudaStreamSynchronize(stream);

  has_carry_latent_ = true;
  carry_valid_lat_ = std::min(final_t_lat, std::max(1, rcfg_.carry_lat));
  // Seed zero-lag seam residual reference with the exact last displayed frame!
  if (encode_f >= 1) {
    live_prev_tail_.resize(dst_fb);
    std::memcpy(live_prev_tail_.data(),
                src_ptr + static_cast<std::size_t>(encode_f - 1) * dst_fb, dst_fb);
    has_emitted_live_chunk_ = true;
  }
  return true;
#endif
}

#if GLITTER_HAS_CUDA
bool Ltx23ModelSlot::set_guide_rope_frame(int slot, int frame_idx, cudaStream_t stream) {
  if (!rcfg_.ref_guide_neg1 || !v_rope3d_cs_ || !v_cross_rope1d_cs_) return true;
  if (cur_guide_frame_[slot] == frame_idx) return true;
  const int h_lat = rcfg_.height / 32;
  const int w_lat = rcfg_.width / 32;
  const int hw_lat = h_lat * w_lat;
  const float t_sec = (frame_idx < 0)
                          ? (-0.5f / cfg_.fps)
                          : ((static_cast<float>(frame_idx) + 0.5f) / cfg_.fps);
  std::vector<float> guide_3d;
  build_video_frame_split_rope_cs(t_sec, h_lat, w_lat, cfg_.v_dim, cfg_.rope_theta, cfg_.v_max_pos,
                                  guide_3d);
  std::vector<float> guide_mids(static_cast<std::size_t>(hw_lat), t_sec);
  std::vector<float> guide_1d;
  build_1d_split_rope_cs(guide_mids, cfg_.a_dim, cfg_.rope_theta, cfg_.cross_max_pos, guide_1d);
  cudaMemcpyAsync(v_rope3d_cs_ + slot * guide_3d.size(), guide_3d.data(), guide_3d.size() * sizeof(float),
                  cudaMemcpyHostToDevice, stream);
  cudaMemcpyAsync(v_cross_rope1d_cs_ + slot * guide_1d.size(), guide_1d.data(), guide_1d.size() * sizeof(float),
                  cudaMemcpyHostToDevice, stream);
  cudaStreamSynchronize(stream);
  cur_guide_frame_[slot] = frame_idx;
  return true;
}

bool Ltx23ModelSlot::prepare_chunk_gpu(
    const float* pcm_left, const float* pcm_right, std::size_t pcm_samples,
    std::uint32_t sample_rate, bool reset_carry_to_ref, std::uint64_t seed,
    const float* pcm_lookback_left, const float* pcm_lookback_right, std::size_t lookback_samples,
    bool use_ref, int steps_to_use, double& audio_mel_ms_out, double& audio_vae_ms_out,
    double& audio_prepass_ms_out, cudaStream_t stream, std::string* err_out,
    int bookend_end_frame, int home_frame) {
  if (!prompt_kv_valid_ || (use_ref && !has_ref_latent_)) {
    if (err_out) *err_out = "LTX-2.3 requires an active prompt and reference portrait";
    return false;
  }
  if (!vae_dec_trt_.valid() || !audio_enc_trt_.valid()) {
    if (err_out) *err_out = "LTX-2.3 TRT VAE plans not loaded";
    return false;
  }

  const int h_lat = rcfg_.height / 32;
  const int w_lat = rcfg_.width / 32;
  const int hw_lat = h_lat * w_lat;
  const int f_pix = cur_s_a_;

  // 1. Native C++ Stereo Log-Mel Spectrogram @ 16 kHz (with optional causal audio lookback!)
  const auto tm0 = std::chrono::steady_clock::now();
  const int want_16k =
      static_cast<int>(std::llround(static_cast<double>(f_pix) / cfg_.fps * cfg_.audio_sr));
  std::vector<float> l16;
  if (pcm_left && pcm_samples > 0) {
    l16 = (sample_rate == static_cast<std::uint32_t>(cfg_.audio_sr))
              ? std::vector<float>(pcm_left, pcm_left + pcm_samples)
              : resample_sinc(pcm_left, pcm_samples, sample_rate,
                              static_cast<std::uint32_t>(cfg_.audio_sr));
  }
  std::vector<float> r16;
  if (pcm_right && pcm_samples > 0) {
    r16 = (sample_rate == static_cast<std::uint32_t>(cfg_.audio_sr))
              ? std::vector<float>(pcm_right, pcm_right + pcm_samples)
              : resample_sinc(pcm_right, pcm_samples, sample_rate,
                              static_cast<std::uint32_t>(cfg_.audio_sr));
  } else {
    r16 = l16;
  }
  l16.resize(static_cast<std::size_t>(want_16k), 0.0f);
  r16.resize(static_cast<std::size_t>(want_16k), 0.0f);

  // Prepend causal lookback PCM so AudioEncoder's causal convolutions stay continuous across chunks
  int lb_lat = 0;
  int lb_mel = 0;
  if (pcm_lookback_left && lookback_samples > 0 && rcfg_.audio_lookback_lat > 0) {
    const int max_lb_lat = std::max(0, (512 - cur_t_mel_) / cfg_.audio_ds);
    std::vector<float> lb_l =
        (sample_rate == static_cast<std::uint32_t>(cfg_.audio_sr))
            ? std::vector<float>(pcm_lookback_left, pcm_lookback_left + lookback_samples)
            : resample_sinc(pcm_lookback_left, lookback_samples, sample_rate,
                            static_cast<std::uint32_t>(cfg_.audio_sr));
    std::vector<float> lb_r =
        pcm_lookback_right
            ? ((sample_rate == static_cast<std::uint32_t>(cfg_.audio_sr))
                   ? std::vector<float>(pcm_lookback_right, pcm_lookback_right + lookback_samples)
                   : resample_sinc(pcm_lookback_right, lookback_samples, sample_rate,
                                   static_cast<std::uint32_t>(cfg_.audio_sr)))
            : lb_l;
    const int samples_per_lat = cfg_.audio_ds * cfg_.audio_hop;
    const int avail_lat = static_cast<int>(lb_l.size()) / samples_per_lat;
    lb_lat = std::min({rcfg_.audio_lookback_lat, max_lb_lat, avail_lat});
    if (lb_lat > 0) {
      const std::size_t lb_samp =
          static_cast<std::size_t>(lb_lat) * static_cast<std::size_t>(samples_per_lat);
      lb_mel = lb_lat * cfg_.audio_ds;
      std::vector<float> full_l(lb_samp + l16.size());
      std::vector<float> full_r(lb_samp + r16.size());
      std::memcpy(full_l.data(), lb_l.data() + (lb_l.size() - lb_samp), lb_samp * sizeof(float));
      std::memcpy(full_l.data() + lb_samp, l16.data(), l16.size() * sizeof(float));
      std::memcpy(full_r.data(), lb_r.data() + (lb_r.size() - lb_samp), lb_samp * sizeof(float));
      std::memcpy(full_r.data() + lb_samp, r16.data(), r16.size() * sizeof(float));
      l16.swap(full_l);
      r16.swap(full_r);
    }
  }

  const bool mono_input = (!pcm_right || pcm_right == pcm_left) &&
                          (!pcm_lookback_right || pcm_lookback_right == pcm_lookback_left);
  std::vector<float> mel_l, mel_r;
  int t_mel_l = 0, t_mel_r = 0;
  maybe_yield_rt();
  compute_mel_spectrogram(l16.data(), l16.size(), audio_hann_win_.data(), audio_mel_fb_.data(),
                          cfg_.audio_n_fft, cfg_.audio_hop, cfg_.audio_n_mels, mel_l, t_mel_l);
  if (mono_input) {
    mel_r = mel_l;
    t_mel_r = t_mel_l;
  } else {
    compute_mel_spectrogram(r16.data(), r16.size(), audio_hann_win_.data(), audio_mel_fb_.data(),
                            cfg_.audio_n_fft, cfg_.audio_hop, cfg_.audio_n_mels, mel_r, t_mel_r);
  }

  const int t_mel = lb_mel + cur_t_mel_;
  const std::size_t ch_elems = static_cast<std::size_t>(t_mel) * cfg_.audio_n_mels;
  std::vector<float> stereo_mel(2 * ch_elems, std::log(1e-5f));
  const std::size_t copy_l = std::min(mel_l.size(), ch_elems);
  const std::size_t copy_r = std::min(mel_r.size(), ch_elems);
  std::memcpy(stereo_mel.data(), mel_l.data(), copy_l * sizeof(float));
  std::memcpy(stereo_mel.data() + ch_elems, mel_r.data(), copy_r * sizeof(float));
  audio_mel_ms_out =
      std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - tm0).count();
  maybe_yield_rt();

  // 2. TRT Audio VAE Encode -> [1, 8, T_a_tot, 16] F32 -> Slice trailing [S_a, 128] BF16
  const auto ta0 = std::chrono::steady_clock::now();
  // The audio plan is bounded by 512 mel frames and 128 encoded steps.
  // Feed a causal prefix on continuations, retaining each output exactly once.
  // No video attention window is split here.
  constexpr int kAudioWindow = 121;
  const int total = lb_lat + cur_s_a_;
  if (cfg_.audio_ds != 4 || cfg_.a_in_ch != 128 || t_mel != total * cfg_.audio_ds) {
    if (err_out) *err_out = "Unexpected LTX audio dimensions";
    return false;
  }
  for (int written = 0; written < cur_s_a_;) {
    const int length = total <= 128 ? total : kAudioWindow;
    const int at = written + lb_lat;
    const int start = std::clamp(at - 16, 0, total - length);
    const int offset = at - start;
    const int count = length - offset;
    const int mel_count = length * cfg_.audio_ds;
    const std::size_t stride = static_cast<std::size_t>(cfg_.audio_ds) * cfg_.audio_n_mels;
    if (!audio_enc_trt_.set_input_shape("mel", {1, 2, mel_count, cfg_.audio_n_mels}, err_out) ||
        !audio_enc_trt_.set_tensor("mel", trt_aenc_in_, err_out) ||
        !audio_enc_trt_.set_tensor("audio_latents", trt_aenc_out_, err_out))
      return false;
    for (int ch = 0; ch < 2; ++ch) {
      if (cudaMemcpyAsync(trt_aenc_in_ + ch * length * stride,
                          stereo_mel.data() + ch * ch_elems + start * stride,
                          length * stride * sizeof(float), cudaMemcpyHostToDevice, stream) != cudaSuccess)
        return false;
    }
    if (!audio_enc_trt_.enqueue(stream, err_out)) return false;
    std::vector<std::int64_t> shape;
    (void)audio_enc_trt_.get_tensor_shape("audio_latents", shape);
    if (shape.size() < 3 || shape[2] != length) {
      if (err_out) *err_out = "Unexpected LTX audio encoder output length";
      return false;
    }
    auto* dst = static_cast<std::byte*>(a_lat_seq_) + written * cfg_.a_in_ch * 2;
    kernels::ltx23::launch_audio_patchify_slice_bf16(trt_aenc_out_, dst, 8, length, offset, count, 16, stream);
    if (cudaStreamSynchronize(stream) != cudaSuccess) return false;
    written += count;
  }
  audio_vae_ms_out =
      std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - ta0).count();
  maybe_yield_rt();

  // 3. Determine clean conditioning prefix:
  //    - Normal Chunk 0: bank 0 = 1f ref (or 0f T2V)
  //    - Steady carry:   bank 1 = [ImageGuide(-1)] + carry_lat
  //    - FLF2V bookend:  bank 0/1 = [ImageGuide(end_frame)] + start ref (or carry_lat)
  const bool want_end_bookend =
      (bookend_end_frame >= 0 && rcfg_.ref_guide_neg1 &&
       ((use_ref && has_ref_latent_) || has_end_ref_latent_));
  const bool is_steady_carry = (!reset_carry_to_ref && has_carry_latent_ && carry_valid_lat_ > 0);
  const int active_carry_lat =
      is_steady_carry ? std::min(carry_valid_lat_, rcfg_.carry_lat) : (use_ref ? 1 : 0);
  // Two stills: the one to go through, and the portrait to come home to.
  const bool goes_through = want_end_bookend && home_frame >= 0 && has_end_ref_latent_ && has_ref_latent_ && rcfg_.guides > 1;
  const int want_guides =
      goes_through ? 2 : want_end_bookend || (rcfg_.ref_guide_neg1 && is_steady_carry && use_ref && has_ref_latent_);
  for (int g = 0; g < want_guides; ++g) {
    (void)set_guide_rope_frame(rcfg_.guides - want_guides + g, g ? home_frame : want_end_bookend ? bookend_end_frame : -1, stream);
  }
  const int want_s_v = base_s_v_ + want_guides * hw_lat;
  const int want_n_clean = (active_carry_lat + want_guides) * hw_lat;
  const int next_bank = (rcfg_.carry_lat >= 2 && want_n_clean >= rcfg_.carry_lat * hw_lat) ? 1 : 0;
  const bool want_has_ref_kv =
      (next_bank == 1) && rcfg_.ref_kv_sink && use_ref && has_ref_kv_ && (want_n_clean > 0);
  if (bank_n_clean_[next_bank] != want_n_clean || bank_s_v_[next_bank] != want_s_v ||
      bank_guides_[next_bank] != want_guides ||
      bank_has_ref_kv_[next_bank] != want_has_ref_kv) {
    graphs_warmed_[next_bank] = false;
    for (int s = 0; s <= kMaxSteps; ++s) {
      for (int sl = 0; sl < kDitSlices; ++sl) dit_slice_graphs_[next_bank][s][sl].reset();
    }
    bank_n_clean_[next_bank] = want_n_clean;
    bank_s_v_[next_bank] = want_s_v;
    bank_guides_[next_bank] = want_guides;
    bank_has_ref_kv_[next_bank] = want_has_ref_kv;
  }
  cur_guides_ = want_guides;
  cur_s_v_ = want_s_v;
  cur_n_clean_ = want_n_clean;
  maybe_yield_rt();

  // 4. Audio Prepass ONCE per chunk (only when v2a_steps == 0)
  audio_prepass_ms_out = 0.0;
  const int eff_v2a_steps = (rcfg_.audio_mode == 1) ? steps_to_use : rcfg_.v2a_steps;
  if (eff_v2a_steps <= 0) {
    const auto tp0 = std::chrono::steady_clock::now();
    if (audio_prepass_graph_.captured()) {
      if (!audio_prepass_graph_.launch(stream)) {
        if (err_out) *err_out = "LTX-2.3 audio prepass graph launch failed";
        return false;
      }
    } else if (!graphs_warmed_[next_bank]) {
      if (!run_audio_prepass_body(stream)) {
        if (err_out) *err_out = "LTX-2.3 audio prepass warmup failed";
        return false;
      }
    } else {
      if (audio_prepass_graph_.begin_capture(stream)) {
        const bool ok = run_audio_prepass_body(stream);
        if (ok && audio_prepass_graph_.end_capture(stream)) {
          (void)audio_prepass_graph_.launch(stream);
        } else if (!ok) {
          if (err_out) *err_out = "LTX-2.3 audio prepass failed during graph capture";
          return false;
        } else if (!run_audio_prepass_body(stream)) {
          return false;
        }
      } else if (!run_audio_prepass_body(stream)) {
        return false;
      }
    }
    cudaStreamSynchronize(stream);
    audio_prepass_ms_out =
        std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - tp0).count();

    // When ref_kv_cap_step < 0 (precompute-only mode), upgrade v_ref K/V once on the first
    // speaking chunk using real speaking A2V K/V.
    if (rcfg_.ref_kv_sink && rcfg_.ref_kv_from_chunk0 && (rcfg_.ref_kv_cap_step < 0) &&
        has_ref_latent_ && !has_speech_ref_kv_ && !live_cur_is_idle_gen_) {
      if (precompute_ref_kv(stream, /*use_existing_a2v=*/true)) {
        has_speech_ref_kv_ = true;
      }
    }
  }

  // 5. Initialize Gaussian noise & pin clean conditioning prefix ([optional ImageGuide] + ref/carry)
  kernels::ltx23::launch_gaussian_noise_bf16(v_lat_seq_, seed, cur_s_v_ * cfg_.v_in_ch, stream);
  if (want_n_clean > 0) {
    if (cur_guides_ > 0) {
      // The guides, then the start ref frame (Chunk 0 / FLF2V) or the carried latents.
      auto* carry_dst = reinterpret_cast<std::byte*>(v_lat_seq_);
      for (int g = 0; g < cur_guides_; ++g) {
        const void* guide_src = g == 0 && want_end_bookend && has_end_ref_latent_ ? v_end_ref_seq_ : v_ref_seq_;
        kernels::ltx23::launch_copy_clean_prefix_bf16(guide_src, carry_dst, hw_lat, cfg_.v_in_ch, stream);
        carry_dst += static_cast<std::size_t>(hw_lat) * cfg_.v_in_ch * 2;
      }
      const void* slot1_src = (active_carry_lat == 1 && (reset_carry_to_ref || !has_carry_latent_))
                                  ? v_ref_seq_
                                  : v_carry_seq_;
      kernels::ltx23::launch_copy_clean_prefix_bf16(slot1_src, carry_dst,
                                                    active_carry_lat * hw_lat, cfg_.v_in_ch,
                                                    stream);
    } else if (active_carry_lat == 1 && (reset_carry_to_ref || !has_carry_latent_)) {
      kernels::ltx23::launch_copy_clean_prefix_bf16(v_ref_seq_, v_lat_seq_, hw_lat, cfg_.v_in_ch,
                                                    stream);
    } else {
      kernels::ltx23::launch_copy_clean_prefix_bf16(v_carry_seq_, v_lat_seq_, want_n_clean,
                                                    cfg_.v_in_ch, stream);
    }
  }
  return true;
}

bool Ltx23ModelSlot::finish_chunk_vae_gpu(std::vector<std::uint8_t>& rgb_out, double& vae_dec_ms_out,
                                          cudaStream_t stream, std::string* err_out) {
  const int h_lat = rcfg_.height / 32;
  const int w_lat = rcfg_.width / 32;
  const int hw_lat = h_lat * w_lat;
  const int target_t = rcfg_.t_lat - (motion_guide_ ? motion_guide_->prefix : 0);
  const int f_pix = 1 + 8 * (target_t - 1);
  const int guide_off = motion_guide_ ? motion_guide_->prefix * hw_lat : cur_guides_ * hw_lat;
  const auto* dec_src = static_cast<const std::byte*>(v_lat_seq_) +
                        static_cast<std::size_t>(guide_off) * cfg_.v_in_ch * 2;

  const auto tv0 = std::chrono::steady_clock::now();
  // Decode overlapping views of one denoised tensor. The middle of each
  // overlap has context on both sides. No frame is fed back into diffusion.
  const std::size_t bytes = static_cast<std::size_t>(rcfg_.height) * rcfg_.width * 3;
  rgb_out.resize(f_pix * bytes);
  const int window = std::min(target_t, 16);
  const int frames = 1 + 8 * (window - 1);
  std::vector<std::uint8_t> tile;
  if (target_t > window) tile.resize(frames * bytes);
  int emitted = 0;
  for (int start = 0;; start = std::min(start + 8, target_t - window)) {
    if (start) maybe_yield_rt();  // each view takes long enough to hold up a call
    kernels::ltx23::launch_video_unpatchify_f32(dec_src + start * hw_lat * cfg_.v_in_ch * 2,
                                                trt_vdec_in_, cfg_.v_in_ch, window * hw_lat, stream);
    if (!vae_dec_trt_.set_input_shape("latents", {1, cfg_.v_in_ch, window, h_lat, w_lat}, err_out) ||
        !vae_dec_trt_.set_tensor("latents", trt_vdec_in_, err_out) ||
        !vae_dec_trt_.set_tensor("rgb", trt_vdec_out_, err_out) ||
        !vae_dec_trt_.enqueue(stream, err_out))
      return false;
    kernels::ltx23::launch_f32_cthw_to_rgb_u8(trt_vdec_out_, rgb_u8_dev_, frames,
                                              rcfg_.height * rcfg_.width, stream);
    auto* dst = start ? tile.data() : rgb_out.data();
    if (cudaMemcpyAsync(dst, rgb_u8_dev_, frames * bytes, cudaMemcpyDeviceToHost, stream) != cudaSuccess)
      return false;
    const int base = start * 8;
    if (start) {
      if (cudaStreamSynchronize(stream) != cudaSuccess) return false;
      constexpr int blend = 9;
      const int mid = (emitted - base - blend) / 2;
      auto* prior = rgb_out.data() + (base + mid) * bytes;
      blend_overlap_rgb24(prior, dst + mid * bytes, prior, blend, bytes);
      const int next = mid + blend;
      std::memcpy(rgb_out.data() + (base + next) * bytes, dst + next * bytes, (frames - next) * bytes);
    }
    emitted = base + frames;
    if (emitted == f_pix) break;
  }

  if (rcfg_.carry_lat == 1 && vae_enc_trt_.valid()) {
    kernels::ltx23::launch_extract_frame_f32_cthw(trt_vdec_out_, trt_venc_in_, frames, frames - 1,
                                                  rcfg_.height * rcfg_.width, stream);
    if (vae_enc_trt_.set_tensor("rgb", trt_venc_in_) &&
        vae_enc_trt_.set_tensor("latents", trt_venc_out_) && vae_enc_trt_.enqueue(stream)) {
      kernels::ltx23::launch_f32_to_bf16(trt_venc_out_, gemm_tmp_, cfg_.v_in_ch * hw_lat, stream);
      kernels::ltx23::launch_video_patchify_bf16(gemm_tmp_, v_carry_seq_, cfg_.v_in_ch, hw_lat,
                                                 stream);
      has_carry_latent_ = true;
      carry_valid_lat_ = 1;
    }
  }
  cudaStreamSynchronize(stream);
  vae_dec_ms_out =
      std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - tv0).count();
  return true;
}
#endif

bool Ltx23ModelSlot::maybe_yield_rt() const noexcept {
  return !(gpu_yield_ && gpu_yield_->fn && live_stage_ == LiveStage::Idle && pending_live_chunks_.empty()) ||
         gpu_yield_->fn(gpu_yield_->user);
}

#if GLITTER_HAS_CUDA
bool Ltx23ModelSlot::maybe_yield_rt(cudaStream_t queued) const noexcept {
  if (gpu_yield_ && gpu_yield_->fn) cudaStreamSynchronize(queued);
  return maybe_yield_rt();
}
#endif

#if GLITTER_HAS_CUDA
bool Ltx23ModelSlot::hold_negative_prompt(cudaStream_t stream, std::string* err_out) {
  const std::size_t v = static_cast<std::size_t>(active_ctx_len_) * cfg_.v_dim * 2;
  const std::size_t a = static_cast<std::size_t>(active_ctx_len_) * cfg_.a_dim * 2;
  const std::size_t vel = static_cast<std::size_t>(max_s_v_) * cfg_.v_in_ch * 2;
  if (!guided_slab_.at_least(align256(v) + align256(a) + align256(vel), MemKind::Device)) {
    if (err_out) *err_out = "Could not hold the negative prompt";
    return false;
  }
  auto* held = reinterpret_cast<std::byte*>(guided_slab_.data());
  cudaMemcpyAsync(held, v_ctx_dev_, v, cudaMemcpyDeviceToDevice, stream);
  cudaMemcpyAsync(held + align256(v), a_ctx_dev_, a, cudaMemcpyDeviceToDevice, stream);
  negative_ctx_len_ = active_ctx_len_;
  return cudaStreamSynchronize(stream) == cudaSuccess;
}

bool Ltx23ModelSlot::stay_away_from(const std::string& negative, std::string* err_out) {
  const std::string wanted = active_prompt_;
  return set_prompt(negative, *cuda_ref_, err_out) && hold_negative_prompt(cuda_ref_->stream(), err_out) &&
         (wanted.empty() || set_prompt(wanted, *cuda_ref_, err_out));  // none yet on the first film
}

bool Ltx23ModelSlot::run_guided_steps(int clean_bank, std::uint64_t seed, cudaStream_t stream,
                                      std::string* err_out) {
  const std::size_t v = static_cast<std::size_t>(active_ctx_len_) * cfg_.v_dim * 2;
  const std::size_t a = static_cast<std::size_t>(active_ctx_len_) * cfg_.a_dim * 2;
  auto* held = reinterpret_cast<std::byte*>(guided_slab_.data());
  void* const wanted_vel = held + align256(v) + align256(a);
  void* const contexts[2][2] = {{v_ctx_dev_, a_ctx_dev_}, {held, held + align256(v)}};
  int guided = 0;
  const auto sigmas = guided_sigmas(rcfg_.guided_steps, base_s_v_, rcfg_.finish_steps, guided);
  if (guided > 0 && negative_ctx_len_ != active_ctx_len_) {
    if (err_out) *err_out = "Guided steps need a negative prompt as long as the prompt";
    return false;
  }
  const auto denoise = [&](int s) {
    kernels::ltx23::launch_euler_ancestral_rf_step_bf16(
        v_lat_seq_, v_vel_seq_, sigmas[static_cast<std::size_t>(s)], sigmas[static_cast<std::size_t>(s) + 1],
        rcfg_.ancestral_eta, rcfg_.ancestral_s_noise,
        seed + 10000ULL + static_cast<std::uint64_t>(s) * 0x517cc1b727220a95ULL, cur_n_clean_, cur_s_v_,
        cfg_.v_in_ch, stream);
  };
  for (int s = 0; s < guided; ++s) {
    const float sigma = sigmas[static_cast<std::size_t>(s)];
    const bool away = rcfg_.negative_steps <= 0 || s < rcfg_.negative_steps;
    for (int side = 0; side < (away ? 2 : 1); ++side) {
      v_ctx_dev_ = contexts[side][0];
      a_ctx_dev_ = contexts[side][1];
      const bool ready = precompute_step_adaln(side, sigma, stream) && precompute_prompt_kv(stream, side);
      v_ctx_dev_ = contexts[0][0];
      a_ctx_dev_ = contexts[0][1];
      if (!ready) {
        if (err_out) *err_out = "Could not prepare a guided step";
        return false;
      }
      for (int sl = 0; sl < kDitSlices; ++sl) {
        if (!run_dit_slice_cached(clean_bank, side, side, sl, false, false, stream, err_out)) return false;
        if (!maybe_yield_rt(stream)) {
          if (err_out) *err_out = kGaveWay;
          return false;
        }
      }
      if (side == 0 && away) {
        cudaMemcpyAsync(wanted_vel, v_vel_seq_, static_cast<std::size_t>(cur_s_v_) * cfg_.v_in_ch * 2,
                        cudaMemcpyDeviceToDevice, stream);
      }
    }
    graphs_warmed_[clean_bank] = true;
    if (away) {
      kernels::ltx23::launch_guide_velocity_bf16(v_vel_seq_, wanted_vel, rcfg_.guidance,
                                                 cur_s_v_ * cfg_.v_in_ch, stream);
    }
    denoise(s);
  }
  if (rcfg_.finish_steps <= 0) return true;

  // Everything the weights were already used for is made anew, for the other model and then back.
  const auto swap_model = [&] {
    std::swap(static_cast<Ltx23DitWeights&>(*this), finisher_);
    return precompute_schedule_adaln(stream);
  };
  bool ok = swap_model() && run_audio_prepass_body(stream);
  for (int s = guided; ok && s + 1 < static_cast<int>(sigmas.size()); ++s) {
    ok = precompute_step_adaln(0, sigmas[static_cast<std::size_t>(s)], stream) && precompute_prompt_kv(stream, 0);
    for (int sl = 0; ok && sl < kDitSlices; ++sl) {
      ok = run_dit_slice_body(0, sl, false, false, stream);
      if (ok && !maybe_yield_rt(stream)) {
        if (err_out) *err_out = kGaveWay;
        ok = false;
      }
    }
    if (ok) denoise(s);
  }
  const bool back = swap_model();
  if ((!ok || !back) && err_out && err_out->empty()) *err_out = "Could not finish the film with the distilled model";
  return ok && back;
}
#endif

bool Ltx23ModelSlot::render_chunk(const float* pcm_left, const float* pcm_right,
                                  std::size_t pcm_samples, std::uint32_t sample_rate,
                                  bool reset_carry_to_ref, std::uint64_t seed,
                                  const CudaContext& cuda, std::vector<std::uint8_t>& rgb_out,
                                  Ltx23ChunkTimings* timings_out, std::string* err_out,
                                  const float* pcm_lookback_left, const float* pcm_lookback_right,
                                  std::size_t lookback_samples, bool use_ref, int steps_override,
                                  int bookend_end_frame, int carry_end_lat, int home_frame) {
#if !GLITTER_HAS_CUDA
  (void)pcm_left; (void)pcm_right; (void)pcm_samples; (void)sample_rate;
  (void)reset_carry_to_ref; (void)seed; (void)cuda; (void)rgb_out; (void)timings_out;
  (void)pcm_lookback_left; (void)pcm_lookback_right; (void)lookback_samples; (void)use_ref;
  (void)steps_override; (void)bookend_end_frame; (void)carry_end_lat; (void)home_frame;
  if (err_out) *err_out = "LTX-2.3 requires CUDA";
  return false;
#else
  const auto t_start = std::chrono::steady_clock::now();
  cudaStream_t stream = cuda.stream();
  const int h_lat = rcfg_.height / 32;
  const int w_lat = rcfg_.width / 32;
  const int hw_lat = h_lat * w_lat;

  const int steps_to_use =
      (steps_override == 4 && rcfg_.num_steps == 5)
          ? 4
          : ((steps_override == 3 && rcfg_.num_steps == 4) ? 3
             : (steps_override == 4 && rcfg_.num_steps > 5) ? 4 : rcfg_.num_steps);
  maybe_yield_rt();
  double audio_mel_ms = 0.0, audio_vae_ms = 0.0, audio_prepass_ms = 0.0;
  if (!prepare_chunk_gpu(pcm_left, pcm_right, pcm_samples, sample_rate, reset_carry_to_ref, seed,
                         pcm_lookback_left, pcm_lookback_right, lookback_samples, use_ref,
                         steps_to_use, audio_mel_ms, audio_vae_ms, audio_prepass_ms, stream,
                         err_out, bookend_end_frame, home_frame)) {
    return false;
  }
  maybe_yield_rt();

  const int clean_bank =
      (rcfg_.carry_lat >= 2 && cur_n_clean_ >= rcfg_.carry_lat * hw_lat) ? 1 : 0;
  const int active_carry_lat =
      (cur_n_clean_ / std::max(1, hw_lat)) - cur_guides_;

  std::array<int, kMaxSteps> sched_slots{};
  std::array<float, kMaxSteps + 1> step_sigmas{};
  if (rcfg_.num_steps > 5 && steps_to_use == 4) {
    // The short schedule is part of every longer one, so one film can use both.
    const auto few = default_sigmas(steps_to_use);
    for (int s = 0; s < steps_to_use; ++s) {
      const auto off = [&](float v) { return std::fabs(v - few[static_cast<std::size_t>(s)]); };
      const auto at = std::min_element(sigmas_.begin(), sigmas_.end(), [&](float a, float b) { return off(a) < off(b); });
      sched_slots[s] = static_cast<int>(at - sigmas_.begin());
      step_sigmas[s] = *at;
    }
    step_sigmas[steps_to_use] = 0.0f;
  } else if (rcfg_.num_steps == 5 && steps_to_use == 4) {
    // Reuse pre-warmed 5-step schedule slots [0, 2, 3, 4] (4-step sig909 ancestral Euler!)
    // with zero reconfigure and zero graph recapture (~450 ms faster Chunk 0 for I2V / fast start!).
    sched_slots[0] = 0;
    sched_slots[1] = 2;
    sched_slots[2] = 3;
    sched_slots[3] = 4;
    step_sigmas[0] = sigmas_[0];
    step_sigmas[1] = sigmas_[2];
    step_sigmas[2] = sigmas_[3];
    step_sigmas[3] = sigmas_[4];
    step_sigmas[4] = 0.0f;
  } else if (rcfg_.num_steps == 4 && steps_to_use == 3) {
    sched_slots[0] = 0;
    sched_slots[1] = 2;
    sched_slots[2] = 3;
    step_sigmas[0] = 1.0f;
    step_sigmas[1] = 0.725f;
    step_sigmas[2] = 0.421875f;
    step_sigmas[3] = 0.0f;
  } else {
    for (int s = 0; s < steps_to_use; ++s) {
      sched_slots[s] = s;
      step_sigmas[s] = sigmas_[static_cast<std::size_t>(s)];
    }
    step_sigmas[steps_to_use] = 0.0f;
  }

  // Run N Rectified-Flow DiT steps through the 6x8L sub-step CUDA Graph slices!
  const auto td0 = std::chrono::steady_clock::now();
  const bool guided = rcfg_.guided_steps > 0;
  if (guided && !run_guided_steps(clean_bank, seed, stream, err_out)) return false;
  for (int s = 0; s < steps_to_use && !guided; ++s) {
    const int sched_slot = sched_slots[s];
    const bool is_3_step0 = (rcfg_.num_steps == 4 && steps_to_use == 3 && s == 0);
    const int graph_slot = is_3_step0 ? kMaxSteps : sched_slot;
    for (int sl = 0; sl < kDitSlices; ++sl) {
      if (!run_dit_slice_cached(clean_bank, graph_slot, sched_slot, sl, is_3_step0, is_3_step0,
                                stream, err_out)) {
        return false;
      }
      // Yield GPU between every 8-layer slice (~33 ms) so offline forge/video renders never stall
      // Hard-RT Drama 3 / FlashHead / Parakeet when a live call or speech turn arrives.
      if (!maybe_yield_rt(stream)) {
        if (err_out) *err_out = kGaveWay;
        return false;
      }
    }
    const float eff_eta = (steps_to_use >= 4) ? rcfg_.ancestral_eta : 0.0f;
    if (eff_eta > 0.0f) {
      const std::uint64_t step_noise_seed =
          seed + 10000ULL + static_cast<std::uint64_t>(s) * 0x517cc1b727220a95ULL;
      kernels::ltx23::launch_euler_ancestral_rf_step_bf16(
          v_lat_seq_, v_vel_seq_, step_sigmas[s], step_sigmas[s + 1], eff_eta,
          rcfg_.ancestral_s_noise, step_noise_seed, cur_n_clean_, cur_s_v_, cfg_.v_in_ch, stream);
    } else {
      kernels::ltx23::launch_euler_rf_step_bf16(v_lat_seq_, v_vel_seq_, step_sigmas[s],
                                                step_sigmas[s + 1], cur_n_clean_, cur_s_v_,
                                                cfg_.v_in_ch, stream);
    }
  }
  if (!graphs_warmed_[clean_bank]) graphs_warmed_[clean_bank] = true;

  // Apply gentle per-frame latent exposure/color anchor on newly denoised latents BEFORE VAE decode & carry copy
  if (rcfg_.carry_lat > 0 && rcfg_.carry_lat < rcfg_.t_lat) {
    const int guide_off = cur_guides_ * hw_lat;
    const int eff_carry_end =
        (carry_end_lat >= rcfg_.carry_lat && carry_end_lat <= rcfg_.t_lat)
            ? carry_end_lat
            : rcfg_.t_lat;
    const int src_tok = guide_off + (eff_carry_end - rcfg_.carry_lat) * hw_lat;
    const auto* src_ptr = static_cast<const std::byte*>(v_lat_seq_) +
                          static_cast<std::size_t>(src_tok) * cfg_.v_in_ch * 2;
    if (!has_carry_anchor_ || reset_carry_to_ref || clean_bank == 0) {
      cudaMemcpyAsync(v_carry_seq_, src_ptr,
                      static_cast<std::size_t>(rcfg_.carry_lat) * hw_lat * cfg_.v_in_ch * 2,
                      cudaMemcpyDeviceToDevice, stream);
      kernels::ltx23::launch_compute_latent_channel_stats_bf16(
          v_carry_seq_, v_anchor_mu_, v_anchor_std_, rcfg_.carry_lat * hw_lat, cfg_.v_in_ch,
          stream);
      has_carry_anchor_ = true;
    } else {
      if (rcfg_.carry_anchor_alpha > 0.0f) {
        const float eff_alpha =
            (steps_to_use < rcfg_.num_steps)
                ? std::min(0.75f, rcfg_.carry_anchor_alpha * 1.25f)
                : rcfg_.carry_anchor_alpha;
        const float std_alpha = 0.50f * eff_alpha;
        const int new_lat = rcfg_.t_lat - rcfg_.carry_lat;
        auto* new_ptr = static_cast<std::byte*>(v_lat_seq_) +
                        static_cast<std::size_t>(guide_off + rcfg_.carry_lat * hw_lat) *
                            cfg_.v_in_ch * 2;
        kernels::ltx23::launch_anchor_carry_latent_bf16(
            new_ptr, v_anchor_mu_, v_anchor_std_, new_lat, hw_lat, cfg_.v_in_ch, eff_alpha,
            std_alpha, 0.88f, 1.25f, 0.80f, stream);
        ++drift_anchor_applies_;
      }
      cudaMemcpyAsync(v_carry_seq_, src_ptr,
                      static_cast<std::size_t>(rcfg_.carry_lat) * hw_lat * cfg_.v_in_ch * 2,
                      cudaMemcpyDeviceToDevice, stream);
    }
    has_carry_latent_ = true;
    carry_valid_lat_ = rcfg_.carry_lat;
  }

  cudaStreamSynchronize(stream);
  const double dit_ms =
      std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - td0).count();

  maybe_yield_rt();
  double vae_dec_ms = 0.0;
  if (!finish_chunk_vae_gpu(rgb_out, vae_dec_ms, stream, err_out)) return false;
  maybe_yield_rt();

  const double total_ms =
      std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t_start).count();
  const int new_frames = (rcfg_.t_lat - active_carry_lat) * 8;

  ++chunks_rendered_;
  sum_chunk_ms_ += total_ms;
  sum_dit_ms_ += dit_ms;
  sum_vae_ms_ += vae_dec_ms;
  sum_pre_ms_ += audio_prepass_ms;

  if (timings_out) {
    timings_out->audio_mel_ms = audio_mel_ms;
    timings_out->audio_vae_ms = audio_vae_ms;
    timings_out->audio_prepass_ms = audio_prepass_ms;
    timings_out->dit_ms = dit_ms;
    timings_out->dit_step_ms = dit_ms / static_cast<double>(std::max(1, steps_to_use));
    timings_out->vae_dec_ms = vae_dec_ms;
    timings_out->total_ms = total_ms;
    timings_out->new_frames = new_frames;
    timings_out->steps_used = steps_to_use;
  }
  return true;
#endif
}

bool Ltx23ModelSlot::warmup_bank1_graphs_only(bool use_ref, const CudaContext& cuda,
                                              std::string* err_out) {
#if !GLITTER_HAS_CUDA
  (void)use_ref;
  (void)cuda;
  (void)err_out;
  return true;
#else
  if (!cuda.ready() || rcfg_.carry_lat < 2 || !has_carry_latent_ || !prompt_kv_valid_) return true;
  const int hw_lat = (rcfg_.height / 32) * (rcfg_.width / 32);
  const bool want_guide = rcfg_.ref_guide_neg1 && use_ref && has_ref_latent_;
  const int want_s_v = base_s_v_ + (want_guide ? hw_lat : 0);
  const int want_n_clean = (std::min(carry_valid_lat_, rcfg_.carry_lat) + (want_guide ? 1 : 0)) * hw_lat;
  const bool want_ref_kv = rcfg_.ref_kv_sink && use_ref && has_ref_kv_ && (want_n_clean > 0);
  if (graphs_warmed_[1] && bank_n_clean_[1] == want_n_clean && bank_s_v_[1] == want_s_v &&
      bank_guides_[1] == want_guide && bank_has_ref_kv_[1] == want_ref_kv &&
      dit_slice_graphs_[1][0][0].captured()) {
    return true;
  }

  cudaStream_t stream = cuda.stream();
  const int f_pix = 1 + 8 * (rcfg_.t_lat - 1);
  const std::size_t n_pcm =
      static_cast<std::size_t>(std::llround(static_cast<double>(f_pix) / cfg_.fps * cfg_.audio_sr));
  std::vector<float> z_pcm(n_pcm, 0.0f);
  double m_ms = 0.0, av_ms = 0.0, pre_ms = 0.0;

  // Single-pass Bank-1 CUDA graph capture (`configure()` already pre-warmed all cuBLASLt shapes
  // and Chunk 0 already warmed all 48 layer kernels, so Pass 0 eager warmup is unnecessary!).
  // Cuts Bank-1 warmup time in half (~2.1s instead of ~4.5s) while keeping Chunk 1 100% graphed!
  // Never calls VAE decode or overwrites v_carry_seq_/v_anchor_mu_, and yields every 8L slice!
  mark_bank1_ready_for_lazy_capture(use_ref);
  {
    maybe_yield_rt();
    if (!prepare_chunk_gpu(z_pcm.data(), z_pcm.data(), z_pcm.size(), 16000,
                           /*reset_carry_to_ref=*/false, 9001ULL,
                           nullptr, nullptr, 0, use_ref, rcfg_.num_steps, m_ms, av_ms, pre_ms,
                           stream, err_out)) {
      return false;
    }
    maybe_yield_rt();
    for (int s = 0; s < rcfg_.num_steps; ++s) {
      for (int sl = 0; sl < kDitSlices; ++sl) {
        if (!run_dit_slice_cached(1, s, s, sl, false, false, stream, err_out)) return false;
        maybe_yield_rt(stream);
      }
      kernels::ltx23::launch_euler_rf_step_bf16(v_lat_seq_, v_vel_seq_,
                                                sigmas_[static_cast<std::size_t>(s)],
                                                sigmas_[static_cast<std::size_t>(s + 1)],
                                                cur_n_clean_, cur_s_v_, cfg_.v_in_ch, stream);
    }
    cudaStreamSynchronize(stream);
    if (!graphs_warmed_[1]) graphs_warmed_[1] = true;
  }

  // Capture adaptive 3-step Step-0 graph slot (`kMaxSteps`, only 1 step = 6 slices = ~320 ms!)
  if (rcfg_.adaptive_steps && rcfg_.num_steps == 4 && rcfg_.min_steps <= 3 &&
      !dit_slice_graphs_[1][kMaxSteps][0].captured()) {
    maybe_yield_rt();
    if (!prepare_chunk_gpu(z_pcm.data(), z_pcm.data(), z_pcm.size(), 16000,
                           /*reset_carry_to_ref=*/false, 9009ULL, nullptr, nullptr, 0, use_ref, 3,
                           m_ms, av_ms, pre_ms, stream, err_out)) {
      return false;
    }
    maybe_yield_rt();
    const bool force_cap = (rcfg_.kv_carry_from_step == 1 || rcfg_.kv_carry_from_step == 2);
    for (int sl = 0; sl < kDitSlices; ++sl) {
      if (!run_dit_slice_cached(1, kMaxSteps, 0, sl, force_cap, true, stream, err_out)) {
        return false;
      }
      maybe_yield_rt(stream);
    }
    cudaStreamSynchronize(stream);
  }
  return true;
#endif
}

void Ltx23ModelSlot::mark_bank1_ready_for_lazy_capture(bool use_ref) noexcept {
#if !GLITTER_HAS_CUDA
  (void)use_ref;
#else
  if (rcfg_.carry_lat < 2 || !has_carry_latent_ || !prompt_kv_valid_) return;
  const int hw_lat = (rcfg_.height / 32) * (rcfg_.width / 32);
  const bool want_guide = rcfg_.ref_guide_neg1 && use_ref && has_ref_latent_;
  const int want_s_v = base_s_v_ + (want_guide ? hw_lat : 0);
  const int want_n_clean =
      (std::min(carry_valid_lat_, rcfg_.carry_lat) + (want_guide ? 1 : 0)) * hw_lat;
  const bool want_ref_kv = rcfg_.ref_kv_sink && use_ref && has_ref_kv_ && (want_n_clean > 0);
  if (bank_n_clean_[1] != want_n_clean || bank_s_v_[1] != want_s_v ||
      bank_guides_[1] != want_guide || bank_has_ref_kv_[1] != want_ref_kv) {
    for (int s = 0; s <= kMaxSteps; ++s) {
      for (int sl = 0; sl < kDitSlices; ++sl) dit_slice_graphs_[1][s][sl].reset();
    }
    bank_n_clean_[1] = want_n_clean;
    bank_s_v_[1] = want_s_v;
    bank_guides_[1] = want_guide;
    bank_has_ref_kv_[1] = want_ref_kv;
  }
  graphs_warmed_[1] = true;
#endif
}

}  // namespace glitter
