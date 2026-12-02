// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 Enntity Labs
#include "glitter/audio_io.hpp"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <sstream>

namespace glitter {

std::vector<std::byte> encode_wav_mono_i16(const std::vector<float>& samples,
                                           std::uint32_t sample_rate) {
  const std::uint32_t data_bytes = static_cast<std::uint32_t>(samples.size() * 2);
  const std::uint32_t riff_size = 36 + data_bytes;
  const std::uint32_t fmt_sz = 16;
  const std::uint16_t pcm_fmt = 1, ch = 1, align = 2, bits = 16;
  const std::uint32_t byte_rate = sample_rate * 2;

  std::vector<std::byte> out(44 + data_bytes);
  auto put = [&](std::size_t off, const void* src, std::size_t n) {
    std::memcpy(out.data() + off, src, n);
  };
  put(0, "RIFF", 4);
  put(4, &riff_size, 4);
  put(8, "WAVEfmt ", 8);
  put(16, &fmt_sz, 4);
  put(20, &pcm_fmt, 2);
  put(22, &ch, 2);
  put(24, &sample_rate, 4);
  put(28, &byte_rate, 4);
  put(32, &align, 2);
  put(34, &bits, 2);
  put(36, "data", 4);
  put(40, &data_bytes, 4);

  auto* dst = reinterpret_cast<std::int16_t*>(out.data() + 44);
  for (std::size_t i = 0; i < samples.size(); ++i) {
    const float c = std::clamp(samples[i], -1.0f, 1.0f);
    dst[i] = static_cast<std::int16_t>(std::lround(c * 32767.0f));
  }
  return out;
}

bool write_wav_mono_i16(const std::string& path, const std::vector<float>& samples,
                        std::uint32_t sample_rate, std::string* err_out) {
  FILE* f = std::fopen(path.c_str(), "wb");
  if (!f) {
    if (err_out) *err_out = "failed to create WAV: " + path;
    return false;
  }
  const auto buf = encode_wav_mono_i16(samples, sample_rate);
  const std::size_t wr = std::fwrite(buf.data(), 1, buf.size(), f);
  std::fclose(f);
  if (wr != buf.size()) {
    if (err_out) *err_out = "short write on WAV: " + path;
    return false;
  }
  return true;
}

bool decode_wav_mono_f32(const std::byte* raw_b, std::size_t raw_len,
                         std::vector<float>& out_samples, std::uint32_t* out_sample_rate,
                         std::string* err_out) {
  const auto* raw = reinterpret_cast<const char*>(raw_b);
  if (!raw || raw_len < 44 || std::memcmp(raw, "RIFF", 4) != 0 ||
      std::memcmp(raw + 8, "WAVE", 4) != 0) {
    if (err_out) *err_out = "invalid WAV header";
    return false;
  }
  std::uint16_t fmt = 1, ch = 1, bits = 16;
  std::uint32_t sr = 16000;
  const char* data = nullptr;
  std::size_t data_len = 0;
  std::size_t pos = 12;
  while (pos + 8 <= raw_len) {
    std::uint32_t sz = 0;
    std::memcpy(&sz, raw + pos + 4, 4);
    const std::size_t end = std::min(pos + 8 + static_cast<std::size_t>(sz), raw_len);
    if (std::memcmp(raw + pos, "fmt ", 4) == 0 && sz >= 16) {
      std::memcpy(&fmt, raw + pos + 8, 2);
      std::memcpy(&ch, raw + pos + 10, 2);
      std::memcpy(&sr, raw + pos + 12, 4);
      std::memcpy(&bits, raw + pos + 22, 2);
    } else if (std::memcmp(raw + pos, "data", 4) == 0) {
      data = raw + pos + 8;
      data_len = end - (pos + 8);
      break;
    }
    pos = end + (sz & 1u);
  }
  if (!data) {
    if (err_out) *err_out = "WAV missing data chunk";
    return false;
  }
  ch = std::max<std::uint16_t>(1, ch);
  out_samples.clear();
  if (fmt == 1 && bits == 16) {
    const std::size_t nf = data_len / (ch * 2);
    out_samples.resize(nf);
    for (std::size_t i = 0; i < nf; ++i) {
      float sum = 0.0f;
      for (std::uint16_t c = 0; c < ch; ++c) {
        std::int16_t v = 0;
        std::memcpy(&v, data + (i * ch + c) * 2, 2);
        sum += static_cast<float>(v) / 32768.0f;
      }
      out_samples[i] = sum / static_cast<float>(ch);
    }
  } else if (fmt == 3 && bits == 32) {
    const std::size_t nf = data_len / (ch * 4);
    out_samples.resize(nf);
    for (std::size_t i = 0; i < nf; ++i) {
      float sum = 0.0f;
      for (std::uint16_t c = 0; c < ch; ++c) {
        float v = 0.0f;
        std::memcpy(&v, data + (i * ch + c) * 4, 4);
        sum += v;
      }
      out_samples[i] = sum / static_cast<float>(ch);
    }
  } else {
    if (err_out) *err_out = "unsupported WAV format";
    return false;
  }
  if (out_sample_rate) *out_sample_rate = sr;
  return true;
}

bool read_wav_mono_f32(const std::string& path, std::vector<float>& out_samples,
                       std::uint32_t* out_sample_rate, std::string* err_out) {
  std::ifstream ifs(path, std::ios::binary);
  if (!ifs) {
    if (err_out) *err_out = "failed to open WAV: " + path;
    return false;
  }
  std::ostringstream ss;
  ss << ifs.rdbuf();
  const std::string raw = ss.str();
  return decode_wav_mono_f32(reinterpret_cast<const std::byte*>(raw.data()), raw.size(),
                             out_samples, out_sample_rate, err_out);
}

std::vector<float> resample_linear(const float* in, std::size_t n, std::uint32_t src_sr,
                                   std::uint32_t dst_sr) {
  if (n == 0 || src_sr == dst_sr) return std::vector<float>(in, in + n);
  const double ratio = static_cast<double>(src_sr) / static_cast<double>(dst_sr);
  const std::size_t out_n =
      std::max<std::size_t>(1, static_cast<std::size_t>(std::llround(n / ratio)));
  std::vector<float> out(out_n);
  const std::size_t last = n - 1;
  for (std::size_t i = 0; i < out_n; ++i) {
    const double pos = static_cast<double>(i) * ratio;
    const std::size_t idx = std::min(static_cast<std::size_t>(pos), last);
    const std::size_t nxt = std::min(idx + 1, last);
    const float frac = static_cast<float>(pos - static_cast<double>(idx));
    out[i] = in[idx] * (1.0f - frac) + in[nxt] * frac;
  }
  return out;
}

}  // namespace glitter
