#pragma once

#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

namespace glitter {

/// Encode mono float32 PCM (`[-1, 1]`) into a 16-bit PCM WAV byte buffer.
[[nodiscard]] std::vector<std::byte> encode_wav_mono_i16(const std::vector<float>& samples,
                                                         std::uint32_t sample_rate);

/// Write mono float32 PCM (`[-1, 1]`) as a 16-bit PCM WAV file.
[[nodiscard]] bool write_wav_mono_i16(const std::string& path, const std::vector<float>& samples,
                                      std::uint32_t sample_rate, std::string* err_out = nullptr);

/// Decode 16-bit int or 32-bit float PCM WAV from raw bytes into mono float32 (`[-1, 1]`).
[[nodiscard]] bool decode_wav_mono_f32(const std::byte* raw, std::size_t raw_len,
                                       std::vector<float>& out_samples,
                                       std::uint32_t* out_sample_rate,
                                       std::string* err_out = nullptr);

/// Read 16-bit int or 32-bit float PCM WAV file into mono float32 (`[-1, 1]`).
[[nodiscard]] bool read_wav_mono_f32(const std::string& path, std::vector<float>& out_samples,
                                     std::uint32_t* out_sample_rate,
                                     std::string* err_out = nullptr);

/// Fast linear resampler (e.g., 44.1 kHz Fish DAC -> 16 kHz Wav2Vec2).
[[nodiscard]] std::vector<float> resample_linear(const float* in, std::size_t n,
                                                 std::uint32_t src_sr, std::uint32_t dst_sr);

/// Anti-aliased Kaiser-windowed sinc resampler (matches librosa.resample without high-freq aliasing).
[[nodiscard]] std::vector<float> resample_sinc(const float* in, std::size_t n,
                                               std::uint32_t src_sr, std::uint32_t dst_sr);

}  // namespace glitter
