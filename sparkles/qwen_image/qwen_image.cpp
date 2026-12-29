#include "qwen_image.hpp"
#include "kernels_qwen_image.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <random>

#if GLITTER_HAS_ZLIB
#include <zlib.h>
#endif

#if GLITTER_HAS_JPEG
#include <jpeglib.h>
#include <setjmp.h>
#endif

#if GLITTER_HAS_CUDA
#include <cuda_runtime.h>
#endif

namespace glitter {

namespace {

#if GLITTER_HAS_CUDA
constexpr float kLatentsMean[64] = {
    0.5126f,  0.7721f, -0.0631f,  1.3506f, -0.7855f, -2.1025f, -0.3458f,  1.3722f,
    1.8873f, -1.7177f, -0.6510f,  0.2732f,  0.7562f, -0.6163f, -1.0277f,  3.8363f,
    2.0210f,  0.0472f,  0.9320f,  2.0087f,  2.4954f, -0.1391f, -1.4249f,  1.8464f,
   -0.5236f,  1.2826f,  3.7046f, -1.3035f,  2.7286f, -1.4518f, -1.9036f, -1.9955f,
   -0.0342f, -1.0265f, -0.7636f,  3.0555f,  0.0746f, -3.0751f, -0.1076f,  1.7376f,
   -1.0914f, -1.9435f, -0.2784f, -1.3680f,  0.4809f, -0.4433f,  0.3764f,  0.5729f,
   -2.0595f,  1.0960f, -1.3260f, -2.0211f, -5.0179f,  0.5275f,  4.0162f,  1.8505f,
    0.3026f,  1.9373f,  1.4937f,  0.2632f,  0.5547f, -1.7121f, -0.1562f,  0.0304f,
};

constexpr float kLatentsStd[64] = {
    3.2001f, 3.2936f, 3.4321f, 3.0091f, 3.1061f, 4.0379f, 4.0705f, 3.7910f,
    3.0785f, 3.6500f, 3.9308f, 3.0904f, 2.8778f, 3.7675f, 3.7320f, 5.0756f,
    3.2864f, 4.0397f, 3.1317f, 4.0443f, 2.9249f, 3.9454f, 3.0988f, 4.2489f,
    3.4896f, 3.8513f, 3.9323f, 3.4719f, 3.7498f, 4.2830f, 3.5694f, 4.2467f,
    3.9037f, 3.2947f, 5.0770f, 3.5075f, 3.2700f, 3.4767f, 2.8063f, 5.1125f,
    3.5327f, 4.7833f, 3.1286f, 4.1819f, 3.8527f, 3.8312f, 3.5605f, 4.3875f,
    3.9624f, 4.0168f, 3.5643f, 4.0550f, 5.5614f, 4.2963f, 4.4080f, 3.4959f,
    3.8747f, 3.7608f, 3.5735f, 3.1490f, 3.7662f, 3.6746f, 3.4563f, 3.8161f,
};

inline std::uint16_t float_to_bf16(float f) noexcept {
  std::uint32_t u = 0;
  std::memcpy(&u, &f, 4);
  const std::uint32_t rounding_bias = 0x7FFFu + ((u >> 16) & 1u);
  return static_cast<std::uint16_t>((u + rounding_bias) >> 16);
}

inline float bf16_to_float(std::uint16_t h) noexcept {
  const std::uint32_t u = static_cast<std::uint32_t>(h) << 16;
  float f = 0.0f;
  std::memcpy(&f, &u, 4);
  return f;
}

inline float round_to_bf16_f32(float f) noexcept { return bf16_to_float(float_to_bf16(f)); }
#endif

inline std::uint32_t read_be32(const std::uint8_t* p) noexcept {
  return (static_cast<std::uint32_t>(p[0]) << 24) | (static_cast<std::uint32_t>(p[1]) << 16) |
         (static_cast<std::uint32_t>(p[2]) << 8) | static_cast<std::uint32_t>(p[3]);
}

inline void append_be32(std::vector<std::uint8_t>& out, std::uint32_t v) {
  out.push_back(static_cast<std::uint8_t>((v >> 24) & 0xFF));
  out.push_back(static_cast<std::uint8_t>((v >> 16) & 0xFF));
  out.push_back(static_cast<std::uint8_t>((v >> 8) & 0xFF));
  out.push_back(static_cast<std::uint8_t>(v & 0xFF));
}

inline std::uint8_t paeth_pred(int a, int b, int c) noexcept {
  const int p = a + b - c;
  const int pa = std::abs(p - a);
  const int pb = std::abs(p - b);
  const int pc = std::abs(p - c);
  if (pa <= pb && pa <= pc) return static_cast<std::uint8_t>(a);
  if (pb <= pc) return static_cast<std::uint8_t>(b);
  return static_cast<std::uint8_t>(c);
}

#if GLITTER_HAS_ZLIB
void write_png_chunk(std::vector<std::uint8_t>& out, const char type[4],
                     const std::uint8_t* data, std::size_t len) {
  append_be32(out, static_cast<std::uint32_t>(len));
  const std::size_t crc_start = out.size();
  out.insert(out.end(), type, type + 4);
  if (len > 0) out.insert(out.end(), data, data + len);
  const uLong crc =
      ::crc32(0L, out.data() + crc_start, static_cast<uInt>(out.size() - crc_start));
  append_be32(out, static_cast<std::uint32_t>(crc));
}
#endif

#if GLITTER_HAS_JPEG
struct JpegErrMgr {
  jpeg_error_mgr pub;
  jmp_buf jb;
};
void jpeg_err_exit(j_common_ptr cinfo) {
  auto* my = reinterpret_cast<JpegErrMgr*>(cinfo->err);
  longjmp(my->jb, 1);
}
#endif

}  // namespace

QwenImage21ModelSlot::QwenImage21ModelSlot(ModelId id, std::string name)
    : id_(id), name_(std::move(name)) {}

QwenImage21ModelSlot::~QwenImage21ModelSlot() {
  resident_enc_slab_.release();
  resident_dit_slab_.release();
}

std::vector<float> QwenImage21ModelSlot::turbo_sigmas(int steps) {
  // The eight official Turbo steps. A picture wanted sooner merges the first six, which only settle noise;
  // one there is time for takes the same way in smaller steps.
  constexpr float kTurbo[] = {1.0f, 0.978453f, 0.95418f, 0.926626f, 0.89508f, 0.845148f, 0.704534f, 0.414568f, 0.0f};
  const int n = std::clamp(steps, 3, 32);
  std::vector<float> out;
  if (n > 8) {
    for (int i = 0; i < n; ++i) out.push_back(std::lerp(kTurbo[8 * i / n], kTurbo[8 * i / n + 1], 8 * i % n / static_cast<float>(n)));
    out.push_back(0.0f);
    return out;
  }
  for (int i = 0; i <= n - 2; ++i) out.push_back(kTurbo[std::lround(6.0 * i / (n - 2))]);
  out.insert(out.end(), {kTurbo[7], kTurbo[8]});
  return out;
}

void QwenImage21ModelSlot::compute_edit_resize(int orig_w, int orig_h, int resolution, int& out_w,
                                               int& out_h) {
  if (orig_w <= 0 || orig_h <= 0) {
    out_w = out_h = std::max(32, (resolution > 0 ? resolution : 512) / 32 * 32);
    return;
  }
  if (resolution > 0) {
    const double ratio = static_cast<double>(orig_w) / static_cast<double>(orig_h);
    const double r = static_cast<double>(resolution);
    out_w = std::max(32, static_cast<int>(std::llround(std::sqrt(r * r * ratio) / 32.0)) * 32);
    out_h = std::max(32, static_cast<int>(std::llround(std::sqrt(r * r / ratio) / 32.0)) * 32);
  } else {
    out_w = std::max(32, static_cast<int>(std::llround(static_cast<double>(orig_w) / 32.0)) * 32);
    out_h = std::max(32, static_cast<int>(std::llround(static_cast<double>(orig_h) / 32.0)) * 32);
  }
}

void QwenImage21ModelSlot::resize_rgba_bilinear(const std::uint8_t* src, int sw, int sh, int dw,
                                                int dh, std::vector<std::uint8_t>& dst) {
  dst.resize(static_cast<std::size_t>(dw) * dh * 4);
  if (sw == dw && sh == dh) {
    std::memcpy(dst.data(), src, dst.size());
    return;
  }
  for (int y = 0; y < dh; ++y) {
    const float sy = ((static_cast<float>(y) + 0.5f) * static_cast<float>(sh) / dh) - 0.5f;
    const int y0 = std::clamp(static_cast<int>(std::floor(sy)), 0, sh - 1);
    const int y1 = std::min(y0 + 1, sh - 1);
    const float fy = std::clamp(sy - static_cast<float>(y0), 0.0f, 1.0f);
    for (int x = 0; x < dw; ++x) {
      const float sx = ((static_cast<float>(x) + 0.5f) * static_cast<float>(sw) / dw) - 0.5f;
      const int x0 = std::clamp(static_cast<int>(std::floor(sx)), 0, sw - 1);
      const int x1 = std::min(x0 + 1, sw - 1);
      const float fx = std::clamp(sx - static_cast<float>(x0), 0.0f, 1.0f);
      const std::uint8_t* p00 = src + (static_cast<std::size_t>(y0) * sw + x0) * 4;
      const std::uint8_t* p01 = src + (static_cast<std::size_t>(y0) * sw + x1) * 4;
      const std::uint8_t* p10 = src + (static_cast<std::size_t>(y1) * sw + x0) * 4;
      const std::uint8_t* p11 = src + (static_cast<std::size_t>(y1) * sw + x1) * 4;
      std::uint8_t* d = dst.data() + (static_cast<std::size_t>(y) * dw + x) * 4;
      for (int c = 0; c < 4; ++c) {
        const float top = p00[c] * (1.0f - fx) + p01[c] * fx;
        const float bot = p10[c] * (1.0f - fx) + p11[c] * fx;
        const float val = top * (1.0f - fy) + bot * fy;
        d[c] = static_cast<std::uint8_t>(std::clamp(static_cast<int>(std::lround(val)), 0, 255));
      }
    }
  }
}

void QwenImage21ModelSlot::build_dit_rope_3d_interleaved(
    const std::vector<std::array<float, 3>>& ids, std::vector<float>& cos_half_out,
    std::vector<float>& sin_half_out) {
  // EmbedND(dim=128, theta=10000, axes_dim=(16, 56, 56)) -> 8 + 28 + 28 = 64 pairs/token
  static constexpr int kAxes[3] = {16, 56, 56};
  const std::size_t n = ids.size();
  cos_half_out.resize(n * 64);
  sin_half_out.resize(n * 64);

  double omega[64];
  int off = 0;
  for (int a = 0; a < 3; ++a) {
    const int d = kAxes[a];
    const int h = d / 2;
    for (int k = 0; k < h; ++k) {
      const double scale = static_cast<double>(2 * k) / static_cast<double>(d);
      omega[off++] = 1.0 / std::pow(10000.0, scale);
    }
  }

  for (std::size_t i = 0; i < n; ++i) {
    int col = 0;
    for (int a = 0; a < 3; ++a) {
      const double p = static_cast<double>(ids[i][a]);
      const int h = kAxes[a] / 2;
      for (int k = 0; k < h; ++k) {
        const double ang = p * omega[col];
        cos_half_out[i * 64 + col] = static_cast<float>(std::cos(ang));
        sin_half_out[i * 64 + col] = static_cast<float>(std::sin(ang));
        ++col;
      }
    }
  }
}

void QwenImage21ModelSlot::build_qwen3vl_mrope_interleaved(
    const std::vector<std::array<float, 3>>& pos_ids, float theta,
    std::vector<float>& cos_half_out, std::vector<float>& sin_half_out) {
  // Qwen3-VL interleaved MRoPE: head_dim=128 (64 freqs), rope_dims=[24, 20, 20]
  // T-freqs default; H replaces 1,4,7,...,58 (20 entries); W replaces 2,5,8,...,59 (20 entries)
  const std::size_t n = pos_ids.size();
  cos_half_out.resize(n * 64);
  sin_half_out.resize(n * 64);

  double inv_freq[64];
  for (int k = 0; k < 64; ++k) {
    inv_freq[k] = 1.0 / std::pow(static_cast<double>(theta), static_cast<double>(2 * k) / 128.0);
  }
  for (std::size_t i = 0; i < n; ++i) {
    for (int k = 0; k < 64; ++k) {
      int axis = 0;
      if (k < 60) {
        if ((k % 3) == 1) axis = 1;
        else if ((k % 3) == 2) axis = 2;
      }
      const double ang = static_cast<double>(pos_ids[i][axis]) * inv_freq[k];
      cos_half_out[i * 64 + k] = static_cast<float>(std::cos(ang));
      sin_half_out[i * 64 + k] = static_cast<float>(std::sin(ang));
    }
  }
}

bool QwenImage21ModelSlot::encode_png_rgba(const std::uint8_t* rgba, int w, int h,
                                           bool strip_alpha_if_opaque,
                                           std::vector<std::uint8_t>& png_out,
                                           std::string* err_out) {
#if !GLITTER_HAS_ZLIB
  (void)rgba;
  (void)w;
  (void)h;
  (void)strip_alpha_if_opaque;
  (void)png_out;
  if (err_out) *err_out = "PNG encoding requires zlib";
  return false;
#else
  bool opaque = strip_alpha_if_opaque;
  if (opaque) {
    const std::size_t npix = static_cast<std::size_t>(w) * h;
    for (std::size_t i = 0; i < npix; ++i) {
      if (rgba[i * 4 + 3] < 252) {
        opaque = false;
        break;
      }
    }
  }
  const int bpp = opaque ? 3 : 4;
  const std::size_t row_bytes = static_cast<std::size_t>(w) * bpp;
  std::vector<std::uint8_t> raw(static_cast<std::size_t>(h) * (1 + row_bytes));
  for (int y = 0; y < h; ++y) {
    std::uint8_t* dst = raw.data() + static_cast<std::size_t>(y) * (1 + row_bytes);
    dst[0] = 0;  // Filter type None
    const std::uint8_t* src = rgba + static_cast<std::size_t>(y) * w * 4;
    if (opaque) {
      for (int x = 0; x < w; ++x) {
        dst[1 + x * 3 + 0] = src[x * 4 + 0];
        dst[1 + x * 3 + 1] = src[x * 4 + 1];
        dst[1 + x * 3 + 2] = src[x * 4 + 2];
      }
    } else {
      std::memcpy(dst + 1, src, row_bytes);
    }
  }

  uLongf comp_cap = ::compressBound(static_cast<uLong>(raw.size()));
  std::vector<std::uint8_t> comp(comp_cap);
  if (::compress2(comp.data(), &comp_cap, raw.data(), static_cast<uLong>(raw.size()), 3) != Z_OK) {
    if (err_out) *err_out = "zlib compress2 failed";
    return false;
  }
  comp.resize(comp_cap);

  png_out.clear();
  static constexpr std::uint8_t kSig[8] = {137, 80, 78, 71, 13, 10, 26, 10};
  png_out.insert(png_out.end(), kSig, kSig + 8);

  std::vector<std::uint8_t> ihdr;
  append_be32(ihdr, static_cast<std::uint32_t>(w));
  append_be32(ihdr, static_cast<std::uint32_t>(h));
  ihdr.push_back(8);                  // bit depth
  ihdr.push_back(opaque ? 2 : 6);     // RGB or RGBA
  ihdr.push_back(0);                  // deflate
  ihdr.push_back(0);                  // filter
  ihdr.push_back(0);                  // interlace
  write_png_chunk(png_out, "IHDR", ihdr.data(), ihdr.size());
  write_png_chunk(png_out, "IDAT", comp.data(), comp.size());
  write_png_chunk(png_out, "IEND", nullptr, 0);
  return true;
#endif
}

bool QwenImage21ModelSlot::decode_image_bytes_rgba(const std::uint8_t* data, std::size_t len,
                                                   std::vector<std::uint8_t>& rgba_out, int& w_out,
                                                   int& h_out, std::string* err_out) {
  if (!data || len < 8) {
    if (err_out) *err_out = "empty or truncated image buffer";
    return false;
  }

  // 1. Binary PPM (P6)
  if (len >= 9 && data[0] == 'P' && data[1] == '6' && (data[2] == '\n' || data[2] == ' ' || data[2] == '\r')) {
    std::size_t pos = 2;
    auto skip_ws = [&]() {
      while (pos < len) {
        if (data[pos] == '#') {
          while (pos < len && data[pos] != '\n') ++pos;
        } else if (data[pos] == ' ' || data[pos] == '\t' || data[pos] == '\r' || data[pos] == '\n') {
          ++pos;
        } else {
          break;
        }
      }
    };
    auto read_int = [&]() -> int {
      skip_ws();
      int v = 0;
      while (pos < len && data[pos] >= '0' && data[pos] <= '9') {
        v = v * 10 + (data[pos++] - '0');
      }
      return v;
    };
    const int w = read_int();
    const int h = read_int();
    const int mv = read_int();
    if (pos < len) ++pos;
    if (w <= 0 || h <= 0 || mv != 255 || pos + static_cast<std::size_t>(w) * h * 3 > len) {
      if (err_out) *err_out = "invalid P6 PPM buffer";
      return false;
    }
    w_out = w;
    h_out = h;
    rgba_out.resize(static_cast<std::size_t>(w) * h * 4);
    const std::uint8_t* src = data + pos;
    for (std::size_t i = 0; i < static_cast<std::size_t>(w) * h; ++i) {
      rgba_out[i * 4 + 0] = src[i * 3 + 0];
      rgba_out[i * 4 + 1] = src[i * 3 + 1];
      rgba_out[i * 4 + 2] = src[i * 3 + 2];
      rgba_out[i * 4 + 3] = 255;
    }
    return true;
  }

  // 2. PNG
  if (std::memcmp(data, "\x89PNG\r\n\x1a\n", 8) == 0) {
#if !GLITTER_HAS_ZLIB
    if (err_out) *err_out = "PNG decoding requires zlib";
    return false;
#else
    std::size_t pos = 8;
    int w = 0, h = 0, bit_depth = 0, color_type = 0;
    std::vector<std::uint8_t> idat;
    while (pos + 12 <= len) {
      const std::uint32_t clen = read_be32(data + pos);
      const char* ctype = reinterpret_cast<const char*>(data + pos + 4);
      pos += 8;
      if (pos + clen + 4 > len) break;
      if (std::memcmp(ctype, "IHDR", 4) == 0 && clen >= 13) {
        w = static_cast<int>(read_be32(data + pos));
        h = static_cast<int>(read_be32(data + pos + 4));
        bit_depth = data[pos + 8];
        color_type = data[pos + 9];
      } else if (std::memcmp(ctype, "IDAT", 4) == 0) {
        idat.insert(idat.end(), data + pos, data + pos + clen);
      } else if (std::memcmp(ctype, "IEND", 4) == 0) {
        break;
      }
      pos += clen + 4;
    }
    if (w <= 0 || h <= 0 || bit_depth != 8 ||
        (color_type != 2 && color_type != 6 && color_type != 0 && color_type != 4)) {
      if (err_out) *err_out = "unsupported PNG format (requires 8-bit RGB/RGBA/Gray)";
      return false;
    }
    const int bpp = (color_type == 6) ? 4 : (color_type == 2 ? 3 : (color_type == 4 ? 2 : 1));
    const std::size_t stride = static_cast<std::size_t>(w) * bpp;
    std::vector<std::uint8_t> raw(static_cast<std::size_t>(h) * (1 + stride));
    uLongf dest_len = static_cast<uLongf>(raw.size());
    if (::uncompress(raw.data(), &dest_len, idat.data(), static_cast<uLong>(idat.size())) != Z_OK) {
      if (err_out) *err_out = "PNG zlib uncompress failed";
      return false;
    }
    std::vector<std::uint8_t> cur(stride, 0), prev(stride, 0);
    rgba_out.resize(static_cast<std::size_t>(w) * h * 4);
    for (int y = 0; y < h; ++y) {
      const std::uint8_t* row = raw.data() + static_cast<std::size_t>(y) * (1 + stride);
      const std::uint8_t flt = row[0];
      const std::uint8_t* src = row + 1;
      for (std::size_t i = 0; i < stride; ++i) {
        const std::uint8_t a = (i >= static_cast<std::size_t>(bpp)) ? cur[i - bpp] : 0;
        const std::uint8_t b = (y > 0) ? prev[i] : 0;
        const std::uint8_t c = (y > 0 && i >= static_cast<std::size_t>(bpp)) ? prev[i - bpp] : 0;
        std::uint8_t v = src[i];
        if (flt == 1) v = static_cast<std::uint8_t>(v + a);
        else if (flt == 2) v = static_cast<std::uint8_t>(v + b);
        else if (flt == 3) v = static_cast<std::uint8_t>(v + ((a + b) >> 1));
        else if (flt == 4) v = static_cast<std::uint8_t>(v + paeth_pred(a, b, c));
        cur[i] = v;
      }
      std::uint8_t* dst = rgba_out.data() + static_cast<std::size_t>(y) * w * 4;
      for (int x = 0; x < w; ++x) {
        if (bpp == 4) {
          std::memcpy(dst + x * 4, cur.data() + x * 4, 4);
        } else if (bpp == 3) {
          dst[x * 4 + 0] = cur[x * 3 + 0];
          dst[x * 4 + 1] = cur[x * 3 + 1];
          dst[x * 4 + 2] = cur[x * 3 + 2];
          dst[x * 4 + 3] = 255;
        } else if (bpp == 2) {
          dst[x * 4 + 0] = dst[x * 4 + 1] = dst[x * 4 + 2] = cur[x * 2 + 0];
          dst[x * 4 + 3] = cur[x * 2 + 1];
        } else {
          dst[x * 4 + 0] = dst[x * 4 + 1] = dst[x * 4 + 2] = cur[x];
          dst[x * 4 + 3] = 255;
        }
      }
      prev.swap(cur);
    }
    w_out = w;
    h_out = h;
    return true;
#endif
  }

  // 3. JPEG
  if (data[0] == 0xFF && data[1] == 0xD8) {
#if !GLITTER_HAS_JPEG
    if (err_out) *err_out = "JPEG decoding requires libjpeg";
    return false;
#else
    jpeg_decompress_struct cinfo{};
    JpegErrMgr jerr{};
    cinfo.err = jpeg_std_error(&jerr.pub);
    jerr.pub.error_exit = jpeg_err_exit;
    if (setjmp(jerr.jb)) {
      jpeg_destroy_decompress(&cinfo);
      if (err_out) *err_out = "libjpeg decode error";
      return false;
    }
    jpeg_create_decompress(&cinfo);
    jpeg_mem_src(&cinfo, const_cast<unsigned char*>(data), static_cast<unsigned long>(len));
    jpeg_read_header(&cinfo, TRUE);
    cinfo.out_color_space = JCS_RGB;
    jpeg_start_decompress(&cinfo);
    w_out = static_cast<int>(cinfo.output_width);
    h_out = static_cast<int>(cinfo.output_height);
    rgba_out.resize(static_cast<std::size_t>(w_out) * h_out * 4);
    std::vector<std::uint8_t> row(static_cast<std::size_t>(w_out) * 3);
    while (cinfo.output_scanline < cinfo.output_height) {
      const int y = static_cast<int>(cinfo.output_scanline);
      JSAMPROW rp[1] = {row.data()};
      jpeg_read_scanlines(&cinfo, rp, 1);
      std::uint8_t* dst = rgba_out.data() + static_cast<std::size_t>(y) * w_out * 4;
      for (int x = 0; x < w_out; ++x) {
        dst[x * 4 + 0] = row[x * 3 + 0];
        dst[x * 4 + 1] = row[x * 3 + 1];
        dst[x * 4 + 2] = row[x * 3 + 2];
        dst[x * 4 + 3] = 255;
      }
    }
    jpeg_finish_decompress(&cinfo);
    jpeg_destroy_decompress(&cinfo);
    return true;
#endif
  }

  if (err_out) *err_out = "unsupported image format (expected PNG, JPEG, or P6 PPM)";
  return false;
}

bool QwenImage21ModelSlot::decode_image_file_rgba(const std::string& path,
                                                  std::vector<std::uint8_t>& rgba_out, int& w_out,
                                                  int& h_out, std::string* err_out) {
  std::ifstream ifs(path, std::ios::binary | std::ios::ate);
  if (!ifs) {
    if (err_out) *err_out = "failed to open image file: " + path;
    return false;
  }
  const auto sz = ifs.tellg();
  if (sz <= 0) {
    if (err_out) *err_out = "empty image file: " + path;
    return false;
  }
  ifs.seekg(0, std::ios::beg);
  std::vector<std::uint8_t> buf(static_cast<std::size_t>(sz));
  if (!ifs.read(reinterpret_cast<char*>(buf.data()), sz)) {
    if (err_out) *err_out = "failed to read image file: " + path;
    return false;
  }
  return decode_image_bytes_rgba(buf.data(), buf.size(), rgba_out, w_out, h_out, err_out);
}

#if GLITTER_HAS_CUDA

bool QwenImage21ModelSlot::run_mixed_lin(const void* in_bf16, const std::uint8_t* pre_fp4,
                                         const std::uint8_t* pre_sf, const MixedLin& l,
                                         void* out_bf16, int m, std::uint8_t* tmp_fp4,
                                         std::uint8_t* tmp_sf, cudaStream_t stream) {
  if (!l.is_nvfp4) {
    return kernels::qwen_image::gemm_bf16_tn(in_bf16, l.w, out_bf16, m, l.n, l.k, stream, l.b);
  }
  const std::uint8_t* afp4 = pre_fp4;
  const std::uint8_t* asf = pre_sf;
  if (!afp4 || !asf) {
    kernels::qwen_image::launch_quantize_bf16_to_nvfp4_swizzled(in_bf16, tmp_fp4, tmp_sf, m, l.k,
                                                                stream);
    afp4 = tmp_fp4;
    asf = tmp_sf;
  }
  return kernels::qwen_image::gemm_nvfp4_tn_prequant(afp4, asf, l.w, l.sf, l.scale2, out_bf16, m,
                                                     l.n, l.k, stream, l.b);
}

bool QwenImage21ModelSlot::run_stage1_encoder(
    const QwenImage21Request& req, const std::vector<std::vector<std::uint8_t>>& resized_refs,
    const std::vector<int>& rw, const std::vector<int>& rh,
    std::vector<std::uint16_t>& ctx_bf16_host, int& s_ctx_out, std::vector<int>& image_slots_out,
    QwenImage21Timings& tm, std::string* err_out) {
  using namespace kernels::qwen_image;
  cudaStream_t stream = cuda_ref_->stream();

  // 1. Tokenize prompt & compute reference image token counts BEFORE allocating encoder weights
  std::string prompt_text = req.prompt.empty() ? " " : req.prompt;
  std::string full_text =
      "<|im_start|>system\nComprehend and analyze the provided prompt.<|im_end|>\n<|im_start|>user\n";
  for (std::size_t i = 0; i < resized_refs.size(); ++i) {
    if (i > 0) full_text += " ";
    full_text += "<image" + std::to_string(i + 1) + "><|vision_start|><|image_pad|><|vision_end|>";
  }
  full_text += prompt_text + "<|im_end|>\n<|im_start|>assistant\n";

  const auto raw_ids = tok_.encode(full_text, /*parse_special=*/true);
  constexpr std::uint32_t kImStartId = 151644u;
  constexpr std::uint32_t kImagePadId = 151655u;

  const std::size_t n_refs = resized_refs.size();
  std::vector<int> img_mh(n_refs, 0), img_mw(n_refs, 0), img_vis_n(n_refs, 0);
  int total_vis_toks = 0;
  int max_vit_patches = 0;
  for (std::size_t r = 0; r < n_refs; ++r) {
    const int gh = rh[r] / 16;
    const int gw = rw[r] / 16;
    img_mh[r] = gh / 2;
    img_mw[r] = gw / 2;
    img_vis_n[r] = img_mh[r] * img_mw[r];
    total_vis_toks += img_vis_n[r];
    max_vit_patches = std::max(max_vit_patches, gh * gw);
  }

  // 2. Plan chunked sequential streaming for Stage 1 (Qwen3-VL-8B) when staged_nvme_ is active:
  //    - ViT (`model.visual.*`, ~1.07 GiB contiguous) is loaded ONLY if total_vis_toks > 0.
  //    - Token embeddings (`model.embed_tokens.weight`, 1.16 GiB) are gathered on host (0 GiB GPU!).
  //    - 36 LLM layers are streamed in ~1.6 GiB greedy batches with adjacent disk-span coalescing.
  //    Peak GPU RAM drops from 7.53 GiB -> ~1.61 GiB (-5.9 GiB) and skips 1.2+ GiB of NVMe reads!
  constexpr int kNumLlmLayers = 36;
  struct DiskRange {
    std::size_t lo{SIZE_MAX};
    std::size_t hi{0};
    void add(const TensorView& tv) noexcept {
      lo = std::min(lo, tv.rel_offset);
      hi = std::max(hi, tv.rel_offset + tv.byte_size);
    }
    [[nodiscard]] bool valid() const noexcept { return lo < hi; }
    [[nodiscard]] std::size_t bytes() const noexcept { return valid() ? (hi - lo) : 0; }
  };
  struct CoalescedSpan {
    std::size_t disk_lo{0};
    std::size_t disk_hi{0};
    std::size_t slab_off{0};
  };
  struct LlmBatchPlan {
    int begin_layer{0};
    int end_layer{0};
    std::size_t total_slab_bytes{0};
    std::vector<CoalescedSpan> spans;
    std::vector<std::pair<int, std::size_t>> layer_slab_offs;
  };

  MemorySlab temp_enc_slab;
  const std::byte* base = nullptr;
  bool use_chunked = false;
  DiskRange vis_range{};
  std::array<DiskRange, kNumLlmLayers> layer_ranges{};
  std::vector<LlmBatchPlan> llm_batches;
  std::size_t active_slab_bytes = enc_glit_.payload_bytes();

  // Active pointer resolution mode (when use_chunked == true)
  std::size_t active_range_lo = 0;
  std::size_t active_range_hi = 0;
  const std::byte* active_layer_base = nullptr;
  std::size_t active_layer_disk_lo = 0;
  std::size_t active_layer_disk_hi = 0;
  bool in_llm_phase = false;
  std::array<const std::byte*, kNumLlmLayers> layer_slab_ptrs{};

  if (!staged_nvme_ && resident_enc_slab_.valid()) {
    base = resident_enc_slab_.data();
  } else {
    bool ranges_ok = (enc_glit_.find("model.embed_tokens.weight") != nullptr);
    for (const auto& tv : enc_glit_.tensors()) {
      if (tv.name.rfind("model.visual.", 0) == 0) {
        vis_range.add(tv);
      } else if (tv.name.rfind("model.layers.", 0) == 0) {
        const std::size_t p0 = 13;
        const std::size_t dot = tv.name.find('.', p0);
        if (dot != std::string_view::npos && dot > p0) {
          int li = 0;
          bool digits = true;
          for (std::size_t i = p0; i < dot; ++i) {
            if (tv.name[i] < '0' || tv.name[i] > '9') {
              digits = false;
              break;
            }
            li = li * 10 + (tv.name[i] - '0');
          }
          if (digits && li >= 0 && li < kNumLlmLayers) {
            layer_ranges[static_cast<std::size_t>(li)].add(tv);
          }
        }
      }
    }
    if (total_vis_toks > 0 && !vis_range.valid()) ranges_ok = false;
    for (int li = 0; li < kNumLlmLayers; ++li) {
      if (!layer_ranges[static_cast<std::size_t>(li)].valid()) ranges_ok = false;
    }

    if (ranges_ok) {
      constexpr std::size_t kMaxBatchBytes = 1800ull * 1024ull * 1024ull;
      int cur = 0;
      std::size_t max_batch_bytes = (total_vis_toks > 0) ? vis_range.bytes() : 0;
      while (cur < kNumLlmLayers) {
        LlmBatchPlan bp{};
        bp.begin_layer = cur;
        std::size_t acc = 0;
        while (cur < kNumLlmLayers) {
          const std::size_t lb = align_up(layer_ranges[static_cast<std::size_t>(cur)].bytes(), 256);
          if (cur > bp.begin_layer && acc + lb > kMaxBatchBytes) break;
          acc += lb;
          ++cur;
        }
        bp.end_layer = cur;

        // Sort batch layers by disk offset so contiguous layers coalesce into a single NVMe read
        std::vector<int> order;
        order.reserve(static_cast<std::size_t>(bp.end_layer - bp.begin_layer));
        for (int li = bp.begin_layer; li < bp.end_layer; ++li) order.push_back(li);
        std::sort(order.begin(), order.end(), [&](int a, int b) {
          return layer_ranges[static_cast<std::size_t>(a)].lo <
                 layer_ranges[static_cast<std::size_t>(b)].lo;
        });

        std::size_t slab_cursor = 0;
        for (int li : order) {
          const auto& lr = layer_ranges[static_cast<std::size_t>(li)];
          if (!bp.spans.empty() && lr.lo >= bp.spans.back().disk_hi &&
              (lr.lo - bp.spans.back().disk_hi) <= 256) {
            auto& sp = bp.spans.back();
            sp.disk_hi = std::max(sp.disk_hi, lr.hi);
            const std::size_t layer_off = sp.slab_off + (lr.lo - sp.disk_lo);
            bp.layer_slab_offs.emplace_back(li, layer_off);
            slab_cursor = align_up(sp.slab_off + (sp.disk_hi - sp.disk_lo), 256);
          } else {
            CoalescedSpan sp{};
            sp.disk_lo = lr.lo;
            sp.disk_hi = lr.hi;
            sp.slab_off = slab_cursor;
            bp.spans.push_back(sp);
            bp.layer_slab_offs.emplace_back(li, sp.slab_off);
            slab_cursor = align_up(sp.slab_off + (sp.disk_hi - sp.disk_lo), 256);
          }
        }
        bp.total_slab_bytes = slab_cursor;
        max_batch_bytes = std::max(max_batch_bytes, bp.total_slab_bytes);
        llm_batches.push_back(std::move(bp));
      }

      if (max_batch_bytes > 0 && max_batch_bytes < (enc_glit_.payload_bytes() * 3u) / 4u) {
        use_chunked = true;
        active_slab_bytes = max_batch_bytes;
      }
    }

    if (!temp_enc_slab.allocate(active_slab_bytes, MemKind::Device)) {
      if (err_out) *err_out = "qwen_image Stage 1 failed to allocate encoder slab";
      return false;
    }
    base = temp_enc_slab.data();

    if (!use_chunked) {
      const auto t_ld0 = std::chrono::steady_clock::now();
      {
        ScopedGpuIoSuspend io_guard(gpu_yield_);
        if (!enc_glit_.load_payload_into(temp_enc_slab.data(), true, err_out)) return false;
      }
      tm.stage1_load_ms +=
          std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t_ld0)
              .count();
    } else if (total_vis_toks > 0) {
      const auto t_ld0 = std::chrono::steady_clock::now();
      {
        ScopedGpuIoSuspend io_guard(gpu_yield_);
        if (!enc_glit_.load_range_into(vis_range.lo, vis_range.bytes(), temp_enc_slab.data(), true,
                                       err_out)) {
          return false;
        }
      }
      active_range_lo = vis_range.lo;
      active_range_hi = vis_range.hi;
      tm.stage1_load_ms +=
          std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t_ld0)
              .count();
    }
  }

  auto load_llm_batch = [&](std::size_t batch_idx, bool need_sync,
                            double* extra_io_ms = nullptr) -> bool {
    if (need_sync) {
      const cudaError_t ce = cudaStreamSynchronize(stream);
      if (ce != cudaSuccess) {
        if (err_out) {
          *err_out = std::string("Stage 1 pre-batch sync error: ") + cudaGetErrorString(ce);
        }
        return false;
      }
    }
    const auto& bp = llm_batches[batch_idx];
    const auto t_ld0 = std::chrono::steady_clock::now();
    {
      ScopedGpuIoSuspend io_guard(gpu_yield_);
      for (const auto& sp : bp.spans) {
        if (!enc_glit_.load_range_into(sp.disk_lo, sp.disk_hi - sp.disk_lo,
                                       temp_enc_slab.data() + sp.slab_off, true, err_out)) {
          return false;
        }
      }
    }
    layer_slab_ptrs.fill(nullptr);
    for (const auto& [li, off] : bp.layer_slab_offs) {
      layer_slab_ptrs[static_cast<std::size_t>(li)] = temp_enc_slab.data() + off;
    }
    const double dt_ms =
        std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t_ld0).count();
    tm.stage1_load_ms += dt_ms;
    if (extra_io_ms) *extra_io_ms += dt_ms;
    return true;
  };

  auto resolve_tv = [&](const TensorView* tv) -> const std::byte* {
    if (!tv) return nullptr;
    if (!use_chunked) return base + tv->rel_offset;
    if (!in_llm_phase) {
      if (tv->rel_offset < active_range_lo || tv->rel_offset + tv->byte_size > active_range_hi) {
        return nullptr;
      }
      return base + (tv->rel_offset - active_range_lo);
    }
    if (!active_layer_base || tv->rel_offset < active_layer_disk_lo ||
        tv->rel_offset + tv->byte_size > active_layer_disk_hi) {
      return nullptr;
    }
    return active_layer_base + (tv->rel_offset - active_layer_disk_lo);
  };

  auto get_ptr = [&](const std::string& nm) -> const void* {
    return static_cast<const void*>(resolve_tv(enc_glit_.find(nm)));
  };
  auto get_lin = [&](const std::string& prefix, int n, int k, bool with_bias = false) -> MixedLin {
    MixedLin ml{};
    ml.n = n;
    ml.k = k;
    const auto* tw = enc_glit_.find(prefix + ".weight");
    const auto* ts = enc_glit_.find(prefix + ".weight_scale");
    const auto* tb = with_bias ? enc_glit_.find(prefix + ".bias") : nullptr;
    if (tw) {
      ml.w = resolve_tv(tw);
      ml.is_nvfp4 = (tw->dtype == DType::NVFP4_E2M1 && ts != nullptr);
      ml.scale2 = tw->tensor_scale;
    }
    if (ts) ml.sf = reinterpret_cast<const std::uint8_t*>(resolve_tv(ts));
    if (tb) ml.b = resolve_tv(tb);
    return ml;
  };

  // 3. Run Qwen3-VL ViT on each reference image -> host/device merged + 3 deepstack vectors!
  const auto t_vit0 = std::chrono::steady_clock::now();

  // Keep merged & 3 deepstack features on device (tiny: ~256..1024 tokens * 4096 * 2B = ~8 MB/ref)
  auto& vis_out_slab = side_;
  void* d_vis_merged = nullptr;
  void* d_vis_ds[3]{nullptr, nullptr, nullptr};
  if (total_vis_toks > 0) {
    const std::size_t feat_bytes = static_cast<std::size_t>(total_vis_toks) * 4096 * 2;
    if (!vis_out_slab.at_least(feat_bytes * 4, MemKind::Device)) {
      if (err_out) *err_out = "failed to allocate ViT output slab";
      return false;
    }
    d_vis_merged = vis_out_slab.data();
    for (int d = 0; d < 3; ++d) {
      d_vis_ds[d] = vis_out_slab.data() + static_cast<std::size_t>(d + 1) * feat_bytes;
    }

    // Allocate ViT workspace for max_vit_patches
    constexpr int kVh = 1152;
    constexpr int kVi = 4304;
    constexpr int kVheads = 16;
    constexpr int kVd = 72;
    const std::size_t p_sz = static_cast<std::size_t>(max_vit_patches);
    const std::size_t m_sz = p_sz / 4;
    const std::size_t vit_ws_bytes =
        align_up(p_sz * 1536 * 2, 256) +          // patches_in
        align_up(p_sz * kVh * 2, 256) * 4 +       // x, norm_x, pos_interp, attn_out
        align_up(p_sz * 3 * kVh * 2, 256) +       // qkv
        align_up(p_sz * kVh * 2, 256) * 3 +       // q, k, v
        align_up(p_sz * kVi * 2, 256) * 2 +       // mlp_h1, mlp_h2
        align_up(m_sz * 4608 * 2, 256) * 3 +      // merge_ln, merge_fc1, merge_act
        align_up(p_sz * 36 * 4, 256) * 2;         // cos_h, sin_h
    auto& vit_ws = work_;
    if (!vit_ws.at_least(vit_ws_bytes, MemKind::Device)) {
      if (err_out) *err_out = "failed to allocate ViT workspace";
      return false;
    }
    std::size_t woff = 0;
    auto walloc = [&](std::size_t b) -> void* {
      void* p = vit_ws.data() + woff;
      woff += align_up(b, 256);
      return p;
    };
    void* d_patch_in = walloc(p_sz * 1536 * 2);
    void* d_vx = walloc(p_sz * kVh * 2);
    void* d_vnorm = walloc(p_sz * kVh * 2);
    void* d_vpos = walloc(p_sz * kVh * 2);
    void* d_vattn = walloc(p_sz * kVh * 2);
    void* d_vqkv = walloc(p_sz * 3 * kVh * 2);
    void* d_vq = walloc(p_sz * kVh * 2);
    void* d_vk = walloc(p_sz * kVh * 2);
    void* d_vv = walloc(p_sz * kVh * 2);
    void* d_vmlp1 = walloc(p_sz * kVi * 2);
    void* d_vmlp2 = walloc(p_sz * kVi * 2);
    void* d_mln = walloc(m_sz * 4608 * 2);
    void* d_mfc1 = walloc(m_sz * 4608 * 2);
    void* d_mact = walloc(m_sz * 4608 * 2);
    float* d_vcos = static_cast<float*>(walloc(p_sz * 36 * 4));
    float* d_vsin = static_cast<float*>(walloc(p_sz * 36 * 4));

    const auto* pos_tv = enc_glit_.find("model.visual.pos_embed.weight");
    if (!pos_tv) {
      if (err_out) *err_out = "missing model.visual.pos_embed.weight";
      return false;
    }
    const auto* pos_host = static_cast<const std::uint16_t*>(pos_tv->data);  // mmap host read!

    const MixedLin patch_proj = get_lin("model.visual.patch_embed.proj", kVh, 1536, true);
    int vis_cursor = 0;

    for (std::size_t r = 0; r < n_refs; ++r) {
      const int W = rw[r], H = rh[r];
      const int gh = H / 16, gw = W / 16;
      const int mh = gh / 2, mw = gw / 2;
      const int np = gh * gw;
      const int nm = mh * mw;

      // Build patch tokens [np, 1536] BF16 (composite RGBA over white, normalize to [-1, 1])
      std::vector<std::uint16_t> patches_h(static_cast<std::size_t>(np) * 1536);
      const std::uint8_t* rgba = resized_refs[r].data();
      int pidx = 0;
      for (int br = 0; br < mh; ++br) {
        for (int bc = 0; bc < mw; ++bc) {
          for (int ir = 0; ir < 2; ++ir) {
            for (int ic = 0; ic < 2; ++ic) {
              const int pr = br * 2 + ir;
              const int pc = bc * 2 + ic;
              std::uint16_t* dst = patches_h.data() + static_cast<std::size_t>(pidx++) * 1536;
              for (int c = 0; c < 3; ++c) {
                for (int py = 0; py < 16; ++py) {
                  const int y = pr * 16 + py;
                  for (int px = 0; px < 16; ++px) {
                    const int x = pc * 16 + px;
                    const std::uint8_t* pix = rgba + (static_cast<std::size_t>(y) * W + x) * 4;
                    const float a = static_cast<float>(pix[3]) / 255.0f;
                    const float rgb01 = (static_cast<float>(pix[c]) / 255.0f) * a + (1.0f - a);
                    const std::uint16_t v = float_to_bf16(rgb01 * 2.0f - 1.0f);
                    // Temporal patch size = 2 (two identical copies)
                    dst[(c * 2 + 0) * 256 + py * 16 + px] = v;
                    dst[(c * 2 + 1) * 256 + py * 16 + px] = v;
                  }
                }
              }
            }
          }
        }
      }

      // Bilinear interpolate 48x48 pos_embed in merge order -> [np, 1152] BF16
      std::vector<std::uint16_t> pos_h(static_cast<std::size_t>(np) * kVh);
      std::vector<float> cos_h(static_cast<std::size_t>(np) * 36);
      std::vector<float> sin_h(static_cast<std::size_t>(np) * 36);
      double v_inv_freq[18];
      for (int k = 0; k < 18; ++k) {
        v_inv_freq[k] = 1.0 / std::pow(10000.0, static_cast<double>(2 * k) / 36.0);
      }

      pidx = 0;
      for (int br = 0; br < mh; ++br) {
        for (int bc = 0; bc < mw; ++bc) {
          for (int ir = 0; ir < 2; ++ir) {
            for (int ic = 0; ic < 2; ++ic) {
              const int pr = br * 2 + ir;
              const int pc = bc * 2 + ic;
              const float fy_full = (gh > 1) ? (static_cast<float>(pr) * 47.0f / (gh - 1)) : 0.0f;
              const float fx_full = (gw > 1) ? (static_cast<float>(pc) * 47.0f / (gw - 1)) : 0.0f;
              const int y0 = std::min(47, static_cast<int>(fy_full));
              const int x0 = std::min(47, static_cast<int>(fx_full));
              const int y1 = std::min(47, y0 + 1);
              const int x1 = std::min(47, x0 + 1);
              const float dy = fy_full - static_cast<float>(y0);
              const float dx = fx_full - static_cast<float>(x0);
              const float w00 = (1.0f - dy) * (1.0f - dx);
              const float w01 = (1.0f - dy) * dx;
              const float w10 = dy * (1.0f - dx);
              const float w11 = dy * dx;
              const std::uint16_t* r00 = pos_host + static_cast<std::size_t>(y0 * 48 + x0) * kVh;
              const std::uint16_t* r01 = pos_host + static_cast<std::size_t>(y0 * 48 + x1) * kVh;
              const std::uint16_t* r10 = pos_host + static_cast<std::size_t>(y1 * 48 + x0) * kVh;
              const std::uint16_t* r11 = pos_host + static_cast<std::size_t>(y1 * 48 + x1) * kVh;
              std::uint16_t* pd = pos_h.data() + static_cast<std::size_t>(pidx) * kVh;
              for (int d = 0; d < kVh; ++d) {
                const float val = bf16_to_float(r00[d]) * w00 + bf16_to_float(r01[d]) * w01 +
                                  bf16_to_float(r10[d]) * w10 + bf16_to_float(r11[d]) * w11;
                pd[d] = float_to_bf16(val);
              }
              for (int k = 0; k < 18; ++k) {
                const double ah = static_cast<double>(pr) * v_inv_freq[k];
                const double aw = static_cast<double>(pc) * v_inv_freq[k];
                cos_h[static_cast<std::size_t>(pidx) * 36 + k] = static_cast<float>(std::cos(ah));
                sin_h[static_cast<std::size_t>(pidx) * 36 + k] = static_cast<float>(std::sin(ah));
                cos_h[static_cast<std::size_t>(pidx) * 36 + 18 + k] = static_cast<float>(std::cos(aw));
                sin_h[static_cast<std::size_t>(pidx) * 36 + 18 + k] = static_cast<float>(std::sin(aw));
              }
              ++pidx;
            }
          }
        }
      }

      cudaMemcpyAsync(d_patch_in, patches_h.data(), patches_h.size() * 2, cudaMemcpyHostToDevice, stream);
      cudaMemcpyAsync(d_vpos, pos_h.data(), pos_h.size() * 2, cudaMemcpyHostToDevice, stream);
      cudaMemcpyAsync(d_vcos, cos_h.data(), cos_h.size() * 4, cudaMemcpyHostToDevice, stream);
      cudaMemcpyAsync(d_vsin, sin_h.data(), sin_h.size() * 4, cudaMemcpyHostToDevice, stream);

      if (!gemm_bf16_tn(d_patch_in, patch_proj.w, d_vx, np, kVh, 1536, stream, patch_proj.b)) {
        if (err_out) *err_out = "ViT patch_embed GEMM failed";
        return false;
      }
      launch_add_inplace_bf16(d_vx, d_vpos, np * kVh, stream);
      if (const cudaError_t ce = cudaGetLastError(); ce != cudaSuccess) {
        std::fprintf(stderr, "[glitter-qwen-image] ViT post-add kernel error: %s (%d)\n",
                     cudaGetErrorString(ce), static_cast<int>(ce));
        std::fflush(stderr);
        if (err_out) *err_out = std::string("ViT kernel launch failed: ") + cudaGetErrorString(ce);
        return false;
      }

      // 27 ViT transformer blocks
      static constexpr int kDsLayers[3] = {8, 16, 24};
      for (int bi = 0; bi < 27; ++bi) {
        if (!give_way(err_out)) return false;
        const std::string bp = "model.visual.blocks." + std::to_string(bi);
        launch_layernorm_bf16(d_vx, get_ptr(bp + ".norm1.weight"), get_ptr(bp + ".norm1.bias"),
                              d_vnorm, np, kVh, 1e-6f, stream);
        const MixedLin qkv_l = get_lin(bp + ".attn.qkv", 3 * kVh, kVh, true);
        const MixedLin proj_l = get_lin(bp + ".attn.proj", kVh, kVh, true);
        const MixedLin fc1_l = get_lin(bp + ".mlp.linear_fc1", kVi, kVh, true);
        const MixedLin fc2_l = get_lin(bp + ".mlp.linear_fc2", kVh, kVi, true);

        if (!gemm_bf16_tn(d_vnorm, qkv_l.w, d_vqkv, np, 3 * kVh, kVh, stream, qkv_l.b)) return false;
        launch_vit_split_qkv_rope_bf16(d_vqkv, d_vcos, d_vsin, d_vq, d_vk, d_vv, np, kVheads, kVd,
                                       stream);
        launch_flash_attn_bf16(d_vq, d_vk, d_vv, d_vattn, np, np, kVheads, kVheads, kVd, false,
                               nullptr, nullptr, stream);
        if (!gemm_bf16_tn(d_vattn, proj_l.w, d_vnorm, np, kVh, kVh, stream, proj_l.b)) return false;
        launch_add_inplace_bf16(d_vx, d_vnorm, np * kVh, stream);

        launch_layernorm_bf16(d_vx, get_ptr(bp + ".norm2.weight"), get_ptr(bp + ".norm2.bias"),
                              d_vnorm, np, kVh, 1e-6f, stream);
        if (!gemm_bf16_tn(d_vnorm, fc1_l.w, d_vmlp1, np, kVi, kVh, stream, fc1_l.b)) return false;
        launch_gelu_tanh_bf16(d_vmlp1, d_vmlp2, np * kVi, stream);
        if (!gemm_bf16_tn(d_vmlp2, fc2_l.w, d_vnorm, np, kVh, kVi, stream, fc2_l.b)) return false;
        launch_add_inplace_bf16(d_vx, d_vnorm, np * kVh, stream);

        // DeepStack mergers at layers 8, 16, 24 (post-shuffle LN on 4608)
        for (int ds = 0; ds < 3; ++ds) {
          if (bi == kDsLayers[ds]) {
            const std::string dp = "model.visual.deepstack_merger_list." + std::to_string(ds);
            launch_layernorm_bf16(d_vx, get_ptr(dp + ".norm.weight"), get_ptr(dp + ".norm.bias"),
                                  d_mln, nm, 4608, 1e-6f, stream);
            const MixedLin m1 = get_lin(dp + ".linear_fc1", 4608, 4608, true);
            const MixedLin m2 = get_lin(dp + ".linear_fc2", 4096, 4608, true);
            if (!gemm_bf16_tn(d_mln, m1.w, d_mfc1, nm, 4608, 4608, stream, m1.b)) return false;
            launch_gelu_exact_bf16(d_mfc1, d_mact, nm * 4608, stream);
            void* ds_dst = static_cast<std::uint8_t*>(d_vis_ds[ds]) +
                           static_cast<std::size_t>(vis_cursor) * 4096 * 2;
            if (!gemm_bf16_tn(d_mact, m2.w, ds_dst, nm, 4096, 4608, stream, m2.b)) return false;
          }
        }
      }

      // Final main merger: pre-shuffle LN on 1152 -> view [nm, 4608] -> fc1 -> GELU(exact) -> fc2
      launch_layernorm_bf16(d_vx, get_ptr("model.visual.merger.norm.weight"),
                            get_ptr("model.visual.merger.norm.bias"), d_mln, np, kVh, 1e-6f, stream);
      const MixedLin mm1 = get_lin("model.visual.merger.linear_fc1", 4608, 4608, true);
      const MixedLin mm2 = get_lin("model.visual.merger.linear_fc2", 4096, 4608, true);
      if (!gemm_bf16_tn(d_mln, mm1.w, d_mfc1, nm, 4608, 4608, stream, mm1.b)) return false;
      launch_gelu_exact_bf16(d_mfc1, d_mact, nm * 4608, stream);
      void* m_dst = static_cast<std::uint8_t*>(d_vis_merged) +
                    static_cast<std::size_t>(vis_cursor) * 4096 * 2;
      if (!gemm_bf16_tn(d_mact, mm2.w, m_dst, nm, 4096, 4608, stream, mm2.b)) return false;
      vis_cursor += nm;
    }
    if (const cudaError_t ce = cudaStreamSynchronize(stream); ce != cudaSuccess) {
      std::fprintf(stderr, "[glitter-qwen-image] Stage 1 ViT sync error: %s (%d)\n",
                   cudaGetErrorString(ce), static_cast<int>(ce));
      std::fflush(stderr);
      if (err_out) *err_out = std::string("Stage 1 ViT CUDA error: ") + cudaGetErrorString(ce);
      return false;
    }
  }
  tm.stage1_vit_ms =
      std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t_vit0).count();

  // 4. Expand token sequence with image spans, build MRoPE position_ids, and run 36L Qwen3-VL-8B LLM
  const auto t_llm0 = std::chrono::steady_clock::now();
  std::vector<std::int32_t> expanded_ids;
  std::vector<std::int32_t> vis_tok_indices;
  struct Span {
    int start;
    int size;
    int mh;
    int mw;
  };
  std::vector<Span> img_spans;
  std::vector<int> im_starts;
  int ref_seen = 0;

  for (std::uint32_t tid : raw_ids) {
    if (tid == kImagePadId && ref_seen < static_cast<int>(n_refs)) {
      const int start = static_cast<int>(expanded_ids.size());
      const int sz = img_vis_n[ref_seen];
      img_spans.push_back(Span{start, sz, img_mh[ref_seen], img_mw[ref_seen]});
      for (int k = 0; k < sz; ++k) {
        vis_tok_indices.push_back(start + k);
        expanded_ids.push_back(static_cast<std::int32_t>(kImagePadId));
      }
      ++ref_seen;
    } else {
      if (tid == kImStartId) im_starts.push_back(static_cast<int>(expanded_ids.size()));
      expanded_ids.push_back(static_cast<std::int32_t>(tid));
    }
  }

  const int seq = static_cast<int>(expanded_ids.size());
  std::vector<std::array<float, 3>> pos_ids(static_cast<std::size_t>(seq));
  if (img_spans.empty()) {
    for (int i = 0; i < seq; ++i) pos_ids[i] = {static_cast<float>(i), static_cast<float>(i), static_cast<float>(i)};
  } else {
    int offset = 0;
    std::size_t sp_i = 0;
    for (int i = 0; i < seq;) {
      if (sp_i < img_spans.size() && i == img_spans[sp_i].start) {
        const auto& sp = img_spans[sp_i];
        const int base_pos = sp.start + offset;
        for (int p = 0; p < sp.size; ++p) {
          pos_ids[sp.start + p] = {static_cast<float>(base_pos),
                                   static_cast<float>(base_pos + p / sp.mw),
                                   static_cast<float>(base_pos + p % sp.mw)};
        }
        const int len_max = std::max(sp.mh, sp.mw);
        offset += len_max - sp.size;
        i += sp.size;
        ++sp_i;
      } else {
        const float p = static_cast<float>(i + offset);
        pos_ids[i] = {p, p, p};
        ++i;
      }
    }
  }

  std::vector<float> mrope_cos, mrope_sin;
  build_qwen3vl_mrope_interleaved(pos_ids, 5000000.0f, mrope_cos, mrope_sin);

  // Allocate LLM workspace (compact: ~120 MiB even for seq=2048!)
  constexpr int kH = 4096;
  constexpr int kHq = 32;
  constexpr int kHkv = 8;
  constexpr int kD = 128;
  constexpr int kI = 12288;
  const int m_pad = (seq + 127) & ~127;
  const std::size_t llm_ws_bytes =
      align_up(static_cast<std::size_t>(seq) * kH * 2, 256) * 5 +   // x, norm, q, attn, o
      align_up(static_cast<std::size_t>(seq) * 1024 * 2, 256) * 2 + // k, v
      align_up(static_cast<std::size_t>(seq) * kI * 2, 256) * 3 +   // gate, up, act
      align_up(static_cast<std::size_t>(m_pad) * (kI / 2), 256) +   // act_fp4
      align_up(static_cast<std::size_t>(m_pad) * (kI / 16), 256) +  // act_sf
      align_up(static_cast<std::size_t>(seq) * 64 * 4, 256) * 2 +   // cos, sin
      align_up(static_cast<std::size_t>(seq) * 4, 256) * 2;         // ids, vis_idxs
  auto& llm_ws = work_;
  if (!llm_ws.at_least(llm_ws_bytes, MemKind::Device)) {
    if (err_out) *err_out = "failed to allocate Stage 1 LLM workspace";
    return false;
  }
  tm.peak_gpu_bytes = std::max(
      tm.peak_gpu_bytes,
      active_slab_bytes + vis_out_slab.size_bytes() + llm_ws.size_bytes());

  std::size_t loff = 0;
  auto lalloc = [&](std::size_t b) -> void* {
    void* p = llm_ws.data() + loff;
    loff += align_up(b, 256);
    return p;
  };
  void* d_x = lalloc(static_cast<std::size_t>(seq) * kH * 2);
  void* d_norm = lalloc(static_cast<std::size_t>(seq) * kH * 2);
  void* d_q = lalloc(static_cast<std::size_t>(seq) * kH * 2);
  void* d_k = lalloc(static_cast<std::size_t>(seq) * 1024 * 2);
  void* d_v = lalloc(static_cast<std::size_t>(seq) * 1024 * 2);
  void* d_attn = lalloc(static_cast<std::size_t>(seq) * kH * 2);
  void* d_o = lalloc(static_cast<std::size_t>(seq) * kH * 2);
  void* d_gate = lalloc(static_cast<std::size_t>(seq) * kI * 2);
  void* d_up = lalloc(static_cast<std::size_t>(seq) * kI * 2);
  void* d_act = lalloc(static_cast<std::size_t>(seq) * kI * 2);
  auto* d_fp4 = static_cast<std::uint8_t*>(lalloc(static_cast<std::size_t>(m_pad) * (kI / 2)));
  auto* d_sf = static_cast<std::uint8_t*>(lalloc(static_cast<std::size_t>(m_pad) * (kI / 16)));
  auto* d_cos = static_cast<float*>(lalloc(static_cast<std::size_t>(seq) * 64 * 4));
  auto* d_sin = static_cast<float*>(lalloc(static_cast<std::size_t>(seq) * 64 * 4));
  auto* d_ids = static_cast<std::int32_t*>(lalloc(static_cast<std::size_t>(seq) * 4));
  auto* d_vidx = static_cast<std::int32_t*>(lalloc(static_cast<std::size_t>(seq) * 4));

  // Load first LLM layer batch into temp_enc_slab BEFORE submitting async copies (stream is idle)
  double llm_io_ms = 0.0;
  std::size_t cur_batch_idx = 0;
  if (use_chunked) {
    if (!load_llm_batch(0, /*need_sync=*/false, &llm_io_ms)) return false;
    in_llm_phase = true;
  }

  cudaMemcpyAsync(d_ids, expanded_ids.data(), expanded_ids.size() * 4, cudaMemcpyHostToDevice, stream);
  cudaMemcpyAsync(d_cos, mrope_cos.data(), mrope_cos.size() * 4, cudaMemcpyHostToDevice, stream);
  cudaMemcpyAsync(d_sin, mrope_sin.data(), mrope_sin.size() * 4, cudaMemcpyHostToDevice, stream);
  if (!vis_tok_indices.empty()) {
    cudaMemcpyAsync(d_vidx, vis_tok_indices.data(), vis_tok_indices.size() * 4,
                    cudaMemcpyHostToDevice, stream);
  }

  // Gather token embeddings (host mmap gather in chunked mode -> 0 GiB GPU for 1.16 GiB vocab!)
  std::vector<std::uint16_t> host_emb;
  if (use_chunked) {
    const auto* emb_tv = enc_glit_.find("model.embed_tokens.weight");
    if (!emb_tv || !emb_tv->data || emb_tv->rank < 2 || emb_tv->shape[1] != kH) {
      if (err_out) *err_out = "missing or invalid model.embed_tokens.weight";
      return false;
    }
    const std::size_t vocab_rows = static_cast<std::size_t>(emb_tv->shape[0]);
    const auto* emb_tbl = static_cast<const std::uint16_t*>(emb_tv->data);
    host_emb.resize(static_cast<std::size_t>(seq) * kH);
    for (int t = 0; t < seq; ++t) {
      const std::size_t tid = std::min<std::size_t>(
          static_cast<std::size_t>(std::max<std::int32_t>(0, expanded_ids[static_cast<std::size_t>(t)])),
          vocab_rows - 1);
      std::memcpy(host_emb.data() + static_cast<std::size_t>(t) * kH,
                  emb_tbl + tid * kH, static_cast<std::size_t>(kH) * 2);
    }
    cudaMemcpyAsync(d_x, host_emb.data(), host_emb.size() * 2, cudaMemcpyHostToDevice, stream);
  } else {
    launch_embed_gather_bf16(get_ptr("model.embed_tokens.weight"), d_ids, d_x, seq, kH, stream);
  }
  if (!img_spans.empty()) {
    int v_off = 0;
    for (const auto& sp : img_spans) {
      cudaMemcpyAsync(static_cast<std::uint8_t*>(d_x) + static_cast<std::size_t>(sp.start) * kH * 2,
                      static_cast<const std::uint8_t*>(d_vis_merged) +
                          static_cast<std::size_t>(v_off) * kH * 2,
                      static_cast<std::size_t>(sp.size) * kH * 2, cudaMemcpyDeviceToDevice, stream);
      v_off += sp.size;
    }
  }

  // 36 Transformer layers (mixed NVFP4 + BF16) + DeepStack after layers 0, 1, 2
  for (int li = 0; li < kNumLlmLayers; ++li) {
    if (use_chunked) {
      if (li >= llm_batches[cur_batch_idx].end_layer) {
        ++cur_batch_idx;
        if (!load_llm_batch(cur_batch_idx, /*need_sync=*/true, &llm_io_ms)) return false;
      }
      active_layer_base = layer_slab_ptrs[static_cast<std::size_t>(li)];
      active_layer_disk_lo = layer_ranges[static_cast<std::size_t>(li)].lo;
      active_layer_disk_hi = layer_ranges[static_cast<std::size_t>(li)].hi;
    }
    if (!give_way(err_out)) return false;
    const std::string lp = "model.layers." + std::to_string(li);
    launch_rmsnorm_bf16(d_x, get_ptr(lp + ".input_layernorm.weight"), d_norm, seq, kH, 1e-6f, false,
                        stream);

    const MixedLin lq = get_lin(lp + ".self_attn.q_proj", kH, kH);
    const MixedLin lk = get_lin(lp + ".self_attn.k_proj", 1024, kH);
    const MixedLin lv = get_lin(lp + ".self_attn.v_proj", 1024, kH);
    const MixedLin lo = get_lin(lp + ".self_attn.o_proj", kH, kH);
    const MixedLin lg = get_lin(lp + ".mlp.gate_proj", kI, kH);
    const MixedLin lu = get_lin(lp + ".mlp.up_proj", kI, kH);
    const MixedLin ld = get_lin(lp + ".mlp.down_proj", kH, kI);

    // Pre-quantize norm once if any of Q/K/V uses NVFP4
    const std::uint8_t* p_fp4 = nullptr;
    const std::uint8_t* p_sf = nullptr;
    if (lq.is_nvfp4 || lk.is_nvfp4 || lv.is_nvfp4) {
      launch_quantize_bf16_to_nvfp4_swizzled(d_norm, d_fp4, d_sf, seq, kH, stream);
      p_fp4 = d_fp4;
      p_sf = d_sf;
    }
    if (!run_mixed_lin(d_norm, p_fp4, p_sf, lq, d_q, seq, d_fp4, d_sf, stream) ||
        !run_mixed_lin(d_norm, p_fp4, p_sf, lk, d_k, seq, d_fp4, d_sf, stream) ||
        !run_mixed_lin(d_norm, p_fp4, p_sf, lv, d_v, seq, d_fp4, d_sf, stream)) {
      if (err_out) *err_out = "Stage 1 LLM QKV projection failed at layer " + std::to_string(li);
      return false;
    }

    launch_qwen3_qk_norm_mrope_bf16(d_q, d_k, get_ptr(lp + ".self_attn.q_norm.weight"),
                                    get_ptr(lp + ".self_attn.k_norm.weight"), d_cos, d_sin, seq,
                                    kHq, kHkv, kD, 1e-6f, stream);
    launch_flash_attn_bf16(d_q, d_k, d_v, d_attn, seq, seq, kHq, kHkv, kD, /*causal=*/true, nullptr,
                           nullptr, stream);
    if (!run_mixed_lin(d_attn, nullptr, nullptr, lo, d_o, seq, d_fp4, d_sf, stream)) {
      if (err_out) *err_out = "Stage 1 LLM O projection failed at layer " + std::to_string(li);
      return false;
    }
    launch_add_inplace_bf16(d_x, d_o, seq * kH, stream);

    launch_rmsnorm_bf16(d_x, get_ptr(lp + ".post_attention_layernorm.weight"), d_norm, seq, kH,
                        1e-6f, false, stream);
    p_fp4 = p_sf = nullptr;
    if (lg.is_nvfp4 || lu.is_nvfp4) {
      launch_quantize_bf16_to_nvfp4_swizzled(d_norm, d_fp4, d_sf, seq, kH, stream);
      p_fp4 = d_fp4;
      p_sf = d_sf;
    }
    if (!run_mixed_lin(d_norm, p_fp4, p_sf, lg, d_gate, seq, d_fp4, d_sf, stream) ||
        !run_mixed_lin(d_norm, p_fp4, p_sf, lu, d_up, seq, d_fp4, d_sf, stream)) {
      if (err_out) *err_out = "Stage 1 LLM MLP gate/up failed at layer " + std::to_string(li);
      return false;
    }
    launch_swiglu_split_bf16(d_gate, d_up, d_act, seq * kI, stream);
    if (!run_mixed_lin(d_act, nullptr, nullptr, ld, d_o, seq, d_fp4, d_sf, stream)) {
      if (err_out) *err_out = "Stage 1 LLM MLP down failed at layer " + std::to_string(li);
      return false;
    }
    launch_add_inplace_bf16(d_x, d_o, seq * kH, stream);

    if (li < 3 && !vis_tok_indices.empty()) {
      launch_add_indexed_bf16(d_x, d_vis_ds[li], d_vidx, static_cast<int>(vis_tok_indices.size()),
                              kH, stream);
    }
  }

  // Copy unnormalized final layer hidden states to host, then drop system turn & vision spans!
  std::vector<std::uint16_t> full_h(static_cast<std::size_t>(seq) * kH);
  cudaMemcpyAsync(full_h.data(), d_x, full_h.size() * 2, cudaMemcpyDeviceToHost, stream);
  if (const cudaError_t ce = cudaStreamSynchronize(stream); ce != cudaSuccess) {
    std::fprintf(stderr, "[glitter-qwen-image] Stage 1 LLM sync error: %s (%d)\n",
                 cudaGetErrorString(ce), static_cast<int>(ce));
    std::fflush(stderr);
    if (err_out) *err_out = std::string("Stage 1 LLM CUDA error: ") + cudaGetErrorString(ce);
    return false;
  }

  const int keep_from = (im_starts.size() > 1) ? im_starts[1] : 0;
  std::vector<std::uint8_t> keep(static_cast<std::size_t>(seq), 1u);
  for (int i = 0; i < keep_from; ++i) keep[i] = 0u;

  image_slots_out.clear();
  for (const auto& sp : img_spans) {
    for (int i = sp.start; i < sp.start + sp.size && i < seq; ++i) keep[i] = 0u;
    int slot = 0;
    for (int i = 0; i < sp.start; ++i) slot += keep[i];
    image_slots_out.push_back(slot);
  }

  ctx_bf16_host.clear();
  s_ctx_out = 0;
  for (int i = 0; i < seq; ++i) {
    if (!keep[i]) continue;
    const auto* row = full_h.data() + static_cast<std::size_t>(i) * kH;
    ctx_bf16_host.insert(ctx_bf16_host.end(), row, row + kH);
    ++s_ctx_out;
  }

  if (use_chunked) {
    (void)GlitFile::drop_page_cache(enc_glit_.path());
  }

  tm.stage1_llm_ms = std::max(
      0.0,
      std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t_llm0).count() -
          llm_io_ms);
  return true;
}

bool QwenImage21ModelSlot::give_way(std::string* err_out) {
  if (!gpu_yield_ || !gpu_yield_->fn) return true;
  if (const cudaError_t ce = cudaStreamSynchronize(cuda_ref_->stream()); ce != cudaSuccess) {
    if (err_out) *err_out = std::string("qwen_image CUDA error: ") + cudaGetErrorString(ce);
    return false;
  }
  if (gpu_yield_->fn(gpu_yield_->user)) return true;
  if (err_out) *err_out = kGaveWay;
  return false;
}

bool QwenImage21ModelSlot::decode(TrtPlanRunner& plan, float* latent, float* image, int height, int width,
                                  std::string* err_out) {
  constexpr int kChannels = 64, kColours = 4, kPixels = 16, kKeep = 16, kMargin = 4;
  const bool live = gpu_yield_ && gpu_yield_->fn;
  const auto rows = tiles_along(height, live ? kKeep : height, kMargin);
  const auto columns = tiles_along(width, live ? kKeep : width, kMargin);
  const bool whole = rows.size() * columns.size() == 1u;
  const auto stream = cuda_ref_->stream();
  float *piece_in = latent, *piece_out = image;
  if (!whole) {
    constexpr std::size_t kMost = (kKeep + 2 * kMargin) * (kKeep + 2 * kMargin) * sizeof(float);
    const std::size_t in_b = align_up(kChannels * kMost);
    if (!side_.at_least(in_b + kColours * kPixels * kPixels * kMost, MemKind::Device)) {
      if (err_out) *err_out = "qwen_image failed to allocate the pieces of a picture";
      return false;
    }
    piece_in = reinterpret_cast<float*>(side_.data());
    piece_out = reinterpret_cast<float*>(side_.data() + in_b);
    cudaMemsetAsync(image, 0, sizeof(float) * kColours * kPixels * kPixels * height * width, stream);
  }
  for (const Tile& y : rows) {
    for (const Tile& x : columns) {
      if (!give_way(err_out)) return false;
      if (!whole) kernels::qwen_image::launch_cut_tile_f32(latent, piece_in, kChannels, y, x, width, height, stream);
      if (!plan.set_input_shape("latent", {1, kChannels, y.to - y.from, x.to - x.from}, err_out) ||
          !plan.set_tensor("latent", piece_in, err_out) || !plan.set_tensor("image", piece_out, err_out) ||
          !plan.enqueue(stream, err_out)) {
        return false;
      }
      if (!whole) {
        kernels::qwen_image::launch_lay_tile_f32(piece_out, image, kColours, y.scaled(kPixels), x.scaled(kPixels),
                                                 width * kPixels, height * kPixels, kPixels, stream);
      }
    }
  }
  return give_way(err_out);
}

bool QwenImage21ModelSlot::run_stage2a_vae_encode(
    const std::vector<std::vector<std::uint8_t>>& resized_refs, const std::vector<int>& rw,
    const std::vector<int>& rh, std::vector<std::vector<std::uint16_t>>& ref_lat_toks_host,
    QwenImage21Timings& tm, std::string* err_out) {
  ref_lat_toks_host.clear();
  if (resized_refs.empty()) return true;

  using namespace kernels::qwen_image;
  cudaStream_t stream = cuda_ref_->stream();
  const auto t0 = std::chrono::steady_clock::now();

  TrtPlanRunner temp_enc;
  auto& vae_enc = resident_vae_enc_.valid() ? resident_vae_enc_ : temp_enc;
  if (!vae_enc.valid()) {
    ScopedGpuIoSuspend io_guard(gpu_yield_);
    if (!vae_enc.load(vae_enc_plan_path_, err_out)) return false;
  }

  ref_lat_toks_host.resize(resized_refs.size());
  for (std::size_t r = 0; r < resized_refs.size(); ++r) {
    const int W = rw[r], H = rh[r];
    const int wl = W / 16, hl = H / 16;
    const std::size_t u8_b = static_cast<std::size_t>(W) * H * 4;
    const std::size_t in_b = u8_b * 4;
    const std::size_t out_b = static_cast<std::size_t>(64) * hl * wl * 4;
    const std::size_t tok_b = static_cast<std::size_t>(hl) * wl * 64 * 2;
    auto& io = work_;
    if (!io.at_least(align_up(u8_b, 256) + align_up(in_b, 256) + align_up(out_b, 256) + align_up(tok_b, 256) + 512, MemKind::Device)) {
      if (err_out) *err_out = "failed to allocate VAE encode I/O slab";
      return false;
    }
    auto* d_u8 = reinterpret_cast<std::uint8_t*>(io.data());
    auto* d_in = reinterpret_cast<float*>(io.data() + align_up(u8_b, 256));
    auto* d_out = reinterpret_cast<float*>(io.data() + align_up(u8_b, 256) + align_up(in_b, 256));
    auto* d_tok = io.data() + align_up(u8_b, 256) + align_up(in_b, 256) + align_up(out_b, 256);
    auto* d_mean = reinterpret_cast<float*>(d_tok + align_up(tok_b, 256));
    auto* d_std = d_mean + 64;
    cudaMemcpyAsync(d_mean, kLatentsMean, sizeof(kLatentsMean), cudaMemcpyHostToDevice, stream);
    cudaMemcpyAsync(d_std, kLatentsStd, sizeof(kLatentsStd), cudaMemcpyHostToDevice, stream);

    cudaMemcpyAsync(d_u8, resized_refs[r].data(), u8_b, cudaMemcpyHostToDevice, stream);
    launch_rgba_u8_to_nchw_f32(d_u8, d_in, H, W, stream);

    // Whole: a seam in what it is shown comes out as a stripe in what is painted.
    if (!give_way(err_out) || !vae_enc.set_input_shape("image", {1, 4, H, W}, err_out) ||
        !vae_enc.set_tensor("image", d_in, err_out) || !vae_enc.set_tensor("latent", d_out, err_out) ||
        !vae_enc.enqueue(stream, err_out)) {
      return false;
    }
    launch_vae_latent_in_f32_to_tokens_bf16(d_out, d_mean, d_std, d_tok, hl, wl, stream);
    ref_lat_toks_host[r].resize(static_cast<std::size_t>(hl) * wl * 64);
    cudaMemcpyAsync(ref_lat_toks_host[r].data(), d_tok, tok_b, cudaMemcpyDeviceToHost, stream);
    if (const cudaError_t ce = cudaStreamSynchronize(stream); ce != cudaSuccess) {
      std::fprintf(stderr, "[glitter-qwen-image] Stage 2a VAE enc sync error: %s (%d)\n",
                   cudaGetErrorString(ce), static_cast<int>(ce));
      std::fflush(stderr);
      if (err_out) *err_out = std::string("Stage 2a VAE enc CUDA error: ") + cudaGetErrorString(ce);
      return false;
    }
  }
  tm.stage2_vae_enc_ms =
      std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
  return true;
}

bool QwenImage21ModelSlot::run_stage2b_dit(
    const std::vector<std::uint16_t>& ctx_bf16_host, int s_ctx,
    const std::vector<std::vector<std::uint16_t>>& ref_lat_toks_host, const std::vector<int>& rw,
    const std::vector<int>& rh, const std::vector<int>& image_slots, int tgt_w, int tgt_h,
    std::uint64_t seed, int steps, std::vector<float>& denoised_z_chw_host, QwenImage21Timings& tm,
    std::string* err_out) {
  using namespace kernels::qwen_image;
  cudaStream_t stream = cuda_ref_->stream();

  // 1. Stream Stage 2 DiT (5.30 GiB) from NVMe (or reuse resident slab)
  const auto t_ld0 = std::chrono::steady_clock::now();
  MemorySlab temp_dit_slab;
  const std::byte* base = nullptr;
  if (!staged_nvme_ && resident_dit_slab_.valid()) {
    base = resident_dit_slab_.data();
  } else {
    if (!temp_dit_slab.allocate(dit_glit_.payload_bytes(), MemKind::Device)) {
      if (err_out) *err_out = "qwen_image Stage 2 failed to allocate 5.3 GiB DiT slab";
      return false;
    }
    {
      ScopedGpuIoSuspend io_guard(gpu_yield_);
      if (!dit_glit_.load_payload_into(temp_dit_slab.data(), true, err_out)) return false;
    }
    base = temp_dit_slab.data();
  }
  tm.stage2_load_ms =
      std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t_ld0).count();

  auto get_ptr = [&](const std::string& nm) -> const void* {
    const auto* tv = dit_glit_.find(nm);
    return tv ? static_cast<const void*>(base + tv->rel_offset) : nullptr;
  };
  auto get_lin = [&](const std::string& prefix, int n, int k) -> MixedLin {
    MixedLin ml{};
    ml.n = n;
    ml.k = k;
    const auto* tw = dit_glit_.find(prefix + ".weight");
    const auto* ts = dit_glit_.find(prefix + ".weight_scale");
    if (tw) {
      ml.w = base + tw->rel_offset;
      ml.is_nvfp4 = (tw->dtype == DType::NVFP4_E2M1 && ts != nullptr);
      ml.scale2 = tw->tensor_scale;
    }
    if (ts) ml.sf = reinterpret_cast<const std::uint8_t*>(base + ts->rel_offset);
    return ml;
  };

  const auto t_dit0 = std::chrono::steady_clock::now();
  const int th = tgt_h / 16;
  const int tw = tgt_w / 16;
  const int tgt_n = th * tw;
  const std::size_t n_refs = ref_lat_toks_host.size();

  // Build sequence segment plan, RoPE 3D IDs, and Step-0 block-causal masks
  std::vector<int> bounds;
  bounds.push_back(0);
  for (std::size_t r = 0; r < n_refs; ++r) {
    bounds.push_back(r < image_slots.size() ? image_slots[r] : s_ctx);
  }
  bounds.push_back(s_ctx);

  struct CopySeg {
    bool is_txt{true};
    int txt_start{0};
    int txt_len{0};
    int ref_idx{-1};  // -1 = target
    int dst_off{0};
    int len{0};
  };
  std::vector<CopySeg> layout;
  std::vector<std::array<float, 3>> rope_ids;
  std::vector<std::int32_t> seg_end_h;
  std::vector<std::uint8_t> seg_causal_h;

  int pos = 0;
  int total_len = 0;
  for (std::size_t seg_i = 0; seg_i <= n_refs; ++seg_i) {
    const int s0 = bounds[seg_i];
    const int s1 = bounds[seg_i + 1];
    const int tn = std::max(0, s1 - s0);
    if (tn > 0) {
      layout.push_back(CopySeg{true, s0, tn, -1, total_len, tn});
      for (int j = 0; j < tn; ++j) {
        const float p = static_cast<float>(pos + j);
        rope_ids.push_back({p, p, p});
        seg_end_h.push_back(total_len + tn);
        seg_causal_h.push_back(1u);
      }
      pos += tn;
      total_len += tn;
    }
    const int ih = (seg_i < n_refs) ? (rh[seg_i] / 16) : th;
    const int iw = (seg_i < n_refs) ? (rw[seg_i] / 16) : tw;
    const int in_tok = ih * iw;
    layout.push_back(CopySeg{false, 0, 0, (seg_i < n_refs) ? static_cast<int>(seg_i) : -1,
                             total_len, in_tok});
    const float h_shift = static_cast<float>(ih - ih / 2) - 0.5f * static_cast<float>((ih & 1) - (th & 1));
    const float w_shift = static_cast<float>(iw - iw / 2) - 0.5f * static_cast<float>((iw & 1) - (tw & 1));
    for (int r = 0; r < ih; ++r) {
      for (int c = 0; c < iw; ++c) {
        rope_ids.push_back({static_cast<float>(pos), static_cast<float>(r) - h_shift,
                            static_cast<float>(c) - w_shift});
        seg_end_h.push_back(total_len + in_tok);
        seg_causal_h.push_back(0u);
      }
    }
    pos += std::max(ih, iw);
    total_len += in_tok;
  }

  const int prefix_len = total_len - tgt_n;
  std::vector<float> rope_cos_h, rope_sin_h;
  build_dit_rope_3d_interleaved(rope_ids, rope_cos_h, rope_sin_h);

  // Allocate DiT workspace + 32-block prefix KV cache (when prefix_len > 0!)
  constexpr int kH = 4096;
  constexpr int kI = 12288;
  const int m_pad = (total_len + 127) & ~127;
  const std::size_t kv_pref_layer_b = static_cast<std::size_t>(prefix_len) * kH * 2;
  auto& dit_ws = work_;
  if (!dit_ws.at_least(dit_work_bytes(tgt_n, total_len, s_ctx), MemKind::Device)) {
    if (err_out) *err_out = "failed to allocate Stage 2 DiT workspace";
    return false;
  }
  tm.peak_gpu_bytes = std::max(tm.peak_gpu_bytes, dit_glit_.payload_bytes() + dit_ws.size_bytes());

  std::size_t off = 0;
  auto alloc = [&](std::size_t b) -> void* {
    if (b == 0) return nullptr;
    void* p = dit_ws.data() + off;
    off += align_up(b, 256);
    return p;
  };
  void* d_ctx_in = alloc(static_cast<std::size_t>(std::max(s_ctx, 1)) * kH * 2);
  void* d_txt_n = alloc(static_cast<std::size_t>(std::max(s_ctx, 1)) * kH * 2);
  void* d_txt_h = alloc(static_cast<std::size_t>(std::max(s_ctx, 1)) * kH * 2);
  auto* d_x_f32 = static_cast<float*>(alloc(static_cast<std::size_t>(tgt_n) * 64 * 4));
  void* d_x_bf16 = alloc(static_cast<std::size_t>(tgt_n) * 64 * 2);
  void* d_vel_bf16 = alloc(static_cast<std::size_t>(tgt_n) * 64 * 2);
  void* d_h = alloc(static_cast<std::size_t>(total_len) * kH * 2);
  void* d_h_prefix = alloc(static_cast<std::size_t>(total_len) * kH * 2);
  void* d_norm = alloc(static_cast<std::size_t>(total_len) * kH * 2);
  void* d_q = alloc(static_cast<std::size_t>(total_len) * kH * 2);
  void* d_k = alloc(static_cast<std::size_t>(total_len) * kH * 2);
  void* d_v = alloc(static_cast<std::size_t>(total_len) * kH * 2);
  void* d_attn = alloc(static_cast<std::size_t>(total_len) * kH * 2);
  void* d_gate_up = alloc(static_cast<std::size_t>(total_len) * (2 * kI) * 2);
  void* d_swiglu = alloc(static_cast<std::size_t>(total_len) * kI * 2);
  auto* d_fp4 = static_cast<std::uint8_t*>(alloc(static_cast<std::size_t>(m_pad) * (kI / 2)));
  auto* d_sf = static_cast<std::uint8_t*>(alloc(static_cast<std::size_t>(m_pad) * (kI / 16)));
  auto* d_cos = static_cast<float*>(alloc(static_cast<std::size_t>(total_len) * 64 * 4));
  auto* d_sin = static_cast<float*>(alloc(static_cast<std::size_t>(total_len) * 64 * 4));
  auto* d_seg_end = static_cast<std::int32_t*>(alloc(static_cast<std::size_t>(total_len) * 4));
  auto* d_seg_causal = static_cast<std::uint8_t*>(alloc(static_cast<std::size_t>(total_len) * 4));
  void* d_sin_t = alloc(256 * 2 * 2);
  void* d_temb1 = alloc(kH * 2 * 2);
  void* d_temb_act = alloc(kH * 2 * 2);
  void* d_temb = alloc(kH * 2 * 2);
  void* d_out_sc = alloc(kH * 2 * 2);
  void* d_mod = alloc(16384 * 2 * 2);
  auto* d_z_chw = static_cast<float*>(alloc(static_cast<std::size_t>(tgt_n) * 64 * 4));
  auto* d_mean = static_cast<float*>(alloc(256));
  auto* d_std = static_cast<float*>(alloc(256));
  std::uint8_t* d_pref_kv =
      (prefix_len > 0) ? static_cast<std::uint8_t*>(alloc(kv_pref_layer_b * 64)) : nullptr;

  cudaMemcpyAsync(d_cos, rope_cos_h.data(), rope_cos_h.size() * 4, cudaMemcpyHostToDevice, stream);
  cudaMemcpyAsync(d_sin, rope_sin_h.data(), rope_sin_h.size() * 4, cudaMemcpyHostToDevice, stream);
  cudaMemcpyAsync(d_seg_end, seg_end_h.data(), seg_end_h.size() * 4, cudaMemcpyHostToDevice, stream);
  cudaMemcpyAsync(d_seg_causal, seg_causal_h.data(), seg_causal_h.size(), cudaMemcpyHostToDevice, stream);
  cudaMemcpyAsync(d_mean, kLatentsMean, sizeof(kLatentsMean), cudaMemcpyHostToDevice, stream);
  cudaMemcpyAsync(d_std, kLatentsStd, sizeof(kLatentsStd), cudaMemcpyHostToDevice, stream);

  // Project text context ONCE (`txt_in`: ZeroCenteredRMSNorm -> in_layer -> GELU(tanh) -> out_layer)
  if (s_ctx > 0) {
    cudaMemcpyAsync(d_ctx_in, ctx_bf16_host.data(), ctx_bf16_host.size() * 2,
                    cudaMemcpyHostToDevice, stream);
    launch_rmsnorm_bf16(d_ctx_in, get_ptr("txt_in.text_norm.weight"), d_txt_n, s_ctx, kH, 1e-6f,
                        /*zero_centered=*/true, stream);
    if (!gemm_bf16_tn(d_txt_n, get_ptr("txt_in.in_layer.weight"), d_txt_h, s_ctx, kH, kH, stream)) {
      return false;
    }
    launch_gelu_tanh_bf16(d_txt_h, d_txt_n, s_ctx * kH, stream);
    if (!gemm_bf16_tn(d_txt_n, get_ptr("txt_in.out_layer.weight"), d_txt_h, s_ctx, kH, kH, stream)) {
      return false;
    }
  }

  // Assemble static prefix hidden states (`d_h_prefix[:prefix_len]`) ONCE!
  const void* img_in_w = get_ptr("img_in.weight");
  for (const auto& cs : layout) {
    if (cs.is_txt) {
      cudaMemcpyAsync(static_cast<std::uint8_t*>(d_h_prefix) + static_cast<std::size_t>(cs.dst_off) * kH * 2,
                      static_cast<const std::uint8_t*>(d_txt_h) + static_cast<std::size_t>(cs.txt_start) * kH * 2,
                      static_cast<std::size_t>(cs.len) * kH * 2, cudaMemcpyDeviceToDevice, stream);
    } else if (cs.ref_idx >= 0) {
      const auto& rlat = ref_lat_toks_host[cs.ref_idx];
      cudaMemcpyAsync(d_q, rlat.data(), rlat.size() * 2, cudaMemcpyHostToDevice, stream);
      void* dst_h = static_cast<std::uint8_t*>(d_h_prefix) + static_cast<std::size_t>(cs.dst_off) * kH * 2;
      if (!gemm_bf16_tn(d_q, img_in_w, dst_h, cs.len, kH, 64, stream)) return false;
      cudaStreamSynchronize(stream);
    }
  }

  // Initialize deterministic Gaussian noise x ~ N(0, 1) [tgt_n, 64]
  std::mt19937_64 rng(seed);
  std::normal_distribution<float> nd(0.0f, 1.0f);
  std::vector<float> x_init_f32(static_cast<std::size_t>(tgt_n) * 64);
  std::vector<std::uint16_t> x_init_bf16(static_cast<std::size_t>(tgt_n) * 64);
  for (std::size_t i = 0; i < x_init_f32.size(); ++i) {
    const float v = nd(rng);
    x_init_f32[i] = v;
    x_init_bf16[i] = float_to_bf16(v);
  }
  cudaMemcpyAsync(d_x_f32, x_init_f32.data(), x_init_f32.size() * 4, cudaMemcpyHostToDevice, stream);
  cudaMemcpyAsync(d_x_bf16, x_init_bf16.data(), x_init_bf16.size() * 2, cudaMemcpyHostToDevice, stream);

  const auto sigmas = turbo_sigmas(steps);
  const int n_steps = static_cast<int>(sigmas.size()) - 1;
  double sin_freqs[128];
  for (int i = 0; i < 128; ++i) {
    sin_freqs[i] = std::exp(-std::log(10000.0) * static_cast<double>(i) / 128.0);
  }

  // Preload block weight descriptors
  struct DitBlk {
    const void* nq{nullptr};
    const void* nk{nullptr};
    MixedLin q, k, v, o, gu, out;
  };
  std::vector<DitBlk> blks(32);
  for (int b = 0; b < 32; ++b) {
    const std::string bp = "transformer_blocks." + std::to_string(b);
    blks[b].nq = get_ptr(bp + ".attn.norm_q.weight");
    blks[b].nk = get_ptr(bp + ".attn.norm_k.weight");
    blks[b].q = get_lin(bp + ".attn.to_q", kH, kH);
    blks[b].k = get_lin(bp + ".attn.to_k", kH, kH);
    blks[b].v = get_lin(bp + ".attn.to_v", kH, kH);
    blks[b].o = get_lin(bp + ".attn.to_out.0", kH, kH);
    blks[b].gu = get_lin(bp + ".img_mlp.gate_up", 2 * kI, kH);
    blks[b].out = get_lin(bp + ".img_mlp.out", kH, kI);
  }

  const void* t_lin1 = get_ptr("time_text_embed.timestep_embedder.linear_1.weight");
  const void* t_lin2 = get_ptr("time_text_embed.timestep_embedder.linear_2.weight");
  const void* mod_w = get_ptr("modulation.1.weight");
  const void* norm_out_w = get_ptr("norm_out.linear.weight");
  const void* proj_out_w = get_ptr("proj_out.weight");

  // 8-step Euler CFG=1 denoising loop with Step-0 Prefix KV Cache + Steps 1..7 Target-Only Pass!
  for (int s = 0; s < n_steps; ++s) {
    const float sigma = sigmas[s];
    const float sigma_next = sigmas[s + 1];
    const float t_rnd = round_to_bf16_f32(round_to_bf16_f32(sigma * 1000.0f) / 1000.0f);

    // Sinusoidal timestep embedding [2, 256] BF16: row 0 = t_rnd (target), row 1 = 0.0 (prefix)
    std::uint16_t sin_h[2 * 256];
    const float t_vals[2] = {t_rnd * 1000.0f, 0.0f};
    for (int r = 0; r < 2; ++r) {
      for (int i = 0; i < 128; ++i) {
        const double ang = static_cast<double>(t_vals[r]) * sin_freqs[i];
        sin_h[r * 256 + i] = float_to_bf16(static_cast<float>(std::cos(ang)));
        sin_h[r * 256 + 128 + i] = float_to_bf16(static_cast<float>(std::sin(ang)));
      }
    }
    cudaMemcpyAsync(d_sin_t, sin_h, sizeof(sin_h), cudaMemcpyHostToDevice, stream);
    if (!gemm_bf16_tn(d_sin_t, t_lin1, d_temb1, 2, kH, 256, stream)) return false;
    launch_silu_bf16(d_temb1, d_temb_act, 2 * kH, stream);
    if (!gemm_bf16_tn(d_temb_act, t_lin2, d_temb, 2, kH, kH, stream)) return false;
    launch_silu_bf16(d_temb, d_temb_act, 2 * kH, stream);
    if (!gemm_bf16_tn(d_temb_act, mod_w, d_mod, 2, 16384, kH, stream)) return false;

    // d_mod row 0 (target) and row 1 (prefix), each [scale1(4096), gate1(4096), scale2(4096), gate2(4096)]
    auto* mod_b = static_cast<std::uint8_t*>(d_mod);
    const std::size_t ch_b = static_cast<std::size_t>(kH) * 2;
    const std::size_t row_b = 4 * ch_b;
    void* sc1_tgt = mod_b + 0 * ch_b;
    void* g1_tgt = mod_b + 1 * ch_b;
    void* sc2_tgt = mod_b + 2 * ch_b;
    void* g2_tgt = mod_b + 3 * ch_b;
    void* sc1_pre = mod_b + row_b + 0 * ch_b;
    void* g1_pre = mod_b + row_b + 1 * ch_b;
    void* sc2_pre = mod_b + row_b + 2 * ch_b;
    void* g2_pre = mod_b + row_b + 3 * ch_b;
    launch_tanh_inplace_bf16(g1_tgt, kH, stream);
    launch_tanh_inplace_bf16(g2_tgt, kH, stream);
    launch_tanh_inplace_bf16(g1_pre, kH, stream);
    launch_tanh_inplace_bf16(g2_pre, kH, stream);

    const bool use_cache = (s > 0 && prefix_len > 0 && d_pref_kv != nullptr);
    const int cur_len = use_cache ? tgt_n : total_len;
    const int cur_pref = use_cache ? 0 : prefix_len;
    const float* cur_cos = use_cache ? (d_cos + static_cast<std::size_t>(prefix_len) * 64) : d_cos;
    const float* cur_sin = use_cache ? (d_sin + static_cast<std::size_t>(prefix_len) * 64) : d_sin;

    // Build step input tokens: full `[prefix, img_in(x)]` on Step 0, ONLY `img_in(x)` on Steps 1..7!
    if (!use_cache) {
      if (prefix_len > 0) {
        cudaMemcpyAsync(d_h, d_h_prefix, static_cast<std::size_t>(prefix_len) * kH * 2,
                        cudaMemcpyDeviceToDevice, stream);
      }
      void* tgt_dst = static_cast<std::uint8_t*>(d_h) + static_cast<std::size_t>(prefix_len) * kH * 2;
      if (!gemm_bf16_tn(d_x_bf16, img_in_w, tgt_dst, tgt_n, kH, 64, stream)) return false;
    } else {
      if (!gemm_bf16_tn(d_x_bf16, img_in_w, d_h, tgt_n, kH, 64, stream)) return false;
    }

    for (int b = 0; b < 32; ++b) {
      if (!give_way(err_out)) return false;
      const auto& blk = blks[b];

      // 1. Modulated LN + QKV
      launch_dit_adaln_scale_bf16(d_h, sc1_pre, sc1_tgt, d_norm, cur_len, cur_pref, kH, 1e-6f,
                                  stream);
      const std::uint8_t* p_fp4 = nullptr;
      const std::uint8_t* p_sf = nullptr;
      if (blk.q.is_nvfp4 || blk.k.is_nvfp4 || blk.v.is_nvfp4) {
        launch_quantize_bf16_to_nvfp4_swizzled(d_norm, d_fp4, d_sf, cur_len, kH, stream);
        p_fp4 = d_fp4;
        p_sf = d_sf;
      }
      void* k_dst = use_cache ? (static_cast<std::uint8_t*>(d_k) + kv_pref_layer_b) : d_k;
      void* v_dst = use_cache ? (static_cast<std::uint8_t*>(d_v) + kv_pref_layer_b) : d_v;
      if (!run_mixed_lin(d_norm, p_fp4, p_sf, blk.q, d_q, cur_len, d_fp4, d_sf, stream) ||
          !run_mixed_lin(d_norm, p_fp4, p_sf, blk.k, k_dst, cur_len, d_fp4, d_sf, stream) ||
          !run_mixed_lin(d_norm, p_fp4, p_sf, blk.v, v_dst, cur_len, d_fp4, d_sf, stream)) {
        if (err_out) *err_out = "Stage 2 DiT QKV failed at block " + std::to_string(b);
        return false;
      }

      launch_dit_qk_norm_rope_interleaved_bf16(d_q, k_dst, blk.nq, blk.nk, cur_cos, cur_sin,
                                               cur_len, 32, 128, 1e-6f, stream);

      if (s == 0 && prefix_len > 0 && d_pref_kv != nullptr) {
        // Save K/V prefix slice for Steps 1..7!
        std::uint8_t* kc = d_pref_kv + static_cast<std::size_t>(2 * b + 0) * kv_pref_layer_b;
        std::uint8_t* vc = d_pref_kv + static_cast<std::size_t>(2 * b + 1) * kv_pref_layer_b;
        cudaMemcpyAsync(kc, d_k, kv_pref_layer_b, cudaMemcpyDeviceToDevice, stream);
        cudaMemcpyAsync(vc, d_v, kv_pref_layer_b, cudaMemcpyDeviceToDevice, stream);
        launch_flash_attn_bf16(d_q, d_k, d_v, d_attn, total_len, total_len, 32, 32, 128, false,
                               d_seg_end, d_seg_causal, stream);
      } else if (use_cache) {
        const std::uint8_t* kc = d_pref_kv + static_cast<std::size_t>(2 * b + 0) * kv_pref_layer_b;
        const std::uint8_t* vc = d_pref_kv + static_cast<std::size_t>(2 * b + 1) * kv_pref_layer_b;
        cudaMemcpyAsync(d_k, kc, kv_pref_layer_b, cudaMemcpyDeviceToDevice, stream);
        cudaMemcpyAsync(d_v, vc, kv_pref_layer_b, cudaMemcpyDeviceToDevice, stream);
        launch_flash_attn_bf16(d_q, d_k, d_v, d_attn, tgt_n, total_len, 32, 32, 128, false,
                               nullptr, nullptr, stream);
      } else {
        launch_flash_attn_bf16(d_q, d_k, d_v, d_attn, total_len, total_len, 32, 32, 128, false,
                               d_seg_end, d_seg_causal, stream);
      }

      if (!run_mixed_lin(d_attn, nullptr, nullptr, blk.o, d_norm, cur_len, d_fp4, d_sf, stream)) {
        return false;
      }
      launch_dit_gated_residual_bf16(d_h, d_norm, g1_pre, g1_tgt, d_h, cur_len, cur_pref, kH,
                                     stream);

      // 2. Modulated LN + SwiGLU MLP
      launch_dit_adaln_scale_bf16(d_h, sc2_pre, sc2_tgt, d_norm, cur_len, cur_pref, kH, 1e-6f,
                                  stream);
      if (!run_mixed_lin(d_norm, nullptr, nullptr, blk.gu, d_gate_up, cur_len, d_fp4, d_sf,
                         stream)) {
        return false;
      }
      launch_swiglu_fused_bf16(d_gate_up, d_swiglu, cur_len, kI, stream);
      if (!run_mixed_lin(d_swiglu, nullptr, nullptr, blk.out, d_norm, cur_len, d_fp4, d_sf,
                         stream)) {
        return false;
      }
      launch_dit_gated_residual_bf16(d_h, d_norm, g2_pre, g2_tgt, d_h, cur_len, cur_pref, kH,
                                     stream);
    }

    // LastLayer (target rows only!) -> proj_out -> Euler step
    if (!gemm_bf16_tn(d_temb_act, norm_out_w, d_out_sc, 1, kH, kH, stream)) return false;
    const void* tgt_h_ptr =
        use_cache ? d_h : (static_cast<const std::uint8_t*>(d_h) + static_cast<std::size_t>(prefix_len) * kH * 2);
    launch_dit_adaln_scale_bf16(tgt_h_ptr, nullptr, d_out_sc, d_norm, tgt_n, 0, kH, 1e-6f, stream);
    if (!gemm_bf16_tn(d_norm, proj_out_w, d_vel_bf16, tgt_n, 64, kH, stream)) return false;

    const float dt = sigma_next - sigma;
    launch_euler_step_f32_vel_bf16(d_x_f32, d_vel_bf16, d_x_bf16, tgt_n * 64, dt, stream);
  }

  // Unnormalize denoised latent to [1, 64, th, tw] F32 on host so DiT slab frees BEFORE VAE decode!
  launch_vae_latent_out_f32_to_chw_f32(d_x_f32, d_mean, d_std, d_z_chw, th, tw, stream);
  denoised_z_chw_host.resize(static_cast<std::size_t>(64) * th * tw);
  cudaMemcpyAsync(denoised_z_chw_host.data(), d_z_chw, denoised_z_chw_host.size() * 4,
                  cudaMemcpyDeviceToHost, stream);
  if (const cudaError_t ce = cudaStreamSynchronize(stream); ce != cudaSuccess) {
    std::fprintf(stderr, "[glitter-qwen-image] Stage 2b DiT sync error: %s (%d)\n",
                 cudaGetErrorString(ce), static_cast<int>(ce));
    std::fflush(stderr);
    if (err_out) *err_out = std::string("Stage 2b DiT CUDA error: ") + cudaGetErrorString(ce);
    return false;
  }

  tm.stage2_dit_ms =
      std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t_dit0).count();
  return true;
}

bool QwenImage21ModelSlot::run_stage3_vae_decode(const std::vector<float>& denoised_z_chw_host,
                                                 int tgt_w, int tgt_h,
                                                 std::vector<std::uint8_t>& out_rgba,
                                                 QwenImage21Timings& tm, std::string* err_out) {
  using namespace kernels::qwen_image;
  cudaStream_t stream = cuda_ref_->stream();
  const auto t0 = std::chrono::steady_clock::now();

  TrtPlanRunner temp_dec;
  auto& vae_dec = resident_vae_dec_.valid() ? resident_vae_dec_ : temp_dec;
  if (!vae_dec.valid()) {
    ScopedGpuIoSuspend io_guard(gpu_yield_);
    if (!vae_dec.load(vae_dec_plan_path_, err_out)) return false;
  }

  const int th = tgt_h / 16;
  const int tw = tgt_w / 16;
  const std::size_t z_b = static_cast<std::size_t>(64) * th * tw * 4;
  const std::size_t img_f32_b = static_cast<std::size_t>(4) * tgt_h * tgt_w * 4;
  const std::size_t img_u8_b = static_cast<std::size_t>(4) * tgt_h * tgt_w;
  auto& io = work_;
  if (!io.at_least(align_up(z_b, 256) + align_up(img_f32_b, 256) + align_up(img_u8_b, 256), MemKind::Device)) {
    if (err_out) *err_out = "failed to allocate VAE decode I/O slab";
    return false;
  }
  auto* d_z = reinterpret_cast<float*>(io.data());
  auto* d_img_f32 = reinterpret_cast<float*>(io.data() + align_up(z_b, 256));
  auto* d_img_u8 =
      reinterpret_cast<std::uint8_t*>(io.data() + align_up(z_b, 256) + align_up(img_f32_b, 256));

  cudaMemcpyAsync(d_z, denoised_z_chw_host.data(), z_b, cudaMemcpyHostToDevice, stream);
  if (!decode(vae_dec, d_z, d_img_f32, th, tw, err_out)) return false;
  launch_nchw_f32_to_rgba_u8(d_img_f32, d_img_u8, tgt_h, tgt_w, stream);
  out_rgba.resize(img_u8_b);
  cudaMemcpyAsync(out_rgba.data(), d_img_u8, img_u8_b, cudaMemcpyDeviceToHost, stream);
  if (const cudaError_t ce = cudaStreamSynchronize(stream); ce != cudaSuccess) {
    std::fprintf(stderr, "[glitter-qwen-image] Stage 3 VAE decode sync error: %s (%d)\n",
                 cudaGetErrorString(ce), static_cast<int>(ce));
    std::fflush(stderr);
    if (err_out) *err_out = std::string("Stage 3 VAE decode CUDA error: ") + cudaGetErrorString(ce);
    return false;
  }

  tm.stage3_vae_dec_ms =
      std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
  return true;
}

#endif  // GLITTER_HAS_CUDA

bool QwenImage21ModelSlot::run(const QwenImage21Request& req, std::vector<std::uint8_t>& out_rgba,
                               int& out_w, int& out_h, QwenImage21Timings* timings_out,
                               std::string* err_out) {
#if !GLITTER_HAS_CUDA
  (void)req;
  (void)out_rgba;
  (void)out_w;
  (void)out_h;
  (void)timings_out;
  if (err_out) *err_out = "Qwen-Image-2.1-Turbo execution requires CUDA";
  return false;
#else
  if (!cuda_ref_ || !cuda_ref_->ready()) {
    if (err_out) *err_out = "Qwen-Image-2.1-Turbo requires initialized CudaContext";
    return false;
  }
  (void)cudaSetDevice(cuda_ref_->info().ordinal);
  if (const cudaError_t pre = cudaGetLastError(); pre != cudaSuccess) {
    std::fprintf(stderr, "[glitter-qwen-image] cleared pre-existing CUDA error on entry: %s (%d)\n",
                 cudaGetErrorString(pre), static_cast<int>(pre));
    std::fflush(stderr);
  }
  const auto t_all0 = std::chrono::steady_clock::now();
  QwenImage21Timings tm{};
  struct Tidy {
    QwenImage21ModelSlot& m;
    ~Tidy() {
      if (!m.staged_nvme_) return;
      m.work_.release();
      m.side_.release();
    }
  } const tidy{*this};

  // Resize reference images (multiples of 32) and resolve target output dimensions
  int tgt_w = std::max(256, (req.width / 16) * 16);
  int tgt_h = std::max(256, (req.height / 16) * 16);
  const int ref_res = (req.ref_resolution > 0) ? req.ref_resolution : std::max(tgt_w, tgt_h);

  std::vector<std::vector<std::uint8_t>> resized_refs(req.ref_rgba.size());
  std::vector<int> rw(req.ref_rgba.size(), 0);
  std::vector<int> rh(req.ref_rgba.size(), 0);
  for (std::size_t r = 0; r < req.ref_rgba.size(); ++r) {
    compute_edit_resize(req.ref_w[r], req.ref_h[r], ref_res, rw[r], rh[r]);
    resize_rgba_bilinear(req.ref_rgba[r].data(), req.ref_w[r], req.ref_h[r], rw[r], rh[r],
                         resized_refs[r]);
    if (r == 0 && req.ref_resolution > 0) {
      tgt_w = rw[0];
      tgt_h = rh[0];
    }
  }
  out_w = tgt_w;
  out_h = tgt_h;

  // Stage 1: Qwen3-VL-8B ViT + 36L LLM -> compact context on host, then 100% GPU RAM freed!
  std::vector<std::uint16_t> ctx_bf16;
  int s_ctx = 0;
  std::vector<int> image_slots;
  if (!run_stage1_encoder(req, resized_refs, rw, rh, ctx_bf16, s_ctx, image_slots, tm, err_out)) {
    return false;
  }

  // Stage 2a: TRT VAE Encode for reference images -> compact latents on host, then VAE freed!
  std::vector<std::vector<std::uint16_t>> ref_lat_toks;
  if (!run_stage2a_vae_encode(resized_refs, rw, rh, ref_lat_toks, tm, err_out)) {
    return false;
  }

  // Stage 2b: 32L DiT Euler CFG=1 with prefix KV cache -> denoised latent on host, then DiT freed!
  std::vector<float> denoised_z;
  if (!run_stage2b_dit(ctx_bf16, s_ctx, ref_lat_toks, rw, rh, image_slots, tgt_w, tgt_h, req.seed, req.steps,
                       denoised_z, tm, err_out)) {
    return false;
  }

  // Stage 3: TRT VAE Decode -> RGBA8 image, then VAE freed!
  if (!run_stage3_vae_decode(denoised_z, tgt_w, tgt_h, out_rgba, tm, err_out)) {
    return false;
  }

  tm.total_ms =
      std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t_all0).count();
  ++runs_completed_;
  last_timings_ = tm;
  if (timings_out) *timings_out = tm;
  return true;
#endif
}

std::size_t QwenImage21ModelSlot::dit_work_bytes(int tgt_n, int total_len, int s_ctx) {
  constexpr std::size_t kH = 4096, kI = 12288;
  const std::size_t target = tgt_n, total = total_len, words = std::max(s_ctx, 1);
  const std::size_t m_pad = (total + 127) & ~std::size_t{127};
  return align_up(words * kH * 2, 256) * 3 +               // ctx_in, txt_n, txt_h
         align_up(target * 64 * 4, 256) +                  // x_f32
         align_up(target * 64 * 2, 256) * 2 +              // x_bf16, vel_bf16
         align_up(total * kH * 2, 256) * 7 +               // h, h_pref_base, norm, q, k, v, attn
         align_up(total * (2 * kI) * 2, 256) +             // gate_up
         align_up(total * kI * 2, 256) +                   // swiglu_out
         align_up(m_pad * (kI / 2), 256) +                 // act_fp4
         align_up(m_pad * (kI / 16), 256) +                // act_sf
         align_up(total * 64 * 4, 256) * 2 +               // cos, sin
         align_up(total * 4, 256) * 2 +                    // seg_end, seg_causal
         align_up(256 * 2 * 2, 256) +                      // sin_t [2, 256]
         align_up(kH * 2 * 2, 256) * 4 +                   // temb1, temb_act, temb, out_sc
         align_up(16384 * 2 * 2, 256) +                    // mod [2, 16384]
         align_up(target * 64 * 4, 256) +                  // z_chw_out
         align_up(512, 256) +                              // mean_std
         align_up((total - target) * kH * 2 * 64, 256);    // 32*(K+V) prefix cache!
}

}  // namespace glitter
