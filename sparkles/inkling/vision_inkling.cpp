// SPDX-License-Identifier: Apache-2.0
#include "vision_inkling.hpp"

#include <dlfcn.h>
#include <setjmp.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdio>
#include <cstring>

#if GLITTER_HAS_ZLIB
#include <zlib.h>
#endif

#if GLITTER_HAS_JPEG
#include <jpeglib.h>
#endif

#if GLITTER_HAS_CUDA
#include <cuda_runtime.h>
#endif

namespace glitter::inkling {

namespace {

inline std::size_t align256(std::size_t v) noexcept { return (v + 255u) & ~std::size_t(255u); }

inline std::uint64_t fnv1a_64(const std::uint8_t* data, std::size_t len) noexcept {
  std::uint64_t h = 14695981039346656037ull;
  for (std::size_t i = 0; i < len; ++i) {
    h ^= static_cast<std::uint64_t>(data[i]);
    h *= 1099511628211ull;
  }
  return h;
}

inline std::uint32_t read_be32(const std::uint8_t* p) noexcept {
  return (static_cast<std::uint32_t>(p[0]) << 24) | (static_cast<std::uint32_t>(p[1]) << 16) |
         (static_cast<std::uint32_t>(p[2]) << 8) | static_cast<std::uint32_t>(p[3]);
}

bool decode_base64(std::string_view input, std::vector<std::uint8_t>& out, std::size_t max_bytes,
                   std::string* err_out) {
  static constexpr std::array<std::int8_t, 256> kDec = []() {
    std::array<std::int8_t, 256> t{};
    t.fill(-1);
    for (int i = 'A'; i <= 'Z'; ++i) t[i] = static_cast<std::int8_t>(i - 'A');
    for (int i = 'a'; i <= 'z'; ++i) t[i] = static_cast<std::int8_t>(26 + i - 'a');
    for (int i = '0'; i <= '9'; ++i) t[i] = static_cast<std::int8_t>(52 + i - '0');
    t['+'] = 62;
    t['/'] = 63;
    return t;
  }();

  std::string clean;
  clean.reserve(input.size());
  for (char ch : input) {
    if (ch == ' ' || ch == '\n' || ch == '\r' || ch == '\t') continue;
    clean.push_back(ch);
  }
  if (clean.empty() || (clean.size() & 3u) != 0) {
    if (err_out) *err_out = "invalid base64 length";
    return false;
  }
  std::size_t pad = 0;
  if (clean.back() == '=') ++pad;
  if (clean.size() >= 2 && clean[clean.size() - 2] == '=') ++pad;
  const std::size_t est = (clean.size() / 4u) * 3u - pad;
  if (est > max_bytes) {
    if (err_out) *err_out = "image exceeds max byte limit";
    return false;
  }
  out.clear();
  out.reserve(est);
  for (std::size_t i = 0; i < clean.size(); i += 4u) {
    const std::uint8_t c0 = static_cast<std::uint8_t>(clean[i]);
    const std::uint8_t c1 = static_cast<std::uint8_t>(clean[i + 1]);
    const std::uint8_t c2 = static_cast<std::uint8_t>(clean[i + 2]);
    const std::uint8_t c3 = static_cast<std::uint8_t>(clean[i + 3]);
    const int v0 = kDec[c0], v1 = kDec[c1];
    if (v0 < 0 || v1 < 0) {
      if (err_out) *err_out = "invalid base64 character";
      return false;
    }
    const bool p2 = (c2 == '=');
    const bool p3 = (c3 == '=');
    const int v2 = p2 ? 0 : kDec[c2];
    const int v3 = p3 ? 0 : kDec[c3];
    if (v2 < 0 || v3 < 0) {
      if (err_out) *err_out = "invalid base64 character";
      return false;
    }
    const std::uint32_t tri = (static_cast<std::uint32_t>(v0) << 18) |
                              (static_cast<std::uint32_t>(v1) << 12) |
                              (static_cast<std::uint32_t>(v2) << 6) |
                              static_cast<std::uint32_t>(v3);
    out.push_back(static_cast<std::uint8_t>((tri >> 16) & 0xFFu));
    if (!p2) out.push_back(static_cast<std::uint8_t>((tri >> 8) & 0xFFu));
    if (!p3) out.push_back(static_cast<std::uint8_t>(tri & 0xFFu));
  }
  return true;
}

#if GLITTER_HAS_JPEG
struct InkJpegErrMgr {
  jpeg_error_mgr pub;
  jmp_buf jb;
};

static void ink_jpeg_err_exit(j_common_ptr cinfo) {
  auto* mgr = reinterpret_cast<InkJpegErrMgr*>(cinfo->err);
  longjmp(mgr->jb, 1);
}

static void ink_jpeg_msg_noop(j_common_ptr) {}

bool decode_jpeg_rgb(const std::uint8_t* data, std::size_t len, std::uint64_t max_pixels,
                     std::uint32_t& out_w, std::uint32_t& out_h, std::vector<std::uint8_t>& rgb_out,
                     std::string* err_out) {
  jpeg_decompress_struct cinfo{};
  InkJpegErrMgr jerr{};
  cinfo.err = jpeg_std_error(&jerr.pub);
  jerr.pub.error_exit = ink_jpeg_err_exit;
  jerr.pub.output_message = ink_jpeg_msg_noop;
  if (setjmp(jerr.jb)) {
    jpeg_destroy_decompress(&cinfo);
    if (err_out) *err_out = "JPEG decode failed";
    return false;
  }
  jpeg_create_decompress(&cinfo);
  jpeg_mem_src(&cinfo, const_cast<unsigned char*>(data), static_cast<unsigned long>(len));
  if (jpeg_read_header(&cinfo, TRUE) != JPEG_HEADER_OK) {
    jpeg_destroy_decompress(&cinfo);
    if (err_out) *err_out = "invalid JPEG header";
    return false;
  }
  if (cinfo.image_width == 0 || cinfo.image_height == 0 ||
      static_cast<std::uint64_t>(cinfo.image_width) * cinfo.image_height > max_pixels) {
    jpeg_destroy_decompress(&cinfo);
    if (err_out) *err_out = "JPEG dimensions out of bounds";
    return false;
  }
  cinfo.out_color_space = JCS_RGB;
  jpeg_start_decompress(&cinfo);
  out_w = cinfo.output_width;
  out_h = cinfo.output_height;
  const std::size_t row_stride = static_cast<std::size_t>(out_w) * 3u;
  rgb_out.resize(static_cast<std::size_t>(out_h) * row_stride);
  while (cinfo.output_scanline < cinfo.output_height) {
    JSAMPROW row_ptr = rgb_out.data() + static_cast<std::size_t>(cinfo.output_scanline) * row_stride;
    jpeg_read_scanlines(&cinfo, &row_ptr, 1);
  }
  jpeg_finish_decompress(&cinfo);
  jpeg_destroy_decompress(&cinfo);
  return true;
}
#else
struct InkJpegV80Err {
  alignas(8) unsigned char opaque[168];
  jmp_buf jb;
};

static void ink_jpeg_v80_err_exit(void* cinfo_v) {
  auto* err_ptr = *reinterpret_cast<InkJpegV80Err**>(cinfo_v);
  longjmp(err_ptr->jb, 1);
}

static void ink_jpeg_v80_msg_noop(void*) {}

bool decode_jpeg_rgb(const std::uint8_t* data, std::size_t len, std::uint64_t max_pixels,
                     std::uint32_t& out_w, std::uint32_t& out_h, std::vector<std::uint8_t>& rgb_out,
                     std::string* err_out) {
  using StdErrFn = void* (*)(void*);
  using CreateFn = void (*)(void*, int, std::size_t);
  using MemSrcFn = void (*)(void*, const unsigned char*, unsigned long);
  using ReadHdrFn = int (*)(void*, int);
  using StartFn = int (*)(void*);
  using ReadScanFn = unsigned int (*)(void*, unsigned char**, unsigned int);
  using FinishFn = int (*)(void*);
  using DestroyFn = void (*)(void*);

  struct Api {
    bool ok{false};
    StdErrFn std_error{nullptr};
    CreateFn create{nullptr};
    MemSrcFn mem_src{nullptr};
    ReadHdrFn read_header{nullptr};
    StartFn start{nullptr};
    ReadScanFn read_scanlines{nullptr};
    FinishFn finish{nullptr};
    DestroyFn destroy{nullptr};
  };
  static const Api api = []() -> Api {
    Api out;
    const char* libs[] = {"libjpeg.so.8", "/opt/homebrew/lib/libjpeg.dylib", "libjpeg.dylib"};
    for (const char* name : libs) {
      void* h = dlopen(name, RTLD_LAZY | RTLD_LOCAL);
      if (!h) continue;
      out.std_error = reinterpret_cast<StdErrFn>(dlsym(h, "jpeg_std_error"));
      out.create = reinterpret_cast<CreateFn>(dlsym(h, "jpeg_CreateDecompress"));
      out.mem_src = reinterpret_cast<MemSrcFn>(dlsym(h, "jpeg_mem_src"));
      out.read_header = reinterpret_cast<ReadHdrFn>(dlsym(h, "jpeg_read_header"));
      out.start = reinterpret_cast<StartFn>(dlsym(h, "jpeg_start_decompress"));
      out.read_scanlines = reinterpret_cast<ReadScanFn>(dlsym(h, "jpeg_read_scanlines"));
      out.finish = reinterpret_cast<FinishFn>(dlsym(h, "jpeg_finish_decompress"));
      out.destroy = reinterpret_cast<DestroyFn>(dlsym(h, "jpeg_destroy_decompress"));
      if (out.std_error && out.create && out.mem_src && out.read_header && out.start &&
          out.read_scanlines && out.finish && out.destroy) {
        out.ok = true;
        break;
      }
    }
    return out;
  }();
  if (!api.ok) {
    if (err_out) *err_out = "JPEG decoding unavailable";
    return false;
  }

  alignas(8) unsigned char cinfo[656]{};
  InkJpegV80Err jerr{};
  void* err_p = api.std_error(jerr.opaque);
  *reinterpret_cast<void**>(cinfo + 0) = err_p;
  using ExitCb = void (*)(void*);
  *reinterpret_cast<ExitCb*>(jerr.opaque + 0) = ink_jpeg_v80_err_exit;
  *reinterpret_cast<ExitCb*>(jerr.opaque + 8) = ink_jpeg_v80_msg_noop;
  if (setjmp(jerr.jb)) {
    api.destroy(cinfo);
    if (err_out) *err_out = "JPEG decode failed";
    return false;
  }
  api.create(cinfo, 80, sizeof(cinfo));
  api.mem_src(cinfo, data, static_cast<unsigned long>(len));
  if (api.read_header(cinfo, 1) != 1) {
    api.destroy(cinfo);
    if (err_out) *err_out = "invalid JPEG header";
    return false;
  }
  const std::uint32_t img_w = *reinterpret_cast<const std::uint32_t*>(cinfo + 48);
  const std::uint32_t img_h = *reinterpret_cast<const std::uint32_t*>(cinfo + 52);
  if (img_w == 0 || img_h == 0 || static_cast<std::uint64_t>(img_w) * img_h > max_pixels) {
    api.destroy(cinfo);
    if (err_out) *err_out = "JPEG dimensions out of bounds";
    return false;
  }
  *reinterpret_cast<int*>(cinfo + 64) = 2;  // JCS_RGB
  api.start(cinfo);
  out_w = *reinterpret_cast<const std::uint32_t*>(cinfo + 136);
  out_h = *reinterpret_cast<const std::uint32_t*>(cinfo + 140);
  const std::size_t row_stride = static_cast<std::size_t>(out_w) * 3u;
  rgb_out.resize(static_cast<std::size_t>(out_h) * row_stride);
  auto* scanline_p = reinterpret_cast<const std::uint32_t*>(cinfo + 168);
  while (*scanline_p < out_h) {
    unsigned char* row_ptr = rgb_out.data() + static_cast<std::size_t>(*scanline_p) * row_stride;
    api.read_scanlines(cinfo, &row_ptr, 1);
  }
  api.finish(cinfo);
  api.destroy(cinfo);
  return true;
}
#endif

inline std::uint8_t paeth_pred(int a, int b, int c) noexcept {
  const int p = a + b - c;
  const int pa = std::abs(p - a);
  const int pb = std::abs(p - b);
  const int pc = std::abs(p - c);
  if (pa <= pb && pa <= pc) return static_cast<std::uint8_t>(a);
  if (pb <= pc) return static_cast<std::uint8_t>(b);
  return static_cast<std::uint8_t>(c);
}

bool decode_png_rgb(const std::uint8_t* data, std::size_t len, std::uint64_t max_pixels,
                    std::uint32_t& out_w, std::uint32_t& out_h, std::vector<std::uint8_t>& rgb_out,
                    std::string* err_out) {
#if !GLITTER_HAS_ZLIB
  (void)data;
  (void)len;
  (void)max_pixels;
  (void)out_w;
  (void)out_h;
  (void)rgb_out;
  if (err_out) *err_out = "PNG decoding requires zlib";
  return false;
#else
  if (len < 33 || std::memcmp(data, "\x89PNG\r\n\x1a\n", 8) != 0) {
    if (err_out) *err_out = "invalid PNG signature";
    return false;
  }
  std::uint32_t w = 0, h = 0;
  std::uint8_t bit_depth = 0, color_type = 0, interlace = 0;
  bool got_ihdr = false;
  std::vector<std::uint8_t> palette;
  std::vector<std::uint8_t> idat;
  std::size_t pos = 8;
  while (pos + 12 <= len) {
    const std::uint32_t clen = read_be32(data + pos);
    const std::uint8_t* ctype = data + pos + 4;
    if (pos + 12ull + clen > len) break;
    const std::uint8_t* cdata = data + pos + 8;
    if (std::memcmp(ctype, "IHDR", 4) == 0 && clen >= 13) {
      w = read_be32(cdata);
      h = read_be32(cdata + 4);
      bit_depth = cdata[8];
      color_type = cdata[9];
      interlace = cdata[12];
      got_ihdr = true;
    } else if (std::memcmp(ctype, "PLTE", 4) == 0) {
      palette.assign(cdata, cdata + clen);
    } else if (std::memcmp(ctype, "IDAT", 4) == 0) {
      idat.insert(idat.end(), cdata, cdata + clen);
    } else if (std::memcmp(ctype, "IEND", 4) == 0) {
      break;
    }
    pos += 12ull + clen;
  }
  if (!got_ihdr || w == 0 || h == 0 || static_cast<std::uint64_t>(w) * h > max_pixels ||
      interlace != 0 || bit_depth != 8) {
    if (err_out) *err_out = "unsupported PNG format (expected non-interlaced 8-bit)";
    return false;
  }
  std::size_t ch = 0;
  if (color_type == 0) ch = 1;
  else if (color_type == 2) ch = 3;
  else if (color_type == 3) ch = 1;
  else if (color_type == 4) ch = 2;
  else if (color_type == 6) ch = 4;
  else {
    if (err_out) *err_out = "unsupported PNG color type";
    return false;
  }
  const std::size_t row_bytes = static_cast<std::size_t>(w) * ch;
  const std::size_t expected = static_cast<std::size_t>(h) * (row_bytes + 1u);
  std::vector<std::uint8_t> raw(expected);
  z_stream zs{};
  if (inflateInit(&zs) != Z_OK) {
    if (err_out) *err_out = "PNG zlib init failed";
    return false;
  }
  zs.next_in = const_cast<Bytef*>(idat.data());
  zs.avail_in = static_cast<uInt>(idat.size());
  zs.next_out = raw.data();
  zs.avail_out = static_cast<uInt>(raw.size());
  const int zr = inflate(&zs, Z_FINISH);
  inflateEnd(&zs);
  if (zr != Z_STREAM_END && zr != Z_OK) {
    if (err_out) *err_out = "PNG inflate failed";
    return false;
  }

  std::vector<std::uint8_t> prev(row_bytes, 0), cur(row_bytes, 0);
  rgb_out.resize(static_cast<std::size_t>(w) * h * 3u);
  for (std::uint32_t y = 0; y < h; ++y) {
    const std::uint8_t filter = raw[static_cast<std::size_t>(y) * (row_bytes + 1u)];
    const std::uint8_t* src = raw.data() + static_cast<std::size_t>(y) * (row_bytes + 1u) + 1u;
    for (std::size_t i = 0; i < row_bytes; ++i) {
      const int a = (i >= ch) ? cur[i - ch] : 0;
      const int b = prev[i];
      const int c = (i >= ch) ? prev[i - ch] : 0;
      if (filter == 0) cur[i] = src[i];
      else if (filter == 1) cur[i] = static_cast<std::uint8_t>(src[i] + a);
      else if (filter == 2) cur[i] = static_cast<std::uint8_t>(src[i] + b);
      else if (filter == 3) cur[i] = static_cast<std::uint8_t>(src[i] + ((a + b) >> 1));
      else if (filter == 4) cur[i] = static_cast<std::uint8_t>(src[i] + paeth_pred(a, b, c));
      else {
        if (err_out) *err_out = "invalid PNG filter";
        return false;
      }
    }
    std::uint8_t* dst = rgb_out.data() + static_cast<std::size_t>(y) * w * 3u;
    for (std::uint32_t x = 0; x < w; ++x) {
      if (color_type == 2) {
        dst[3 * x + 0] = cur[3 * x + 0];
        dst[3 * x + 1] = cur[3 * x + 1];
        dst[3 * x + 2] = cur[3 * x + 2];
      } else if (color_type == 6) {
        // Match HF Inkling2ImageProcessor checkerboard RGBA->RGB compositing
        const int bg = (((y / 8u) + (x / 8u)) % 2u == 0u) ? 204 : 153;
        const int a = cur[4 * x + 3];
        for (int k = 0; k < 3; ++k) {
          dst[3 * x + k] = static_cast<std::uint8_t>((cur[4 * x + k] * a + bg * (255 - a) + 127) / 255);
        }
      } else if (color_type == 0) {
        dst[3 * x + 0] = dst[3 * x + 1] = dst[3 * x + 2] = cur[x];
      } else if (color_type == 4) {
        dst[3 * x + 0] = dst[3 * x + 1] = dst[3 * x + 2] = cur[2 * x];
      } else if (color_type == 3) {
        const std::size_t pi = static_cast<std::size_t>(cur[x]) * 3u;
        if (pi + 2 < palette.size()) {
          dst[3 * x + 0] = palette[pi + 0];
          dst[3 * x + 1] = palette[pi + 1];
          dst[3 * x + 2] = palette[pi + 2];
        }
      }
    }
    prev.swap(cur);
  }
  out_w = w;
  out_h = h;
  return true;
#endif
}

// Fast CPU bilinear downscale ONLY if an uploaded image exceeds `cfg.max_side` (e.g. >960px).
// Webcam frames (480x360, 640x480) skip this completely and run at exact native resolution.
void downscale_rgb_bilinear(std::vector<std::uint8_t>& rgb, std::uint32_t& w, std::uint32_t& h,
                            std::uint32_t max_side) {
  const std::uint32_t longest = std::max(w, h);
  if (longest <= max_side || max_side < 40u) return;
  const double scale = static_cast<double>(max_side) / static_cast<double>(longest);
  const std::uint32_t nw = std::max(40u, static_cast<std::uint32_t>(std::lround(w * scale)));
  const std::uint32_t nh = std::max(40u, static_cast<std::uint32_t>(std::lround(h * scale)));
  std::vector<std::uint8_t> dst(static_cast<std::size_t>(nw) * nh * 3u);
  const float sx = static_cast<float>(w) / static_cast<float>(nw);
  const float sy = static_cast<float>(h) / static_cast<float>(nh);
  for (std::uint32_t y = 0; y < nh; ++y) {
    const float fy = std::clamp((static_cast<float>(y) + 0.5f) * sy - 0.5f, 0.0f,
                                static_cast<float>(h - 1));
    const std::uint32_t y0 = static_cast<std::uint32_t>(fy);
    const std::uint32_t y1 = std::min(y0 + 1u, h - 1u);
    const float dy = fy - static_cast<float>(y0);
    for (std::uint32_t x = 0; x < nw; ++x) {
      const float fx = std::clamp((static_cast<float>(x) + 0.5f) * sx - 0.5f, 0.0f,
                                  static_cast<float>(w - 1));
      const std::uint32_t x0 = static_cast<std::uint32_t>(fx);
      const std::uint32_t x1 = std::min(x0 + 1u, w - 1u);
      const float dx = fx - static_cast<float>(x0);
      const std::size_t i00 = (static_cast<std::size_t>(y0) * w + x0) * 3u;
      const std::size_t i01 = (static_cast<std::size_t>(y0) * w + x1) * 3u;
      const std::size_t i10 = (static_cast<std::size_t>(y1) * w + x0) * 3u;
      const std::size_t i11 = (static_cast<std::size_t>(y1) * w + x1) * 3u;
      const std::size_t doff = (static_cast<std::size_t>(y) * nw + x) * 3u;
      for (int c = 0; c < 3; ++c) {
        const float top = rgb[i00 + c] * (1.0f - dx) + rgb[i01 + c] * dx;
        const float bot = rgb[i10 + c] * (1.0f - dx) + rgb[i11 + c] * dx;
        const float val = top * (1.0f - dy) + bot * dy;
        dst[doff + c] = static_cast<std::uint8_t>(std::clamp(std::lround(val), 0l, 255l));
      }
    }
  }
  rgb.swap(dst);
  w = nw;
  h = nh;
}

}  // namespace

bool decode_inkling_image_data_url(std::string_view url, const InklingVisionConfig& cfg,
                                   DecodedInklingImage& out, std::string* err_out) {
  out = DecodedInklingImage{};
  std::string_view b64 = url;
  if (url.rfind("data:", 0) == 0) {
    const std::size_t comma = url.find(',');
    if (comma == std::string_view::npos) {
      if (err_out) *err_out = "malformed image data URL";
      return false;
    }
    const std::string_view header = url.substr(0, comma);
    if (header.find(";base64") == std::string_view::npos) {
      if (err_out) *err_out = "image data URL must be base64 encoded";
      return false;
    }
    b64 = url.substr(comma + 1);
  }
  std::vector<std::uint8_t> raw;
  if (!decode_base64(b64, raw, cfg.max_image_bytes, err_out)) return false;
  if (raw.size() < 12) {
    if (err_out) *err_out = "image payload too small";
    return false;
  }

  out.hash64 = fnv1a_64(raw.data(), raw.size());
  bool ok = false;
  if (raw[0] == 0xFF && raw[1] == 0xD8 && raw[2] == 0xFF) {
    out.format = "jpeg";
    ok = decode_jpeg_rgb(raw.data(), raw.size(), cfg.max_source_pixels, out.width, out.height,
                         out.rgb, err_out);
  } else if (std::memcmp(raw.data(), "\x89PNG\r\n\x1a\n", 8) == 0) {
    out.format = "png";
    ok = decode_png_rgb(raw.data(), raw.size(), cfg.max_source_pixels, out.width, out.height,
                        out.rgb, err_out);
  } else {
    if (err_out) *err_out = "unsupported image format (expected JPEG or PNG)";
    return false;
  }
  if (!ok) return false;

  downscale_rgb_bilinear(out.rgb, out.width, out.height, cfg.max_side);
  const std::uint32_t tile = cfg.patch_size * cfg.merge_size;  // 40
  out.grid_rows = (out.height + tile - 1u) / tile;
  out.grid_cols = (out.width + tile - 1u) / tile;
  out.image_tokens = out.grid_rows * out.grid_cols;
  return out.image_tokens > 0u;
}

InklingVisionEncoder::~InklingVisionEncoder() { free_workspace(); }

void InklingVisionEncoder::free_workspace() {
#if GLITTER_HAS_CUDA
  if (ws_slab_) {
    cudaFree(ws_slab_);
    ws_slab_ = nullptr;
  }
  ws_seq_ = 0;
  ws_patches_ = 0;
  ws_tokens_ = 0;
  ws_rgb_bytes_ = 0;
#endif
}

bool InklingVisionEncoder::bind_weights(const InklingVisionConfig& cfg,
                                        const std::unordered_map<std::string, void*>& tensor_ptrs,
                                        std::string* err_out) {
  cfg_ = cfg;
  loaded_ = false;
  auto get = [&](const std::string& name) -> void* {
    auto it = tensor_ptrs.find(name);
    return (it != tensor_ptrs.end()) ? it->second : nullptr;
  };
  patch_embed_w_ = get("vis.patch_embed.w");
  pos_embed_w_ = get("vis.pos_embed.w");
  cls_embed_ = get("vis.cls_embed");
  ln_pre_w_ = get("vis.ln_pre.w");
  ln_pre_b_ = get("vis.ln_pre.b");
  if (!patch_embed_w_ || !pos_embed_w_ || !cls_embed_ || !ln_pre_w_ || !ln_pre_b_) {
    // Graceful fallback for legacy text-only .glit packs
    return true;
  }

  layers_.clear();
  layers_.resize(cfg_.depth);
  for (std::uint32_t i = 0; i < cfg_.depth; ++i) {
    const std::string p = "vis.l" + std::to_string(i) + ".";
    auto& l = layers_[i];
    l.ln1_w = get(p + "ln1.w");
    l.ln1_b = get(p + "ln1.b");
    l.qkv_w = get(p + "qkv.w");
    l.qkv_b = get(p + "qkv.b");
    l.out_w = get(p + "out.w");
    l.out_b = get(p + "out.b");
    l.ls1 = get(p + "ls1");
    l.ln2_w = get(p + "ln2.w");
    l.ln2_b = get(p + "ln2.b");
    l.fc1_w = get(p + "fc1.w");
    l.fc1_b = get(p + "fc1.b");
    l.fc2_w = get(p + "fc2.w");
    l.fc2_b = get(p + "fc2.b");
    l.ls2 = get(p + "ls2");
    if (!l.ln1_w || !l.ln1_b || !l.qkv_w || !l.qkv_b || !l.out_w || !l.out_b || !l.ls1 ||
        !l.ln2_w || !l.ln2_b || !l.fc1_w || !l.fc1_b || !l.fc2_w || !l.fc2_b || !l.ls2) {
      if (err_out) *err_out = "InklingVisionEncoder: incomplete layer " + std::to_string(i);
      return false;
    }
  }
  proj_in_w_ = get("vis.proj_in.w");
  proj_out_w_ = get("vis.proj_out.w");
  if (!proj_in_w_ || !proj_out_w_) {
    if (err_out) *err_out = "InklingVisionEncoder: missing proj_in/proj_out weights";
    return false;
  }
  loaded_ = true;
  return true;
}

bool InklingVisionEncoder::ensure_workspace(std::uint32_t need_seq, std::uint32_t need_patches,
                                            std::uint32_t need_tokens, std::size_t need_rgb_bytes,
                                            std::string* err_out) {
#if !GLITTER_HAS_CUDA
  (void)need_seq;
  (void)need_patches;
  (void)need_tokens;
  (void)need_rgb_bytes;
  (void)err_out;
  return true;
#else
  if (ws_slab_ && need_seq <= ws_seq_ && need_patches <= ws_patches_ &&
      need_tokens <= ws_tokens_ && need_rgb_bytes <= ws_rgb_bytes_) {
    return true;
  }
  free_workspace();
  ws_seq_ = std::max(need_seq, 1028u);
  ws_patches_ = std::max(need_patches, 1024u);
  ws_tokens_ = std::max(need_tokens, 256u);
  ws_rgb_bytes_ = std::max<std::size_t>(need_rgb_bytes, 4ull * 1024ull * 1024ull);

  const std::size_t S = ws_seq_;
  const std::size_t P = ws_patches_;
  const std::size_t T = ws_tokens_;
  const std::size_t H = cfg_.hidden_size;           // 1024
  const std::size_t I = cfg_.intermediate_size;     // 4096
  const std::size_t PD = 3u * cfg_.patch_size * cfg_.patch_size;  // 1200
  const std::size_t PH = cfg_.projection_hidden_dim;              // 4096
  const std::size_t TH = cfg_.text_hidden_size;                   // 2304

  std::size_t off = 0;
  auto res = [&](std::size_t bytes) {
    const std::size_t cur = off;
    off = align256(off + bytes);
    return cur;
  };
  const std::size_t o_rgb = res(ws_rgb_bytes_);
  const std::size_t o_patches = res(P * PD * 2u);
  const std::size_t o_pemb = res(P * H * 2u);
  const std::size_t o_h1 = res(S * H * 2u);
  const std::size_t o_h2 = res(S * H * 2u);
  const std::size_t o_rcos = res(S * cfg_.head_dim * 2u);
  const std::size_t o_rsin = res(S * cfg_.head_dim * 2u);
  const std::size_t o_qkv = res(S * 3u * H * 2u);
  const std::size_t o_qr = res(S * H * 2u);
  const std::size_t o_kr = res(S * H * 2u);
  const std::size_t o_aout = res(S * H * 2u);
  const std::size_t o_mlp = res(S * I * 2u);
  const std::size_t o_mrg = res(P * H * 2u);
  const std::size_t o_pmid = res(T * PH * 2u);
  const std::size_t o_out = res(T * TH * 2u);

  cudaError_t ce = cudaMalloc(&ws_slab_, off);
  if (ce != cudaSuccess) {
    ws_slab_ = nullptr;
    if (err_out) *err_out = std::string("InklingVisionEncoder cudaMalloc failed: ") + cudaGetErrorString(ce);
    return false;
  }
  auto* base = static_cast<unsigned char*>(ws_slab_);
  d_rgb_ = reinterpret_cast<std::uint8_t*>(base + o_rgb);
  d_patches_bf16_ = base + o_patches;
  d_patch_emb_ = base + o_pemb;
  d_h1_ = base + o_h1;
  d_h2_ = base + o_h2;
  d_rope_cos_ = base + o_rcos;
  d_rope_sin_ = base + o_rsin;
  d_qkv_ = base + o_qkv;
  d_qr_ = base + o_qr;
  d_kr_ = base + o_kr;
  d_attn_out_ = base + o_aout;
  d_mlp_mid_ = base + o_mlp;
  d_merged_ = base + o_mrg;
  d_proj_mid_ = base + o_pmid;
  d_out_ = base + o_out;
  return true;
#endif
}

bool InklingVisionEncoder::encode_batched(const std::vector<DecodedInklingImage>& images,
                                          void** out_dev_bf16, std::uint32_t& out_rows,
                                          void* stream, std::string* err_out) {
#if !GLITTER_HAS_CUDA
  (void)images;
  (void)out_dev_bf16;
  (void)out_rows;
  (void)stream;
  if (err_out) *err_out = "InklingVisionEncoder requires CUDA build";
  return false;
#else
  if (!loaded_) {
    if (err_out) *err_out = "Inkling pack has no native vision tower weights";
    return false;
  }
  if (images.empty()) {
    *out_dev_bf16 = nullptr;
    out_rows = 0;
    return true;
  }

  std::uint32_t p_total = 0;
  std::uint32_t s_total = 0;
  std::uint32_t t_total = 0;
  std::size_t max_rgb = 0;
  std::vector<std::uint32_t> p_off, s_off;
  p_off.reserve(images.size());
  s_off.reserve(images.size());
  for (const auto& img : images) {
    p_off.push_back(p_total);
    s_off.push_back(s_total);
    const std::uint32_t p_i = img.image_tokens * 4u;
    p_total += p_i;
    s_total += p_i + 1u;  // +1 CLS token per image
    t_total += img.image_tokens;
    max_rgb = std::max(max_rgb, img.rgb.size());
  }
  if (!ensure_workspace(s_total, p_total, t_total, max_rgb, err_out)) return false;

  auto s = static_cast<cudaStream_t>(stream);
  const std::uint32_t H = cfg_.hidden_size;           // 1024
  const std::uint32_t I = cfg_.intermediate_size;     // 4096
  const std::uint32_t PD = 3u * cfg_.patch_size * cfg_.patch_size;  // 1200

  // 1. Per-image GPU pad(-1.0) + normalize + 2x2 block-major HWC patchify
  for (std::size_t i = 0; i < images.size(); ++i) {
    const auto& img = images[i];
    cudaMemcpyAsync(d_rgb_, img.rgb.data(), img.rgb.size(), cudaMemcpyHostToDevice, s);
    void* pdst = static_cast<unsigned char*>(d_patches_bf16_) +
                 static_cast<std::size_t>(p_off[i]) * PD * 2u;
    launch_inkling_vis_pad_patchify(d_rgb_, pdst, img.width, img.height, img.grid_rows,
                                    img.grid_cols, s);
  }

  // 2. Batched patch_embedding GEMM (no bias): [P, 1200] @ [1024, 1200]^T -> [P, 1024]
  if (!launch_inkling_vis_gemm(d_patches_bf16_, patch_embed_w_, nullptr, d_patch_emb_, p_total, H,
                               PD, s)) {
    if (err_out) *err_out = "InklingVisionEncoder patch_embed GEMM failed";
    return false;
  }

  // 3. Per-image CLS prepend + bilinear pos_embed + 2D axial RoPE cos/sin
  for (std::size_t i = 0; i < images.size(); ++i) {
    const auto& img = images[i];
    const void* pe_src = static_cast<const unsigned char*>(d_patch_emb_) +
                         static_cast<std::size_t>(p_off[i]) * H * 2u;
    void* seq_dst = static_cast<unsigned char*>(d_h1_) +
                    static_cast<std::size_t>(s_off[i]) * H * 2u;
    void* cos_dst = static_cast<unsigned char*>(d_rope_cos_) +
                    static_cast<std::size_t>(s_off[i]) * cfg_.head_dim * 2u;
    void* sin_dst = static_cast<unsigned char*>(d_rope_sin_) +
                    static_cast<std::size_t>(s_off[i]) * cfg_.head_dim * 2u;
    launch_inkling_vis_assemble_cls_pos_rope(pe_src, pos_embed_w_, cls_embed_, seq_dst, cos_dst,
                                             sin_dst, cfg_.posemb_grid_size, img.grid_rows,
                                             img.grid_cols, H, s);
  }

  // 4. Pre-LayerNorm across all [S_total, 1024] tokens (including CLS)
  launch_inkling_vis_layernorm(d_h1_, d_h1_, ln_pre_w_, ln_pre_b_, s_total, H, cfg_.layer_norm_eps,
                               s);

  // 5. 23 ViT-L encoder blocks (batched GEMMs/norms/LayerScale, per-image FlashAttn d64)
  for (std::uint32_t li = 0; li < cfg_.depth; ++li) {
    const auto& l = layers_[li];
    launch_inkling_vis_layernorm(d_h1_, d_h2_, l.ln1_w, l.ln1_b, s_total, H, cfg_.layer_norm_eps,
                                 s);
    if (!launch_inkling_vis_gemm(d_h2_, l.qkv_w, l.qkv_b, d_qkv_, s_total, 3u * H, H, s)) {
      if (err_out) *err_out = "InklingVisionEncoder qkv GEMM failed";
      return false;
    }
    for (std::size_t i = 0; i < images.size(); ++i) {
      const std::uint32_t seq_i = images[i].image_tokens * 4u + 1u;
      const void* qkv_i = static_cast<const unsigned char*>(d_qkv_) +
                          static_cast<std::size_t>(s_off[i]) * 3u * H * 2u;
      const void* cos_i = static_cast<const unsigned char*>(d_rope_cos_) +
                          static_cast<std::size_t>(s_off[i]) * cfg_.head_dim * 2u;
      const void* sin_i = static_cast<const unsigned char*>(d_rope_sin_) +
                          static_cast<std::size_t>(s_off[i]) * cfg_.head_dim * 2u;
      void* out_i = static_cast<unsigned char*>(d_attn_out_) +
                    static_cast<std::size_t>(s_off[i]) * H * 2u;
      launch_inkling_vis_rope_flash_attn_d64(qkv_i, d_qr_, d_kr_, cos_i, sin_i, out_i, seq_i,
                                             cfg_.num_heads, s);
    }
    if (!launch_inkling_vis_gemm(d_attn_out_, l.out_w, l.out_b, d_h2_, s_total, H, H, s)) {
      if (err_out) *err_out = "InklingVisionEncoder out_proj GEMM failed";
      return false;
    }
    launch_inkling_vis_layerscale_add(d_h1_, d_h2_, l.ls1, s_total, H, s);

    launch_inkling_vis_layernorm(d_h1_, d_h2_, l.ln2_w, l.ln2_b, s_total, H, cfg_.layer_norm_eps,
                                 s);
    if (!launch_inkling_vis_gemm(d_h2_, l.fc1_w, l.fc1_b, d_mlp_mid_, s_total, I, H, s)) {
      if (err_out) *err_out = "InklingVisionEncoder fc1 GEMM failed";
      return false;
    }
    launch_inkling_vis_gelu_exact(d_mlp_mid_, s_total * I, s);
    if (!launch_inkling_vis_gemm(d_mlp_mid_, l.fc2_w, l.fc2_b, d_h2_, s_total, H, I, s)) {
      if (err_out) *err_out = "InklingVisionEncoder fc2 GEMM failed";
      return false;
    }
    launch_inkling_vis_layerscale_add(d_h1_, d_h2_, l.ls2, s_total, H, s);
  }

  // 6. Strip CLS row 0 per image -> contiguous [P_total, 1024] == [T_total, 4096] (already 2x2 block-major!)
  for (std::size_t i = 0; i < images.size(); ++i) {
    const std::uint32_t p_i = images[i].image_tokens * 4u;
    const void* src_i = static_cast<const unsigned char*>(d_h1_) +
                        static_cast<std::size_t>(s_off[i] + 1u) * H * 2u;
    void* dst_i = static_cast<unsigned char*>(d_merged_) +
                  static_cast<std::size_t>(p_off[i]) * H * 2u;
    cudaMemcpyAsync(dst_i, src_i, static_cast<std::size_t>(p_i) * H * 2u, cudaMemcpyDeviceToDevice,
                    s);
  }

  // 7. 2-layer projector (no bias): [T, 4096] -> GELU -> [T, 2304]
  const std::uint32_t merge_dim = cfg_.merge_size * cfg_.merge_size * H;  // 4096
  if (!launch_inkling_vis_gemm(d_merged_, proj_in_w_, nullptr, d_proj_mid_, t_total,
                               cfg_.projection_hidden_dim, merge_dim, s)) {
    if (err_out) *err_out = "InklingVisionEncoder proj_in GEMM failed";
    return false;
  }
  launch_inkling_vis_gelu_exact(d_proj_mid_, t_total * cfg_.projection_hidden_dim, s);
  if (!launch_inkling_vis_gemm(d_proj_mid_, proj_out_w_, nullptr, d_out_, t_total,
                               cfg_.text_hidden_size, cfg_.projection_hidden_dim, s)) {
    if (err_out) *err_out = "InklingVisionEncoder proj_out GEMM failed";
    return false;
  }

  *out_dev_bf16 = d_out_;
  out_rows = t_total;
  return true;
#endif
}

}  // namespace glitter::inkling
