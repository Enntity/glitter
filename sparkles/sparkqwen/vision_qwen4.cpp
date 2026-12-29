// SPDX-License-Identifier: Apache-2.0
#include "vision_qwen4.hpp"

#include <dlfcn.h>
#include <setjmp.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdio>
#include <cstdlib>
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

namespace glitter::sparkqwen {

namespace {

#if GLITTER_HAS_CUDA
inline std::size_t align256(std::size_t v) noexcept { return (v + 255u) & ~std::size_t(255u); }
#endif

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

inline std::uint16_t read_be16(const std::uint8_t* p) noexcept {
  return static_cast<std::uint16_t>((static_cast<std::uint16_t>(p[0]) << 8) | p[1]);
}

inline std::uint16_t read_le16(const std::uint8_t* p) noexcept {
  return static_cast<std::uint16_t>(p[0] | (static_cast<std::uint16_t>(p[1]) << 8));
}

inline std::uint8_t paeth_predictor(int a, int b, int c) noexcept {
  const int p = a + b - c;
  const int pa = std::abs(p - a);
  const int pb = std::abs(p - b);
  const int pc = std::abs(p - c);
  if (pa <= pb && pa <= pc) return static_cast<std::uint8_t>(a);
  if (pb <= pc) return static_cast<std::uint8_t>(b);
  return static_cast<std::uint8_t>(c);
}

bool unfilter_scanline(std::uint8_t filter, const std::uint8_t* src, const std::uint8_t* prev,
                       std::uint8_t* dst, std::size_t row_bytes, std::size_t bpp) {
  switch (filter) {
    case 0:
      std::memcpy(dst, src, row_bytes);
      return true;
    case 1:
      for (std::size_t i = 0; i < row_bytes; ++i) {
        const std::uint8_t a = (i >= bpp) ? dst[i - bpp] : 0u;
        dst[i] = static_cast<std::uint8_t>(src[i] + a);
      }
      return true;
    case 2:
      for (std::size_t i = 0; i < row_bytes; ++i) {
        const std::uint8_t b = prev ? prev[i] : 0u;
        dst[i] = static_cast<std::uint8_t>(src[i] + b);
      }
      return true;
    case 3:
      for (std::size_t i = 0; i < row_bytes; ++i) {
        const int a = (i >= bpp) ? dst[i - bpp] : 0;
        const int b = prev ? prev[i] : 0;
        dst[i] = static_cast<std::uint8_t>(src[i] + ((a + b) >> 1));
      }
      return true;
    case 4:
      for (std::size_t i = 0; i < row_bytes; ++i) {
        const int a = (i >= bpp) ? dst[i - bpp] : 0;
        const int b = prev ? prev[i] : 0;
        const int c = (prev && i >= bpp) ? prev[i - bpp] : 0;
        dst[i] = static_cast<std::uint8_t>(src[i] + paeth_predictor(a, b, c));
      }
      return true;
    default:
      return false;
  }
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
    if (pos + 12ull + clen > len) {
      if (err_out) *err_out = "truncated PNG chunk";
      return false;
    }
    const std::uint8_t* cdata = data + pos + 8;
    if (std::memcmp(ctype, "IHDR", 4) == 0) {
      if (clen < 13) {
        if (err_out) *err_out = "short PNG IHDR";
        return false;
      }
      w = read_be32(cdata);
      h = read_be32(cdata + 4);
      bit_depth = cdata[8];
      color_type = cdata[9];
      if (cdata[10] != 0 || cdata[11] != 0) {
        if (err_out) *err_out = "unsupported PNG compression/filter method";
        return false;
      }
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
  if (!got_ihdr || w == 0 || h == 0 || static_cast<std::uint64_t>(w) * h > max_pixels) {
    if (err_out) *err_out = "invalid or oversized PNG dimensions";
    return false;
  }
  if (interlace > 1) {
    if (err_out) *err_out = "unsupported PNG interlace method";
    return false;
  }

  std::size_t channels = 0;
  switch (color_type) {
    case 0: channels = 1; break;
    case 2: channels = 3; break;
    case 3: channels = 1; break;
    case 4: channels = 2; break;
    case 6: channels = 4; break;
    default:
      if (err_out) *err_out = "unsupported PNG color type";
      return false;
  }
  if (bit_depth != 1 && bit_depth != 2 && bit_depth != 4 && bit_depth != 8 && bit_depth != 16) {
    if (err_out) *err_out = "unsupported PNG bit depth";
    return false;
  }
  if (color_type == 3 && palette.size() < 3) {
    if (err_out) *err_out = "indexed PNG missing PLTE";
    return false;
  }

  const std::size_t bits_per_pixel = channels * bit_depth;
  const std::size_t bpp = std::max<std::size_t>(1, (bits_per_pixel + 7) / 8);

  auto pass_dims = [&](int pass, std::uint32_t& pw, std::uint32_t& ph, std::uint32_t& x0,
                       std::uint32_t& y0, std::uint32_t& dx, std::uint32_t& dy) {
    static constexpr std::uint32_t kX0[7] = {0, 4, 0, 2, 0, 1, 0};
    static constexpr std::uint32_t kY0[7] = {0, 0, 4, 0, 2, 0, 1};
    static constexpr std::uint32_t kDX[7] = {8, 8, 4, 4, 2, 2, 1};
    static constexpr std::uint32_t kDY[7] = {8, 8, 8, 4, 4, 2, 2};
    x0 = kX0[pass];
    y0 = kY0[pass];
    dx = kDX[pass];
    dy = kDY[pass];
    pw = (w > x0) ? ((w - x0 + dx - 1) / dx) : 0;
    ph = (h > y0) ? ((h - y0 + dy - 1) / dy) : 0;
  };

  std::size_t expected_raw = 0;
  if (interlace == 0) {
    expected_raw =
        static_cast<std::size_t>(h) * (1u + (static_cast<std::size_t>(w) * bits_per_pixel + 7u) / 8u);
  } else {
    for (int p = 0; p < 7; ++p) {
      std::uint32_t pw, ph, x0, y0, dx, dy;
      pass_dims(p, pw, ph, x0, y0, dx, dy);
      if (pw > 0 && ph > 0) {
        expected_raw +=
            static_cast<std::size_t>(ph) * (1u + (static_cast<std::size_t>(pw) * bits_per_pixel + 7u) / 8u);
      }
    }
  }
  if (expected_raw > 640ull * 1024ull * 1024ull) {
    if (err_out) *err_out = "PNG decompressed buffer exceeds limit";
    return false;
  }

  std::vector<std::uint8_t> raw(expected_raw);
  z_stream zs{};
  if (inflateInit(&zs) != Z_OK) {
    if (err_out) *err_out = "zlib inflateInit failed";
    return false;
  }
  zs.next_in = const_cast<Bytef*>(idat.data());
  zs.avail_in = static_cast<uInt>(idat.size());
  zs.next_out = raw.data();
  zs.avail_out = static_cast<uInt>(raw.size());
  const int zr = inflate(&zs, Z_FINISH);
  const std::size_t got = zs.total_out;
  inflateEnd(&zs);
  if ((zr != Z_STREAM_END && zr != Z_OK) || got < expected_raw) {
    if (err_out) *err_out = "corrupt PNG IDAT zlib stream";
    return false;
  }

  rgb_out.assign(static_cast<std::size_t>(w) * h * 3u, 0);

  auto emit_row = [&](const std::uint8_t* row, std::uint32_t pw, std::uint32_t x0,
                      std::uint32_t dx, std::uint32_t y) {
    for (std::uint32_t xi = 0; xi < pw; ++xi) {
      const std::uint32_t x = x0 + xi * dx;
      std::uint8_t* dst = rgb_out.data() + (static_cast<std::size_t>(y) * w + x) * 3u;
      if (color_type == 3) {
        std::uint8_t idx = 0;
        if (bit_depth == 8) {
          idx = row[xi];
        } else {
          const std::size_t bit_off = static_cast<std::size_t>(xi) * bit_depth;
          const std::uint8_t byte = row[bit_off >> 3];
          const int shift = 8 - bit_depth - static_cast<int>(bit_off & 7);
          idx = static_cast<std::uint8_t>((byte >> shift) & ((1u << bit_depth) - 1u));
        }
        if (static_cast<std::size_t>(idx) * 3u + 2u < palette.size()) {
          dst[0] = palette[idx * 3u];
          dst[1] = palette[idx * 3u + 1u];
          dst[2] = palette[idx * 3u + 2u];
        }
      } else if (color_type == 0) {
        std::uint8_t g = 0;
        if (bit_depth == 16) {
          const std::uint16_t v = read_be16(row + static_cast<std::size_t>(xi) * 2u);
          g = static_cast<std::uint8_t>(v > 255u ? 255u : v);
        } else if (bit_depth == 8) {
          g = row[xi];
        } else {
          const std::size_t bit_off = static_cast<std::size_t>(xi) * bit_depth;
          const std::uint8_t byte = row[bit_off >> 3];
          const int shift = 8 - bit_depth - static_cast<int>(bit_off & 7);
          const std::uint32_t maxv = (1u << bit_depth) - 1u;
          const std::uint32_t s = (byte >> shift) & maxv;
          g = static_cast<std::uint8_t>((s * 255u + maxv / 2u) / maxv);
        }
        dst[0] = dst[1] = dst[2] = g;
      } else if (color_type == 2) {
        if (bit_depth == 16) {
          const std::uint8_t* p = row + static_cast<std::size_t>(xi) * 6u;
          dst[0] = p[0];
          dst[1] = p[2];
          dst[2] = p[4];
        } else {
          const std::uint8_t* p = row + static_cast<std::size_t>(xi) * 3u;
          dst[0] = p[0];
          dst[1] = p[1];
          dst[2] = p[2];
        }
      } else if (color_type == 4) {
        const std::uint8_t g = (bit_depth == 16) ? row[static_cast<std::size_t>(xi) * 4u]
                                                 : row[static_cast<std::size_t>(xi) * 2u];
        dst[0] = dst[1] = dst[2] = g;
      } else if (color_type == 6) {
        if (bit_depth == 16) {
          const std::uint8_t* p = row + static_cast<std::size_t>(xi) * 8u;
          dst[0] = p[0];
          dst[1] = p[2];
          dst[2] = p[4];
        } else {
          const std::uint8_t* p = row + static_cast<std::size_t>(xi) * 4u;
          dst[0] = p[0];
          dst[1] = p[1];
          dst[2] = p[2];
        }
      }
    }
  };

  std::size_t src_off = 0;
  std::vector<std::uint8_t> cur_row, prev_row;
  auto run_pass = [&](std::uint32_t pw, std::uint32_t ph, std::uint32_t x0, std::uint32_t y0,
                      std::uint32_t dx, std::uint32_t dy) -> bool {
    if (pw == 0 || ph == 0) return true;
    const std::size_t row_bytes = (static_cast<std::size_t>(pw) * bits_per_pixel + 7u) / 8u;
    cur_row.assign(row_bytes, 0);
    prev_row.assign(row_bytes, 0);
    for (std::uint32_t yi = 0; yi < ph; ++yi) {
      const std::uint8_t flt = raw[src_off++];
      if (!unfilter_scanline(flt, raw.data() + src_off, yi == 0 ? nullptr : prev_row.data(),
                             cur_row.data(), row_bytes, bpp)) {
        if (err_out) *err_out = "invalid PNG filter byte";
        return false;
      }
      src_off += row_bytes;
      emit_row(cur_row.data(), pw, x0, dx, y0 + yi * dy);
      std::swap(cur_row, prev_row);
    }
    return true;
  };

  if (interlace == 0) {
    if (!run_pass(w, h, 0, 0, 1, 1)) return false;
  } else {
    for (int p = 0; p < 7; ++p) {
      std::uint32_t pw, ph, x0, y0, dx, dy;
      pass_dims(p, pw, ph, x0, y0, dx, dy);
      if (!run_pass(pw, ph, x0, y0, dx, dy)) return false;
    }
  }
  out_w = w;
  out_h = h;
  return true;
#endif
}

bool decode_webp_rgb(const std::uint8_t* data, std::size_t len, std::uint32_t& out_w,
                     std::uint32_t& out_h, std::vector<std::uint8_t>& rgb_out,
                     std::string* err_out) {
  using DecodeFn = std::uint8_t* (*)(const std::uint8_t*, std::size_t, int*, int*);
  using FreeFn = void (*)(void*);
  struct WebpApi {
    DecodeFn decode{nullptr};
    FreeFn free_fn{nullptr};
  };
  static const WebpApi api = []() -> WebpApi {
    WebpApi out;
    const char* libs[] = {"libwebp.so.7", "libwebp.so.6", "libwebp.so",
                          "/opt/homebrew/lib/libwebp.dylib", "libwebp.dylib"};
    for (const char* name : libs) {
      void* h = dlopen(name, RTLD_LAZY | RTLD_LOCAL);
      if (!h) continue;
      auto d = reinterpret_cast<DecodeFn>(dlsym(h, "WebPDecodeRGB"));
      auto f = reinterpret_cast<FreeFn>(dlsym(h, "WebPFree"));
      if (d && f) {
        out.decode = d;
        out.free_fn = f;
        break;
      }
    }
    return out;
  }();
  if (!api.decode || !api.free_fn) {
    if (err_out) *err_out = "WebP decoding unavailable (libwebp not found)";
    return false;
  }
  int w = 0, h = 0;
  std::uint8_t* ptr = api.decode(data, len, &w, &h);
  if (!ptr || w <= 0 || h <= 0) {
    if (ptr) api.free_fn(ptr);
    if (err_out) *err_out = "WebP image could not be decoded";
    return false;
  }
  out_w = static_cast<std::uint32_t>(w);
  out_h = static_cast<std::uint32_t>(h);
  rgb_out.assign(ptr, ptr + static_cast<std::size_t>(w) * h * 3u);
  api.free_fn(ptr);
  return true;
}

#if GLITTER_HAS_JPEG
struct JpegErrWrap {
  jpeg_error_mgr pub;
  jmp_buf jb;
};

void jpeg_err_exit_cb(j_common_ptr cinfo) {
  auto* w = reinterpret_cast<JpegErrWrap*>(cinfo->err);
  longjmp(w->jb, 1);
}

void jpeg_msg_noop_cb(j_common_ptr) {}

bool decode_jpeg_rgb(const std::uint8_t* data, std::size_t len, std::uint64_t max_pixels,
                     std::uint32_t& out_w, std::uint32_t& out_h, std::vector<std::uint8_t>& rgb_out,
                     std::string* err_out) {
  jpeg_decompress_struct cinfo{};
  JpegErrWrap jerr{};
  cinfo.err = jpeg_std_error(&jerr.pub);
  jerr.pub.error_exit = jpeg_err_exit_cb;
  jerr.pub.output_message = jpeg_msg_noop_cb;
  if (setjmp(jerr.jb)) {
    jpeg_destroy_decompress(&cinfo);
    if (err_out) *err_out = "JPEG image could not be decoded";
    return false;
  }
  jpeg_create_decompress(&cinfo);
  jpeg_mem_src(&cinfo, const_cast<unsigned char*>(data), static_cast<unsigned long>(len));
  if (jpeg_read_header(&cinfo, TRUE) != JPEG_HEADER_OK) {
    jpeg_destroy_decompress(&cinfo);
    if (err_out) *err_out = "unreadable JPEG header";
    return false;
  }
  if (cinfo.image_width == 0 || cinfo.image_height == 0 ||
      static_cast<std::uint64_t>(cinfo.image_width) * cinfo.image_height > max_pixels) {
    jpeg_destroy_decompress(&cinfo);
    if (err_out) *err_out = "JPEG dimensions exceed source pixel limit";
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
struct JpegV80Err {
  alignas(8) unsigned char opaque[168];
  jmp_buf jb;
};

static void jpeg_v80_err_exit(void* cinfo_v) {
  auto* err_ptr = *reinterpret_cast<JpegV80Err**>(cinfo_v);
  longjmp(err_ptr->jb, 1);
}

static void jpeg_v80_msg_noop(void*) {}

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

  struct JpegApi {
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
  static const JpegApi api = []() -> JpegApi {
    JpegApi out;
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
    if (err_out) *err_out = "JPEG decoding unavailable (libjpeg.so.8 not found)";
    return false;
  }

  alignas(8) unsigned char cinfo[656]{};
  JpegV80Err jerr{};
  void* err_p = api.std_error(jerr.opaque);
  *reinterpret_cast<void**>(cinfo + 0) = err_p;
  using ExitCb = void (*)(void*);
  *reinterpret_cast<ExitCb*>(jerr.opaque + 0) = jpeg_v80_err_exit;
  *reinterpret_cast<ExitCb*>(jerr.opaque + 8) = jpeg_v80_msg_noop;

  if (setjmp(jerr.jb)) {
    api.destroy(cinfo);
    if (err_out) *err_out = "JPEG image could not be decoded";
    return false;
  }
  api.create(cinfo, 80, sizeof(cinfo));
  api.mem_src(cinfo, data, static_cast<unsigned long>(len));
  if (api.read_header(cinfo, 1) != 1) {
    api.destroy(cinfo);
    if (err_out) *err_out = "unreadable JPEG header";
    return false;
  }
  const std::uint32_t img_w = *reinterpret_cast<const std::uint32_t*>(cinfo + 48);
  const std::uint32_t img_h = *reinterpret_cast<const std::uint32_t*>(cinfo + 52);
  if (img_w == 0 || img_h == 0 || static_cast<std::uint64_t>(img_w) * img_h > max_pixels) {
    api.destroy(cinfo);
    if (err_out) *err_out = "JPEG dimensions exceed source pixel limit";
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

}  // namespace

bool vision_smart_resize(std::uint32_t orig_w, std::uint32_t orig_h, const Qwen4VisionConfig& cfg,
                         std::uint32_t& target_h, std::uint32_t& target_w, std::string* err_out) {
  if (orig_w == 0 || orig_h == 0) {
    if (err_out) *err_out = "image dimensions must be positive";
    return false;
  }
  const double big = static_cast<double>(std::max(orig_h, orig_w));
  const double small = static_cast<double>(std::min(orig_h, orig_w));
  if (big / small > 200.0) {
    if (err_out) {
      *err_out = "image aspect ratio must be under 200, got " + std::to_string(orig_w) + "x" +
                 std::to_string(orig_h);
    }
    return false;
  }
  const std::uint32_t f = cfg.patch_size * cfg.spatial_merge_size;  // 32
  auto py_round = [](double x) -> std::uint32_t {
    return static_cast<std::uint32_t>(std::max(1.0, std::nearbyint(x)));
  };
  std::uint32_t h = py_round(static_cast<double>(orig_h) / f) * f;
  std::uint32_t w = py_round(static_cast<double>(orig_w) / f) * f;
  if (static_cast<std::uint64_t>(h) * w > cfg.max_pixels) {
    const double beta =
        std::sqrt(static_cast<double>(orig_h) * static_cast<double>(orig_w) / cfg.max_pixels);
    h = std::max(f, static_cast<std::uint32_t>(std::floor(orig_h / beta / f)) * f);
    w = std::max(f, static_cast<std::uint32_t>(std::floor(orig_w / beta / f)) * f);
  } else if (static_cast<std::uint64_t>(h) * w < cfg.min_pixels) {
    const double beta =
        std::sqrt(static_cast<double>(cfg.min_pixels) / (static_cast<double>(orig_h) * orig_w));
    h = static_cast<std::uint32_t>(std::ceil(orig_h * beta / f)) * f;
    w = static_cast<std::uint32_t>(std::ceil(orig_w * beta / f)) * f;
  }
  target_h = h;
  target_w = w;
  return true;
}

bool decode_base64_strict(std::string_view b64, std::vector<std::uint8_t>& out,
                          std::size_t max_bytes, std::string* err_out) {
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

  // Strip ASCII whitespace if present
  std::string cleaned;
  std::string_view sv = b64;
  bool has_ws = false;
  for (char c : b64) {
    if (c == '\r' || c == '\n' || c == ' ' || c == '\t') {
      has_ws = true;
      break;
    }
  }
  if (has_ws) {
    cleaned.reserve(b64.size());
    for (char c : b64) {
      if (c != '\r' && c != '\n' && c != ' ' && c != '\t') cleaned.push_back(c);
    }
    sv = cleaned;
  }

  if (sv.empty() || (sv.size() & 3u) != 0) {
    if (err_out) *err_out = "invalid base64 length";
    return false;
  }
  std::size_t pad = 0;
  if (sv.size() >= 1 && sv[sv.size() - 1] == '=') ++pad;
  if (sv.size() >= 2 && sv[sv.size() - 2] == '=') ++pad;
  const std::size_t out_len = (sv.size() / 4u) * 3u - pad;
  if (out_len > max_bytes) {
    if (err_out) *err_out = "image exceeds the " + std::to_string(max_bytes) + " byte limit";
    return false;
  }
  out.resize(out_len);
  std::size_t oi = 0;
  for (std::size_t i = 0; i < sv.size(); i += 4) {
    const unsigned char c0 = static_cast<unsigned char>(sv[i]);
    const unsigned char c1 = static_cast<unsigned char>(sv[i + 1]);
    const unsigned char c2 = static_cast<unsigned char>(sv[i + 2]);
    const unsigned char c3 = static_cast<unsigned char>(sv[i + 3]);
    const int v0 = kDec[c0];
    const int v1 = kDec[c1];
    if (v0 < 0 || v1 < 0) {
      if (err_out) *err_out = "invalid base64 character";
      return false;
    }
    const bool is_last = (i + 4 == sv.size());
    const int v2 = (is_last && c2 == '=') ? 0 : kDec[c2];
    const int v3 = (is_last && c3 == '=') ? 0 : kDec[c3];
    if (v2 < 0 || v3 < 0 || (c2 == '=' && c3 != '=')) {
      if (err_out) *err_out = "invalid base64 character";
      return false;
    }
    const std::uint32_t triple = (static_cast<std::uint32_t>(v0) << 18) |
                                 (static_cast<std::uint32_t>(v1) << 12) |
                                 (static_cast<std::uint32_t>(v2) << 6) |
                                 static_cast<std::uint32_t>(v3);
    if (oi < out_len) out[oi++] = static_cast<std::uint8_t>((triple >> 16) & 0xFFu);
    if (oi < out_len) out[oi++] = static_cast<std::uint8_t>((triple >> 8) & 0xFFu);
    if (oi < out_len) out[oi++] = static_cast<std::uint8_t>(triple & 0xFFu);
  }
  return true;
}

bool parse_image_data_url(std::string_view url, std::vector<std::uint8_t>& raw_out,
                          std::string& declared_fmt_out, std::size_t max_bytes,
                          std::string* err_out) {
  constexpr std::string_view kPrefix = "data:image/";
  if (url.size() <= kPrefix.size() || url.substr(0, kPrefix.size()) != kPrefix) {
    if (err_out) *err_out = "expected data:image/<png|jpeg|webp>;base64,... URL";
    return false;
  }
  const std::size_t comma = url.find(',');
  if (comma == std::string_view::npos) {
    if (err_out) *err_out = "malformed data:image URL (missing comma)";
    return false;
  }
  const std::string_view kind = url.substr(kPrefix.size(), comma - kPrefix.size());
  constexpr std::string_view kB64Suffix = ";base64";
  if (kind.size() <= kB64Suffix.size() ||
      kind.substr(kind.size() - kB64Suffix.size()) != kB64Suffix) {
    if (err_out) *err_out = "expected base64-encoded data:image URL";
    return false;
  }
  std::string fmt(kind.substr(0, kind.size() - kB64Suffix.size()));
  for (char& c : fmt) {
    if (c >= 'A' && c <= 'Z') c = static_cast<char>(c - 'A' + 'a');
  }
  if (fmt == "jpg") fmt = "jpeg";
  if (fmt != "png" && fmt != "jpeg" && fmt != "webp") {
    if (err_out) *err_out = "unsupported image MIME format (png, jpeg, or webp required)";
    return false;
  }
  const std::string_view payload = url.substr(comma + 1);
  if (!decode_base64_strict(payload, raw_out, max_bytes, err_out)) return false;
  declared_fmt_out = std::move(fmt);
  return true;
}

bool sniff_image_header(const std::uint8_t* data, std::size_t len, std::string& actual_fmt,
                        std::uint32_t& width, std::uint32_t& height, std::string* err_out) {
  if (len >= 24 && std::memcmp(data, "\x89PNG\r\n\x1a\n", 8) == 0) {
    if (std::memcmp(data + 12, "IHDR", 4) != 0) {
      if (err_out) *err_out = "unreadable png header (no IHDR)";
      return false;
    }
    actual_fmt = "png";
    width = read_be32(data + 16);
    height = read_be32(data + 20);
    return true;
  }
  if (len >= 4 && data[0] == 0xFF && data[1] == 0xD8) {
    std::size_t i = 2;
    while (i + 4 <= len) {
      if (data[i] != 0xFF) {
        if (err_out) *err_out = "unreadable jpeg header (bad marker)";
        return false;
      }
      const std::uint8_t marker = data[i + 1];
      if (marker == 0xFF) {
        ++i;
        continue;
      }
      if (marker == 0xD8 || marker == 0x01 || (marker >= 0xD0 && marker <= 0xD7)) {
        i += 2;
        continue;
      }
      const std::uint16_t mlen = read_be16(data + i + 2);
      if (marker >= 0xC0 && marker <= 0xCF && marker != 0xC4 && marker != 0xC8 && marker != 0xCC) {
        if (i + 9 > len) break;
        height = read_be16(data + i + 5);
        width = read_be16(data + i + 7);
        actual_fmt = "jpeg";
        return true;
      }
      if (mlen < 2) break;
      i += 2u + mlen;
    }
    if (err_out) *err_out = "unreadable jpeg header (no frame header)";
    return false;
  }
  if (len >= 30 && std::memcmp(data, "RIFF", 4) == 0 && std::memcmp(data + 8, "WEBP", 4) == 0) {
    actual_fmt = "webp";
    if (std::memcmp(data + 12, "VP8 ", 4) == 0) {
      width = read_le16(data + 26) & 0x3FFFu;
      height = read_le16(data + 28) & 0x3FFFu;
      return true;
    }
    if (std::memcmp(data + 12, "VP8L", 4) == 0) {
      const std::uint8_t* b = data + 21;
      width = 1u + (static_cast<std::uint32_t>(b[0]) | ((static_cast<std::uint32_t>(b[1]) & 0x3Fu) << 8));
      height = 1u + (((static_cast<std::uint32_t>(b[1]) & 0xC0u) >> 6) |
                     (static_cast<std::uint32_t>(b[2]) << 2) |
                     ((static_cast<std::uint32_t>(b[3]) & 0x0Fu) << 10));
      return true;
    }
    if (std::memcmp(data + 12, "VP8X", 4) == 0) {
      width = 1u + (static_cast<std::uint32_t>(data[24]) | (static_cast<std::uint32_t>(data[25]) << 8) |
                    (static_cast<std::uint32_t>(data[26]) << 16));
      height = 1u + (static_cast<std::uint32_t>(data[27]) | (static_cast<std::uint32_t>(data[28]) << 8) |
                     (static_cast<std::uint32_t>(data[29]) << 16));
      return true;
    }
    if (err_out) *err_out = "unreadable webp header (unknown chunk)";
    return false;
  }
  if (err_out) *err_out = "not a PNG, JPEG or WebP file";
  return false;
}

bool decode_qwen4_image(const std::uint8_t* data, std::size_t len, std::string_view declared_fmt,
                        const Qwen4VisionConfig& cfg, DecodedImage& out, std::string* err_out) {
  if (len == 0 || len > cfg.max_image_bytes) {
    if (err_out) {
      *err_out = "image is " + std::to_string(len) + " bytes, over the " +
                 std::to_string(cfg.max_image_bytes) + " byte limit";
    }
    return false;
  }
  std::string actual_fmt;
  std::uint32_t hdr_w = 0, hdr_h = 0;
  if (!sniff_image_header(data, len, actual_fmt, hdr_w, hdr_h, err_out)) return false;
  if (!declared_fmt.empty()) {
    std::string df(declared_fmt);
    if (df == "jpg") df = "jpeg";
    if (df != actual_fmt) {
      if (err_out) {
        *err_out = "image format is " + actual_fmt + ", but request declares " + df;
      }
      return false;
    }
  }
  if (hdr_w == 0 || hdr_h == 0 ||
      static_cast<std::uint64_t>(hdr_w) * hdr_h > cfg.max_source_pixels) {
    if (err_out) {
      *err_out = std::to_string(hdr_w) + "x" + std::to_string(hdr_h) + " pixels exceeds limit";
    }
    return false;
  }

  auto &w = out.width, &h = out.height;
  auto& rgb = out.rgb;
  bool ok = false;
  if (actual_fmt == "png") {
    ok = decode_png_rgb(data, len, cfg.max_source_pixels, w, h, rgb, err_out);
  } else if (actual_fmt == "jpeg") {
    ok = decode_jpeg_rgb(data, len, cfg.max_source_pixels, w, h, rgb, err_out);
  } else if (actual_fmt == "webp") {
    ok = decode_webp_rgb(data, len, w, h, rgb, err_out);
  }
  out.format = actual_fmt;
  out.hash64 = fnv1a_64(data, len);
  return ok && fit_qwen4_image(out, cfg, err_out);
}

bool fit_qwen4_image(DecodedImage& image, const Qwen4VisionConfig& cfg, std::string* err_out) {
  if (!vision_smart_resize(image.width, image.height, cfg, image.target_h, image.target_w, err_out)) return false;
  image.grid_h = image.target_h / cfg.patch_size;
  image.grid_w = image.target_w / cfg.patch_size;
  image.post_h = image.grid_h / cfg.spatial_merge_size;
  image.post_w = image.grid_w / cfg.spatial_merge_size;
  image.merged_pads = image.post_h * image.post_w;
  return true;
}

bool decode_qwen4_image_url(std::string_view url, const Qwen4VisionConfig& cfg, DecodedImage& out,
                            std::string* err_out) {
  std::vector<std::uint8_t> raw;
  std::string declared_fmt;
  if (!parse_image_data_url(url, raw, declared_fmt, cfg.max_image_bytes, err_out)) return false;
  return decode_qwen4_image(raw.data(), raw.size(), declared_fmt, cfg, out, err_out);
}

std::uint32_t build_mrope_positions(
    const std::vector<std::uint32_t>& tokens,
    const std::vector<std::pair<std::uint32_t, std::uint32_t>>& image_post_hw,
    std::uint32_t start_pos, std::uint32_t image_pad_id, std::vector<std::uint32_t>& pos_t_out,
    std::vector<std::uint32_t>& pos_h_out, std::vector<std::uint32_t>& pos_w_out) {
  pos_t_out.reserve(pos_t_out.size() + tokens.size());
  pos_h_out.reserve(pos_h_out.size() + tokens.size());
  pos_w_out.reserve(pos_w_out.size() + tokens.size());
  std::uint32_t pos = start_pos;
  std::size_t img_idx = 0;
  std::size_t i = 0;
  while (i < tokens.size()) {
    if (tokens[i] == image_pad_id && img_idx < image_post_hw.size()) {
      const std::uint32_t gh = image_post_hw[img_idx].first;
      const std::uint32_t gw = image_post_hw[img_idx].second;
      const std::size_t plane = static_cast<std::size_t>(gh) * gw;
      bool contiguous = (i + plane <= tokens.size());
      for (std::size_t k = 0; contiguous && k < plane; ++k) {
        if (tokens[i + k] != image_pad_id) contiguous = false;
      }
      if (contiguous && plane > 0) {
        const std::uint32_t base = pos;
        for (std::size_t k = 0; k < plane; ++k) {
          pos_t_out.push_back(base);
          pos_h_out.push_back(base + static_cast<std::uint32_t>(k / gw));
          pos_w_out.push_back(base + static_cast<std::uint32_t>(k % gw));
        }
        pos += std::max(gh, gw);
        i += plane;
        ++img_idx;
        continue;
      }
    }
    pos_t_out.push_back(pos);
    pos_h_out.push_back(pos);
    pos_w_out.push_back(pos);
    ++pos;
    ++i;
  }
  return pos;
}

// ── Qwen4VisionEncoder implementation ────────────────────────────────────────

Qwen4VisionEncoder::~Qwen4VisionEncoder() { free_workspace(); }

void Qwen4VisionEncoder::free_workspace() {
#if GLITTER_HAS_CUDA
  if (ws_slab_) {
    cudaFree(ws_slab_);
    ws_slab_ = nullptr;
  }
  ws_patches_ = 0;
  ws_merged_ = 0;
  ws_rgb_bytes_ = 0;
  ws_resize_floats_ = 0;
#endif
  ws_bytes_ = 0;
}

bool Qwen4VisionEncoder::bind_weights(const Qwen4VisionConfig& cfg,
                                      const std::unordered_map<std::string, void*>& tensor_ptrs,
                                      std::string* err_out) {
  cfg_ = cfg;
  loaded_ = false;
  auto get = [&](const std::string& name) -> void* {
    auto it = tensor_ptrs.find(name);
    return (it != tensor_ptrs.end()) ? it->second : nullptr;
  };
  patch_embed_w_ = get("vis.patch_embed.proj.weight");
  patch_embed_b_ = get("vis.patch_embed.proj.bias");
  pos_embed_w_ = get("vis.pos_embed.weight");
  if (!patch_embed_w_ || !patch_embed_b_ || !pos_embed_w_) {
    // Vision tower is optional in text-only packs
    return true;
  }

  blocks_.clear();
  blocks_.resize(cfg_.depth);
  for (std::uint32_t i = 0; i < cfg_.depth; ++i) {
    const std::string p = "vis.blocks." + std::to_string(i) + ".";
    auto& b = blocks_[i];
    b.norm1_w = get(p + "norm1.weight");
    b.norm1_b = get(p + "norm1.bias");
    b.norm2_w = get(p + "norm2.weight");
    b.norm2_b = get(p + "norm2.bias");
    b.qkv_w = get(p + "attn.qkv.weight");
    b.qkv_b = get(p + "attn.qkv.bias");
    b.proj_w = get(p + "attn.proj.weight");
    b.proj_b = get(p + "attn.proj.bias");
    b.fc1_w = get(p + "mlp.linear_fc1.weight");
    b.fc1_b = get(p + "mlp.linear_fc1.bias");
    b.fc2_w = get(p + "mlp.linear_fc2.weight");
    b.fc2_b = get(p + "mlp.linear_fc2.bias");
    if (!b.norm1_w || !b.norm1_b || !b.norm2_w || !b.norm2_b || !b.qkv_w || !b.qkv_b ||
        !b.proj_w || !b.proj_b || !b.fc1_w || !b.fc1_b || !b.fc2_w || !b.fc2_b) {
      if (err_out) *err_out = "Qwen4VisionEncoder: incomplete block " + std::to_string(i) + " weights";
      return false;
    }
  }
  merger_norm_w_ = get("vis.merger.norm.weight");
  merger_norm_b_ = get("vis.merger.norm.bias");
  merger_fc1_w_ = get("vis.merger.linear_fc1.weight");
  merger_fc1_b_ = get("vis.merger.linear_fc1.bias");
  merger_fc2_w_ = get("vis.merger.linear_fc2.weight");
  merger_fc2_b_ = get("vis.merger.linear_fc2.bias");
  if (!merger_norm_w_ || !merger_norm_b_ || !merger_fc1_w_ || !merger_fc1_b_ || !merger_fc2_w_ ||
      !merger_fc2_b_) {
    if (err_out) *err_out = "Qwen4VisionEncoder: incomplete merger weights";
    return false;
  }
  loaded_ = true;
  return true;
}

bool Qwen4VisionEncoder::ensure_workspace(std::uint32_t need_patches, std::uint32_t need_merged,
                                          std::size_t need_rgb_bytes, std::size_t need_resize_floats,
                                          std::string* err_out) {
#if !GLITTER_HAS_CUDA
  (void)need_patches;
  (void)need_merged;
  (void)need_rgb_bytes;
  (void)need_resize_floats;
  (void)err_out;
  return true;
#else
  if (ws_slab_ && need_patches <= ws_patches_ && need_merged <= ws_merged_ &&
      need_rgb_bytes <= ws_rgb_bytes_ && need_resize_floats <= ws_resize_floats_) {
    return true;
  }
  free_workspace();
  ws_patches_ = std::max(need_patches, 2048u);
  ws_merged_ = std::max(need_merged, 512u);
  ws_rgb_bytes_ = std::max<std::size_t>(need_rgb_bytes, 4ull * 1024ull * 1024ull);
  ws_resize_floats_ = std::max<std::size_t>(need_resize_floats, 4ull * 1024ull * 1024ull);

  const std::size_t P = ws_patches_;
  const std::size_t MP = ws_merged_;
  const std::size_t H = cfg_.hidden_size;
  const std::size_t I = cfg_.intermediate_size;
  const std::size_t patch_dim = 3u * cfg_.temporal_patch_size * cfg_.patch_size * cfg_.patch_size;
  const std::size_t merge_in =
      static_cast<std::size_t>(cfg_.spatial_merge_size) * cfg_.spatial_merge_size * H;

  std::size_t off = 0;
  auto res = [&](std::size_t bytes) {
    const std::size_t cur = off;
    off = align256(off + bytes);
    return cur;
  };
  const std::size_t o_rgb = res(ws_rgb_bytes_);
  const std::size_t o_rtmp = res(ws_resize_floats_ * sizeof(float));
  const std::size_t o_patches = res(P * patch_dim * 2u);
  const std::size_t o_pos = res(P * H * 2u);
  const std::size_t o_rcos = res(P * cfg_.head_dim * 2u);
  const std::size_t o_rsin = res(P * cfg_.head_dim * 2u);
  const std::size_t o_h1 = res(P * H * 2u);
  const std::size_t o_h2 = res(P * H * 2u);
  const std::size_t o_qkv = res(P * 3u * H * 2u);
  const std::size_t o_qr = res(P * H * 2u);
  const std::size_t o_kr = res(P * H * 2u);
  const std::size_t o_aout = res(P * H * 2u);
  const std::size_t o_mlp = res(P * I * 2u);
  const std::size_t o_min = res(MP * merge_in * 2u);
  const std::size_t o_mfc1 = res(MP * merge_in * 2u);
  const std::size_t o_out = res(MP * cfg_.out_hidden_size * 2u);

  cudaError_t ce = cudaMalloc(&ws_slab_, off);
  if (ce != cudaSuccess) {
    ws_slab_ = nullptr;
    if (err_out) *err_out = std::string("Qwen4VisionEncoder cudaMalloc failed: ") + cudaGetErrorString(ce);
    return false;
  }
  ws_bytes_ = off;
  auto* base = static_cast<unsigned char*>(ws_slab_);
  d_rgb_ = reinterpret_cast<std::uint8_t*>(base + o_rgb);
  d_resize_tmp_ = reinterpret_cast<float*>(base + o_rtmp);
  d_patches_bf16_ = base + o_patches;
  d_pos_interp_ = base + o_pos;
  d_rope_cos_ = base + o_rcos;
  d_rope_sin_ = base + o_rsin;
  d_h1_ = base + o_h1;
  d_h2_ = base + o_h2;
  d_qkv_ = base + o_qkv;
  d_qr_ = base + o_qr;
  d_kr_ = base + o_kr;
  d_attn_out_ = base + o_aout;
  d_mlp_mid_ = base + o_mlp;
  d_merge_in_ = base + o_min;
  d_merge_fc1_ = base + o_mfc1;
  d_out_ = base + o_out;
  return true;
#endif
}

bool Qwen4VisionEncoder::encode_batched(const std::vector<DecodedImage>& images, void** out_dev_bf16,
                                        std::uint32_t& out_merged_rows, void* stream,
                                        std::string* err_out) {
#if !GLITTER_HAS_CUDA
  (void)images;
  (void)out_dev_bf16;
  (void)out_merged_rows;
  (void)stream;
  if (err_out) *err_out = "Qwen4VisionEncoder requires CUDA build";
  return false;
#else
  if (!loaded_) {
    if (err_out) *err_out = "SparkQwen pack has no vision tower loaded";
    return false;
  }
  if (images.empty()) {
    *out_dev_bf16 = nullptr;
    out_merged_rows = 0;
    return true;
  }

  std::uint32_t p_total = 0;
  std::uint32_t mp_total = 0;
  std::size_t max_rgb = 0;
  std::size_t max_rtmp = 0;
  std::vector<std::uint32_t> p_off, mp_off;
  p_off.reserve(images.size());
  mp_off.reserve(images.size());
  for (const auto& img : images) {
    p_off.push_back(p_total);
    mp_off.push_back(mp_total);
    p_total += img.grid_h * img.grid_w;
    mp_total += img.merged_pads;
    max_rgb = std::max(max_rgb, img.rgb.size());
    max_rtmp = std::max<std::size_t>(
        max_rtmp, static_cast<std::size_t>(img.height) * img.target_w * 3u);
  }

  if (!ensure_workspace(p_total, mp_total, max_rgb, max_rtmp, err_out)) return false;

  auto s = static_cast<cudaStream_t>(stream);
  const std::uint32_t H = cfg_.hidden_size;
  const std::uint32_t I = cfg_.intermediate_size;
  const std::uint32_t patch_dim = 3u * cfg_.temporal_patch_size * cfg_.patch_size * cfg_.patch_size;
  const std::uint32_t grid_n =
      static_cast<std::uint32_t>(std::lround(std::sqrt(static_cast<double>(cfg_.num_position_embeddings))));

  // 1. Per-image GPU resize+patchify + GPU bilinear pos_embed + 2D RoPE
  for (std::size_t i = 0; i < images.size(); ++i) {
    const auto& img = images[i];
    cudaMemcpyAsync(d_rgb_, img.rgb.data(), img.rgb.size(), cudaMemcpyHostToDevice, s);
    void* patch_dst = static_cast<unsigned char*>(d_patches_bf16_) +
                      static_cast<std::size_t>(p_off[i]) * patch_dim * 2u;
    launch_vision_resize_patchify_bf16(d_rgb_, d_resize_tmp_, patch_dst, img.width, img.height,
                                       img.target_w, img.target_h, cfg_.patch_size,
                                       cfg_.temporal_patch_size, s);
    void* pos_dst =
        static_cast<unsigned char*>(d_pos_interp_) + static_cast<std::size_t>(p_off[i]) * H * 2u;
    void* cos_dst = static_cast<unsigned char*>(d_rope_cos_) +
                    static_cast<std::size_t>(p_off[i]) * cfg_.head_dim * 2u;
    void* sin_dst = static_cast<unsigned char*>(d_rope_sin_) +
                    static_cast<std::size_t>(p_off[i]) * cfg_.head_dim * 2u;
    launch_vision_pos_and_rope(pos_embed_w_, pos_dst, cos_dst, sin_dst, grid_n, img.grid_h,
                               img.grid_w, H, cfg_.head_dim, s);
  }

  // 2. Batched patch_embed GEMM + pos_embed
  if (!launch_vision_cublaslt_bf16_gemm_bias(d_patches_bf16_, patch_embed_w_, patch_embed_b_, d_h1_,
                                             p_total, H, patch_dim, s)) {
    if (err_out) *err_out = "Qwen4VisionEncoder patch_embed GEMM failed";
    return false;
  }
  launch_vision_add_inplace(d_h1_, d_pos_interp_, p_total * H, s);

  // 3. 27 ViT blocks: M-agnostic GEMMs/norms batched over p_total, FlashAttn per image
  for (std::uint32_t bi = 0; bi < cfg_.depth; ++bi) {
    const auto& blk = blocks_[bi];
    launch_vision_layer_norm(d_h1_, d_h2_, blk.norm1_w, blk.norm1_b, p_total, H,
                             cfg_.layer_norm_eps, s);
    if (!launch_vision_cublaslt_bf16_gemm_bias(d_h2_, blk.qkv_w, blk.qkv_b, d_qkv_, p_total,
                                               3u * H, H, s)) {
      if (err_out) *err_out = "Qwen4VisionEncoder qkv GEMM failed";
      return false;
    }
    for (std::size_t i = 0; i < images.size(); ++i) {
      const std::uint32_t p_i = images[i].grid_h * images[i].grid_w;
      const void* qkv_i = static_cast<const unsigned char*>(d_qkv_) +
                          static_cast<std::size_t>(p_off[i]) * 3u * H * 2u;
      const void* cos_i = static_cast<const unsigned char*>(d_rope_cos_) +
                          static_cast<std::size_t>(p_off[i]) * cfg_.head_dim * 2u;
      const void* sin_i = static_cast<const unsigned char*>(d_rope_sin_) +
                          static_cast<std::size_t>(p_off[i]) * cfg_.head_dim * 2u;
      void* out_i =
          static_cast<unsigned char*>(d_attn_out_) + static_cast<std::size_t>(p_off[i]) * H * 2u;
      launch_vision_rope_flash_attn_d72(qkv_i, d_qr_, d_kr_, cos_i, sin_i, out_i, p_i,
                                        cfg_.num_heads, s);
    }
    if (!launch_vision_cublaslt_bf16_gemm_bias(d_attn_out_, blk.proj_w, blk.proj_b, d_h2_, p_total,
                                               H, H, s)) {
      if (err_out) *err_out = "Qwen4VisionEncoder proj GEMM failed";
      return false;
    }
    launch_vision_add_inplace(d_h1_, d_h2_, p_total * H, s);

    launch_vision_layer_norm(d_h1_, d_h2_, blk.norm2_w, blk.norm2_b, p_total, H,
                             cfg_.layer_norm_eps, s);
    if (!launch_vision_cublaslt_bf16_gemm_bias(d_h2_, blk.fc1_w, blk.fc1_b, d_mlp_mid_, p_total, I,
                                               H, s)) {
      if (err_out) *err_out = "Qwen4VisionEncoder fc1 GEMM failed";
      return false;
    }
    launch_vision_gelu_tanh(d_mlp_mid_, p_total * I, s);
    if (!launch_vision_cublaslt_bf16_gemm_bias(d_mlp_mid_, blk.fc2_w, blk.fc2_b, d_h2_, p_total, H,
                                               I, s)) {
      if (err_out) *err_out = "Qwen4VisionEncoder fc2 GEMM failed";
      return false;
    }
    launch_vision_add_inplace(d_h1_, d_h2_, p_total * H, s);
  }

  // 4. Final merger: batched per-patch norm -> per-image 2x2 merge -> batched fc1 + GELU + fc2 (2048)
  const std::uint32_t merge_in = cfg_.spatial_merge_size * cfg_.spatial_merge_size * H;  // 4608
  launch_vision_layer_norm(d_h1_, d_h1_, merger_norm_w_, merger_norm_b_, p_total, H,
                           cfg_.layer_norm_eps, s);
  for (std::size_t i = 0; i < images.size(); ++i) {
    const void* src_i =
        static_cast<const unsigned char*>(d_h1_) + static_cast<std::size_t>(p_off[i]) * H * 2u;
    void* dst_i = static_cast<unsigned char*>(d_merge_in_) +
                  static_cast<std::size_t>(mp_off[i]) * merge_in * 2u;
    launch_vision_spatial_merge(src_i, dst_i, images[i].grid_h, images[i].grid_w, H,
                                cfg_.spatial_merge_size, s);
  }
  if (!launch_vision_cublaslt_bf16_gemm_bias(d_merge_in_, merger_fc1_w_, merger_fc1_b_, d_merge_fc1_,
                                             mp_total, merge_in, merge_in, s)) {
    if (err_out) *err_out = "Qwen4VisionEncoder merger fc1 GEMM failed";
    return false;
  }
  launch_vision_gelu_tanh(d_merge_fc1_, mp_total * merge_in, s);
  if (!launch_vision_cublaslt_bf16_gemm_bias(d_merge_fc1_, merger_fc2_w_, merger_fc2_b_, d_out_,
                                             mp_total, cfg_.out_hidden_size, merge_in, s)) {
    if (err_out) *err_out = "Qwen4VisionEncoder merger fc2 GEMM failed";
    return false;
  }

  *out_dev_bf16 = d_out_;
  out_merged_rows = mp_total;
  return true;
#endif
}

}  // namespace glitter::sparkqwen
