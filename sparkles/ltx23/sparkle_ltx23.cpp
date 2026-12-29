#include "ltx23.hpp"
#include "adaptive_cut.hpp"
#if GLITTER_HAS_CUDA
#include "kernels_ltx23.hpp"
#endif

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <sstream>

#if GLITTER_HAS_ZLIB
#include <zlib.h>
#endif

#if GLITTER_HAS_JPEG
#include <jpeglib.h>
#include <setjmp.h>
#endif

#include "glitter/audio_io.hpp"
#include "glitter/clip_tone.hpp"
#include "glitter/film_pass.hpp"
#include "glitter/sparkle.hpp"

namespace glitter {

namespace {

// 1 + 8 * (T - 1) frames. Above the one-shot budget retain the standard chunk schedule.
constexpr int cinema_latents(int frames, std::string_view setting) {
  const int limit = setting == "64" ? 64 : (setting == "32" ? 32 : 16);
  if (limit == 16 || frames <= 129 || frames > 1 + (limit - 1) * 8 + 1) return 16;
  return std::clamp(1 + (frames - 1 + 4) / 8, 17, limit);
}
static_assert(cinema_latents(250, "") == 16 && cinema_latents(125, "64") == 16);
static_assert(cinema_latents(250, "32") == 32 && cinema_latents(500, "32") == 16);
static_assert(cinema_latents(500, "64") == 63 && cinema_latents(505, "64") == 64);
static_assert(cinema_latents(510, "64") == 16 && cinema_latents(250, "96") == 16);

inline std::uint32_t ltx_read_be32(const std::uint8_t* p) noexcept {
  return (static_cast<std::uint32_t>(p[0]) << 24) | (static_cast<std::uint32_t>(p[1]) << 16) |
         (static_cast<std::uint32_t>(p[2]) << 8) | static_cast<std::uint32_t>(p[3]);
}

inline std::uint8_t ltx_paeth(int a, int b, int c) noexcept {
  const int p = a + b - c;
  const int pa = std::abs(p - a);
  const int pb = std::abs(p - b);
  const int pc = std::abs(p - c);
  if (pa <= pb && pa <= pc) return static_cast<std::uint8_t>(a);
  if (pb <= pc) return static_cast<std::uint8_t>(b);
  return static_cast<std::uint8_t>(c);
}

#if GLITTER_HAS_JPEG
struct LtxJpegErr {
  jpeg_error_mgr pub;
  jmp_buf jb;
};
void ltx_jpeg_err_exit(j_common_ptr cinfo) {
  auto* my = reinterpret_cast<LtxJpegErr*>(cinfo->err);
  longjmp(my->jb, 1);
}
#endif

bool ltx_base64_decode(std::string_view in, std::vector<std::uint8_t>& out) {
  static constexpr int8_t kInv[256] = {
      -1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,
      -1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,
      -1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,62,-1,-1,-1,63,
      52,53,54,55,56,57,58,59,60,61,-1,-1,-1,-1,-1,-1,
      -1, 0, 1, 2, 3, 4, 5, 6, 7, 8, 9,10,11,12,13,14,
      15,16,17,18,19,20,21,22,23,24,25,-1,-1,-1,-1,-1,
      -1,26,27,28,29,30,31,32,33,34,35,36,37,38,39,40,
      41,42,43,44,45,46,47,48,49,50,51,-1,-1,-1,-1,-1,
      -1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,
      -1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,
      -1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,
      -1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,
      -1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,
      -1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,
      -1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,
      -1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,
  };
  if (const auto comma = in.find(','); comma != std::string_view::npos && comma < 64) {
    in.remove_prefix(comma + 1);
  }
  out.clear();
  out.reserve((in.size() * 3) / 4);
  int val = 0, valb = -8;
  for (unsigned char c : in) {
    if (c == '=') break;
    const int d = kInv[c];
    if (d < 0) continue;
    val = (val << 6) + d;
    valb += 6;
    if (valb >= 0) {
      out.push_back(static_cast<std::uint8_t>((val >> valb) & 0xFF));
      valb -= 8;
    }
  }
  return !out.empty();
}

bool decode_image_bytes_rgb24(const std::uint8_t* data, std::size_t len,
                              std::vector<std::uint8_t>& rgb_out, int& w_out, int& h_out,
                              std::string* err_out) {
  if (!data || len < 8) {
    if (err_out) *err_out = "empty image buffer";
    return false;
  }
  // 1. P6 PPM
  if (len >= 9 && data[0] == 'P' && data[1] == '6' &&
      (data[2] == '\n' || data[2] == ' ' || data[2] == '\r')) {
    std::size_t pos = 2;
    auto skip_ws = [&]() {
      while (pos < len) {
        if (data[pos] == '#') {
          while (pos < len && data[pos] != '\n') ++pos;
        } else if (data[pos] == ' ' || data[pos] == '\t' || data[pos] == '\r' ||
                   data[pos] == '\n') {
          ++pos;
        } else {
          break;
        }
      }
    };
    auto read_int = [&]() -> int {
      skip_ws();
      int v = 0;
      while (pos < len && data[pos] >= '0' && data[pos] <= '9') v = v * 10 + (data[pos++] - '0');
      return v;
    };
    const int w = read_int();
    const int h = read_int();
    const int mv = read_int();
    if (pos < len) ++pos;
    if (w <= 0 || h <= 0 || mv != 255 || pos + static_cast<std::size_t>(w) * h * 3 > len) {
      if (err_out) *err_out = "invalid P6 PPM";
      return false;
    }
    w_out = w;
    h_out = h;
    rgb_out.assign(data + pos, data + pos + static_cast<std::size_t>(w) * h * 3);
    return true;
  }
  // 2. PNG
  if (std::memcmp(data, "\x89PNG\r\n\x1a\n", 8) == 0) {
#if !GLITTER_HAS_ZLIB
    if (err_out) *err_out = "PNG decoding requires zlib";
    return false;
#else
    std::size_t pos = 8;
    int w = 0, h = 0, bd = 0, ct = 0;
    std::vector<std::uint8_t> idat;
    while (pos + 12 <= len) {
      const std::uint32_t clen = ltx_read_be32(data + pos);
      const char* ctype = reinterpret_cast<const char*>(data + pos + 4);
      pos += 8;
      if (pos + clen + 4 > len) break;
      if (std::memcmp(ctype, "IHDR", 4) == 0 && clen >= 13) {
        w = static_cast<int>(ltx_read_be32(data + pos));
        h = static_cast<int>(ltx_read_be32(data + pos + 4));
        bd = data[pos + 8];
        ct = data[pos + 9];
      } else if (std::memcmp(ctype, "IDAT", 4) == 0) {
        idat.insert(idat.end(), data + pos, data + pos + clen);
      } else if (std::memcmp(ctype, "IEND", 4) == 0) {
        break;
      }
      pos += clen + 4;
    }
    if (w <= 0 || h <= 0 || bd != 8 || (ct != 2 && ct != 6 && ct != 0 && ct != 4)) {
      if (err_out) *err_out = "unsupported PNG format";
      return false;
    }
    const int bpp = (ct == 6) ? 4 : (ct == 2 ? 3 : (ct == 4 ? 2 : 1));
    const std::size_t stride = static_cast<std::size_t>(w) * bpp;
    std::vector<std::uint8_t> raw(static_cast<std::size_t>(h) * (1 + stride));
    uLongf dest_len = static_cast<uLongf>(raw.size());
    if (::uncompress(raw.data(), &dest_len, idat.data(), static_cast<uLong>(idat.size())) != Z_OK) {
      if (err_out) *err_out = "PNG uncompress failed";
      return false;
    }
    std::vector<std::uint8_t> cur(stride, 0), prev(stride, 0);
    rgb_out.resize(static_cast<std::size_t>(w) * h * 3);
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
        else if (flt == 4) v = static_cast<std::uint8_t>(v + ltx_paeth(a, b, c));
        cur[i] = v;
      }
      std::uint8_t* dst = rgb_out.data() + static_cast<std::size_t>(y) * w * 3;
      for (int x = 0; x < w; ++x) {
        if (bpp >= 3) {
          dst[x * 3 + 0] = cur[x * bpp + 0];
          dst[x * 3 + 1] = cur[x * bpp + 1];
          dst[x * 3 + 2] = cur[x * bpp + 2];
        } else {
          dst[x * 3 + 0] = dst[x * 3 + 1] = dst[x * 3 + 2] = cur[x * bpp];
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
    LtxJpegErr jerr{};
    cinfo.err = jpeg_std_error(&jerr.pub);
    jerr.pub.error_exit = ltx_jpeg_err_exit;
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
    rgb_out.resize(static_cast<std::size_t>(w_out) * h_out * 3);
    while (cinfo.output_scanline < cinfo.output_height) {
      JSAMPROW rp[1] = {rgb_out.data() + static_cast<std::size_t>(cinfo.output_scanline) * w_out * 3};
      jpeg_read_scanlines(&cinfo, rp, 1);
    }
    jpeg_finish_decompress(&cinfo);
    jpeg_destroy_decompress(&cinfo);
    return true;
#endif
  }
  if (err_out) *err_out = "unsupported image format (expected PNG, JPEG, or P6 PPM)";
  return false;
}

bool decode_image_file_rgb24(const std::string& path, std::vector<std::uint8_t>& rgb_out,
                             int& w_out, int& h_out, std::string* err_out) {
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
  return decode_image_bytes_rgb24(buf.data(), buf.size(), rgb_out, w_out, h_out, err_out);
}

bool read_raw_rgb24(const std::string& path, int w, int h, std::vector<std::uint8_t>& rgb_out,
                    std::string* err_out) {
  std::ifstream ifs(path, std::ios::binary);
  if (!ifs) {
    if (err_out) *err_out = "failed to open raw RGB24 file: " + path;
    return false;
  }
  rgb_out.resize(static_cast<std::size_t>(w) * h * 3);
  if (!ifs.read(reinterpret_cast<char*>(rgb_out.data()),
                static_cast<std::streamsize>(rgb_out.size()))) {
    if (err_out) *err_out = "truncated raw RGB24 file: " + path;
    return false;
  }
  return true;
}

/// How the full model is asked for a film: many guided steps, and a prompt to stay away from.
struct GuidedArgs {
  static constexpr int kFinisherAlone = 8;  // the distilled model's whole schedule
  int steps{0}, negative_steps{0}, finish_steps{0};
  double guidance{Ltx23RunConfig{}.guidance};
  std::string negative;

  bool read(std::string_view args, bool has_finisher, std::string* err_out) {
    (void)json::get_int(args, "guided_steps", steps);
    (void)json::get_int(args, "negative_steps", negative_steps);
    (void)json::get_int(args, "finish_steps", finish_steps);
    (void)json::get_number(args, "guidance", guidance);
    (void)json::get_string(args, "negative", negative);
    if (steps != 0 && (steps < 2 || steps > 60 || negative.empty())) {
      if (err_out) *err_out = "guided_steps must be 2 to 60, with a negative prompt";
      return false;
    }
    if (finish_steps < 0 || finish_steps > kFinisherAlone || (finish_steps > 0 && (steps == 0 || !has_finisher))) {
      if (err_out) *err_out = "finish_steps must be 0 to 8, with guided_steps, and with a finisher_glit in the pack";
      return false;
    }
    return true;
  }
  void put(Ltx23RunConfig& to) const {
    to.guided_steps = steps;
    to.negative_steps = negative_steps;
    to.finish_steps = finish_steps;
    to.guidance = static_cast<float>(guidance);
  }
};

bool probe_ltx23(const SparklePack& pack, SparkleFootprint* out, std::string* err_out) {
  if (pack.weights_path.empty()) {
    if (err_out) *err_out = "LTX-2.3 SparklePack missing weights (.glit)";
    return false;
  }
  for (const std::string& path : {pack.weights_path, pack.asset("finisher_glit")}) {
    if (path.empty()) continue;
    GlitFile gf;
    if (!gf.open(path, err_out)) return false;
    const bool scaled = gf.metadata_json().find("\"nvfp4\"") != std::string_view::npos ||
                        gf.metadata_json().find("\"mxfp8\"") != std::string_view::npos;
    // Pre-swizzled 128x4 NVFP4 SFB scales (~1.25 GiB) + calibrated NVFP4 gate weights (~42 MiB).
    out->weight_bytes += gf.payload_bytes() + (scaled ? (1464ull * 1024ull * 1024ull) : 0ull);
  }
  // Workspace slab (~1.1 GiB) + TRT VideoDec/VideoEnc/AudioEnc plans (~1.8 GiB)
  out->private_state_bytes = 3072ull * 1024ull * 1024ull;
  out->scratch_bytes = 16ull * 1024ull * 1024ull;
  out->kv_bytes_min = 0;
  out->kv_bytes_ideal = 0;
  return true;
}

ModelSlot* create_ltx23(ModelId id, const char* name) {
#ifdef GLITTER_LTX_IS_25
  return new Ltx23ModelSlot(id, name ? name : "ltx25-22b");
#else
  return new Ltx23ModelSlot(id, name ? name : "ltx23-22b");
#endif
}

void destroy_ltx23(ModelSlot* slot) { delete slot; }

#ifdef GLITTER_LTX_IS_25
const GlitterSparkleV1 kLtx23SparkleDesc{
    kSparkleAbiVersion,
    "ltx25",
    "ltx2.5,ltx25_nvfp4,ltx25_bf16,ltx25_22b",
    "0.2.5",
    ModelKind::VideoDit,
    kSparkleCapCudaGraph | kSparkleCapTrt | kSparkleCapLiveSwitch,
    &probe_ltx23,
    &create_ltx23,
    &destroy_ltx23,
};
#else
const GlitterSparkleV1 kLtx23SparkleDesc{
    kSparkleAbiVersion,
    "ltx23",
    "ltx2.3,ltx23_nvfp4,ltx23_bf16,ltx23_22b",
    "0.1.0",
    ModelKind::VideoDit,
    kSparkleCapCudaGraph | kSparkleCapTrt | kSparkleCapLiveSwitch,
    &probe_ltx23,
    &create_ltx23,
    &destroy_ltx23,
};
#endif

}  // namespace

bool Ltx23ModelSlot::load_pack(const SparklePack& pack, SparkleRuntime& rt, std::string* err_out) {
  if (!rt.cuda || !rt.weights) {
    if (err_out) *err_out = "LTX-2.3 load_pack requires cuda and weights";
    return false;
  }
  cuda_ref_ = rt.cuda;
  bus_ref_ = rt.bus;
  gpu_yield_ = rt.gpu_yield;

  rcfg_.width = pack.option_int("width", 512);
  rcfg_.height = pack.option_int("height", 512);
  const bool hint_ltx25 = (pack.arch == "ltx25");
  rcfg_.t_lat = pack.option_int("t_lat", 10);
  rcfg_.carry_lat = pack.option_int("carry_lat", hint_ltx25 ? 2 : 3);
  rcfg_.num_steps = pack.option_int("steps", hint_ltx25 ? 5 : 4);
  rcfg_.audio_mode = pack.option_int("audio_mode", 0);
  rcfg_.max_ctx = pack.option_int("max_ctx", 256);
  rcfg_.kv_carry_from_step = pack.option_int("kv_carry_from_step", hint_ltx25 ? 1 : 0);
  rcfg_.v2a_steps = pack.option_int("v2a_steps", 1);
  rcfg_.ref_guide_neg1 = pack.option_bool("ref_guide_neg1", false);
  rcfg_.ref_kv_sink = pack.option_bool("ref_kv_sink", true);
  // Official LTX-2.3 H.264 CRF-33 conditioning keeps ImageReplace(0) and ImageGuide(-1) on-manifold
  // so LTX-2.3 animates full head/mouth motion instead of freezing on an uncompressed still prior!
  rcfg_.ref_crf = pack.option_int("ref_crf", 33);
  if (const char* env_crf = std::getenv("GLITTER_LTX23_REF_CRF")) {
    rcfg_.ref_crf = std::atoi(env_crf);
  }
  rcfg_.overlap_blend = pack.option_int("overlap_blend", rcfg_.carry_lat == 2 ? 9 : 17);
  rcfg_.audio_lookback_lat = pack.option_int("audio_lookback_lat", 16);
  rcfg_.adaptive_steps = pack.option_bool("adaptive_steps", hint_ltx25 && rcfg_.num_steps == 5);
  rcfg_.min_steps = pack.option_int("min_steps", (hint_ltx25 && rcfg_.num_steps == 5) ? 4 : rcfg_.num_steps);
  rcfg_.cache_idle_loop = pack.option_bool("cache_idle_loop", false);
  rcfg_.carry_anchor_alpha = 0.18f;
  if (const std::string ca = pack.option("carry_anchor_alpha"); !ca.empty()) {
    rcfg_.carry_anchor_alpha = static_cast<float>(std::atof(ca.c_str()));
  }
  if (const std::string tp = pack.option("ref_kv_t_pos"); !tp.empty()) {
    rcfg_.ref_kv_t_pos = static_cast<float>(std::atof(tp.c_str()));
  }
  rcfg_.ref_kv_log2_bias = -0.8f;
  if (const std::string lb = pack.option("ref_kv_log2_bias"); !lb.empty()) {
    rcfg_.ref_kv_log2_bias = static_cast<float>(std::atof(lb.c_str()));
  }
  rcfg_.ref_kv_min_step = pack.option_int("ref_kv_min_step", 1);
  rcfg_.ref_kv_max_step = pack.option_int("ref_kv_max_step", 2);
  rcfg_.ref_kv_skip_lat = pack.option_int("ref_kv_skip_lat", 0);
  if (const std::string rs = pack.option("ref_kv_ramp_span"); !rs.empty()) {
    rcfg_.ref_kv_ramp_span = static_cast<float>(std::atof(rs.c_str()));
  }
  rcfg_.pixel_bridge_carry = pack.option_bool("pixel_bridge_carry", false);
  rcfg_.ref_kv_from_chunk0 = pack.option_bool("ref_kv_from_chunk0", false);
  rcfg_.ref_kv_cap_step = pack.option_int("ref_kv_cap_step", -1);

  pack_dir_ = std::filesystem::path(pack.weights_path).parent_path().string();
  const std::string prompts = pack.asset("prompts_glit");
  const std::string vdec = pack.asset("vae_dec_plan");
  const std::string venc = pack.asset("vae_enc_plan");
  const std::string aenc = pack.asset("audio_enc_plan");
  if (const std::string quick = pack.asset("finisher_glit");
      !quick.empty() && !load_finisher(quick, *rt.weights, *rt.cuda, err_out)) {
    return false;
  }
  if (!load(pack.weights_path, prompts, vdec, venc, aenc, *rt.weights, *rt.cuda, err_out,
            /*init_default_prompt=*/false)) {
    return false;
  }

  // LTX-2.5 uses Rectified-Flow Ancestral (SDE) Euler (eta=1.0, s_noise=1.0) on all >=4-step
  // schedules (matching Lightricks `ANCESTRAL_SAMPLER_SINCE_VERSION = (2, 5)`). Running LTX-2.5
  // at eta=0.0 degrades faces and causes zoom drift; 5-step eta=1.0 + kv_carry_from_step=1 + BF16
  // attention achieves 28.8 fps real-time at cinema quality!
  rcfg_.ancestral_eta = (cfg_.is_ltx25 && rcfg_.num_steps >= 4) ? 1.0f : 0.0f;
  rcfg_.ancestral_s_noise = 1.0f;
  if (const std::string eta_s = pack.option("ancestral_eta"); !eta_s.empty()) {
    const float parsed_eta = std::clamp(static_cast<float>(std::atof(eta_s.c_str())), 0.0f, 1.0f);
    rcfg_.ancestral_eta = (rcfg_.num_steps >= 4) ? parsed_eta : 0.0f;
  }
  if (const std::string sn_s = pack.option("ancestral_s_noise"); !sn_s.empty()) {
    rcfg_.ancestral_s_noise = std::clamp(static_cast<float>(std::atof(sn_s.c_str())), 0.0f, 2.0f);
  }
  rcfg_.use_fp8_attn = pack.option_bool("use_fp8_attn", true);

  const std::string def_prompt = pack.option("prompt");

  // Load all declared per-entity reference portraits (`assets["ref.<entity>"]`) plus optional
  // `default_ref`/`ref_image` fallback so multi-entity packs start live-ready!
  auto register_ref_asset = [&](const std::string& eid, const std::string& path, bool activate) {
    if (eid.empty() || path.empty()) return;
    std::vector<std::uint8_t> rgb;
    int rw = 0, rh = 0;
    std::string ref_err;
    if (!decode_image_file_rgb24(path, rgb, rw, rh, &ref_err)) return;
    std::string ep_prompt = pack.option("prompt." + eid);
    if (ep_prompt.empty() && prompts_.count(eid + "_talk") > 0) ep_prompt = eid + "_talk";
    if (ep_prompt.empty() && !def_prompt.empty() && prompts_.count(def_prompt) > 0) {
      ep_prompt = def_prompt;
    }
    if (ep_prompt.empty() && !prompts_.empty()) ep_prompt = prompts_.begin()->first;
    if (activate && rt.cuda->ready()) {
      if (!ep_prompt.empty() && prompts_.count(ep_prompt) > 0 && ep_prompt != active_prompt_) {
        (void)set_prompt(ep_prompt, *rt.cuda, nullptr);
      }
      (void)set_reference_rgb24(rgb.data(), rw, rh, *rt.cuda, &ref_err);
      active_entity_ = eid;
      active_scene_ = "home";
    }
    EntityProfile ep;
    ep.id = eid;
    ep.ref_path = path;
    ep.prompt = ep_prompt;
    ep.ref_rgb = std::move(rgb);
    ep.ref_w = rw;
    ep.ref_h = rh;
    entities_[eid] = std::move(ep);
  };

  const std::string default_ent = pack.option("default_entity", "default");
  for (const auto& [k, v] : pack.assets) {
    if (k.rfind("ref.", 0) == 0 && k.size() > 4) {
      const std::string eid = k.substr(4);
      register_ref_asset(eid, pack.asset(k), eid == default_ent);
    }
  }
  if (!has_ref_latent_) {
    std::string def_ref = pack.asset("default_ref");
    if (def_ref.empty()) def_ref = pack.asset("ref_image");
    if (!def_ref.empty()) {
      register_ref_asset(default_ent, def_ref, true);
    } else if (!entities_.empty() && rt.cuda->ready()) {
      auto& first = entities_.begin()->second;
      if (!first.ref_rgb.empty()) {
        if (!first.prompt.empty() && prompts_.count(first.prompt) > 0 &&
            first.prompt != active_prompt_) {
          (void)set_prompt(first.prompt, *rt.cuda, nullptr);
        }
        (void)set_reference_rgb24(first.ref_rgb.data(), first.ref_w, first.ref_h, *rt.cuda, nullptr);
        active_entity_ = first.id;
        active_scene_ = "home";
      }
    }
  }
  if (!prompt_kv_valid_ && !prompts_.empty()) {
    const std::string fallback_p =
        (!def_prompt.empty() && prompts_.count(def_prompt) > 0) ? def_prompt : prompts_.begin()->first;
    if (!set_prompt(fallback_p, *rt.cuda, err_out)) return false;
  }
  return true;
}

void Ltx23ModelSlot::unload(SparkleRuntime& /*rt*/) noexcept {
#if GLITTER_HAS_CUDA
  invalidate_graphs();
#endif
  vae_dec_trt_.release();
  vae_enc_trt_.release();
  audio_enc_trt_.release();
  work_slab_.release();
  blocks_.clear();
  prompts_.clear();
  entities_.clear();
  pending_live_chunks_.clear();
  rendered_chunks_.clear();
  rendered_timings_.clear();
  rendered_clips_.clear();
  rendered_is_speech_.clear();
  cached_idle_chunk_.clear();
  cached_idle_valid_ = false;
  live_stage_ = LiveStage::Idle;
  parked_.reset();
  cuda_ref_ = nullptr;
  bus_ref_ = nullptr;
  gpu_yield_ = nullptr;
}

void Ltx23ModelSlot::go_back_to(const Ltx23RunConfig& cfg, const std::string& prompt, bool reconfigure) {
  if (!cuda_ref_ || !cuda_ref_->ready()) return;
#if GLITTER_HAS_CUDA
  (void)set_guide_rope_frame(0, -1, cuda_ref_->stream());
#endif
  if (reconfigure) (void)configure(cfg, *cuda_ref_, nullptr);
  if (!prompt.empty() && prompt != active_prompt_ && prompts_.count(prompt) > 0) {
    (void)set_prompt(prompt, *cuda_ref_, nullptr);
  }
}

bool Ltx23ModelSlot::command(std::string_view cmd, std::string_view json_args,
                             std::string* json_out, std::vector<std::byte>* bin_out,
                             std::string* err_out) {
  // Setting the model up for a take and back costs as much as half the take. Between takes made
  // while somebody waits it stays as it is, until something else needs it.
  bool park = false;
  if (cmd == "render_forge_clip") (void)json::get_bool(json_args, "park", park);
  if (parked_ && !park && !filming_ && cmd != "status" && cmd != "list_prompts" && cmd != "register_prompt" &&
      cmd != "entity_ref" && cmd != "cancel_idle" && cmd != "pop_chunk" && cmd != "barge_in") {
    const auto back = *std::exchange(parked_, std::nullopt);
    go_back_to(back.first, back.second, true);
  }
  if (cmd == "status") {
    const double n_ch = std::max(1, chunks_rendered_);
    const double avg_ms = chunks_rendered_ > 0 ? sum_chunk_ms_ / n_ch : 0.0;
    const double avg_dit = chunks_rendered_ > 0 ? sum_dit_ms_ / n_ch : 0.0;
    const double avg_vae = chunks_rendered_ > 0 ? sum_vae_ms_ / n_ch : 0.0;
    const double avg_pre = chunks_rendered_ > 0 ? sum_pre_ms_ / n_ch : 0.0;
    const int new_f = std::max(1, (rcfg_.t_lat - std::max(1, rcfg_.carry_lat)) * 8);
    const double cur_chunk_ms =
        last_live_timings_.total_ms > 0.0 ? last_live_timings_.total_ms : avg_ms;
    const double cur_dit_ms =
        last_live_timings_.dit_ms > 0.0 ? last_live_timings_.dit_ms : avg_dit;
    const double cur_vae_ms =
        last_live_timings_.vae_dec_ms > 0.0 ? last_live_timings_.vae_dec_ms : avg_vae;
    std::ostringstream ss;
    const char* arch_str = cfg_.is_ltx25 ? "ltx25" : "ltx23";
    const char* tier_str = cfg_.is_ltx25 ? "openworld-ltx25" : "openworld-ltx23";
    int bf16_blocks = 0;
    for (const auto& blk : blocks_) {
      if (!blk.v1.qkv.is_nvfp4) ++bf16_blocks;
    }
    ss << "{\"arch\":\"" << arch_str << "\",\"pack_tier\":\"" << tier_str << "\""
       << ",\"model_version\":\"" << json::escape(cfg_.model_version) << "\""
       << ",\"is_nvfp4\":" << (cfg_.is_nvfp4 ? "true" : "false")
       << ",\"bf16_blocks\":" << bf16_blocks
       << ",\"use_fp8_attn\":" << (rcfg_.use_fp8_attn ? "true" : "false")
       << ",\"has_keyframe_emb\":" << (v_keyframe_emb_ ? "true" : "false")
       << ",\"has_gpu_yield\":" << ((gpu_yield_ && gpu_yield_->fn) ? "true" : "false")
       << ",\"ancestral_eta\":" << rcfg_.ancestral_eta
       << ",\"ancestral_s_noise\":" << rcfg_.ancestral_s_noise
       << ",\"width\":" << rcfg_.width
       << ",\"height\":" << rcfg_.height
       << ",\"fps\":" << cfg_.fps
       << ",\"t_lat\":" << rcfg_.t_lat
       << ",\"carry_lat\":" << rcfg_.carry_lat
       << ",\"chunk_frames\":" << new_f
       << ",\"steps\":" << rcfg_.num_steps
       << ",\"active_steps\":" << active_steps_
       << ",\"adaptive_steps\":" << (rcfg_.adaptive_steps ? "true" : "false")
       << ",\"min_steps\":" << rcfg_.min_steps
       << ",\"adaptive_degrades\":" << adaptive_degrades_
       << ",\"adaptive_recoveries\":" << adaptive_recoveries_
       << ",\"dit_slices\":" << kDitSlices
       << ",\"max_ctx\":" << rcfg_.max_ctx
       << ",\"kv_carry_from_step\":" << rcfg_.kv_carry_from_step
       << ",\"v2a_steps\":" << rcfg_.v2a_steps
       << ",\"ref_crf\":" << rcfg_.ref_crf
       << ",\"carry_anchor_alpha\":" << rcfg_.carry_anchor_alpha
       << ",\"has_carry_anchor\":" << (has_carry_anchor_ ? "true" : "false")
       << ",\"drift_anchor_applies\":" << drift_anchor_applies_
       << ",\"ref_guide_neg1\":" << (rcfg_.ref_guide_neg1 ? "true" : "false")
       << ",\"ref_kv_sink\":" << (rcfg_.ref_kv_sink ? "true" : "false")
       << ",\"has_ref_kv\":" << (has_ref_kv_ ? "true" : "false")
       << ",\"ref_kv_t_pos\":" << rcfg_.ref_kv_t_pos
       << ",\"ref_kv_log2_bias\":" << rcfg_.ref_kv_log2_bias
       << ",\"ref_kv_min_step\":" << rcfg_.ref_kv_min_step
       << ",\"ref_kv_max_step\":" << rcfg_.ref_kv_max_step
       << ",\"overlap_blend\":" << rcfg_.overlap_blend
       << ",\"audio_lookback_lat\":" << rcfg_.audio_lookback_lat
       << ",\"active_ctx_len\":" << active_ctx_len_
       << ",\"active_entity\":\"" << json::escape(active_entity_) << "\""
       << ",\"active_mood\":\"" << json::escape(active_mood_) << "\""
       << ",\"active_scene\":\"" << json::escape(active_scene_) << "\""
       << ",\"active_clip\":\"" << json::escape(active_clip_name_) << "\""
       << ",\"active_prompt\":\"" << json::escape(active_prompt_) << "\""
       << ",\"available_entities\":[";
    if (entities_.empty()) {
      ss << "\"" << json::escape(active_entity_) << "\"";
    } else {
      std::vector<std::string> enames;
      for (const auto& [k, _] : entities_) enames.push_back(k);
      std::sort(enames.begin(), enames.end());
      for (std::size_t i = 0; i < enames.size(); ++i) {
        if (i > 0) ss << ",";
        ss << "\"" << json::escape(enames[i]) << "\"";
      }
    }
    ss << "],\"available_moods\":[\"neutral\",\"warm\",\"engaged\",\"playful\",\"focused\"]"
       << ",\"wander_gestures\":[]"
       << ",\"available_prompts\":[";
    std::vector<std::string> pnames;
    for (const auto& [k, _] : prompts_) pnames.push_back(k);
    std::sort(pnames.begin(), pnames.end());
    for (std::size_t i = 0; i < pnames.size(); ++i) {
      if (i > 0) ss << ",";
      ss << "\"" << json::escape(pnames[i]) << "\"";
    }
    ss << "],\"has_ref\":" << (has_ref_latent_ ? "true" : "false")
       << ",\"live_world\":" << (live_world_mode_ ? "true" : "false")
       << ",\"cached_idle_valid\":" << (cached_idle_valid_ ? "true" : "false")
       << ",\"buffered_frames\":" << live_buffered_frames_
       << ",\"chunks_rendered\":" << chunks_rendered_
       << ",\"avg_prepass_ms\":" << avg_pre
       << ",\"avg_dit_ms\":" << avg_dit
       << ",\"avg_dit_step_ms\":" << (avg_dit / std::max(1, active_steps_))
       << ",\"avg_vae_ms\":" << avg_vae
       << ",\"avg_chunk_ms\":" << avg_ms
       << ",\"chunk_ms\":" << cur_chunk_ms
       << ",\"dit4_ms\":" << cur_dit_ms
       << ",\"vae_ms\":" << cur_vae_ms
       << ",\"w2v_ms\":" << last_live_timings_.audio_mel_ms
       << ",\"proj_ms\":" << last_live_timings_.audio_vae_ms
       << ",\"idle_ms\":" << (cached_idle_valid_ ? 0.5 : cur_chunk_ms)
       << ",\"render_fps\":"
       << (avg_ms > 0.0 ? (static_cast<double>(new_f) * 1000.0 / avg_ms) : 0.0)
       << ",\"weight_bytes\":" << weight_bytes_ << "}";
    if (json_out) *json_out = ss.str();
    return true;
  }

  if (cmd == "set_prompt") {
    if (!cuda_ref_) {
      if (err_out) *err_out = "LTX-2.3 set_prompt requires runtime context";
      return false;
    }
    std::string pname;
    if (!json::get_string(json_args, "prompt", pname) || pname.empty()) {
      if (err_out) *err_out = "set_prompt requires \"prompt\"";
      return false;
    }
    if (!set_prompt(pname, *cuda_ref_, err_out)) return false;
    if (json_out) *json_out = "{\"ok\":true,\"prompt\":\"" + json::escape(pname) + "\"}";
    return true;
  }

  if (cmd == "set_config") {
    if (!cuda_ref_) {
      if (err_out) *err_out = "LTX-2.3 set_config requires runtime context";
      return false;
    }
    Ltx23RunConfig next = rcfg_;
    (void)json::get_int(json_args, "width", next.width);
    (void)json::get_int(json_args, "height", next.height);
    (void)json::get_int(json_args, "t_lat", next.t_lat);
    (void)json::get_int(json_args, "carry_lat", next.carry_lat);
    (void)json::get_int(json_args, "steps", next.num_steps);
    (void)json::get_int(json_args, "audio_mode", next.audio_mode);
    (void)json::get_int(json_args, "max_ctx", next.max_ctx);
    (void)json::get_int(json_args, "kv_carry_from_step", next.kv_carry_from_step);
    (void)json::get_int(json_args, "v2a_steps", next.v2a_steps);
    double eta_d = -1.0, sn_d = -1.0;
    if (json::get_number(json_args, "ancestral_eta", eta_d) && eta_d >= 0.0) {
      next.ancestral_eta = std::clamp(static_cast<float>(eta_d), 0.0f, 1.0f);
    }
    if (json::get_number(json_args, "ancestral_s_noise", sn_d) && sn_d >= 0.0) {
      next.ancestral_s_noise = std::clamp(static_cast<float>(sn_d), 0.0f, 2.0f);
    }
    (void)json::get_bool(json_args, "use_fp8_attn", next.use_fp8_attn);
    (void)json::get_int(json_args, "ref_crf", next.ref_crf);
    (void)json::get_int(json_args, "overlap_blend", next.overlap_blend);
    (void)json::get_int(json_args, "audio_lookback_lat", next.audio_lookback_lat);
    (void)json::get_bool(json_args, "adaptive_steps", next.adaptive_steps);
    (void)json::get_int(json_args, "min_steps", next.min_steps);
    double ca_d = next.carry_anchor_alpha;
    if (json::get_number(json_args, "carry_anchor_alpha", ca_d)) {
      next.carry_anchor_alpha = std::clamp(static_cast<float>(ca_d), 0.0f, 1.0f);
    }
    (void)json::get_bool(json_args, "ref_guide_neg1", next.ref_guide_neg1);
    (void)json::get_bool(json_args, "ref_kv_sink", next.ref_kv_sink);
    double rtp = next.ref_kv_t_pos;
    if (json::get_number(json_args, "ref_kv_t_pos", rtp)) {
      next.ref_kv_t_pos = static_cast<float>(rtp);
    }
    double rlb = next.ref_kv_log2_bias;
    if (json::get_number(json_args, "ref_kv_log2_bias", rlb)) {
      next.ref_kv_log2_bias = static_cast<float>(rlb);
    }
    (void)json::get_int(json_args, "ref_kv_min_step", next.ref_kv_min_step);
    (void)json::get_int(json_args, "ref_kv_max_step", next.ref_kv_max_step);
    (void)json::get_int(json_args, "ref_kv_skip_lat", next.ref_kv_skip_lat);
    double rrs = next.ref_kv_ramp_span;
    if (json::get_number(json_args, "ref_kv_ramp_span", rrs)) {
      next.ref_kv_ramp_span = static_cast<float>(rrs);
    }
    (void)json::get_bool(json_args, "pixel_bridge_carry", next.pixel_bridge_carry);
    (void)json::get_bool(json_args, "ref_kv_from_chunk0", next.ref_kv_from_chunk0);
    (void)json::get_int(json_args, "ref_kv_cap_step", next.ref_kv_cap_step);
    if (!configure(next, *cuda_ref_, err_out)) return false;
    if (json_out) *json_out = "{\"ok\":true}";
    return true;
  }

  if (cmd == "set_buffer_runway") {
    int bf = -1;
    if (json::get_int(json_args, "buffered_frames", bf)) {
      live_buffered_frames_ = bf;
    }
    bool db = live_drama_busy_;
    if (json::get_bool(json_args, "drama_busy", db)) {
      live_drama_busy_ = db;
    }
    bool fb = live_fg_llm_busy_;
    if (json::get_bool(json_args, "fg_llm_busy", fb)) {
      live_fg_llm_busy_ = fb;
    }
    if (json_out) {
      *json_out = "{\"ok\":true,\"buffered_frames\":" + std::to_string(live_buffered_frames_) +
                  ",\"drama_busy\":" + std::string(live_drama_busy_ ? "true" : "false") +
                  ",\"fg_llm_busy\":" + std::string(live_fg_llm_busy_ ? "true" : "false") +
                  ",\"active_steps\":" + std::to_string(active_steps_) + "}";
    }
    return true;
  }

  if (cmd == "register_entity") {
    std::string eid, ref_path, prompt_name;
    (void)json::get_string(json_args, "entity", eid);
    if (eid.empty()) (void)json::get_string(json_args, "id", eid);
    (void)json::get_string(json_args, "ref_path", ref_path);
    if (ref_path.empty()) (void)json::get_string(json_args, "image_path", ref_path);
    if (ref_path.empty()) (void)json::get_string(json_args, "ref", ref_path);
    (void)json::get_string(json_args, "prompt", prompt_name);
    if (eid.empty()) {
      if (err_out) *err_out = "register_entity requires 'entity'";
      return false;
    }
    EntityProfile ep;
    ep.id = eid;
    ep.ref_path = ref_path;
    ep.prompt = prompt_name;
    if (!ref_path.empty()) {
      if (!decode_image_file_rgb24(ref_path, ep.ref_rgb, ep.ref_w, ep.ref_h, err_out)) return false;
      if (cuda_ref_ && cuda_ref_->ready() && (!has_ref_latent_ || eid == active_entity_)) {
        if (!set_reference_rgb24(ep.ref_rgb.data(), ep.ref_w, ep.ref_h, *cuda_ref_, err_out)) {
          return false;
        }
        active_entity_ = eid;
      }
    }
    entities_[eid] = std::move(ep);
    if (json_out) {
      *json_out = "{\"ok\":true,\"entity\":\"" + json::escape(eid) + "\"}";
    }
    return true;
  }

  if (cmd == "entity_ref") {
    std::string eid = active_entity_;
    (void)json::get_string(json_args, "entity", eid);
    std::string ref_path;
    auto it = entities_.find(eid);
    if (it != entities_.end()) ref_path = it->second.ref_path;
    if (json_out) {
      *json_out = "{\"ok\":true,\"entity\":\"" + json::escape(eid) + "\",\"ref_path\":\"" +
                  json::escape(ref_path) + "\",\"pack_dir\":\"" + json::escape(pack_dir_) + "\"}";
    }
    return true;
  }

  if (cmd == "switch_entity") {
    std::string eid, mood;
    bool skip_ref_encode = false;
    (void)json::get_string(json_args, "entity", eid);
    if (eid.empty()) (void)json::get_string(json_args, "id", eid);
    (void)json::get_string(json_args, "mood", mood);
    (void)json::get_bool(json_args, "skip_ref_encode", skip_ref_encode);
    if (!mood.empty()) active_mood_ = mood;
    if (!eid.empty()) {
      const bool already_same_home =
          (eid == active_entity_ && has_ref_latent_ && active_scene_ == "home");
      active_entity_ = eid;
      if (!skip_ref_encode && !already_same_home) {
        active_scene_ = "home";
        cached_idle_valid_ = false;
        cached_idle_chunk_.clear();
        auto it = entities_.find(eid);
        if (it != entities_.end() && cuda_ref_ && cuda_ref_->ready()) {
          if (!it->second.ref_rgb.empty()) {
            if (!set_reference_rgb24(it->second.ref_rgb.data(), it->second.ref_w, it->second.ref_h,
                                     *cuda_ref_, err_out)) {
              return false;
            }
          }
          if (!it->second.prompt.empty() && prompts_.count(it->second.prompt) > 0 &&
              it->second.prompt != active_prompt_) {
            (void)set_prompt(it->second.prompt, *cuda_ref_, nullptr);
          }
        } else if (cuda_ref_ && cuda_ref_->ready()) {
          const std::string talk_p = eid + "_talk";
          if (prompts_.count(talk_p) > 0 && talk_p != active_prompt_) {
            (void)set_prompt(talk_p, *cuda_ref_, nullptr);
          }
        }
      }
    }
    if (json_out) {
      *json_out = "{\"ok\":true,\"entity\":\"" + json::escape(active_entity_) +
                  "\",\"prompt\":\"" + json::escape(active_prompt_) + "\"}";
    }
    return true;
  }

  if (cmd == "set_scene") {
    if (!cuda_ref_ || !cuda_ref_->ready()) {
      if (err_out) *err_out = "LTX-2.3 set_scene requires CUDA runtime";
      return false;
    }
    std::string img_path, img_b64, prompt_name, scene_id;
    bool hard_cut = true;
    int ref_crf = rcfg_.ref_crf;
    double ca_d = -1.0;
    double seed_d = -1.0;
    (void)json::get_string(json_args, "image_path", img_path);
    if (img_path.empty()) (void)json::get_string(json_args, "ref", img_path);
    (void)json::get_string(json_args, "image_b64", img_b64);
    (void)json::get_string(json_args, "prompt", prompt_name);
    (void)json::get_string(json_args, "scene", scene_id);
    if (scene_id.empty()) (void)json::get_string(json_args, "scene_id", scene_id);
    (void)json::get_bool(json_args, "hard_cut", hard_cut);
    bool no_ref = false;
    bool world_mode = false;
    bool non_face = false;
    (void)json::get_bool(json_args, "no_ref", no_ref);
    (void)json::get_bool(json_args, "world", world_mode);
    (void)json::get_bool(json_args, "non_face", non_face);
    const bool want_live_world = no_ref || world_mode;
    (void)json::get_int(json_args, "ref_crf", ref_crf);
    if (json::get_number(json_args, "carry_anchor_alpha", ca_d) && ca_d >= 0.0) {
      rcfg_.carry_anchor_alpha = std::clamp(static_cast<float>(ca_d), 0.0f, 1.0f);
    }
    bool ref_kv_graph_dirty = false;
    bool ref_kv_recompute = false;
    bool next_ref_sink = rcfg_.ref_kv_sink;
    if (json::get_bool(json_args, "ref_kv_sink", next_ref_sink) &&
        next_ref_sink != rcfg_.ref_kv_sink) {
      rcfg_.ref_kv_sink = next_ref_sink;
      ref_kv_graph_dirty = true;
      if (rcfg_.ref_kv_sink && !has_ref_kv_) ref_kv_recompute = true;
    }
    double next_t_pos = rcfg_.ref_kv_t_pos;
    if (json::get_number(json_args, "ref_kv_t_pos", next_t_pos) &&
        std::fabs(static_cast<float>(next_t_pos) - rcfg_.ref_kv_t_pos) > 1e-6f) {
      rcfg_.ref_kv_t_pos = static_cast<float>(next_t_pos);
      ref_kv_recompute = true;
    }
    double next_bias = rcfg_.ref_kv_log2_bias;
    if (json::get_number(json_args, "ref_kv_log2_bias", next_bias) &&
        std::fabs(static_cast<float>(next_bias) - rcfg_.ref_kv_log2_bias) > 1e-6f) {
      rcfg_.ref_kv_log2_bias = static_cast<float>(next_bias);
      ref_kv_graph_dirty = true;
    }
    int next_min_s = rcfg_.ref_kv_min_step;
    if (json::get_int(json_args, "ref_kv_min_step", next_min_s) &&
        next_min_s != rcfg_.ref_kv_min_step) {
      rcfg_.ref_kv_min_step = next_min_s;
      ref_kv_graph_dirty = true;
    }
    int next_max_s = rcfg_.ref_kv_max_step;
    if (json::get_int(json_args, "ref_kv_max_step", next_max_s) &&
        next_max_s != rcfg_.ref_kv_max_step) {
      rcfg_.ref_kv_max_step = next_max_s;
      ref_kv_graph_dirty = true;
    }
    int next_skip_lat = rcfg_.ref_kv_skip_lat;
    if (json::get_int(json_args, "ref_kv_skip_lat", next_skip_lat) &&
        next_skip_lat != rcfg_.ref_kv_skip_lat) {
      rcfg_.ref_kv_skip_lat = next_skip_lat;
      ref_kv_graph_dirty = true;
    }
    double next_ramp = rcfg_.ref_kv_ramp_span;
    if (json::get_number(json_args, "ref_kv_ramp_span", next_ramp) &&
        std::fabs(static_cast<float>(next_ramp) - rcfg_.ref_kv_ramp_span) > 1e-6f) {
      rcfg_.ref_kv_ramp_span = static_cast<float>(next_ramp);
      ref_kv_graph_dirty = true;
    }
    (void)json::get_bool(json_args, "pixel_bridge_carry", rcfg_.pixel_bridge_carry);
    bool next_from_ch0 = rcfg_.ref_kv_from_chunk0;
    if (json::get_bool(json_args, "ref_kv_from_chunk0", next_from_ch0) &&
        next_from_ch0 != rcfg_.ref_kv_from_chunk0) {
      rcfg_.ref_kv_from_chunk0 = next_from_ch0;
      ref_kv_graph_dirty = true;
    }
    int next_cap_step = rcfg_.ref_kv_cap_step;
    if (json::get_int(json_args, "ref_kv_cap_step", next_cap_step) &&
        next_cap_step != rcfg_.ref_kv_cap_step) {
      rcfg_.ref_kv_cap_step = next_cap_step;
      ref_kv_graph_dirty = true;
    }
#if GLITTER_HAS_CUDA
    if (ref_kv_graph_dirty) invalidate_graphs();
#else
    (void)ref_kv_graph_dirty;
#endif
    if (json::get_number(json_args, "seed", seed_d) && seed_d >= 0.0) {
      rng_seed_ = static_cast<std::uint64_t>(seed_d);
    }

    std::vector<std::uint8_t> rgb;
    int rw = 0, rh = 0;
    if (!img_path.empty()) {
      if (!decode_image_file_rgb24(img_path, rgb, rw, rh, err_out)) return false;
    } else if (!img_b64.empty()) {
      std::vector<std::uint8_t> raw;
      if (!ltx_base64_decode(img_b64, raw) ||
          !decode_image_bytes_rgb24(raw.data(), raw.size(), rgb, rw, rh, err_out)) {
        return false;
      }
    } else if (scene_id == "home" || scene_id == "base") {
      auto it = entities_.find(active_entity_);
      if (it != entities_.end() && !it->second.ref_rgb.empty()) {
        rgb = it->second.ref_rgb;
        rw = it->second.ref_w;
        rh = it->second.ref_h;
        if (prompt_name.empty() && !it->second.prompt.empty()) {
          prompt_name = it->second.prompt;
        }
      }
    }
    if (want_live_world && rgb.empty()) {
      live_world_mode_ = true;
      non_face_scene_ = true;
      has_ref_latent_ = false;
      has_ref_kv_ = false;
      has_speech_ref_kv_ = false;
      if (hard_cut) {
        has_carry_latent_ = false;
        has_carry_anchor_ = false;
        carry_valid_lat_ = 0;
        has_emitted_live_chunk_ = false;
        live_prev_tail_.clear();
        pending_live_chunks_.clear();
        rendered_chunks_.clear();
        rendered_timings_.clear();
        rendered_clips_.clear();
        rendered_is_speech_.clear();
        live_stage_ = LiveStage::Idle;
        live_step_idx_ = 0;
        live_slice_idx_ = 0;
      }
      cached_idle_valid_ = false;
      cached_idle_chunk_.clear();
    } else if (!rgb.empty()) {
      live_world_mode_ = false;
      non_face_scene_ = non_face || world_mode;
      if (!set_reference_rgb24(rgb.data(), rw, rh, *cuda_ref_, err_out, ref_crf)) return false;
      if (hard_cut) {
        has_carry_latent_ = false;
        has_carry_anchor_ = false;
        carry_valid_lat_ = 0;
        has_emitted_live_chunk_ = false;
        live_prev_tail_.clear();
        pending_live_chunks_.clear();
        rendered_chunks_.clear();
        rendered_timings_.clear();
        rendered_clips_.clear();
        rendered_is_speech_.clear();
        live_stage_ = LiveStage::Idle;
        live_step_idx_ = 0;
        live_slice_idx_ = 0;
      }
      cached_idle_valid_ = false;
      cached_idle_chunk_.clear();
    }
    if (!prompt_name.empty() && prompts_.count(prompt_name) > 0 && prompt_name != active_prompt_) {
      if (!set_prompt(prompt_name, *cuda_ref_, err_out)) return false;
      ref_kv_recompute = false;
    }
#if GLITTER_HAS_CUDA
    if (ref_kv_recompute && rgb.empty() && has_ref_latent_ && rcfg_.ref_kv_sink) {
      if (!precompute_ref_kv(cuda_ref_->stream())) {
        if (err_out) *err_out = "LTX-2.3 precompute_ref_kv failed";
        return false;
      }
    }
#else
    (void)ref_kv_recompute;
#endif
    if (!scene_id.empty()) active_scene_ = scene_id;
    if (json_out) {
      std::ostringstream ss;
      ss << "{\"ok\":true,\"scene\":\"" << json::escape(active_scene_)
         << "\",\"prompt\":\"" << json::escape(active_prompt_)
         << "\",\"has_ref\":" << (has_ref_latent_ ? "true" : "false")
         << ",\"live_world\":" << (live_world_mode_ ? "true" : "false")
         << ",\"has_ref_kv\":" << (has_ref_kv_ ? "true" : "false")
         << ",\"ref_guide_neg1\":" << (rcfg_.ref_guide_neg1 ? "true" : "false")
       << ",\"ref_kv_sink\":" << (rcfg_.ref_kv_sink ? "true" : "false")
         << ",\"ref_kv_t_pos\":" << rcfg_.ref_kv_t_pos
         << ",\"ref_kv_log2_bias\":" << rcfg_.ref_kv_log2_bias << "}";
      *json_out = ss.str();
    }
    return true;
  }

  if (cmd == "direct") {
    std::string mood, gesture, prompt_name, scene_id;
    (void)json::get_string(json_args, "mood", mood);
    (void)json::get_string(json_args, "gesture", gesture);
    (void)json::get_string(json_args, "prompt", prompt_name);
    (void)json::get_string(json_args, "scene", scene_id);
    if (!mood.empty()) active_mood_ = mood;
    if (!scene_id.empty()) active_scene_ = scene_id;
    if (cuda_ref_ && cuda_ref_->ready()) {
      // Try exact prompt, then entity_mood, then mood!
      std::string cand = prompt_name;
      if (cand.empty() && !mood.empty()) {
        const std::string em = active_entity_ + "_" + mood;
        if (prompts_.count(em) > 0) cand = em;
        else if (prompts_.count(mood) > 0) cand = mood;
      }
      if (!cand.empty() && prompts_.count(cand) > 0 && cand != active_prompt_) {
        (void)set_prompt(cand, *cuda_ref_, nullptr);
      }
    }
    if (json_out) {
      *json_out = "{\"ok\":true,\"mood\":\"" + json::escape(active_mood_) +
                  "\",\"scene\":\"" + json::escape(active_scene_) +
                  "\",\"prompt\":\"" + json::escape(active_prompt_) + "\"}";
    }
    return true;
  }

  if (cmd == "warmup") {
    if (!cuda_ref_ || !cuda_ref_->ready()) {
      if (json_out) *json_out = "{\"ok\":true,\"warmed\":false}";
      return true;
    }
    if (prompts_.empty()) {
      if (json_out) *json_out = "{\"ok\":true,\"warmed\":false}";
      return true;
    }
    // If no ref portrait is registered yet, synthesize a neutral studio gray frame just for warmup
    const bool had_ref = has_ref_latent_;
    if (!had_ref) {
      std::vector<std::uint8_t> dummy(static_cast<std::size_t>(rcfg_.width) * rcfg_.height * 3, 64);
      (void)set_reference_rgb24(dummy.data(), rcfg_.width, rcfg_.height, *cuda_ref_, nullptr, 0);
    }
    const int f_pix = 1 + 8 * (rcfg_.t_lat - 1);
    const std::size_t n_pcm =
        static_cast<std::size_t>(std::llround(static_cast<double>(f_pix) / cfg_.fps * cfg_.audio_sr));
    std::vector<float> z_pcm(n_pcm, 0.0f);
    std::vector<std::uint8_t> tmp_rgb;
    Ltx23ChunkTimings tm{};
    // Warmup sequence:
    //  1. Chunk 0 (bank 0, 1f ref) -> establishes carry_lat in GPU latent space
    //  2. Chunk 1 (bank 1, 4-step eager warmup) -> warms cuBLASLt/PTX caches
    //  3. Chunk 2 (bank 1, 4-step graph capture) -> captures ALL 24 steady 4-step 8L slice graphs!
    //  4. Chunk 3 (bank 1, 3-step Step-0 capture, when adaptive_steps=true) -> captures 3-step Step-0!
    bool ok = render_chunk(z_pcm.data(), z_pcm.data(), z_pcm.size(), 16000, true, 100, *cuda_ref_,
                           tmp_rgb, &tm, err_out);
    if (ok) {
      ok = render_chunk(z_pcm.data(), z_pcm.data(), z_pcm.size(), 16000, false, 101, *cuda_ref_,
                        tmp_rgb, &tm, err_out);
    }
    if (ok) {
      ok = render_chunk(z_pcm.data(), z_pcm.data(), z_pcm.size(), 16000, false, 102, *cuda_ref_,
                        tmp_rgb, &tm, err_out);
    }
    if (ok && rcfg_.adaptive_steps && rcfg_.num_steps == 4 && rcfg_.min_steps <= 3) {
      ok = render_chunk(z_pcm.data(), z_pcm.data(), z_pcm.size(), 16000, false, 103, *cuda_ref_,
                        tmp_rgb, &tm, err_out, nullptr, nullptr, 0, true, /*steps_override=*/3);
    }
    // Reset carry/counters so warmup doesn't pollute live streaming state
    if (!had_ref) has_ref_latent_ = false;
    has_carry_latent_ = false;
    has_carry_anchor_ = false;
    carry_valid_lat_ = 0;
    has_emitted_live_chunk_ = false;
    live_prev_tail_.clear();
    ema_chunk_ms_ = 0.0;
    high_runway_streak_ = 0;
    active_steps_ = rcfg_.num_steps;
    drift_anchor_applies_ = 0;
    chunks_rendered_ = 0;
    sum_chunk_ms_ = sum_dit_ms_ = sum_vae_ms_ = sum_pre_ms_ = 0.0;
    if (!ok) return false;
    if (json_out) {
      *json_out = "{\"ok\":true,\"warmed\":true,\"steady_ms\":" + std::to_string(tm.total_ms) + "}";
    }
    return true;
  }

  if (cmd == "barge_in") {
    if (live_world_mode_ || non_face_scene_) {
      // Nothing here follows her voice. The place goes on from what is already painted: the next
      // block continues from the last one, so dropping any of it would jump to another view.
      std::fill(rendered_is_speech_.begin(), rendered_is_speech_.end(), false);
      live_cur_is_idle_gen_ = true;
      if (json_out) *json_out = "{\"ok\":true}";
      return true;
    }
    pending_live_chunks_.clear();
    rendered_chunks_.clear();
    rendered_timings_.clear();
    rendered_clips_.clear();
    rendered_is_speech_.clear();
    live_stage_ = LiveStage::Idle;
    live_step_idx_ = 0;
    live_slice_idx_ = 0;
    if (json_out) *json_out = "{\"ok\":true}";
    return true;
  }

  if (cmd == "sync_motion_prefix") {
    std::string topic = "video/tail9_rgb";
    (void)json::get_string(json_args, "topic", topic);
    bool synced = false;
    if (cuda_ref_ && cuda_ref_->ready() && bus_ref_) {
      if (const BusTensor* bt = bus_ref_->latest(topic); bt && bt->ptr && bt->byte_size > 0) {
        const int nf = (bt->rank >= 1 && bt->shape[0] > 0) ? static_cast<int>(bt->shape[0]) : 9;
        const int ih = (bt->rank >= 2 && bt->shape[1] > 0) ? static_cast<int>(bt->shape[1]) : rcfg_.height;
        const int iw = (bt->rank >= 3 && bt->shape[2] > 0) ? static_cast<int>(bt->shape[2]) : rcfg_.width;
        const std::size_t need = static_cast<std::size_t>(nf) * ih * iw * 3;
        if (bt->byte_size >= need) {
          synced = sync_motion_prefix_rgb24(static_cast<const std::uint8_t*>(bt->ptr), nf, iw, ih,
                                            *cuda_ref_, err_out);
        }
      }
    }
    if (json_out) {
      *json_out = synced ? "{\"ok\":true,\"synced\":true}" : "{\"ok\":true,\"synced\":false}";
    }
    return true;
  }

  if (cmd == "seed_from_live_bus") {
    if (!cuda_ref_ || !cuda_ref_->ready() || !bus_ref_) {
      if (err_out) *err_out = "LTX-2.3 seed_from_live_bus requires CUDA and bus";
      return false;
    }
    std::string topic = "video/tail9_rgb";
    std::string prompt_name, scene_id;
    bool use_motion_carry = true;
    int ref_crf = rcfg_.ref_crf;
    double seed_d = -1.0;
    (void)json::get_string(json_args, "topic", topic);
    (void)json::get_string(json_args, "prompt", prompt_name);
    (void)json::get_string(json_args, "scene", scene_id);
    (void)json::get_bool(json_args, "use_motion_carry", use_motion_carry);
    (void)json::get_int(json_args, "ref_crf", ref_crf);
    if (json::get_number(json_args, "seed", seed_d) && seed_d >= 0.0) {
      rng_seed_ = static_cast<std::uint64_t>(seed_d);
    }

    const BusTensor* bt = bus_ref_->latest(topic);
    if (!bt || !bt->ptr || bt->byte_size == 0) {
      if (err_out) *err_out = "LTX-2.3 seed_from_live_bus missing bus tensor: " + topic;
      return false;
    }
    const int nf = (bt->rank >= 1 && bt->shape[0] > 0) ? static_cast<int>(bt->shape[0]) : 9;
    const int ih = (bt->rank >= 2 && bt->shape[1] > 0) ? static_cast<int>(bt->shape[1]) : rcfg_.height;
    const int iw = (bt->rank >= 3 && bt->shape[2] > 0) ? static_cast<int>(bt->shape[2]) : rcfg_.width;
    const std::size_t fb = static_cast<std::size_t>(iw) * ih * 3;
    if (bt->byte_size < static_cast<std::size_t>(nf) * fb) {
      if (err_out) *err_out = "LTX-2.3 seed_from_live_bus bus tensor too small";
      return false;
    }
    const auto t0 = std::chrono::steady_clock::now();
    if (!prompt_name.empty() && prompts_.count(prompt_name) > 0 && prompt_name != active_prompt_) {
      if (!set_prompt(prompt_name, *cuda_ref_, err_out)) return false;
    }
    const auto* base = static_cast<const std::uint8_t*>(bt->ptr);
    const auto* last_frame = base + static_cast<std::size_t>(nf - 1) * fb;
    live_world_mode_ = false;
    if (!set_reference_rgb24(last_frame, iw, ih, *cuda_ref_, err_out, ref_crf)) return false;

    bool synced_carry = false;
    if (use_motion_carry && nf >= 9) {
      synced_carry = sync_motion_prefix_rgb24(base, nf, iw, ih, *cuda_ref_, err_out);
      if (!synced_carry) return false;
    } else {
      // Starting clean from FlashHead's final frame at t=0 without motion carry:
      // do not apply cross-frame residual subtraction from a different pose.
      live_prev_tail_.clear();
      has_emitted_live_chunk_ = false;
    }
    pending_live_chunks_.clear();
    rendered_chunks_.clear();
    rendered_timings_.clear();
    rendered_clips_.clear();
    rendered_is_speech_.clear();
    live_stage_ = LiveStage::Idle;
    live_step_idx_ = 0;
    live_slice_idx_ = 0;
    cached_idle_valid_ = false;
    cached_idle_chunk_.clear();
    if (!scene_id.empty()) active_scene_ = scene_id;
    const double ms =
        std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
    if (json_out) {
      std::ostringstream ss;
      ss << "{\"ok\":true,\"scene\":\"" << json::escape(active_scene_)
         << "\",\"prompt\":\"" << json::escape(active_prompt_)
         << "\",\"synced_carry\":" << (synced_carry ? "true" : "false")
         << ",\"handoff_ms\":" << ms << "}";
      *json_out = ss.str();
    }
    return true;
  }

  if (cmd == "render_forge_clip") {
    if (!cuda_ref_ || !cuda_ref_->ready()) {
      if (err_out) *err_out = "LTX-2.3 render_forge_clip requires CUDA runtime";
      return false;
    }
    if (live_stage_ != LiveStage::Idle || !pending_live_chunks_.empty()) {
      if (err_out) *err_out = "LTX-2.3 busy with active live video streaming";
      return false;
    }
    std::string prompt_name, return_prompt, img_path, topic;
    int target_frames = 72;
    int gesture_frames = 0;
    int req_t_lat = rcfg_.t_lat;  // latent frames per pass: 10 is 73 frames, 16 is 121
    int ref_crf = rcfg_.ref_crf;
    double seed_d = 42.0;
    bool bookend_home = true;
    bool has_decoupled_arg = false;
    bool decoupled_return = false;
    bool has_trim_arg = false;
    bool trim_idle_bookends = false;
    int trim_frame_multiple = 3;
    int bookend_frame = -1;
    int tail_blend_frames = 0;
    bool match_portrait_tone = false;
    bool restore_config = true;
    int req_steps = cfg_.is_ltx25 ? 5 : rcfg_.num_steps;
    int req_max_ctx = cfg_.is_ltx25 ? 256 : rcfg_.max_ctx;
    int req_v2a_steps = rcfg_.v2a_steps;
    bool req_fp8_attn = cfg_.is_ltx25 ? false : rcfg_.use_fp8_attn;
    double req_eta_d = -1.0;
    (void)json::get_string(json_args, "prompt", prompt_name);
    (void)json::get_string(json_args, "return_prompt", return_prompt);
    (void)json::get_string(json_args, "image_path", img_path);
    if (img_path.empty()) (void)json::get_string(json_args, "ref", img_path);
    (void)json::get_string(json_args, "topic", topic);
    (void)json::get_int(json_args, "frames", target_frames);
    (void)json::get_int(json_args, "gesture_frames", gesture_frames);
    if (json::get_int(json_args, "pass_latents", req_t_lat)) req_t_lat = std::clamp(req_t_lat, 6, 16);
    (void)json::get_int(json_args, "ref_crf", ref_crf);
    (void)json::get_number(json_args, "seed", seed_d);
    (void)json::get_bool(json_args, "bookend_home", bookend_home);
    has_decoupled_arg = json::get_bool(json_args, "decoupled_return", decoupled_return);
    has_trim_arg = json::get_bool(json_args, "trim_idle_bookends", trim_idle_bookends);
    (void)json::get_int(json_args, "trim_frame_multiple", trim_frame_multiple);
    trim_frame_multiple = std::max(1, trim_frame_multiple);
    (void)json::get_int(json_args, "bookend_frame", bookend_frame);
    // A picture of the gesture at its height, and the frame of the first pass that shows it.
    std::string pose_path;
    int pose_frame = 32;
    (void)json::get_string(json_args, "pose_path", pose_path);
    (void)json::get_int(json_args, "pose_frame", pose_frame);
    int home_frame = -1;
    (void)json::get_int(json_args, "home_frame", home_frame);
    (void)json::get_int(json_args, "tail_blend_frames", tail_blend_frames);
    (void)json::get_bool(json_args, "match_portrait_tone", match_portrait_tone);
    (void)json::get_int(json_args, "steps", req_steps);
    (void)json::get_int(json_args, "max_ctx", req_max_ctx);
    (void)json::get_int(json_args, "v2a_steps", req_v2a_steps);
    (void)json::get_bool(json_args, "use_fp8_attn", req_fp8_attn);
    (void)json::get_number(json_args, "ancestral_eta", req_eta_d);
    (void)json::get_bool(json_args, "restore_config", restore_config);
    if (!has_decoupled_arg && (!return_prompt.empty() || gesture_frames > 0)) {
      decoupled_return = true;
    }
    if (!has_trim_arg) {
      trim_idle_bookends = decoupled_return;
    }
    if (target_frames < 8) target_frames = decoupled_return ? 96 : 72;

    bool adaptive_cut = false, accent = false;
    (void)json::get_bool(json_args, "adaptive_cut", adaptive_cut);
    (void)json::get_bool(json_args, "accent", accent);
    bool rests = false;  // another such film follows it
    (void)json::get_bool(json_args, "rests", rests);
    if (adaptive_cut) {
      if (!cfg_.is_ltx25 || !bookend_home || !decoupled_return || img_path.empty() ||
          rcfg_.carry_lat != 2 || !cfg_.v_in_ch || prompt_name.empty() || return_prompt.empty()) {
        if (err_out) *err_out = "Adaptive cuts require LTX-2.5, a source image and a separate return";
        return false;
      }
      // A shorter retry still selects the cut after seeing all 105 frames.
      int requested = 0;
      req_t_lat = json::get_int(json_args, "pass_latents", requested) && requested == 14
                      ? 14 : (accent ? 24 : 32);
      trim_idle_bookends = false;
    }

    // The full model films what she does. The distilled one, which needs no guide, brings her home.
    GuidedArgs guided;
    if (!guided.read(json_args, has_finisher(), err_out)) return false;
    if (guided.steps > 0) {
      if (!adaptive_cut || !has_finisher()) {
        if (err_out) *err_out = "Guided steps film a gesture with adaptive_cut, and need a finisher_glit in the pack";
        return false;
      }
      int free_latents = 16;
      (void)json::get_int(json_args, "pass_latents", free_latents);
      req_t_lat = std::clamp(free_latents, 10, 32);
    }

    const Ltx23RunConfig saved_rcfg = rcfg_;
    const std::string saved_prompt = active_prompt_;
    const float eff_forge_eta =
        (req_eta_d >= 0.0) ? std::clamp(static_cast<float>(req_eta_d), 0.0f, 1.0f)
                           : ((cfg_.is_ltx25 && req_steps >= 4) ? 1.0f : 0.0f);
    bool reconfigured_for_forge = false;
    struct ForgeRestoreGuard {
      Ltx23ModelSlot* self;
      const Ltx23RunConfig& orig_cfg;
      const std::string& orig_prompt;
      bool& did_reconf;
      bool want_restore;
      ~ForgeRestoreGuard() {
        self->filming_ = false;
        self->clear_end_reference();
        self->go_back_to(orig_cfg, want_restore ? orig_prompt : std::string{}, want_restore && did_reconf);
      }
    } forge_guard{this, saved_rcfg, saved_prompt, reconfigured_for_forge, restore_config && !park};
    if (park && !parked_) parked_.emplace(rcfg_, active_prompt_);
    filming_ = true;

    const bool want_forge_guide = (bookend_home && !adaptive_cut) || !pose_path.empty();
    const bool want_forge_kv_sink = !want_forge_guide && !bookend_home && rcfg_.ref_kv_sink;
    const FilmPlan film{target_frames, 1 + 8 * (req_t_lat - 1), pose_path.empty() ? -1 : pose_frame, home_frame, bookend_home, rests};
    const int want_forge_guides = film.home(0) >= 0 ? 2 : 1;
    if (guided.steps > 0 || rcfg_.guided_steps > 0 || req_steps != rcfg_.num_steps || req_max_ctx != rcfg_.max_ctx || req_t_lat != rcfg_.t_lat ||
        req_v2a_steps != rcfg_.v2a_steps || req_fp8_attn != rcfg_.use_fp8_attn ||
        want_forge_guide != rcfg_.ref_guide_neg1 || want_forge_guides != rcfg_.guides || want_forge_kv_sink != rcfg_.ref_kv_sink ||
        std::fabs(eff_forge_eta - rcfg_.ancestral_eta) > 1e-5f) {
      Ltx23RunConfig next = rcfg_;
      next.num_steps = req_steps;
      next.max_ctx = req_max_ctx;
      next.t_lat = req_t_lat;
      next.v2a_steps = req_v2a_steps;
      next.use_fp8_attn = req_fp8_attn;
      next.ref_guide_neg1 = want_forge_guide;
      next.guides = want_forge_guides;
      next.ref_kv_sink = want_forge_kv_sink;
      next.ancestral_eta = eff_forge_eta;
      guided.put(next);
      reconfigured_for_forge = true;  // before the call: a configure that fails half-way is undone too
      if (!configure(next, *cuda_ref_, err_out)) return false;
    }
    if (!prompt_name.empty() && prompts_.count(prompt_name) > 0) {
      if (!set_prompt(prompt_name, *cuda_ref_, err_out)) return false;
    }
    if (guided.steps > 0 && !stay_away_from(guided.negative, err_out)) return false;
    std::vector<std::uint8_t> anchor_rgb;
    if (!img_path.empty()) {
      std::vector<std::uint8_t> rgb;
      int rw = 0, rh = 0;
      if (!decode_image_file_rgb24(img_path, rgb, rw, rh, err_out)) return false;
      if (!set_reference_rgb24(rgb.data(), rw, rh, *cuda_ref_, err_out, ref_crf)) return false;
      maybe_yield_rt();
      if (rw == rcfg_.width && rh == rcfg_.height) {
        anchor_rgb = std::move(rgb);
      } else {
        resize_center_crop_rgb24(rgb.data(), rw, rh, rcfg_.width, rcfg_.height, anchor_rgb);
      }
    } else if (!topic.empty() && bus_ref_) {
      const BusTensor* bt = bus_ref_->latest(topic);
      const std::size_t fb_anc = static_cast<std::size_t>(rcfg_.width) * rcfg_.height * 3;
      if (!bt || !bt->ptr || bt->byte_size < fb_anc) {
        if (err_out) *err_out = "render_forge_clip missing anchor on bus: " + topic;
        return false;
      }
      if (!set_reference_rgb24(static_cast<const std::uint8_t*>(bt->ptr), rcfg_.width, rcfg_.height,
                               *cuda_ref_, err_out, ref_crf)) {
        return false;
      }
      maybe_yield_rt();
      anchor_rgb.assign(static_cast<const std::uint8_t*>(bt->ptr),
                        static_cast<const std::uint8_t*>(bt->ptr) + fb_anc);
    }

    if (!pose_path.empty()) {
      std::vector<std::uint8_t> rgb;
      int rw = 0, rh = 0;
      if (!decode_image_file_rgb24(pose_path, rgb, rw, rh, err_out) ||
          // As painted. Compressed the way a still to start from is, it left ghosts of the hands.
          !set_end_reference_rgb24(rgb.data(), rw, rh, *cuda_ref_, err_out, /*crf=*/0)) {
        return false;
      }
    }

    const int f_pix = 1 + 8 * (rcfg_.t_lat - 1);
    const int carry_f = std::max(1, rcfg_.carry_lat) * 8 + 1;
    const int new_f_steady = std::max(8, (rcfg_.t_lat - std::max(1, rcfg_.carry_lat)) * 8);
    const std::size_t chunk_samp =
        static_cast<std::size_t>(std::llround(static_cast<double>(f_pix) / cfg_.fps * cfg_.audio_sr));
    const std::size_t fb = static_cast<std::size_t>(rcfg_.width) * rcfg_.height * 3;
    const std::vector<float> zero_pcm(chunk_samp, 0.0f);

    std::vector<std::uint8_t> out_rgb;
    out_rgb.reserve(static_cast<std::size_t>(target_frames) * fb);
    double dit_ms = 0.0, vae_ms = 0.0;
    const auto t0 = std::chrono::steady_clock::now();
    std::uint64_t cur_seed = static_cast<std::uint64_t>(std::max(0.0, seed_d));
    int chunk_i = 0;
    int used_bookend_frame = -1;
    int used_gesture_frames = 0;
    int used_return_frames = 0;
    const bool use_two_stage = decoupled_return && bookend_home && rcfg_.carry_lat > 0 &&
                               rcfg_.carry_lat < rcfg_.t_lat;
    int performance_frames = 0, return_attempts = 0;
    const StreamSink sink = current_thread_stream_sink();
    const auto match_tones = [&](std::uint8_t* frames, int count) {
      if (!match_portrait_tone || anchor_rgb.size() != fb) return;
      ScopedGpuIoSuspend io_guard(gpu_yield_);
      match_clip_tone(frames, count, rcfg_.width, rcfg_.height, anchor_rgb.data());
      match_skin_tone(frames, count, rcfg_.width, rcfg_.height, anchor_rgb.data());
    };
    if (adaptive_cut) {
#if GLITTER_HAS_CUDA
      // Render once with no endpoint constraint. Cache the clean latent history
      // before resizing the workspace for the much shorter return.
      // A crisp portrait alone may be taken for a photograph, and slowly zoomed in on. With a second pose to
      // go through, in the same framing, it is somebody on camera, who moves as far as that pose.
      const bool posed = !pose_path.empty();
      std::vector<std::uint8_t> performance;
      Ltx23ChunkTimings timing{};
      if (!render_chunk(zero_pcm.data(), nullptr, chunk_samp, cfg_.audio_sr, true,
                        cur_seed, *cuda_ref_, performance, &timing, err_out, nullptr, nullptr, 0, true, 0,
                        posed ? std::clamp(pose_frame, 8, f_pix - 1) : -1)) return false;
      clear_end_reference();  // the return ends at the portrait
      performance_frames = static_cast<int>(performance.size() / fb);
      // Weighing frames takes no GPU, so a call in progress has it meanwhile.
      const auto cuts = [&] {
        ScopedGpuIoSuspend io_guard(gpu_yield_);
        return studio::rank_cuts(performance, rcfg_.width, rcfg_.height, accent);
      }();
      if (cuts.empty() || performance_frames != f_pix || (cur_guides_ > 0) != posed || anchor_rgb.size() != fb) {
        if (err_out) *err_out = "Missing complete adaptive performance";
        return false;
      }
      const int hw = (rcfg_.height / 32) * (rcfg_.width / 32);
      const std::size_t plane = static_cast<std::size_t>(hw) * cfg_.v_in_ch * 2;
      std::vector<std::byte> history(plane * rcfg_.t_lat);
      const auto* filmed = static_cast<const std::byte*>(v_lat_seq_) + (posed ? plane : 0);  // after the pose
      if (cudaMemcpy(history.data(), filmed, history.size(), cudaMemcpyDeviceToHost) != cudaSuccess) {
        if (err_out) *err_out = "Could not save the performance latents";
        return false;
      }
      auto bridge_cfg = rcfg_;
      bridge_cfg.t_lat = accent ? 10 : 14;
      bridge_cfg.ref_guide_neg1 = true;
      if (guided.steps > 0) bridge_cfg.finish_steps = GuidedArgs::kFinisherAlone;
      reconfigured_for_forge = true;
      if (!configure(bridge_cfg, *cuda_ref_, err_out) ||
          !set_prompt(return_prompt, *cuda_ref_, err_out) ||
          !set_reference_rgb24(anchor_rgb.data(), rcfg_.width, rcfg_.height, *cuda_ref_,
                               err_out, ref_crf)) return false;
      constexpr int overlap = 9;
      double best = 1e9;
      double mean = 0, squares = 0;
      for (std::size_t i = 0; i < fb; i += 3) {
        const double v = (performance[i] + 2 * performance[i+1] + performance[i+2]) / 4.0;
        mean += v;
        squares += v * v;
      }
      mean /= fb / 3;
      const double contrast = std::sqrt(std::max(1., squares / (fb / 3) - mean * mean));
      for (const auto cut : cuts) {
        const auto stream = cuda_ref_->stream();
        const int last = (cut.keep - 1) / 8;
        const auto* prefix = history.data() + (last - 1) * plane;
        if (cudaMemcpyAsync(v_carry_seq_, prefix, 2 * plane, cudaMemcpyHostToDevice, stream)
            != cudaSuccess) return false;
        kernels::ltx23::launch_compute_latent_channel_stats_bf16(
            v_carry_seq_, v_anchor_mu_, v_anchor_std_, 2 * hw, cfg_.v_in_ch, stream);
        has_carry_anchor_ = has_carry_latent_ = true;
        carry_valid_lat_ = 2;
        const int pin = overlap + studio::landing_index(cut.bridge, tail_blend_frames);
        std::vector<std::uint8_t> bridge;
        ++return_attempts;
        if (!render_chunk(zero_pcm.data(), nullptr, chunk_samp, cfg_.audio_sr, false,
                          cur_seed + 0x9e3779b97f4a7c15ULL, *cuda_ref_, bridge, &timing, err_out,
                          nullptr, nullptr, 0, true, 0, pin, -1)) return false;
        if (bridge.size() < (overlap + cut.bridge) * fb) {
          if (err_out) *err_out = "Incomplete return";
          return false;
        }
        ScopedGpuIoSuspend io_guard(gpu_yield_);
        const auto* tail = bridge.data() + overlap * fb;
        const auto* before = performance.data() + (cut.keep - 1) * fb;
        // A single matching endpoint can conceal a last-frame snap.
        auto distance = [&](int back) {
          return studio::change(performance.data(), tail + (cut.bridge - 1 - back) * fb,
                                rcfg_.width, rcfg_.height) / contrast;
        };
        const double landing = tail_blend_frames > 0 ? distance(10)
            : (2 * distance(0) + distance(2) + distance(4)) / 4;
        const double seam = studio::change(before, tail - fb, rcfg_.width, rcfg_.height) / contrast;
        const double cost = landing + 0.5 * seam;
        std::fprintf(stderr, "[ltx25] adaptive cut %d + %d, landing %.3f seam %.3f\n",
                     cut.keep, cut.bridge, landing, seam);
        if (cost < best) {
          best = cost;
          used_gesture_frames = cut.keep;
          used_return_frames = cut.bridge;
          used_bookend_frame = pin;
          out_rgb.assign(performance.data(), performance.data() + cut.keep * fb);
          out_rgb.insert(out_rgb.end(), tail, tail + cut.bridge * fb);
          apply_seam_residual_rgb24(before, tail - fb, out_rgb.data() + cut.keep * fb,
                                    cut.bridge, fb, 3);
        }
        if (landing <= 0.18 && seam <= 0.18) break;
      }
      chunk_i = 1 + return_attempts;
#else
      return false;
#endif
    } else if (use_two_stage) {
      // Stage 1: 100% unconstrained natural gesture (NO end-frame pinning!) so head, neck,
      // shoulders, torso, and hair move freely with real biomechanics.
      const int min_g_lat = std::min(rcfg_.t_lat, std::max(1, rcfg_.carry_lat) + 1);
      int gesture_lat = rcfg_.t_lat;
      if (gesture_frames > 0) {
        gesture_lat = std::clamp((gesture_frames - 1 + 4) / 8 + 1, min_g_lat, rcfg_.t_lat);
      } else if (target_frames <= 104) {
        gesture_lat = std::clamp(8, min_g_lat, rcfg_.t_lat);  // 57f (2.28s) unconstrained gesture
      }
      const int stage1_f = 1 + 8 * (gesture_lat - 1);
      const int stage2_f = std::clamp(target_frames - stage1_f, 16, new_f_steady);
      used_gesture_frames = stage1_f;
      used_return_frames = stage2_f;

      std::vector<std::uint8_t> g_rgb;
      Ltx23ChunkTimings tm0{};
      if (!render_chunk(zero_pcm.data(), nullptr, chunk_samp,
                        static_cast<std::uint32_t>(cfg_.audio_sr), /*reset_carry_to_ref=*/true,
                        cur_seed, *cuda_ref_, g_rgb, &tm0, err_out, nullptr, nullptr, 0, true, 0,
                        /*bookend_end_frame=*/-1, /*carry_end_lat=*/gesture_lat)) {
        return false;
      }
      const int take0 = std::min(stage1_f, static_cast<int>(g_rgb.size() / fb));
      out_rgb.insert(out_rgb.end(), g_rgb.data(),
                     g_rgb.data() + static_cast<std::size_t>(take0) * fb);
      cur_seed += 0x9e3779b97f4a7c15ULL;
      chunk_i = 1;

      // Stage 2: Dedicated return-home bridge carrying Stage 1's live motion latents smoothly
      // back to home.png (optionally with a dedicated return_prompt).
      if (!return_prompt.empty() && prompts_.count(return_prompt) > 0) {
        if (!set_prompt(return_prompt, *cuda_ref_, err_out)) return false;
      }
      const int start_f = std::min(carry_f, std::max(0, f_pix - new_f_steady));
      const int default_end = std::clamp(start_f + stage2_f - 1, start_f + 8, f_pix - 1);
      const int chunk_end_frame =
          (bookend_frame >= 0) ? std::clamp(bookend_frame, start_f + 8, f_pix - 1) : default_end;
      used_bookend_frame = chunk_end_frame;

      std::vector<std::uint8_t> r_rgb;
      Ltx23ChunkTimings tm1{};
      if (!render_chunk(zero_pcm.data(), nullptr, chunk_samp,
                        static_cast<std::uint32_t>(cfg_.audio_sr), /*reset_carry_to_ref=*/false,
                        cur_seed, *cuda_ref_, r_rgb, &tm1, err_out, nullptr, nullptr, 0, true, 0,
                        chunk_end_frame, -1)) {
        return false;
      }
      const int avail_f = static_cast<int>(r_rgb.size() / fb) - start_f;
      const int take1 = std::min(avail_f, stage2_f);
      if (take1 > 0) {
        const std::size_t old_bytes = out_rgb.size();
        const auto* src = r_rgb.data() + static_cast<std::size_t>(start_f) * fb;
        out_rgb.insert(out_rgb.end(), src, src + static_cast<std::size_t>(take1) * fb);
        if (old_bytes >= fb && start_f >= 1) {
          apply_seam_residual_rgb24(out_rgb.data() + old_bytes - fb,
                                    r_rgb.data() + static_cast<std::size_t>(start_f - 1) * fb,
                                    out_rgb.data() + old_bytes, take1, fb, 3);
        }
      }
      chunk_i = 2;
    } else {
      while (static_cast<int>(out_rgb.size() / fb) < target_frames) {
        const int emitted_so_far = static_cast<int>(out_rgb.size() / fb);
        const int start_f =
            (chunk_i == 0) ? 0 : std::min(carry_f, std::max(0, f_pix - new_f_steady));
        const int take_f = std::min(target_frames - emitted_so_far, f_pix - start_f);
        const bool is_final_chunk = emitted_so_far + take_f >= target_frames;
        const auto lead = film.lead(emitted_so_far - start_f, emitted_so_far);
        int chunk_end_frame = lead.frame;
        if (lead.picture == FilmLead::Picture::Home) {
          const auto* end = anchor_rgb.size() == fb ? anchor_rgb.data() : out_rgb.data();
          if (!set_end_reference_rgb24(end, rcfg_.width, rcfg_.height, *cuda_ref_, err_out, 0)) return false;
        } else if (lead.picture == FilmLead::Picture::Portrait) {
          clear_end_reference();  // from the pose to the portrait
          if (bookend_frame >= 0) chunk_end_frame = std::clamp(bookend_frame, 8, f_pix - 1);
          used_bookend_frame = chunk_end_frame;
        }
        if (chunk_i > 0 && is_final_chunk && !return_prompt.empty() &&
            prompts_.count(return_prompt) > 0) {
          if (!set_prompt(return_prompt, *cuda_ref_, err_out)) return false;
        }

        std::vector<std::uint8_t> chunk_rgb;
        Ltx23ChunkTimings tm{};
        if (!render_chunk(zero_pcm.data(), nullptr, chunk_samp,
                          static_cast<std::uint32_t>(cfg_.audio_sr), chunk_i == 0, cur_seed,
                          *cuda_ref_, chunk_rgb, &tm, err_out, nullptr, nullptr, 0, true,
                          lead.picture == FilmLead::Picture::Pose ? 4 : 0,
                          chunk_end_frame, (start_f + take_f + 6) / 8 + 1, film.home(emitted_so_far))) {
          return false;
        }
        dit_ms += tm.dit_ms;
        vae_ms += tm.vae_dec_ms;
        match_tones(chunk_rgb.data(), static_cast<int>(chunk_rgb.size() / fb));
        if (chunk_rgb.size() < static_cast<std::size_t>(start_f + take_f) * fb) {
          if (err_out) *err_out = "a pass of the film came out short";
          return false;
        }
        const std::size_t old_bytes = out_rgb.size();
        const auto* src = chunk_rgb.data() + static_cast<std::size_t>(start_f) * fb;
        out_rgb.insert(out_rgb.end(), src, src + static_cast<std::size_t>(take_f) * fb);
        if (chunk_i > 0 && old_bytes >= fb && start_f >= 1) {
          apply_seam_residual_rgb24(
              out_rgb.data() + old_bytes - fb,
              chunk_rgb.data() + static_cast<std::size_t>(start_f - 1) * fb,
              out_rgb.data() + old_bytes, take_f, fb, 3);
        }
        if (sink.emit) {  // somebody watches it as it is made
          (void)sink.emit(sink.user, reinterpret_cast<const char*>(out_rgb.data() + old_bytes), out_rgb.size() - old_bytes);
          maybe_yield_rt();
        }
        cur_seed += 0x9e3779b97f4a7c15ULL;
        ++chunk_i;
      }
      used_gesture_frames = static_cast<int>(out_rgb.size() / fb);
    }
    const double ms =
        std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();

    auto compute_psnr_db = [&](const std::uint8_t* a, const std::uint8_t* b, std::size_t n) {
      double sse = 0.0;
      for (std::size_t i = 0; i < n; ++i) {
        const double d = static_cast<double>(a[i]) - static_cast<double>(b[i]);
        sse += d * d;
      }
      const double mse = sse / static_cast<double>(std::max<std::size_t>(1, n));
      if (mse <= 1e-9) return 99.0;
      return 10.0 * std::log10((255.0 * 255.0) / mse);
    };

    int n_out = static_cast<int>(out_rgb.size() / fb);
    int trimmed_lead = 0;
    int trimmed_tail = 0;
    if (trim_idle_bookends && n_out >= 36) {
      // Trim motionless lead-in and post-settle dead air while keeping 4f (160 ms) anticipation
      // before motion onset (for FlashHead's 4f seam feather) and 5f (200 ms) natural landing.
      std::vector<double> mad(static_cast<std::size_t>(n_out), 0.0);
      double peak_mad = 0.0;
      const std::uint8_t* f0 = out_rgb.data();
      constexpr std::size_t kStride = 24;  // subsampled every 8th RGB pixel (<0.5 ms CPU)
      for (int f = 1; f < n_out; ++f) {
        const std::uint8_t* fi = out_rgb.data() + static_cast<std::size_t>(f) * fb;
        double acc = 0.0;
        std::size_t cnt = 0;
        for (std::size_t p = 0; p + 2 < fb; p += kStride) {
          acc += std::abs(static_cast<int>(fi[p]) - static_cast<int>(f0[p])) +
                 std::abs(static_cast<int>(fi[p + 1]) - static_cast<int>(f0[p + 1])) +
                 std::abs(static_cast<int>(fi[p + 2]) - static_cast<int>(f0[p + 2]));
          cnt += 3;
        }
        mad[static_cast<std::size_t>(f)] = (cnt > 0) ? (acc / static_cast<double>(cnt)) : 0.0;
        if (mad[static_cast<std::size_t>(f)] > peak_mad) peak_mad = mad[static_cast<std::size_t>(f)];
      }
      if (peak_mad >= 8.0) {
        const double thr = std::clamp(0.38 * peak_mad, 5.8, 8.8);
        int onset = 0;
        while (onset < n_out && mad[static_cast<std::size_t>(onset)] < thr) ++onset;
        int settle = n_out - 1;
        while (settle > onset && mad[static_cast<std::size_t>(settle)] < thr) --settle;
        int start_i = std::max(0, onset - 5);
        int end_i = std::min(n_out, settle + 7);
        int keep_f = end_i - start_i;
        if (keep_f >= 24 && keep_f < n_out) {
          // Round the kept length up to the frame multiple: from the settled tail first, then the
          // lead-in; only when the clip has neither is the remainder cut.
          if (const int rem = keep_f % trim_frame_multiple; rem != 0) {
            int need = trim_frame_multiple - rem;
            const int from_tail = std::min(need, n_out - end_i);
            end_i += from_tail;
            need -= from_tail;
            const int from_lead = std::min(need, start_i);
            start_i -= from_lead;
            need -= from_lead;
            if (need > 0) end_i -= (end_i - start_i) % trim_frame_multiple;
          }
          keep_f = end_i - start_i;
          if (keep_f >= 24 && end_i <= n_out) {
            trimmed_lead = start_i;
            trimmed_tail = n_out - end_i;
            std::vector<std::uint8_t> sliced(static_cast<std::size_t>(keep_f) * fb);
            std::memcpy(sliced.data(), out_rgb.data() + static_cast<std::size_t>(start_i) * fb,
                        sliced.size());
            out_rgb = std::move(sliced);
            n_out = keep_f;
          }
        }
      }
    }

    double raw_bookend_psnr = 0.0;
    double final_bookend_psnr = 0.0;
    if (!anchor_rgb.empty() && anchor_rgb.size() == fb && n_out >= 1) {
      ScopedGpuIoSuspend io_guard(gpu_yield_);
      if (adaptive_cut || use_two_stage) match_tones(out_rgb.data(), n_out);
      const auto* last_f_ptr = out_rgb.data() + static_cast<std::size_t>(n_out - 1) * fb;
      raw_bookend_psnr = compute_psnr_db(last_f_ptr, anchor_rgb.data(), fb);
      final_bookend_psnr = raw_bookend_psnr;
      if (tail_blend_frames > 0 && n_out >= tail_blend_frames) {
        const int nb = std::min(tail_blend_frames, n_out);
        for (int i = 0; i < nb; ++i) {
          const double t = static_cast<double>(i + 1) / static_cast<double>(nb);
          const double alpha = 0.5 * (1.0 - std::cos(3.14159265358979323846 * t));
          const double inv_a = 1.0 - alpha;
          auto* dst = out_rgb.data() + static_cast<std::size_t>(n_out - nb + i) * fb;
          for (std::size_t p = 0; p < fb; ++p) {
            const double v = inv_a * static_cast<double>(dst[p]) +
                             alpha * static_cast<double>(anchor_rgb[p]);
            dst[p] = static_cast<std::uint8_t>(std::clamp(std::llround(v), 0LL, 255LL));
          }
        }
        final_bookend_psnr = compute_psnr_db(last_f_ptr, anchor_rgb.data(), fb);
      }
    }

    // Config, ImageGuide(-1) RoPE, and prior live prompt are cleanly restored by `forge_guard`.
    if (bin_out) {
      bin_out->resize(out_rgb.size());
      std::memcpy(bin_out->data(), out_rgb.data(), out_rgb.size());
    }
    if (json_out) {
      std::ostringstream ss;
      ss << "{\"ok\":true,\"frames\":" << n_out << ",\"chunks\":" << chunk_i
         << ",\"decoupled_return\":" << (use_two_stage ? "true" : "false")
         << ",\"performance_frames\":" << performance_frames << ",\"return_attempts\":" << return_attempts
         << ",\"gesture_frames\":" << used_gesture_frames
         << ",\"return_frames\":" << used_return_frames
         << ",\"trimmed_lead_frames\":" << trimmed_lead
         << ",\"trimmed_tail_frames\":" << trimmed_tail
         << ",\"dit_ms\":" << dit_ms << ",\"vae_ms\":" << vae_ms
         << ",\"ltx_ms\":" << ms << ",\"bookend_home\":" << (used_bookend_frame >= 0 ? "true" : "false")
         << ",\"bookend_frame\":" << used_bookend_frame
         << ",\"raw_bookend_psnr_db\":" << raw_bookend_psnr
         << ",\"bookend_psnr_db\":" << final_bookend_psnr << "}";
      *json_out = ss.str();
    }
    return true;
  }

  if (cmd == "prepare_live_scene") {
    if (!cuda_ref_ || !cuda_ref_->ready()) {
      if (err_out) *err_out = "LTX-2.3 prepare_live_scene requires CUDA runtime";
      return false;
    }
    if (live_stage_ != LiveStage::Idle || !pending_live_chunks_.empty()) {
      if (err_out) *err_out = "LTX-2.3 busy with active live video streaming";
      return false;
    }
    bool warm_bank1 = true;
    bool use_existing_carry = false;
    int world_steps = cfg_.is_ltx25 ? std::max(5, rcfg_.num_steps) : rcfg_.num_steps;
    int ch0_steps_override = 0;
    int world_max_ctx = rcfg_.max_ctx;
    double seed_d = -1.0;
    (void)json::get_bool(json_args, "warm_bank1", warm_bank1);
    (void)json::get_bool(json_args, "use_existing_carry", use_existing_carry);
    (void)json::get_int(json_args, "world_steps", world_steps);
    (void)json::get_int(json_args, "ch0_steps", ch0_steps_override);
    (void)json::get_int(json_args, "world_max_ctx", world_max_ctx);
    (void)json::get_number(json_args, "seed", seed_d);
    if (seed_d >= 0.0) rng_seed_ = static_cast<std::uint64_t>(seed_d);

    const auto t0 = std::chrono::steady_clock::now();
    const int hw_lat = (rcfg_.height / 32) * (rcfg_.width / 32);
    const int f_pix = 1 + 8 * (rcfg_.t_lat - 1);
    const int new_f_steady = std::max(8, (rcfg_.t_lat - std::max(1, rcfg_.carry_lat)) * 8);
    const int carry_f_steady = f_pix - new_f_steady;
    const std::size_t frame_bytes = static_cast<std::size_t>(rcfg_.width) * rcfg_.height * 3;
    const std::size_t chunk_samp =
        static_cast<std::size_t>(std::llround(static_cast<double>(f_pix) / cfg_.fps * cfg_.audio_sr));
    const std::vector<float> zero_pcm(chunk_samp, 0.0f);
    const bool use_ref = !live_world_mode_ && has_ref_latent_;

    // For pure-T2V live worlds (`live_world_mode_`), render Chunk 0 with 8-step ancestral Euler
    // (`world_steps=8`, `eta=1.0`, `max_ctx=512`) so structured worlds (Galaga, cityscapes, etc.)
    // establish cinema-grade spatial layout ONCE, then carry those crisp latents into 31+ fps 4-step!
    const bool boost_world_ch0 =
        live_world_mode_ && cfg_.is_ltx25 && world_steps > rcfg_.num_steps && world_steps <= kMaxSteps;
    const Ltx23RunConfig saved_rcfg = rcfg_;
    const std::string saved_prompt = active_prompt_;
    if (boost_world_ch0) {
      Ltx23RunConfig ch0_cfg = rcfg_;
      ch0_cfg.num_steps = world_steps;
      ch0_cfg.ancestral_eta = 1.0f;
      ch0_cfg.max_ctx = std::max(rcfg_.max_ctx, world_max_ctx);
      ch0_cfg.v2a_steps = 1;
      ch0_cfg.use_fp8_attn = true;
      if (!configure(ch0_cfg, *cuda_ref_, err_out)) return false;
      if (!saved_prompt.empty() && prompts_.count(saved_prompt) > 0 && saved_prompt != active_prompt_) {
        if (!set_prompt(saved_prompt, *cuda_ref_, err_out)) return false;
      }
    }

    std::vector<std::uint8_t> full_rgb;
    Ltx23ChunkTimings tm0{};
    const std::uint64_t seed0 = rng_seed_++;
    const bool keep_live_carry = (use_existing_carry && has_carry_latent_ && carry_valid_lat_ > 0);
    if (keep_live_carry && warm_bank1) {
      // Live-carry Chunk 0 runs on Bank 1: pre-mark Bank 1 ready so Chunk 0 itself captures all
      // 4-step Bank-1 CUDA graphs in ONE pass (0 ms separate Bank-1 warmup pass!).
      mark_bank1_ready_for_lazy_capture(use_ref);
    }
    const int eff_steps_override =
        (!boost_world_ch0 && ch0_steps_override == 4 && rcfg_.num_steps == 5) ? 4 : 0;
    bool ok = render_chunk(zero_pcm.data(), zero_pcm.data(), zero_pcm.size(),
                           static_cast<std::uint32_t>(cfg_.audio_sr),
                           /*reset_carry_to_ref=*/!keep_live_carry, seed0, *cuda_ref_, full_rgb,
                           &tm0, err_out, nullptr, nullptr, 0, use_ref, eff_steps_override);
    if (!ok) {
      if (boost_world_ch0) {
        (void)configure(saved_rcfg, *cuda_ref_, nullptr);
        if (!saved_prompt.empty() && prompts_.count(saved_prompt) > 0) {
          (void)set_prompt(saved_prompt, *cuda_ref_, nullptr);
        }
      }
      return false;
    }

#if GLITTER_HAS_CUDA
    if (boost_world_ch0) {
      // Preserve Chunk 0's crisp 8-step carry latents + drift anchor across 4-step reconfigure!
      const std::size_t carry_bytes =
          static_cast<std::size_t>(std::max(1, rcfg_.carry_lat)) * hw_lat * cfg_.v_in_ch * 2;
      const std::size_t stat_bytes = static_cast<std::size_t>(cfg_.v_in_ch) * sizeof(float);
      std::vector<std::byte> carry_host(carry_bytes);
      std::vector<float> mu_host(static_cast<std::size_t>(cfg_.v_in_ch));
      std::vector<float> std_host(static_cast<std::size_t>(cfg_.v_in_ch));
      const bool had_carry = has_carry_latent_;
      const int valid_lat = carry_valid_lat_;
      const bool had_anchor = has_carry_anchor_;
      cudaStream_t stream = cuda_ref_->stream();
      if (had_carry && v_carry_seq_) {
        cudaMemcpyAsync(carry_host.data(), v_carry_seq_, carry_bytes, cudaMemcpyDeviceToHost, stream);
      }
      if (had_anchor && v_anchor_mu_ && v_anchor_std_) {
        cudaMemcpyAsync(mu_host.data(), v_anchor_mu_, stat_bytes, cudaMemcpyDeviceToHost, stream);
        cudaMemcpyAsync(std_host.data(), v_anchor_std_, stat_bytes, cudaMemcpyDeviceToHost, stream);
      }
      cudaStreamSynchronize(stream);

      if (!configure(saved_rcfg, *cuda_ref_, err_out)) return false;
      if (!saved_prompt.empty() && prompts_.count(saved_prompt) > 0 && saved_prompt != active_prompt_) {
        if (!set_prompt(saved_prompt, *cuda_ref_, err_out)) return false;
      }
      if (had_carry && v_carry_seq_) {
        cudaMemcpyAsync(v_carry_seq_, carry_host.data(), carry_bytes, cudaMemcpyHostToDevice, stream);
        has_carry_latent_ = true;
        carry_valid_lat_ = valid_lat;
      }
      if (had_anchor && v_anchor_mu_ && v_anchor_std_) {
        cudaMemcpyAsync(v_anchor_mu_, mu_host.data(), stat_bytes, cudaMemcpyHostToDevice, stream);
        cudaMemcpyAsync(v_anchor_std_, std_host.data(), stat_bytes, cudaMemcpyHostToDevice, stream);
        has_carry_anchor_ = true;
      }
      cudaStreamSynchronize(stream);
    }
#endif

    // For fresh scenes (`!keep_live_carry`), emit ALL `f_pix` frames from `f0` (73f @ t_lat=10
    // or 89f @ t_lat=12) instead of clipping `f0..f16`, so motion begins naturally from the exact
    // keyframe AND Gateway gets +17 extra frames (+680 ms) of Chunk-0 runway!
    const int emit_start =
        keep_live_carry ? std::min(carry_f_steady, std::max(0, f_pix - new_f_steady)) : 0;
    const int emit_f = keep_live_carry ? new_f_steady : f_pix;
    std::vector<std::uint8_t> emit_rgb(static_cast<std::size_t>(emit_f) * frame_bytes);
    if (full_rgb.size() >= static_cast<std::size_t>(emit_start + emit_f) * frame_bytes) {
      std::memcpy(emit_rgb.data(),
                  full_rgb.data() + static_cast<std::size_t>(emit_start) * frame_bytes,
                  emit_rgb.size());
    }
    live_prev_tail_.resize(frame_bytes);
    if (emit_rgb.size() >= frame_bytes) {
      std::memcpy(live_prev_tail_.data(),
                  emit_rgb.data() + static_cast<std::size_t>(emit_f - 1) * frame_bytes,
                  frame_bytes);
    }
    has_emitted_live_chunk_ = true;
    if (!live_world_mode_ && !non_face_scene_ && rcfg_.cache_idle_loop) {
      cached_idle_chunk_ = emit_rgb;
      cached_idle_valid_ = true;
    } else {
      cached_idle_chunk_.clear();
      cached_idle_valid_ = false;
    }

    // Warm + capture Bank-1 CUDA graphs NOW (when requested) OR pre-mark Bank-1 ready so slice
    // graphs capture lazily on Chunk 1's first real pass (~70ms hidden behind Chunk 0 playback,
    // saving 3.8-4.9 seconds on every scene switch!).
    double warm_ms = 0.0;
    if (warm_bank1) {
      const auto tw0 = std::chrono::steady_clock::now();
      if (!warmup_bank1_graphs_only(use_ref, *cuda_ref_, err_out)) return false;
      warm_ms =
          std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - tw0).count();
    } else {
      mark_bank1_ready_for_lazy_capture(use_ref);
    }

    // Queue pre-rendered Chunk 0 so Gateway's first /v1/live/next_chunk pops in <2 ms!
    rendered_chunks_.clear();
    rendered_timings_.clear();
    rendered_clips_.clear();
    rendered_is_speech_.clear();
    tm0.new_frames = emit_f;
    const std::string clip_lbl = (live_world_mode_ ? "world_live_" : "idle_gen_") + active_scene_;
    if ((live_world_mode_ || non_face_scene_) && emit_f >= 32) {
      // Seed smooth 2x frame-blended frames (32f sub-chunks) on non-face live worlds
      // and photo I2V so voiceover starts with +5.1s of video runway and 0 speech underruns!
      // All of them: the next block goes on from the last one.
      const std::size_t nf = static_cast<std::size_t>(emit_f);
      shot_blocks_ = 1;
      const std::size_t out_total = nf * 2u;
      std::vector<std::uint8_t> expanded(out_total * frame_bytes);
      for (std::size_t fi = 0; fi < nf; ++fi) {
        const std::uint8_t* cur = emit_rgb.data() + fi * frame_bytes;
        const std::uint8_t* nxt = (fi + 1 < nf) ? (emit_rgb.data() + (fi + 1) * frame_bytes) : cur;
        std::uint8_t* d0 = expanded.data() + (2 * fi) * frame_bytes;
        std::uint8_t* d1 = expanded.data() + (2 * fi + 1) * frame_bytes;
        std::memcpy(d0, cur, frame_bytes);
        for (std::size_t k = 0; k < frame_bytes; ++k) {
          d1[k] = static_cast<std::uint8_t>((static_cast<unsigned>(cur[k]) +
                                             static_cast<unsigned>(nxt[k]) + 1u) >>
                                            1);
        }
      }
      const std::size_t sub_f = 32u;
      const std::size_t n_subs = (out_total + sub_f - 1u) / sub_f;
      for (std::size_t si = 0; si < n_subs; ++si) {
        const std::size_t f0 = si * sub_f;
        const std::size_t cnt = std::min(sub_f, out_total - f0);
        std::vector<std::uint8_t> sub(cnt * frame_bytes);
        std::memcpy(sub.data(), expanded.data() + f0 * frame_bytes, cnt * frame_bytes);
        Ltx23ChunkTimings tm_sub = (si == 0) ? tm0 : Ltx23ChunkTimings{};
        tm_sub.new_frames = static_cast<int>(cnt);
        if (si > 0) tm_sub.steps_used = 0;
        rendered_chunks_.push_back(std::move(sub));
        rendered_timings_.push_back(tm_sub);
        rendered_clips_.push_back(clip_lbl);
        rendered_is_speech_.push_back(false);
      }
    } else {
      rendered_chunks_.push_back(std::move(emit_rgb));
      rendered_timings_.push_back(tm0);
      rendered_clips_.push_back(clip_lbl);
      rendered_is_speech_.push_back(false);
    }
    active_clip_name_ = clip_lbl;
    ema_chunk_ms_ = 0.0;
    high_runway_streak_ = 0;
    low_step_streak_ = 0;
    active_steps_ = rcfg_.num_steps;

    const double total_ms =
        std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
    if (json_out) {
      std::ostringstream ss;
      ss << "{\"ok\":true,\"scene\":\"" << json::escape(active_scene_)
         << "\",\"live_world\":" << (live_world_mode_ ? "true" : "false")
         << ",\"non_face\":" << (non_face_scene_ ? "true" : "false")
         << ",\"ch0_steps\":"
         << (boost_world_ch0 ? world_steps
                             : (eff_steps_override > 0 ? eff_steps_override : rcfg_.num_steps))
         << ",\"ch0_ms\":" << tm0.total_ms
         << ",\"warm_bank1_ms\":" << warm_ms
         << ",\"total_ms\":" << total_ms
         << ",\"pre_rendered_frames\":" << emit_f << "}";
      *json_out = ss.str();
    }
    return true;
  }

  if (cmd == "cancel_idle") {
    // Abort an in-flight idle chunk BEFORE `v_carry_seq_` is written (Prepare/DitSlice only) so
    // an incoming `/v1/live/speak` starts Speech Chunk 0 immediately instead of burning 1.5-2.0s
    // finishing a throwaway silent idle chunk! When `force: true` (scene switch / Dream B / Wake),
    // abort ANY in-flight chunk cleanly so the new scene can take over in <40 ms!
    bool force_cancel = false;
    (void)json::get_bool(json_args, "force", force_cancel);
    bool cancelled = false;
    if (force_cancel) {
      if (live_stage_ != LiveStage::Idle) {
        live_stage_ = LiveStage::Idle;
        live_step_idx_ = 0;
        live_slice_idx_ = 0;
        live_cur_is_idle_gen_ = false;
        live_cur_is_settle_ = false;
        if (!saved_talk_prompt_.empty() && cuda_ref_ && cuda_ref_->ready()) {
          (void)set_prompt(saved_talk_prompt_, *cuda_ref_, nullptr);
          saved_talk_prompt_.clear();
        }
        cancelled = true;
      }
      if (!pending_live_chunks_.empty()) {
        pending_live_chunks_.clear();
        cancelled = true;
      }
    } else {
      if (live_cur_is_idle_gen_ && live_stage_ == LiveStage::DitSlice) {
        live_stage_ = LiveStage::Idle;
        live_step_idx_ = 0;
        live_slice_idx_ = 0;
        live_cur_is_idle_gen_ = false;
        live_cur_is_settle_ = false;
        if (!saved_talk_prompt_.empty() && cuda_ref_ && cuda_ref_->ready()) {
          (void)set_prompt(saved_talk_prompt_, *cuda_ref_, nullptr);
          saved_talk_prompt_.clear();
        }
        cancelled = true;
      }
      while (!pending_live_chunks_.empty() && pending_live_chunks_.front().is_idle_gen) {
        pending_live_chunks_.pop_front();
        cancelled = true;
      }
    }
    if (json_out) {
      *json_out = cancelled ? "{\"ok\":true,\"cancelled\":true}"
                            : "{\"ok\":true,\"cancelled\":false}";
    }
    return true;
  }

  if (cmd == "queue_audio") {
    // Never pair an unpopped silent pre-rendered talking-face chunk with newly arriving speech PCM,
    // EXCEPT for non-face live scenes (pure-T2V worlds & external-image I2V) where voiceover pairs
    // cleanly with the pre-rendered Chunk 0 for a 0 ms swap without discarding 2s of GPU work!
    if (!live_world_mode_ && !non_face_scene_) {
      while (!rendered_chunks_.empty() && !rendered_is_speech_.empty() && !rendered_is_speech_.front()) {
        rendered_chunks_.pop_front();
        if (!rendered_timings_.empty()) rendered_timings_.pop_front();
        if (!rendered_clips_.empty()) rendered_clips_.pop_front();
        rendered_is_speech_.pop_front();
      }
    }
    std::string topic = "tts/pcm_16k";
    (void)json::get_string(json_args, "topic", topic);
    const int f_pix = 1 + 8 * (rcfg_.t_lat - 1);
    const int new_f_steady = std::max(8, (rcfg_.t_lat - std::max(1, rcfg_.carry_lat)) * 8);
    const std::size_t chunk_samp =
        static_cast<std::size_t>(std::llround(static_cast<double>(f_pix) / cfg_.fps * cfg_.audio_sr));
    const std::size_t new_samp = static_cast<std::size_t>(
        std::llround(static_cast<double>(new_f_steady) / cfg_.fps * cfg_.audio_sr));
    LiveQueuedAudio job;
    job.pcm_16k.assign(chunk_samp, 0.0f);
    job.clip_label = "speech_live_" + active_scene_;
    if (bus_ref_) {
      if (const BusTensor* bt = bus_ref_->latest(topic); bt && bt->ptr && bt->byte_size >= 4) {
        const float* src = static_cast<const float*>(bt->ptr);
        const std::size_t n = bt->byte_size / sizeof(float);
        // Trailing `chunk_samp` samples form the chunk's causal window (overlapping carry + new speech)
        if (n >= chunk_samp) {
          std::memcpy(job.pcm_16k.data(), src + (n - chunk_samp), chunk_samp * sizeof(float));
          const std::size_t lb_avail = n - chunk_samp;
          if (lb_avail > 0) {
            job.lookback_16k.assign(src, src + lb_avail);
          }
        } else {
          // Right-align available rolling PCM into trailing `chunk_samp` window
          std::memcpy(job.pcm_16k.data() + (chunk_samp - n), src, n * sizeof(float));
        }
      }
    }
    (void)new_samp;
    pending_live_chunks_.push_back(std::move(job));
    if (json_out) *json_out = "{\"ok\":true}";
    return true;
  }

  if (cmd == "request_settle") {
    const int f_pix = 1 + 8 * (rcfg_.t_lat - 1);
    const std::size_t chunk_samp =
        static_cast<std::size_t>(std::llround(static_cast<double>(f_pix) / cfg_.fps * cfg_.audio_sr));
    LiveQueuedAudio job;
    job.pcm_16k.assign(chunk_samp, 0.0f);
    job.is_settle = true;
    job.clip_label = "live_settle_" + active_scene_;
    pending_live_chunks_.push_back(std::move(job));
    if (json_out) *json_out = "{\"ok\":true}";
    return true;
  }

  if (cmd == "begin_base_idle_bridge") {
    if (json_out) *json_out = "{\"ok\":true,\"bridging\":false}";
    return true;
  }

  if (cmd == "painting") {
    (void)json::get_bool(json_args, "hold", live_hold_);
    if (json_out) {
      *json_out = "{\"painted\":" + std::to_string(rendered_chunks_.size()) + ",\"busy\":" +
                  (live_stage_ != LiveStage::Idle || !pending_live_chunks_.empty() ? "true" : "false") +
                  ",\"next_ms\":" + std::to_string(live_stage_ == LiveStage::VaeDecode ? decode_step_ms_ : 40.0) + "}";
    }
    return true;
  }

  if (cmd == "request_idle") {
    // Keep a small reserve behind the gateway's playback queue. A fresh
    // voiceover can use these frames without waiting for a DiT pass.
    bool reserve = false;
    (void)json::get_bool(json_args, "reserve_world", reserve);
    const bool replenish = reserve && (live_world_mode_ || non_face_scene_) &&
        rendered_chunks_.size() <= 6 && !rendered_chunks_.empty() &&
        live_stage_ == LiveStage::Idle && pending_live_chunks_.empty();
    if (!replenish && !rendered_chunks_.empty() &&
        (rendered_is_speech_.empty() || !rendered_is_speech_.front())) {
      if (json_out) *json_out = "{\"ok\":true,\"cached\":true,\"pre_rendered\":true}";
      return true;
    }
    if (!replenish && (live_world_mode_ || non_face_scene_) &&
        (live_stage_ != LiveStage::Idle || !pending_live_chunks_.empty())) {
      if (json_out) *json_out = "{\"ok\":true,\"cached\":false}";  // on its way
      return true;
    }
    const int new_f_steady = std::max(8, (rcfg_.t_lat - std::max(1, rcfg_.carry_lat)) * 8);
    if (!live_world_mode_ && !non_face_scene_ && rcfg_.cache_idle_loop && cached_idle_valid_ &&
        !cached_idle_chunk_.empty()) {
      // Zero-GPU steady idle replay from forever-cached avatar scene idle clip!
      rendered_chunks_.push_back(cached_idle_chunk_);
      Ltx23ChunkTimings tm{};
      tm.new_frames = new_f_steady;
      tm.steps_used = 0;
      rendered_timings_.push_back(tm);
      rendered_clips_.push_back("idle_cached_" + active_scene_);
      rendered_is_speech_.push_back(false);
      active_clip_name_ = "idle_cached_" + active_scene_;
      if (json_out) *json_out = "{\"ok\":true,\"cached\":true}";
      return true;
    }
    const int f_pix = 1 + 8 * (rcfg_.t_lat - 1);
    const std::size_t chunk_samp =
        static_cast<std::size_t>(std::llround(static_cast<double>(f_pix) / cfg_.fps * cfg_.audio_sr));
    LiveQueuedAudio job;
    job.pcm_16k.assign(chunk_samp, 0.0f);
    job.is_idle_gen = true;
    // Painted on from its own last pictures, a place decays within half a minute. As in a film,
    // it changes to a new shot before that.
    job.reset_carry = !has_carry_latent_ ||
                      ((live_world_mode_ || non_face_scene_) && shot_blocks_ >= kShotBlocks);
    job.clip_label = (live_world_mode_ ? "world_live_" : "idle_gen_") + active_scene_;
    pending_live_chunks_.push_back(std::move(job));
    if (json_out) {
      if (!replenish) *json_out = "{\"ok\":true,\"cached\":false}";
      else *json_out = "{\"ok\":true,\"cached\":false,\"refilling\":true}";
    }
    return true;
  }

  if (cmd == "pop_chunk") {
    bool wait_for_refill = false;
    (void)json::get_bool(json_args, "wait_for_refill", wait_for_refill);
    if (rendered_chunks_.empty() || (wait_for_refill &&
        (live_stage_ != LiveStage::Idle || !pending_live_chunks_.empty()))) {
      if (bin_out) bin_out->clear();
      if (json_out) *json_out = "{\"has_chunk\":false}";
      return true;
    }
    auto rgb = std::move(rendered_chunks_.front());
    rendered_chunks_.pop_front();
    Ltx23ChunkTimings tm{};
    if (!rendered_timings_.empty()) {
      tm = rendered_timings_.front();
      rendered_timings_.pop_front();
    }
    std::string clip = active_clip_name_;
    if (!rendered_clips_.empty()) {
      clip = std::move(rendered_clips_.front());
      rendered_clips_.pop_front();
    }
    if (!rendered_is_speech_.empty()) {
      rendered_is_speech_.pop_front();
    }
    const int new_f_steady = std::max(8, (rcfg_.t_lat - std::max(1, rcfg_.carry_lat)) * 8);
    const int pop_f = (tm.new_frames > 0) ? tm.new_frames : new_f_steady;
    if (live_buffered_frames_ >= pop_f) live_buffered_frames_ -= pop_f;
    if (bin_out) {
      bin_out->resize(rgb.size());
      std::memcpy(bin_out->data(), rgb.data(), rgb.size());
    }
    if (json_out) {
      std::ostringstream ss;
      ss << "{\"has_chunk\":true,\"frames\":" << (tm.new_frames > 0 ? tm.new_frames : new_f_steady)
         << ",\"width\":" << rcfg_.width
         << ",\"height\":" << rcfg_.height
         << ",\"steps_used\":" << tm.steps_used
         << ",\"active_steps\":" << active_steps_
         << ",\"dit4_ms\":" << tm.dit_ms
         << ",\"vae_decode_ms\":" << tm.vae_dec_ms
         << ",\"wav2vec_ms\":" << tm.audio_mel_ms
         << ",\"audio_proj_ms\":" << tm.audio_vae_ms
         << ",\"total_ms\":" << tm.total_ms
         << ",\"new_shot\":" << (tm.new_shot ? "true" : "false")
         << ",\"clip\":\"" << json::escape(clip) << "\"}";
      *json_out = ss.str();
    }
    return true;
  }

  if (cmd == "list_prompts") {
    const auto names = prompt_names();
    std::ostringstream ss;
    ss << "{\"ok\":true,\"active_prompt\":\"" << json::escape(active_prompt_)
       << "\",\"count\":" << names.size() << ",\"prompts\":[";
    for (std::size_t i = 0; i < names.size(); ++i) {
      if (i > 0) ss << ",";
      ss << "\"" << json::escape(names[i]) << "\"";
    }
    ss << "]}";
    if (json_out) *json_out = ss.str();
    return true;
  }

  if (cmd == "register_prompt") {
    std::string prompts_path, name, v_b64, a_b64;
    int s_ctx = 0;
    bool replace = false;
    bool activate = false;
    (void)json::get_string(json_args, "prompts_path", prompts_path);
    if (prompts_path.empty()) (void)json::get_string(json_args, "path", prompts_path);
    (void)json::get_string(json_args, "name", name);
    (void)json::get_string(json_args, "v_ctx_b64", v_b64);
    (void)json::get_string(json_args, "a_ctx_b64", a_b64);
    (void)json::get_int(json_args, "s_ctx", s_ctx);
    (void)json::get_bool(json_args, "replace", replace);
    (void)json::get_bool(json_args, "activate", activate);
    int added = 0;
    if (!prompts_path.empty()) {
      if (!load_prompts_glit(prompts_path, replace, &added, err_out)) return false;
      if (activate && !name.empty() && cuda_ref_ && cuda_ref_->ready()) {
        if (!set_prompt(name, *cuda_ref_, err_out)) return false;
      }
    } else if (!name.empty() && !v_b64.empty() && !a_b64.empty() && s_ctx > 0) {
      std::vector<std::uint8_t> vb, ab;
      if (!ltx_base64_decode(v_b64, vb) || !ltx_base64_decode(a_b64, ab)) {
        if (err_out) *err_out = "register_prompt invalid base64 tensor payload";
        return false;
      }
      if ((vb.size() % 2) != 0 || (ab.size() % 2) != 0) {
        if (err_out) *err_out = "register_prompt BF16 byte length must be even";
        return false;
      }
      std::vector<std::uint16_t> v_ctx(vb.size() / 2), a_ctx(ab.size() / 2);
      std::memcpy(v_ctx.data(), vb.data(), vb.size());
      std::memcpy(a_ctx.data(), ab.data(), ab.size());
      if (!register_prompt(name, s_ctx, std::move(v_ctx), std::move(a_ctx), err_out)) return false;
      added = 1;
      if (activate && cuda_ref_ && cuda_ref_->ready()) {
        if (!set_prompt(name, *cuda_ref_, err_out)) return false;
      }
    } else {
      if (err_out) {
        *err_out = "register_prompt requires prompts_path or (name, s_ctx, v_ctx_b64, a_ctx_b64)";
      }
      return false;
    }
    if (json_out) {
      *json_out = "{\"ok\":true,\"added\":" + std::to_string(added) +
                  ",\"total_prompts\":" + std::to_string(prompts_.size()) +
                  ",\"active_prompt\":\"" + json::escape(active_prompt_) + "\"}";
    }
    return true;
  }

  if (cmd == "render_video") {
    if (!cuda_ref_) {
      if (err_out) *err_out = "LTX-2.3 render_video requires CUDA runtime";
      return false;
    }
    if (live_stage_ != LiveStage::Idle || !pending_live_chunks_.empty()) {
      if (err_out) *err_out = "LTX-2.3 busy with active live video streaming";
      return false;
    }
    std::string ref_path, last_frame_path, wav_path, out_rgb_path, prompt_name, prompt_seq_csv;
    std::string quality_profile = "cinema";
    bool no_ref = false;
    bool has_chunks_arg = false;
    bool restore_config = true;
    int num_chunks = 4;
    double duration_s = 0.0;
    (void)json::get_string(json_args, "quality_profile", quality_profile);
    const bool use_cinema_defaults = (quality_profile != "live" && quality_profile != "fast");
    int steps = (use_cinema_defaults && cfg_.is_ltx25) ? 8 : rcfg_.num_steps;
    int t_lat = rcfg_.t_lat;
    int carry_lat = rcfg_.carry_lat;
    int kv_carry_from_step = rcfg_.kv_carry_from_step;
    int v2a_steps = (use_cinema_defaults && cfg_.is_ltx25) ? 8 : rcfg_.v2a_steps;
    int max_ctx = (use_cinema_defaults && cfg_.is_ltx25) ? 1024 : rcfg_.max_ctx;
    int ref_crf = rcfg_.ref_crf;
    int overlap_blend = rcfg_.overlap_blend;
    int audio_lookback_lat = rcfg_.audio_lookback_lat;
    bool ref_guide_neg1 = rcfg_.ref_guide_neg1;
    bool use_fp8_attn = (use_cinema_defaults && cfg_.is_ltx25) ? false : rcfg_.use_fp8_attn;
    double ancestral_eta_d = -1.0;
    int seed_i = 42;
    (void)json::get_string(json_args, "ref", ref_path);
    if (ref_path.empty()) (void)json::get_string(json_args, "first_frame", ref_path);
    if (ref_path.empty()) (void)json::get_string(json_args, "image_path", ref_path);
    (void)json::get_string(json_args, "last_frame", last_frame_path);
    if (last_frame_path.empty()) (void)json::get_string(json_args, "last_frame_path", last_frame_path);
    (void)json::get_string(json_args, "wav", wav_path);
    (void)json::get_string(json_args, "out_rgb", out_rgb_path);
    (void)json::get_string(json_args, "prompt", prompt_name);
    (void)json::get_string(json_args, "prompt_seq", prompt_seq_csv);
    (void)json::get_bool(json_args, "no_ref", no_ref);
    (void)json::get_bool(json_args, "restore_config", restore_config);
    has_chunks_arg = json::get_int(json_args, "chunks", num_chunks);
    (void)json::get_number(json_args, "duration", duration_s);
    const bool has_steps_arg = json::get_int(json_args, "steps", steps);
    const bool has_tlat_arg = json::get_int(json_args, "t_lat", t_lat);
    (void)json::get_int(json_args, "carry_lat", carry_lat);
    (void)json::get_int(json_args, "kv_carry_from_step", kv_carry_from_step);
    const bool has_v2a_arg = json::get_int(json_args, "v2a_steps", v2a_steps);
    (void)json::get_int(json_args, "max_ctx", max_ctx);
    (void)json::get_int(json_args, "ref_crf", ref_crf);
    (void)json::get_int(json_args, "overlap_blend", overlap_blend);
    (void)json::get_int(json_args, "audio_lookback_lat", audio_lookback_lat);
    const bool has_ref_guide_arg = json::get_bool(json_args, "ref_guide_neg1", ref_guide_neg1);
    (void)json::get_bool(json_args, "use_fp8_attn", use_fp8_attn);
    (void)json::get_number(json_args, "ancestral_eta", ancestral_eta_d);
    (void)json::get_int(json_args, "seed", seed_i);

    GuidedArgs guided;
    if (!guided.read(json_args, has_finisher(), err_out)) return false;
    if (has_steps_arg && !has_v2a_arg && use_cinema_defaults) {
      v2a_steps = steps;
    }
    // In cinema offline mode, prefer a single clean pass (`t_lat = 12`, or up to `16` if the
    // loaded TRT VAE supports it) so 3-5s clips have ZERO chunk-stitch seams!
    if (!has_tlat_arg && !has_chunks_arg && use_cinema_defaults && duration_s > 0.0) {
      const int target_f = static_cast<int>(std::llround(duration_s * cfg_.fps));
      int want_tlat = std::clamp((target_f - 1 + 7) / 8 + 1, 6, 16);
      int max_supported_tlat = 12;
#if GLITTER_HAS_CUDA
      if (vae_dec_trt_.valid()) {
        std::string probe_err;
        if (vae_dec_trt_.set_input_shape(
                "latents", {1, cfg_.v_in_ch, 16, rcfg_.height / 32, rcfg_.width / 32},
                &probe_err)) {
          max_supported_tlat = 16;
        }
      }
#endif
      // Optional offline long shot. Only extend the global denoising window
      // when the complete shot fits. Never change live/forge timing.
      if (const char* opt = std::getenv("GLITTER_LTX25_CINEMA_MAX_LATENTS");
          cfg_.is_ltx25 && opt && max_supported_tlat == 16 && target_f > 129 &&
          last_frame_path.empty() && prompt_seq_csv.empty()) {
        want_tlat = max_supported_tlat = cinema_latents(target_f, opt);
      }
      t_lat = std::min(want_tlat, max_supported_tlat);
    }
    if (!has_chunks_arg && duration_s > 0.0) {
      const int f_first = 1 + 8 * (t_lat - 1);
      const int f_steady = std::max(8, (t_lat - std::max(1, carry_lat)) * 8);
      const int target_f = static_cast<int>(std::llround(duration_s * cfg_.fps));
      // Allow up to 8 frames (0.32s) tolerance so duration=5.0s (125f) fits cleanly in a single
      // t_lat=16 (121f = 4.84s) pass (~7.5s) instead of exploding into 2x t_lat=16 = 233f (~49s)!
      if (target_f <= f_first + 8) {
        num_chunks = 1;
      } else {
        num_chunks = 1 + (target_f - f_first + f_steady - 1) / f_steady;
      }
      num_chunks = std::clamp(num_chunks, 1, 16);
    }
    if (!has_ref_guide_arg && !last_frame_path.empty()) {
      ref_guide_neg1 = true;
    } else if (!has_ref_guide_arg && use_cinema_defaults && num_chunks == 1 &&
               last_frame_path.empty() && prompt_seq_csv.empty()) {
      ref_guide_neg1 = false;
    }
    if (t_lat > 16) {
      if (t_lat > 64 || num_chunks != 1 || !cfg_.is_ltx25 || ref_guide_neg1) {
        if (err_out) *err_out = "Long LTX-2.5 requires one offline pass without an end guide";
        return false;
      }
      std::fprintf(stderr, "[ltx25] One DiT pass, %d latents, %d frames, tiled VAE\n",
                   t_lat, 1 + 8 * (t_lat - 1));
    }
    const float eff_eta =
        (ancestral_eta_d >= 0.0) ? std::clamp(static_cast<float>(ancestral_eta_d), 0.0f, 1.0f)
                                 : ((cfg_.is_ltx25 && steps >= 4) ? 1.0f : 0.0f);

    const Ltx23RunConfig saved_rcfg = rcfg_;
    const std::string saved_prompt = active_prompt_;
    bool reconfigured_for_video = false;
    struct VideoRestoreGuard {
      Ltx23ModelSlot* self;
      const Ltx23RunConfig& orig_cfg;
      const std::string& orig_prompt;
      bool& did_reconf;
      bool want_restore;
      ~VideoRestoreGuard() {
        if (!self) return;
        self->clear_end_reference();
        if (!self->cuda_ref_ || !self->cuda_ref_->ready()) return;
#if GLITTER_HAS_CUDA
        (void)self->set_guide_rope_frame(0, -1, self->cuda_ref_->stream());
#endif
        if (want_restore && did_reconf) {
          (void)self->configure(orig_cfg, *self->cuda_ref_, nullptr);
        }
        if (want_restore && !orig_prompt.empty() && orig_prompt != self->active_prompt_ &&
            self->prompts_.count(orig_prompt) > 0) {
          (void)self->set_prompt(orig_prompt, *self->cuda_ref_, nullptr);
        }
      }
    } video_guard{this, saved_rcfg, saved_prompt, reconfigured_for_video, restore_config};

    if (guided.steps > 0 || rcfg_.guided_steps > 0 || steps != rcfg_.num_steps || t_lat != rcfg_.t_lat || carry_lat != rcfg_.carry_lat ||
        kv_carry_from_step != rcfg_.kv_carry_from_step || v2a_steps != rcfg_.v2a_steps ||
        max_ctx != rcfg_.max_ctx || ref_crf != rcfg_.ref_crf ||
        overlap_blend != rcfg_.overlap_blend || audio_lookback_lat != rcfg_.audio_lookback_lat ||
        ref_guide_neg1 != rcfg_.ref_guide_neg1 || use_fp8_attn != rcfg_.use_fp8_attn ||
        std::fabs(eff_eta - rcfg_.ancestral_eta) > 1e-5f) {
      Ltx23RunConfig next = rcfg_;
      next.num_steps = steps;
      next.t_lat = t_lat;
      next.carry_lat = carry_lat;
      next.kv_carry_from_step = kv_carry_from_step;
      next.v2a_steps = v2a_steps;
      next.max_ctx = max_ctx;
      next.ref_crf = ref_crf;
      next.overlap_blend = overlap_blend;
      next.audio_lookback_lat = audio_lookback_lat;
      next.ref_guide_neg1 = ref_guide_neg1;
      next.use_fp8_attn = use_fp8_attn;
      next.ancestral_eta = eff_eta;
      guided.put(next);
      if (!configure(next, *cuda_ref_, err_out)) return false;
      reconfigured_for_video = true;
    }
    if (guided.steps > 0 && !stay_away_from(guided.negative, err_out)) return false;
    if (prompt_seq_csv.empty() && !prompt_name.empty() && prompt_name != active_prompt_) {
      if (!set_prompt(prompt_name, *cuda_ref_, err_out)) return false;
    }

    // Load reference portrait (PNG, JPEG, PPM P6, or raw RGB24) with LTX-2.3 CRF-33 conditioning
    if (!ref_path.empty()) {
      std::vector<std::uint8_t> ref_rgb;
      int rw = rcfg_.width, rh = rcfg_.height;
      std::string dec_err;
      bool ok_img = decode_image_file_rgb24(ref_path, ref_rgb, rw, rh, &dec_err);
      if (!ok_img) {
        rw = rcfg_.width;
        rh = rcfg_.height;
        ok_img = read_raw_rgb24(ref_path, rw, rh, ref_rgb, err_out);
      }
      if (!ok_img) return false;
      if (!set_reference_rgb24(ref_rgb.data(), rw, rh, *cuda_ref_, err_out, ref_crf)) return false;
      maybe_yield_rt();
    }
    clear_end_reference();
    bool has_distinct_last_frame = false;
    if (!last_frame_path.empty()) {
      std::vector<std::uint8_t> end_rgb;
      int ew = rcfg_.width, eh = rcfg_.height;
      std::string dec_err;
      bool ok_img = decode_image_file_rgb24(last_frame_path, end_rgb, ew, eh, &dec_err);
      if (!ok_img) {
        ew = rcfg_.width;
        eh = rcfg_.height;
        ok_img = read_raw_rgb24(last_frame_path, ew, eh, end_rgb, err_out);
      }
      if (!ok_img) return false;
      if (!set_end_reference_rgb24(end_rgb.data(), ew, eh, *cuda_ref_, err_out, ref_crf)) {
        return false;
      }
      maybe_yield_rt();
      has_distinct_last_frame = true;
    }

    // Load audio WAV -> anti-aliased 16 kHz float PCM (duplicated to stereo inside render_chunk)
    std::vector<float> audio_16k;
    if (!wav_path.empty()) {
      std::vector<float> raw;
      std::uint32_t sr = 16000;
      if (!read_wav_mono_f32(wav_path, raw, &sr, err_out)) return false;
      audio_16k = resample_sinc(raw.data(), raw.size(), sr, 16000);
    } else {
      audio_16k.assign(static_cast<std::size_t>(std::max(num_chunks, 1) + 2) * 16000, 0.0f);
    }

    const int f_pix = 1 + 8 * (rcfg_.t_lat - 1);
    const int new_f_steady = (rcfg_.t_lat - std::max(1, rcfg_.carry_lat)) * 8;
    const int carry_f_steady = f_pix - new_f_steady;
    // Full overlap crossfade across the carried tail (matches Lightricks decode_chunks overlap_blend_frames)
    const int blend_f =
        (rcfg_.carry_lat >= 2 && num_chunks > 1 && rcfg_.overlap_blend > 0 && carry_f_steady > 1)
            ? std::min({rcfg_.overlap_blend, carry_f_steady, new_f_steady})
            : 0;
    const std::size_t frame_bytes = static_cast<std::size_t>(rcfg_.width) * rcfg_.height * 3;
    const std::size_t chunk_aud_samples =
        static_cast<std::size_t>(std::llround(static_cast<double>(f_pix) / cfg_.fps * 16000.0));
    const std::size_t stride_aud_samples =
        static_cast<std::size_t>(std::llround(static_cast<double>(new_f_steady) / cfg_.fps * 16000.0));
    const std::size_t max_lb_samples =
        static_cast<std::size_t>(std::max(0, rcfg_.audio_lookback_lat)) *
        static_cast<std::size_t>(cfg_.audio_ds * cfg_.audio_hop);

    std::ofstream ofs;
    if (!out_rgb_path.empty()) {
      ofs.open(out_rgb_path, std::ios::binary);
      if (!ofs) {
        if (err_out) *err_out = "failed to open output RGB24 file: " + out_rgb_path;
        return false;
      }
    }

    // Parse optional per-chunk prompt schedule (`prompt_seq`: comma-separated tokens):
    //   "name"  -> smooth carry continuation (switches prompt if changed)
    //   "~name" -> hard camera cut to pure T2V (reset_carry=true, use_ref=false)
    //   "^name" -> hard camera cut back to reference portrait (reset_carry=true, use_ref=true)
    struct ChunkPlan {
      std::string prompt;
      bool hard_cut{false};
      bool use_ref{true};
    };
    std::vector<ChunkPlan> plan;
    if (!prompt_seq_csv.empty()) {
      std::istringstream pss(prompt_seq_csv);
      std::string tok;
      while (std::getline(pss, tok, ',')) {
        if (tok.empty()) continue;
        ChunkPlan cp;
        if (tok[0] == '~') {
          cp.hard_cut = true;
          cp.use_ref = false;
          cp.prompt = tok.substr(1);
        } else if (tok[0] == '^') {
          cp.hard_cut = true;
          cp.use_ref = true;
          cp.prompt = tok.substr(1);
        } else {
          cp.prompt = tok;
          cp.use_ref = !no_ref;
        }
        plan.push_back(std::move(cp));
      }
      if (!plan.empty()) num_chunks = static_cast<int>(plan.size());
    }

    std::vector<Ltx23ChunkTimings> timings;
    std::vector<std::uint8_t> pending_tail;
    std::vector<std::uint8_t> blended_buf;
    int total_emitted_frames = 0;
    std::size_t aud_cursor = 0;

    for (int c = 0; c < num_chunks; ++c) {
      const bool is_cut = (c == 0) || (!plan.empty() && plan[static_cast<std::size_t>(c)].hard_cut);
      const bool next_is_cut =
          (c + 1 < num_chunks) && !plan.empty() && plan[static_cast<std::size_t>(c + 1)].hard_cut;
      const bool chunk_use_ref =
          !plan.empty() ? plan[static_cast<std::size_t>(c)].use_ref : !no_ref;
      if (!plan.empty()) {
        const std::string& want_p = plan[static_cast<std::size_t>(c)].prompt;
        if (!want_p.empty() && want_p != active_prompt_) {
          if (!set_prompt(want_p, *cuda_ref_, err_out)) return false;
        }
      }

      std::vector<float> win(chunk_aud_samples, 0.0f);
      if (aud_cursor < audio_16k.size()) {
        const std::size_t avail = std::min(chunk_aud_samples, audio_16k.size() - aud_cursor);
        std::memcpy(win.data(), audio_16k.data() + aud_cursor, avail * sizeof(float));
      }
      // Causal audio history right before aud_cursor (keeps AudioEncoder continuous across chunks!)
      const float* lb_ptr = nullptr;
      std::size_t lb_len = 0;
      if (c > 0 && max_lb_samples > 0 && aud_cursor > 0) {
        lb_len = std::min(max_lb_samples, aud_cursor);
        lb_ptr = audio_16k.data() + (aud_cursor - lb_len);
      }

      std::vector<std::uint8_t> rgb;
      Ltx23ChunkTimings tm{};
      const std::uint64_t cseed =
          static_cast<std::uint64_t>(seed_i) + static_cast<std::uint64_t>(c) * 1009ULL;
      const int end_pin_f = (has_distinct_last_frame && (c + 1 == num_chunks)) ? (f_pix - 1) : -1;
      if (!render_chunk(win.data(), win.data(), win.size(), 16000, /*reset_carry=*/is_cut, cseed,
                        *cuda_ref_, rgb, &tm, err_out, lb_ptr, lb_ptr, lb_len, chunk_use_ref, 0,
                        end_pin_f)) {
        clear_end_reference();
#if GLITTER_HAS_CUDA
        if (cuda_ref_ && cuda_ref_->ready()) (void)set_guide_rope_frame(0, -1, cuda_ref_->stream());
#endif
        return false;
      }
      timings.push_back(tm);

      // Stitch frames with optional rt15-style overlap pixel crossfade across smooth chunk seams!
      const bool is_last = (c + 1 == num_chunks);
      const bool flush_end = is_last || next_is_cut;
      if (blend_f > 0) {
        if (!is_cut && !pending_tail.empty()) {
          const int blend_start = carry_f_steady - blend_f;
          blended_buf.resize(static_cast<std::size_t>(blend_f) * frame_bytes);
          blend_overlap_rgb24(
              pending_tail.data(),
              rgb.data() + static_cast<std::size_t>(blend_start) * frame_bytes,
              blended_buf.data(), blend_f, frame_bytes);
          if (ofs.is_open()) {
            ofs.write(reinterpret_cast<const char*>(blended_buf.data()),
                      static_cast<std::streamsize>(blended_buf.size()));
          }
          total_emitted_frames += blend_f;
          pending_tail.clear();
        }
        const int body_start = is_cut ? 0 : carry_f_steady;
        const int body_end = flush_end ? f_pix : (f_pix - blend_f);
        const int body_f = body_end - body_start;
        if (ofs.is_open() && body_f > 0) {
          ofs.write(reinterpret_cast<const char*>(
                        rgb.data() + static_cast<std::size_t>(body_start) * frame_bytes),
                    static_cast<std::streamsize>(static_cast<std::size_t>(body_f) * frame_bytes));
        }
        total_emitted_frames += body_f;
        if (!flush_end) {
          pending_tail.assign(
              rgb.begin() + static_cast<std::ptrdiff_t>(body_end * frame_bytes),
              rgb.begin() + static_cast<std::ptrdiff_t>(f_pix * frame_bytes));
        }
      } else {
        const int skip_f = is_cut ? 0 : carry_f_steady;
        const int emit_f = f_pix - skip_f;
        if (ofs.is_open() && emit_f > 0) {
          ofs.write(reinterpret_cast<const char*>(
                        rgb.data() + static_cast<std::size_t>(skip_f) * frame_bytes),
                    static_cast<std::streamsize>(static_cast<std::size_t>(emit_f) * frame_bytes));
        }
        total_emitted_frames += emit_f;
      }

      if (next_is_cut) {
        aud_cursor += chunk_aud_samples;
      } else if (is_cut) {
        aud_cursor += static_cast<std::size_t>(
            std::llround(static_cast<double>(f_pix - carry_f_steady) / cfg_.fps * 16000.0));
      } else {
        aud_cursor += stride_aud_samples;
      }
      if (c == 0 && bin_out) {
        bin_out->resize(rgb.size());
        std::memcpy(bin_out->data(), rgb.data(), rgb.size());
      }
    }
    clear_end_reference();
#if GLITTER_HAS_CUDA
    if (cuda_ref_ && cuda_ref_->ready()) (void)set_guide_rope_frame(0, -1, cuda_ref_->stream());
#endif

    // Compute steady-state stats: when carry_lat >= 2, Chunk 0 is 1f ref, Chunk 1 warms steady n_clean,
    // Chunk 2 captures steady CUDA Graphs, Chunk 3+ is pure steady-state graph replay!
    const std::size_t s0 =
        (rcfg_.carry_lat >= 2 && timings.size() >= 4)
            ? 3
            : (timings.size() >= 3 ? 2 : (timings.size() >= 2 ? 1 : 0));
    const double cnt = static_cast<double>(timings.size() - s0);
    double s_mel = 0, s_avae = 0, s_pre = 0, s_dit = 0, s_step = 0, s_vae = 0, s_tot = 0;
    for (std::size_t i = s0; i < timings.size(); ++i) {
      s_mel += timings[i].audio_mel_ms;
      s_avae += timings[i].audio_vae_ms;
      s_pre += timings[i].audio_prepass_ms;
      s_dit += timings[i].dit_ms;
      s_step += timings[i].dit_step_ms;
      s_vae += timings[i].vae_dec_ms;
      s_tot += timings[i].total_ms;
    }
    s_mel /= cnt; s_avae /= cnt; s_pre /= cnt; s_dit /= cnt; s_step /= cnt; s_vae /= cnt; s_tot /= cnt;
    const double fps = s_tot > 0.0 ? (static_cast<double>(new_f_steady) * 1000.0 / s_tot) : 0.0;

    if (json_out) {
      std::ostringstream ss;
      ss << "{\"ok\":true"
         << ",\"width\":" << rcfg_.width
         << ",\"height\":" << rcfg_.height
         << ",\"t_lat\":" << rcfg_.t_lat
         << ",\"carry_lat\":" << rcfg_.carry_lat
         << ",\"kv_carry_from_step\":" << rcfg_.kv_carry_from_step
         << ",\"v2a_steps\":" << rcfg_.v2a_steps
         << ",\"max_ctx\":" << active_ctx_len_
         << ",\"ref_crf\":" << rcfg_.ref_crf
         << ",\"overlap_blend\":" << blend_f
         << ",\"steps\":" << rcfg_.num_steps
         << ",\"chunks\":" << num_chunks
         << ",\"emitted_frames\":" << total_emitted_frames
         << ",\"new_frames_per_chunk\":" << new_f_steady
         << ",\"audio_mel_ms\":" << s_mel
         << ",\"audio_vae_ms\":" << s_avae
         << ",\"audio_prepass_ms\":" << s_pre
         << ",\"dit_ms\":" << s_dit
         << ",\"dit_step_ms\":" << s_step
         << ",\"vae_dec_ms\":" << s_vae
         << ",\"chunk_ms\":" << s_tot
         << ",\"fps\":" << fps
         << ",\"weight_bytes\":" << weight_bytes_ << "}";
      *json_out = ss.str();
    }
    return true;
  }

  if (err_out) *err_out = "LTX-2.3 unknown command: " + std::string(cmd);
  return false;
}

}  // namespace glitter

extern "C" GLITTER_SPARKLE_EXPORT const glitter::GlitterSparkleV1* glitter_sparkle_v1() {
  return &glitter::kLtx23SparkleDesc;
}

#ifdef GLITTER_LTX_IS_25
extern "C" GLITTER_SPARKLE_EXPORT int glitter_ltx25_selftest() {
#else
extern "C" GLITTER_SPARKLE_EXPORT int glitter_ltx23_selftest() {
#endif
  using glitter::Ltx23ModelSlot;

  // The full model's schedule is the one it was published with (LTXVScheduler, 30 steps, 9x16x16 and 16x16x16).
  for (const auto& [tokens, second, middle] : {std::tuple{2304, 0.99141f, 0.81899f}, {4096, 0.99496f, 0.88448f}}) {
    const auto s = Ltx23ModelSlot::guided_sigmas(30, tokens);
    const auto near = [](float got, float want) { return std::fabs(got - want) < 2e-5f; };
    if (s.size() != 31 || !near(s[0], 1.0f) || !near(s[1], second) || !near(s[14], middle) ||
        !near(s[29], 0.1f) || s[30] != 0.0f) {
      return 40;
    }
    int guided = 0;
    const auto f = Ltx23ModelSlot::guided_sigmas(30, tokens, 3, guided);
    if (guided < 2 || f.size() != static_cast<std::size_t>(guided) + 4 || f[1] != s[1] || !(f[guided - 1] > f[guided]) ||
        f[guided] != 0.909375f || s[guided] > 0.909375f || f.back() != 0.0f) {
      return 42;
    }
  }
#if GLITTER_HAS_CUDA
  if (int gpus = 0; cudaGetDeviceCount(&gpus) == cudaSuccess && gpus > 0) {
    const float err = glitter::kernels::ltx23::mxfp8_gemm_error();
    std::fprintf(stderr, "[ltx-selftest] MXFP8 product is off by %.3f%%\n", 100.0f * err);
    if (!(err > 0.0f && err < 0.04f)) return 41;  // rounding both sides to three bits gives 3.3%
  }
#endif

  // 1. Adaptive 4->3->4 step controller:
  //    - Healthy 52f runway must NOT degrade even if EMA is temporarily elevated.
  //    - Tight 16f runway degrades 4->3 immediately.
  //    - Recovers 3->4 after 2 consecutive healthy chunks (>=48f + <=0.76 budget), OR after
  //      3 consecutive 3-step chunks whenever runway >=36f (periodic 4-step detail polish!).
  int streak = 0;
  int low_streak = 0;
  bool deg = false, rec = false;
  if (Ltx23ModelSlot::decide_adaptive_steps(4, 4, 3, true, 52, 1250.0, 1280.0, streak, deg, rec,
                                            &low_streak) != 4 ||
      deg || rec || low_streak != 0) {
    return 1;
  }
  if (Ltx23ModelSlot::decide_adaptive_steps(4, 4, 3, true, 16, 1000.0, 1280.0, streak, deg, rec,
                                            &low_streak) != 3 ||
      !deg || rec || low_streak != 1) {
    return 2;
  }
  if (Ltx23ModelSlot::decide_adaptive_steps(3, 4, 3, true, 56, 850.0, 1280.0, streak, deg, rec,
                                            &low_streak) != 3 ||
      deg || rec || streak != 1) {
    return 3;
  }
  if (Ltx23ModelSlot::decide_adaptive_steps(3, 4, 3, true, 56, 850.0, 1280.0, streak, deg, rec,
                                            &low_streak) != 4 ||
      deg || !rec || streak != 0 || low_streak != 0) {
    return 4;
  }
  // Verify periodic 4-step polish fires on the 4th chunk after 3 consecutive 3-step chunks @ 38f
  streak = 0;
  low_streak = 3;
  if (Ltx23ModelSlot::decide_adaptive_steps(3, 4, 3, true, 38, 1050.0, 1280.0, streak, deg, rec,
                                            &low_streak) != 4 ||
      deg || !rec || low_streak != 0) {
    return 9;
  }

  // 2. Carry-latent soft AdaIN drift anchor:
  //    - Simulate 16 chained chunks with systematic -4% scale & -0.05 mean decay per chunk.
  //    - Without anchor (alpha=0), mean drifts by ~-0.6 and std shrinks by ~48%.
  //    - With anchor (alpha=0.35), mean & std remain tightly bounded around anchor across all 16 chunks!
  constexpr int kF = 2, kHW = 16, kC = 4;
  std::vector<float> base(static_cast<std::size_t>(kF) * kHW * kC);
  for (int f = 0; f < kF; ++f) {
    for (int p = 0; p < kHW; ++p) {
      for (int c = 0; c < kC; ++c) {
        base[(static_cast<std::size_t>(f) * kHW + p) * kC + c] =
            0.5f * static_cast<float>(c + 1) + ((p & 1) ? 0.8f : -0.8f) + 0.1f * static_cast<float>(p % 5);
      }
    }
  }
  float mu0[kC]{}, std0[kC]{};
  Ltx23ModelSlot::compute_latent_channel_stats_f32(base.data(), kF * kHW, kC, mu0, std0);

  // alpha=0 must be an exact no-op
  std::vector<float> noop = base;
  Ltx23ModelSlot::anchor_carry_latent_f32(noop.data(), mu0, std0, kF, kHW, kC, 0.0f);
  if (noop != base) return 5;

  // 16-chunk drift simulation with default Huber-clamped anchor (alpha=0.22, std_alpha=0.055, gain [0.95, 1.05])
  std::vector<float> cur = base;
  for (int ch = 0; ch < 16; ++ch) {
    for (float& v : cur) v = v * 0.985f - 0.03f;
    Ltx23ModelSlot::anchor_carry_latent_f32(cur.data(), mu0, std0, kF, kHW, kC, 0.22f);
  }
  float mu16[kC]{}, std16[kC]{};
  Ltx23ModelSlot::compute_latent_channel_stats_f32(cur.data(), kF * kHW, kC, mu16, std16);
  for (int c = 0; c < kC; ++c) {
    if (std::fabs(mu16[c] - mu0[c]) > 0.25f) return 6;
    if (std::fabs(std16[c] - std0[c]) / std::max(std0[c], 1e-4f) > 0.20f) return 7;
  }

  // Verify Huber mean shift clamp prevents large outlier framing shift from over-pushing a single chunk
  std::vector<float> shifted = base;
  for (float& v : shifted) v += 5.0f;
  Ltx23ModelSlot::anchor_carry_latent_f32(shifted.data(), mu0, std0, kF, kHW, kC, 0.50f, 0.125f,
                                          0.95f, 1.05f, 0.10f);
  float mu_s[kC]{}, std_s[kC]{};
  Ltx23ModelSlot::compute_latent_channel_stats_f32(shifted.data(), kF * kHW, kC, mu_s, std_s);
  for (int c = 0; c < kC; ++c) {
    const float moved = (mu0[c] + 5.0f) - mu_s[c];
    const float cap = 0.10f * std::max(std0[c], 0.25f) + 1e-4f;
    if (moved < 0.0f || moved > cap) return 8;
  }

  // 3. Zero-lag seam residual decay: bridges static offset over 3 frames without lagging frame 3+
  {
    std::uint8_t prev_last[3] = {120, 100, 80};
    std::uint8_t cur_ref[3] = {100, 100, 120};  // delta = +20, 0, -40
    std::uint8_t emit[4 * 3] = {100, 100, 120, 100, 100, 120, 100, 100, 120, 100, 100, 120};
    Ltx23ModelSlot::apply_seam_residual_rgb24(prev_last, cur_ref, emit, 4, 3, 3);
    // f=0: +15, 0, -30; f=1: +10, 0, -20; f=2: +5, 0, -10; f=3: untouched!
    if (emit[0] != 115 || emit[1] != 100 || emit[2] != 90) return 10;
    if (emit[3] != 110 || emit[5] != 100) return 11;
    if (emit[6] != 105 || emit[8] != 110) return 12;
    if (emit[9] != 100 || emit[10] != 100 || emit[11] != 120) return 13;
  }

  // 4. Single-frame 3D Split-RoPE exact parity with frame 0 of multi-frame video RoPE (t_sec=0.02s)
  {
    const int max_pos[3] = {20, 2048, 2048};
    std::vector<float> full_cs, frame0_cs;
    Ltx23ModelSlot::build_video_split_rope_cs(2, 4, 4, 25.0f, 128, 10000.0f, max_pos, full_cs);
    Ltx23ModelSlot::build_video_frame_split_rope_cs(0.02f, 4, 4, 128, 10000.0f, max_pos, frame0_cs);
    if (frame0_cs.size() != full_cs.size() / 2) return 14;
    for (std::size_t i = 0; i < frame0_cs.size(); ++i) {
      if (std::fabs(frame0_cs[i] - full_cs[i]) > 1e-6f) return 15;
    }

    // 5. ImageGuide(frame_idx=-1) negative-time 3D Split-RoPE (t_sec = -0.02s):
    //    Pad + spatial Y/X channels match frame 0 identically; temporal channels sit at t = -0.02s
    //    with unit-circle (cos, sin) distinct from frame 0 (t = +0.02s).
    std::vector<float> neg1_cs;
    Ltx23ModelSlot::build_video_frame_split_rope_cs(-0.02f, 4, 4, 128, 10000.0f, max_pos, neg1_cs);
    if (neg1_cs.size() != frame0_cs.size()) return 16;
    const int half_dim = 128 / 2;
    const int n_fpd = 128 / 6;
    const int pad_size = half_dim - n_fpd * 3;
    int temporal_diffs = 0;
    for (int tok = 0; tok < 16; ++tok) {
      const float* p0 = frame0_cs.data() + static_cast<std::size_t>(tok) * half_dim * 2;
      const float* pn = neg1_cs.data() + static_cast<std::size_t>(tok) * half_dim * 2;
      for (int p = 0; p < pad_size; ++p) {
        if (std::fabs(pn[2 * p] - p0[2 * p]) > 1e-6f ||
            std::fabs(pn[2 * p + 1] - p0[2 * p + 1]) > 1e-6f) return 17;
      }
      for (int k = 0; k < n_fpd; ++k) {
        const int base = pad_size + k * 3;
        // Spatial Y and X channels must match identically
        for (int ax = 1; ax <= 2; ++ax) {
          if (std::fabs(pn[2 * (base + ax)] - p0[2 * (base + ax)]) > 1e-6f ||
              std::fabs(pn[2 * (base + ax) + 1] - p0[2 * (base + ax) + 1]) > 1e-6f) return 18;
        }
        // Temporal channel must lie on unit circle and differ from t = +0.02s
        const float cn = pn[2 * base];
        const float sn = pn[2 * base + 1];
        if (std::fabs(cn * cn + sn * sn - 1.0f) > 1e-5f) return 19;
        if (std::fabs(cn - p0[2 * base]) > 1e-4f || std::fabs(sn - p0[2 * base + 1]) > 1e-4f) {
          ++temporal_diffs;
        }
      }
    }
    if (temporal_diffs == 0) return 20;
  }

  // 6. Hot prompt registration & `.glit` prompt-pack reload round-trip (zero CUDA required!)
  {
    Ltx23ModelSlot slot(99, "ltx25-test");
    const int sc = 4;
    std::vector<std::uint16_t> vc(static_cast<std::size_t>(sc) * slot.config().v_dim, 0x3C00);
    std::vector<std::uint16_t> ac(static_cast<std::size_t>(sc) * slot.config().a_dim, 0x3C00);
    std::string perr;
    if (!slot.register_prompt("std_wave", sc, vc, ac, &perr)) return 21;
    const auto names = slot.prompt_names();
    if (names.size() != 1 || names[0] != "std_wave") return 22;
    // Reject mismatched dimensions cleanly
    std::vector<std::uint16_t> bad_v(8, 0);
    if (slot.register_prompt("bad", sc, bad_v, ac, &perr)) return 23;

    // 7. Cooperative RT GPU yield hook wiring + live-busy refusal guard
    int yield_calls = 0;
    glitter::GpuYieldHook hook{
        [](void* u) noexcept { return ++(*static_cast<int*>(u)) > 0; },
        &yield_calls,
    };
    slot.set_gpu_yield_hook(&hook);
    if (slot.gpu_yield_hook() != &hook) return 24;
    std::string st_j;
    if (!slot.command("status", "{}", &st_j, nullptr, &perr)) return 25;
    if (st_j.find("\"has_gpu_yield\":true") == std::string::npos) return 26;
    slot.set_gpu_yield_hook(nullptr);
    if (!slot.command("status", "{}", &st_j, nullptr, &perr)) return 27;
    if (st_j.find("\"has_gpu_yield\":false") == std::string::npos) return 28;
  }
  return 0;
}
