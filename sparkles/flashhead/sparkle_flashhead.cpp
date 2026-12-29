#include "flashhead.hpp"
#include "kernels_flashhead.hpp"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <sstream>

#if GLITTER_HAS_ZLIB
#include <zlib.h>
#endif

#include "glitter/audio_io.hpp"
#include "glitter/sparkle.hpp"

namespace glitter {

namespace {

inline std::uint32_t fh_read_be32(const std::uint8_t* p) noexcept {
  return (static_cast<std::uint32_t>(p[0]) << 24) | (static_cast<std::uint32_t>(p[1]) << 16) |
         (static_cast<std::uint32_t>(p[2]) << 8) | static_cast<std::uint32_t>(p[3]);
}

inline std::uint8_t fh_paeth(int a, int b, int c) noexcept {
  const int p = a + b - c;
  const int pa = std::abs(p - a);
  const int pb = std::abs(p - b);
  const int pc = std::abs(p - c);
  if (pa <= pb && pa <= pc) return static_cast<std::uint8_t>(a);
  if (pb <= pc) return static_cast<std::uint8_t>(b);
  return static_cast<std::uint8_t>(c);
}

bool fh_decode_png_or_ppm_file(const std::string& path, std::vector<std::uint8_t>& rgb_out,
                               int& w_out, int& h_out, std::string* err_out) {
  std::ifstream ifs(path, std::ios::binary | std::ios::ate);
  if (!ifs) {
    if (err_out) *err_out = "FlashHead failed to open image: " + path;
    return false;
  }
  const auto sz = ifs.tellg();
  if (sz < 8) {
    if (err_out) *err_out = "FlashHead image too small: " + path;
    return false;
  }
  ifs.seekg(0, std::ios::beg);
  std::vector<std::uint8_t> data(static_cast<std::size_t>(sz));
  if (!ifs.read(reinterpret_cast<char*>(data.data()), sz)) return false;
  const std::size_t len = data.size();

  // P6 PPM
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
      if (err_out) *err_out = "invalid PPM image";
      return false;
    }
    w_out = w;
    h_out = h;
    rgb_out.assign(data.begin() + static_cast<std::ptrdiff_t>(pos),
                   data.begin() + static_cast<std::ptrdiff_t>(pos + static_cast<std::size_t>(w) * h * 3));
    return true;
  }

  // PNG
  if (std::memcmp(data.data(), "\x89PNG\r\n\x1a\n", 8) == 0) {
#if !GLITTER_HAS_ZLIB
    if (err_out) *err_out = "FlashHead PNG decoding requires zlib";
    return false;
#else
    std::size_t pos = 8;
    int w = 0, h = 0, bd = 0, ct = 0;
    std::vector<std::uint8_t> idat;
    while (pos + 12 <= len) {
      const std::uint32_t clen = fh_read_be32(data.data() + pos);
      const char* ctype = reinterpret_cast<const char*>(data.data() + pos + 4);
      pos += 8;
      if (pos + clen + 4 > len) break;
      if (std::memcmp(ctype, "IHDR", 4) == 0 && clen >= 13) {
        w = static_cast<int>(fh_read_be32(data.data() + pos));
        h = static_cast<int>(fh_read_be32(data.data() + pos + 4));
        bd = data[pos + 8];
        ct = data[pos + 9];
      } else if (std::memcmp(ctype, "IDAT", 4) == 0) {
        idat.insert(idat.end(), data.data() + pos, data.data() + pos + clen);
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
        else if (flt == 4) v = static_cast<std::uint8_t>(v + fh_paeth(a, b, c));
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
  if (err_out) *err_out = "FlashHead supports PNG or P6 PPM image files";
  return false;
}

void fh_resize_center_crop_512(const std::uint8_t* src, int sw, int sh,
                               std::vector<std::uint8_t>& out512) {
  out512.resize(static_cast<std::size_t>(kVideoW) * kVideoH * 3);
  if (sw == kVideoW && sh == kVideoH) {
    std::memcpy(out512.data(), src, out512.size());
    return;
  }
  const int side = std::min(sw, sh);
  const float x0 = static_cast<float>(sw - side) * 0.5f;
  const float y0 = static_cast<float>(sh - side) * 0.5f;
  const float scale = static_cast<float>(side) / static_cast<float>(kVideoW);
  for (int dy = 0; dy < kVideoH; ++dy) {
    const float sy = std::clamp(y0 + (static_cast<float>(dy) + 0.5f) * scale - 0.5f, 0.0f,
                                static_cast<float>(sh - 1));
    const int iy0 = static_cast<int>(sy);
    const int iy1 = std::min(sh - 1, iy0 + 1);
    const float fy = sy - static_cast<float>(iy0);
    for (int dx = 0; dx < kVideoW; ++dx) {
      const float sx = std::clamp(x0 + (static_cast<float>(dx) + 0.5f) * scale - 0.5f, 0.0f,
                                  static_cast<float>(sw - 1));
      const int ix0 = static_cast<int>(sx);
      const int ix1 = std::min(sw - 1, ix0 + 1);
      const float fx = sx - static_cast<float>(ix0);
      const std::uint8_t* p00 = src + (static_cast<std::size_t>(iy0) * sw + ix0) * 3;
      const std::uint8_t* p10 = src + (static_cast<std::size_t>(iy0) * sw + ix1) * 3;
      const std::uint8_t* p01 = src + (static_cast<std::size_t>(iy1) * sw + ix0) * 3;
      const std::uint8_t* p11 = src + (static_cast<std::size_t>(iy1) * sw + ix1) * 3;
      std::uint8_t* dst = out512.data() + (static_cast<std::size_t>(dy) * kVideoW + dx) * 3;
      for (int c = 0; c < 3; ++c) {
        const float v0 = static_cast<float>(p00[c]) * (1.0f - fx) + static_cast<float>(p10[c]) * fx;
        const float v1 = static_cast<float>(p01[c]) * (1.0f - fx) + static_cast<float>(p11[c]) * fx;
        const float v = v0 * (1.0f - fy) + v1 * fy;
        dst[c] = static_cast<std::uint8_t>(std::clamp(static_cast<int>(std::lround(v)), 0, 255));
      }
    }
  }
}

std::vector<float> make_synth_speech_16k(std::size_t n) {
  std::vector<float> out(n);
  for (std::size_t i = 0; i < n; ++i) {
    const double t = static_cast<double>(i) / 16000.0;
    const double env = 0.5 + 0.5 * std::sin(2.0 * 3.14159265 * 3.5 * t);
    out[i] = static_cast<float>(0.25 * env *
                                (std::sin(2.0 * 3.14159265 * 220.0 * t) +
                                 0.5 * std::sin(2.0 * 3.14159265 * 440.0 * t)));
  }
  return out;
}

std::vector<float> pad_or_slice_2s(const float* pcm_16k, std::size_t n, std::size_t offset) {
  std::vector<float> win(kWav2VecSamples, 0.0f);
  if (pcm_16k && offset < n) {
    const std::size_t avail = std::min<std::size_t>(kWav2VecSamples, n - offset);
    std::memcpy(win.data(), pcm_16k + offset, avail * sizeof(float));
  }
  return win;
}

bool probe_flashhead(const SparklePack& pack, SparkleFootprint* out, std::string* err_out) {
  if (pack.weights_path.empty()) {
    if (err_out) *err_out = "FlashHead SparklePack missing weights (.glit)";
    return false;
  }
  GlitFile gf;
  if (!gf.open(pack.weights_path, err_out)) return false;
  // NVFP4 adds ~85 MiB pre-swizzled CUTLASS SFB scales in WeightArena.
  const bool is_nvfp4 = (gf.metadata_json().find("\"nvfp4\"") != std::string_view::npos);
  out->weight_bytes = gf.payload_bytes() + (is_nvfp4 ? (128ull * 1024ull * 1024ull) : 0ull);
  // DiT work_slab (~260 MiB) + Wav2Vec2/LTX-VAE dec/enc9 TRT plans (~1.2 GiB)
  out->private_state_bytes = 1536ull * 1024ull * 1024ull;
  out->scratch_bytes = 16ull * 1024ull * 1024ull;
  out->kv_bytes_min = 0;
  out->kv_bytes_ideal = 0;
  return true;
}

ModelSlot* create_flashhead(ModelId id, const char* name) {
  return new FlashHeadModelSlot(id, name ? name : "flashhead-1.3b");
}

void destroy_flashhead(ModelSlot* slot) { delete slot; }

const GlitterSparkleV1 kFlashHeadSparkleDesc{
    kSparkleAbiVersion,
    "flashhead",
    "flashhead_1.3b,flashhead_nvfp4,flashhead_bf16,wan_dit",
    "0.2.0",
    ModelKind::VideoDit,
    kSparkleCapCudaGraph | kSparkleCapTrt | kSparkleCapCutlass | kSparkleCapLiveSwitch,
    &probe_flashhead,
    &create_flashhead,
    &destroy_flashhead,
};

}  // namespace

bool FlashHeadModelSlot::load_pack(const SparklePack& pack, SparkleRuntime& rt,
                                   std::string* err_out) {
  if (!rt.cuda || !rt.weights) {
    if (err_out) *err_out = "FlashHead load_pack requires cuda and weights";
    return false;
  }
  cuda_ref_ = rt.cuda;
  bus_ref_ = rt.bus;
  gpu_yield_ = rt.gpu_yield;
  entity_ = pack.option("entity", "default");
  mood_ = pack.option("mood", "neutral");

  const std::string w2v = pack.asset("wav2vec_plan");
  const std::string vdec = pack.asset("vae_dec_plan");
  const std::string venc = pack.asset("vae_enc9_plan");
  if (!load(pack.weights_path, w2v, vdec, venc, *rt.weights, *rt.cuda, err_out)) return false;
  // The clip encoder sits beside the anchor encoder. It is optional: filmed clips stay raw without it.
  if (const auto venc33 = std::filesystem::path(venc).parent_path() / "ltx_vae_enc33_fp16.plan";
      std::filesystem::exists(venc33)) {
    std::string enc_err;
    if (!load_clip_encoder(venc33.string(), *rt.cuda, &enc_err)) {
      std::fprintf(stderr, "[glitter-flashhead] clip encoder not loaded: %s\n", enc_err.c_str());
    }
  }

  // Load any entity wander banks declared as `bank.<entity>` + `manifest.<entity>`
  owned_banks_.clear();
  for (const auto& [k, v] : pack.assets) {
    if (k.rfind("bank.", 0) == 0 && !v.empty()) {
      const std::string ent = k.substr(5);
      const std::string man = pack.asset("manifest." + ent);
      if (man.empty()) continue;
      WanderBank b;
      if (!b.load(v, man, err_out)) return false;
      owned_banks_.emplace(ent, std::move(b));
    }
  }
  // Also support single-entity `wander_bank` + `wander_manifest`
  const std::string single_bank = pack.asset("wander_bank");
  const std::string single_man = pack.asset("wander_manifest");
  if (!single_bank.empty() && !single_man.empty()) {
    WanderBank b;
    if (!b.load(single_bank, single_man, err_out)) return false;
    const std::string ent = b.entity().empty() ? entity_ : b.entity();
    if (ent == entity_) {
      rest_ = wait_ = {};
      rest_prefixes_.clear();
      rest_cursor_ = rest_runs_ = 0;
      homes_.clear();
      forget_idle_cache();
    }
    owned_banks_[ent] = std::move(b);
  }

  auto it = owned_banks_.find(entity_);
  if (it == owned_banks_.end() && !owned_banks_.empty()) {
    it = owned_banks_.begin();
    entity_ = it->first;
  }
  if (it != owned_banks_.end()) {
    attach_wander_bank(&it->second, mood_);
  }
  return true;
}

bool FlashHeadModelSlot::prepare_scene(const std::string& image, std::string* err_out) {
  if (!cuda_ref_ || !vae_enc9_trt_.valid()) return false;
  // What is made here is kept apart until it is whole: the scene can change meanwhile.
  Scene scene{image, {}, {}};
  {
    ScopedGpuIoSuspend away(gpu_yield_);
    std::vector<std::uint8_t> picture;
    int w = 0, h = 0;
    if (!fh_decode_png_or_ppm_file(image, picture, w, h, err_out)) return false;
    fh_resize_center_crop_512(picture.data(), w, h, scene.portrait);
  }
  if (!my_turn(*cuda_ref_, err_out) || !make_home(scene.portrait.data(), *cuda_ref_, scene.home, true)) return false;
  next_ = std::move(scene);
  return true;
}

bool FlashHeadModelSlot::scene_face(const std::string& image, std::string* err_out) {
  if (!live_scene_mode_ || scene_image_.empty() || !cuda_ref_ || !cuda_ref_->ready()) {
    if (err_out) *err_out = "no scene is on";
    return false;
  }
  const std::string scene = scene_image_;
  std::vector<std::uint8_t> picture, square;
  std::vector<std::uint16_t> face;
  {
    ScopedGpuIoSuspend away(gpu_yield_);
    int w = 0, h = 0;
    if (!fh_decode_png_or_ppm_file(image, picture, w, h, err_out)) return false;
    fh_resize_center_crop_512(picture.data(), w, h, square);
  }
  if (!my_turn(*cuda_ref_, err_out)) return false;
  if (!encode_still(square.data(), *cuda_ref_, face) || face.size() != kLatentElems) {
    if (err_out) *err_out = "that face could not be read";
    return false;
  }
  if (!live_scene_mode_ || scene != scene_image_) {
    if (err_out) *err_out = "that scene is over";
    return false;
  }
  if (std::ofstream kept(scene + ".face", std::ios::binary | std::ios::trunc); kept) {
    kept.write(reinterpret_cast<const char*>(face.data()), static_cast<std::streamsize>(face.size() * 2));
  }
  cur_ref_anchor_ = std::move(face);
  scene_face_ = true;
  return true;
}

void FlashHeadModelSlot::load_scene_face() {
  std::vector<std::uint16_t> face(kLatentElems);
  std::ifstream kept(scene_image_ + ".face", std::ios::binary);
  const auto size = static_cast<std::streamsize>(face.size() * 2);
  scene_face_ = kept.read(reinterpret_cast<char*>(face.data()), size) && kept.peek() == std::ifstream::traits_type::eof();
  if (scene_face_) cur_ref_anchor_ = std::move(face);
}

void FlashHeadModelSlot::unload(SparkleRuntime& /*rt*/) noexcept {
  pending_speech_audio_.clear();
  rendered_chunks_.clear();
  chunk_timings_.clear();
  pending_idle_chunks_ = 0;
  stage_ = Stage::Idle;
  rest_ = wait_ = {};
  rest_prefixes_.clear();
  homes_.clear();
  forget_idle_cache();
  bank_ = nullptr;
  owned_banks_.clear();
  cuda_ref_ = nullptr;
  bus_ref_ = nullptr;
  gpu_yield_ = nullptr;
}

bool FlashHeadModelSlot::command(std::string_view cmd, std::string_view json_args,
                                 std::string* json_out, std::vector<std::byte>* bin_out,
                                 std::string* err_out) {
  if (cmd == "status") {
    const double n_sp = std::max(1, count_sp_chunks_);
    const double sp_w2v = count_sp_chunks_ > 0 ? sum_sp_w2v_ / n_sp : 0.0;
    const double sp_proj = count_sp_chunks_ > 0 ? sum_sp_proj_ / n_sp : 0.0;
    const double sp_dit = count_sp_chunks_ > 0 ? sum_sp_dit_ / n_sp : 0.0;
    const double sp_vae = count_sp_chunks_ > 0 ? sum_sp_vae_ / n_sp : 0.0;
    const double sp_tot = count_sp_chunks_ > 0 ? sum_sp_tot_ / n_sp : 0.0;

    std::ostringstream ss;
    ss << "{\"entity\":\"" << json::escape(entity_) << "\",\"available_entities\":[";
    std::vector<std::string> ents;
    for (const auto& [k, _] : owned_banks_) ents.push_back(k);
    std::sort(ents.begin(), ents.end());
    for (std::size_t i = 0; i < ents.size(); ++i) {
      if (i > 0) ss << ",";
      ss << "\"" << json::escape(ents[i]) << "\"";
    }
    ss << "],\"mood\":\"" << json::escape(mood_) << "\",\"available_moods\":[";
    if (bank_) {
      const auto moods = bank_->available_moods();
      for (std::size_t i = 0; i < moods.size(); ++i) {
        if (i > 0) ss << ",";
        ss << "\"" << json::escape(moods[i]) << "\"";
      }
    }
    ss << "],\"wander_gestures\":[";
    std::vector<std::string> all_gests;
    if (bank_) {
      all_gests = bank_->gesture_clips();
    }
    std::vector<std::string> dyn_gests;
    for (const auto& [k, _] : dynamic_clips_) {
      dyn_gests.push_back(k);
      if (std::find(all_gests.begin(), all_gests.end(), k) == all_gests.end()) {
        all_gests.push_back(k);
      }
    }
    std::sort(dyn_gests.begin(), dyn_gests.end());
    for (std::size_t i = 0; i < all_gests.size(); ++i) {
      if (i > 0) ss << ",";
      ss << "\"" << json::escape(all_gests[i]) << "\"";
    }
    ss << "],\"dynamic_gestures\":[";
    for (std::size_t i = 0; i < dyn_gests.size(); ++i) {
      if (i > 0) ss << ",";
      ss << "\"" << json::escape(dyn_gests[i]) << "\"";
    }
    ss << "],\"motion_enc9\":" << (vae_enc9_trt_.valid() ? "true" : "false")
       << ",\"live_scene_mode\":" << (live_scene_mode_ ? "true" : "false")
       << ",\"active_scene\":\"" << json::escape(live_scene_mode_ ? live_scene_id_ : "studio")
       << "\",\"active_clip\":\"" << json::escape(active_clip_name_)
       << "\",\"pack_tier\":\"" << (bank_ ? bank_->pack_tier() : "minimal")
       << "\",\"is_nvfp4\":" << (cfg_.is_nvfp4 ? "true" : "false")
       << ",\"graph_captured\":" << (graph_captured_ ? "true" : "false")
       << ",\"has_pending_work\":" << (has_pending_work() ? "true" : "false")
       << ",\"rendered_count\":" << rendered_chunks_.size()
       << ",\"speech_chunks\":" << count_sp_chunks_
       << ",\"w2v_ms\":" << sp_w2v
       << ",\"proj_ms\":" << sp_proj
       << ",\"dit4_ms\":" << sp_dit
       << ",\"dit_step_ms\":" << (sp_dit / 4.0)
       << ",\"vae_ms\":" << sp_vae
       << ",\"chunk_ms\":" << sp_tot
       << ",\"fps\":" << (sp_tot > 0.0 ? 24000.0 / sp_tot : 0.0)
       << ",\"duty_pct\":" << ((sp_tot / kVideoChunkMs) * 100.0)
       << ",\"idle_ms\":" << last_idle_timings_.vae_decode_ms
       << ",\"weight_bytes\":" << weight_bytes_ << "}";
    if (json_out) *json_out = ss.str();
    return true;
  }

  if (cmd == "warmup") {
    if (!cuda_ref_ || !bank_ || !bank_->loaded()) {
      if (err_out) *err_out = "FlashHead warmup requires CUDA and a loaded WanderBank";
      return false;
    }
    const auto warm_aud = make_synth_speech_16k(kWav2VecSamples);
    std::vector<std::uint8_t> dummy_rgb;
    std::vector<std::uint16_t> dummy_m;
    const auto anc = bank_->pure_anchor(mood_);
    const auto* ic = bank_->pick_idle_clip(mood_, 0);
    const auto mp = ic ? ic->trailing_motion_2(2) : std::vector<std::uint16_t>(kMotionElems, 0);
    for (int w = 0; w < 2; ++w) {
      if (!render_speech_chunk(warm_aud.data(), anc, mp, nullptr, *cuda_ref_, dummy_rgb, dummy_m,
                               nullptr, err_out)) {
        return false;
      }
    }
    attach_wander_bank(bank_, mood_);
    if (json_out) {
      *json_out = std::string("{\"ok\":true,\"graph_captured\":") +
                  (graph_captured_ ? "true" : "false") + "}";
    }
    return true;
  }

  if (cmd == "register_entity") {
    std::string ent, bank_path, man_path, portrait_path;
    if (!json::get_string(json_args, "entity", ent) || ent.empty()) {
      if (err_out) *err_out = "FlashHead register_entity requires entity";
      return false;
    }
    (void)json::get_string(json_args, "bank_path", bank_path);
    (void)json::get_string(json_args, "manifest_path", man_path);
    (void)json::get_string(json_args, "portrait_path", portrait_path);
    if (portrait_path.empty()) (void)json::get_string(json_args, "portrait", portrait_path);
    if (bank_path.empty() || man_path.empty()) {
      if (!portrait_path.empty() && owned_banks_.find(ent) != owned_banks_.end()) {
        registered_portraits_[ent] = portrait_path;
        if (json_out) {
          *json_out = "{\"ok\":true,\"entity\":\"" + json::escape(ent) +
                      "\",\"portrait_registered\":true}";
        }
        return true;
      }
      if (err_out) {
        *err_out = "FlashHead register_entity requires entity, bank_path, and manifest_path";
      }
      return false;
    }
    WanderBank b;
    if (!b.load(bank_path, man_path, err_out)) return false;
    const std::string tier = b.pack_tier();
    const std::size_t n_clips = b.clip_metas().size();
    // An avatar on stage that only learned or dropped a gesture plays on: clips are looked up by name.
    const bool unnoticed = ent == entity_ && bank_ && bank_->loaded() && b.rests_like(*bank_) &&
                           (!active_idle_is_oneshot_ || b.clip(active_idle_clip_id_));
    if (ent == entity_ && !unnoticed) {
      rest_ = wait_ = {};
      rest_prefixes_.clear();
      rest_cursor_ = rest_runs_ = 0;
      homes_.clear();
      forget_idle_cache();
    }
    owned_banks_[ent] = std::move(b);
    if (!portrait_path.empty()) {
      registered_portraits_[ent] = portrait_path;
    }
    if (ent == entity_ && !unnoticed) {
      attach_wander_bank(&owned_banks_[ent], mood_);
    }
    // What a call has learned is in the bank now. The frames it was filmed as, some 75 MB, can go.
    if (ent == entity_) {
      std::erase_if(dynamic_clips_, [&](const auto& held) {
        return held.second.disk_path.empty() && held.first != active_idle_clip_id_ && bank_->clip(held.first);
      });
    }
    if (json_out) {
      *json_out = "{\"ok\":true,\"entity\":\"" + json::escape(ent) + "\",\"pack_tier\":\"" +
                  json::escape(tier) + "\",\"clips\":" + std::to_string(n_clips) +
                  ",\"portrait_registered\":" +
                  (!portrait_path.empty() ? "true" : "false") + "}";
    }
    return true;
  }

  if (cmd == "switch_entity") {
    std::string ent;
    std::string new_mood = mood_;
    (void)json::get_string(json_args, "entity", ent);
    (void)json::get_string(json_args, "mood", new_mood);
    auto it = owned_banks_.find(ent);
    if (it == owned_banks_.end()) {
      if (err_out) *err_out = "FlashHead has no wander bank for entity: " + ent;
      return false;
    }
    if (ent != entity_) {
      // A filmed clip shows one avatar's face: drop the outgoing avatar's and load the incoming one's.
      dynamic_clips_.clear();
      (void)load_dynamic_pack(dynamic_pack_dir_, ent);
    }
    entity_ = ent;
    mood_ = new_mood.empty() ? "neutral" : new_mood;
    pending_speech_audio_.clear();
    pending_speech_valid_frames_.clear();
    rendered_chunks_.clear();
    chunk_timings_.clear();
    pending_idle_chunks_ = 0;
    pending_settle_chunks_ = 0;
    pending_gestures_.clear();
    stage_ = Stage::Idle;
    attach_wander_bank(&it->second, mood_);
#if GLITTER_HAS_CUDA
    // Reuse the live-scene settle model at registration. No per-turn DiT
    // work, and no rewriting or sharing an entity's installed bank.
    const char* opt = std::getenv("GLITTER_QUIET_REST_CHUNKS");
    const int count = opt ? std::clamp(std::atoi(opt), 0, 24) : 0;
    if (count >= 4 && rest_.rgb.empty() && cuda_ref_ && bank_ && bank_->loaded() &&
        bank_->base_idle_anchor_for_mood(mood_) == "neutral") {
      std::vector<float> silence(kWav2VecSamples, 0.f);
      // A mood's expressive portrait may have a different head pose from
      // the bookend. Use the same base as the settle and authored clips.
      const auto base = bank_->base_idle_anchor_for_mood(mood_);
      const auto anchor = bank_->pure_anchor(base);
      float lab[6]{};
      const bool match_lab = bank_->color_lab(base, lab);
      auto motion = cur_motion_prefix_;
      if (const auto* home = bank_->color_rgb(base)) {
        const auto saved = cur_motion_prefix_;
        constexpr std::size_t bytes = kVideoW * kVideoH * 3;
        std::vector<std::uint8_t> frames(9 * bytes);
        for (int i = 0; i < 9; ++i) std::memcpy(frames.data() + i * bytes, home, bytes);
        if (sync_motion_prefix_from_rgb9(frames.data(), *cuda_ref_, nullptr))
          motion = cur_motion_prefix_;
        cur_motion_prefix_ = saved;
      }
      const auto saved_rng = rng_;
      std::string why;
      for (int n = 0; n < count; ++n) {
        std::vector<std::uint8_t> rgb;
        std::vector<std::uint16_t> next;
        if (!render_speech_chunk(silence.data(), anchor, motion,
                                  match_lab ? lab : nullptr, *cuda_ref_,
                                  rgb, next, nullptr, &why) || rgb.size() != kRgbChunkBytes ||
            next.size() != kMotionElems) {
          rest_ = {};
          rest_prefixes_.clear();
          std::fprintf(stderr, "[flashhead] quiet rest unavailable: %s\n", why.c_str());
          break;
        }
        rest_.rgb.insert(rest_.rgb.end(), rgb.begin(), rgb.end());
        motion = std::move(next);
        rest_prefixes_.push_back(motion);
      }
      rng_ = saved_rng;
      rest_.id = "quiet_rest";
      rest_.num_frames = static_cast<int>(rest_prefixes_.size()) * kChunkFrames;
      std::fprintf(stderr, "[flashhead] quiet rest: %d frames\n", rest_.num_frames);
    }
#endif
    if (json_out) {
      *json_out = "{\"ok\":true,\"entity\":\"" + json::escape(entity_) + "\",\"mood\":\"" +
                  json::escape(mood_) + "\"}";
    }
    return true;
  }

  if (cmd == "cache_idle_block") {
#if GLITTER_HAS_CUDA
    // One block per call, between the blocks of a resting avatar, so that putting an avatar on
    // stage waits for none of it. The clips it rests on go first. One of their blocks takes the GPU for
    // up to 180 ms, which would hold up what a caller says meanwhile. Gestures get the room that is left.
    auto& at = idle_cache_at_;
    while (idle_cache_limit_ && cuda_ref_ && bank_ && bank_->loaded() && at.pass < 2) {
      // The last block's end is still in the encoder's input. Without it she would jump back.
      if (!flush_deferred_enc9(*cuda_ref_, nullptr)) break;
      const bool action = at.pass == 1;
      const auto& metas = bank_->clip_metas();
      const auto bookends = bank_->chunked_bookends();
      if (at.clip >= metas.size() || static_cast<int>(idle_decode_cache_.size()) >= idle_cache_limit_) {
        at = {at.pass + 1};
        continue;
      }
      const auto& meta = metas[at.clip];
      const auto* clip = meta.one_shot == action ? bank_->clip(meta.id) : nullptr;
      if (!clip || at.block >= clip->chunk_count(bookends)) {
        if (clip && at.activity.blocks && at.activity.blocks == at.block) idle_activity_[meta.id] = at.activity;
        at = {at.pass, at.clip + 1};
        continue;
      }
      IdleDecode entry;
      entry.latents = clip->chunk_5(at.block++, bookends);
      if (decode_wander_chunk_rgb(entry.latents, *cuda_ref_, entry.rgb, nullptr, nullptr) &&
          entry.rgb.size() == kRgbChunkBytes) {
        auto saved_motion = cur_motion_prefix_;
        if (sync_motion_prefix_from_rgb9(entry.rgb.data() + (kChunkFrames - 9) * kVideoW * kVideoH * 3,
                                         *cuda_ref_, nullptr)) entry.prefix = cur_motion_prefix_;
        cur_motion_prefix_ = std::move(saved_motion);
        if (meta.is_base_idle && !action && meta.playback_style.empty())
          at.activity.observe(entry.rgb.data(), kVideoW, kVideoH, kChunkFrames);
        idle_decode_cache_.push_back(std::move(entry));
      }
      break;
    }
#endif
    if (json_out) *json_out = "{\"ok\":true,\"cached\":" + std::to_string(idle_decode_cache_.size()) + "}";
    return true;
  }

  if (cmd == "direct") {
    std::string new_mood;
    std::string gesture, drop;
    bool from_speak = false, asked = false;
    (void)json::get_bool(json_args, "asked", asked);
    if (json::get_string(json_args, "drop", drop)) drop_gesture(drop);
    (void)json::get_string(json_args, "gesture", gesture);
    (void)json::get_bool(json_args, "from_speak", from_speak);
    (void)json::get_number(json_args, "energy", energy_);
    if (json::get_string(json_args, "mood", new_mood) && !new_mood.empty()) {
      const std::string prev_mood = mood_;
      const std::string canon =
          (bank_ && bank_->loaded()) ? bank_->canonicalize_mood(new_mood) : new_mood;
      const std::string resolved = canon.empty() ? new_mood : canon;
      // Pure one-shot action gestures (wave, nod, head-shake, look-up/down/left/right,
      // shrug, wink, eye-roll, thumbs-up) enqueue as action clips WITHOUT overwriting
      // the facial-expression mood anchor fed to FlashHead! (`laugh` is both mood & clip.)
      if (bank_ && bank_->loaded() && bank_->is_oneshot_mood(resolved) && resolved != "laugh") {
        if (gesture.empty()) gesture = resolved;
      } else {
        mood_ = resolved;
        if (!live_scene_mode_ && bank_ && bank_->loaded()) {
          cur_ref_anchor_ = bank_->speaking_face(mood_);
          has_color_lab_ = bank_->color_lab(mood_, cur_color_lab_);
        }
        const std::string active_mood =
            (!live_scene_mode_ && bank_ && !active_idle_clip_id_.empty())
                ? bank_->clip_mood(active_idle_clip_id_)
                : "";
        if (mood_ != prev_mood) {
          speech_mood_changed_ = !live_scene_mode_;
          mood_preempt_requested_ = !live_scene_mode_;
          // Evict stale unplayed non-oneshot mood clips so a new mood or explicit gesture
          // is never blocked behind an outdated reaction.
          if (!live_scene_mode_ && bank_ && bank_->loaded()) drop_pending_moods();
        } else if (!active_mood.empty() && active_mood != mood_) {
          const auto allowed = bank_->allowed_idle_moods(mood_);
          if (std::find(allowed.begin(), allowed.end(), active_mood) == allowed.end())
            mood_preempt_requested_ = true;
        }
        // Sustained expressions belong to the idle scheduler, including on arrival.
        if (!live_scene_mode_ && !from_speak && gesture.empty() && bank_ && bank_->loaded() &&
            bank_->is_oneshot_mood(mood_)) {
          enqueue_gesture(mood_);
          gesture = mood_;
        }
      }
    }
    if (!gesture.empty()) {
      if (!live_scene_mode_ && bank_ && bank_->loaded() && bank_->is_oneshot_mood(gesture)) {
        drop_pending_moods();
      }
      enqueue_gesture(gesture, asked);
    }
    if (json_out) {
      *json_out = "{\"ok\":true,\"mood\":\"" + json::escape(mood_) + "\",\"gesture\":\"" +
                  json::escape(gesture) + "\"}";
    }
    return true;
  }

  if (cmd == "barge_in") {
    bool attentive = false;
    bool standby = false;
    (void)json::get_bool(json_args, "attentive", attentive);
    (void)json::get_bool(json_args, "standby", standby);
    // The caller either resumes the idle clip or goes home from the last frame shown.
    const bool returns = !standby && can_return_home();
    if (json_out) *json_out = returns ? "{\"ok\":true,\"returns\":true}" : "{\"ok\":true}";
    pending_speech_audio_.clear();
    pending_speech_valid_frames_.clear();
    if (standby) pending_gestures_.clear();
    else drop_unasked_gestures();
    pending_settle_chunks_ = 0;
    pending_idle_chunks_ = 0;
    rendered_chunks_.clear();
    chunk_timings_.clear();
    buffered_video_frames_ = 0;
    cur_chunk_is_settle_ = false;
    speech_active_ = false;
    speech_mood_changed_ = false;
    mood_preempt_requested_ = false;  // a dropped line's mood waits for the end of the clip
    at_live_home_ = false;
    stage_ = Stage::Idle;
    dit_step_idx_ = 0;
    if (!returns) {
      active_idle_clip_id_.clear();
      active_idle_is_oneshot_ = false;
      idle_chunk_idx_ = 0;
    }
    handoff_blend_frame_.clear();
    handoff_blend_frames_ = 4;
    speech_blend_frame_.clear();
    cur_chunk_blend_from_prev_ = false;
#if GLITTER_HAS_CUDA
    deferred_enc9_pending_ = false;
#endif
    if (attentive && !standby && !returns && !live_scene_mode_ && bank_ && bank_->loaded()) {
      // No home to return to: cue a natural, closed-mouth, eyes-on-camera listening clip
      // from Frame 0 (preferring `idle-curious`, falling back to calm base presence).
      static constexpr const char* kListenCandidates[] = {
          "idle-curious", "curious", "idle-warm", "warm_presence_a", "idle-breath",
      };
      for (const char* cid : kListenCandidates) {
        if (bank_->clip(cid) != nullptr) {
          active_idle_clip_id_ = cid;
          active_idle_is_oneshot_ = false;
          idle_chunk_idx_ = 0;
          break;
        }
      }
      cur_ref_anchor_ = bank_->speaking_face(mood_);
      has_color_lab_ = bank_->color_lab(mood_, cur_color_lab_);
      current_surface_anchor_ =
          !active_idle_clip_id_.empty() ? bank_->clip_anchor_mood(active_idle_clip_id_) : "neutral";
    }
    return true;
  }

  if (cmd == "once_more") {  // the block that was just made: it goes the same way as the first time
    last_portrait_ = portrait_before_;
    return true;
  }

  if (cmd == "cancel_idle") {
    // Something to say comes before a quiet block that is not painted yet. The caller sends the motion
    // prefix again: what was shown last has not changed.
    const bool cancelled = rendered_chunks_.empty();
    if (cancelled) {
      if (stage_ != Stage::Idle) last_portrait_ = std::move(portrait_before_);
      stage_ = Stage::Idle;
      dit_step_idx_ = 0;
      pending_speech_audio_.clear();
      pending_speech_valid_frames_.clear();
      pending_settle_chunks_ = 0;
      pending_idle_chunks_ = 0;
      cur_chunk_is_settle_ = false;
    }
    if (json_out) *json_out = cancelled ? "{\"ok\":true,\"cancelled\":true}" : "{\"ok\":true,\"cancelled\":false}";
    return true;
  }

  if (cmd == "request_settle") {
    bool quiet = false;  // close the mouth in place, before a later block goes home
    (void)json::get_bool(json_args, "quiet", quiet);
    if (quiet) queue_speech_chunk(std::vector<float>(kWav2VecSamples, 0.0f), kChunkFrames);
    else request_settle_chunk();
    if (json_out) *json_out = "{\"ok\":true}";
    return true;
  }

  if (cmd == "request_idle") {
    request_idle_chunk();
    if (json_out) *json_out = "{\"ok\":true}";
    return true;
  }

  if (cmd == "sync_motion_prefix") {
    std::string topic = "video/tail9_rgb";
    (void)json::get_string(json_args, "topic", topic);
    constexpr std::size_t kNeedBytes = static_cast<std::size_t>(9) * kVideoW * kVideoH * 3;
    bool synced = false;
    if (cuda_ref_ && bus_ref_) {
      if (const BusTensor* bt = bus_ref_->latest(topic);
          bt && bt->ptr && bt->byte_size >= kNeedBytes) {
        synced = sync_motion_prefix_from_rgb9(static_cast<const std::uint8_t*>(bt->ptr), *cuda_ref_,
                                              err_out);
        if (synced) {
          // The decoder may have rendered a full block while only the
          // first slice was sent. Never seed speech from that future pose.
          const auto* end = static_cast<const std::uint8_t*>(bt->ptr) + kNeedBytes;
          chain_frame_.assign(end - kNeedBytes / 9, end);
          if (!live_scene_mode_ && !speech_active_ && !homes_.empty()) last_idle_frame_ = chain_frame_;
        }
      }
    }
    if (json_out) *json_out = synced ? "{\"ok\":true,\"synced\":true}" : "{\"ok\":true,\"synced\":false}";
    return true;
  }

  if (cmd == "set_live_anchor_rgb") {
    if (!cuda_ref_ || !cuda_ref_->ready()) {
      if (err_out) *err_out = "FlashHead set_live_anchor_rgb requires CUDA";
      return false;
    }
    std::string topic, img_path, scene_id, ent_opt;
    bool use_tail9_motion = true;
    (void)json::get_string(json_args, "topic", topic);
    (void)json::get_string(json_args, "image_path", img_path);
    if (img_path.empty()) (void)json::get_string(json_args, "ref", img_path);
    (void)json::get_string(json_args, "scene", scene_id);
    (void)json::get_string(json_args, "entity", ent_opt);
    (void)json::get_bool(json_args, "use_tail9_motion", use_tail9_motion);

    constexpr std::size_t kFb = static_cast<std::size_t>(kVideoW) * kVideoH * 3;
    std::vector<std::uint8_t> anchor512;
    const std::uint8_t* tail9_ptr = nullptr;
    if (!img_path.empty()) {
      std::vector<std::uint8_t> raw_rgb;
      int rw = 0, rh = 0;
      if (!fh_decode_png_or_ppm_file(img_path, raw_rgb, rw, rh, err_out)) return false;
      fh_resize_center_crop_512(raw_rgb.data(), rw, rh, anchor512);
      use_tail9_motion = false;
    } else {
      if (topic.empty()) topic = "video/tail9_rgb";
      const BusTensor* bt = bus_ref_ ? bus_ref_->latest(topic) : nullptr;
      if (!bt || !bt->ptr || bt->byte_size < kFb) {
        if (err_out) *err_out = "FlashHead set_live_anchor_rgb missing bus tensor: " + topic;
        return false;
      }
      const std::size_t nf = bt->byte_size / kFb;
      const auto* base = static_cast<const std::uint8_t*>(bt->ptr);
      anchor512.assign(base + (nf - 1) * kFb, base + nf * kFb);
      if (use_tail9_motion && nf >= 9) {
        tail9_ptr = base + (nf - 9) * kFb;
      }
    }
    if (!ent_opt.empty()) entity_ = ent_opt;
    const auto t0 = std::chrono::steady_clock::now();
    next_ = {};
    scene_image_.clear();
    if (!set_live_anchor_rgb(anchor512.data(), tail9_ptr, scene_id, *cuda_ref_, err_out)) {
      return false;
    }
    const double ms =
        std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
    if (json_out) {
      std::ostringstream ss;
      ss << "{\"ok\":true,\"live_scene_mode\":true,\"scene\":\"" << json::escape(live_scene_id_)
         << "\",\"entity\":\"" << json::escape(entity_) << "\",\"used_tail9_motion\":"
         << (tail9_ptr != nullptr ? "true" : "false") << ",\"handoff_ms\":" << ms << "}";
      *json_out = ss.str();
    }
    return true;
  }

  if (cmd == "encode_clip") {
    // Filmed frames in, the clip latents an avatar bank stores out. The live stage is untouched.
    if (!cuda_ref_ || !cuda_ref_->ready()) {
      if (err_out) *err_out = "FlashHead encode_clip requires CUDA";
      return false;
    }
    if (!can_encode_clips()) {
      if (err_out) *err_out = "this engine has no clip encoder (ltx_vae_enc33_fp16.plan)";
      return false;
    }
    std::string topic, id;
    bool probe = false, forget_raw = false;
    (void)json::get_bool(json_args, "probe", probe);
    if (probe) {
      if (json_out) *json_out = "{\"ok\":true}";
      return true;
    }
    (void)json::get_string(json_args, "topic", topic);
    (void)json::get_string(json_args, "id", id);
    (void)json::get_bool(json_args, "forget_raw", forget_raw);
    constexpr std::size_t kFb = static_cast<std::size_t>(kVideoW) * kVideoH * 3;
    const BusTensor* bt = bus_ref_ ? bus_ref_->latest(topic) : nullptr;
    if (!bt || !bt->ptr || bt->byte_size < kFb || bt->byte_size % kFb != 0) {
      if (err_out) *err_out = "FlashHead encode_clip needs 512x512 RGB frames on bus tensor: " + topic;
      return false;
    }
    std::vector<std::uint16_t> latents;
    if (!encode_clip_rgb(static_cast<const std::uint8_t*>(bt->ptr),
                         static_cast<int>(bt->byte_size / kFb), *cuda_ref_, latents, err_out)) {
      return false;
    }
    if (forget_raw) forget_dynamic_clip(id);  // an earlier raw filming would play in its place
    if (bin_out) {
      bin_out->resize(latents.size() * sizeof(std::uint16_t));
      std::memcpy(bin_out->data(), latents.data(), bin_out->size());
    }
    if (json_out) {
      std::ostringstream ss;
      ss << "{\"ok\":true,\"latent_shape\":[" << kLtxLatentC << ","
         << (latents.size() / (static_cast<std::size_t>(kLtxLatentC) * kLtxLatentH * kLtxLatentW))
         << "," << kLtxLatentH << "," << kLtxLatentW << "],\"latent_dtype\":\"BF16\"}";
      *json_out = ss.str();
    }
    return true;
  }

  if (cmd == "encode_anchor") {
    // A portrait in, the studio anchor latent an avatar bank stores out. The live stage is untouched.
    if (!cuda_ref_ || !cuda_ref_->ready()) {
      if (err_out) *err_out = "FlashHead encode_anchor requires CUDA";
      return false;
    }
    std::string topic;
    (void)json::get_string(json_args, "topic", topic);
    constexpr std::size_t kFb = static_cast<std::size_t>(kVideoW) * kVideoH * 3;
    const BusTensor* bt = bus_ref_ ? bus_ref_->latest(topic) : nullptr;
    if (!bt || !bt->ptr || bt->byte_size != kFb) {
      if (err_out) *err_out = "FlashHead encode_anchor needs a 512x512 RGB bus tensor: " + topic;
      return false;
    }
    std::vector<std::uint16_t> anchor;
    const auto t0 = std::chrono::steady_clock::now();
    if (!encode_anchor_rgb(static_cast<const std::uint8_t*>(bt->ptr), *cuda_ref_, anchor, err_out)) {
      return false;
    }
    const double ms =
        std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
    if (bin_out) {
      bin_out->resize(anchor.size() * sizeof(std::uint16_t));
      std::memcpy(bin_out->data(), anchor.data(), bin_out->size());
    }
    if (json_out) {
      std::ostringstream ss;
      ss << "{\"ok\":true,\"shape\":[" << kLtxLatentC << "," << kLatentF << "," << kLtxLatentH << ","
         << kLtxLatentW << "],"
         << "\"dtype\":\"BF16\",\"encode_ms\":" << ms << "}";
      *json_out = ss.str();
    }
    return true;
  }

  if (cmd == "restore_bank_anchor") {
    std::string mood_opt;
    (void)json::get_string(json_args, "mood", mood_opt);
    restore_bank_anchor(mood_opt);
    if (json_out) {
      *json_out = "{\"ok\":true,\"live_scene_mode\":false,\"mood\":\"" + json::escape(mood_) + "\"}";
    }
    return true;
  }

  // Before she enters it, with its picture.
  if (cmd == "prepare_scene") {
    std::string image;
    (void)json::get_string(json_args, "image_path", image);
    return prepare_scene(image, err_out);
  }

  // With frames, a film she rests on in this scene from now on. Without, those kept of it, and how many there are.
  if (cmd == "rests") {
    constexpr std::size_t kFb = static_cast<std::size_t>(kVideoW) * kVideoH * 3;
    std::string topic;
    if (!live_scene_mode_ || !cuda_ref_ || !can_encode_clips()) {
      if (err_out) *err_out = live_scene_mode_ ? "this engine has no clip encoder (ltx_vae_enc33_fp16.plan)" : "no scene is on";
      return false;
    }
    if (json::get_string(json_args, "topic", topic)) {
      const BusTensor* bt = bus_ref_ ? bus_ref_->latest(topic) : nullptr;
      std::vector<std::uint16_t> film;
      if (!bt || !bt->ptr || bt->byte_size < kRgbChunkBytes) {
        if (err_out) *err_out = "no film on bus tensor: " + topic;
        return false;
      }
      const std::string scene = live_scene_id_, image = scene_image_;
      const auto* rgb = static_cast<const std::uint8_t*>(bt->ptr);
      const int frames = static_cast<int>(bt->byte_size / kFb);
      if (jumps_in(rgb, frames)) {
        if (err_out) *err_out = "she jumps in that film";
        return false;
      }
      if (!encode_clip_rgb(rgb, frames, *cuda_ref_, film, err_out, [&](int n, int of, const auto& latents) {
            return rest_on(scene, n, of, latents, err_out);
          })) {
        end_rest();
        return false;
      }
      const std::uint32_t blocks = static_cast<std::uint32_t>(film.size() / kLatentElems);
      if (std::ofstream kept(image + ".rests", std::ios::binary | std::ios::app); !image.empty() && kept) {
        kept.write(reinterpret_cast<const char*>(&blocks), sizeof(blocks));
        kept.write(reinterpret_cast<const char*>(film.data()), static_cast<std::streamsize>(film.size() * 2));
      }
    } else if (!load_rests(err_out)) {
      return false;
    }
    if (json_out) *json_out = "{\"ok\":true,\"rests\":" + std::to_string(rests_) + "}";
    return true;
  }

  // The picture she speaks from in this scene, kept with it. Without one, whether she has it.
  if (cmd == "scene_face") {
    std::string image;
    if (json::get_string(json_args, "image_path", image) && !scene_face(image, err_out)) return false;
    if (json_out) *json_out = std::string("{\"ok\":true,\"face\":") + (scene_face_ ? "true" : "false") + "}";
    return true;
  }

  if (cmd == "set_scene") {
    std::string scene_id, img_path, ent_opt;
    (void)json::get_string(json_args, "scene", scene_id);
    if (scene_id.empty()) (void)json::get_string(json_args, "scene_id", scene_id);
    (void)json::get_string(json_args, "image_path", img_path);
    if (img_path.empty()) (void)json::get_string(json_args, "ref", img_path);
    (void)json::get_string(json_args, "entity", ent_opt);
    if (!ent_opt.empty()) entity_ = ent_opt;

    const bool reset_to_studio =
        img_path.empty() &&
        (scene_id.empty() || scene_id == "studio" || scene_id == "default" || scene_id == "reset");
    if (reset_to_studio) {
      restore_bank_anchor("");
      if (json_out) {
        *json_out = "{\"ok\":true,\"live_scene_mode\":false,\"scene\":\"studio\",\"mood\":\"" +
                    json::escape(mood_) + "\"}";
      }
      return true;
    }
    if (!cuda_ref_ || !cuda_ref_->ready()) {
      if (err_out) *err_out = "FlashHead set_scene requires CUDA";
      return false;
    }
    if (img_path.empty()) {
      if (err_out) *err_out = "FlashHead set_scene requires image_path (or scene='studio' to reset)";
      return false;
    }
    if (next_.image != img_path) {
      next_ = {};
      std::vector<std::uint8_t> raw_rgb;
      int rw = 0, rh = 0;
      if (!fh_decode_png_or_ppm_file(img_path, raw_rgb, rw, rh, err_out)) return false;
      fh_resize_center_crop_512(raw_rgb.data(), rw, rh, next_.portrait);
    }
    const auto t0 = std::chrono::steady_clock::now();
    const auto portrait = std::move(next_.portrait);
    scene_image_ = img_path;
    if (!set_live_anchor_rgb(portrait.data(), nullptr, scene_id.empty() ? "custom" : scene_id,
                             *cuda_ref_, err_out)) {
      return false;
    }
    load_scene_face();
    const double ms =
        std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
    if (json_out) {
      std::ostringstream ss;
      ss << "{\"ok\":true,\"live_scene_mode\":true,\"scene\":\"" << json::escape(live_scene_id_)
         << "\",\"entity\":\"" << json::escape(entity_) << "\",\"handoff_ms\":" << ms << "}";
      *json_out = ss.str();
    }
    return true;
  }

  if (cmd == "entity_ref") {
    std::string ent = entity_;
    (void)json::get_string(json_args, "entity", ent);
    if (ent.empty()) ent = entity_;
    std::string ref_path;
    namespace fs = std::filesystem;
    if (auto pit = registered_portraits_.find(ent); pit != registered_portraits_.end() && !pit->second.empty()) {
      std::error_code ec;
      const fs::path reg_p(pit->second);
      if (fs::is_regular_file(reg_p, ec) && fs::file_size(reg_p, ec) > 0) {
        ref_path = reg_p.string();
      }
    }
    std::vector<fs::path> roots;
    if (ref_path.empty()) {
      if (!dynamic_pack_dir_.empty()) {
        roots.push_back(fs::path(dynamic_pack_dir_).parent_path());
      }
      roots.emplace_back("/assets");
    }
    for (const auto& root : roots) {
      const std::vector<fs::path> cands = {
          root / (ent + "_expr") / "home.png",
          root / (ent + "-avatar") / "identity" / "home.png",
          root / "portraits" / (ent + "_home_1080.png"),
          root / "portraits" / (ent + "_home.png"),
          root / "portraits" / (ent + ".png"),
      };
      for (const auto& c : cands) {
        std::error_code ec;
        if (fs::is_regular_file(c, ec) && fs::file_size(c, ec) > 0) {
          ref_path = c.string();
          break;
        }
      }
      if (!ref_path.empty()) break;
      std::error_code ec;
      const fs::path pdir = root / "portraits";
      if (fs::is_directory(pdir, ec)) {
        const std::string prefix = ent + "_base_";
        for (const auto& entry : fs::directory_iterator(pdir, ec)) {
          const std::string fn = entry.path().filename().string();
          if (fn.rfind(prefix, 0) == 0 && entry.path().extension() == ".png") {
            ref_path = entry.path().string();
            break;
          }
        }
      }
      if (!ref_path.empty()) break;
    }
    if (ref_path.empty()) {
      const WanderBank* ent_bank = bank_;
      if (auto bit = owned_banks_.find(ent); bit != owned_banks_.end() && bit->second.loaded()) {
        ent_bank = &bit->second;
      }
      const std::uint8_t* ref_rgb = ent_bank ? ent_bank->color_rgb("neutral") : nullptr;
      if (!ref_rgb && !live_anchor_rgb_.empty()) ref_rgb = live_anchor_rgb_.data();
      if (ref_rgb) {
        const std::string tmp_p = "/tmp/glitter_fh_ref_" + ent + ".png";
        if (write_rgb_strip_png(tmp_p, {ref_rgb})) {
          ref_path = tmp_p;
        }
      }
    }
    if (ref_path.empty()) {
      if (err_out) *err_out = "FlashHead entity_ref could not locate portrait for entity: " + ent;
      return false;
    }
    if (json_out) {
      *json_out = "{\"ok\":true,\"entity\":\"" + json::escape(ent) + "\",\"ref_path\":\"" +
                  json::escape(ref_path) + "\"}";
    }
    return true;
  }

  if (cmd == "get_live_anchor_rgb") {
    constexpr std::size_t kFb = static_cast<std::size_t>(kVideoW) * kVideoH * 3;
    const std::uint8_t* src_rgb = nullptr;
    std::string scene_lbl = "studio", png_path;
    bool home = false;  // the avatar's own portrait, whatever scene it is in
    (void)json::get_bool(json_args, "home", home);
    (void)json::get_string(json_args, "png_path", png_path);
    if (!home && live_scene_mode_ && live_anchor_rgb_.size() == kFb) {
      src_rgb = live_anchor_rgb_.data();
      scene_lbl = live_scene_id_;
    } else if (bank_ && bank_->loaded()) {
      src_rgb = bank_->color_rgb("neutral");
    } else if (!home && live_anchor_rgb_.size() == kFb) {
      src_rgb = live_anchor_rgb_.data();
      scene_lbl = live_scene_id_;
    }
    if (!src_rgb) {
      if (err_out) *err_out = "FlashHead has no live or studio anchor RGB";
      return false;
    }
    if (!png_path.empty() && !write_rgb_strip_png(png_path, {src_rgb}, err_out)) return false;
    if (bin_out) {
      bin_out->resize(kFb);
      std::memcpy(bin_out->data(), src_rgb, kFb);
    }
    if (json_out) {
      *json_out = "{\"ok\":true,\"bytes\":" + std::to_string(kFb) +
                  ",\"scene\":\"" + json::escape(scene_lbl) + "\"}";
    }
    return true;
  }

  if (cmd == "render_settle_from_rgb9") {
    if (!cuda_ref_ || !cuda_ref_->ready() || !bus_ref_) {
      if (err_out) *err_out = "FlashHead render_settle_from_rgb9 requires CUDA and bus";
      return false;
    }
    std::string tail_topic = "video/forge_tail9";
    std::string anchor_topic;
    std::string anchor_path;
    (void)json::get_string(json_args, "tail9_topic", tail_topic);
    (void)json::get_string(json_args, "anchor_topic", anchor_topic);
    (void)json::get_string(json_args, "image_path", anchor_path);
    constexpr std::size_t kFb = static_cast<std::size_t>(kVideoW) * kVideoH * 3;
    const BusTensor* bt = bus_ref_->latest(tail_topic);
    if (!bt || !bt->ptr || bt->byte_size < 9 * kFb) {
      if (err_out) *err_out = "render_settle_from_rgb9 missing 9f RGB on bus: " + tail_topic;
      return false;
    }
    std::vector<std::uint8_t> anchor512;
    const std::uint8_t* anchor_ptr = nullptr;
    if (!anchor_path.empty()) {
      std::vector<std::uint8_t> raw;
      int rw = 0, rh = 0;
      if (!fh_decode_png_or_ppm_file(anchor_path, raw, rw, rh, err_out)) return false;
      fh_resize_center_crop_512(raw.data(), rw, rh, anchor512);
      anchor_ptr = anchor512.data();
    } else if (!anchor_topic.empty()) {
      if (const BusTensor* abt = bus_ref_->latest(anchor_topic);
          abt && abt->ptr && abt->byte_size >= kFb) {
        anchor_ptr = static_cast<const std::uint8_t*>(abt->ptr);
      }
    }
    std::vector<std::uint8_t> rgb24;
    double ms = 0.0;
    if (!render_settle_from_rgb9(static_cast<const std::uint8_t*>(bt->ptr), anchor_ptr, *cuda_ref_,
                                 rgb24, &ms, err_out)) {
      return false;
    }
    if (bin_out) {
      bin_out->resize(rgb24.size());
      std::memcpy(bin_out->data(), rgb24.data(), rgb24.size());
    }
    if (json_out) {
      *json_out = "{\"ok\":true,\"frames\":24,\"settle_ms\":" + std::to_string(ms) + "}";
    }
    return true;
  }

  if (cmd == "render_offscreen_speech_chunk") {
    if (stage_ != Stage::Idle || !pending_speech_audio_.empty()) {
      if (err_out) *err_out = "FlashHead busy with active live speech";
      return false;
    }
    if (!cuda_ref_ || !cuda_ref_->ready() || !bus_ref_) {
      if (err_out) *err_out = "FlashHead render_offscreen_speech_chunk requires CUDA and bus";
      return false;
    }
    std::string audio_topic = "video/offscreen_pcm_16k";
    std::string tail_topic, anchor_path, anchor_topic, motion_topic, next_motion_topic;
    (void)json::get_string(json_args, "topic", audio_topic);
    (void)json::get_string(json_args, "audio_topic", audio_topic);
    (void)json::get_string(json_args, "tail9_topic", tail_topic);
    (void)json::get_string(json_args, "image_path", anchor_path);
    (void)json::get_string(json_args, "anchor_topic", anchor_topic);
    (void)json::get_string(json_args, "motion_topic", motion_topic);
    (void)json::get_string(json_args, "next_motion_topic", next_motion_topic);

    std::vector<float> audio_2s(kWav2VecSamples, 0.0f);
    if (const BusTensor* abt = bus_ref_->latest(audio_topic);
        abt && abt->ptr && abt->byte_size >= sizeof(float)) {
      const std::size_t n = std::min<std::size_t>(kWav2VecSamples, abt->byte_size / sizeof(float));
      std::memcpy(audio_2s.data(), abt->ptr, n * sizeof(float));
    } else {
      if (err_out) *err_out = "render_offscreen_speech_chunk missing PCM on bus: " + audio_topic;
      return false;
    }

    constexpr std::size_t kFb = static_cast<std::size_t>(kVideoW) * kVideoH * 3;
    const std::uint8_t* tail9_ptr = nullptr;
    if (!tail_topic.empty()) {
      if (const BusTensor* tbt = bus_ref_->latest(tail_topic);
          tbt && tbt->ptr && tbt->byte_size >= 9 * kFb) {
        tail9_ptr = static_cast<const std::uint8_t*>(tbt->ptr);
      }
    }

    std::vector<std::uint8_t> anchor512;
    const std::uint8_t* anchor_ptr = nullptr;
    if (!anchor_path.empty()) {
      std::vector<std::uint8_t> raw;
      int rw = 0, rh = 0;
      if (!fh_decode_png_or_ppm_file(anchor_path, raw, rw, rh, err_out)) return false;
      fh_resize_center_crop_512(raw.data(), rw, rh, anchor512);
      anchor_ptr = anchor512.data();
    } else if (!anchor_topic.empty()) {
      if (const BusTensor* ibt = bus_ref_->latest(anchor_topic);
          ibt && ibt->ptr && ibt->byte_size >= kFb) {
        anchor_ptr = static_cast<const std::uint8_t*>(ibt->ptr);
      }
    }

    std::vector<std::uint16_t> prev_motion;
    const std::vector<std::uint16_t>* prev_motion_ptr = nullptr;
    if (!motion_topic.empty()) {
      if (const BusTensor* mbt = bus_ref_->latest(motion_topic);
          mbt && mbt->ptr && mbt->byte_size == static_cast<std::size_t>(kMotionElems) * 2) {
        prev_motion.resize(kMotionElems);
        std::memcpy(prev_motion.data(), mbt->ptr, prev_motion.size() * sizeof(std::uint16_t));
        prev_motion_ptr = &prev_motion;
      }
    }

    std::vector<std::uint8_t> rgb24;
    std::vector<std::uint16_t> next_motion;
    double ms = 0.0;
    if (!render_offscreen_speech_chunk(audio_2s.data(), tail9_ptr, anchor_ptr, prev_motion_ptr,
                                       *cuda_ref_, rgb24, next_motion, &ms, err_out)) {
      return false;
    }
    if (!next_motion_topic.empty() &&
        next_motion.size() == static_cast<std::size_t>(kMotionElems)) {
      offscreen_next_motion_ = std::move(next_motion);
      BusTensor mbt{};
      mbt.topic = next_motion_topic;
      mbt.dtype = DType::BF16;
      mbt.rank = 1;
      mbt.shape = {offscreen_next_motion_.size(), 0, 0, 0};
      mbt.ptr = offscreen_next_motion_.data();
      mbt.byte_size = offscreen_next_motion_.size() * sizeof(std::uint16_t);
      mbt.on_device = false;
      bus_ref_->publish(std::move(mbt));
    }
    if (bin_out) {
      bin_out->resize(rgb24.size());
      std::memcpy(bin_out->data(), rgb24.data(), rgb24.size());
    }
    if (json_out) {
      *json_out = "{\"ok\":true,\"frames\":24,\"chunk_ms\":" + std::to_string(ms) + "}";
    }
    return true;
  }

  if (cmd == "register_dynamic_clip") {
    std::string id, ent = entity_, scene, category, mood, prompt, save_dir;
    std::string topic = "video/forge_clip_rgb";
    int num_frames = 0;
    bool one_shot = true;
    bool has_one_shot = false;
    bool persist = true;
    (void)json::get_bool(json_args, "persist", persist);
    (void)json::get_string(json_args, "id", id);
    if (id.empty()) (void)json::get_string(json_args, "gesture", id);
    (void)json::get_string(json_args, "entity", ent);
    (void)json::get_string(json_args, "scene", scene);
    (void)json::get_string(json_args, "category", category);
    (void)json::get_string(json_args, "mood", mood);
    (void)json::get_string(json_args, "prompt", prompt);
    (void)json::get_string(json_args, "save_dir", save_dir);
    (void)json::get_string(json_args, "topic", topic);
    (void)json::get_int(json_args, "num_frames", num_frames);
    has_one_shot = json::get_bool(json_args, "one_shot", one_shot);
    if (!has_one_shot && category == "idle") one_shot = false;
    if (category.empty()) category = one_shot ? "gesture" : "idle";
    if (mood.empty()) mood = "warm";
    constexpr std::size_t kFb = static_cast<std::size_t>(kVideoW) * kVideoH * 3;
    const BusTensor* bt = bus_ref_ ? bus_ref_->latest(topic) : nullptr;
    if (!bt || !bt->ptr || bt->byte_size < 9u * kFb) {
      if (err_out) *err_out = "register_dynamic_clip missing RGB buffer on bus: " + topic;
      return false;
    }
    const int given = static_cast<int>(bt->byte_size / kFb);
    if (num_frames <= 0) num_frames = given;
    if (int at = 0; json::get_int(json_args, "at", at) && at > 0) {  // the next frames of a film that is being made
      if (extend_dynamic_clip(id, at, static_cast<const std::uint8_t*>(bt->ptr), given)) return true;
      if (err_out) *err_out = "the film these frames belong to is gone";
      return false;
    }
    DynamicClip dc;
    dc.id = id;
    dc.entity = ent;
    dc.scene = scene;
    dc.category = category;
    dc.mood = mood;
    dc.prompt = prompt;
    dc.num_frames = num_frames;
    dc.one_shot = one_shot;
    const auto* rgb = static_cast<const std::uint8_t*>(bt->ptr);
    dc.rgb.assign(rgb, rgb + static_cast<std::size_t>(std::min(num_frames, given)) * kFb);
    if (!register_dynamic_clip(std::move(dc), save_dir, err_out, persist)) return false;
    if (json_out) {
      std::string cid;
      for (unsigned char c : id) {
        if (std::isspace(c) || c == '_' || c == '-') {
          if (!cid.empty() && cid.back() != '-') cid.push_back('-');
        } else {
          cid.push_back(static_cast<char>(std::tolower(c)));
        }
      }
      while (!cid.empty() && cid.back() == '-') cid.pop_back();
      const auto it = dynamic_clips_.find(cid);
      const std::string dp = (it != dynamic_clips_.end()) ? it->second.disk_path : "";
      *json_out = "{\"ok\":true,\"id\":\"" + json::escape(cid) + "\",\"category\":\"" +
                  json::escape(category) + "\",\"mood\":\"" + json::escape(mood) +
                  "\",\"one_shot\":" + (one_shot ? "true" : "false") + ",\"num_frames\":" +
                  std::to_string(num_frames) + ",\"disk_path\":\"" + json::escape(dp) +
                  "\",\"total_dynamic_clips\":" + std::to_string(dynamic_clips_.size()) + "}";
    }
    return true;
  }

  if (cmd == "end_film") {
    std::string id;
    if (json::get_string(json_args, "id", id)) end_dynamic_clip(id);
    return true;
  }
  if (cmd == "plays_film") return plays_film();
  if (cmd == "film_behind") return film_behind();

  if (cmd == "load_dynamic_pack") {
    std::string dir, ent = entity_;
    (void)json::get_string(json_args, "dir", dir);
    (void)json::get_string(json_args, "entity", ent);
    const int n = load_dynamic_pack(dir, ent);
    if (json_out) {
      *json_out = "{\"ok\":true,\"loaded\":" + std::to_string(n) +
                  ",\"total_dynamic_clips\":" + std::to_string(dynamic_clips_.size()) + "}";
    }
    return true;
  }

  if (cmd == "list_dynamic_clips") {
    std::ostringstream ss;
    ss << "{\"ok\":true,\"clips\":[";
    bool first = true;
    for (const auto& [k, c] : dynamic_clips_) {
      if (!first) ss << ",";
      first = false;
      ss << "{\"id\":\"" << json::escape(k) << "\",\"entity\":\"" << json::escape(c.entity)
         << "\",\"scene\":\"" << json::escape(c.scene) << "\",\"category\":\""
         << json::escape(c.category) << "\",\"mood\":\"" << json::escape(c.mood)
         << "\",\"prompt\":\"" << json::escape(c.prompt) << "\",\"num_frames\":" << c.num_frames
         << ",\"duration_s\":" << (static_cast<double>(c.num_frames) / 25.0)
         << ",\"one_shot\":" << (c.one_shot ? "true" : "false")
         << ",\"disk_path\":\"" << json::escape(c.disk_path) << "\"}";
    }
    ss << "]}";
    if (json_out) *json_out = ss.str();
    return true;
  }

  if (cmd == "list_bank_clips") {
    std::ostringstream ss;
    ss << "{\"ok\":true,\"entity\":\"" << json::escape(entity_) << "\",\"clips\":[";
    bool first = true;
    if (bank_ && bank_->loaded()) {
      for (const auto& m : bank_->clip_metas()) {
        if (!bank_->clip(m.id)) continue;
        if (!first) ss << ",";
        first = false;
        const std::string cat = m.one_shot ? "gesture" : "idle";
        ss << "{\"id\":\"" << json::escape(m.id) << "\",\"category\":\"" << cat
           << "\",\"mood\":\"" << json::escape(m.mood)
           << "\",\"one_shot\":" << (m.one_shot ? "true" : "false")
           << ",\"is_base_idle\":" << (m.is_base_idle ? "true" : "false")
           << ",\"bookended\":" << (m.bookended ? "true" : "false") << "}";
      }
    }
    ss << "]}";
    if (json_out) *json_out = ss.str();
    return true;
  }

  if (cmd == "get_dynamic_clip_rgb") {
    std::string id;
    (void)json::get_string(json_args, "id", id);
    if (id.empty()) (void)json::get_string(json_args, "gesture", id);
    std::string cid;
    for (unsigned char c : id) {
      if (std::isspace(c) || c == '_' || c == '-') {
        if (!cid.empty() && cid.back() != '-') cid.push_back('-');
      } else {
        cid.push_back(static_cast<char>(std::tolower(c)));
      }
    }
    while (!cid.empty() && cid.back() == '-') cid.pop_back();
    auto it = dynamic_clips_.find(cid);
    if (it == dynamic_clips_.end()) {
      if (err_out) *err_out = "dynamic clip not found: " + cid;
      return false;
    }
    const DynamicClip& dc = it->second;
    if (bin_out) {
      bin_out->resize(dc.rgb.size());
      std::memcpy(bin_out->data(), dc.rgb.data(), dc.rgb.size());
    }
    if (json_out) {
      *json_out = "{\"ok\":true,\"id\":\"" + json::escape(dc.id) + "\",\"frames\":" +
                  std::to_string(dc.num_frames) + ",\"category\":\"" + json::escape(dc.category) +
                  "\",\"mood\":\"" + json::escape(dc.mood) + "\"}";
    }
    return true;
  }

  if (cmd == "wait_at_home") {
    int ms = 0;
    (void)json::get_int(json_args, "ms", ms);
    waits_until_ = std::chrono::steady_clock::now() + std::chrono::milliseconds(std::clamp(ms, 0, 60000));
    return true;
  }

  // With `at_home` she is there, and the next idle block is the gesture. Without, whether one waits to
  // start from the picture this puts on the bus.
  if (cmd == "gesture_from_home") {
    const auto* home = home_of("neutral");
    bool at_home = false;
    (void)json::get_bool(json_args, "at_home", at_home);
    if (pending_gestures_.empty() || active_idle_is_oneshot_ || !home || !bus_ref_) return false;
    if (!at_home) {
      BusTensor picture{};
      picture.topic = "video/home_rgb";
      picture.dtype = DType::FP8_E4M3;
      picture.rank = 3;
      picture.shape = {kVideoH, kVideoW, 3, 0};
      picture.ptr = const_cast<std::uint8_t*>(home->rgb.data());
      picture.byte_size = home->rgb.size();
      picture.on_device = false;
      bus_ref_->publish(std::move(picture));
      return true;
    }
    mood_preempt_requested_ = false;
    active_idle_clip_id_.clear();
    idle_chunk_idx_ = 0;
    handoff_blend_frame_.clear();
    last_idle_frame_ = home->rgb;
    at_live_home_ = live_scene_mode_;
    return true;
  }

  if (cmd == "begin_base_idle_bridge") {
    // While somebody talks, the clip under way goes on: it costs nothing.
    bool can_wait = false;
    (void)json::get_bool(json_args, "can_wait", can_wait);
    const bool bridging = wants_base_idle_bridge() &&
        !(can_wait && pending_gestures_.empty() && !active_idle_clip_id_.empty());
    // Somebody waits for what comes next. After a gesture that ended away from home nobody does.
    const bool hurry = bridging && (mood_preempt_requested_ || !pending_gestures_.empty());
    if (bridging) {
      mood_preempt_requested_ = false;
      active_idle_clip_id_.clear();
      active_idle_is_oneshot_ = false;
      idle_chunk_idx_ = 0;
      request_settle_chunk();
    }
    if (json_out) {
      *json_out = std::string("{\"ok\":true,\"bridging\":") + (bridging ? "true" : "false") + ",\"hurry\":" +
                  (hurry ? "true}" : "false}");
    }
    return true;
  }

  if (cmd == "queue_audio") {
    std::string topic = "tts/pcm_16k";
    (void)json::get_string(json_args, "topic", topic);
    int offset = 0;
    (void)json::get_int(json_args, "offset", offset);
    int valid_frames = kChunkFrames;
    (void)json::get_int(json_args, "valid_frames", valid_frames);

    std::vector<float> win;
    if (bus_ref_) {
      if (const BusTensor* bt = bus_ref_->latest(topic); bt && bt->ptr && bt->byte_size >= 4) {
        const std::size_t n = bt->byte_size / sizeof(float);
        win = pad_or_slice_2s(static_cast<const float*>(bt->ptr), n,
                              static_cast<std::size_t>(std::max(0, offset)));
      }
    }
    if (win.empty()) win = make_synth_speech_16k(kWav2VecSamples);
    queue_speech_chunk(std::move(win), valid_frames);
    if (json_out) *json_out = "{\"ok\":true}";
    return true;
  }

  if (cmd == "pop_chunk") {
    if (rendered_chunks_.empty()) {
      if (bin_out) bin_out->clear();
      if (json_out) *json_out = "{\"has_chunk\":false}";
      return true;
    }
    auto rgb = std::move(rendered_chunks_.front());
    rendered_chunks_.pop_front();
    VideoChunkTimings tm{};
    if (!chunk_timings_.empty()) {
      tm = chunk_timings_.front();
      chunk_timings_.pop_front();
    }
    consume_video_frames(kChunkFrames);
    if (bin_out) {
      bin_out->resize(rgb.size());
      std::memcpy(bin_out->data(), rgb.data(), rgb.size());
    }
    if (json_out) {
      std::ostringstream ss;
      ss << "{\"has_chunk\":true,\"is_idle_wander\":" << (tm.is_idle_wander ? "true" : "false")
         << ",\"wav2vec_ms\":" << tm.wav2vec_ms
         << ",\"audio_proj_ms\":" << tm.audio_proj_ms
         << ",\"dit_4step_ms\":" << tm.dit_4step_ms
         << ",\"vae_decode_ms\":" << tm.vae_decode_ms
         << ",\"total_ms\":" << tm.total_ms
         << ",\"clip\":\"" << json::escape(active_clip_name_)
         << "\",\"action\":" << (cur_block_is_action_ ? "true" : "false") << "}";
      *json_out = ss.str();
    }
    return true;
  }

  if (cmd == "export_strip") {
    std::string out_png;
    if (!json::get_string(json_args, "out_png", out_png) || out_png.empty()) {
      if (err_out) *err_out = "export_strip missing \"out_png\"";
      return false;
    }
    const std::size_t fb = kVideoW * kVideoH * 3;
    std::vector<const std::uint8_t*> strip;
    for (const auto& chunk : rendered_chunks_) {
      if (chunk.size() >= kChunkFrames * fb) {
        strip.push_back(chunk.data() + 0 * fb);
        strip.push_back(chunk.data() + 12 * fb);
      }
    }
    if (strip.empty()) {
      if (err_out) *err_out = "no rendered chunks available to export";
      return false;
    }
    if (!write_rgb_strip_png(out_png, strip, err_out)) return false;
    if (json_out) *json_out = "{\"ok\":true,\"frames\":" + std::to_string(strip.size()) + "}";
    return true;
  }

  if (cmd == "render_bench") {
    if (!cuda_ref_ || !bank_ || !bank_->loaded()) {
      if (err_out) *err_out = "FlashHead render_bench requires CUDA and a loaded WanderBank";
      return false;
    }
    int chunks = 3;
    std::string wav_in, out_png;
    (void)json::get_int(json_args, "chunks", chunks);
    (void)json::get_string(json_args, "wav", wav_in);
    (void)json::get_string(json_args, "out_png", out_png);

    std::vector<float> audio_16k;
    if (!wav_in.empty()) {
      std::vector<float> raw;
      std::uint32_t sr = 16000;
      if (!read_wav_mono_f32(wav_in, raw, &sr, err_out)) return false;
      audio_16k = resample_linear(raw.data(), raw.size(), sr, 16000);
    } else {
      audio_16k = make_synth_speech_16k(static_cast<std::size_t>(std::max(chunks, 1) + 2) * 16000);
    }

    const LatentClip* idle_clip = bank_->pick_idle_clip(mood_, 0);
    if (!idle_clip) {
      if (err_out) *err_out = "WanderBank has no idle clip for mood: " + mood_;
      return false;
    }
    const auto idle_lat5 = idle_clip->chunk_5(0, bank_->chunked_bookends());
    std::vector<std::uint8_t> idle_rgb;
    double idle_ms = 0.0;
    if (!decode_wander_chunk_rgb(idle_lat5, *cuda_ref_, idle_rgb, &idle_ms, err_out)) return false;

    const auto ref_anchor = bank_->speaking_face(mood_);
    std::vector<std::uint16_t> motion_prefix = idle_clip->trailing_motion_2(5);
    float lab[6]{};
    const bool has_lab = bank_->color_lab(mood_, lab);

    std::vector<VideoChunkTimings> timings;
    std::vector<std::vector<std::uint8_t>> sp_rgbs;
    for (int c = 0; c < chunks; ++c) {
      const auto win = pad_or_slice_2s(audio_16k.data(), audio_16k.size(),
                                       static_cast<std::size_t>(c) * 15360);
      std::vector<std::uint8_t> rgb;
      std::vector<std::uint16_t> next_m;
      VideoChunkTimings tm{};
      if (!render_speech_chunk(win.data(), ref_anchor, motion_prefix, has_lab ? lab : nullptr,
                               *cuda_ref_, rgb, next_m, &tm, err_out)) {
        return false;
      }
      motion_prefix = std::move(next_m);
      timings.push_back(tm);
      if (c < 2) sp_rgbs.push_back(std::move(rgb));
    }

    const std::size_t start_idx = timings.size() > 1 ? 1 : 0;
    double s_w2v = 0, s_proj = 0, s_dit = 0, s_vae = 0, s_tot = 0;
    const double n_steady = static_cast<double>(timings.size() - start_idx);
    for (std::size_t i = start_idx; i < timings.size(); ++i) {
      s_w2v += timings[i].wav2vec_ms;
      s_proj += timings[i].audio_proj_ms;
      s_dit += timings[i].dit_4step_ms;
      s_vae += timings[i].vae_decode_ms;
      s_tot += timings[i].total_ms;
    }
    s_w2v /= n_steady; s_proj /= n_steady; s_dit /= n_steady; s_vae /= n_steady; s_tot /= n_steady;

    if (!out_png.empty() && !idle_rgb.empty() && sp_rgbs.size() >= 2) {
      const std::size_t fb = kVideoW * kVideoH * 3;
      std::vector<const std::uint8_t*> strip = {
          idle_rgb.data() + 0 * fb,  idle_rgb.data() + 23 * fb,
          sp_rgbs[0].data() + 0 * fb, sp_rgbs[0].data() + 12 * fb,
          sp_rgbs[1].data() + 0 * fb, sp_rgbs[1].data() + 23 * fb,
      };
      if (!write_rgb_strip_png(out_png, strip, err_out)) return false;
    }

    if (json_out) {
      std::ostringstream ss;
      ss << "{\"ok\":true,\"is_nvfp4\":" << (cfg_.is_nvfp4 ? "true" : "false")
         << ",\"graph_captured\":" << (graph_captured_ ? "true" : "false")
         << ",\"idle_ms\":" << idle_ms
         << ",\"w2v_ms\":" << s_w2v
         << ",\"proj_ms\":" << s_proj
         << ",\"dit4_ms\":" << s_dit
         << ",\"dit_step_ms\":" << (s_dit / 4.0)
         << ",\"vae_ms\":" << s_vae
         << ",\"chunk_ms\":" << s_tot
         << ",\"fps\":" << (s_tot > 0.0 ? 24000.0 / s_tot : 0.0)
         << ",\"duty_pct\":" << ((s_tot / kVideoChunkMs) * 100.0)
         << ",\"weight_bytes\":" << weight_bytes_ << "}";
      *json_out = ss.str();
    }
    return true;
  }

  if (err_out) *err_out = "FlashHead unknown command: " + std::string(cmd);
  return false;
}

}  // namespace glitter

extern "C" GLITTER_SPARKLE_EXPORT const glitter::GlitterSparkleV1* glitter_sparkle_v1() {
  return &glitter::kFlashHeadSparkleDesc;
}

extern "C" GLITTER_SPARKLE_EXPORT int glitter_flashhead_selftest() {
  using glitter::CudaContext;
  using glitter::FlashHeadModelSlot;
  FlashHeadModelSlot slot(77, "flashhead-test");
  // Queue a live speech chunk so FlashHead has active live speech pending.
  slot.queue_speech_chunk(std::vector<float>(glitter::kWav2VecSamples, 0.0f),
                          glitter::kChunkFrames);
  if (!slot.has_pending_work()) return 1;

  // Offscreen speech & settle commands MUST refuse cleanly without mutating live queues!
  std::string out_j, err;
  std::vector<std::byte> bin;
  if (slot.command("render_offscreen_speech_chunk", "{}", &out_j, &bin, &err)) return 2;
  if (err.find("busy") == std::string::npos) return 3;

  CudaContext dummy_cuda;
  std::vector<std::uint8_t> rgb;
  std::vector<std::uint16_t> next_motion;
  std::vector<float> aud(glitter::kWav2VecSamples, 0.0f);
  err.clear();
  if (slot.render_offscreen_speech_chunk(aud.data(), nullptr, nullptr, nullptr, dummy_cuda, rgb,
                                         next_motion, nullptr, &err)) {
    return 4;
  }
  if (err.find("busy") == std::string::npos) return 5;

  err.clear();
  if (slot.render_settle_from_rgb9(nullptr, nullptr, dummy_cuda, rgb, nullptr, &err)) return 6;
  if (err.find("busy") == std::string::npos) return 7;

  // Live pending work and live_scene_mode must remain completely untouched.
  if (!slot.has_pending_work()) return 8;
  if (slot.live_scene_mode()) return 9;
#if GLITTER_HAS_CUDA
  int devices = 0;
  if (cudaGetDeviceCount(&devices) == cudaSuccess && devices > 0) {
    // Two history samples, two unconstrained, one terminal. With zero
    // noise and flow, the first half step must re-noise the target and
    // the final step must land exactly. Ordinary speech stays unconstrained.
    using glitter::kernels::flashhead::launch_euler_step_bf16;
    constexpr std::uint16_t one = 0x3f80, half = 0x3f00, two = 0x4000;
    const std::uint16_t data[] = {one, one, one, one, one, 0, 0, 0, 0, 0, two, one, 0, 0, two};
    glitter::MemorySlab slab;
    if (!slab.allocate(sizeof(data), glitter::MemKind::Device)) return 10;
    auto* x = reinterpret_cast<std::uint16_t*>(slab.data());
    for (bool returning : {false, true}) {
      if (cudaMemcpy(x, data, sizeof(data), cudaMemcpyHostToDevice) != cudaSuccess) return 11;
      for (float next : {0.5f, 0.0f}) {
        launch_euler_step_bf16(x, x + 5, x + 5, x + 10, next + 0.5f, next, 5, 1, 2, 5, nullptr,
                               returning ? x + 10 : nullptr, {{0.0f, 0.0f, returning ? 1.0f : 0.0f}});
        std::uint16_t out[5];
        if (cudaMemcpy(out, x, sizeof(out), cudaMemcpyDeviceToHost) != cudaSuccess) return 12;
        if (out[0] != two || out[1] != one || out[2] != half || out[3] != half ||
            out[4] != (returning ? (next > 0 ? one : two) : half)) return 13;
      }
    }
  }
#endif
  return 0;
}
