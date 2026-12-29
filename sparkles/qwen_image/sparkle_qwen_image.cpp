#include "qwen_image.hpp"
#include "kernels_qwen_image.hpp"

#include <cstdlib>
#include <cstring>
#include <ctime>
#include <filesystem>
#include <fstream>
#include <random>
#include <sstream>
#include <string>
#include <vector>

#include "glitter/sparkle.hpp"
#include "glitter/same_size.hpp"

namespace glitter {

namespace {

std::string base64_encode(const std::uint8_t* data, std::size_t len) {
  static constexpr char kTab[] =
      "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
  std::string out;
  out.reserve(((len + 2) / 3) * 4);
  for (std::size_t i = 0; i < len; i += 3) {
    const unsigned a = data[i];
    const unsigned b = (i + 1 < len) ? data[i + 1] : 0u;
    const unsigned c = (i + 2 < len) ? data[i + 2] : 0u;
    const unsigned triple = (a << 16) | (b << 8) | c;
    out.push_back(kTab[(triple >> 18) & 63u]);
    out.push_back(kTab[(triple >> 12) & 63u]);
    out.push_back((i + 1 < len) ? kTab[(triple >> 6) & 63u] : '=');
    out.push_back((i + 2 < len) ? kTab[triple & 63u] : '=');
  }
  return out;
}

bool base64_decode(std::string_view in, std::vector<std::uint8_t>& out) {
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
  // Strip optional data URI prefix (`data:image/png;base64,...`)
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

void parse_json_string_array(std::string_view json, std::string_view key,
                             std::vector<std::string>& out) {
  const std::string pat = "\"" + std::string(key) + "\"";
  const std::size_t kp = json.find(pat);
  if (kp == std::string_view::npos) return;
  const std::size_t lb = json.find('[', kp + pat.size());
  if (lb == std::string_view::npos) return;
  std::size_t pos = lb + 1;
  while (pos < json.size()) {
    while (pos < json.size() && (json[pos] == ' ' || json[pos] == '\t' || json[pos] == '\n' ||
                                 json[pos] == '\r' || json[pos] == ',')) {
      ++pos;
    }
    if (pos >= json.size() || json[pos] == ']') break;
    if (json[pos] != '"') break;
    ++pos;
    std::string s;
    while (pos < json.size()) {
      char c = json[pos++];
      if (c == '"') break;
      if (c == '\\' && pos < json.size()) {
        char e = json[pos++];
        if (e == 'n') s.push_back('\n');
        else if (e == 't') s.push_back('\t');
        else s.push_back(e);
      } else {
        s.push_back(c);
      }
    }
    if (!s.empty()) out.push_back(std::move(s));
  }
}

bool probe_qwen_image(const SparklePack& pack, SparkleFootprint* out, std::string* err_out) {
  if (pack.weights_path.empty()) {
    if (err_out) *err_out = "qwen_image SparklePack missing DiT weights (.glit)";
    return false;
  }
  const bool staged = pack.option_bool("staged_nvme", true);
  if (staged) {
    // Strict sequential NVMe staging: 0 bytes permanently pinned in primary WeightArena!
    // Transient peak (~8.1 GiB Stage 1 / ~6.2 GiB Stage 2) is allocated and freed per call.
    out->weight_bytes = 0;
    out->private_state_bytes = 32ull * 1024ull * 1024ull;  // tokenizer + headers
    out->scratch_bytes = 16ull * 1024ull * 1024ull;
    out->kv_bytes_min = 0;
    out->kv_bytes_ideal = 0;
    return true;
  }
  GlitFile dit_f, enc_f;
  if (!dit_f.open(pack.weights_path, err_out)) return false;
  const std::string enc_p = pack.asset("encoder_glit");
  std::size_t enc_b = 0;
  if (!enc_p.empty() && enc_f.open(enc_p, err_out)) enc_b = enc_f.payload_bytes();
  // This slot owns two device slabs. Reserving them again in the shared
  // weight arena wastes ~13 GiB before the first live image request.
  out->weight_bytes = 0;
  out->private_state_bytes = dit_f.payload_bytes() + enc_b + 1536ull * 1024ull * 1024ull;
  out->scratch_bytes = 16ull * 1024ull * 1024ull;
  out->kv_bytes_min = 0;
  out->kv_bytes_ideal = 0;
  return true;
}

ModelSlot* create_qwen_image(ModelId id, const char* name) {
  return new QwenImage21ModelSlot(id, name ? name : "qwen-image-2.1-turbo");
}

void destroy_qwen_image(ModelSlot* slot) { delete slot; }

const GlitterSparkleV1 kQwenImageSparkleDesc{
    kSparkleAbiVersion,
    "qwen_image",
    "qwen_image_21,qwen_image_2.1,qwen_image_turbo,qwen-image-2.1-turbo",
    "0.1.0",
    ModelKind::Custom,
    kSparkleCapTrt | kSparkleCapLiveSwitch,
    &probe_qwen_image,
    &create_qwen_image,
    &destroy_qwen_image,
};

}  // namespace

bool QwenImage21ModelSlot::load_pack(const SparklePack& pack, SparkleRuntime& rt,
                                     std::string* err_out) {
  cuda_ref_ = rt.cuda;
  gpu_yield_ = rt.gpu_yield;

  dit_glit_path_ = pack.weights_path;
  enc_glit_path_ = pack.asset("encoder_glit");
  vae_enc_plan_path_ = pack.asset("vae_enc_plan");
  vae_dec_plan_path_ = pack.asset("vae_dec_plan");
  tokenizer_path_ = pack.asset("tokenizer");
  if (tokenizer_path_.empty() && !pack.base_dir.empty()) {
    const std::string cand = pack.base_dir + "/tokenizer.json";
    if (std::filesystem::exists(cand)) tokenizer_path_ = cand;
  }

  staged_nvme_ = pack.option_bool("staged_nvme", true);
  default_res_ = std::max(256, pack.option_int("default_resolution", 512));
  default_steps_ = std::max(1, pack.option_int("default_steps", 8));

  if (dit_glit_path_.empty() || enc_glit_path_.empty()) {
    if (err_out) *err_out = "qwen_image pack requires weights (DiT .glit) and assets.encoder_glit";
    return false;
  }
  if (!dit_glit_.open(dit_glit_path_, err_out) || !enc_glit_.open(enc_glit_path_, err_out)) {
    return false;
  }
  if (tokenizer_path_.empty() || !tok_.load(tokenizer_path_, err_out)) {
    if (err_out && err_out->empty()) *err_out = "qwen_image failed to load tokenizer.json";
    return false;
  }

  resident_bytes_ = 0;
  if (!staged_nvme_ && cuda_ref_ && cuda_ref_->ready()) {
    if (!resident_enc_slab_.allocate(enc_glit_.payload_bytes(), MemKind::Device) ||
        !enc_glit_.load_payload_into(resident_enc_slab_.data(), true, err_out)) {
      unload(rt);
      return false;
    }
    if (!resident_dit_slab_.allocate(dit_glit_.payload_bytes(), MemKind::Device) ||
        !dit_glit_.load_payload_into(resident_dit_slab_.data(), true, err_out)) {
      unload(rt);
      return false;
    }
    resident_bytes_ = resident_enc_slab_.size_bytes() + resident_dit_slab_.size_bytes();
    // Keep the codec plans with the resident model. Loading and tearing
    // down a plan during a call can also resize FlashHead's TRT workspace.
    if (!resident_vae_dec_.load(vae_dec_plan_path_, err_out) ||
        (!vae_enc_plan_path_.empty() && !resident_vae_enc_.load(vae_enc_plan_path_, err_out))) {
      unload(rt);
      return false;
    }
    // Enough to change a picture of 1024 x 1024, and what it takes in pieces.
    constexpr int kSide = 64, kWords = 256;
    if (!work_.at_least(dit_work_bytes(kSide * kSide, 2 * kSide * kSide + kWords, kWords), MemKind::Device) ||
        !side_.at_least(32ull << 20, MemKind::Device)) {
      if (err_out) *err_out = "qwen_image failed to allocate its workspace";
      unload(rt);
      return false;
    }
  }
  return true;
}

void QwenImage21ModelSlot::unload(SparkleRuntime&) noexcept {
  work_.release();
  side_.release();
  resident_vae_enc_.release();
  resident_vae_dec_.release();
  resident_enc_slab_.release();
  resident_dit_slab_.release();
#if GLITTER_HAS_CUDA
  kernels::qwen_image::release_cublas_workspace();
#endif
  dit_glit_.close();
  enc_glit_.close();
  resident_bytes_ = 0;
  cuda_ref_ = nullptr;
  gpu_yield_ = nullptr;
}

bool QwenImage21ModelSlot::command(std::string_view cmd, std::string_view json_args,
                                   std::string* json_out, std::vector<std::byte>* bin_out,
                                   std::string* err_out) {
  if (cmd == "status") {
    std::ostringstream ss;
    ss << "{\"ok\":true,\"arch\":\"qwen_image\",\"model\":\"Qwen/Qwen-Image-2.1-Turbo-NVFP4\""
       << ",\"staged_nvme\":" << (staged_nvme_ ? "true" : "false")
       << ",\"resident_bytes\":" << resident_bytes_
       << ",\"default_resolution\":" << default_res_
       << ",\"default_steps\":" << default_steps_
       << ",\"runs_completed\":" << runs_completed_
       << ",\"last_total_ms\":" << last_timings_.total_ms
       << ",\"last_stage1_load_ms\":" << last_timings_.stage1_load_ms
       << ",\"last_stage1_vit_ms\":" << last_timings_.stage1_vit_ms
       << ",\"last_stage1_llm_ms\":" << last_timings_.stage1_llm_ms
       << ",\"last_stage2_load_ms\":" << last_timings_.stage2_load_ms
       << ",\"last_stage2_dit_ms\":" << last_timings_.stage2_dit_ms
       << ",\"last_stage3_vae_dec_ms\":" << last_timings_.stage3_vae_dec_ms
       << ",\"last_peak_gpu_gib\":"
       << (static_cast<double>(last_timings_.peak_gpu_bytes) / (1024.0 * 1024.0 * 1024.0)) << "}";
    if (json_out) *json_out = ss.str();
    return true;
  }

  if (cmd == "prefetch") {
    (void)GlitFile::warm_nvme_cache(enc_glit_path_);
    (void)GlitFile::warm_nvme_cache(dit_glit_path_);
    if (json_out) *json_out = "{\"ok\":true,\"prefetched\":true}";
    return true;
  }

  if (cmd == "generate" || cmd == "edit") {
    QwenImage21Request req;
    req.width = default_res_;
    req.height = default_res_;
    req.steps = default_steps_;

    if (!json::get_string(json_args, "prompt", req.prompt) || req.prompt.empty()) {
      if (err_out) *err_out = "qwen_image requires non-empty 'prompt'";
      return false;
    }

    std::string size_str, output_path, response_format = "b64_json";
    int seed = 0;
    int ref_res = 0;
    bool keep_alpha = false;
    (void)json::get_string(json_args, "size", size_str);
    (void)json::get_string(json_args, "output_path", output_path);
    (void)json::get_string(json_args, "response_format", response_format);
    (void)json::get_int(json_args, "width", req.width);
    (void)json::get_int(json_args, "height", req.height);
    (void)json::get_int(json_args, "resolution", ref_res);
    (void)json::get_int(json_args, "steps", req.steps);
    (void)json::get_int(json_args, "seed", seed);
    (void)json::get_bool(json_args, "rgba", keep_alpha);
    // A new seed for every picture unless one is asked for. An edit that starts from the noise its
    // picture was made of hardly changes anything, and comes out harsh and speckled.
    if (seed <= 0) {
      std::random_device any;
      seed = std::uniform_int_distribution<int>(1)(any);
    }
    req.seed = static_cast<std::uint64_t>(seed);
    req.ref_resolution = ref_res;

    if (const std::size_t x = size_str.find('x'); x != std::string::npos) {
      const int w = std::atoi(size_str.substr(0, x).c_str());
      const int h = std::atoi(size_str.substr(x + 1).c_str());
      if (w >= 256 && h >= 256) {
        req.width = w;
        req.height = h;
      }
    }

    // Collect reference image(s) from `image_path`, `image_paths`, `image_b64`, or `images_b64`
    std::vector<std::string> img_paths;
    std::string single_path;
    if (json::get_string(json_args, "image_path", single_path) && !single_path.empty()) {
      img_paths.push_back(single_path);
    }
    if (json::get_string(json_args, "ref", single_path) && !single_path.empty()) {
      img_paths.push_back(single_path);
    }
    parse_json_string_array(json_args, "image_paths", img_paths);
    for (const auto& p : img_paths) {
      std::vector<std::uint8_t> rgba;
      int rw = 0, rh = 0;
      if (!decode_image_file_rgba(p, rgba, rw, rh, err_out)) return false;
      req.ref_rgba.push_back(std::move(rgba));
      req.ref_w.push_back(rw);
      req.ref_h.push_back(rh);
    }

    std::vector<std::string> b64_imgs;
    std::string single_b64;
    if ((json::get_string(json_args, "image_b64", single_b64) && !single_b64.empty()) ||
        (json::get_string(json_args, "image", single_b64) && !single_b64.empty())) {
      b64_imgs.push_back(single_b64);
    }
    parse_json_string_array(json_args, "images_b64", b64_imgs);
    for (const auto& b : b64_imgs) {
      std::vector<std::uint8_t> raw_bytes, rgba;
      int rw = 0, rh = 0;
      if (!base64_decode(b, raw_bytes) ||
          !decode_image_bytes_rgba(raw_bytes.data(), raw_bytes.size(), rgba, rw, rh, err_out)) {
        return false;
      }
      req.ref_rgba.push_back(std::move(rgba));
      req.ref_w.push_back(rw);
      req.ref_h.push_back(rh);
    }

    if (cmd == "edit" && req.ref_rgba.empty()) {
      if (err_out) *err_out = "An edit needs a picture to start from.";
      return false;
    }

    std::vector<std::uint8_t> out_rgba;
    int out_w = 0, out_h = 0;
    QwenImage21Timings tm{};
    if (!run(req, out_rgba, out_w, out_h, &tm, err_out)) return false;

    // Asked for the "same_face", an edit keeps the face as large as in the picture it started from, and in the
    // same place: a painter steps back to show a place or a dress, and a face that small cannot be animated.
    bool to_face = false;
    if (json::get_bool(json_args, "same_face", to_face) && to_face && cmd == "edit") {
      const auto home = req.ref_rgba[0];
      const int home_w = req.ref_w[0], home_h = req.ref_h[0];
      for (int cuts = 0; cuts < 2; ++cuts) {  // one so small that the first cut is not enough gets there with the second
        const Part part = same_face(home.data(), home_w, home_h, out_rgba.data(), out_w, out_h, 4);
        if (part.size == 1) break;
        out_rgba = enlarged(out_rgba.data(), out_w, out_h, 4, part);
        if (part.size >= .75) break;
        // Enlarged further than that it is soft, so it is painted once more as it is now.
        req.prompt = "The same picture, in perfect focus: every detail of the face, the hair and the clothes crisp. "
                     "Nothing else changes.";
        req.ref_rgba = {std::move(out_rgba)};
        req.ref_w = {out_w};
        req.ref_h = {out_h};
        if (!run(req, out_rgba, out_w, out_h, &tm, err_out)) return false;
      }
    }

    std::vector<std::uint8_t> png;
    if (!encode_png_rgba(out_rgba.data(), out_w, out_h, !keep_alpha, png, err_out)) {
      return false;
    }

    if (!output_path.empty()) {
      std::error_code ec;
      const auto parent = std::filesystem::path(output_path).parent_path();
      if (!parent.empty()) std::filesystem::create_directories(parent, ec);
      std::ofstream ofs(output_path, std::ios::binary);
      if (!ofs) {
        if (err_out) *err_out = "failed to open output_path: " + output_path;
        return false;
      }
      ofs.write(reinterpret_cast<const char*>(png.data()), static_cast<std::streamsize>(png.size()));
    }

    if (bin_out) {
      bin_out->resize(png.size());
      std::memcpy(bin_out->data(), png.data(), png.size());
    }

    const std::string b64 =
        (response_format == "path" || response_format == "none")
            ? std::string{}
            : base64_encode(png.data(), png.size());

    std::ostringstream ss;
    ss << "{\"created\":" << static_cast<long long>(std::time(nullptr))
       << ",\"model\":\"Qwen/Qwen-Image-2.1-Turbo-NVFP4\",\"data\":[{";
    bool first = true;
    if (!b64.empty()) {
      ss << "\"b64_json\":\"" << b64 << "\"";
      first = false;
    }
    if (!output_path.empty()) {
      if (!first) ss << ",";
      ss << "\"path\":\"" << json::escape(output_path) << "\"";
      first = false;
    }
    if (!first) ss << ",";
    ss << "\"width\":" << out_w << ",\"height\":" << out_h << "}";
    // Asked for the "same_size", an edit has a second picture when it shows its figure smaller than the
    // one it started from: the part where it is as large, and in the same place.
    bool to_size = false;
    if (json::get_bool(json_args, "same_size", to_size) && to_size && cmd == "edit") {
      const Part part = same_size(req.ref_rgba[0].data(), req.ref_w[0], req.ref_h[0], out_rgba.data(), out_w, out_h, 4);
      if (part.size < 1) {
        const auto near = enlarged(out_rgba.data(), out_w, out_h, 4, part);
        if (!encode_png_rgba(near.data(), out_w, out_h, !keep_alpha, png, err_out)) return false;
        ss << ",{\"b64_json\":\"" << base64_encode(png.data(), png.size()) << "\",\"width\":" << out_w
           << ",\"height\":" << out_h << "}";
      }
    }
    ss << "],\"seed\":" << seed
       << ",\"timings\":{\"total_ms\":" << tm.total_ms
       << ",\"stage1_load_ms\":" << tm.stage1_load_ms
       << ",\"stage1_vit_ms\":" << tm.stage1_vit_ms
       << ",\"stage1_llm_ms\":" << tm.stage1_llm_ms
       << ",\"stage2_vae_enc_ms\":" << tm.stage2_vae_enc_ms
       << ",\"stage2_load_ms\":" << tm.stage2_load_ms
       << ",\"stage2_dit_ms\":" << tm.stage2_dit_ms
       << ",\"stage3_vae_dec_ms\":" << tm.stage3_vae_dec_ms
       << ",\"peak_gpu_gib\":"
       << (static_cast<double>(tm.peak_gpu_bytes) / (1024.0 * 1024.0 * 1024.0)) << "}}";
    if (json_out) *json_out = ss.str();
    return true;
  }

  if (err_out) *err_out = "qwen_image unknown command: " + std::string(cmd);
  return false;
}

}  // namespace glitter

extern "C" GLITTER_SPARKLE_EXPORT const glitter::GlitterSparkleV1* glitter_sparkle_v1() {
  return &glitter::kQwenImageSparkleDesc;
}
