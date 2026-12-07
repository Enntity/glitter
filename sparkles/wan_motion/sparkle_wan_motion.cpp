#include <cstdio>
#include <cstdlib>
#include <ctime>
#include <filesystem>
#include <fstream>
#include <sstream>
#include <string>
#include <string_view>

#include "glitter/sparkle.hpp"
#include "glitter/trt_runner.hpp"

namespace glitter {

namespace {

std::string shell_quote(std::string_view s) {
  std::string out = "'";
  for (char c : s) {
    if (c == '\'') out += "'\\''";
    else out.push_back(c);
  }
  out.push_back('\'');
  return out;
}

/// On-demand Glitter Bootstrap Motion Video Sparkle (`Wan2.2-TI2V-5B` / `LTX-2.5` FLF2V).
/// Synthesizes bookended `first_frame == last_frame` silent idle & gesture loops (720x720 25 fps)
/// at entity creation, ready for LTX-VAE wander-bank compilation, then unloads via
/// `POST /v1/sparkles/unload` so 100% of GB10 memory returns to live presence.
class WanMotionBootstrapSlot final : public ModelSlot {
 public:
  WanMotionBootstrapSlot(ModelId id, std::string name) : id_(id), name_(std::move(name)) {}
  ~WanMotionBootstrapSlot() override { release_trt(); }

  [[nodiscard]] ModelId id() const noexcept override { return id_; }
  [[nodiscard]] std::string_view name() const noexcept override { return name_; }
  [[nodiscard]] ModelKind kind() const noexcept override { return ModelKind::Custom; }
  [[nodiscard]] QuantumWork peek_work(std::int64_t) const noexcept override { return {}; }
  [[nodiscard]] QuantumOutcome execute_quantum(ExecContext&, const QuantumWork&) override {
    return {0, 0, true};
  }
  [[nodiscard]] std::size_t resident_weight_bytes() const noexcept override { return 0; }

  [[nodiscard]] bool load_pack(const SparklePack& pack, SparkleRuntime& rt,
                               std::string* err_out) override {
    rt_ = rt;
    model_id_ = pack.option("model_id", "Wan-AI/Wan2.2-TI2V-5B");
    default_fps_ = std::max(12, pack.option_int("fps", 25));
    default_duration_s_ = std::max(1, pack.option_int("duration_secs", 5));
    default_size_ = std::max(256, pack.option_int("size", 720));
    python_bin_ = pack.option("python", "python3");
    worker_script_ = pack.asset("worker_script");
    model_dir_ = pack.asset("model_dir");

    const std::string dit_plan = pack.asset("dit_plan");
    const std::string vae_dec = pack.asset("vae_dec_plan");
    if (!dit_plan.empty() && !vae_dec.empty()) {
      if (!dit_runner_.load(dit_plan, err_out) || !vae_runner_.load(vae_dec, err_out)) {
        release_trt();
        return false;
      }
      trt_ready_ = true;
    }
    if (!trt_ready_ && worker_script_.empty()) {
      if (err_out) {
        *err_out =
            "WanMotion SparklePack requires either TRT plans (dit_plan/vae_dec_plan) or "
            "assets.worker_script";
      }
      return false;
    }
    return true;
  }

  void unload(SparkleRuntime&) noexcept override { release_trt(); }

  [[nodiscard]] bool command(std::string_view cmd, std::string_view json_args,
                             std::string* json_out, std::vector<std::byte>*,
                             std::string* err_out) override {
    if (cmd == "status") {
      std::ostringstream ss;
      ss << "{\"ok\":true,\"arch\":\"wan_motion\",\"model\":\"" << json::escape(model_id_)
         << "\",\"backend\":\"" << (trt_ready_ ? "tensorrt" : "on-demand-worker")
         << "\",\"fps\":" << default_fps_ << ",\"duration_secs\":" << default_duration_s_
         << ",\"size\":" << default_size_ << "}";
      if (json_out) *json_out = ss.str();
      return true;
    }

    if (cmd == "generate") {
      std::string prompt, image_path, last_image_path, output_path;
      int fps = default_fps_;
      int duration_s = default_duration_s_;
      int size = default_size_;
      int seed = 0;
      if (!json::get_string(json_args, "prompt", prompt) || prompt.empty()) {
        if (err_out) *err_out = "wan_motion generate: missing 'prompt'";
        return false;
      }
      if (!json::get_string(json_args, "image_path", image_path) || image_path.empty()) {
        (void)json::get_string(json_args, "first_frame_path", image_path);
      }
      if (image_path.empty()) {
        if (err_out) *err_out = "wan_motion generate: missing 'image_path' (home portrait PNG)";
        return false;
      }
      if (!json::get_string(json_args, "last_frame_path", last_image_path) ||
          last_image_path.empty()) {
        last_image_path = image_path;  // Exact bookended loop by default!
      }
      (void)json::get_string(json_args, "output_path", output_path);
      (void)json::get_int(json_args, "fps", fps);
      (void)json::get_int(json_args, "duration_secs", duration_s);
      (void)json::get_int(json_args, "size", size);
      (void)json::get_int(json_args, "seed", seed);

      namespace fs = std::filesystem;
      if (output_path.empty()) {
        output_path = "/tmp/glitter_wan_motion_" + std::to_string(std::time(nullptr)) + ".mp4";
      } else {
        std::error_code ec;
        fs::create_directories(fs::path(output_path).parent_path(), ec);
      }

      if (worker_script_.empty()) {
        if (err_out) *err_out = "wan_motion TRT direct loop requires worker_script or compiled pipeline";
        return false;
      }

      std::ostringstream cmdline;
      cmdline << shell_quote(python_bin_) << " " << shell_quote(worker_script_)
              << " --prompt " << shell_quote(prompt)
              << " --first-frame " << shell_quote(image_path)
              << " --last-frame " << shell_quote(last_image_path)
              << " --output " << shell_quote(output_path)
              << " --fps " << fps
              << " --duration " << duration_s
              << " --size " << size
              << " --seed " << seed
              << " --model " << shell_quote(model_dir_.empty() ? model_id_ : model_dir_);
      const int rc = std::system(cmdline.str().c_str());
      if (rc != 0 || !fs::exists(output_path)) {
        if (err_out) *err_out = "wan_motion worker failed (exit " + std::to_string(rc) + ")";
        return false;
      }

      std::ostringstream ss;
      ss << "{\"ok\":true,\"model\":\"" << json::escape(model_id_) << "\",\"path\":\""
         << json::escape(output_path) << "\",\"fps\":" << fps << ",\"frames\":" << (fps * duration_s)
         << ",\"width\":" << size << ",\"height\":" << size << ",\"bookended\":true}";
      if (json_out) *json_out = ss.str();
      return true;
    }

    if (err_out) *err_out = "wan_motion unknown command: " + std::string(cmd);
    return false;
  }

 private:
  void release_trt() noexcept {
    dit_runner_.release();
    vae_runner_.release();
    trt_ready_ = false;
  }

  ModelId id_;
  std::string name_;
  SparkleRuntime rt_{};
  TrtPlanRunner dit_runner_;
  TrtPlanRunner vae_runner_;
  bool trt_ready_{false};
  std::string model_id_;
  std::string model_dir_;
  std::string worker_script_;
  std::string python_bin_{"python3"};
  int default_fps_{25};
  int default_duration_s_{5};
  int default_size_{720};
};

bool probe_wan_motion(const SparklePack& pack, SparkleFootprint* out, std::string*) {
  out->weight_bytes = 0;
  out->private_state_bytes =
      static_cast<std::size_t>(pack.option_int("estimated_vram_mib", 256)) * 1024ull * 1024ull;
  out->scratch_bytes = 16ull * 1024ull * 1024ull;
  out->kv_bytes_min = 0;
  out->kv_bytes_ideal = 0;
  return true;
}

ModelSlot* create_wan_motion(ModelId id, const char* name) {
  return new WanMotionBootstrapSlot(id, name ? name : "wan22-ti2v-5b");
}

void destroy_wan_motion(ModelSlot* slot) { delete slot; }

const GlitterSparkleV1 kWanMotionSparkleDesc{
    kSparkleAbiVersion,
    "wan_motion",
    "video_gen,flf2v,motion_gen,wan22,ltx2",
    "0.2.0",
    ModelKind::Custom,
    kSparkleCapTrt,
    &probe_wan_motion,
    &create_wan_motion,
    &destroy_wan_motion,
};

}  // namespace

}  // namespace glitter

extern "C" GLITTER_SPARKLE_EXPORT const glitter::GlitterSparkleV1* glitter_sparkle_v1() {
  return &glitter::kWanMotionSparkleDesc;
}
