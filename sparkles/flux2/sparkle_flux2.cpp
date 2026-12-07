#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <ctime>
#include <filesystem>
#include <fstream>
#include <sstream>
#include <string>
#include <string_view>
#include <vector>

#include "glitter/bpe_tokenizer.hpp"
#include "glitter/sparkle.hpp"
#include "glitter/trt_runner.hpp"

#if GLITTER_HAS_CUDA
#include <cuda_runtime.h>
#endif

namespace glitter {

namespace {

std::string base64_encode(const unsigned char* data, std::size_t len) {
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

bool read_file_bytes(const std::string& path, std::vector<unsigned char>& out) {
  std::ifstream f(path, std::ios::binary | std::ios::ate);
  if (!f) return false;
  const auto sz = f.tellg();
  if (sz <= 0) return false;
  f.seekg(0, std::ios::beg);
  out.resize(static_cast<std::size_t>(sz));
  return static_cast<bool>(f.read(reinterpret_cast<char*>(out.data()), sz));
}

std::string shell_quote(std::string_view s) {
  std::string out = "'";
  for (char c : s) {
    if (c == '\'') out += "'\\''";
    else out.push_back(c);
  }
  out.push_back('\'');
  return out;
}

/// On-demand Glitter Bootstrap Portrait Generation Sparkle (`FLUX.2-klein-4B` / `Qwen-Image`).
/// Loaded via `POST /v1/sparkles/load` at entity creation and unloaded via `POST /v1/sparkles/unload`
/// afterward so 100% of GB10 memory returns to the live presence stack.
///
/// Supports native TensorRT 10.x execution on Glitter's shared CUDA stream (`text_encoder_plan`,
/// `dit_plan`, `vae_dec_plan`) AND an optional on-demand local worker (`worker_script`) when
/// HuggingFace weights have not yet been compiled to TensorRT plans.
class Flux2BootstrapSlot final : public ModelSlot {
 public:
  Flux2BootstrapSlot(ModelId id, std::string name) : id_(id), name_(std::move(name)) {}
  ~Flux2BootstrapSlot() override { release_trt(); }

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
    model_id_ = pack.option("model_id", "black-forest-labs/FLUX.2-klein-4B");
    default_steps_ = std::max(1, pack.option_int("steps", 4));
    default_size_ = std::max(256, pack.option_int("size", 1024));
    python_bin_ = pack.option("python", "python3");
    worker_script_ = pack.asset("worker_script");
    model_dir_ = pack.asset("model_dir");

    const std::string tok_p = pack.asset("tokenizer");
    if (!tok_p.empty()) (void)tok_.load(tok_p);

    const std::string te_plan = pack.asset("text_encoder_plan");
    const std::string dit_plan = pack.asset("dit_plan");
    const std::string vae_plan = pack.asset("vae_dec_plan");
    if (!te_plan.empty() && !dit_plan.empty() && !vae_plan.empty()) {
      if (!te_runner_.load(te_plan, err_out) || !dit_runner_.load(dit_plan, err_out) ||
          !vae_runner_.load(vae_plan, err_out)) {
        release_trt();
        return false;
      }
      trt_ready_ = true;
    }
    if (!trt_ready_ && worker_script_.empty()) {
      if (err_out) {
        *err_out =
            "Flux2 SparklePack requires either TRT plans (text_encoder_plan/dit_plan/vae_dec_plan) "
            "or assets.worker_script";
      }
      return false;
    }
    return true;
  }

  void unload(SparkleRuntime&) noexcept override { release_trt(); }

  [[nodiscard]] bool command(std::string_view cmd, std::string_view json_args,
                             std::string* json_out, std::vector<std::byte>* bin_out,
                             std::string* err_out) override {
    if (cmd == "status") {
      std::ostringstream ss;
      ss << "{\"ok\":true,\"arch\":\"flux2\",\"model\":\"" << json::escape(model_id_)
         << "\",\"backend\":\"" << (trt_ready_ ? "tensorrt" : "on-demand-worker")
         << "\",\"default_steps\":" << default_steps_ << ",\"default_size\":" << default_size_
         << "}";
      if (json_out) *json_out = ss.str();
      return true;
    }

    if (cmd == "generate") {
      std::string prompt, output_path, size_str, response_format = "b64_json";
      int steps = default_steps_;
      int seed = 0;
      if (!json::get_string(json_args, "prompt", prompt) || prompt.empty()) {
        if (err_out) *err_out = "flux2 generate: missing 'prompt'";
        return false;
      }
      (void)json::get_string(json_args, "output_path", output_path);
      (void)json::get_string(json_args, "size", size_str);
      (void)json::get_string(json_args, "response_format", response_format);
      (void)json::get_int(json_args, "steps", steps);
      (void)json::get_int(json_args, "seed", seed);

      int width = default_size_;
      int height = default_size_;
      if (const std::size_t x = size_str.find('x'); x != std::string::npos) {
        const int w = std::atoi(size_str.substr(0, x).c_str());
        const int h = std::atoi(size_str.substr(x + 1).c_str());
        if (w >= 256 && h >= 256) {
          width = w;
          height = h;
        }
      }

      namespace fs = std::filesystem;
      const bool temp_out = output_path.empty();
      if (temp_out) {
        output_path =
            "/tmp/glitter_flux2_" + std::to_string(std::time(nullptr)) + "_" +
            std::to_string(std::rand()) + ".png";
      } else {
        std::error_code ec;
        fs::create_directories(fs::path(output_path).parent_path(), ec);
      }

      if (worker_script_.empty()) {
        if (err_out) *err_out = "flux2 TRT direct pipeline requires compiled worker or TRT graphs";
        return false;
      }

      std::ostringstream cmdline;
      cmdline << shell_quote(python_bin_) << " " << shell_quote(worker_script_)
              << " --prompt " << shell_quote(prompt)
              << " --output " << shell_quote(output_path)
              << " --width " << width
              << " --height " << height
              << " --steps " << steps
              << " --seed " << seed
              << " --model " << shell_quote(model_dir_.empty() ? model_id_ : model_dir_);
      const int rc = std::system(cmdline.str().c_str());
      if (rc != 0 || !fs::exists(output_path)) {
        if (err_out) *err_out = "flux2 worker failed (exit " + std::to_string(rc) + ")";
        return false;
      }

      std::vector<unsigned char> png;
      if (!read_file_bytes(output_path, png)) {
        if (err_out) *err_out = "flux2 failed to read generated PNG: " + output_path;
        return false;
      }
      if (bin_out) {
        bin_out->resize(png.size());
        std::memcpy(bin_out->data(), png.data(), png.size());
      }
      const std::string b64 = (response_format == "path") ? std::string{} : base64_encode(png.data(), png.size());
      if (temp_out) {
        std::error_code ec;
        fs::remove(output_path, ec);
      }

      std::ostringstream ss;
      ss << "{\"created\":" << static_cast<long long>(std::time(nullptr))
         << ",\"model\":\"" << json::escape(model_id_) << "\",\"data\":[{";
      bool first = true;
      if (!b64.empty()) {
        ss << "\"b64_json\":\"" << b64 << "\"";
        first = false;
      }
      if (!temp_out) {
        if (!first) ss << ",";
        ss << "\"path\":\"" << json::escape(output_path) << "\"";
        first = false;
      }
      if (!first) ss << ",";
      ss << "\"width\":" << width << ",\"height\":" << height << "}]}";
      if (json_out) *json_out = ss.str();
      return true;
    }

    if (err_out) *err_out = "flux2 unknown command: " + std::string(cmd);
    return false;
  }

 private:
  void release_trt() noexcept {
    te_runner_.release();
    dit_runner_.release();
    vae_runner_.release();
    trt_ready_ = false;
  }

  ModelId id_;
  std::string name_;
  SparkleRuntime rt_{};
  BpeTokenizer tok_{};
  TrtPlanRunner te_runner_;
  TrtPlanRunner dit_runner_;
  TrtPlanRunner vae_runner_;
  bool trt_ready_{false};
  std::string model_id_;
  std::string model_dir_;
  std::string worker_script_;
  std::string python_bin_{"python3"};
  int default_steps_{4};
  int default_size_{1024};
};

bool probe_flux2(const SparklePack& pack, SparkleFootprint* out, std::string* /*err_out*/) {
  out->weight_bytes = 0;  // Uses transient TRT / on-demand VRAM freed immediately on unload
  out->private_state_bytes =
      static_cast<std::size_t>(pack.option_int("estimated_vram_mib", 256)) * 1024ull * 1024ull;
  out->scratch_bytes = 16ull * 1024ull * 1024ull;
  out->kv_bytes_min = 0;
  out->kv_bytes_ideal = 0;
  return true;
}

ModelSlot* create_flux2(ModelId id, const char* name) {
  return new Flux2BootstrapSlot(id, name ? name : "flux2-klein-4b");
}

void destroy_flux2(ModelSlot* slot) { delete slot; }

const GlitterSparkleV1 kFlux2SparkleDesc{
    kSparkleAbiVersion,
    "flux2",
    "image_gen,portrait_gen,flux2_klein,qwen_image",
    "0.2.0",
    ModelKind::Custom,
    kSparkleCapTrt,
    &probe_flux2,
    &create_flux2,
    &destroy_flux2,
};

}  // namespace

}  // namespace glitter

extern "C" GLITTER_SPARKLE_EXPORT const glitter::GlitterSparkleV1* glitter_sparkle_v1() {
  return &glitter::kFlux2SparkleDesc;
}
