#include <chrono>
#include <filesystem>

#include "glitter/sparkle.hpp"
#include "glitter/trt_runner.hpp"

namespace glitter {
namespace {

constexpr std::size_t kSmall = 512 * 512 * 3, kLarge = 4 * kSmall;

/// Pictures of 512 x 512 to twice that, through a small network. The plan takes and gives the RGB bytes of one:
/// several at once are slower, as they no longer fit the cache. `enlarge` reads the ones on the bus as `video/small`
/// and writes where `video/large` is.
class UpscaleSlot final : public ModelSlot {
 public:
  UpscaleSlot(ModelId id, std::string name) : id_(id), name_(std::move(name)) {}

  [[nodiscard]] ModelId id() const noexcept override { return id_; }
  [[nodiscard]] std::string_view name() const noexcept override { return name_; }
  [[nodiscard]] ModelKind kind() const noexcept override { return ModelKind::Custom; }
  [[nodiscard]] QuantumWork peek_work(std::int64_t) const noexcept override { return {}; }
  [[nodiscard]] QuantumOutcome execute_quantum(ExecContext&, const QuantumWork&) override { return {}; }

  [[nodiscard]] bool load_pack(const SparklePack& pack, SparkleRuntime& rt, std::string* err) override {
    cuda_ = rt.cuda;
    bus_ = rt.bus;
    if (!cuda_ || !bus_) {
      if (err) *err = "upscale needs CUDA";
      return false;
    }
    std::vector<std::int64_t> x, y;
    if (!plan_.load(pack.weights_path, err) || !plan_.get_tensor_shape("x", x, err) ||
        !plan_.get_tensor_shape("y", y, err)) {
      return false;
    }
    if (x == std::vector<std::int64_t>{1, 512, 512, 3} && y == std::vector<std::int64_t>{1, 1024, 1024, 3}) return true;
    if (err) *err = "upscale: this plan is for pictures of another size";
    return false;
  }

  void unload(SparkleRuntime&) noexcept override {
    plan_.release();
    cuda_ = nullptr;
    bus_ = nullptr;
  }

  [[nodiscard]] bool command(std::string_view cmd, std::string_view, std::string* out, std::vector<std::byte>*,
                             std::string* err) override {
    if (cmd == "enlarge") return enlarge(out, err);
    if (err) *err = "unknown upscale command: " + std::string(cmd);
    return false;
  }

 private:
  bool enlarge([[maybe_unused]] std::string* out, std::string* err) {
#if GLITTER_HAS_CUDA
    const BusTensor *small = bus_ ? bus_->latest("video/small") : nullptr,
                    *large = bus_ ? bus_->latest("video/large") : nullptr;
    if (!small || !large || !small->ptr || !large->ptr || !small->byte_size || small->byte_size % kSmall ||
        large->byte_size != 4 * small->byte_size) {
      if (err) *err = "upscale: no pictures of 512 x 512, or no room for them";
      return false;
    }
    const auto began = std::chrono::steady_clock::now();
    const int frames = static_cast<int>(small->byte_size / kSmall);
    auto *from = static_cast<std::byte*>(small->ptr), *to = static_cast<std::byte*>(large->ptr);
    bool ok = true;
    for (int i = 0; ok && i < frames; ++i) {
      ok = plan_.set_tensor("x", from + i * kSmall, err) && plan_.set_tensor("y", to + i * kLarge, err) &&
           plan_.enqueue(cuda_->stream(), err);
    }
    // Drained even after an error: the caller owns the memory.
    if (cudaStreamSynchronize(cuda_->stream()) != cudaSuccess) ok = false;
    if (out) {
      *out = "{\"ms\":" + std::to_string(std::chrono::duration<double, std::milli>(
                              std::chrono::steady_clock::now() - began).count()) + "}";
    }
    return ok;
#else
    if (err) *err = "upscale needs CUDA";
    return false;
#endif
  }

  ModelId id_;
  std::string name_;
  const CudaContext* cuda_{nullptr};
  TensorBus* bus_{nullptr};
  TrtPlanRunner plan_;
};

bool probe_upscale(const SparklePack& pack, SparkleFootprint* out, std::string* err) {
  std::error_code ec;
  const auto bytes = std::filesystem::file_size(pack.weights_path, ec);
  if (ec) {
    if (err) *err = "upscale pack without its plan";
    return false;
  }
  out->private_state_bytes = bytes + std::size_t(pack.option_int("workspace_mib", 0)) * 1024 * 1024;
  return true;
}

ModelSlot* create_upscale(ModelId id, const char* name) { return new UpscaleSlot(id, name ? name : "upscale"); }
void destroy_upscale(ModelSlot* slot) { delete slot; }

const GlitterSparkleV1 kUpscaleSparkle{
    kSparkleAbiVersion, "upscale", "", "0.1.0", ModelKind::Custom, kSparkleCapTrt,
    &probe_upscale, &create_upscale, &destroy_upscale,
};

}  // namespace
}  // namespace glitter

extern "C" GLITTER_SPARKLE_EXPORT const glitter::GlitterSparkleV1* glitter_sparkle_v1() {
  return &glitter::kUpscaleSparkle;
}
