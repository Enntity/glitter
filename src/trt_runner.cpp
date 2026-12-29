#include "glitter/trt_runner.hpp"
#include "glitter/format.hpp"
#include "glitter/memory.hpp"

#include <algorithm>
#include <cstdio>
#include <fstream>
#include <mutex>
#include <unordered_map>
#include <utility>
#include <vector>

#if GLITTER_HAS_CUDA
#include <cuda_runtime.h>
#endif

#if GLITTER_HAS_TRT
#include <NvInfer.h>
#endif

namespace glitter {

namespace {

#if GLITTER_HAS_TRT
class SilentTrtLogger final : public nvinfer1::ILogger {
 public:
  void log(Severity severity, const char* msg) noexcept override {
    if (severity <= Severity::kERROR) {
      std::fprintf(stderr, "[glitter-trt] %s\n", msg ? msg : "");
    }
  }
};

SilentTrtLogger& trt_logger() {
  static SilentTrtLogger logger;
  return logger;
}
#endif

/// Single process-wide TensorRT activation workspace shared across all `TrtPlanRunner` instances.
/// Glitter executes all models on ONE CUDA stream under `PriorityGpuLock`, so at most one TRT
/// engine executes at a time — sizing to `max()` instead of `sum()` eliminates GiBs of idle
/// duplicate TRT activation slabs while remaining safe across `ScopedGpuIoSuspend` reloads!
struct SharedTrtWorkspace {
  std::mutex mu;
  MemorySlab slab;
  std::unordered_map<const TrtPlanRunner*, std::size_t> runners;
  bool pending_shrink{false};

  static SharedTrtWorkspace& instance() {
    static SharedTrtWorkspace inst;
    return inst;
  }

  std::size_t max_registered_locked() const noexcept {
    std::size_t m = 0;
    for (const auto& [_, ws] : runners) m = std::max(m, ws);
    return m;
  }

  void register_runner(const TrtPlanRunner* r, std::size_t max_ws) {
    std::lock_guard<std::mutex> lk(mu);
    runners[r] = max_ws;
  }

  void move_runner(const TrtPlanRunner* from, const TrtPlanRunner* to, std::size_t max_ws) {
    std::lock_guard<std::mutex> lk(mu);
    runners.erase(from);
    if (to) runners[to] = max_ws;
  }

  void unregister_runner(const TrtPlanRunner* r) noexcept {
    std::lock_guard<std::mutex> lk(mu);
    runners.erase(r);
    if (runners.empty()) {
#if GLITTER_HAS_CUDA
      if (slab.valid()) (void)cudaDeviceSynchronize();
#endif
      slab.release();
      pending_shrink = false;
      return;
    }
    const std::size_t rem_max = max_registered_locked();
    if (slab.valid() && slab.size_bytes() > rem_max + (256ull * 1024ull * 1024ull)) {
      // Defer the shrink until the next enqueue() (which holds PriorityGpuLock) so an unload
      // inside ScopedGpuIoSuspend never frees memory underneath an active FlashHead TRT run.
      pending_shrink = true;
    }
  }

  bool ensure_for_enqueue(std::size_t need, void*& ptr_out, std::size_t& cap_out,
                          std::string* err_out) {
    std::lock_guard<std::mutex> lk(mu);
    if (need == 0) {
      ptr_out = nullptr;
      cap_out = 0;
      return true;
    }
    if (pending_shrink && slab.valid()) {
      const std::size_t target = align_up(std::max(need, max_registered_locked()), 1024ull * 1024ull);
      if (slab.size_bytes() > target + (256ull * 1024ull * 1024ull)) {
#if GLITTER_HAS_CUDA
        (void)cudaDeviceSynchronize();
#endif
        slab.release();
        if (!slab.allocate(target, MemKind::DevicePreferCarveout)) {
          if (err_out) *err_out = "Failed shrinking shared TensorRT activation workspace";
          return false;
        }
        std::fprintf(stderr, "[glitter-trt] Shared TRT workspace shrunk to %.1f MiB (%s)\n",
                     static_cast<double>(slab.size_bytes()) / (1024.0 * 1024.0),
                     slab.kind() == MemKind::DisplayCarveout ? "display-carveout" : "device");
      }
      pending_shrink = false;
    }
    if (!slab.valid() || slab.size_bytes() < need) {
      const std::size_t alloc_bytes = align_up(need, 1024ull * 1024ull);
#if GLITTER_HAS_CUDA
      if (slab.valid()) (void)cudaDeviceSynchronize();
#endif
      slab.release();
      if (!slab.allocate(alloc_bytes, MemKind::DevicePreferCarveout)) {
        if (err_out) {
          *err_out = "Failed allocating shared TensorRT activation workspace (" +
                     std::to_string(alloc_bytes / (1024ull * 1024ull)) + " MiB)";
        }
        return false;
      }
      std::fprintf(stderr, "[glitter-trt] Shared TRT activation workspace: %.1f MiB (%s)\n",
                   static_cast<double>(slab.size_bytes()) / (1024.0 * 1024.0),
                   slab.kind() == MemKind::DisplayCarveout ? "display-carveout" : "device");
    }
    ptr_out = slab.data();
    cap_out = slab.size_bytes();
    return true;
  }

  std::size_t current_bytes() noexcept {
    std::lock_guard<std::mutex> lk(mu);
    return slab.valid() ? slab.size_bytes() : 0;
  }
};

}  // namespace

std::size_t TrtPlanRunner::shared_workspace_bytes() noexcept {
  return SharedTrtWorkspace::instance().current_bytes();
}

TrtPlanRunner::~TrtPlanRunner() { release(); }

TrtPlanRunner::TrtPlanRunner(TrtPlanRunner&& other) noexcept
    : runtime_(std::exchange(other.runtime_, nullptr)),
      engine_(std::exchange(other.engine_, nullptr)),
      ctx_(std::exchange(other.ctx_, nullptr)),
      eng_ws_bytes_(std::exchange(other.eng_ws_bytes_, 0)),
      bound_ws_ptr_(std::exchange(other.bound_ws_ptr_, nullptr)),
      bound_ws_bytes_(std::exchange(other.bound_ws_bytes_, 0)),
      shape_dirty_(std::exchange(other.shape_dirty_, true)),
      own_ws_(std::move(other.own_ws_)) {
  if (ctx_) {
    SharedTrtWorkspace::instance().move_runner(&other, this, own_ws_.valid() ? 0 : eng_ws_bytes_);
  }
}

TrtPlanRunner& TrtPlanRunner::operator=(TrtPlanRunner&& other) noexcept {
  if (this != &other) {
    release();
    runtime_ = std::exchange(other.runtime_, nullptr);
    engine_ = std::exchange(other.engine_, nullptr);
    ctx_ = std::exchange(other.ctx_, nullptr);
    eng_ws_bytes_ = std::exchange(other.eng_ws_bytes_, 0);
    bound_ws_ptr_ = std::exchange(other.bound_ws_ptr_, nullptr);
    bound_ws_bytes_ = std::exchange(other.bound_ws_bytes_, 0);
    shape_dirty_ = std::exchange(other.shape_dirty_, true);
    own_ws_ = std::move(other.own_ws_);
    if (ctx_) {
      SharedTrtWorkspace::instance().move_runner(&other, this, own_ws_.valid() ? 0 : eng_ws_bytes_);
    }
  }
  return *this;
}

void TrtPlanRunner::release() noexcept {
  const bool had_ctx = (ctx_ != nullptr);
#if GLITTER_HAS_TRT
  if (ctx_) {
    auto* c = static_cast<nvinfer1::IExecutionContext*>(ctx_);
    delete c;
  }
  delete static_cast<nvinfer1::ICudaEngine*>(engine_);
  delete static_cast<nvinfer1::IRuntime*>(runtime_);
#endif
  ctx_ = nullptr;
  engine_ = nullptr;
  runtime_ = nullptr;
  eng_ws_bytes_ = 0;
  bound_ws_ptr_ = nullptr;
  bound_ws_bytes_ = 0;
  shape_dirty_ = true;
  own_ws_.release();
  if (had_ctx) {
    SharedTrtWorkspace::instance().unregister_runner(this);
  }
}

bool TrtPlanRunner::load(const std::string& plan_path, std::string* err_out, bool alone) {
  release();
#if !GLITTER_HAS_TRT
  (void)alone;
  if (err_out) *err_out = "TensorRT disabled at compile time (GLITTER_HAS_TRT=0): " + plan_path;
  return false;
#else
  std::ifstream ifs(plan_path, std::ios::binary | std::ios::ate);
  if (!ifs) {
    if (err_out) *err_out = "failed to open TRT plan: " + plan_path;
    return false;
  }
  const std::streamsize sz = ifs.tellg();
  if (sz <= 0) {
    if (err_out) *err_out = "empty TRT plan: " + plan_path;
    return false;
  }
  std::vector<char> blob(static_cast<std::size_t>(sz));
  ifs.seekg(0, std::ios::beg);
  if (!ifs.read(blob.data(), sz)) {
    if (err_out) *err_out = "failed to read TRT plan: " + plan_path;
    return false;
  }
  ifs.close();
  (void)GlitFile::drop_page_cache(plan_path);

  auto* rt = nvinfer1::createInferRuntime(trt_logger());
  if (!rt) {
    if (err_out) *err_out = "createInferRuntime failed";
    return false;
  }
  auto* eng = rt->deserializeCudaEngine(blob.data(), blob.size());
  blob.clear();
  blob.shrink_to_fit();
  if (!eng) {
    delete rt;
    if (err_out) *err_out = "deserializeCudaEngine failed: " + plan_path;
    return false;
  }
  // Allocate ZERO private activation workspace per engine: all Glitter TRT runners share one
  // single-stream workspace bound just-in-time in `enqueue()` via `setDeviceMemoryV2()`.
  auto* ctx = eng->createExecutionContext(nvinfer1::ExecutionContextAllocationStrategy::kUSER_MANAGED);
  if (!ctx) {
    delete eng;
    delete rt;
    if (err_out) *err_out = "createExecutionContext(kUSER_MANAGED) failed: " + plan_path;
    return false;
  }
  runtime_ = rt;
  engine_ = eng;
  ctx_ = ctx;
  eng_ws_bytes_ = static_cast<std::size_t>(std::max<std::int64_t>(0, eng->getDeviceMemorySizeV2()));
  bound_ws_ptr_ = nullptr;
  bound_ws_bytes_ = 0;
  shape_dirty_ = true;
  if (alone && eng_ws_bytes_ > 0 && !own_ws_.allocate(eng_ws_bytes_, MemKind::Device)) {
    if (err_out) *err_out = "Failed allocating the TensorRT workspace of " + plan_path;
    release();
    return false;
  }
  SharedTrtWorkspace::instance().register_runner(this, alone ? 0 : eng_ws_bytes_);
  return true;
#endif
}

bool TrtPlanRunner::set_input_shape(const char* name, const std::vector<std::int64_t>& dims,
                                    std::string* err_out) {
#if !GLITTER_HAS_TRT
  (void)name;
  (void)dims;
  if (err_out) *err_out = "TensorRT disabled";
  return false;
#else
  if (!ctx_) {
    if (err_out) *err_out = "TRT context not loaded";
    return false;
  }
  auto* ctx = static_cast<nvinfer1::IExecutionContext*>(ctx_);
  nvinfer1::Dims d{};
  d.nbDims = static_cast<int32_t>(dims.size());
  for (std::size_t i = 0; i < dims.size() && i < static_cast<std::size_t>(nvinfer1::Dims::MAX_DIMS);
       ++i) {
    d.d[i] = dims[i];
  }
  if (!ctx->setInputShape(name, d)) {
    if (err_out) *err_out = std::string("TRT setInputShape failed for ") + (name ? name : "");
    return false;
  }
  shape_dirty_ = true;
  return true;
#endif
}

bool TrtPlanRunner::get_tensor_shape(const char* name, std::vector<std::int64_t>& dims_out,
                                     std::string* err_out) const {
#if !GLITTER_HAS_TRT
  (void)name;
  dims_out.clear();
  if (err_out) *err_out = "TensorRT disabled";
  return false;
#else
  if (!ctx_) {
    if (err_out) *err_out = "TRT context not loaded";
    return false;
  }
  auto* ctx = static_cast<const nvinfer1::IExecutionContext*>(ctx_);
  const nvinfer1::Dims d = ctx->getTensorShape(name);
  if (d.nbDims < 0) {
    if (err_out) *err_out = std::string("TRT getTensorShape failed for ") + (name ? name : "");
    return false;
  }
  dims_out.resize(static_cast<std::size_t>(d.nbDims));
  for (int i = 0; i < d.nbDims; ++i) dims_out[static_cast<std::size_t>(i)] = d.d[i];
  return true;
#endif
}

bool TrtPlanRunner::set_tensor(const char* name, void* dev_ptr, std::string* err_out) {
#if !GLITTER_HAS_TRT
  (void)name;
  (void)dev_ptr;
  if (err_out) *err_out = "TensorRT disabled";
  return false;
#else
  if (!ctx_) {
    if (err_out) *err_out = "TRT context not loaded";
    return false;
  }
  auto* ctx = static_cast<nvinfer1::IExecutionContext*>(ctx_);
  if (!ctx->setTensorAddress(name, dev_ptr)) {
    if (err_out) *err_out = std::string("TRT setTensorAddress failed for ") + (name ? name : "");
    return false;
  }
  return true;
#endif
}

#if GLITTER_HAS_CUDA
bool TrtPlanRunner::enqueue(cudaStream_t stream, std::string* err_out) {
#if !GLITTER_HAS_TRT
  (void)stream;
  if (err_out) *err_out = "TensorRT disabled";
  return false;
#else
  if (!ctx_) {
    if (err_out) *err_out = "TRT context not loaded";
    return false;
  }
  auto* ctx = static_cast<nvinfer1::IExecutionContext*>(ctx_);
  const std::int64_t dyn_ws_i64 = ctx->updateDeviceMemorySizeForShapes();
  const std::size_t need_ws =
      (dyn_ws_i64 > 0) ? static_cast<std::size_t>(dyn_ws_i64) : eng_ws_bytes_;
  void* ws_ptr = own_ws_.data();
  std::size_t ws_cap = own_ws_.size_bytes();
  if (!own_ws_.valid() && !SharedTrtWorkspace::instance().ensure_for_enqueue(need_ws, ws_ptr, ws_cap, err_out)) {
    return false;
  }
  if (shape_dirty_ || bound_ws_ptr_ != ws_ptr || bound_ws_bytes_ != ws_cap) {
    ctx->setDeviceMemoryV2(ws_ptr, static_cast<std::int64_t>(ws_cap));
    bound_ws_ptr_ = ws_ptr;
    bound_ws_bytes_ = ws_cap;
    shape_dirty_ = false;
  }
  if (!ctx->enqueueV3(stream)) {
    if (err_out) *err_out = "TRT enqueueV3 failed";
    return false;
  }
  return true;
#endif
}
#endif

}  // namespace glitter
