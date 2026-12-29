#pragma once

#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

#include "glitter/memory.hpp"

#if GLITTER_HAS_CUDA
#include <cuda_runtime.h>
#endif

namespace glitter {

/// Minimal native TensorRT 10.x plan runner executing directly on Glitter's single CUDA stream.
/// Used for Fish DAC 44.1 kHz, Wav2Vec2 FP16, Causal LTX-VAE, and Parakeet FastConformer.
class TrtPlanRunner {
 public:
  TrtPlanRunner() = default;
  ~TrtPlanRunner();

  TrtPlanRunner(const TrtPlanRunner&) = delete;
  TrtPlanRunner& operator=(const TrtPlanRunner&) = delete;
  TrtPlanRunner(TrtPlanRunner&& other) noexcept;
  TrtPlanRunner& operator=(TrtPlanRunner&& other) noexcept;

  /// `alone`: with a workspace of its own, for a plan that runs beside the others, on another stream.
  [[nodiscard]] bool load(const std::string& plan_path, std::string* err_out = nullptr, bool alone = false);
  [[nodiscard]] bool set_input_shape(const char* name, const std::vector<std::int64_t>& dims,
                                     std::string* err_out = nullptr);
  [[nodiscard]] bool get_tensor_shape(const char* name, std::vector<std::int64_t>& dims_out,
                                      std::string* err_out = nullptr) const;
  [[nodiscard]] bool set_tensor(const char* name, void* dev_ptr, std::string* err_out = nullptr);
#if GLITTER_HAS_CUDA
  [[nodiscard]] bool enqueue(cudaStream_t stream, std::string* err_out = nullptr);
#endif
  void release() noexcept;
  [[nodiscard]] bool valid() const noexcept { return ctx_ != nullptr; }
  [[nodiscard]] std::size_t declared_workspace_bytes() const noexcept { return eng_ws_bytes_; }
  [[nodiscard]] static std::size_t shared_workspace_bytes() noexcept;

 private:
  void* runtime_{nullptr};
  void* engine_{nullptr};
  void* ctx_{nullptr};
  std::size_t eng_ws_bytes_{0};
  void* bound_ws_ptr_{nullptr};
  std::size_t bound_ws_bytes_{0};
  bool shape_dirty_{true};
  MemorySlab own_ws_;  // empty: the shared one
};

}  // namespace glitter
