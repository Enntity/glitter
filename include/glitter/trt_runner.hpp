// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 Enntity Labs
#pragma once

#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

#if GLITTER_HAS_CUDA
#include <cuda_runtime.h>
#endif

namespace glitter {

/// Minimal native TensorRT 10.x plan runner executing directly on Glitter's single CUDA stream.
/// Useful for audio codecs, vision encoders, VAEs, and streaming conformer models.
class TrtPlanRunner {
 public:
  TrtPlanRunner() = default;
  ~TrtPlanRunner();

  TrtPlanRunner(const TrtPlanRunner&) = delete;
  TrtPlanRunner& operator=(const TrtPlanRunner&) = delete;
  TrtPlanRunner(TrtPlanRunner&& other) noexcept;
  TrtPlanRunner& operator=(TrtPlanRunner&& other) noexcept;

  [[nodiscard]] bool load(const std::string& plan_path, std::string* err_out = nullptr);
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

 private:
  void* runtime_{nullptr};
  void* engine_{nullptr};
  void* ctx_{nullptr};
};

}  // namespace glitter
