// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 Enntity Labs
#include "glitter/trt_runner.hpp"

#include <fstream>
#include <utility>
#include <vector>

#if GLITTER_HAS_TRT
#include <NvInfer.h>
#include <cstdio>
#endif

namespace glitter {

#if GLITTER_HAS_TRT
namespace {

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

}  // namespace
#endif

TrtPlanRunner::~TrtPlanRunner() { release(); }

TrtPlanRunner::TrtPlanRunner(TrtPlanRunner&& other) noexcept
    : runtime_(std::exchange(other.runtime_, nullptr)),
      engine_(std::exchange(other.engine_, nullptr)),
      ctx_(std::exchange(other.ctx_, nullptr)) {}

TrtPlanRunner& TrtPlanRunner::operator=(TrtPlanRunner&& other) noexcept {
  if (this != &other) {
    release();
    runtime_ = std::exchange(other.runtime_, nullptr);
    engine_ = std::exchange(other.engine_, nullptr);
    ctx_ = std::exchange(other.ctx_, nullptr);
  }
  return *this;
}

void TrtPlanRunner::release() noexcept {
#if GLITTER_HAS_TRT
  delete static_cast<nvinfer1::IExecutionContext*>(ctx_);
  delete static_cast<nvinfer1::ICudaEngine*>(engine_);
  delete static_cast<nvinfer1::IRuntime*>(runtime_);
#endif
  ctx_ = nullptr;
  engine_ = nullptr;
  runtime_ = nullptr;
}

bool TrtPlanRunner::load(const std::string& plan_path, std::string* err_out) {
  release();
#if !GLITTER_HAS_TRT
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

  auto* rt = nvinfer1::createInferRuntime(trt_logger());
  if (!rt) {
    if (err_out) *err_out = "createInferRuntime failed";
    return false;
  }
  auto* eng = rt->deserializeCudaEngine(blob.data(), blob.size());
  if (!eng) {
    delete rt;
    if (err_out) *err_out = "deserializeCudaEngine failed: " + plan_path;
    return false;
  }
  auto* ctx = eng->createExecutionContext();
  if (!ctx) {
    delete eng;
    delete rt;
    if (err_out) *err_out = "createExecutionContext failed: " + plan_path;
    return false;
  }
  runtime_ = rt;
  engine_ = eng;
  ctx_ = ctx;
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
  if (!ctx->enqueueV3(stream)) {
    if (err_out) *err_out = "TRT enqueueV3 failed";
    return false;
  }
  return true;
#endif
}
#endif

}  // namespace glitter
