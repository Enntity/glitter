// Offline LTX-2.5 guided rendering. Studio owns model verification and preprocessing.
#include "ltx23.hpp"
#include <algorithm>
#include <cmath>
#include <cublas_v2.h>
#include <cuda_bf16.h>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <stdexcept>

using BF = __nv_bfloat16;
using U = std::uint8_t;
namespace fs = std::filesystem;
void unpack_motion(const U*, const U*, BF*, int, int, cudaStream_t);

namespace glitter {
namespace {
void require(bool ok, const std::string& message) {
  if (!ok)
    throw std::runtime_error(message);
}
void check(cudaError_t status) {
  if (status != cudaSuccess)
    throw std::runtime_error(cudaGetErrorString(status));
}
void check(cublasStatus_t status) {
  require(status == CUBLAS_STATUS_SUCCESS, "cuBLAS failure " + std::to_string(status));
}
std::vector<U> read_exact(const fs::path& path, size_t bytes) {
  require(fs::file_size(path) == bytes, "Unexpected file size: " + path.string());
  std::vector<U> data(bytes);
  std::ifstream f(path, std::ios::binary);
  f.read(reinterpret_cast<char*>(data.data()), bytes);
  require(f.good(), path.string());
  return data;
}

struct DeviceBuffer {
  BF* data = nullptr;
  explicit DeviceBuffer(size_t elements) { check(cudaMalloc(&data, elements * sizeof(BF))); }
  ~DeviceBuffer() { cudaFree(data); }
  DeviceBuffer(const DeviceBuffer&) = delete;
  DeviceBuffer& operator=(const DeviceBuffer&) = delete;
};

// Apply B(Ax) after each targeted base GEMM. Use the same quantized input
// and keep the base weights intact. Q/K/V share a strided destination.
class UnionAdapter final : public MotionGuide {
  static constexpr int rank = 64, blocks = 48, width = 4096;
  static constexpr size_t count = blocks * (8 * 2 + 2 * 5) * width * rank;
  struct Pair {
    BF *a, *b;
    int k, n;
  };
  using Projections = std::vector<Pair>;
  std::unordered_map<std::string, Projections> table;
  std::unordered_map<const void*, Projections> refs;
  DeviceBuffer weights{count}, x{5120 * 16384}, tmp{5120 * rank};
  cublasHandle_t h{};

public:
  explicit UnionAdapter(const fs::path& path) {
    require(fs::file_size(path) == count * sizeof(BF), "Unexpected Union adapter size");
    std::ifstream input(path, std::ios::binary);
    size_t cursor = 0;
    auto take = [&](size_t dim) {
      const size_t elements = dim * rank;
      require(cursor + elements <= count, "Adapter overflow");
      BF* p = weights.data + cursor;
      cursor += elements;
      std::vector<char> buf(elements * sizeof(BF));
      input.read(buf.data(), buf.size());
      require(input.good(), "Truncated adapter");
      check(cudaMemcpy(p, buf.data(), buf.size(), cudaMemcpyHostToDevice));
      return p;
    };
    for (int i = 0; i < blocks; ++i) {
      for (std::string name : {"v1.qkv", "v1.qkv", "v1.qkv", "v1.o", "v2.q", "v2.k", "v2.v", "v2.o",
                               "vff.0", "vff.2"}) {
        int k = name == "vff.2" ? 4 * width : width, n = name == "vff.0" ? 4 * width : width;
        table["b" + std::to_string(i) + "." + name].push_back({take(k), take(n), k, n});
      }
    }
    require(cursor == count, "Incomplete adapter");
    check(cublasCreate(&h));
  }
  ~UnionAdapter() override { cublasDestroy(h); }
  void bind(const std::string& key, const void* w, int k, int n) override {
    auto it = table.find(key);
    if (it == table.end())
      return;
    int sum = 0;
    for (const auto& d : it->second) {
      require(d.k == k, key);
      sum += d.n;
    }
    require(sum == n && w, key);
    refs.emplace(w, it->second);
  }
  bool ready() const { return refs.size() == blocks * 8; }
  bool apply(const U* packed, const U* sf, const void* w, void* y, int m, int k, int n,
             cudaStream_t stream) override {
    auto it = refs.find(w);
    if (it == refs.end())
      return true;
    if (m <= 0 || m > 5120 || k != it->second.front().k || k > 16384 || k % 256)
      return false;
    check(cublasSetStream(h, stream));
    unpack_motion(packed, sf, x.data, m, k, stream);
    check(cudaPeekAtLastError());
    const float one = 1.f, zero = 0.f;
    int offset = 0;
    for (const auto& d : it->second) {
      require(offset + d.n <= n, "Invalid output stride");
      check(cublasGemmEx(h, CUBLAS_OP_T, CUBLAS_OP_N, rank, m, k, &one, d.a, CUDA_R_16BF, k, x.data,
                         CUDA_R_16BF, k, &zero, tmp.data, CUDA_R_16BF, rank, CUBLAS_COMPUTE_32F,
                         CUBLAS_GEMM_DEFAULT_TENSOR_OP));
      check(cublasGemmEx(h, CUBLAS_OP_T, CUBLAS_OP_N, d.n, m, rank, &one, d.b, CUDA_R_16BF, rank,
                         tmp.data, CUDA_R_16BF, rank, &one, static_cast<BF*>(y) + offset,
                         CUDA_R_16BF, n, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP));
      offset += d.n;
    }
    return offset == n;
  }
};
} // namespace

class GuidedRenderer {
public:
  // One still through the same 512px LTX codec. No diffusion, guide,
  // prompt, H.264 preconditioning or transformer allocation.
  static void reference(const fs::path& pack, const fs::path& work) {
    constexpr int hw = 512 * 512;
    auto pixels = read_exact(work / "portrait.rgb", 3 * hw);
    std::vector<float> rgb(3 * hw);
    for (int ch = 0; ch < 3; ++ch)
      for (int i = 0; i < hw; ++i)
        rgb[ch * hw + i] = pixels[3 * i + ch] / 127.5f - 1.f;
    CudaContext cuda;
    std::string err;
    require(cuda.init(0, &err), err);
    TrtPlanRunner enc, dec;
    require(enc.load(pack / "ltx23_vae_enc_512x512_bf16.plan", &err), err);
    require(dec.load(pack / "ltx23_vae_dec_512x512_fp8_bf16_t16.plan", &err), err);
    const std::vector<std::int64_t> image{1, 3, 1, 512, 512}, latent{1, 128, 1, 16, 16};
    require(enc.set_input_shape("rgb", image, &err), err);
    require(dec.set_input_shape("latents", latent, &err), err);
    std::vector<std::int64_t> dims;
    require(enc.get_tensor_shape("latents", dims) && dims == latent, "Unexpected encoded shape");
    require(dec.get_tensor_shape("rgb", dims) && dims == image, "Unexpected decoded shape");
    constexpr auto words = sizeof(float) / sizeof(BF);
    DeviceBuffer image_dev(rgb.size() * words), code_dev(128 * 16 * 16 * words);
    require(enc.set_tensor("rgb", image_dev.data, &err) &&
                enc.set_tensor("latents", code_dev.data, &err) &&
                dec.set_tensor("latents", code_dev.data, &err) &&
                dec.set_tensor("rgb", image_dev.data, &err), err);
    auto stream = cuda.stream();
    check(cudaMemcpyAsync(image_dev.data, rgb.data(), rgb.size() * sizeof(float),
                          cudaMemcpyHostToDevice, stream));
    require(enc.enqueue(stream, &err) && dec.enqueue(stream, &err), err);
    check(cudaMemcpyAsync(rgb.data(), image_dev.data, rgb.size() * sizeof(float),
                          cudaMemcpyDeviceToHost, stream));
    check(cudaStreamSynchronize(stream));
    for (int ch = 0; ch < 3; ++ch)
      for (int i = 0; i < hw; ++i) {
        const float v = rgb[ch * hw + i];
        require(std::isfinite(v), "Invalid VAE reconstruction");
        pixels[3 * i + ch] = static_cast<U>(std::clamp((v + 1.f) * 127.5f, 0.f, 255.f) + .5f);
      }
    std::ofstream f(work / "reference.rgb", std::ios::binary);
    f.write(reinterpret_cast<const char*>(pixels.data()), pixels.size());
    f.close();
    require(f.good(), "Writing VAE reference");
  }

  static void run(const fs::path& pack, const fs::path& work, unsigned seed, bool idle, int count,
                  char** names) {
    CudaContext cuda;
    std::string err;
    require(cuda.init(0, &err), err);
    WeightArena arena;
    require(arena.init(13ull << 30, MemKind::Device), "Insufficient device memory");
    UnionAdapter adapter(work / "union.bin");
    Ltx23ModelSlot net(1, "guided");
    net.motion_guide_ = &adapter;
    net.cuda_ref_ = &cuda;
    auto& r = net.rcfg_;
    const int frames = idle ? 16 : 12;
    const int prefix = frames / 4;
    adapter.prefix = prefix;
    r.t_lat = frames + prefix;
    r.carry_lat = prefix + 1;
    r.ref_kv_sink = false;
    r.kv_carry_from_step = 0;
    r.max_ctx = 1024;
    r.num_steps = 8;
    r.adaptive_steps = false;
    r.v2a_steps = 1;
    r.ancestral_eta = 1;
    r.use_fp8_attn = false;
    r.carry_anchor_alpha = 0;
    require(net.load(pack / "ltx25_nvfp4.glit", work / (idle ? "idle.glit" : "prompt.glit"),
                     pack / "ltx23_vae_dec_512x512_fp8_bf16_t16.plan",
                     pack / "ltx23_vae_enc_512x512_bf16.plan", pack / "ltx23_audio_enc_bf16.plan",
                     arena, cuda, &err),
            err);
    require(adapter.ready() && net.cfg_.is_ltx25 && net.use_cublaslt_nvfp4_,
            "Expected LTX-2.5 NVFP4 with all Union projections");
    auto home = read_exact(work / "home.raw", 512 * 512 * 3);
    require(net.set_reference_rgb24(home.data(), 512, 512, cuda, &err), err);
    // Each four 8x8 guide planes occupy one full-resolution plane. The
    // last clean plane contains the portrait. Only decode the target.
    constexpr size_t plane = 256 * 128 * sizeof(BF);
    for (int j = 0; j < count; j++) {
      std::string name = names[j];
      require(!name.empty() && name.find_first_not_of("abcdefghijklmnopqrstuvwxyz0123456789-_") ==
                                   std::string::npos,
              "Invalid motion ID");
      auto g = read_exact(work / (name + ".latent"), prefix * plane);
      auto* carry = static_cast<U*>(net.v_carry_seq_);
      check(cudaMemcpy(carry, g.data(), g.size(), cudaMemcpyHostToDevice));
      check(cudaMemcpy(carry + g.size(), net.v_ref_seq_, plane, cudaMemcpyDeviceToDevice));
      net.carry_valid_lat_ = prefix + 1;
      net.has_carry_latent_ = true;
      net.has_carry_anchor_ = false;
      std::vector<float> pcm(
          std::llround((1 + 8 * (frames - 1)) / double(net.cfg_.fps) * net.cfg_.audio_sr), 0);
      std::vector<U> out;
      std::cerr << "Rendering " << name << "\n";
      require(net.render_chunk(pcm.data(), nullptr, pcm.size(), net.cfg_.audio_sr, false, seed,
                               cuda, out, nullptr, &err),
              err);
      require(cuda.sync() && out.size() == size_t(1 + 8 * (frames - 1)) * 512 * 512 * 3 &&
                  net.cur_n_clean_ == (prefix + 1) * 256,
              "Guided rendering failed");
      std::ofstream f(work / (name + ".rgb"), std::ios::binary);
      f.write(reinterpret_cast<char*>(out.data()), out.size());
      f.close();
      require(f.good(), "Writing " + name);
    }
  }
};
} // namespace glitter
int main(int argc, char** argv) {
  try {
    if (argc == 4 && std::string(argv[3]) == "reference") {
      glitter::GuidedRenderer::reference(argv[1], argv[2]);
      return 0;
    }
    if (argc < 6 || (std::string(argv[4]) != "idle" && std::string(argv[4]) != "gesture"))
      throw std::runtime_error(
          "usage: glitter-guided-motion PACK WORK reference | SEED idle|gesture MOTION...");
    glitter::GuidedRenderer::run(argv[1], argv[2], std::stoul(argv[3]),
                                 std::string(argv[4]) == "idle", argc - 5, argv + 5);
    return 0;
  } catch (const std::exception& e) {
    std::cerr << "glitter-guided-motion: " << e.what() << "\n";
    return 1;
  }
}
