#pragma once

#include <array>
#include <cstddef>
#include <cstdint>
#include <string>
#include <string_view>
#include <vector>

#include "glitter/bpe_tokenizer.hpp"
#include "glitter/cuda_ctx.hpp"
#include "glitter/format.hpp"
#include "glitter/memory.hpp"
#include "glitter/model.hpp"
#include "glitter/sparkle.hpp"
#include "glitter/trt_runner.hpp"

namespace glitter {

struct QwenImage21Timings {
  double stage1_load_ms{0.0};
  double stage1_vit_ms{0.0};
  double stage1_llm_ms{0.0};
  double stage2_vae_enc_ms{0.0};
  double stage2_load_ms{0.0};
  double stage2_dit_ms{0.0};
  double stage3_vae_dec_ms{0.0};
  double total_ms{0.0};
  std::size_t peak_gpu_bytes{0};
};

struct QwenImage21Request {
  std::string prompt;
  std::vector<std::vector<std::uint8_t>> ref_rgba;  // Optional 0..16 reference images (RGBA8)
  std::vector<int> ref_w;
  std::vector<int> ref_h;
  int width{512};
  int height{512};
  int ref_resolution{0};  // 0 => match width/height; >0 => area-preserve aspect ratio (multiples of 32)
  int steps{8};
  std::uint64_t seed{42};
};

/// Native SM121 C++/CUDA Sparkle for `Qwen-Image-2.1-Turbo-NVFP4` (Text-to-Image & Multi-Ref Edit).
///
/// Designed for strict two-stage sequential NVMe streaming (`~8.0 GiB` peak, `0 GiB` steady-state):
///   - Stage 1: Streams `qwen_image_enc_nvfp4.glit` (7.53 GiB Qwen3-VL-8B ViT + 36L LLM) -> encodes
///              reference image(s) + prompt -> frees Stage 1 slab immediately.
///   - Stage 2a: Loads TRT RGBA VAE encoder -> encodes reference image(s) -> frees VAE encoder.
///   - Stage 2b: Streams `qwen_image_dit_nvfp4.glit` (5.30 GiB 32L DiT) -> 8-step Euler CFG=1 with
///               Step-0 prefix KV cache + Steps 1..7 target-only fast pass -> frees Stage 2b slab.
///   - Stage 3: Loads TRT RGBA VAE decoder -> decodes RGBA image -> frees VAE decoder.
///
/// Optional `keep_resident=true` skips NVMe reload between back-to-back calls when RAM permits.
class QwenImage21ModelSlot final : public ModelSlot {
 public:
  QwenImage21ModelSlot(ModelId id, std::string name);
  ~QwenImage21ModelSlot() override;

  [[nodiscard]] ModelId id() const noexcept override { return id_; }
  [[nodiscard]] std::string_view name() const noexcept override { return name_; }
  [[nodiscard]] ModelKind kind() const noexcept override { return ModelKind::Custom; }
  [[nodiscard]] std::size_t resident_weight_bytes() const noexcept override {
    return resident_bytes_;
  }

  [[nodiscard]] QuantumWork peek_work(std::int64_t) const noexcept override { return {}; }
  [[nodiscard]] QuantumOutcome execute_quantum(ExecContext&, const QuantumWork&) override {
    return {0, 0, true};
  }

  [[nodiscard]] bool load_pack(const SparklePack& pack, SparkleRuntime& rt,
                               std::string* err_out = nullptr) override;
  void unload(SparkleRuntime& rt) noexcept override;
  [[nodiscard]] bool command(std::string_view cmd, std::string_view json_args,
                             std::string* json_out, std::vector<std::byte>* bin_out,
                             std::string* err_out = nullptr) override;

  /// Execute T2I or Multi-Ref Image Editing end-to-end, producing RGBA8 `[out_h, out_w, 4]`.
  [[nodiscard]] bool run(const QwenImage21Request& req, std::vector<std::uint8_t>& out_rgba,
                         int& out_w, int& out_h, QwenImage21Timings* timings_out = nullptr,
                         std::string* err_out = nullptr);

  // Pure CPU helpers (unit-testable on host-only macOS!)
  static std::vector<float> turbo_sigmas(int steps);
  static void compute_edit_resize(int orig_w, int orig_h, int resolution, int& out_w, int& out_h);
  static void resize_rgba_bilinear(const std::uint8_t* src, int sw, int sh, int dw, int dh,
                                   std::vector<std::uint8_t>& dst);
  static void build_dit_rope_3d_interleaved(const std::vector<std::array<float, 3>>& ids,
                                            std::vector<float>& cos_half_out,
                                            std::vector<float>& sin_half_out);
  static void build_qwen3vl_mrope_interleaved(const std::vector<std::array<float, 3>>& pos_ids,
                                              float theta, std::vector<float>& cos_half_out,
                                              std::vector<float>& sin_half_out);
  static bool encode_png_rgba(const std::uint8_t* rgba, int w, int h, bool strip_alpha_if_opaque,
                              std::vector<std::uint8_t>& png_out, std::string* err_out = nullptr);
  static bool decode_image_file_rgba(const std::string& path, std::vector<std::uint8_t>& rgba_out,
                                     int& w_out, int& h_out, std::string* err_out = nullptr);
  static bool decode_image_bytes_rgba(const std::uint8_t* data, std::size_t len,
                                      std::vector<std::uint8_t>& rgba_out, int& w_out, int& h_out,
                                      std::string* err_out = nullptr);

 private:
  struct MixedLin {
    const void* w{nullptr};
    const std::uint8_t* sf{nullptr};  // Pre-swizzled 128x4 UE4M3 if is_nvfp4
    const void* b{nullptr};
    float scale2{1.0f};
    int n{0};
    int k{0};
    bool is_nvfp4{false};
  };

#if GLITTER_HAS_CUDA
  bool run_mixed_lin(const void* in_bf16, const std::uint8_t* pre_fp4, const std::uint8_t* pre_sf,
                     const MixedLin& l, void* out_bf16, int m, std::uint8_t* tmp_fp4,
                     std::uint8_t* tmp_sf, cudaStream_t stream);

  /// Let whoever has waited go first. Called often enough that nobody waits long: what is already under way
  /// cannot be taken back, so there must be little of it.
  bool give_way(std::string* err_out);

  /// `height` x `width` latents to a picture. At once it holds the GPU for seconds, so on a call it goes piece by piece.
  bool decode(TrtPlanRunner& plan, float* latent, float* image, int height, int width, std::string* err_out);

  // Stage 1: Qwen3-VL-8B ViT + 36L LLM -> filtered context [S_ctx, 4096] BF16 on host + image_slots
  bool run_stage1_encoder(const QwenImage21Request& req,
                          const std::vector<std::vector<std::uint8_t>>& resized_refs,
                          const std::vector<int>& rw, const std::vector<int>& rh,
                          std::vector<std::uint16_t>& ctx_bf16_host, int& s_ctx_out,
                          std::vector<int>& image_slots_out, QwenImage21Timings& tm,
                          std::string* err_out);

  // Stage 2a: TRT RGBA VAE encode for 0..N reference images -> normalized tokens on host
  bool run_stage2a_vae_encode(const std::vector<std::vector<std::uint8_t>>& resized_refs,
                              const std::vector<int>& rw, const std::vector<int>& rh,
                              std::vector<std::vector<std::uint16_t>>& ref_lat_toks_host,
                              QwenImage21Timings& tm, std::string* err_out);

  // Stage 2b: 32L Qwen-Image-2.1-Turbo DiT (Euler CFG=1, Step 0 prefix KV cache!)
  bool run_stage2b_dit(const std::vector<std::uint16_t>& ctx_bf16_host, int s_ctx,
                       const std::vector<std::vector<std::uint16_t>>& ref_lat_toks_host,
                       const std::vector<int>& rw, const std::vector<int>& rh,
                       const std::vector<int>& image_slots, int tgt_w, int tgt_h,
                       std::uint64_t seed, int steps, std::vector<float>& denoised_z_chw_host,
                       QwenImage21Timings& tm, std::string* err_out);

  // Stage 3: TRT RGBA VAE decode -> RGBA8 [H, W, 4]
  bool run_stage3_vae_decode(const std::vector<float>& denoised_z_chw_host, int tgt_w, int tgt_h,
                             std::vector<std::uint8_t>& out_rgba, QwenImage21Timings& tm,
                             std::string* err_out);
#endif

  ModelId id_{kInvalidModelId};
  std::string name_;
  CudaContext* cuda_ref_{nullptr};
  const GpuYieldHook* gpu_yield_{nullptr};

  std::string dit_glit_path_;
  std::string enc_glit_path_;
  std::string vae_enc_plan_path_;
  std::string vae_dec_plan_path_;
  std::string tokenizer_path_;

  bool staged_nvme_{true};
  int default_res_{512};
  int default_steps_{8};
  std::size_t resident_bytes_{0};
  int runs_completed_{0};
  QwenImage21Timings last_timings_{};

  BpeTokenizer tok_;
  GlitFile dit_glit_;
  GlitFile enc_glit_;

  // Optional resident weight slabs when `staged_nvme_ == false`
  MemorySlab resident_enc_slab_;
  MemorySlab resident_dit_slab_;
  // Taking or giving back memory stops everybody's work on the GPU, at worst for seconds. A resident model keeps
  // what a picture needed for the next one: `side_` for what is still there while a stage uses `work_`.
  MemorySlab work_, side_;
  /// What the painting itself takes, for pictures of so many latents, those of its references and words included.
  [[nodiscard]] static std::size_t dit_work_bytes(int tgt_n, int total_len, int s_ctx);
  TrtPlanRunner resident_vae_enc_, resident_vae_dec_;
};

}  // namespace glitter
