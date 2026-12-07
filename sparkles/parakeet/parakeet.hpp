#pragma once

#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

#include "glitter/cuda_ctx.hpp"
#include "glitter/format.hpp"
#include "glitter/memory.hpp"
#include "glitter/model.hpp"
#include "glitter/sparkle.hpp"
#include "glitter/trt_runner.hpp"

namespace glitter {

struct ParakeetConfig {
  int sample_rate{16000};
  int n_fft{512};
  int win_length{400};
  int hop_length{160};
  int n_mels{128};
  int enc_hidden{1024};
  int pred_hidden{640};
  int pred_layers{2};
  int joint_hidden{640};
  int vocab_size{1024};
  int blank_id{1024};
  bool blank_as_pad{true};
};

struct ParakeetProsody {
  double rms_db{-60.0};
  double peak_db{-60.0};
  double dynamic_range_db{0.0};
  double brightness_db{-12.0};
  double f0_median_hz{0.0};
  double f0_range_st{0.0};
  double f0_end_rise_st{0.0};
  double voicing_pct{0.0};
  double speech_ratio{0.0};
  double active_secs{0.0};
  double words_per_sec{0.0};
};

struct ParakeetResult {
  std::string text;
  std::vector<int> token_ids;
  double audio_secs{0.0};
  double mel_ms{0.0};
  double enc_ms{0.0};
  double rnnt_ms{0.0};
  double total_ms{0.0};
  ParakeetProsody prosody{};
};

/// Pure CPU acoustic prosody extractor (<0.5 ms on 16 kHz mono float PCM, zero external deps).
/// Overlapped with Parakeet GPU encoder execution for ~0 ms added wall-clock latency.
[[nodiscard]] ParakeetProsody analyze_speech_prosody(const float* pcm, std::size_t num_samples,
                                                     int sample_rate = 16000,
                                                     std::string_view transcript = {});

/// Native Glitter NVIDIA Parakeet 0.6B Sparkle (FastConformer TensorRT 10.x FP16 encoder
/// + pure C++ log-Mel preprocessor + 2-layer LSTM/Joint greedy RNNT decoder; ZERO Python/NeMo).
class ParakeetModelSlot final : public ModelSlot {
 public:
  ParakeetModelSlot(ModelId id, std::string name);
  ~ParakeetModelSlot() override = default;

  ParakeetModelSlot(const ParakeetModelSlot&) = delete;
  ParakeetModelSlot& operator=(const ParakeetModelSlot&) = delete;

  [[nodiscard]] bool load(const std::string& glit_path, const std::string& enc_plan_path,
                          const CudaContext& cuda, std::string* err_out = nullptr);

  /// Transcribe 16 kHz mono float32 PCM (`[-1, 1]`).
  [[nodiscard]] bool transcribe_pcm16k(const float* pcm_16k, std::size_t num_samples,
                                       const CudaContext& cuda, ParakeetResult& out,
                                       std::string* err_out = nullptr);

  [[nodiscard]] ModelId id() const noexcept override { return id_; }
  [[nodiscard]] std::string_view name() const noexcept override { return name_; }
  [[nodiscard]] ModelKind kind() const noexcept override { return ModelKind::Stt; }
  [[nodiscard]] QuantumWork peek_work(std::int64_t /*now_us*/) const noexcept override {
    return QuantumWork{};
  }
  [[nodiscard]] QuantumOutcome execute_quantum(ExecContext& /*ctx*/,
                                               const QuantumWork& /*work*/) override {
    return QuantumOutcome{};
  }
  [[nodiscard]] bool load_pack(const SparklePack& pack, SparkleRuntime& rt,
                               std::string* err_out) override;
  void unload(SparkleRuntime& rt) noexcept override;
  [[nodiscard]] bool command(std::string_view cmd, std::string_view json_args,
                             std::string* json_out, std::vector<std::byte>* bin_out,
                             std::string* err_out) override;
  [[nodiscard]] std::size_t resident_weight_bytes() const noexcept override { return weight_bytes_; }

 private:
  void compute_log_mel(const float* pcm, std::size_t n, std::vector<float>& mel_out,
                       int& n_frames_out) const;
  void decode_rnnt_greedy(const float* enc_c_t, int t_enc, std::vector<int>& toks_out,
                          std::string& text_out) const;

  ModelId id_;
  std::string name_;
  ParakeetConfig cfg_{};
  std::size_t weight_bytes_{0};
  std::vector<std::string> vocab_;

  // Host-resident tiny weights (~17 MB total: mel fb, window, 2L LSTM prednet, joint net)
  std::vector<float> mel_fb_;       // [128, 257]
  std::vector<float> mel_win_;      // [400]
  std::vector<float> dec_embed_;    // [1025, 640]
  struct LstmLayer {
    std::vector<float> w_ih;        // [4*640, 640]
    std::vector<float> w_hh;        // [4*640, 640]
    std::vector<float> b_ih;        // [4*640]
    std::vector<float> b_hh;        // [4*640]
  };
  std::vector<LstmLayer> lstm_;
  std::vector<float> j_enc_w_, j_enc_b_;    // [640, 1024], [640]
  std::vector<float> j_pred_w_, j_pred_b_;  // [640, 640], [640]
  std::vector<float> j_out_w_, j_out_b_;    // [1025, 640], [1025]

  // GPU FastConformer TensorRT plan + persistent I/O slab (up to 30s = 3001 mel frames)
  static constexpr int kMaxMelFrames = 3001;
  static constexpr int kMaxEncFrames = 512;
  TrtPlanRunner enc_trt_;
  MemorySlab io_slab_;
  float* mel_dev_{nullptr};
  std::int64_t* len_dev_{nullptr};
  float* enc_out_dev_{nullptr};
  std::int64_t* enc_len_dev_{nullptr};

  const CudaContext* cuda_ref_{nullptr};
  TensorBus* bus_ref_{nullptr};
  ParakeetResult last_res_{};
};

}  // namespace glitter
