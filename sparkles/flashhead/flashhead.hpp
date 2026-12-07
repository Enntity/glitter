#pragma once

#include <array>
#include <chrono>
#include <cstdint>
#include <deque>
#include <string>
#include <vector>

#include "glitter/cuda_ctx.hpp"
#include "glitter/format.hpp"
#include "glitter/memory.hpp"
#include "glitter/model.hpp"
#include "glitter/sparkle.hpp"
#include "glitter/trt_runner.hpp"
#include "wander_bank.hpp"

namespace glitter {

inline constexpr double kVideoChunkMs = 960.0;  // 24 frames @ 25 fps
inline constexpr int kWav2VecSamples = 32000;   // 2.0s @ 16 kHz
inline constexpr int kDitGridF = 5;
inline constexpr int kDitGridH = 16;
inline constexpr int kDitGridW = 16;
inline constexpr int kDitSeqLen = kDitGridF * kDitGridH * kDitGridW;  // 1280
inline constexpr int kDitAudioCtxPerFrame = 32;
inline constexpr int kDitAudioCtxTotal = kDitGridF * kDitAudioCtxPerFrame;  // 160
inline constexpr std::array<float, 5> kModelLiteTimesteps = {1000.0f, 937.5f, 833.3333f, 625.0f,
                                                             0.0f};

struct FlashHeadConfig {
  int dim{1536};
  int ffn_dim{8960};
  int freq_dim{256};
  int in_dim{256};
  int out_dim{128};
  int num_heads{12};
  int num_layers{30};
  float eps{1e-6f};
  bool is_nvfp4{false};
};

struct VideoChunkTimings {
  double wav2vec_ms{0.0};
  double audio_proj_ms{0.0};
  double dit_4step_ms{0.0};
  double vae_decode_ms{0.0};
  double total_ms{0.0};
  bool is_idle_wander{false};
};

/// Native Glitter SoulX-FlashHead 1.3B (BF16 / SM121 CUTLASS NVFP4) + Wav2Vec2 TRT +
/// Causal LTX-VAE (24f Dec + GPU CIE Lab + 9f Enc) + Kling Wander Bank ModelSlot.
///
/// Shares Glitter's WeightArena and primary CUDA stream with Drama 3!
class FlashHeadModelSlot final : public ModelSlot {
 public:
  FlashHeadModelSlot(ModelId id, std::string name);
  ~FlashHeadModelSlot() override = default;

  FlashHeadModelSlot(const FlashHeadModelSlot&) = delete;
  FlashHeadModelSlot& operator=(const FlashHeadModelSlot&) = delete;

  [[nodiscard]] bool load(const std::string& glit_path, const std::string& wav2vec_plan,
                          const std::string& vae_dec_plan, const std::string& vae_enc9_plan,
                          WeightArena& arena, const CudaContext& cuda,
                          std::string* err_out = nullptr);

  /// Decode a 5-latent `[128, 5, 16, 16]` BF16 Kling Wander Bank chunk via TRT LTX-VAE (0% DiT!).
  [[nodiscard]] bool decode_wander_chunk_rgb(const std::vector<std::uint16_t>& latents_bf16,
                                             const CudaContext& cuda,
                                             std::vector<std::uint8_t>& rgb_out,
                                             double* vae_ms_out = nullptr,
                                             std::string* err_out = nullptr);

  /// Stage 1 of speech video chunk: Wav2Vec2 TRT + GPU window pack + AudioProj + 30-block cross K/V.
  [[nodiscard]] bool begin_speech_chunk(const float* audio_2s_16k,
                                        const std::vector<std::uint16_t>& ref_anchor_bf16,
                                        const std::vector<std::uint16_t>& motion_prefix_bf16,
                                        const CudaContext& cuda, double* w2v_ms_out = nullptr,
                                        double* proj_ms_out = nullptr,
                                        std::string* err_out = nullptr);

  /// Stage 2 of speech video chunk: Execute ONE of 4 distilled DiT steps + GPU noise + Euler update.
  [[nodiscard]] bool run_dit_step(int step_idx, const CudaContext& cuda, double* step_ms_out = nullptr,
                                  std::string* err_out = nullptr);

  /// Stage 3 of speech video chunk: TRT LTX-VAE 24f decode + GPU CIE Lab lock (+ optional TRT 9f motion enc).
  [[nodiscard]] bool finish_speech_chunk_rgb(const float* color_lab_opt, const CudaContext& cuda,
                                             std::vector<std::uint8_t>& rgb_out,
                                             std::vector<std::uint16_t>& next_motion_out,
                                             double* vae_ms_out = nullptr,
                                             std::string* err_out = nullptr,
                                             bool defer_enc9 = false);

  /// Convenience full speech chunk (begin + 4 DiT steps + finish).
  [[nodiscard]] bool render_speech_chunk(const float* audio_2s_16k,
                                         const std::vector<std::uint16_t>& ref_anchor_bf16,
                                         const std::vector<std::uint16_t>& motion_prefix_bf16,
                                         const float* color_lab_opt, const CudaContext& cuda,
                                         std::vector<std::uint8_t>& rgb_out,
                                         std::vector<std::uint16_t>& next_motion_out,
                                         VideoChunkTimings* timings_out = nullptr,
                                         std::string* err_out = nullptr);

  /// Encode exact 9-frame RGB history `[9, 512, 512, 3]` into `[1f, 8f]` causal motion_prefix via
  /// TRT LTX-VAE (~4 ms) so speech/bridge transitions continue pixel-exactly from the last displayed frame.
  [[nodiscard]] bool sync_motion_prefix_from_rgb9(const std::uint8_t* rgb_9f,
                                                  const CudaContext& cuda,
                                                  std::string* err_out = nullptr);

  /// Encode a single `[512, 512, 3]` RGB portrait into a `[16, 5, 64, 64]` BF16 still-anchor
  /// latent via TRT `ltx_vae_enc9` (~4 ms, zero PyTorch required for cold-start Avatar Studio).
  [[nodiscard]] bool encode_still_anchor_rgb512(const std::uint8_t* rgb_512,
                                                const CudaContext& cuda,
                                                std::vector<std::uint16_t>& anchor_bf16_out,
                                                double* ms_out = nullptr,
                                                std::string* err_out = nullptr);

  /// Whether a smooth FlashHead DiT transition chunk is needed before the next idle clip
  /// (either a cross-anchor mood change like warm -> angry, or bridging mid-base-idle to home
  /// for a queued action gesture). Never preempts an active one-shot gesture clip mid-flight.
  [[nodiscard]] bool wants_base_idle_bridge() const noexcept;
  [[nodiscard]] std::string desired_next_idle_anchor() const;

  // Unified micro-quantum scheduler interface (preemptible between every DiT step & VAE decode!)
  void attach_wander_bank(const WanderBank* bank, std::string mood = "neutral");
  void queue_speech_chunk(std::vector<float> audio_2s_16k);
  void request_settle_chunk();
  void request_idle_chunk();
  void enqueue_gesture(std::string gesture);
  void consume_video_frames(int n) noexcept {
    buffered_video_frames_ = std::max(0, buffered_video_frames_ - n);
  }
  [[nodiscard]] int buffered_video_frames() const noexcept { return buffered_video_frames_; }
  [[nodiscard]] bool has_pending_work() const noexcept {
    return stage_ != Stage::Idle || !pending_speech_audio_.empty() || pending_settle_chunks_ > 0 ||
           pending_idle_chunks_ > 0;
  }
  [[nodiscard]] const std::deque<std::vector<std::uint8_t>>& rendered_chunks() const noexcept {
    return rendered_chunks_;
  }
  [[nodiscard]] const std::deque<VideoChunkTimings>& chunk_timings() const noexcept {
    return chunk_timings_;
  }

  [[nodiscard]] ModelId id() const noexcept override { return id_; }
  [[nodiscard]] std::string_view name() const noexcept override { return name_; }
  [[nodiscard]] ModelKind kind() const noexcept override { return ModelKind::VideoDit; }
  [[nodiscard]] QuantumWork peek_work(std::int64_t now_us) const noexcept override;
  [[nodiscard]] QuantumOutcome execute_quantum(ExecContext& ctx, const QuantumWork& work) override;
  [[nodiscard]] bool load_pack(const SparklePack& pack, SparkleRuntime& rt,
                               std::string* err_out) override;
  void unload(SparkleRuntime& rt) noexcept override;
  [[nodiscard]] bool command(std::string_view cmd, std::string_view json_args,
                             std::string* json_out, std::vector<std::byte>* bin_out,
                             std::string* err_out) override;
  [[nodiscard]] std::size_t resident_weight_bytes() const noexcept override {
    return weight_bytes_;
  }

  [[nodiscard]] const FlashHeadConfig& config() const noexcept { return cfg_; }
  [[nodiscard]] std::size_t weight_bytes() const noexcept { return weight_bytes_; }
  [[nodiscard]] bool graph_captured() const noexcept { return graph_captured_; }

 private:
  enum class Stage : std::uint8_t { Idle = 0, SpeechDit = 1, SpeechVae = 2 };

  struct Bf16Lin {
    const void* w{nullptr};
    const void* b{nullptr};
    int n{0};
    int k{0};
  };
  struct DitLin {
    bool is_nvfp4{false};
    const void* w{nullptr};           // BF16 [n, k] or NVFP4 packed [n, k/2]
    const std::uint8_t* sfb{nullptr}; // Pre-swizzled CUTLASS SFB scales (nvfp4 only)
    float s2{1.0f};
    const void* b{nullptr};           // BF16 [n]
    int n{0};
    int k{0};
  };
  struct BlockW {
    const void* mod{nullptr};
    DitLin sqkv, so, cq, ck, cv, co, f0, f2;
    const void* sqn{nullptr};
    const void* skn{nullptr};
    const void* n3w{nullptr};
    const void* n3b{nullptr};
    const void* cqn{nullptr};
    const void* ckn{nullptr};
  };

#if GLITTER_HAS_CUDA
  bool run_bf16_linear(const void* in, const Bf16Lin& l, void* dst, int m, int act_mode,
                       cudaStream_t stream);
  bool run_dit_linear(const void* in, const DitLin& l, void* dst, int m, int act_mode,
                      int resid_mode, const void* block_mod, int gate_slot, cudaStream_t stream);
  bool precompute_cross_kv(cudaStream_t stream);
  bool run_dit_step_body(cudaStream_t stream);
  bool decode_gpu_latent_rgb(const void* lat_bf16, const float* color_lab_opt,
                             std::vector<std::uint8_t>& rgb_out, cudaStream_t stream,
                             void* tail9_fp16_opt = nullptr);
#endif

  ModelId id_;
  std::string name_;
  FlashHeadConfig cfg_{};
  std::size_t weight_bytes_{0};
  bool graph_captured_{false};
#if GLITTER_HAS_CUDA
  bool graph_warmed_{false};
  bool use_cublaslt_nvfp4_{false};
  bool use_flash_attn_{true};
  bool deferred_enc9_pending_{false};
  std::uint64_t rng_{0x5A17F1A54E4D0042ULL};
#endif

  // Resident weights in shared WeightArena
  Bf16Lin patch_, t0_, t2_, tp_, ap1_, ap1vf_, ap2_, ap3_, head_proj_;
  const void* ap_norm_w_{nullptr};
  const void* ap_norm_b_{nullptr};
  const void* head_mod_{nullptr};
  std::vector<BlockW> blocks_;

  // Persistent GPU workspace & TRT I/O slab (zero per-chunk mallocs!)
  MemorySlab work_slab_;
  void* patch_in_{nullptr};
  void* x_{nullptr};
  void* norm_x_{nullptr};
  void* gemm_tmp_{nullptr};
  void* q_buf_{nullptr};
  void* k_buf_{nullptr};
  void* v_buf_{nullptr};
  void* attn_out_{nullptr};
  void* ffn_mid_{nullptr};
  void* head_out_{nullptr};
  void* sin_t_{nullptr};
  void* t_mid_{nullptr};
  void* t_emb_{nullptr};
  void* t_mod_{nullptr};
  void* aud_h1_{nullptr};
  void* aud_h2_{nullptr};
  void* aud_ctx_{nullptr};
  void* k_hsd_{nullptr};
  void* v_hds_{nullptr};
  void* attn_scores_{nullptr};
  void* cross_k_cache_{nullptr};
  void* cross_v_cache_{nullptr};
  float* rope_cs_{nullptr};
  void* cutlass_ws_{nullptr};
  std::size_t cutlass_ws_bytes_{0};

  // Pipeline I/O buffers
  void* w2v_in_f32_{nullptr};
  void* w2v_out_fp16_{nullptr};
  void* aud_first_bf16_{nullptr};
  void* aud_latter_bf16_{nullptr};
  void* noise_bf16_{nullptr};
  void* next_eps_bf16_{nullptr};
  void* ref_y_bf16_{nullptr};
  void* motion_prefix_bf16_{nullptr};
  void* flow_bf16_{nullptr};
  void* vae_in_fp16_{nullptr};
  void* vae_out_fp16_{nullptr};
  float* lab_stats_f32_{nullptr};
  void* vae_enc_in_fp16_{nullptr};
  void* vae_enc_out_fp16_{nullptr};
  std::uint8_t* rgb_u8_dev_{nullptr};

  TrtPlanRunner wav2vec_trt_;
  TrtPlanRunner vae_dec_trt_;
  TrtPlanRunner vae_enc9_trt_;

#if GLITTER_HAS_CUDA
  CudaGraphSlot dit_step_graph_;
#endif

  // Unified scheduler streaming state
  const WanderBank* bank_{nullptr};
  std::string mood_{"neutral"};
  std::vector<std::uint16_t> cur_ref_anchor_;
  std::vector<std::uint16_t> cur_motion_prefix_;
  bool has_color_lab_{false};
  float cur_color_lab_[6]{};

  // Settle/bridge transitions, deduplicated full-frame gestures, & calm base-presence pacing
  bool cur_chunk_is_settle_{false};
  int pending_settle_chunks_{0};
  std::string current_surface_anchor_{"neutral"};
  std::string settle_target_anchor_{"neutral"};
  std::vector<std::uint8_t> handoff_blend_frame_;  // 512x512x3 RGB for 4f cosine micro-feather
  std::vector<std::uint8_t> last_idle_frame_;      // trailing frame of last idle chunk
  std::vector<std::uint8_t> last_speech_frame_;    // trailing frame of last speech chunk
  std::vector<std::uint8_t> speech_blend_frame_;   // source frame for smooth mood-change blend
  bool cur_chunk_blend_from_prev_{false};
  bool speech_active_{false};
  bool speech_mood_changed_{false};
  std::string last_speech_mood_;
  std::deque<std::string> pending_gestures_;       // FIFO max 6 deduped
  std::string last_gesture_clip_id_;
  std::chrono::steady_clock::time_point last_gesture_at_{};
  std::string cur_speech_clip_label_{"speech_live"};

  std::string active_idle_clip_id_;
  bool active_idle_is_oneshot_{false};
  bool mood_preempt_requested_{false};
  int idle_chunk_idx_{0};
  std::size_t idle_clip_cursor_{0};
  std::string last_mood_family_;
  std::string last_base_id_;
  std::string last_accent_id_;
  bool last_idle_was_accent_{false};
  int base_cycles_remaining_{0};
  std::uint64_t pace_rng_{0x9E3779B97F4A7C15ULL};

  Stage stage_{Stage::Idle};
  int dit_step_idx_{0};
  VideoChunkTimings cur_timings_{};
  std::deque<std::vector<float>> pending_speech_audio_;
  int pending_idle_chunks_{0};
  int buffered_video_frames_{0};
  std::deque<std::vector<std::uint8_t>> rendered_chunks_;
  std::deque<VideoChunkTimings> chunk_timings_;

  // Sparkle runtime & multi-entity bank ownership
  const CudaContext* cuda_ref_{nullptr};
  TensorBus* bus_ref_{nullptr};
  std::unordered_map<std::string, WanderBank> owned_banks_;
  std::string entity_{"default"};
  std::string active_clip_name_{"wander"};
  VideoChunkTimings last_speech_timings_{};
  VideoChunkTimings last_idle_timings_{};
  double sum_sp_w2v_{0.0}, sum_sp_proj_{0.0}, sum_sp_dit_{0.0}, sum_sp_vae_{0.0}, sum_sp_tot_{0.0};
  int count_sp_chunks_{0};

  void refill_base_run(const std::vector<const WanderClipMeta*>& bases);
  std::string select_next_idle_clip_id(bool& is_oneshot_out);
};

}  // namespace glitter
