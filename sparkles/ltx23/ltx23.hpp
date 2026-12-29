#pragma once

#include <array>
#include <cstddef>
#include <cstdint>
#include <deque>
#include <optional>
#include <string>
#include <string_view>
#include <unordered_map>
#include <vector>

#include "glitter/cuda_ctx.hpp"
#include "glitter/format.hpp"
#include "glitter/memory.hpp"
#include "glitter/model.hpp"
#include "glitter/sparkle.hpp"
#include "glitter/trt_runner.hpp"

namespace glitter {

struct Ltx23Config {
  int num_layers{48};
  int v_dim{4096};
  int v_heads{32};
  int v_head_dim{128};
  int v_ffn{16384};
  int v_in_ch{128};
  int v_out_ch{128};

  int a_dim{2048};
  int a_heads{32};
  int a_head_dim{64};
  int a_ffn{8192};
  int a_in_ch{128};
  int a_out_ch{128};

  float norm_eps{1e-6f};
  float rope_theta{10000.0f};
  int v_max_pos[3]{20, 2048, 2048};
  int a_max_pos{20};
  int cross_max_pos{20};
  float timestep_scale{1000.0f};
  float av_ca_timestep_scale{1000.0f};
  float fps{25.0f};

  int audio_sr{16000};
  int audio_n_fft{1024};
  int audio_hop{160};
  int audio_n_mels{64};
  int audio_ds{4};

  bool is_mxfp8{false};
  bool is_nvfp4{true};
  bool is_ltx25{false};
  std::string model_version{"2.3.0"};
};

/// Runtime generation parameters (configurable per session / live switch).
struct Ltx23RunConfig {
  int width{512};
  int height{512};
  int t_lat{10};              // Total latent frames per chunk (10 => 73f = 2.92s)
  int carry_lat{2};           // Pure-latent clean carry frames (2 => 9f carry / 64f new = 2.56s)
  int num_steps{5};           // 5-step ancestral SDE (with adaptive 4-step sig909 during Drama 3 speech)
  int audio_mode{0};          // Legacy alias (0 = use v2a_steps, 1 = force live v2a on all steps)
  int max_ctx{256};           // 256 = mathematically exact register-sink folding (+log2(7)); 1024 = unfolded
  int kv_carry_from_step{1};  // Clean-prefix KV caching on chunks 1+
  int v2a_steps{1};           // Live bidirectional video_to_audio_attn on Step 0 (mandatory for crisp lip sync!)
  int ref_crf{33};            // Official LTX-2.3 H.264 CRF-33 still conditioning (keeps I2V/A2V on-manifold!)
  int overlap_blend{9};       // Multi-frame overlap crossfade across carried tail (matches carry_lat=2 -> 9f)
  int audio_lookback_lat{16}; // Causal audio history frames (16 => 0.64s) prepended to AudioEncoder on chunks 1+
  bool adaptive_steps{true};  // 5-step idle/polish <-> 4-step sig909 during Drama 3 TTS (0f freeze!)
  int min_steps{4};           // Floor for adaptive step controller (never drop to 3-step!)
  bool cache_idle_loop{false}; // Keep Dream idle evolving forward continuously (no snap-back loop!)
  float carry_anchor_alpha{0.18f};  // Gentle pre-VAE per-frame latent exposure/color anchor
  // Continuous live-streaming identity anchor: permanent Seed-Frame K/V Sink (`ref_kv_sink=true`)
  // ONLY on early structural steps (`1..2`, `bias=-1.2`) so identity/cheeks/lighting stay locked
  // across 10+ seconds while fine detail steps (`3..4`) stay 100% free for wide-open lip-sync!
  bool ref_guide_neg1{false};
  int guides{1};  // stills that can lead a pass: with two it goes through the first and comes home to the second
  bool ref_kv_sink{true};
  float ref_kv_t_pos{0.02f};
  float ref_kv_log2_bias{-0.8f};
  int ref_kv_min_step{1};
  int ref_kv_max_step{2};
  int ref_kv_skip_lat{0};
  float ref_kv_ramp_span{0.0f};
  bool pixel_bridge_carry{false};
  bool ref_kv_from_chunk0{false};
  int ref_kv_cap_step{-1};
  // LTX-2.5 Rectified-Flow Ancestral (SDE) Euler sampler (eta=1.0, s_noise=1.0 on >=4-step LTX-2.5!)
  float ancestral_eta{0.0f};
  float ancestral_s_noise{1.0f};
  // SM121 FP8 FlashAttention-2 (faster, brighter exposure stability on cool scenes, +0.43..+0.57 lip-sync!)
  bool use_fp8_attn{true};
  // Above 0: the full, not distilled, model films in this many steps. Each runs the prompt and then the
  // negative prompt, and goes `guidance` times as far as from the second to the first.
  int guided_steps{0};
  float guidance{3.0f};
  int negative_steps{0};  // only the first so many steps run the negative prompt too; 0 is all of them
  int finish_steps{0};    // the distilled model takes the film over for its own last so many steps
};

struct Ltx23ChunkTimings {
  double audio_mel_ms{0.0};
  double audio_vae_ms{0.0};
  double audio_prepass_ms{0.0};
  double dit_ms{0.0};
  double dit_step_ms{0.0};
  double vae_dec_ms{0.0};
  double total_ms{0.0};
  int new_frames{0};
  int steps_used{4};
  bool new_shot{false};  // these pictures do not go on from the ones before
};

#if GLITTER_HAS_CUDA
/// Optional offline video adapter. The server never installs one. The runner
/// owns the adapter for the entire lifetime of the captured graphs.
struct MotionGuide {
  int prefix{0}; // Four guide planes fit in one target plane.
  virtual ~MotionGuide() = default;
  virtual void bind(const std::string& name, const void* weight, int k, int n) = 0;
  virtual bool apply(const std::uint8_t* x, const std::uint8_t* scales, const void* weight,
                     void* y, int m, int k, int n, cudaStream_t stream) = 0;
};
#endif

/// One transformer's weights, all of them inside the WeightArena.
struct Ltx23DitWeights {
  struct Bf16Lin {
    const void* w{nullptr};
    const void* b{nullptr};
    int n{0};
    int k{0};
  };

  struct QuantLin {
    const void* w{nullptr};
    const std::uint8_t* sfb{nullptr};
    const void* b{nullptr};
    float s2{1.0f};
    int n{0};
    int k{0};
    bool is_nvfp4{false};
    bool is_mxfp8{false};
  };

  struct AdaLnWeights {
    Bf16Lin l1;
    Bf16Lin l2;
    Bf16Lin lin;
  };

  struct AttnWeights {
    QuantLin qkv;  // Used for attn1 & audio_attn1 (fused QKV)
    QuantLin q;    // Used for attn2, a2v, audio_attn2, v2a
    QuantLin k;
    QuantLin v;
    QuantLin o;
    const void* qn{nullptr};
    const void* kn{nullptr};
    Bf16Lin g;     // Per-head gate logits [32, query_dim] BF16
    QuantLin g_q;  // Load-time 2-level NVFP4 quantized gate logits (reuses act_fp4_ws_, zero norm_v!)
  };

  struct BlockWeights {
    const void* v_sst{nullptr};    // [9, 4096]
    const void* v_psst{nullptr};   // [2, 4096]
    const void* v_avsst{nullptr};  // [5, 4096]
    const void* a_sst{nullptr};    // [9, 2048]
    const void* a_psst{nullptr};   // [2, 2048]
    const void* a_avsst{nullptr};  // [5, 2048]

    AttnWeights v1;
    AttnWeights v2;
    QuantLin vff0;
    QuantLin vff2;
    AttnWeights a2v;

    AttnWeights a1;
    AttnWeights a2;
    AttnWeights v2a;
    QuantLin aff0;
    QuantLin aff2;
  };

  // Top-level DiT weights (points inside WeightArena)
  Bf16Lin v_patch_{};
  Bf16Lin v_proj_out_{};
  const void* v_out_sst_{nullptr};
  const void* v_keyframe_emb_{nullptr};  // Optional LTX-2.5 [4096] BF16 keyframes_abs_pos_embedding
  Bf16Lin a_patch_{};
  Bf16Lin a_proj_out_{};
  const void* a_out_sst_{nullptr};

  AdaLnWeights v_adaln_{};
  AdaLnWeights v_p_adaln_{};
  AdaLnWeights v_cass_adaln_{};
  AdaLnWeights v_cag_adaln_{};
  AdaLnWeights a_adaln_{};
  AdaLnWeights a_p_adaln_{};
  AdaLnWeights a_cass_adaln_{};
  AdaLnWeights a_cag_adaln_{};

  std::vector<BlockWeights> blocks_;
};

/// Native SM121 C++/CUDA Sparkle for LTX-2.3 22B AV-DiT (Full 48-block NVFP4 + TRT VAEs).
class Ltx23ModelSlot final : public ModelSlot, private Ltx23DitWeights {
 public:
  Ltx23ModelSlot(ModelId id, std::string name);
  ~Ltx23ModelSlot() override = default;

  [[nodiscard]] ModelId id() const noexcept override { return id_; }
  [[nodiscard]] std::string_view name() const noexcept override { return name_; }
  [[nodiscard]] ModelKind kind() const noexcept override { return ModelKind::VideoDit; }
  [[nodiscard]] std::size_t resident_weight_bytes() const noexcept override { return weight_bytes_; }

  [[nodiscard]] QuantumWork peek_work(std::int64_t now_us) const noexcept override;
  [[nodiscard]] QuantumOutcome execute_quantum(ExecContext& ctx, const QuantumWork& work) override;

  [[nodiscard]] bool load_pack(const SparklePack& pack, SparkleRuntime& rt,
                               std::string* err_out = nullptr) override;
  void unload(SparkleRuntime& rt) noexcept override;
  [[nodiscard]] bool command(std::string_view cmd, std::string_view json_args,
                             std::string* json_out, std::vector<std::byte>* bin_out,
                             std::string* err_out = nullptr) override;

  [[nodiscard]] bool load(const std::string& glit_path, const std::string& prompts_glit_path,
                          const std::string& vae_dec_plan, const std::string& vae_enc_plan,
                          const std::string& audio_enc_plan, WeightArena& arena,
                          const CudaContext& cuda, std::string* err_out = nullptr,
                          bool init_default_prompt = true);
  /// Keep the distilled model beside the full one. Call before `load`.
  [[nodiscard]] bool load_finisher(const std::string& glit_path, WeightArena& arena,
                                   const CudaContext& cuda, std::string* err_out);
  [[nodiscard]] bool has_finisher() const noexcept { return !finisher_.blocks_.empty(); }

  /// Configure resolution/chunk/steps & rebuild workspace/RoPE/precomputed AdaLN/prompt K/V.
  [[nodiscard]] bool configure(const Ltx23RunConfig& rcfg, const CudaContext& cuda,
                               std::string* err_out = nullptr);

  /// Select a named pre-encoded prompt from `prompts.glit` (precomputes static attn2/audio_attn2 K/V!).
  [[nodiscard]] bool set_prompt(const std::string& prompt_name, const CudaContext& cuda,
                                std::string* err_out = nullptr);

  /// Load additional (or replacement) pre-encoded prompts from a `.glit` prompt pack at runtime.
  [[nodiscard]] bool load_prompts_glit(const std::string& prompts_glit_path, bool replace = false,
                                       int* added_out = nullptr, std::string* err_out = nullptr);

  /// Hot-register a single encoded prompt `[s_ctx, v_dim]` BF16 + `[s_ctx, a_dim]` BF16 in RAM.
  [[nodiscard]] bool register_prompt(const std::string& name, int s_ctx,
                                     std::vector<std::uint16_t> v_ctx,
                                     std::vector<std::uint16_t> a_ctx,
                                     std::string* err_out = nullptr);

  /// Return sorted names of all currently registered prompts.
  [[nodiscard]] std::vector<std::string> prompt_names() const;

  /// Encode a single reference RGB24 image [H*W*3] -> clean 1-frame latent [1, 128, 1, H/32, W/32].
  /// Applies LTX-2.3 H.264 CRF conditioning preprocessing (`crf < 0` uses `rcfg_.ref_crf`, default 33).
  [[nodiscard]] bool set_reference_rgb24(const std::uint8_t* rgb_hwc, int w, int h,
                                         const CudaContext& cuda, std::string* err_out = nullptr,
                                         int crf_override = -1);

  /// Encode a distinct end-frame RGB24 image for arbitrary First+Last-Frame (FLF2V) transitions.
  [[nodiscard]] bool set_end_reference_rgb24(const std::uint8_t* rgb_hwc, int w, int h,
                                             const CudaContext& cuda,
                                             std::string* err_out = nullptr,
                                             int crf_override = -1);
  void clear_end_reference() noexcept { has_end_ref_latent_ = false; }

  /// Sync clean carry prefix from the exact last `num_frames` (1..17, typically 9) RGB24 frames
  /// displayed by the gateway (`video/tail9_rgb`) so idle->speech transitions have ZERO jump!
  [[nodiscard]] bool sync_motion_prefix_rgb24(const std::uint8_t* rgb_thwc, int num_frames, int w,
                                              int h, const CudaContext& cuda,
                                              std::string* err_out = nullptr);

  /// Render one chunk of video conditioned on reference/carry latent + mono/stereo PCM!
  /// Optional `pcm_lookback_*` prepends causal audio history before this chunk's window so
  /// AudioEncoder's causal convolutions stay continuous across chunk boundaries.
  [[nodiscard]] bool render_chunk(const float* pcm_left, const float* pcm_right,
                                  std::size_t pcm_samples, std::uint32_t sample_rate,
                                  bool reset_carry_to_ref, std::uint64_t seed,
                                  const CudaContext& cuda, std::vector<std::uint8_t>& rgb_out,
                                  Ltx23ChunkTimings* timings_out = nullptr,
                                  std::string* err_out = nullptr,
                                  const float* pcm_lookback_left = nullptr,
                                  const float* pcm_lookback_right = nullptr,
                                  std::size_t lookback_samples = 0, bool use_ref = true,
                                  int steps_override = 0, int bookend_end_frame = -1,
                                  int carry_end_lat = -1, int home_frame = -1);

  /// Fast Bank-1 CUDA graph warmup + capture (DiT slices only, zero VAE decode, preserves
  /// `v_carry_seq_` and drift anchor, yields between 8-layer slices to FlashHead / FG LLM).
  [[nodiscard]] bool warmup_bank1_graphs_only(bool use_ref, const CudaContext& cuda,
                                              std::string* err_out = nullptr);

  /// Pre-sync Bank-1 shape metadata and mark `graphs_warmed_[1] = true` (after `configure()`
  /// pre-warmed all cuBLASLt shapes and Chunk 0 ran all 48 layer kernels) so Bank-1 slice CUDA
  /// graphs capture lazily on Chunk 1's first real pass (~70 ms hidden behind Chunk 0 playback)
  /// instead of burning 4-5 seconds synchronously during scene switch!
  void mark_bank1_ready_for_lazy_capture(bool use_ref) noexcept;

  /// Pure CPU helpers (unit-testable even when GLITTER_HAS_CUDA=0!).
  static std::vector<float> default_sigmas(int num_steps);
  /// The full model's schedule: `steps` + 1 values, that stay high for longer the more video tokens there are.
  static std::vector<float> guided_sigmas(int steps, int tokens);
  /// The same, but the distilled model's last `finish` steps take over as soon as they can.
  /// `guided` is how many steps come before those.
  static std::vector<float> guided_sigmas(int steps, int tokens, int finish, int& guided);
  static int decide_adaptive_steps(int current_steps, int max_steps, int min_steps,
                                   bool adaptive_enabled, int buffered_frames, double ema_chunk_ms,
                                   double chunk_budget_ms, int& high_runway_streak,
                                   bool& degraded_out, bool& recovered_out,
                                   int* low_step_streak_io = nullptr) noexcept;
  static void compute_mel_spectrogram(const float* pcm_16k, std::size_t n_samples,
                                      const float* hann_win, const float* mel_fb,
                                      int n_fft, int hop, int n_mels,
                                      std::vector<float>& out_tm, int& out_t_mel);
  static void build_video_split_rope_cs(int t_lat, int h_lat, int w_lat, float fps, int dim,
                                        float theta, const int max_pos[3],
                                        std::vector<float>& out_cs_f2, float spatial_step = 32.0f);
  static void build_video_frame_split_rope_cs(float t_sec, int h_lat, int w_lat, int dim,
                                              float theta, const int max_pos[3],
                                              std::vector<float>& out_cs_f2);
  static void build_1d_split_rope_cs(const std::vector<float>& midpoints, int dim, float theta,
                                     int max_pos, std::vector<float>& out_cs_f2);
  static void blend_overlap_rgb24(const std::uint8_t* tail_a, const std::uint8_t* head_b,
                                  std::uint8_t* out, int num_frames, std::size_t frame_bytes);
  static void apply_seam_residual_rgb24(const std::uint8_t* prev_last,
                                        const std::uint8_t* cur_seam_ref,
                                        std::uint8_t* emit_frames, int num_emit_frames,
                                        std::size_t frame_bytes, int decay_frames = 3);
  static void resize_center_crop_rgb24(const std::uint8_t* rgb_in, int w, int h, int dst_w,
                                       int dst_h, std::vector<std::uint8_t>& rgb_out);
  bool preprocess_rgb24_crf(const std::uint8_t* rgb_in, int w, int h, int crf,
                            std::vector<std::uint8_t>& rgb_out, int dst_w = 0, int dst_h = 0) const;
  static void compute_latent_channel_stats_f32(const float* seq_tc, int n_tokens, int channels,
                                               float* mu_out, float* std_out);
  static void anchor_carry_latent_f32(float* carry_fhwc, const float* anchor_mu,
                                      const float* anchor_std, int n_frames, int hw_lat,
                                      int channels, float mean_alpha, float std_alpha = -1.0f,
                                      float min_gain = 0.95f, float max_gain = 1.05f,
                                      float max_mu_shift_sigma = 0.10f);

  [[nodiscard]] const Ltx23Config& config() const noexcept { return cfg_; }
  [[nodiscard]] const Ltx23RunConfig& run_config() const noexcept { return rcfg_; }
  [[nodiscard]] bool loaded() const noexcept { return !blocks_.empty(); }
  void set_gpu_yield_hook(const GpuYieldHook* hook) noexcept { gpu_yield_ = hook; }
  [[nodiscard]] const GpuYieldHook* gpu_yield_hook() const noexcept { return gpu_yield_; }

 private:
#if GLITTER_HAS_CUDA
  friend class GuidedRenderer;
  MotionGuide* motion_guide_{nullptr};
#endif
  /// Yield the GPU between offline ~33 ms slices when Hard-RT speech/video is waiting and LTX
  /// itself is not mid-chunk in live streaming mode. Zero-cost (~2 ns) when uncontended.
  /// False when the film is not wanted any more.
  bool maybe_yield_rt() const noexcept;
#if GLITTER_HAS_CUDA
  /// The same after `queued` work, which cannot be given away: that is waited for before looking.
  bool maybe_yield_rt(cudaStream_t queued) const noexcept;
#endif
  struct PromptEntry {
    std::vector<std::uint16_t> v_ctx;  // populated only for in-memory register_prompt()
    std::vector<std::uint16_t> a_ctx;
    int s_ctx{0};
    // Lazy disk-backed location for `.glit` prompt banks (0 B host RAM until set_prompt reads it!)
    std::string glit_path;
    std::size_t v_file_off{0};
    std::size_t v_bytes{0};
    std::size_t a_file_off{0};
    std::size_t a_bytes{0};
  };

  struct EntityProfile {
    std::string id;
    std::string ref_path;
    std::string prompt;
    std::vector<std::uint8_t> ref_rgb;
    int ref_w{0};
    int ref_h{0};
  };

  struct LiveQueuedAudio {
    std::vector<float> pcm_16k;
    std::vector<float> lookback_16k;
    bool is_settle{false};
    bool is_idle_gen{false};
    bool reset_carry{false};
    std::string clip_label{"speech_live"};
  };

  enum class LiveStage {
    Idle,
    DitSlice,
    VaeDecode,
  };

  static constexpr int kDitSlices = 6;  // 6 x 8 layers = 48L (~33 ms per preemptible quantum!)

#if GLITTER_HAS_CUDA
  bool run_bf16_lin(const void* in, const Bf16Lin& l, void* dst, int m, int act_mode,
                    cudaStream_t stream);
  bool run_adaln_mlp(const void* sin_t_bf16, const AdaLnWeights& w, void* mod_out, void* emb_out,
                     int rows, cudaStream_t stream);
  bool run_quant_lin_prequant(const std::uint8_t* act_fp4, const std::uint8_t* act_sf,
                              const void* act_bf16_fallback, const QuantLin& l, void* out_bf16,
                              int m, cudaStream_t stream, const void* bias_opt = nullptr);
  bool precompute_schedule_adaln(cudaStream_t stream);
  bool precompute_step_adaln(int slot, float sigma, cudaStream_t stream);
  /// For every step, or for one. The audio side is the same for all of them.
  bool precompute_prompt_kv(cudaStream_t stream, int only_step = -1);
  /// Keeps the active prompt as the one that guided steps go away from.
  bool hold_negative_prompt(cudaStream_t stream, std::string* err_out);
  /// The same for a prompt that was not set yet. The one that was stays set.
  bool stay_away_from(const std::string& negative, std::string* err_out);
  bool run_guided_steps(int clean_bank, std::uint64_t seed, cudaStream_t stream, std::string* err_out);
  bool precompute_ref_kv(cudaStream_t stream, bool use_existing_a2v = false);
  bool run_audio_prepass_body(cudaStream_t stream);
  bool run_block_audio_and_v2a(int bi, int step_idx, int m, int eff_n_clean, int eff_k_ts,
                               const void* v_cass_mod, const float* v_cross_rope1d,
                               bool do_v2a_and_aff, cudaStream_t stream,
                               const std::uint8_t* pre_v2a_fp4 = nullptr,
                               const std::uint8_t* pre_v2a_sf = nullptr);
  bool run_dit_slice_body(int sched_slot, int slice_idx, bool force_capture_kv, bool force_live_v2a,
                          cudaStream_t stream);
  bool run_dit_slice_cached(int clean_bank, int graph_slot, int sched_slot, int slice_idx,
                            bool force_capture_kv, bool force_live_v2a, cudaStream_t stream,
                            std::string* err_out = nullptr);
  bool run_dit_step_body(int step_idx, cudaStream_t stream);
  bool set_guide_rope_frame(int slot, int frame_idx, cudaStream_t stream);
  bool prepare_chunk_gpu(const float* pcm_left, const float* pcm_right, std::size_t pcm_samples,
                         std::uint32_t sample_rate, bool reset_carry_to_ref, std::uint64_t seed,
                         const float* pcm_lookback_left, const float* pcm_lookback_right,
                         std::size_t lookback_samples, bool use_ref, int steps_to_use,
                         double& audio_mel_ms_out, double& audio_vae_ms_out,
                         double& audio_prepass_ms_out, cudaStream_t stream,
                         std::string* err_out = nullptr, int bookend_end_frame = -1, int home_frame = -1);
  bool finish_chunk_vae_gpu(std::vector<std::uint8_t>& rgb_out, double& vae_dec_ms_out,
                            cudaStream_t stream, std::string* err_out = nullptr);
  void invalidate_graphs() noexcept;
#else
  bool stay_away_from(const std::string&, std::string*) { return false; }
#endif

  ModelId id_{kInvalidModelId};
  std::string name_;
  Ltx23Config cfg_{};
  Ltx23RunConfig rcfg_{};
  std::size_t weight_bytes_{0};
  bool use_cublaslt_nvfp4_{false};

  // Host copies of Mel filterbank & Hann window (132 KB)
  std::vector<float> audio_mel_fb_;
  std::vector<float> audio_hann_win_;

  // Loaded named prompts
  std::unordered_map<std::string, PromptEntry> prompts_;
  std::string active_prompt_;
  int active_ctx_len_{0};
  int active_ctx_reg_start_{0};
  float active_ctx_reg_log2_bias_{0.0f};

  // TensorRT VAE engines
  TrtPlanRunner vae_dec_trt_;
  TrtPlanRunner vae_enc_trt_;
  TrtPlanRunner audio_enc_trt_;

  // Precomputed prompt cross-attention K/V (exact per-block FP8/BF16 layout saves ~400 MiB!)
  std::vector<std::size_t> v_prompt_blk_off_;
  std::size_t v_prompt_step_bytes_{0};
  bool v_prompt_packed_fp8_{false};
  // Active schedule & geometry
  std::vector<float> sigmas_;
  int base_s_v_{0};
  int max_s_v_{0};
  int cur_s_v_{0};
  int cur_s_a_{0};
  int cur_n_clean_{0};
  int cur_t_mel_{0};
  int cur_guides_{0};

  // Contiguous GPU workspace slab (allocated in configure())
  MemorySlab work_slab_;
  void* v_lat_seq_{nullptr};       // [S_v, 128] BF16 (current noisy+clean video latent)
  void* v_ref_seq_{nullptr};       // [H_lat*W_lat, 128] BF16 (1-frame reference portrait latent)
  void* v_end_ref_seq_{nullptr};   // [H_lat*W_lat, 128] BF16 (optional distinct FLF2V last_frame latent)
  void* v_carry_seq_{nullptr};     // [max_carry * H_lat*W_lat, 128] BF16 (streaming carry latent)
  float* v_anchor_mu_{nullptr};    // [128] F32 scene carry-latent mean anchor (captured on Chunk 0)
  float* v_anchor_std_{nullptr};   // [128] F32 scene carry-latent std anchor (captured on Chunk 0)
  void* v_vel_seq_{nullptr};       // [S_v, 128] BF16 (predicted velocity)
  void* a_lat_seq_{nullptr};       // [S_a, 128] BF16 (frozen audio latent)
  void* vx_{nullptr};              // [S_v, 4096] BF16
  void* vx_pre_av_{nullptr};       // [S_v, 4096] BF16 (only needed if full_av)
  void* ax_{nullptr};              // [S_a, 2048] BF16
  void* norm_v_{nullptr};          // [S_v, 4096] BF16 (L2-hot for gate_logits!)
  void* norm_a_{nullptr};          // [S_a, 2048] BF16
  void* gemm_tmp_{nullptr};        // [max(S_v, S_ctx), 16384] BF16
  void* q_buf_{nullptr};           // [S_v, 4096] BF16
  void* k_buf_{nullptr};           // [S_v, 4096] BF16
  void* v_buf_{nullptr};           // [S_v, 4096] BF16
  void* attn_out_{nullptr};        // [S_v, 4096] BF16
  void* gate_logits_{nullptr};     // [S_v, 32] BF16
  void* adaln_tmp_{nullptr};       // [4, 4096] BF16
  void* sin_t_buf_{nullptr};       // [4, 256] BF16
  std::uint8_t* act_fp4_ws_{nullptr};  // pre-quantized FP4 activations + swizzled scales
  std::uint8_t* act_sf_ws_{nullptr};

  // Precomputed per-step AdaLN modulation tables (zero AdaLN MLP work during steps!)
  static constexpr int kMaxSteps = 8;
  void* v_t_mod_steps_[kMaxSteps]{};      // each [2, 9, 4096] BF16 (row 0 = t=0, row 1 = sigma_s)
  void* v_t_emb_steps_[kMaxSteps]{};      // each [2, 4096] BF16
  void* v_pt_mod_steps_[kMaxSteps]{};     // each [1, 2, 4096] BF16
  void* v_cass_mod_steps_[kMaxSteps]{};   // each [2, 4, 4096] BF16
  void* v_cag_mod_zero_{nullptr};         // [1, 4096] BF16 (cross_modality audio sigma = 0)

  void* a_t_mod_zero_{nullptr};           // [1, 9, 2048] BF16
  void* a_t_emb_zero_{nullptr};           // [1, 2048] BF16
  void* a_pt_mod_zero_{nullptr};          // [1, 2, 2048] BF16
  void* a_cass_mod_zero_{nullptr};        // [1, 4, 2048] BF16
  void* a_cag_mod_steps_[kMaxSteps]{};    // each [1, 2048] BF16

  // Precomputed RoPE tables (float2 [cos, sin])
  float* v_rope3d_cs_{nullptr};           // [S_v, 2048] float2
  float* v_ref_rope3d_cs_{nullptr};       // [H_lat*W_lat, 2048] float2 (permanent seed-frame RoPE)
  float* v_cross_rope1d_cs_{nullptr};     // [S_v, 1024] float2
  float* a_rope1d_cs_{nullptr};           // [S_a, 1024] float2

  // Active prompt embeddings on device + precomputed prompt K/V caches!
  Ltx23DitWeights finisher_;               // the distilled model, for the end of a guided film
  MemorySlab guided_slab_;                // the negative prompt's two contexts, and one velocity
  int negative_ctx_len_{0};
  void* v_ctx_dev_{nullptr};              // [S_ctx, 4096] BF16
  void* a_ctx_dev_{nullptr};              // [S_ctx, 2048] BF16
  void* v_prompt_k_cache_{nullptr};       // [num_steps, 48, S_ctx, 4096] BF16
  void* v_prompt_v_cache_{nullptr};       // [num_steps, 48, S_ctx, 4096] BF16
  void* a_prompt_k_cache_{nullptr};       // [48, S_ctx, 2048] BF16
  void* a_prompt_v_cache_{nullptr};       // [48, S_ctx, 2048] BF16

  // Per-chunk Audio-to-Video cached K/V (computed ONCE per chunk in audio prepass!)
  void* a2v_k_cache_{nullptr};            // [48, S_a, 2048] BF16
  void* a2v_v_cache_{nullptr};            // [48, S_a, 2048] BF16

  // Per-chunk Clean-Prefix Video Self-Attention KV Cache (captured on step kv_carry_from_step-1!)
  void* v_carry_k_cache_{nullptr};        // [48, max_carry_tok, 4096] BF16/FP8+sc
  void* v_carry_v_cache_{nullptr};        // [48, max_carry_tok, 4096] BF16/FP8+sc
  int cur_max_carry_tok_{0};

  // Per-scene Permanent Seed-Frame Identity KV Sink (precomputed ONCE per scene in ~25 ms!)
  void* v_ref_k_cache_{nullptr};          // [48, hw_lat, 4096] BF16/FP8+sc
  void* v_ref_v_cache_{nullptr};          // [48, hw_lat, 4096] BF16/FP8+sc
  int cur_ref_kv_tok_{0};

  // TRT I/O buffers
  float* trt_vdec_in_{nullptr};           // [1, 128, T_lat, H_lat, W_lat] F32
  float* trt_vdec_out_{nullptr};          // [1, 3, F_pix, H, W] F32
  float* trt_venc_in_{nullptr};           // [1, 3, 17, H, W] F32
  float* trt_venc_out_{nullptr};          // [1, 128, 3, H_lat, W_lat] F32
  float* trt_aenc_in_{nullptr};           // [1, 2, max_mel, 64] F32
  float* trt_aenc_out_{nullptr};          // [1, 8, max_ta, 16] F32
  std::uint8_t* rgb_u8_dev_{nullptr};     // [F_pix * H * W * 3] uint8

  // Preemptible Sub-Step CUDA Graph banks:
  //   bank 0 = 1-frame ref / cut (`n_clean == hw_lat` or 0), bank 1 = steady carry (`n_clean == carry_lat*hw_lat`)
  //   slot 0..kMaxSteps-1 = normal schedule steps; slot kMaxSteps = adaptive 3-step Step 0 (capture_kv=true!)
#if GLITTER_HAS_CUDA
  CudaGraphSlot audio_prepass_graph_;
  CudaGraphSlot dit_slice_graphs_[2][kMaxSteps + 1][kDitSlices];
  bool graphs_warmed_[2]{false, false};
  int bank_n_clean_[2]{-1, -1};
  int bank_s_v_[2]{-1, -1};
  int bank_guides_[2]{0, 0};
  bool bank_has_ref_kv_[2]{false, false};
  std::array<int, 2> cur_guide_frame_{-1, -1};
#endif

  int allocated_max_ctx_{0};

  // Runtime refs & metrics
  CudaContext* cuda_ref_{nullptr};
  TensorBus* bus_ref_{nullptr};
  const GpuYieldHook* gpu_yield_{nullptr};
  bool has_ref_latent_{false};
  bool has_end_ref_latent_{false};
  bool has_ref_kv_{false};
  bool has_speech_ref_kv_{false};
  bool ref_kv_is_fp8_{false};
  bool has_carry_latent_{false};
  bool has_carry_anchor_{false};
  int carry_valid_lat_{0};
  std::uint64_t drift_anchor_applies_{0};
  bool prompt_kv_valid_{false};
  bool prompt_kv_is_fp8_{false};
  std::uint64_t rng_seed_{42};
  std::uint64_t live_chunk_seed_{42};

  // Live VideoPresence state machine (preemptible 33ms quanta + adaptive 4->3 step + idle cache)
  LiveStage live_stage_{LiveStage::Idle};
  std::deque<LiveQueuedAudio> pending_live_chunks_;
  std::deque<std::vector<std::uint8_t>> rendered_chunks_;
  std::deque<Ltx23ChunkTimings> rendered_timings_;
  std::deque<std::string> rendered_clips_;
  std::deque<bool> rendered_is_speech_;
  std::vector<std::uint8_t> live_prev_tail_;  // overlap_blend trailing frames for seamless crossfade
  std::vector<std::uint8_t> cached_idle_chunk_;  // forever-cached idle loop for active (entity, scene)
  bool cached_idle_valid_{false};
  int live_step_idx_{0};
  int live_slice_idx_{0};
  int live_steps_in_chunk_{4};
  int live_clean_bank_{1};
  std::array<int, kMaxSteps> live_sched_slots_{0, 1, 2, 3, 4, 5, 6, 7};
  std::array<float, kMaxSteps + 1> live_sigmas_{};
  bool live_cur_is_idle_gen_{false};
  bool live_cur_is_settle_{false};
  bool live_hold_{false};  // no painting while the voice needs the GPU
  bool live_world_mode_{false};
  bool non_face_scene_{false};  // True for pure-T2V worlds & external-image I2V (no lip-sync needed!)
  std::string saved_talk_prompt_;
  std::string live_cur_clip_{"speech_live"};
  static constexpr int kShotBlocks = 3;
  int shot_blocks_{0};  // painted since the shot began
  double decode_step_ms_{650.0};  // how long making pictures of a painted block lately took
  bool live_cur_new_shot_{false};
  Ltx23ChunkTimings live_cur_timings_{};

  // Adaptive 4-step <-> 3-step controller
  int active_steps_{4};
  int live_buffered_frames_{-1};
  bool live_drama_busy_{false};
  bool live_fg_llm_busy_{false};
  double ema_chunk_ms_{0.0};
  int high_runway_streak_{0};
  int low_step_streak_{0};

  // The portrait last prepared for the encoder: the size and quality it was made at, its pixels, the result.
  std::array<int, 5> ref_made_as_{};
  std::vector<std::uint8_t> ref_made_from_, ref_made_;
  // Setup and prompt to go back to, while the model stays set up for one film take after another.
  std::optional<std::pair<Ltx23RunConfig, std::string>> parked_;
  bool filming_{false};  // a take gives way between its slices: what comes in then finds it as it is
  void go_back_to(const Ltx23RunConfig& cfg, const std::string& prompt, bool reconfigure);
  std::uint64_t adaptive_degrades_{0};
  std::uint64_t adaptive_recoveries_{0};

  // Multi-entity & open-world scene state
  std::unordered_map<std::string, EntityProfile> entities_;
  std::string active_entity_{"default"};
  std::string pack_dir_;  // the folder holding the weights; the prompt encoder sits beside them
  std::string active_mood_{"neutral"};
  std::string active_scene_{"studio"};
  std::string active_clip_name_{"idle_cached"};
  bool has_emitted_live_chunk_{false};

  // Running stats
  int chunks_rendered_{0};
  double sum_chunk_ms_{0.0};
  double sum_dit_ms_{0.0};
  double sum_vae_ms_{0.0};
  double sum_pre_ms_{0.0};
  Ltx23ChunkTimings last_live_timings_{};
};

}  // namespace glitter
