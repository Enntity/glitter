// SPDX-License-Identifier: Apache-2.0
#pragma once

#include <array>
#include <cstddef>
#include <cstdint>
#include <string>
#include <string_view>
#include <vector>

#include "glitter/cuda_ctx.hpp"
#include "glitter/format.hpp"
#include "glitter/memory.hpp"
#include "glitter/model.hpp"
#include "glitter/sparkle.hpp"

namespace glitter {

/// Exact Realtime1-Mini-ATD streaming audio geometry (16 kHz, center=False STFT, 320 ms chunks).
inline constexpr int kAtdSampleRate = 16000;
inline constexpr int kAtdNFft = 400;
inline constexpr int kAtdWinLength = 400;
inline constexpr int kAtdHopLength = 160;
inline constexpr int kAtdNMels = 128;
inline constexpr int kAtdNFreqs = kAtdNFft / 2 + 1;  // 201
inline constexpr int kAtdChunkFrames = 32;
inline constexpr int kAtdChunkSamples = kAtdChunkFrames * kAtdHopLength;      // 5120 (320 ms)
inline constexpr int kAtdChunkOverhang = kAtdWinLength - kAtdHopLength;       // 240  (15 ms)
inline constexpr int kAtdFirstChunkSamples = kAtdChunkSamples + kAtdChunkOverhang;  // 5360
inline constexpr int kAtdEncWindowFrames = 300;
inline constexpr int kAtdEncTokensPerWindow = 39;  // 3 blocks * 13 tokens
inline constexpr int kAtdEncSliceLo = 35;
inline constexpr int kAtdEncSliceHi = 39;
inline constexpr int kAtdAudioSlots = 4;
inline constexpr int kAtdTokensPerChunk = 8;
inline constexpr int kAtdNumTurnClasses = 8;
inline constexpr int kAtdNumSpecialTokens = 14;

/// Canonical 8-way turn token ordering matching `fishaudio/realtime1-mini-atd`.
enum class AtdToken : int {
  BgSilent = 0,       // <|background_user_silent|>
  BgSpeak = 1,        // <|background_user_speak|>
  BgThirdParty = 2,   // <|background_third_party|>
  EvTurnTaken = 3,    // <|user_turn_taken|>
  EvBackchannel = 4,  // <|user_backchannel|>
  EvEager = 5,        // <|user_turn_end_eager|>
  EvResumed = 6,      // <|user_turn_resumed|>
  EvTurnEnd = 7,      // <|user_turn_end|>
};

/// Special sliced embedding rows stored in `.glit` (`embed_special` [14, hidden]).
/// Rows 0..7 are the 8 turn classes (also used as the tied 8-row `lm_head`).
enum AtdSpecialRow : int {
  kAtdRowAsstPlaying = 8,
  kAtdRowAsstIdle = 9,
  kAtdRowTurnSlot = 10,
  kAtdRowAudioStart = 11,
  kAtdRowAudioPad = 12,
  kAtdRowAudioEnd = 13,
};

[[nodiscard]] const char* atd_token_name(AtdToken tok) noexcept;
[[nodiscard]] bool atd_parse_token(std::string_view name, AtdToken& out) noexcept;
[[nodiscard]] constexpr bool atd_is_background(AtdToken tok) noexcept {
  const int v = static_cast<int>(tok);
  return v >= 0 && v <= 2;
}
[[nodiscard]] constexpr bool atd_is_event(AtdToken tok) noexcept {
  const int v = static_cast<int>(tok);
  return v >= 3 && v <= 7;
}
[[nodiscard]] constexpr bool atd_is_voice(AtdToken tok) noexcept {
  return tok == AtdToken::BgSpeak || tok == AtdToken::EvTurnTaken ||
         tok == AtdToken::EvResumed || tok == AtdToken::EvBackchannel;
}
[[nodiscard]] constexpr AtdToken atd_class_background(AtdToken tok) noexcept {
  switch (tok) {
    case AtdToken::EvTurnEnd:
    case AtdToken::EvEager:
      return AtdToken::BgSilent;
    case AtdToken::EvTurnTaken:
    case AtdToken::EvResumed:
    case AtdToken::EvBackchannel:
      return AtdToken::BgSpeak;
    default:
      return tok;
  }
}

/// Number of complete `center=False` STFT frames available in `n_samples`.
[[nodiscard]] constexpr std::int64_t atd_frames_available(std::int64_t n_samples) noexcept {
  if (n_samples < kAtdWinLength) return 0;
  return (n_samples - kAtdWinLength) / kAtdHopLength + 1;
}

/// Minimum total sample count at which 0-based chunk `chunk` has all 32 frames finalized.
[[nodiscard]] constexpr std::int64_t atd_chunk_available_at_samples(std::int64_t chunk) noexcept {
  const std::int64_t n_frames = kAtdChunkFrames * (chunk + 1);
  return (n_frames <= 0) ? 0 : (n_frames - 1) * kAtdHopLength + kAtdWinLength;
}

struct AtdMelCalibration {
  int sample_rate{kAtdSampleRate};
  int n_fft{kAtdNFft};
  int win_length{kAtdWinLength};
  int hop_length{kAtdHopLength};
  int n_mels{kAtdNMels};
  float f_min{0.0f};
  float f_max{8000.0f};
  float floor_val{-6.558402478694916f};
  float norm_offset{4.0f};
  float norm_scale{4.0f};
};

struct AtdDecodeParams {
  float theta{0.6f};
  float theta_ev{0.2f};
  int tol{2};
  int k_confirm{2};
  int max_silent_chunks{6};
  int confirm_extra_chunks{1};
  int soft_reset_chunks{906};
  int hard_reset_chunks{2000};
  int reset_quiet_chunks{6};
  int preroll_chunks{4};
};

struct AtdConfig {
  // Audio encoder (`fish_atd_audio_encoder`)
  int aud_d_model{1280};
  int aud_downsample_hidden{480};
  int aud_num_heads{20};
  int aud_ffn_dim{5120};
  int aud_layers{32};
  int aud_window_left{255};
  int aud_window_right{0};
  float aud_rope_base{10000.0f};
  int chunk_frames{kAtdEncWindowFrames};
  int enc_slice_lo{kAtdEncSliceLo};
  int enc_slice_hi{kAtdEncSliceHi};

  // Text hybrid backbone (`fish_atd_text`: 32L = 24 GDN + 8 gated GQA)
  int hidden{2560};
  int intermediate{9216};
  int num_layers{32};
  int full_attn_interval{4};
  int num_q_heads{16};
  int num_kv_heads{4};
  int head_dim{256};
  int rotary_dim{64};
  float rope_theta{10000000.0f};
  float rms_eps{1e-6f};
  int lin_nk{16};
  int lin_nv{32};
  int lin_kd{128};
  int lin_vd{128};
  int lin_conv_kernel{4};

  AtdMelCalibration mel{};
  AtdDecodeParams decode{};
};

/// Build exact Slaney-scale, area-normalized mel filterbank `[n_mels, n_freqs]` row-major.
[[nodiscard]] std::vector<float> build_atd_slaney_mel_fb(const AtdMelCalibration& cal);
/// Build exact periodic Hann window `[win_length]` matching `torch.hann_window(400)`.
[[nodiscard]] std::vector<float> build_atd_hann_window(int win_length = kAtdWinLength);

/// Continuous streaming `center=False` 16 kHz log10-mel extractor with immutable finalized frames
/// and causal left-zero-padded 300-frame history windows.
class AtdStreamingLogMel {
 public:
  explicit AtdStreamingLogMel(const AtdMelCalibration& cal = {},
                              const std::vector<float>* mel_fb_override = nullptr,
                              const std::vector<float>* window_override = nullptr);

  void reset();

  /// Append raw 16 kHz mono float32 PCM in `[-1, 1]`. Returns count of newly finalized frames.
  int append(const float* pcm, std::size_t count);

  /// Fill `out_mels_x_frames` (`[n_mels, window_frames]` row-major) ending at 0-based `chunk`,
  /// left-padded with zeros before `start_frame`. Returns false if chunk frames aren't finalized.
  [[nodiscard]] bool history_window(int chunk, int window_frames, int start_frame,
                                    std::vector<float>& out_mels_x_frames) const;

  [[nodiscard]] std::int64_t samples_seen() const noexcept { return samples_seen_; }
  [[nodiscard]] int frames_final() const noexcept { return n_frames_; }
  [[nodiscard]] int chunks_final() const noexcept { return n_frames_ / kAtdChunkFrames; }
  [[nodiscard]] const std::vector<float>& fb() const noexcept { return fb_; }
  [[nodiscard]] const std::vector<int>& fb_lo() const noexcept { return fb_lo_; }
  [[nodiscard]] const std::vector<int>& fb_hi() const noexcept { return fb_hi_; }
  [[nodiscard]] const std::vector<float>& win() const noexcept { return win_; }
  [[nodiscard]] const std::vector<float>& cos_table() const noexcept { return cos_table_; }
  [[nodiscard]] const std::vector<float>& sin_table() const noexcept { return sin_table_; }

 private:
  AtdMelCalibration cal_{};
  std::vector<float> fb_;          // [n_mels, n_freqs]
  std::vector<int> fb_lo_;         // [n_mels] inclusive start of non-zero mel filter support
  std::vector<int> fb_hi_;         // [n_mels] exclusive end of non-zero mel filter support
  std::vector<float> win_;         // [win_length]
  std::vector<float> cos_table_;   // [n_freqs, win_length]
  std::vector<float> sin_table_;   // [n_freqs, win_length]
  std::vector<float> pcm_tail_;    // unconsumed PCM tail
  std::int64_t pcm_offset_{0};
  std::int64_t samples_seen_{0};
  // Stored frame-major `[frame][n_mels]` so appending new frames is O(new_frames) with zero copies.
  std::vector<float> raw_log10_frames_;
  int n_frames_{0};
};

struct AtdSessionReset {
  bool due{false};
  std::string reason;  // "quiet" | "hard"
  AtdToken prefix{AtdToken::BgSilent};
  int ctx_chunks{0};
};

/// 1:1 C++ port of Fish Audio's Apache-2.0 `decode_chain.py`:
///   1. `TwoChunkAggregator` (two-chunk probability summation + cooldown + voice re-arming)
///   2. `TurnStateMachine` (turn-state grammar + eager confirmation + silence timeout)
///   3. `SessionResetPolicy` (soft quiet-boundary reset + hard context limit reset)
class AtdDecodeChain {
 public:
  explicit AtdDecodeChain(const AtdDecodeParams& params = {},
                          AtdToken initial_state = AtdToken::BgSilent);

  void reset(AtdToken initial_state = AtdToken::BgSilent);
  /// Reset context counter (preserving in-progress turn state unless idle, matching `reset_context`).
  void reset_context(AtdToken prefix);

  struct StepOutput {
    AtdToken raw{AtdToken::BgSilent};
    AtdToken aggregated{AtdToken::BgSilent};
    AtdToken decoded{AtdToken::BgSilent};
    std::string aggregator_rule;
    std::string state_machine_rule;
    AtdSessionReset reset_due{};
  };

  [[nodiscard]] StepOutput step(AtdToken raw_tok,
                                const std::array<float, kAtdNumTurnClasses>& probs);

  [[nodiscard]] bool in_turn() const noexcept { return sm_turn_; }
  [[nodiscard]] bool eager_pending() const noexcept { return sm_pending_; }
  [[nodiscard]] int ctx_chunks() const noexcept { return reset_ctx_chunks_; }
  void set_ctx_chunks(int n) noexcept { reset_ctx_chunks_ = n; }

 private:
  bool agg_is_open(int ev_idx, int k) const noexcept;
  std::pair<AtdToken, std::string> agg_step(AtdToken raw_tok,
                                            const std::array<float, kAtdNumTurnClasses>& probs);
  std::pair<AtdToken, std::string> sm_step(AtdToken agg_tok);

  AtdDecodeParams params_{};
  AtdToken initial_state_{AtdToken::BgSilent};

  // TwoChunkAggregator state
  int agg_k_{0};
  bool agg_has_prev_{false};
  std::array<float, kAtdNumTurnClasses> agg_prev_{};
  std::array<int, kAtdNumTurnClasses> agg_anchor_{};
  std::array<int, kAtdNumTurnClasses> agg_ref_{};
  std::array<bool, kAtdNumTurnClasses> agg_voice_since_{};

  // TurnStateMachine state
  bool sm_turn_{false};
  bool sm_pending_{false};
  int sm_n_no_onset_{0};
  int sm_n_since_eager_{0};
  bool sm_voice_since_commit_{false};

  // SessionResetPolicy state
  int n_no_onset_session_{0};
  int reset_ctx_chunks_{0};
  AtdToken last_background_{AtdToken::BgSilent};
};

struct AtdChunkResult {
  int chunk{0};
  int engine_chunk{0};
  int ctx_chunk{0};
  double t_end_s{0.0};
  bool playing{false};
  AtdToken raw_token{AtdToken::BgSilent};
  AtdToken aggregated_token{AtdToken::BgSilent};
  AtdToken decoded_token{AtdToken::BgSilent};
  std::string aggregator_rule;
  std::string state_machine_rule;
  std::array<float, kAtdNumTurnClasses> logits{};
  std::array<float, kAtdNumTurnClasses> probs{};
  double step_ms{0.0};
  AtdSessionReset reset_due{};
};

/// Native Glitter Fish Audio Realtime1-Mini-ATD Sparkle (SM121 pure CUDA + cuBLAS, ZERO TRT).
/// Runs 320 ms streaming turn detection directly inside Glitter's unified single-process runtime.
class AtdModelSlot final : public ModelSlot {
 public:
  AtdModelSlot(ModelId id, std::string name);
  ~AtdModelSlot() override;

  AtdModelSlot(const AtdModelSlot&) = delete;
  AtdModelSlot& operator=(const AtdModelSlot&) = delete;

  [[nodiscard]] bool load(const std::string& glit_path, WeightArena& arena, KvPagePool& kv_pool,
                          const CudaContext* cuda, std::string* err_out = nullptr);

  void reset_session(AtdToken initial_state = AtdToken::BgSilent);
  void reset_context(AtdToken prefix);

  /// Advance one 320 ms chunk using raw 16 kHz mono float32 PCM (`5360` samples for chunk 0 when
  /// `preroll_chunks > 0`, `5120` samples thereafter).
  [[nodiscard]] bool step_pcm16k(const float* pcm_16k, std::size_t num_samples, bool playing,
                                 const CudaContext& cuda, AtdChunkResult& out,
                                 std::string* err_out = nullptr);

  /// Deterministic host/test entry point: feed an 8-way probability vector through the live
  /// `AtdDecodeChain` and advance session counters without requiring a GPU.
  [[nodiscard]] AtdChunkResult step_probs_host(const std::array<float, kAtdNumTurnClasses>& probs,
                                               bool playing);

  [[nodiscard]] ModelId id() const noexcept override { return id_; }
  [[nodiscard]] std::string_view name() const noexcept override { return name_; }
  [[nodiscard]] ModelKind kind() const noexcept override { return ModelKind::Scorer; }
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
  [[nodiscard]] std::size_t resident_weight_bytes() const noexcept override {
    return weight_bytes_;
  }

  [[nodiscard]] const AtdConfig& config() const noexcept { return cfg_; }
  [[nodiscard]] bool loaded() const noexcept { return loaded_; }

 private:
  struct LinW {
    bool is_nvfp4{false};
    int rows{0};
    int cols{0};
    const void* bf16{nullptr};
    const std::uint8_t* w{nullptr};
    const std::uint8_t* s{nullptr};
    float s2{1.0f};
    const void* bias{nullptr};  // optional BF16 bias [rows]
  };

  struct AudioEncLayerW {
    const void* ln1_w{nullptr};
    const void* ln1_b{nullptr};
    LinW q, k, v, o;
    const void* ln2_w{nullptr};
    const void* ln2_b{nullptr};
    LinW fc1, fc2;
  };

  struct BackboneLayerW {
    bool is_full{false};
    const void* in_ln{nullptr};
    const void* post_ln{nullptr};
    // GDN weights (24 layers)
    LinW gdn_qkv, gdn_z, gdn_out;
    const void* gdn_a{nullptr};
    const void* gdn_b{nullptr};
    const void* gdn_conv{nullptr};
    const float* gdn_a_log{nullptr};
    const float* gdn_dt_bias{nullptr};
    const void* gdn_norm{nullptr};
    // FullAttn weights (8 layers)
    LinW attn_q, attn_k, attn_v, attn_o;
    const void* attn_qn{nullptr};
    const void* attn_kn{nullptr};
    // Dense SwiGLU MLP weights (all 32 layers)
    LinW mlp_gate, mlp_up, mlp_down;
  };

#if GLITTER_HAS_CUDA
  void emit_forward_kernels_gpu(cudaStream_t stream) const;
  bool forward_one_chunk_gpu(const float* pcm_new, std::size_t count, bool playing,
                             const CudaContext& cuda, AtdToken& raw_tok_out,
                             std::array<float, kAtdNumTurnClasses>& logits_out,
                             std::array<float, kAtdNumTurnClasses>& probs_out,
                             double& step_ms_out, std::string* err_out);
  void warm_preroll_head_gpu(const CudaContext& cuda);
  void destroy_cuda_resources() noexcept;
  bool ensure_kv_pages(int needed_tokens, std::string* err_out);
  void release_kv_pages();
  void clear_recurrent_states(const CudaContext& cuda);
  void linear_rows(const LinW& w, const void* x_bf16, void* y_bf16, int rows, cudaStream_t stream,
                   bool apply_bias = true) const;
#endif

  ModelId id_;
  std::string name_;
  AtdConfig cfg_{};
  bool loaded_{false};
  std::size_t weight_bytes_{0};

  // Streaming audio + decode chain state
  AtdStreamingLogMel mel_;
  AtdDecodeChain chain_;
  int next_token_row_{0};
  int engine_chunk_{0};
  int ctx_chunk_{0};
  int ctx_start_chunk_{0};
  int session_chunk_{0};
  int preroll_fed_{0};
  bool preroll_head_done_{false};
  bool preroll_tail_done_{false};
  double last_step_ms_{0.0};
  AtdToken last_decoded_{AtdToken::BgSilent};
  std::vector<float> gpu_pcm_tail_;
  std::int64_t total_samples_seen_{0};
  int gpu_mel_ring_write_{0};

  // Runtime refs
  const CudaContext* cuda_ref_{nullptr};
  KvPagePool* kv_pool_{nullptr};
  TensorBus* bus_ref_{nullptr};
  std::byte* kv_pool_base_{nullptr};
  std::size_t kv_page_bytes_{0};
  std::size_t v_off_in_page_{0};
  int tokens_per_page_{0};

  // GPU weight pointers (living in Glitter's shared WeightArena)
  const void* embed_special_{nullptr};  // [14, hidden] BF16 (rows 0..7 = tied turn_head)
  const void* final_norm_{nullptr};     // [hidden] BF16
  // Audio encoder conv stem + post norm + projector
  const void* conv1_w_{nullptr};  // [480, 1, 3, 3] BF16
  const void* conv1_b_{nullptr};  // [480] BF16
  const void* conv2_w_{nullptr};  // [480, 480, 3, 3] BF16
  const void* conv2_b_{nullptr};  // [480] BF16
  const void* conv3_w_{nullptr};  // [480, 480, 3, 3] BF16
  const void* conv3_b_{nullptr};  // [480] BF16
  LinW conv_out_{};
  std::vector<AudioEncLayerW> aud_layers_;
  const void* aud_ln_post_w_{nullptr};
  const void* aud_ln_post_b_{nullptr};
  LinW aud_proj1_{};
  LinW aud_proj2_{};
  std::vector<BackboneLayerW> layers_;

  // Persistent private GPU state (GDN states + scratch + paged KV block tables + precomputed tables)
  MemorySlab state_slab_;
  MemorySlab scratch_slab_;
  std::vector<float*> gdn_conv_states_;  // 24 layers: [8192 * 4] FP32
  std::vector<float*> gdn_h_states_;     // 24 layers: [32 * 128 * 128] FP32
  std::vector<std::vector<std::uint32_t>> kv_pages_;  // 8 FullAttn layers
  std::vector<std::uint32_t*> kv_block_tables_dev_;
  int max_kv_pages_per_layer_{0};
  void* d_conv1_w_pad16_{nullptr};       // [480, 16] BF16 zero-padded for 16B TC alignment
  void* d_conv2_w_nhwc_{nullptr};        // [480, 9, 480] BF16 pre-transposed at load
  void* d_conv3_w_nhwc_{nullptr};        // [480, 9, 480] BF16 pre-transposed at load
  float* d_aud_rope_cos_{nullptr};       // [39, 32] FP32 precomputed audio RoPE cos
  float* d_aud_rope_sin_{nullptr};       // [39, 32] FP32 precomputed audio RoPE sin
  float* d_bb_rope_inv_freq_{nullptr};   // [32] FP32 precomputed backbone RoPE inv_freq
  float* d_mel_win_{nullptr};            // [400] FP32 periodic Hann window
  float* d_mel_cos_{nullptr};            // [201, 400] FP32 STFT cos table
  float* d_mel_sin_{nullptr};            // [201, 400] FP32 STFT sin table
  float* d_mel_fb_{nullptr};             // [128, 201] FP32 Slaney mel filterbank
  int* d_mel_fb_lo_{nullptr};            // [128] sparse mel start bin
  int* d_mel_fb_hi_{nullptr};            // [128] sparse mel end bin
  float* d_mel_ring_{nullptr};           // [300, 128] FP32 GPU rolling log10-mel ring buffer
  float* d_pcm_5360_{nullptr};           // [5360] FP32 current chunk PCM (240 tail + 5120 new)
  int* d_mel_meta_{nullptr};             // [2] device {ring_write_start, n_valid_frames}
  int* d_pos_start_{nullptr};            // [1] device pos_start for CUDA Graph replay

  // Scratch pointers (sub-allocated from scratch_slab_)
  void* d_cublas_ws_{nullptr};     // 4 MiB fixed cuBLAS workspace (CUDA Graph capture-safe)
  void* d_im2col_{nullptr};        // [2400, 4320] BF16 (~19.8 MiB) NHWC im2col buffer
  void* d_mel_bf16_{nullptr};      // [3, 128, 100]
  void* d_conv1_out_{nullptr};     // [3, 64, 50, 480] NHWC
  void* d_conv2_out_{nullptr};     // [3, 32, 25, 480] NHWC
  void* d_conv3_out_{nullptr};     // [3, 16, 13, 480] NHWC
  void* d_conv_flat_{nullptr};     // [39, 7680]
  void* d_aud_h_{nullptr};         // [39, 1280]
  void* d_aud_norm_{nullptr};      // [39, 1280]
  void* d_aud_q_{nullptr};         // [39, 1280]
  void* d_aud_k_{nullptr};         // [39, 1280]
  void* d_aud_v_{nullptr};         // [39, 1280]
  void* d_aud_attn_{nullptr};      // [39, 1280]
  void* d_aud_ffn_{nullptr};       // [39, 5120]
  void* d_aud_proj1_{nullptr};     // [4, 1280]
  void* d_aud_emb_{nullptr};       // [4, 2560]

  // Backbone 8-token chunk scratch
  void* d_bb_h_{nullptr};          // [8, 2560]
  void* d_bb_norm_{nullptr};       // [8, 2560]
  void* d_bb_qkv_{nullptr};        // [8, 8192]
  void* d_bb_qkv_sm_{nullptr};     // [8, 8192]
  void* d_bb_z_{nullptr};          // [8, 4096]
  void* d_bb_y_{nullptr};          // [8, 4096]
  void* d_bb_attn_q_{nullptr};     // [8, 4096]
  void* d_bb_attn_g_{nullptr};     // [8, 4096]
  void* d_bb_attn_k_{nullptr};     // [8, 1024]
  void* d_bb_attn_v_{nullptr};     // [8, 1024]
  void* d_bb_attn_out_{nullptr};   // [8, 4096]
  void* d_bb_proj_out_{nullptr};   // [8, 2560]
  void* d_bb_mlp_gate_{nullptr};   // [8, 9216]
  void* d_bb_mlp_up_{nullptr};     // [8, 9216]
  float* d_gdn_gate_{nullptr};     // [8, 32]
  float* d_gdn_beta_{nullptr};     // [8, 32]
  float* d_attn_split_o_{nullptr};   // [16, 8, 16, 256] FP32 Split-K attention partials (2 MiB)
  float* d_attn_split_ml_{nullptr};  // [16, 8, 16, 2] FP32 Split-K (max, sum)
  float* d_turn_logits_f32_{nullptr};  // [8]
  std::int32_t* d_token_rows_{nullptr};  // [8]

  // Pinned host staging + full-step CUDA Graph state
  float* h_pcm_5360_{nullptr};
  int* h_mel_meta_{nullptr};
  std::uint16_t* h_mel_bf16_{nullptr};
  std::int32_t* h_tok_rows_{nullptr};
  float* h_logits_f32_{nullptr};
  int* h_pos_start_{nullptr};
  bool use_cuda_graph_{true};
  bool use_cublas_m8_{false};
  bool eager_warmed_{false};
  bool cuda_graph_ready_{false};
#if GLITTER_HAS_CUDA
  cudaGraphExec_t step_graph_exec_{nullptr};
#endif
};

}  // namespace glitter
