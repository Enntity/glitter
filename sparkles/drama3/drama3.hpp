#pragma once

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <deque>
#include <initializer_list>
#include <string>
#include <string_view>
#include <vector>

#include "bpe.hpp"
#include "glitter/cuda_ctx.hpp"
#include "glitter/format.hpp"
#include "glitter/memory.hpp"
#include "glitter/model.hpp"
#include "glitter/sparkle.hpp"
#include "glitter/trt_runner.hpp"

namespace glitter {

inline constexpr double kDrama3FrameMs = 2048.0 * 1000.0 / 44100.0;  // 46.4399 ms
inline constexpr int kDacWindowFrames = 32;
inline constexpr int kDacContextFrames = 11;  // 511 ms causal left context (11 + 21 = 32 TRT window)
inline constexpr int kDacFirstStride = 21;    // 21*2048 = 43008 >= 42336 (Chunk 0 in 1 pass EVEN on Segment 2+ with 0 lead-in!)
inline constexpr int kDacNewStride = 21;      // 21*2048 = 43008 >= 42336 (+672 sample surplus every FlashHead chunk!)
inline constexpr int kDacHopSamples = 2048;
inline constexpr std::uint32_t kDacSampleRate = 44100;
inline constexpr int kDacEncWindowFrames = 640;  // the audio encoder plan's fixed window: 29.7 s
inline constexpr double kDacEncWindowSeconds =
    static_cast<double>(kDacEncWindowFrames) * kDacHopSamples / kDacSampleRate;

/// Code frames a recording of `samples` at 44.1 kHz becomes: one per 2048 samples, a part frame
/// padded with silence as the codec pads it. 0 when there is nothing to encode or the recording is
/// longer than the encoder's window.
[[nodiscard]] constexpr int dac_encode_frames(std::size_t samples) noexcept {
  const std::size_t frames = (samples + kDacHopSamples - 1) / kDacHopSamples;
  return frames > static_cast<std::size_t>(kDacEncWindowFrames) ? 0 : static_cast<int>(frames);
}

/// The ten codebooks of a voice in the layout a voice reference stores: `codes[cb][t]`.
template <typename Stream, typename CodeAt>
void write_voice_codes_json(Stream& os, std::size_t frames, CodeAt&& code_at) {
  os << "[";
  for (int cb = 0; cb < 10; ++cb) {
    os << (cb ? ",[" : "[");
    for (std::size_t t = 0; t < frames; ++t) os << (t ? "," : "") << code_at(cb, t);
    os << "]";
  }
  os << "]";
}

struct Drama3Config {
  int hidden{2048};
  int num_layers{40};
  int full_attn_interval{4};
  int num_q_heads{16};
  int num_kv_heads{2};
  int head_dim{256};
  int rotary_dim{64};
  float rope_theta{10000000.0f};
  float rms_eps{1e-6f};
  int lin_nk{16};
  int lin_nv{32};
  int lin_kd{128};
  int lin_vd{128};
  int num_experts{256};
  int top_k{8};
  int moe_inter{512};
  int shared_inter{512};
  int vocab_size{252288};
  std::uint32_t eos_token_id{248046};
  std::uint32_t sem_start{248099};
  std::uint32_t sem_end{252194};
  int tower_shared{4};
  int tower_residual{9};
  int tower_num_cb{10};
  int tower_vocab{4096};
  int tower_inter{6144};
  int tower_nq{16};
  int tower_nkv{2};
  int tower_hd{256};
  int tower_rotary_dim{64};
  float tower_rope_base{10000000.0f};
  int tower_vq_bb_cb{1};
};

struct Drama3SamplingParams {
  float temperature{1.0f};
  float top_p{0.90f};
  int top_k{30};                  // 30 matches official Drama 3 README & TensorFold (0 = unlimited)
  float tower_temperature{0.0f};  // <=0 inherits `temperature`
  float tower_top_p{0.0f};        // <=0 inherits `top_p`
  int ras_window{16};             // 0 disables RAS; 16 matches official Drama 3
  float ras_temperature{1.0f};
  float ras_top_p{0.95f};
  int ras_top_k{30};
};

/// Whether stopping, the first of `logits`, is the likeliest thing to do. Drawn by chance it can lose even then,
/// and a voice with nothing left to say makes words up.
inline bool line_is_over(const std::vector<float>& logits) {
  return std::max_element(logits.begin(), logits.end()) == logits.begin();
}

/// The most codec frames that `text` can take, read slowly: digits take the longest for what they are.
inline int longest_speech(std::string_view text) { return 64 + 4 * static_cast<int>(text.size()); }

struct Drama3Report {
  double load_secs{0.0};
  std::size_t prompt_len{0};
  double prefill_ms{0.0};
  std::size_t frames_generated{0};
  double avg_backbone_ms{0.0};
  double avg_tower_ms{0.0};
  double avg_total_frame_ms{0.0};
  double dac_decode_ms{0.0};
  double realtime_factor_x{0.0};
  double gb10_duty_pct{0.0};
  float rms{0.0f};
  float peak{0.0f};
  bool graph_captured{false};
};

/// Native Glitter Fish Audio Drama 3 NVFP4 + Fish DAC TRT ModelSlot.
///
/// Shares Glitter's WeightArena, KvPagePool (for the 10 FullAttn layers),
/// Scratchpad, and primary CUDA stream with all co-resident models.
/// Of a layer in 8 bits with a BF16 scale per 32 weights. 0: it is only read as it is.
constexpr std::size_t q8_bytes(std::size_t rows, std::size_t cols) {
  return rows % 2 || cols % 32 ? 0 : (rows * cols + rows * cols / 16 + 255) & ~std::size_t{255};
}

class Drama3ModelSlot final : public ModelSlot {
 public:
  Drama3ModelSlot(ModelId id, std::string name);
  ~Drama3ModelSlot() override;

  Drama3ModelSlot(const Drama3ModelSlot&) = delete;
  Drama3ModelSlot& operator=(const Drama3ModelSlot&) = delete;

  [[nodiscard]] bool load(const std::string& glit_path, const std::string& dac_plan_path,
                          WeightArena& arena, KvPagePool& kv_pool, const CudaContext& cuda,
                          int max_seq_len = 1024, std::string* err_out = nullptr);

  [[nodiscard]] bool begin_utterance(
      const std::vector<std::array<std::uint32_t, 11>>& prompt_frames, const CudaContext& cuda,
      float temperature = 1.0f, float top_p = 0.9f, std::uint64_t seed = 42,
      std::string* err_out = nullptr, int cache_prefix_len = 0,
      const std::vector<std::array<std::uint32_t, 11>>* uncond_frames = nullptr,
      float cfg_gamma = 1.0f, const Drama3SamplingParams* sampling_override = nullptr);

  void reset_conversation() noexcept {
    conv_history_.clear();
    active_utterance_text_.clear();
    record_active_turn_ = false;
  }
  void commit_current_turn_to_history();
  [[nodiscard]] std::size_t conversation_history_turns() const noexcept {
    return conv_history_.size();
  }
  [[nodiscard]] std::size_t conversation_history_frames() const noexcept {
    std::size_t n = 0;
    for (const auto& t : conv_history_) n += t.frames.size();
    return n;
  }

  static constexpr std::size_t kMaxPrefixCacheSlots = 8;

  void invalidate_prefix_cache() noexcept {
    for (auto& slot : prefix_cache_) {
      slot.valid = false;
      slot.len = 0;
      slot.last_use = 0;
      slot.frames.clear();
    }
    prefix_cache_clock_ = 0;
  }
  [[nodiscard]] bool last_prefix_cache_hit() const noexcept { return last_prefix_cache_hit_; }
  [[nodiscard]] int prefix_cache_slots_valid() const noexcept {
    int count = 0;
    for (const auto& slot : prefix_cache_) {
      if (slot.valid) ++count;
    }
    return count;
  }

  /// Execute ONE voice frame (~14 ms on GB10) returning `(frame, backbone_ms, tower_ms)`.
  /// Sets `eof_out = true` when EOS or max_seq_len is hit.
  [[nodiscard]] bool step_frame(const CudaContext& cuda, bool stop_on_eos,
                                std::array<std::uint32_t, 11>& frame_out, double* bb_ms_out,
                                double* tw_ms_out, bool* eof_out, std::string* err_out = nullptr);

  /// Streaming causal Fish DAC TRT decode (1..=16 frames with 16-frame overlap -> 0 boundary clicks).
  [[nodiscard]] bool decode_dac_chunk(const std::vector<std::array<std::uint32_t, 10>>& new_frames,
                                      const CudaContext& cuda, std::vector<float>& pcm_44k_out,
                                      double* dac_ms_out = nullptr, std::string* err_out = nullptr);

  /// A recording (mono, 44.1 kHz) -> the ten codebooks a voice reference stores, `codes[cb][t]`.
  /// The encoder plan is loaded for the call and let go after it: it serves one recorded voice at
  /// a time, and a box that is not making one does not hold it.
  [[nodiscard]] bool encode_dac(const float* pcm_44k, std::size_t samples, const CudaContext& cuda,
                                std::array<std::vector<std::uint32_t>, 10>& codes_out,
                                double* enc_ms_out = nullptr, std::string* err_out = nullptr);
  [[nodiscard]] bool can_encode_audio() const noexcept { return !dac_enc_plan_path_.empty(); }

  [[nodiscard]] bool decode_all_dac(const std::vector<std::array<std::uint32_t, 11>>& frames,
                                    const CudaContext& cuda, std::vector<float>& pcm_44k_out,
                                    double* dac_ms_out = nullptr, std::string* err_out = nullptr);

  void reset_utterance(KvPagePool& kv_pool);

  // ModelSlot interface for Glitter's unified single-stream QuantumScheduler:
  [[nodiscard]] ModelId id() const noexcept override { return id_; }
  [[nodiscard]] std::string_view name() const noexcept override { return name_; }
  [[nodiscard]] ModelKind kind() const noexcept override { return ModelKind::Tts; }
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

  // Streaming scheduler state helpers (used by unified voice+video coordinator):
  void set_playback_clock(std::int64_t audio_cursor_us) noexcept { audio_cursor_us_ = audio_cursor_us; }
  void consume_audio_ms(double ms) noexcept { buffered_audio_ms_ = std::max(0.0, buffered_audio_ms_ - ms); }
  [[nodiscard]] double buffered_audio_ms() const noexcept { return buffered_audio_ms_; }
  [[nodiscard]] bool utterance_active() const noexcept { return active_; }
  [[nodiscard]] bool graph_captured() const noexcept { return graph_captured_; }
  [[nodiscard]] bool tower_graph_captured() const noexcept { return tower_graph_captured_; }
  [[nodiscard]] bool cfg_active() const noexcept { return cfg_active_; }
  [[nodiscard]] float active_cfg_gamma() const noexcept { return cfg_active_ ? cfg_gamma_ : 1.0f; }
  [[nodiscard]] std::size_t weight_bytes() const noexcept { return weight_bytes_; }
  [[nodiscard]] double last_prefill_ms() const noexcept { return last_prefill_ms_; }
  [[nodiscard]] const Drama3Config& config() const noexcept { return cfg_; }
  [[nodiscard]] const std::vector<std::array<std::uint32_t, 11>>& emitted_frames() const noexcept {
    return emitted_frames_;
  }
  [[nodiscard]] std::vector<float>& pcm_44k_stream() noexcept { return pcm_44k_stream_; }
  [[nodiscard]] double total_bb_ms() const noexcept { return sum_bb_ms_; }
  [[nodiscard]] double total_tw_ms() const noexcept { return sum_tw_ms_; }
  [[nodiscard]] double total_dac_ms() const noexcept { return sum_dac_ms_; }
  [[nodiscard]] int timed_frames() const noexcept { return timed_frames_; }
  void set_max_gen_frames(int n) noexcept { max_gen_frames_ = n; }
  void set_stop_on_eos(bool v) noexcept { stop_on_eos_ = v; }

 private:
  struct DramaLinW {
    bool is_nvfp4{false};
    int rows{0};
    int cols{0};
    const void* bf16{nullptr};
    const std::uint8_t* w{nullptr};
    const std::uint8_t* s{nullptr};
    float s2{1.0f};
    const std::int8_t* q8{nullptr};  // the same weights again, for one row at a time
    const void* q8_scale{nullptr};
  };
  struct MoeSlabW {
    const std::uint8_t* w{nullptr};
    const std::uint8_t* s{nullptr};
    const float* s2{nullptr};
  };
  struct BackboneLayerW {
    bool is_full{false};
    const void* in_ln{nullptr};
    const void* post_ln{nullptr};
    const void* router{nullptr};
    const void* sh_gate{nullptr};
    DramaLinW sh_g, sh_u, sh_d;
    MoeSlabW moe_g, moe_u, moe_d;
    const std::int32_t* moe_remap{nullptr};  // optional [num_experts] -> compact slab index (-1 if pruned)
    // GDN
    DramaLinW gdn_qkv, gdn_z, gdn_out;
    const void* gdn_a{nullptr};
    const void* gdn_b{nullptr};
    const void* gdn_conv{nullptr};
    const float* gdn_a_log{nullptr};
    const float* gdn_dt_bias{nullptr};
    const void* gdn_norm{nullptr};
    // FullAttn
    DramaLinW attn_q, attn_k, attn_v, attn_o;
    const void* attn_qn{nullptr};
    const void* attn_kn{nullptr};
  };
  struct TowerLayerW {
    const void* tok_emb{nullptr};
    const void* enorm{nullptr};
    const void* hnorm{nullptr};
    const void* in_ln{nullptr};
    const void* qn{nullptr};
    const void* kn{nullptr};
    const void* post_ln{nullptr};
    const void* fin_ln{nullptr};
    DramaLinW eh, qkv, o, w1, w3, w2;
  };

  struct TowerStepArgs {
    std::uint32_t cb0;
    std::uint32_t is_sem;
    float inv_temp;
    float top_p;
    float rand_u[16];
  };

#if GLITTER_HAS_CUDA
  void launch_lin_rows(void* out_bf16, const void* x_bf16, const DramaLinW& lin, int rows, int M,
                       int K, cudaStream_t stream);
  void launch_lin_swiglu(void* out_bf16, const void* x_bf16, const DramaLinW& gate,
                         const DramaLinW& up, void* scratch_up_bf16, int rows, int M, int K,
                         cudaStream_t stream);
  /// Consecutive rows of one text, with what was there before them. In a recorded graph its place is on the device.
  struct Sequence {
    int rows;
    float *gdn_h, *gdn_conv;
    const std::uint32_t* pages;
    int pos_start;
    const int* pos_dev;
  };
  void run_backbone_layers(std::initializer_list<Sequence> sequences, void* x_in_out, void* act_buf,
                           cudaStream_t stream);
  void run_tower_layer(const TowerLayerW& l, int layer_idx, const void* h_in, void* h_out,
                       int rows, int pos_start, const int* pos_dev, bool has_shared,
                       const std::uint32_t* code_ids_dev, const std::uint32_t* is_sem_dev,
                       const void* shared_in_dev, void* act_buf, std::size_t act_cap,
                       cudaStream_t stream);
  // One frame's work. It reads all that changes from the GPU, so it can be recorded once.
  void run_decode_body(cudaStream_t stream);
  void run_cfg_decode_body(cudaStream_t stream);
  void run_tower_decode_body(cudaStream_t stream);
  bool sample_sem_and_run_tower(std::array<std::uint32_t, 11>& out_frame,
                                cudaStream_t stream);
#endif
  bool ensure_pages_for(std::vector<std::vector<std::uint32_t>>& pages,
                        std::uint32_t* bt_dev, int seq_len, KvPagePool& kv_pool,
                        const CudaContext& cuda);
  bool ensure_fullattn_pages(int seq_len, KvPagePool& kv_pool, const CudaContext& cuda);

  ModelId id_;
  std::string name_;
  Drama3Config cfg_{};
  int max_seq_len_{1024};
  std::size_t weight_bytes_{0};
  int tokens_per_page_{1};
  std::size_t v_off_in_page_{0};
  std::size_t kv_page_bytes_{0};
  std::byte* kv_pool_base_{nullptr};
  KvPagePool* kv_pool_{nullptr};

  // Resident weights inside shared WeightArena
  const void* embed_tokens_{nullptr};
  const void* final_norm_{nullptr};
  const void* cb_embed_{nullptr};
  DramaLinW sem_head_{};
  int sem_head_padded_rows_{4112};
  std::vector<BackboneLayerW> bb_layers_;
  std::vector<TowerLayerW> tower_shared_;
  std::vector<TowerLayerW> tower_res_;
  std::vector<DramaLinW> cb_heads_;

  // Persistent GPU state (GDN states, FullAttn block tables, Tower KV, decode graph slab, DAC)
  MemorySlab tower_q8_slab_;
  MemorySlab state_slab_;
  float* gdn_h_state_{nullptr};          // 30 x [32, 128, 128] FP32 (conditioned seq 0)
  float* gdn_conv_state_{nullptr};       // 30 x [8192, 4] FP32 (conditioned seq 0)
  float* unc_gdn_h_state_{nullptr};      // 30 x [32, 128, 128] FP32 (unconditioned CFG seq 1)
  float* unc_gdn_conv_state_{nullptr};   // 30 x [8192, 4] FP32 (unconditioned CFG seq 1)
  std::uint32_t* fa_block_tables_dev_{nullptr};      // 10 x max_pages (seq 0)
  std::uint32_t* unc_fa_block_tables_dev_{nullptr};  // 10 x max_pages (seq 1)
  int max_pages_per_layer_{0};
  std::vector<std::vector<std::uint32_t>> fa_pages_;      // 10 layers (seq 0)
  std::vector<std::vector<std::uint32_t>> unc_fa_pages_;  // 10 layers (seq 1)
  void* tower_k_cache_{nullptr};     // 13 x [max_seq, 512] BF16
  void* tower_v_cache_{nullptr};     // 13 x [max_seq, 512] BF16

  // Fixed-address decode buffers (sized for B=2 batched CFG + B=1 Tower, 100% CUDA-graphed)
  std::uint32_t* dec_frame_dev_{nullptr};      // [2 * 11] u32
  int* dec_pos_dev_{nullptr};                  // [2] int ([0]=cond_pos, [1]=unc_pos)
  void* dec_x_dev_{nullptr};                   // [2 * 2048] BF16
  void* dec_hidden_out_{nullptr};              // [2 * 2048] BF16
  void* dec_sem_logits_dev_{nullptr};          // [2 * max(sem_rows, tower_vocab)] BF16
  void* dec_tw_shared_in_{nullptr};            // [2048] BF16
  void* dec_tw_ha_{nullptr};                   // [2048] BF16
  void* dec_tw_hb_{nullptr};                   // [2048] BF16
  TowerStepArgs* dec_tower_args_dev_{nullptr}; // [1] TowerStepArgs
  std::uint32_t* dec_res_codes_dev_{nullptr};  // [16] u32
  void* dec_bb_scratch_{nullptr};              // fixed backbone scratch for M=1/M=2 graph
  void* dec_tw_scratch_{nullptr};              // fixed tower scratch for M=1 graph
  void* prefill_scratch_{nullptr};             // reusable prefill scratch
  std::size_t prefill_scratch_bytes_{0};
  void* prefill_dequant_buf_{nullptr};         // 40 MiB reusable dequant scratch for prefill GEMM
  std::size_t prefill_dequant_bytes_{0};
  void* dac_codes_dev_{nullptr};               // [10 * 32] i32
  void* dac_pcm_dev_{nullptr};                 // [32 * 2048] f32

  TrtPlanRunner dac_trt_;
  std::string dac_enc_plan_path_;  // empty: this pack carries no audio encoder
  std::vector<std::array<std::uint32_t, 10>> dac_history_;
  std::vector<std::array<std::uint32_t, 10>> dac_pending_;

#if GLITTER_HAS_CUDA
  CudaGraphSlot bb_decode_graph_;
  CudaGraphSlot bb_cfg_decode_graph_;
  CudaGraphSlot tower_decode_graph_;
  std::uint16_t* pinned_sem_logits_{nullptr};
  std::uint32_t* pinned_res_codes_{nullptr};
  TowerStepArgs* pinned_tower_args_{nullptr};
#endif
  bool graph_captured_{false};
  bool tower_graph_captured_{false};

  // Active utterance state
  bool active_{false};
  int next_pos_{0};
  int unc_next_pos_{0};
  bool cfg_active_{false};
  float cfg_gamma_{1.0f};
  float default_cfg_gamma_{1.0f};
  int max_gen_frames_{200};
  bool stop_on_eos_{true};
  Drama3SamplingParams sampling_{};
#if GLITTER_HAS_CUDA
  float temperature_{1.0f};
  float top_p_{0.9f};
  std::uint64_t rng_{42};
  std::array<std::uint32_t, 11> pending_frame_{};
#endif
  std::deque<int> ras_window_;
  std::deque<Drama3ConvTurn> conv_history_;
  std::string active_utterance_text_;
  bool record_active_turn_{false};
  int max_history_frames_{380};
  int max_history_turns_{4};
  bool has_pending_frame_{false};
  std::vector<std::array<std::uint32_t, 11>> emitted_frames_;
  std::vector<float> pcm_44k_stream_;

  // Telemetry & real-time pacing
  double last_prefill_ms_{0.0};
  double sum_bb_ms_{0.0};
  double sum_tw_ms_{0.0};
  double sum_dac_ms_{0.0};
  int timed_frames_{0};
  double buffered_audio_ms_{0.0};
  std::int64_t audio_cursor_us_{0};

  // Multi-slot voice-reference prefix KV/GDN snapshots (bit-exact across utterances & voice registers;
  // ~87 MiB per hot take -> up to 8 takes permanently warm in VRAM with <1 ms D2D restore).
  struct PrefixCacheSlot {
    MemorySlab slab;
    float* gdn_h{nullptr};
    float* gdn_conv{nullptr};
    std::byte* fa_kv{nullptr};
    std::uint16_t* tw_k{nullptr};
    std::uint16_t* tw_v{nullptr};
    int cap_len{0};
    int cap_pages{0};
    int len{0};
    bool valid{false};
    std::uint64_t last_use{0};
    std::vector<std::array<std::uint32_t, 11>> frames;
  };
  std::array<PrefixCacheSlot, kMaxPrefixCacheSlots> prefix_cache_{};
  std::uint64_t prefix_cache_clock_{0};
  /// What was kept of the first `len` frames of this prompt, which counts as a use of it.
  PrefixCacheSlot* kept_prefix(const std::vector<std::array<std::uint32_t, 11>>& prompt, int len);
  bool last_prefix_cache_hit_{false};

  // Sparkle runtime & prompt state
  Drama3PromptBuilder prompt_builder_;
  bool prompt_loaded_{false};
  std::string entity_{"default"};
  const CudaContext* cuda_ref_{nullptr};
  TensorBus* bus_ref_{nullptr};
  const GpuYieldHook* gpu_yield_{nullptr};
  std::size_t pcm_read_cursor_{0};
  std::size_t last_prompt_frames_{0};
  bool staged_paused_{false};
};

}  // namespace glitter
