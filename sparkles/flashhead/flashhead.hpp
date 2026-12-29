#pragma once

#include <array>
#include <chrono>
#include <cstdint>
#include <deque>
#include <functional>
#include <string>
#include <vector>
#include <unordered_map>

#include "glitter/border_tone.hpp"
#include "glitter/idle_pacing.hpp"
#include "glitter/cuda_ctx.hpp"
#include "glitter/format.hpp"
#include "glitter/portrait_pull.hpp"
#include "glitter/way_between.hpp"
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

/// Dynamically forged (LTX-2.x -> FlashHead bookended) RGB24 gesture/idle clip stored in RAM & disk.
struct DynamicClip {
  std::string id;
  std::string entity;
  std::string scene;
  std::string category{"gesture"};  // "gesture" | "idle" | "emotion"
  std::string mood{"warm"};
  std::string prompt;
  int num_frames{0};  // multiple of 3 (>= 9)
  bool one_shot{true};
  std::string disk_path;
  std::vector<std::uint8_t> rgb;  // [num_frames * 512 * 512 * 3], or the beginning of that while it is filmed
  double jump{0.0};  // of one she rests on, the largest step between two of its pictures

  [[nodiscard]] int filmed() const noexcept { return static_cast<int>(rgb.size() / (512 * 512 * 3)); }
};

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

  /// How firmly a block keeps the pose it starts from. The others go a way instead: to her portrait while she
  /// speaks, and home, to its very end.
  enum class Pose { Free, Kept, Led, Home };
  /// Stage 2 of speech video chunk: Execute ONE of 4 distilled DiT steps + GPU noise + Euler update.
  [[nodiscard]] bool run_dit_step(int step_idx, const CudaContext& cuda, double* step_ms_out = nullptr,
                                  std::string* err_out = nullptr, Pose pose = Pose::Free,
                                  const std::vector<std::uint16_t>* way = nullptr);

  /// Nine pictures that follow each other as the two latents a block begins with, and the encoder's part of it.
  [[nodiscard]] bool encode_nine(const std::uint8_t* rgb_9f, const CudaContext& cuda,
                                 std::vector<std::uint16_t>& two, std::string* err_out);
  [[nodiscard]] bool run_enc9(const CudaContext& cuda, std::vector<std::uint16_t>& two, std::string* err_out);

  /// The latents of a block in which she moves from one picture, that was shown just before, to another.
  /// While she speaks a block shows only 15 of its pictures at first. If she were still on her way then, the next
  /// one would snap to its portrait. So with `end`, that portrait, she is there by the last third of the block.
  [[nodiscard]] bool lead_to(const std::uint8_t* from, const std::uint8_t* to, const CudaContext& cuda,
                             std::vector<std::uint16_t>& way, std::string* err_out,
                             const std::vector<std::uint16_t>* end = nullptr);

  /// Stage 3 of speech video chunk: TRT LTX-VAE 24f decode + GPU CIE Lab lock (+ optional TRT 9f motion enc).
  [[nodiscard]] bool finish_speech_chunk_rgb(const float* color_lab_opt, const CudaContext& cuda,
                                             std::vector<std::uint8_t>& rgb_out,
                                             std::vector<std::uint16_t>& next_motion_out,
                                             double* vae_ms_out = nullptr,
                                             std::string* err_out = nullptr,
                                             bool defer_enc9 = false);

  /// Convenience full speech chunk (begin + 4 DiT steps + finish), that goes `way` if there is one.
  [[nodiscard]] bool render_speech_chunk(const float* audio_2s_16k,
                                         const std::vector<std::uint16_t>& ref_anchor_bf16,
                                         const std::vector<std::uint16_t>& motion_prefix_bf16,
                                         const float* color_lab_opt, const CudaContext& cuda,
                                         std::vector<std::uint8_t>& rgb_out,
                                         std::vector<std::uint16_t>& next_motion_out,
                                         VideoChunkTimings* timings_out = nullptr,
                                         std::string* err_out = nullptr,
                                         const std::vector<std::uint16_t>* way = nullptr);

  /// Encode exact 9-frame RGB history `[9, 512, 512, 3]` into `[1f, 8f]` causal motion_prefix via
  /// TRT LTX-VAE (~4 ms) so speech/bridge transitions continue pixel-exactly from the last displayed frame.
  /// Deferred, it is encoded when something needs it.
  [[nodiscard]] bool sync_motion_prefix_from_rgb9(const std::uint8_t* rgb_9f,
                                                  const CudaContext& cuda,
                                                  std::string* err_out = nullptr, bool defer = false);

  /// Dynamically anchor FlashHead onto ANY live 512x512 RGB frame (e.g. LTX-2.3 handoff or an
  /// avatar-pack home.png) in ~4-8 ms using existing TRT `vae_enc9_trt_`, optionally carrying exact
  /// 9-frame trailing motion from `tail9_opt` for zero-cut LTX-2.3 -> FlashHead handoffs!
  [[nodiscard]] bool set_live_anchor_rgb(const std::uint8_t* rgb_512,
                                         const std::uint8_t* tail9_opt, std::string scene_id,
                                         const CudaContext& cuda,
                                         std::string* err_out = nullptr);

  /// Encode one 512x512 RGB portrait into the `[128, 5, 16, 16]` BF16 studio anchor an avatar bank
  /// stores, with the same TRT `vae_enc9_trt_` pass as `set_live_anchor_rgb`. The live stage is left
  /// exactly as it was, so a new avatar can be built while another is on screen.
  [[nodiscard]] bool encode_anchor_rgb(const std::uint8_t* rgb_512, const CudaContext& cuda,
                                       std::vector<std::uint16_t>& anchor_out,
                                       std::string* err_out = nullptr);

  /// Load the 33-frame LTX-VAE encoder that turns a filmed clip into bank chunks. Optional: an
  /// engine without the plan keeps filmed clips as raw frames.
  [[nodiscard]] bool load_clip_encoder(const std::string& vae_enc33_plan, const CudaContext& cuda,
                                       std::string* err_out = nullptr);
  [[nodiscard]] bool can_encode_clips() const noexcept { return vae_enc33_trt_.valid(); }

  /// Encode `num_frames` 512x512 RGB frames into the `[128, 5 * chunks, 16, 16]` BF16 latents an
  /// avatar bank stores for a clip: 24 frames a chunk, each encoded together with the 9 frames
  /// before it (the first frame stands in ahead of the clip, the last one fills the final chunk).
  /// The live stage is left exactly as it was. `block` gets each chunk as soon as it is encoded.
  using LatentBlock = std::function<bool(int chunk, int chunks, const std::vector<std::uint16_t>& latents)>;
  [[nodiscard]] bool encode_clip_rgb(const std::uint8_t* rgb, int num_frames, const CudaContext& cuda,
                                     std::vector<std::uint16_t>& latents_out,
                                     std::string* err_out = nullptr, const LatentBlock& block = {});

  /// Leave ad-hoc live-scene mode and restore the canonical WanderBank studio anchor.
  void restore_bank_anchor(const std::string& mood_opt = {});

  /// Render one standalone silent 24f FlashHead settle chunk bridging `tail9_rgb` smoothly back onto
  /// `anchor_rgb_opt` (or current live anchor) — used to bookend LTX-2.3 forged gestures!
  [[nodiscard]] bool render_settle_from_rgb9(const std::uint8_t* tail9_rgb,
                                             const std::uint8_t* anchor_rgb_opt,
                                             const CudaContext& cuda,
                                             std::vector<std::uint8_t>& rgb_24f_out,
                                             double* ms_out = nullptr,
                                             std::string* err_out = nullptr);

  /// Render a standalone 24f FlashHead speech chunk completely isolated from live call state.
  /// Never touches live queues (`pending_speech_audio_`, `rendered_chunks_`), live scene anchor
  /// (`live_scene_mode_`, `cur_ref_anchor_`), or `stage_`. Refuses cleanly if live speech is active.
  [[nodiscard]] bool render_offscreen_speech_chunk(
      const float* audio_2s_16k, const std::uint8_t* tail9_rgb_opt,
      const std::uint8_t* anchor_rgb_opt, const std::vector<std::uint16_t>* prev_motion_opt,
      const CudaContext& cuda, std::vector<std::uint8_t>& rgb_24f_out,
      std::vector<std::uint16_t>& next_motion_out, double* ms_out = nullptr,
      std::string* err_out = nullptr);

  /// Hot-register a dynamically forged gesture/idle clip into FlashHead's expanding avatar pack
  /// (and optionally persist it under `<save_dir>/<entity>/gestures/<id>.glitclip`).
  [[nodiscard]] bool register_dynamic_clip(DynamicClip clip, const std::string& save_dir = {},
                                           std::string* err_out = nullptr, bool persist = true);

  /// A film is shown while it is made: more frames of a clip that has only its beginning yet.
  [[nodiscard]] bool extend_dynamic_clip(const std::string& id, int at, const std::uint8_t* rgb, int frames);
  /// No more of it comes. What there is of it is the clip.
  void end_dynamic_clip(const std::string& id);
  /// The clip on screen still being filmed, and whether its next frames are missing.
  [[nodiscard]] bool plays_film() const { return film_on_screen() != nullptr; }
  [[nodiscard]] bool film_behind() const;

  /// Reload persisted `.glitclip` dynamic gestures from `<dir>/<entity>/gestures/`.
  int load_dynamic_pack(const std::string& dir, const std::string& entity_filter = {});
  /// Drop a filmed clip's raw frames, in memory and on disk: its avatar's bank now holds it.
  void forget_dynamic_clip(const std::string& id);
  void forget_scene_clips();

  [[nodiscard]] bool live_scene_mode() const noexcept { return live_scene_mode_; }
  [[nodiscard]] const std::string& live_scene_id() const noexcept { return live_scene_id_; }
  [[nodiscard]] const std::vector<std::uint8_t>& live_anchor_rgb() const noexcept {
    return live_anchor_rgb_;
  }
  [[nodiscard]] const std::unordered_map<std::string, DynamicClip>& dynamic_clips() const noexcept {
    return dynamic_clips_;
  }

  /// Whether a smooth FlashHead DiT transition chunk is needed before the next idle clip
  /// (either a cross-anchor mood change like warm -> angry, or bridging mid-base-idle to home
  /// for a queued action gesture). Never preempts an active one-shot gesture clip mid-flight.
  [[nodiscard]] bool wants_base_idle_bridge() const noexcept;
  // A studio pack with a decoded home can go there from any pose in one silent block.
  [[nodiscard]] bool can_return_home() const noexcept {
    return home_of(settle_target_anchor_);
  }
  [[nodiscard]] std::string desired_next_idle_anchor() const;

  // Unified micro-quantum scheduler interface (preemptible between every DiT step & VAE decode!)
  void attach_wander_bank(const WanderBank* bank, std::string mood = "neutral");
  void queue_speech_chunk(std::vector<float> audio_2s_16k, int valid_frames = kChunkFrames);
  void request_settle_chunk();
  void request_idle_chunk();
  void enqueue_gesture(std::string gesture, bool asked = false);
  /// A new direction replaces moods still waiting. Gestures stay, also one the bank does not hold yet.
  void drop_pending_moods();
  /// The caller speaks up. A gesture they asked for still comes, whatever they say while they wait for it.
  void drop_unasked_gestures();
  /// Takes back a gesture that was asked for and has not begun yet.
  void drop_gesture(std::string_view gesture);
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

  /// Run any deferred live 9-frame motion encode now, so `vae_enc_in_fp16_` can be borrowed for
  /// offscreen work with live continuity preserved bit-for-bit.
  [[nodiscard]] bool flush_deferred_enc9(const CudaContext& cuda, std::string* err_out);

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
  MemorySlab pictures_slab_;
  MemorySlab clip_enc_slab_;  // 33-frame clip encoder I/O, only when its plan is loaded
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
  float* lab_stats_f32_{nullptr};  // one row per frame, then the nine that seeded motion
  bool ease_color_{false};
  void* vae_enc_in_fp16_{nullptr};
  void* vae_enc_out_fp16_{nullptr};
  std::uint8_t* rgb_u8_{nullptr};  // in memory both sides reach

  TrtPlanRunner wav2vec_trt_;
  TrtPlanRunner vae_dec_trt_;
  TrtPlanRunner vae_enc9_trt_;
  TrtPlanRunner vae_enc33_trt_;

#if GLITTER_HAS_CUDA
  CudaGraphSlot dit_step_graph_;
#endif

  // Unified scheduler streaming state
  const WanderBank* bank_{nullptr};
  // Bank scoped. A still identity reference and a causal video of that
  // still need not have the same temporal latents.
  struct Home {
    std::vector<std::uint16_t> video;
    std::vector<std::uint8_t> rgb;
    std::array<float, 6> lab;
  };
  std::unordered_map<std::string, Home> homes_;
  Home live_home_;  // the picture of the live scene, when there is one
  struct Scene {
    std::string image;  // the file of its picture
    std::vector<std::uint8_t> portrait;  // and what she sees of it
    Home home;
  };
  Scene next_;  // the one she is about to enter
  bool prepare_scene(const std::string& image, std::string* err_out);
  /// A figure whose mouth is a drawn line speaks from a picture with it open, in a scene as at home (`face.<mood>`).
  bool scene_face_{false};
  bool scene_face(const std::string& image, std::string* err_out);
  void load_scene_face();
  /// What she looks like in it when she says nothing.
  [[nodiscard]] const std::vector<std::uint16_t>& quiet_face() const noexcept {
    return scene_face_ && !live_home_.video.empty() ? live_home_.video : cur_ref_anchor_;
  }
  /// In a live scene she rests on films of herself there, as she does at home. They are kept beside its picture, in the
  /// form of a pack's, for the next time she goes there.
  static constexpr std::size_t kRests = 5;
  std::string scene_image_;
  int rests_{0};  // films there have been for this scene
  bool rest_on(const std::string& scene, int block, int blocks, const std::vector<std::uint16_t>& latents, std::string* err_out);
  [[nodiscard]] static bool jumps_in(const std::uint8_t* rgb, int frames);
  [[nodiscard]] std::string next_rest() const { return "rest-" + std::to_string(rests_ + 1); }
  /// One that broke off is as long as it got: she would wait for the rest of it for ever.
  void end_rest() { end_dynamic_clip(next_rest()); }
  bool load_rests(std::string* err_out);
  [[nodiscard]] bool rests_here() const;
  bool my_turn(const CudaContext& cuda, std::string* err_out);
  void pull_to(const std::vector<std::uint16_t>& video);
  bool encode_still(const std::uint8_t* rgb, const CudaContext& cuda, std::vector<std::uint16_t>& video);
  void prepare_homes();
  bool make_home(const std::uint8_t* rgb, const CudaContext& cuda, Home& home, bool in_turns = false);
  // Where a clip starts and ends: the picture of the scene she is in, else the pack's own.
  [[nodiscard]] const Home* home_of(const std::string& anchor) const noexcept {
    if (live_scene_mode_) return live_home_.rgb.empty() ? nullptr : &live_home_;
    const auto it = homes_.find(anchor);
    return it == homes_.end() ? nullptr : &it->second;
  }
  /// A film made during a call ends with the hands down, but seldom quite at home. From there the
  /// next clip would start with a cut.
  [[nodiscard]] static bool ends_at(const std::vector<std::uint8_t>& last, const Home& home) noexcept;
  std::string mood_{"neutral"};
  std::vector<std::uint16_t> cur_ref_anchor_;
  std::vector<std::uint16_t> cur_motion_prefix_;
  bool has_color_lab_{false};
  float cur_color_lab_[6]{};
  bool live_scene_mode_{false};
  std::string live_scene_id_;
  std::vector<std::uint8_t> live_anchor_rgb_;
  std::vector<std::uint16_t> offscreen_next_motion_;
  std::unordered_map<std::string, DynamicClip> dynamic_clips_;
  [[nodiscard]] const DynamicClip* film_on_screen() const;
  int clip_frame_{0};  // of a filmed clip, the next to play. It counts from the clip's first block on
  void leave_clip();
  std::string dynamic_pack_dir_;

  // Settle/bridge transitions, deduplicated full-frame gestures, & calm base-presence pacing
  bool cur_chunk_is_settle_{false};
  int pending_settle_chunks_{0};
  std::string current_surface_anchor_{"neutral"};  // where she is: empty once a clip has left her somewhere else
  std::string settle_target_anchor_{"neutral"};
  std::vector<std::uint8_t> handoff_blend_frame_;  // 512x512x3 RGB for cosine seam/scene crossfade
  int handoff_blend_frames_{4};                    // 4f normal micro-feather, 8f scene crossfade
  // Per-bank silent diffusion loop. Never published as an authored gesture.
  DynamicClip rest_;
  std::vector<std::vector<std::uint16_t>> rest_prefixes_;
  int rest_runs_{};
  int rest_cursor_{};
  struct IdleDecode {
    std::vector<std::uint16_t> latents;
    std::vector<std::uint16_t> prefix;
    std::vector<std::uint8_t> rgb;
  };
  std::deque<IdleDecode> idle_decode_cache_;
  int idle_cache_limit_{};
  std::unordered_map<std::string, IdleActivity> idle_activity_;
  struct IdleCacheAt {
    int pass{};
    std::size_t clip{};
    int block{};
    IdleActivity activity{};
  } idle_cache_at_;  // the next block to keep decoded
  void forget_idle_cache() {
    idle_decode_cache_.clear();
    idle_activity_.clear();
    idle_cache_at_ = {};
  }
  std::vector<std::uint8_t> last_idle_frame_;      // trailing frame of last idle chunk
  std::vector<std::uint8_t> last_speech_frame_;    // trailing frame of last speech chunk
  std::vector<std::uint8_t> speech_blend_frame_;   // source frame for smooth mood/scene crossfade
  int speech_blend_frames_{6};                     // 6f mood/handoff, 8f scene crossfade
  bool cur_chunk_blend_from_prev_{false};
  bool cur_chunk_goes_home_{false};
  Pose cur_pose_{Pose::Free};
  std::vector<std::uint16_t> cur_way_;
  static constexpr int kSpokenWay = 16;  // pictures, and she is there two before the last
  WayAhead way_ahead_;
  bool cur_chunk_rests_{false};
  // While a gesture somebody asked for is made she comes home and stays there. The film starts at home,
  // so it can follow any of these blocks. They are rendered once for each pack.
  static constexpr int kWaitFrames = 3 * kChunkFrames;
  std::chrono::steady_clock::time_point waits_until_{};
  [[nodiscard]] bool waits_at_home() const noexcept { return std::chrono::steady_clock::now() < waits_until_; }
  bool cur_chunk_waits_{false};
  DynamicClip wait_;
  [[nodiscard]] bool stays_home() const noexcept;
  std::vector<std::uint16_t> last_portrait_, portrait_before_;  // what the block before was made from, and the one before that
  bool at_live_home_{false};  // the last frame rendered is the scene's own picture
  /// Blocks since she was last at it. Each is made from the one before, and flaws add up on the way:
  /// hair turns to noise, skin goes flat. At rest she comes by often, as a pack's clips do.
  int blocks_from_home_{0};
  static constexpr int kBlocksFromHome = 4;
  std::vector<std::uint8_t> chain_frame_;  // the picture on screen that the next block goes on from
  bool speech_active_{false};
  bool speech_mood_changed_{false};
  std::string last_speech_mood_;
  std::deque<std::string> pending_gestures_;       // FIFO max 6 deduped
  std::string asked_gesture_;                      // the last one somebody asked for
  std::string last_gesture_clip_id_;
  std::chrono::steady_clock::time_point last_gesture_at_{};
  std::string cur_speech_clip_label_{"speech_live"};

  bool cur_block_is_action_{false};
  std::string active_idle_clip_id_;
  bool active_idle_is_oneshot_{false};
  bool mood_preempt_requested_{false};
  int idle_chunk_idx_{0};
  std::size_t idle_clip_cursor_{0};
  std::string dynamic_idle_mood_;
  std::string last_mood_family_;
  RecentIdles recent_idles_;
  ClipBag base_bag_;         // what the avatar rests on
  ClipBag mood_accent_bag_;  // the accents of the mood it is in
  ClipBag accent_bag_;       // the other accents its mood allows
  bool last_accent_was_moods_{false};
  bool mood_reaction_played_{false};  // the mood's own clip has just played as its reaction
  bool last_idle_was_accent_{false};
  double base_cycles_remaining_{0};  // base clips left before an accent, at an even energy
  double energy_{0.5};               // how lively the moment is, 0 to 1: sets the pace to the next accent
  std::uint64_t pace_rng_{0x9E3779B97F4A7C15ULL};

  Stage stage_{Stage::Idle};
  int dit_step_idx_{0};
  VideoChunkTimings cur_timings_{};
  std::deque<std::vector<float>> pending_speech_audio_;
  std::deque<int> pending_speech_valid_frames_;
  int cur_speech_valid_frames_{kChunkFrames};
  int pending_idle_chunks_{0};
  int buffered_video_frames_{0};
  std::deque<std::vector<std::uint8_t>> rendered_chunks_;
  std::deque<VideoChunkTimings> chunk_timings_;

  // Sparkle runtime & multi-entity bank ownership
  const CudaContext* cuda_ref_{nullptr};
  TensorBus* bus_ref_{nullptr};
  const GpuYieldHook* gpu_yield_{nullptr};
  std::unordered_map<std::string, WanderBank> owned_banks_;
  std::unordered_map<std::string, std::string> registered_portraits_;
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
