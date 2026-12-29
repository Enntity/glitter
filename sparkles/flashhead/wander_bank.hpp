#pragma once

#include <array>
#include <cstddef>
#include <cstdint>
#include <string>
#include <unordered_map>
#include <vector>

namespace glitter {

inline constexpr int kLtxLatentC = 128;
inline constexpr int kLtxLatentH = 16;
inline constexpr int kLtxLatentW = 16;
inline constexpr int kLtxSpatial = kLtxLatentH * kLtxLatentW;  // 256
inline constexpr int kLatentF = 5;
inline constexpr int kLatentElems = kLtxLatentC * kLatentF * kLtxSpatial;  // 163,840
inline constexpr int kMotionElems = kLtxLatentC * 2 * kLtxSpatial;         // 65,536
inline constexpr int kVideoW = 512;
inline constexpr int kVideoH = 512;
inline constexpr int kChunkFrames = 24;
inline constexpr int kRgbChunkBytes = kChunkFrames * kVideoW * kVideoH * 3;

std::array<float, 6> compute_rgb_lab_stats(const std::uint8_t* rgb, std::size_t num_pixels);

struct WanderClipMeta {
  std::string id;
  std::string mood;
  std::string anchor_mood;
  std::string playback_style;
  bool one_shot{false};
  bool bookended{true};
  bool is_base_idle{false};
  double duration_secs{0.0};
  int num_frames_25fps{0};
};

struct LatentClip {
  int t_lat{0};
  const std::uint16_t* bf16_data{nullptr};  // zero-copy pointer into mmap'd safetensors

  [[nodiscard]] int chunk_count(bool chunked_bookends) const noexcept {
    if (chunked_bookends) return t_lat / 5;
    return (t_lat >= 5) ? ((t_lat - 5) / 3 + 1) : 0;
  }

  /// Extract `[128, len, 16, 16]` BF16 sub-slice starting at `t_start`.
  [[nodiscard]] std::vector<std::uint16_t> slice_temporal(int t_start, int len) const;

  /// Extract 5-latent causal chunk `[128, 5, 16, 16]` BF16 for playback index `chunk_idx`.
  [[nodiscard]] std::vector<std::uint16_t> chunk_5(int chunk_idx, bool chunked_bookends) const;

  /// Extract trailing 2 temporal latents `[128, 2, 16, 16]` BF16 for zero-jump FlashHead handoff.
  [[nodiscard]] std::vector<std::uint16_t> trailing_motion_2(int end_t) const;
};

/// Zero-copy mmap Kling v3.0 Wander-Gesture Latent Bank (`*_wander_bank.safetensors` + manifest).
class WanderBank {
 public:
  WanderBank() = default;
  ~WanderBank();

  WanderBank(const WanderBank&) = delete;
  WanderBank& operator=(const WanderBank&) = delete;
  WanderBank(WanderBank&& other) noexcept;
  WanderBank& operator=(WanderBank&& other) noexcept;

  [[nodiscard]] bool load(const std::string& safetensors_path, const std::string& manifest_path,
                          std::string* err_out = nullptr);
  void close() noexcept;

  [[nodiscard]] bool loaded() const noexcept { return mapped_ != nullptr; }
  [[nodiscard]] const std::string& entity() const noexcept { return entity_; }
  [[nodiscard]] bool chunked_bookends() const noexcept { return chunked_bookends_; }
  [[nodiscard]] const char* pack_tier() const noexcept {
    return clips_.empty() ? "minimal" : "full";
  }
  [[nodiscard]] const std::vector<WanderClipMeta>& clip_metas() const noexcept { return metas_; }

  /// Pure unblended mood reference anchor `[128, 5, 16, 16]` BF16.
  [[nodiscard]] std::vector<std::uint16_t> pure_anchor(const std::string& mood) const;

  /// The look to speak with in a mood: `face.<mood>`, or the portrait for a pack without one.
  [[nodiscard]] std::vector<std::uint16_t> speaking_face(const std::string& mood) const;

  /// Precomputed CIE Lab `[mean_L, mean_a, mean_b, std_L, std_a, std_b]` of `color.<mood>`.
  [[nodiscard]] bool color_lab(const std::string& mood, float out_lab[6]) const;

  /// Zero-copy pointer to `512x512x3` RGB u8 anchor image `color.<mood>` (or neutral/warm fallback).
  [[nodiscard]] const std::uint8_t* color_rgb(const std::string& mood = "neutral") const noexcept;

  /// Pick next calm idle clip ID for `sticky_mood` (round-robin across matching idle clips).
  [[nodiscard]] const LatentClip* pick_idle_clip(const std::string& sticky_mood,
                                                 std::size_t cursor,
                                                 std::string* clip_id_out = nullptr) const;
  [[nodiscard]] std::string canonicalize_mood(const std::string& requested) const;
  [[nodiscard]] bool is_oneshot_mood(const std::string& requested) const;
  [[nodiscard]] std::vector<std::string> allowed_idle_moods(const std::string& sticky_mood) const;
  [[nodiscard]] std::string resolve_gesture_clip(const std::string& requested) const;
  [[nodiscard]] const WanderClipMeta* clip_meta(const std::string& id) const;
  [[nodiscard]] std::string clip_mood(const std::string& id) const;
  [[nodiscard]] std::string clip_anchor_mood(const std::string& id) const;
  [[nodiscard]] std::string base_idle_anchor_for_mood(const std::string& sticky_mood) const;
  [[nodiscard]] const LatentClip* clip(const std::string& id) const;
  /// Whether an avatar at rest on `was` can go on from this bank unnoticed: the portraits and every
  /// clip it rests on are the same. Its gestures may differ.
  [[nodiscard]] bool rests_like(const WanderBank& was) const;
  [[nodiscard]] std::vector<std::string> available_moods() const;
  [[nodiscard]] std::vector<std::string> gesture_clips() const;

 private:
  void* mapped_{nullptr};
  std::size_t file_bytes_{0};
  std::string entity_;
  bool chunked_bookends_{true};
  std::vector<WanderClipMeta> metas_;
  std::unordered_map<std::string, std::vector<std::string>> idle_mood_families_;
  std::unordered_map<std::string, LatentClip> anchors_;
  std::unordered_map<std::string, LatentClip> faces_;
  std::unordered_map<std::string, std::array<float, 6>> color_labs_;
  std::unordered_map<std::string, const std::uint8_t*> color_rgbs_;
  std::unordered_map<std::string, LatentClip> clips_;
};

/// Exact 8-frame cosine crossfade from `prev_frame` (512x512x3 RGB) into the start of `rgb_chunk`.
void blend_home_seam(const std::uint8_t* prev_frame, std::vector<std::uint8_t>& rgb_chunk,
                     int n_blend = 8);

/// Write horizontal contact strip of `frames` (each `512x512x3` RGB u8) as a valid PNG file.
/// Zero external library requirement (uses standard zlib when available, else stored DEFLATE PNG).
[[nodiscard]] bool write_rgb_strip_png(const std::string& path,
                                       const std::vector<const std::uint8_t*>& frames,
                                       std::string* err_out = nullptr);

}  // namespace glitter
