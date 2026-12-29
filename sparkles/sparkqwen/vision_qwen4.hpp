// SPDX-License-Identifier: Apache-2.0
#pragma once

#include <cstddef>
#include <cstdint>
#include <string>
#include <string_view>
#include <unordered_map>
#include <utility>
#include <vector>

namespace glitter::sparkqwen {

struct Qwen4VisionConfig {
  std::uint32_t depth{27};
  std::uint32_t hidden_size{1152};
  std::uint32_t num_heads{16};
  std::uint32_t head_dim{72};
  std::uint32_t intermediate_size{4304};
  std::uint32_t out_hidden_size{2048};
  std::uint32_t patch_size{16};
  std::uint32_t temporal_patch_size{2};
  std::uint32_t spatial_merge_size{2};
  std::uint32_t num_position_embeddings{2304};  // 48 x 48 learned grid
  std::uint32_t vision_start_token_id{248053};
  std::uint32_t vision_end_token_id{248054};
  std::uint32_t image_token_id{248056};
  std::uint32_t min_pixels{65536};
  std::uint32_t max_pixels{4194304};  // up to 4096 visual tokens per image
  std::uint32_t max_images{16};
  std::size_t max_image_bytes{20ull * 1024ull * 1024ull};
  std::uint64_t max_source_pixels{67108864ull};
  float layer_norm_eps{1e-6f};
};

struct DecodedImage {
  std::string format;  // "png" | "jpeg" | "webp"
  std::uint64_t hash64{0};
  std::uint32_t width{0};
  std::uint32_t height{0};
  std::uint32_t target_h{0};
  std::uint32_t target_w{0};
  std::uint32_t grid_h{0};     // target_h / patch_size
  std::uint32_t grid_w{0};     // target_w / patch_size
  std::uint32_t post_h{0};     // grid_h / spatial_merge_size
  std::uint32_t post_w{0};     // grid_w / spatial_merge_size
  std::uint32_t merged_pads{0};
  std::vector<std::uint8_t> rgb;  // [height, width, 3] tightly packed RGB8
};

/// Exact Qwen smart_resize rounding to multiples of `patch_size * spatial_merge_size` (32).
[[nodiscard]] bool vision_smart_resize(std::uint32_t orig_w, std::uint32_t orig_h,
                                       const Qwen4VisionConfig& cfg, std::uint32_t& target_h,
                                       std::uint32_t& target_w, std::string* err_out = nullptr);

/// Decode a `data:image/<png|jpeg|jpg|webp>;base64,...` data URL into raw bytes + declared format.
[[nodiscard]] bool parse_image_data_url(std::string_view url, std::vector<std::uint8_t>& raw_out,
                                        std::string& declared_fmt_out,
                                        std::size_t max_bytes = 20ull * 1024ull * 1024ull,
                                        std::string* err_out = nullptr);

/// Decode raw base64 string into bytes (RFC 4648 with optional ASCII whitespace stripping).
[[nodiscard]] bool decode_base64_strict(std::string_view b64, std::vector<std::uint8_t>& out,
                                        std::size_t max_bytes = 20ull * 1024ull * 1024ull,
                                        std::string* err_out = nullptr);

/// Header-only image format & dimension sniffer (PNG, JPEG, WebP).
[[nodiscard]] bool sniff_image_header(const std::uint8_t* data, std::size_t len,
                                      std::string& actual_fmt, std::uint32_t& width,
                                      std::uint32_t& height, std::string* err_out = nullptr);

/// Decode raw PNG, JPEG, or WebP bytes into RGB8 and populate smart_resize geometry & hash64.
[[nodiscard]] bool decode_qwen4_image(const std::uint8_t* data, std::size_t len,
                                      std::string_view declared_fmt, const Qwen4VisionConfig& cfg,
                                      DecodedImage& out, std::string* err_out = nullptr);

/// How a picture of this width and height is cut into patches.
[[nodiscard]] bool fit_qwen4_image(DecodedImage& image, const Qwen4VisionConfig& cfg,
                                   std::string* err_out = nullptr);

/// Convenience wrapper: decode `data:image/...;base64,...` directly into `DecodedImage`.
[[nodiscard]] bool decode_qwen4_image_url(std::string_view url, const Qwen4VisionConfig& cfg,
                                          DecodedImage& out, std::string* err_out = nullptr);

/// Build 3D MRoPE `(pos_t, pos_h, pos_w)` streams for a token sequence containing optional
/// expanded `<|image_pad|>` runs matching HF Qwen3-VL / Qwen4 `get_rope_index`.
/// Returns the next MRoPE position after `tokens`.
[[nodiscard]] std::uint32_t build_mrope_positions(
    const std::vector<std::uint32_t>& tokens,
    const std::vector<std::pair<std::uint32_t, std::uint32_t>>& image_post_hw,
    std::uint32_t start_pos, std::uint32_t image_pad_id, std::vector<std::uint32_t>& pos_t_out,
    std::vector<std::uint32_t>& pos_h_out, std::vector<std::uint32_t>& pos_w_out);

/// Native SM121 Qwen4 ViT Vision Encoder (27 blocks, HD=72, cuBLASLt BF16+bias + FlashAttn d72,
/// 2x2 spatial merger -> out_hidden_size=2048).
class Qwen4VisionEncoder {
 public:
  Qwen4VisionEncoder() = default;
  ~Qwen4VisionEncoder();

  Qwen4VisionEncoder(const Qwen4VisionEncoder&) = delete;
  Qwen4VisionEncoder& operator=(const Qwen4VisionEncoder&) = delete;

  /// Bind vision weight pointers already resident in the engine's `WeightArena`.
  /// Returns true if vision weights are present and valid, OR cleanly absent (text-only pack).
  [[nodiscard]] bool bind_weights(const Qwen4VisionConfig& cfg,
                                  const std::unordered_map<std::string, void*>& tensor_ptrs,
                                  std::string* err_out = nullptr);

  [[nodiscard]] bool loaded() const noexcept { return loaded_; }
  [[nodiscard]] const Qwen4VisionConfig& config() const noexcept { return cfg_; }
  [[nodiscard]] std::size_t workspace_bytes() const noexcept { return ws_bytes_; }

  /// Encode a batch of decoded images into packed `[sum(merged_pads), out_hidden_size]` BF16 rows
  /// in the encoder's reusable GPU output buffer.
  [[nodiscard]] bool encode_batched(const std::vector<DecodedImage>& images, void** out_dev_bf16,
                                    std::uint32_t& out_merged_rows, void* stream,
                                    std::string* err_out = nullptr);

 private:
  struct BlockWeights {
    void* norm1_w{nullptr};
    void* norm1_b{nullptr};
    void* norm2_w{nullptr};
    void* norm2_b{nullptr};
    void* qkv_w{nullptr};
    void* qkv_b{nullptr};
    void* proj_w{nullptr};
    void* proj_b{nullptr};
    void* fc1_w{nullptr};
    void* fc1_b{nullptr};
    void* fc2_w{nullptr};
    void* fc2_b{nullptr};
  };

  [[nodiscard]] bool ensure_workspace(std::uint32_t need_patches, std::uint32_t need_merged,
                                      std::size_t need_rgb_bytes, std::size_t need_resize_floats,
                                      std::string* err_out);
  void free_workspace();

  Qwen4VisionConfig cfg_{};
  bool loaded_{false};
  std::size_t ws_bytes_{0};

  void* patch_embed_w_{nullptr};
  void* patch_embed_b_{nullptr};
  void* pos_embed_w_{nullptr};  // [2304, 1152] BF16 on GPU
  std::vector<BlockWeights> blocks_;
  void* merger_norm_w_{nullptr};
  void* merger_norm_b_{nullptr};
  void* merger_fc1_w_{nullptr};
  void* merger_fc1_b_{nullptr};
  void* merger_fc2_w_{nullptr};
  void* merger_fc2_b_{nullptr};

#if GLITTER_HAS_CUDA
  void* ws_slab_{nullptr};
  std::uint32_t ws_patches_{0};
  std::uint32_t ws_merged_{0};
  std::size_t ws_rgb_bytes_{0};
  std::size_t ws_resize_floats_{0};

  std::uint8_t* d_rgb_{nullptr};
  float* d_resize_tmp_{nullptr};
  void* d_patches_bf16_{nullptr};  // [P, 1536] BF16
  void* d_pos_interp_{nullptr};    // [P, 1152] BF16
  void* d_rope_cos_{nullptr};      // [P, 72] BF16
  void* d_rope_sin_{nullptr};      // [P, 72] BF16
  void* d_h1_{nullptr};            // [P, 1152] BF16
  void* d_h2_{nullptr};            // [P, 1152] BF16
  void* d_qkv_{nullptr};           // [P, 3456] BF16
  void* d_qr_{nullptr};            // [16, P, 72] BF16
  void* d_kr_{nullptr};            // [16, P, 72] BF16
  void* d_attn_out_{nullptr};      // [P, 1152] BF16
  void* d_mlp_mid_{nullptr};       // [P, 4304] BF16
  void* d_merge_in_{nullptr};      // [MP, 4608] BF16
  void* d_merge_fc1_{nullptr};     // [MP, 4608] BF16
  void* d_out_{nullptr};           // [MP, 2048] BF16
#endif
};

#if GLITTER_HAS_CUDA
void launch_vision_resize_patchify_bf16(const std::uint8_t* d_rgb, float* d_tmp_rgb,
                                        void* d_patches_bf16, std::uint32_t orig_w,
                                        std::uint32_t orig_h, std::uint32_t target_w,
                                        std::uint32_t target_h, std::uint32_t patch_size,
                                        std::uint32_t temporal_patch_size, void* stream);

void launch_vision_pos_and_rope(const void* pos_embed_bf16, void* pos_out_bf16, void* cos_out_bf16,
                                void* sin_out_bf16, std::uint32_t grid_n, std::uint32_t grid_h,
                                std::uint32_t grid_w, std::uint32_t hidden_size,
                                std::uint32_t head_dim, void* stream);

bool launch_vision_cublaslt_bf16_gemm_bias(const void* a_bf16, const void* b_bf16,
                                           const void* bias_bf16, void* c_bf16, std::uint32_t M,
                                           std::uint32_t N, std::uint32_t K, void* stream);

void launch_vision_layer_norm(const void* src_bf16, void* dst_bf16, const void* w_bf16,
                              const void* b_bf16, std::uint32_t rows, std::uint32_t dim, float eps,
                              void* stream);

void launch_vision_add_inplace(void* dst_bf16, const void* src_bf16, std::uint32_t n_elems,
                               void* stream);

void launch_vision_gelu_tanh(void* x_bf16, std::uint32_t n_elems, void* stream);

void launch_vision_rope_flash_attn_d72(const void* qkv_bf16, void* qr_bf16, void* kr_bf16,
                                       const void* rope_cos_bf16, const void* rope_sin_bf16,
                                       void* out_bf16, std::uint32_t seq, std::uint32_t num_heads,
                                       void* stream);

void launch_vision_spatial_merge(const void* src_bf16, void* dst_bf16, std::uint32_t grid_h,
                                 std::uint32_t grid_w, std::uint32_t hidden_size,
                                 std::uint32_t merge_size, void* stream);
#endif

}  // namespace glitter::sparkqwen
