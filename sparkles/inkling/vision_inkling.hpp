// SPDX-License-Identifier: Apache-2.0
#pragma once

#include <cstddef>
#include <cstdint>
#include <string>
#include <string_view>
#include <unordered_map>
#include <vector>

namespace glitter::inkling {

struct InklingVisionConfig {
  std::uint32_t depth{23};
  std::uint32_t hidden_size{1024};
  std::uint32_t num_heads{16};
  std::uint32_t head_dim{64};
  std::uint32_t intermediate_size{4096};
  std::uint32_t patch_size{20};
  std::uint32_t merge_size{2};
  std::uint32_t posemb_grid_size{32};
  std::uint32_t projection_hidden_dim{4096};
  std::uint32_t text_hidden_size{2304};
  std::uint32_t image_token_id{200054};
  float layer_norm_eps{1e-5f};
  std::uint32_t max_side{960};  // Caps extreme uploads while keeping webcam 480x360/640x480 native
  std::size_t max_image_bytes{8u * 1024u * 1024u};
  std::uint64_t max_source_pixels{16000000ull};
};

struct DecodedInklingImage {
  std::string format;  // "jpeg" | "png"
  std::uint64_t hash64{0};
  std::uint32_t width{0};
  std::uint32_t height{0};
  std::uint32_t grid_rows{0};    // ceil(height / 40)
  std::uint32_t grid_cols{0};    // ceil(width / 40)
  std::uint32_t image_tokens{0}; // grid_rows * grid_cols
  std::vector<std::uint8_t> rgb; // [height, width, 3] tightly packed RGB8
};

/// Decode a `data:image/<jpeg|jpg|png>;base64,...` data URL into RGB8 + Inkling 40x40 grid geometry.
[[nodiscard]] bool decode_inkling_image_data_url(std::string_view url,
                                                 const InklingVisionConfig& cfg,
                                                 DecodedInklingImage& out,
                                                 std::string* err_out = nullptr);

/// Native SM121 Inkling 2 Mini Vision Encoder (23L ViT-L/20 + 2D axial pairwise RoPE + 2x2 merger).
class InklingVisionEncoder {
 public:
  InklingVisionEncoder() = default;
  ~InklingVisionEncoder();

  InklingVisionEncoder(const InklingVisionEncoder&) = delete;
  InklingVisionEncoder& operator=(const InklingVisionEncoder&) = delete;

  /// Bind vision weight pointers already resident in the engine's `WeightArena`.
  /// Returns true if weights are valid OR absent (graceful text-only fallback: `loaded() == false`).
  [[nodiscard]] bool bind_weights(const InklingVisionConfig& cfg,
                                  const std::unordered_map<std::string, void*>& tensor_ptrs,
                                  std::string* err_out = nullptr);

  [[nodiscard]] bool loaded() const noexcept { return loaded_; }
  [[nodiscard]] const InklingVisionConfig& config() const noexcept { return cfg_; }

  /// Encode a batch of decoded images into packed `[sum(image_tokens), text_hidden_size]` BF16 rows
  /// in the encoder's reusable GPU output buffer.
  [[nodiscard]] bool encode_batched(const std::vector<DecodedInklingImage>& images,
                                    void** out_dev_bf16, std::uint32_t& out_rows, void* stream,
                                    std::string* err_out = nullptr);

 private:
  struct LayerWeights {
    void* ln1_w{nullptr};
    void* ln1_b{nullptr};
    void* qkv_w{nullptr};
    void* qkv_b{nullptr};
    void* out_w{nullptr};
    void* out_b{nullptr};
    void* ls1{nullptr};
    void* ln2_w{nullptr};
    void* ln2_b{nullptr};
    void* fc1_w{nullptr};
    void* fc1_b{nullptr};
    void* fc2_w{nullptr};
    void* fc2_b{nullptr};
    void* ls2{nullptr};
  };

  [[nodiscard]] bool ensure_workspace(std::uint32_t need_seq, std::uint32_t need_patches,
                                      std::uint32_t need_tokens, std::size_t need_rgb_bytes,
                                      std::string* err_out);
  void free_workspace();

  InklingVisionConfig cfg_{};
  bool loaded_{false};

  void* patch_embed_w_{nullptr};
  void* pos_embed_w_{nullptr};
  void* cls_embed_{nullptr};
  void* ln_pre_w_{nullptr};
  void* ln_pre_b_{nullptr};
  std::vector<LayerWeights> layers_;
  void* proj_in_w_{nullptr};
  void* proj_out_w_{nullptr};

#if GLITTER_HAS_CUDA
  void* ws_slab_{nullptr};
  std::uint32_t ws_seq_{0};
  std::uint32_t ws_patches_{0};
  std::uint32_t ws_tokens_{0};
  std::size_t ws_rgb_bytes_{0};

  std::uint8_t* d_rgb_{nullptr};
  void* d_patches_bf16_{nullptr};  // [P, 1200]
  void* d_patch_emb_{nullptr};     // [P, 1024]
  void* d_h1_{nullptr};            // [S, 1024] (includes CLS per image)
  void* d_h2_{nullptr};            // [S, 1024]
  void* d_rope_cos_{nullptr};      // [S, 64]
  void* d_rope_sin_{nullptr};      // [S, 64]
  void* d_qkv_{nullptr};           // [S, 3072]
  void* d_qr_{nullptr};            // [16, S_max, 64]
  void* d_kr_{nullptr};            // [16, S_max, 64]
  void* d_attn_out_{nullptr};      // [S, 1024]
  void* d_mlp_mid_{nullptr};       // [S, 4096]
  void* d_merged_{nullptr};        // [P, 1024] == [T, 4096]
  void* d_proj_mid_{nullptr};      // [T, 4096]
  void* d_out_{nullptr};           // [T, 2304]
#endif
};

// CUDA kernel launchers (implemented in kernels_vision_inkling.cu)
void launch_inkling_vis_pad_patchify(const std::uint8_t* d_rgb, void* d_patches_bf16,
                                     std::uint32_t orig_w, std::uint32_t orig_h,
                                     std::uint32_t grid_rows, std::uint32_t grid_cols,
                                     void* stream);

void launch_inkling_vis_assemble_cls_pos_rope(const void* patch_emb_bf16, const void* pos_embed_bf16,
                                              const void* cls_embed_bf16, void* seq_out_bf16,
                                              void* cos_out_bf16, void* sin_out_bf16,
                                              std::uint32_t grid_n, std::uint32_t grid_rows,
                                              std::uint32_t grid_cols, std::uint32_t hidden_size,
                                              void* stream);

bool launch_inkling_vis_gemm(const void* a_bf16, const void* b_bf16, const void* bias_bf16,
                             void* c_bf16, std::uint32_t M, std::uint32_t N, std::uint32_t K,
                             void* stream);

void launch_inkling_vis_layernorm(const void* src_bf16, void* dst_bf16, const void* w_bf16,
                                  const void* b_bf16, std::uint32_t rows, std::uint32_t dim,
                                  float eps, void* stream);

void launch_inkling_vis_rope_flash_attn_d64(const void* qkv_bf16, void* qr_bf16, void* kr_bf16,
                                            const void* rope_cos_bf16, const void* rope_sin_bf16,
                                            void* out_bf16, std::uint32_t seq,
                                            std::uint32_t num_heads, void* stream);

void launch_inkling_vis_layerscale_add(void* dst_bf16, const void* delta_bf16,
                                       const void* gamma_bf16, std::uint32_t rows,
                                       std::uint32_t dim, void* stream);

void launch_inkling_vis_gelu_exact(void* x_bf16, std::uint32_t n_elems, void* stream);

}  // namespace glitter::inkling
