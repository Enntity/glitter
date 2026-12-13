// SPDX-License-Identifier: Apache-2.0
#include "dflash2_qwen4.hpp"

#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <unordered_map>
#include <vector>

#include "hot_vocab_qwen4_49k.hpp"
#include "kernels_sparkqwen.hpp"

#if GLITTER_HAS_CUDA
#include <cuda_runtime.h>
#endif

namespace glitter::sparkqwen {

namespace {

#if GLITTER_HAS_CUDA
inline std::size_t align256(std::size_t v) noexcept { return (v + 255u) & ~std::size_t(255u); }

struct SfTensorInfo {
  std::size_t offset{0};
  std::size_t nbytes{0};
};

bool parse_safetensors_header(const std::string& path, std::size_t& data_base_out,
                              std::unordered_map<std::string, SfTensorInfo>& tensors_out,
                              std::string* err_out) {
  std::ifstream f(path, std::ios::binary);
  if (!f) {
    if (err_out) *err_out = "DFlash2 cannot open " + path;
    return false;
  }
  std::uint64_t hdr_len = 0;
  f.read(reinterpret_cast<char*>(&hdr_len), 8);
  if (!f || hdr_len == 0 || hdr_len > 64ull * 1024ull * 1024ull) {
    if (err_out) *err_out = "DFlash2 invalid safetensors header length";
    return false;
  }
  std::string hdr(hdr_len, '\0');
  f.read(hdr.data(), static_cast<std::streamsize>(hdr_len));
  if (!f) {
    if (err_out) *err_out = "DFlash2 truncated safetensors header";
    return false;
  }
  data_base_out = 8u + static_cast<std::size_t>(hdr_len);

  auto skip_ws = [&](std::size_t& p) {
    while (p < hdr.size() && (hdr[p] == ' ' || hdr[p] == '\t' || hdr[p] == '\n' || hdr[p] == '\r'))
      ++p;
  };
  auto parse_str = [&](std::size_t& p, std::string& out) -> bool {
    skip_ws(p);
    if (p >= hdr.size() || hdr[p] != '"') return false;
    ++p;
    out.clear();
    while (p < hdr.size() && hdr[p] != '"') {
      if (hdr[p] == '\\' && p + 1 < hdr.size()) ++p;
      out.push_back(hdr[p++]);
    }
    if (p >= hdr.size() || hdr[p] != '"') return false;
    ++p;
    return true;
  };
  auto parse_u64 = [&](std::size_t& p, std::size_t& out) -> bool {
    skip_ws(p);
    if (p >= hdr.size() || hdr[p] < '0' || hdr[p] > '9') return false;
    std::size_t v = 0;
    while (p < hdr.size() && hdr[p] >= '0' && hdr[p] <= '9') {
      v = v * 10u + static_cast<std::size_t>(hdr[p++] - '0');
    }
    out = v;
    return true;
  };
  auto skip_value = [&](auto&& self, std::size_t& p) -> bool {
    skip_ws(p);
    if (p >= hdr.size()) return false;
    char c = hdr[p];
    if (c == '"') {
      std::string dummy;
      return parse_str(p, dummy);
    }
    if (c == '{') {
      ++p;
      skip_ws(p);
      if (p < hdr.size() && hdr[p] == '}') {
        ++p;
        return true;
      }
      while (p < hdr.size()) {
        std::string k;
        if (!parse_str(p, k)) return false;
        skip_ws(p);
        if (p >= hdr.size() || hdr[p] != ':') return false;
        ++p;
        if (!self(self, p)) return false;
        skip_ws(p);
        if (p < hdr.size() && hdr[p] == ',') {
          ++p;
          continue;
        }
        if (p < hdr.size() && hdr[p] == '}') {
          ++p;
          return true;
        }
        return false;
      }
      return false;
    }
    if (c == '[') {
      ++p;
      skip_ws(p);
      if (p < hdr.size() && hdr[p] == ']') {
        ++p;
        return true;
      }
      while (p < hdr.size()) {
        if (!self(self, p)) return false;
        skip_ws(p);
        if (p < hdr.size() && hdr[p] == ',') {
          ++p;
          continue;
        }
        if (p < hdr.size() && hdr[p] == ']') {
          ++p;
          return true;
        }
        return false;
      }
      return false;
    }
    while (p < hdr.size() && hdr[p] != ',' && hdr[p] != '}' && hdr[p] != ']' && hdr[p] != ' ' &&
           hdr[p] != '\n' && hdr[p] != '\r' && hdr[p] != '\t') {
      ++p;
    }
    return true;
  };

  std::size_t p = 0;
  skip_ws(p);
  if (p >= hdr.size() || hdr[p] != '{') return false;
  ++p;
  while (p < hdr.size()) {
    skip_ws(p);
    if (p < hdr.size() && hdr[p] == '}') break;
    std::string key;
    if (!parse_str(p, key)) return false;
    skip_ws(p);
    if (p >= hdr.size() || hdr[p] != ':') return false;
    ++p;
    skip_ws(p);
    if (key == "__metadata__" || p >= hdr.size() || hdr[p] != '{') {
      if (!skip_value(skip_value, p)) return false;
    } else {
      ++p;
      std::size_t off0 = 0, off1 = 0;
      bool got_off = false;
      while (p < hdr.size()) {
        skip_ws(p);
        if (p < hdr.size() && hdr[p] == '}') {
          ++p;
          break;
        }
        std::string fk;
        if (!parse_str(p, fk)) return false;
        skip_ws(p);
        if (p >= hdr.size() || hdr[p] != ':') return false;
        ++p;
        if (fk == "data_offsets") {
          skip_ws(p);
          if (p >= hdr.size() || hdr[p] != '[') return false;
          ++p;
          if (!parse_u64(p, off0)) return false;
          skip_ws(p);
          if (p >= hdr.size() || hdr[p] != ',') return false;
          ++p;
          if (!parse_u64(p, off1)) return false;
          skip_ws(p);
          if (p >= hdr.size() || hdr[p] != ']') return false;
          ++p;
          got_off = true;
        } else {
          if (!skip_value(skip_value, p)) return false;
        }
        skip_ws(p);
        if (p < hdr.size() && hdr[p] == ',') ++p;
      }
      if (got_off && off1 >= off0) {
        tensors_out[key] = {off0, off1 - off0};
      }
    }
    skip_ws(p);
    if (p < hdr.size() && hdr[p] == ',') ++p;
  }
  return !tensors_out.empty();
}

struct DraftStepHeader {
  std::uint32_t block_toks[Qwen4DFlash2Drafter::kBlockSize];
  std::uint32_t block_pos[Qwen4DFlash2Drafter::kBlockSize];
  std::uint32_t ctx_ring_info[2];
  std::uint32_t anchor;
};

struct DraftHostPinned {
  DraftStepHeader hdr;
  std::uint32_t draft_out[2u * Qwen4DFlash2Drafter::kBlockSize];
};
#endif

}  // namespace

Qwen4DFlash2Drafter::~Qwen4DFlash2Drafter() { release(); }

void Qwen4DFlash2Drafter::release() {
#if GLITTER_HAS_CUDA
  for (int b = 0; b < kMaxBanks; ++b) {
    if (draft_graph_exec_[b]) {
      cudaGraphExecDestroy(static_cast<cudaGraphExec_t>(draft_graph_exec_[b]));
      draft_graph_exec_[b] = nullptr;
      draft_graph_logits_[b] = nullptr;
    }
    draft_graph_failed_[b] = false;
  }
  if (h_pinned_) {
    cudaFreeHost(h_pinned_);
    h_pinned_ = nullptr;
  }
  if (d_scratch_slab_) {
    cudaFree(d_scratch_slab_);
    d_scratch_slab_ = nullptr;
  }
  if (d_kv_slab_) {
    cudaFree(d_kv_slab_);
    d_kv_slab_ = nullptr;
  }
  if (d_hot_lm_slab_) {
    cudaFree(d_hot_lm_slab_);
    d_hot_lm_slab_ = nullptr;
  }
  if (d_weight_slab_) {
    cudaFree(d_weight_slab_);
    d_weight_slab_ = nullptr;
  }
  hot_lm_head_ = {};
  hot_lm_head_fp8_ = {};
  hot_lm_head_is_fp8_ = false;
  d_hot_vocab_ids_ = nullptr;
  hot_vocab_size_ = 0u;
#endif
  loaded_ = false;
  use_nvfp4_body_ = false;
  has_hot_lm_head_ = false;
  total_bytes_ = 0;
}

bool Qwen4DFlash2Drafter::load(const std::string& safetensors_path, int num_banks,
                               std::uint32_t valid_vocab_size, std::string* err_out) {
#if !GLITTER_HAS_CUDA
  (void)safetensors_path;
  (void)num_banks;
  (void)valid_vocab_size;
  if (err_out) *err_out = "Qwen4 DFlash2 requires CUDA build";
  return false;
#else
  release();
  num_banks_ = std::clamp(num_banks, 1, kMaxBanks);
  valid_vocab_size_ = (valid_vocab_size > 0u) ? valid_vocab_size : kVocabSize;

  std::size_t data_base = 0;
  std::unordered_map<std::string, SfTensorInfo> info;
  if (!parse_safetensors_header(safetensors_path, data_base, info, err_out)) {
    return false;
  }

  std::ifstream f(safetensors_path, std::ios::binary);
  if (!f) {
    if (err_out) *err_out = "DFlash2 failed reopening " + safetensors_path;
    return false;
  }

  // ── 1. Plan single weight slab (per-row FP8 default for full acceptance, or opt-in NVFP4) ──
  const bool want_nvfp4_body = []() {
    const char* env = std::getenv("GLITTER_SPARKQWEN_DF2_NVFP4_BODY");
    return (env && std::strcmp(env, "1") == 0);
  }();
  use_nvfp4_body_ = want_nvfp4_body;

  std::size_t woff = 0;
  auto wres = [&](std::size_t bytes) -> std::size_t {
    const std::size_t cur = woff;
    woff = align256(woff + bytes);
    return cur;
  };
  struct LinearSpec {
    std::size_t w{0};
    std::size_t sc{0};
    std::uint32_t N{0};
    std::uint32_t K{0};
    std::vector<std::pair<std::string, std::uint32_t>> slices;  // (tensor_name, slice_rows)
    float scale2{1.0f};
  };
  struct Bf16Off {
    std::size_t p{0};
    std::size_t nbytes{0};
    std::string name;
  };
  std::vector<LinearSpec> lin_specs;
  std::vector<Bf16Off> bf16_specs;

  auto add_linear = [&](std::vector<std::pair<std::string, std::uint32_t>> slices,
                        std::uint32_t K) -> std::size_t {
    LinearSpec sp{};
    sp.K = K;
    for (const auto& s : slices) sp.N += s.second;
    if (use_nvfp4_body_) {
      sp.w = wres(static_cast<std::size_t>(sp.N) * (K / 2u));
      sp.sc = wres(static_cast<std::size_t>(sp.N) * (K / 16u));
    } else {
      sp.w = wres(static_cast<std::size_t>(sp.N) * K);
      sp.sc = wres(static_cast<std::size_t>(sp.N) * sizeof(float));
    }
    sp.slices = std::move(slices);
    lin_specs.push_back(std::move(sp));
    return lin_specs.size() - 1u;
  };
  auto add_bf16 = [&](const std::string& name, std::size_t nbytes) -> std::size_t {
    Bf16Off sp{};
    sp.p = wres(nbytes);
    sp.nbytes = nbytes;
    sp.name = name;
    bf16_specs.push_back(sp);
    return bf16_specs.size() - 1u;
  };

  const std::size_t idx_fc = add_linear({{"fc.weight", kHidden}}, kNumTaps * kHidden);
  // All 5 layers' [k_proj(256); v_proj(256)] stacked into one [2560, 2048] weight for 1-GEMV ctx ingest!
  constexpr std::uint32_t kCtxKvTotalRows = kNumLayers * 2u * kKvDim;
  std::vector<std::pair<std::string, std::uint32_t>> ctx_kv_slices;
  ctx_kv_slices.reserve(kNumLayers * 2u);
  for (std::uint32_t l = 0; l < kNumLayers; ++l) {
    const std::string pfx = "layers." + std::to_string(l) + ".";
    ctx_kv_slices.push_back({pfx + "self_attn.k_proj.weight", kKvDim});
    ctx_kv_slices.push_back({pfx + "self_attn.v_proj.weight", kKvDim});
  }
  const std::size_t idx_ctx_kv = add_linear(std::move(ctx_kv_slices), kHidden);
  const std::size_t idx_hnorm = add_bf16("hidden_norm.weight", kHidden * 2u);
  const std::size_t idx_fnorm = add_bf16("norm.weight", kHidden * 2u);
  const std::size_t idx_shproj =
      add_bf16("candidate_selector.hidden_projection.weight", kSelectorRank * kHidden * 2u);
  const std::size_t idx_predcb = add_bf16("candidate_selector.predecessor_codebook",
                                          static_cast<std::size_t>(kVocabSize) * kSelectorRank * 2u);
  const std::size_t idx_succcb = add_bf16("candidate_selector.successor_codebook",
                                          static_cast<std::size_t>(kVocabSize) * kSelectorRank * 2u);

  struct LayerIdx {
    std::size_t inorm, pnorm, qnorm, knorm;
    std::size_t qkv;
    std::size_t o;
    std::size_t gu;
    std::size_t down;
    std::size_t ac_base, ac_proj, mc_base, mc_proj;
  };
  constexpr std::uint32_t kQkvRows = kQDim + 2u * kKvDim;  // 2560
  LayerIdx lidx[kNumLayers]{};
  for (std::uint32_t l = 0; l < kNumLayers; ++l) {
    const std::string pfx = "layers." + std::to_string(l) + ".";
    lidx[l].inorm = add_bf16(pfx + "input_layernorm.weight", kHidden * 2u);
    lidx[l].pnorm = add_bf16(pfx + "post_attention_layernorm.weight", kHidden * 2u);
    lidx[l].qnorm = add_bf16(pfx + "self_attn.q_norm.weight", kHeadDim * 2u);
    lidx[l].knorm = add_bf16(pfx + "self_attn.k_norm.weight", kHeadDim * 2u);

    lidx[l].qkv = add_linear(
        {{pfx + "self_attn.q_proj.weight", kQDim},
         {pfx + "self_attn.k_proj.weight", kKvDim},
         {pfx + "self_attn.v_proj.weight", kKvDim}},
        kHidden);
    lidx[l].o = add_linear({{pfx + "self_attn.o_proj.weight", kHidden}}, kQDim);
    lidx[l].gu = add_linear(
        {{pfx + "mlp.gate_proj.weight", kInter}, {pfx + "mlp.up_proj.weight", kInter}}, kHidden);
    lidx[l].down = add_linear({{pfx + "mlp.down_proj.weight", kHidden}}, kInter);
    lidx[l].ac_base = add_bf16(pfx + "attention_conv.base_kernel", 2u * kConvTaps * kHidden * 2u);
    lidx[l].ac_proj =
        add_linear({{pfx + "attention_conv.kernel_projection.weight", kConvDeltaDim}}, kHidden);
    lidx[l].mc_base = add_bf16(pfx + "mlp_conv.base_kernel", 2u * kConvTaps * kHidden * 2u);
    lidx[l].mc_proj =
        add_linear({{pfx + "mlp_conv.kernel_projection.weight", kConvDeltaDim}}, kHidden);
  }

  for (const auto& sp : lin_specs) {
    for (const auto& [sname, srows] : sp.slices) {
      auto it = info.find(sname);
      if (it == info.end() || it->second.nbytes != static_cast<std::size_t>(srows) * sp.K * 2u) {
        if (err_out) *err_out = "DFlash2 missing or mismatched linear tensor: " + sname;
        return false;
      }
    }
  }
  for (const auto& sp : bf16_specs) {
    auto it = info.find(sp.name);
    if (it == info.end() || it->second.nbytes != sp.nbytes) {
      if (err_out) *err_out = "DFlash2 missing or mismatched BF16 tensor: " + sp.name;
      return false;
    }
  }

  if (cudaMalloc(&d_weight_slab_, woff) != cudaSuccess) {
    if (err_out) *err_out = "DFlash2 cudaMalloc weight slab failed";
    return false;
  }
  auto* wb = static_cast<unsigned char*>(d_weight_slab_);

  std::vector<unsigned char> hbuf;
  for (const auto& sp : bf16_specs) {
    const auto& ti = info.at(sp.name);
    hbuf.resize(ti.nbytes);
    f.seekg(static_cast<std::streamoff>(data_base + ti.offset));
    f.read(reinterpret_cast<char*>(hbuf.data()), static_cast<std::streamsize>(ti.nbytes));
    if (!f || cudaMemcpy(wb + sp.p, hbuf.data(), ti.nbytes, cudaMemcpyHostToDevice) != cudaSuccess) {
      release();
      if (err_out) *err_out = "DFlash2 upload failed for " + sp.name;
      return false;
    }
  }

  std::size_t max_lin_src = 0;
  for (const auto& sp : lin_specs) {
    max_lin_src = std::max(max_lin_src, static_cast<std::size_t>(sp.N) * sp.K * 2u);
  }
  void* d_tmp_bf16 = nullptr;
  void* d_amax_tmp = nullptr;
  if (cudaMalloc(&d_tmp_bf16, max_lin_src) != cudaSuccess ||
      cudaMalloc(&d_amax_tmp, sizeof(std::uint32_t)) != cudaSuccess) {
    if (d_tmp_bf16) cudaFree(d_tmp_bf16);
    if (d_amax_tmp) cudaFree(d_amax_tmp);
    release();
    if (err_out) *err_out = "DFlash2 cudaMalloc quant temp failed";
    return false;
  }
  for (auto& sp : lin_specs) {
    std::size_t row_off_bytes = 0;
    for (const auto& [sname, srows] : sp.slices) {
      (void)srows;
      const auto& ti = info.at(sname);
      hbuf.resize(ti.nbytes);
      f.seekg(static_cast<std::streamoff>(data_base + ti.offset));
      f.read(reinterpret_cast<char*>(hbuf.data()), static_cast<std::streamsize>(ti.nbytes));
      if (!f || cudaMemcpy(static_cast<unsigned char*>(d_tmp_bf16) + row_off_bytes, hbuf.data(),
                           ti.nbytes, cudaMemcpyHostToDevice) != cudaSuccess) {
        cudaFree(d_amax_tmp);
        cudaFree(d_tmp_bf16);
        release();
        if (err_out) *err_out = "DFlash2 quant stage failed for " + sname;
        return false;
      }
      row_off_bytes += ti.nbytes;
    }
    if (use_nvfp4_body_) {
      sp.scale2 = launch_dflash2_nvfp4_quantize_bf16(d_tmp_bf16, wb + sp.w, wb + sp.sc, sp.N, sp.K,
                                                     d_amax_tmp, nullptr);
    } else {
      launch_dflash2_fp8_quantize_rows(d_tmp_bf16, wb + sp.w, reinterpret_cast<float*>(wb + sp.sc),
                                       sp.N, sp.K, nullptr);
    }
  }
  cudaDeviceSynchronize();
  cudaFree(d_amax_tmp);
  cudaFree(d_tmp_bf16);

  auto bind_lin = [&](std::size_t idx) -> LinearWeight {
    LinearWeight lw{};
    if (use_nvfp4_body_) {
      lw.nvfp4 = {wb + lin_specs[idx].w, wb + lin_specs[idx].sc, lin_specs[idx].scale2};
    } else {
      lw.fp8 = {wb + lin_specs[idx].w, reinterpret_cast<float*>(wb + lin_specs[idx].sc)};
    }
    return lw;
  };
  auto bind_bf16 = [&](std::size_t idx) -> void* { return wb + bf16_specs[idx].p; };
  fc_ = bind_lin(idx_fc);
  fused_ctx_kv_ = bind_lin(idx_ctx_kv);
  d_hidden_norm_ = bind_bf16(idx_hnorm);
  d_final_norm_ = bind_bf16(idx_fnorm);
  d_sel_hproj_ = bind_bf16(idx_shproj);
  d_sel_pred_cb_ = bind_bf16(idx_predcb);
  d_sel_succ_cb_ = bind_bf16(idx_succcb);
  for (std::uint32_t l = 0; l < kNumLayers; ++l) {
    auto& lw = layers_[l];
    lw.input_norm = bind_bf16(lidx[l].inorm);
    lw.post_attn_norm = bind_bf16(lidx[l].pnorm);
    lw.q_norm = bind_bf16(lidx[l].qnorm);
    lw.k_norm = bind_bf16(lidx[l].knorm);
    lw.qkv_proj = bind_lin(lidx[l].qkv);
    lw.o_proj = bind_lin(lidx[l].o);
    lw.gate_up_proj = bind_lin(lidx[l].gu);
    lw.down_proj = bind_lin(lidx[l].down);
    lw.attn_conv.base_kernel = bind_bf16(lidx[l].ac_base);
    lw.attn_conv.proj = bind_lin(lidx[l].ac_proj);
    lw.mlp_conv.base_kernel = bind_bf16(lidx[l].mc_base);
    lw.mlp_conv.proj = bind_lin(lidx[l].mc_proj);
  }
  cudaDeviceSynchronize();

  // ── 2. Per-bank 2048-slot ring KV cache (3 banks * 5 layers * 2 * 2048 * 256 * 2 B = 30 MiB) ──
  const std::size_t ring_bytes = align256(static_cast<std::size_t>(kSlidingWindow) * kKvDim * 2u);
  const std::size_t kv_total =
      static_cast<std::size_t>(num_banks_) * kNumLayers * 2u * ring_bytes;
  if (cudaMalloc(&d_kv_slab_, kv_total) != cudaSuccess) {
    release();
    if (err_out) *err_out = "DFlash2 cudaMalloc ring KV failed";
    return false;
  }
  auto* kb = static_cast<unsigned char*>(d_kv_slab_);
  std::size_t koff = 0;
  for (int b = 0; b < num_banks_; ++b) {
    for (std::uint32_t l = 0; l < kNumLayers; ++l) {
      d_k_ring_[b][l] = kb + koff;
      koff += ring_bytes;
      d_v_ring_[b][l] = kb + koff;
      koff += ring_bytes;
    }
    bank_ctx_start_[b] = 0;
    bank_ctx_end_[b] = 0;
  }

  // ── 3. Scratch slab ──
  std::size_t soff = 0;
  auto sres = [&](std::size_t bytes) -> std::size_t {
    const std::size_t cur = soff;
    soff = align256(soff + bytes);
    return cur;
  };
  constexpr std::size_t kCtxChunk = 512u;
  constexpr std::size_t kAttnSplits = 12u;
  const std::size_t o_ctx_h = sres(kCtxChunk * kHidden * 2u);
  const std::size_t o_ctx_kv = sres(kCtxChunk * kCtxKvTotalRows * 2u);
  const std::size_t o_stream = sres(kBlockSize * kHidden * 2u);
  const std::size_t o_norm = sres(kBlockSize * kHidden * 2u);
  const std::size_t o_cdelta = sres(kBlockSize * kConvDeltaDim * 2u);
  const std::size_t o_cout = sres(kBlockSize * kHidden * 2u);
  const std::size_t o_qkv = sres(kBlockSize * kQkvRows * 2u);
  const std::size_t o_q = sres(kBlockSize * kQDim * 2u);
  const std::size_t o_k = sres(kBlockSize * kKvDim * 2u);
  const std::size_t o_v = sres(kBlockSize * kKvDim * 2u);
  const std::size_t o_aout = sres(kBlockSize * kQDim * 2u);
  const std::size_t o_apart = sres(static_cast<std::size_t>(kBlockSize) * kNumQHeads * kAttnSplits *
                                   (kHeadDim + 2u) * sizeof(float));
  const std::size_t o_acc = sres(kBlockSize * kHidden * 2u);
  const std::size_t o_mgu = sres(kBlockSize * 2u * kInter * 2u);
  const std::size_t o_mact = sres(kBlockSize * kInter * 2u);
  const std::size_t o_ph = sres(kBlockSize * kSelectorRank * 2u);
  const std::size_t o_hdr = sres(sizeof(DraftStepHeader));
  const std::size_t o_dout = sres(2u * kBlockSize * sizeof(std::uint32_t));
  const std::size_t sel_words =
      4u + 2u * kBlockSize * 16u * 16u + kBlockSize + 2u * kBlockSize * 16u;
  const std::size_t o_sel_sc = sres(sel_words * sizeof(std::uint32_t));

  if (cudaMalloc(&d_scratch_slab_, soff) != cudaSuccess) {
    release();
    if (err_out) *err_out = "DFlash2 cudaMalloc scratch failed";
    return false;
  }
  cudaMemset(d_scratch_slab_, 0, soff);
  auto* sb = static_cast<unsigned char*>(d_scratch_slab_);
  d_ctx_hidden_ = sb + o_ctx_h;
  d_ctx_kv_ = sb + o_ctx_kv;
  d_stream_ = sb + o_stream;
  d_norm_ = sb + o_norm;
  d_conv_delta_ = sb + o_cdelta;
  d_conv_out_ = sb + o_cout;
  d_qkv_ = sb + o_qkv;
  d_q_ = sb + o_q;
  d_k_ = sb + o_k;
  d_v_ = sb + o_v;
  d_attn_out_ = sb + o_aout;
  d_attn_partials_ = reinterpret_cast<float*>(sb + o_apart);
  d_acc_ = sb + o_acc;
  d_mlp_gu_ = sb + o_mgu;
  d_mlp_act_ = sb + o_mact;
  d_proj_h_ = sb + o_ph;
  d_step_hdr_ = reinterpret_cast<std::uint32_t*>(sb + o_hdr);
  d_block_toks_ = d_step_hdr_;
  d_block_pos_ = d_step_hdr_ + kBlockSize;
  d_ctx_ring_info_ = d_step_hdr_ + 2u * kBlockSize;
  d_anchor_ = d_step_hdr_ + 2u * kBlockSize + 2u;
  d_draft_out_ = reinterpret_cast<std::uint32_t*>(sb + o_dout);
  d_sel_scratch_ = reinterpret_cast<std::uint32_t*>(sb + o_sel_sc);
  (void)cudaMallocHost(&h_pinned_, sizeof(DraftHostPinned));

  total_bytes_ = woff + kv_total + soff;
  loaded_ = true;
  std::fprintf(stderr,
               "[glitter-sparkqwen] DFlash2 drafter loaded (5L %s + BF16 codebooks, %.1f MiB, %d banks)\n",
               use_nvfp4_body_ ? "NVFP4" : "FP8",
               static_cast<double>(total_bytes_) / (1024.0 * 1024.0), num_banks_);
  return true;
#endif
}

bool Qwen4DFlash2Drafter::build_hot_lm_head(const void* d_target_lm_head_w,
                                            const float* d_target_lm_head_row_scale,
                                            bool target_lm_head_is_fp8, std::uint32_t vocab_size,
                                            std::uint32_t hidden_size, void* stream,
                                            std::string* err_out, bool target_has_q2_lm_head) {
#if !GLITTER_HAS_CUDA
  (void)d_target_lm_head_w;
  (void)d_target_lm_head_row_scale;
  (void)target_lm_head_is_fp8;
  (void)vocab_size;
  (void)hidden_size;
  (void)stream;
  (void)err_out;
  (void)target_has_q2_lm_head;
  return true;
#else
  (void)target_has_q2_lm_head;
  const bool want_hot49k = []() {
    const char* env = std::getenv("GLITTER_SPARKQWEN_DF2_HOT49K");
    return !(env && std::strcmp(env, "0") == 0);
  }();
  if (!want_hot49k || !loaded_ || d_target_lm_head_w == nullptr || hidden_size != kHidden) {
    return true;
  }

  std::vector<std::uint32_t> hot_ids;
  if (!decode_qwen4_hot_vocab_49k(vocab_size, hot_ids)) {
    return true;  // Non-Qwen4 vocab: keep full target lm_head cleanly
  }
  const std::uint32_t hot_n = static_cast<std::uint32_t>(hot_ids.size());

  // Release any previous hot LM head + captured graphs.
  if (d_hot_lm_slab_) {
    cudaFree(d_hot_lm_slab_);
    d_hot_lm_slab_ = nullptr;
  }
  has_hot_lm_head_ = false;
  hot_lm_head_is_fp8_ = false;
  hot_vocab_size_ = 0u;
  hot_lm_head_ = {};
  hot_lm_head_fp8_ = {};
  d_hot_vocab_ids_ = nullptr;
  for (int b = 0; b < kMaxBanks; ++b) {
    if (draft_graph_exec_[b]) {
      cudaGraphExecDestroy(static_cast<cudaGraphExec_t>(draft_graph_exec_[b]));
      draft_graph_exec_[b] = nullptr;
      draft_graph_logits_[b] = nullptr;
    }
    draft_graph_failed_[b] = false;
  }

  const bool force_hot49k_fp4 = []() {
    const char* env = std::getenv("GLITTER_SPARKQWEN_DF2_HOT49K_FP4");
    return (env && std::strcmp(env, "1") == 0);
  }();
  const bool use_fp8_hot = target_lm_head_is_fp8 && !force_hot49k_fp4;

  std::size_t off = 0;
  auto res = [&](std::size_t bytes) -> std::size_t {
    const std::size_t cur = off;
    off = align256(off + bytes);
    return cur;
  };
  const std::size_t o_w = use_fp8_hot ? res(static_cast<std::size_t>(hot_n) * kHidden)
                                      : res(static_cast<std::size_t>(hot_n) * (kHidden / 2u));
  const std::size_t o_sc = use_fp8_hot ? res(static_cast<std::size_t>(hot_n) * sizeof(float))
                                       : res(static_cast<std::size_t>(hot_n) * (kHidden / 16u));
  const std::size_t o_ids = res(static_cast<std::size_t>(hot_n) * sizeof(std::uint32_t));

  if (cudaMalloc(&d_hot_lm_slab_, off) != cudaSuccess) {
    if (err_out) *err_out = "DFlash2 cudaMalloc hot-49K LM head failed";
    return false;
  }

  auto* hb = static_cast<unsigned char*>(d_hot_lm_slab_);
  d_hot_vocab_ids_ = reinterpret_cast<std::uint32_t*>(hb + o_ids);
  if (cudaMemcpy(d_hot_vocab_ids_, hot_ids.data(),
                 static_cast<std::size_t>(hot_n) * sizeof(std::uint32_t),
                 cudaMemcpyHostToDevice) != cudaSuccess) {
    cudaFree(d_hot_lm_slab_);
    d_hot_lm_slab_ = nullptr;
    d_hot_vocab_ids_ = nullptr;
    if (err_out) *err_out = "DFlash2 upload hot-49K IDs failed";
    return false;
  }

  if (use_fp8_hot) {
    hot_lm_head_fp8_.w = hb + o_w;
    hot_lm_head_fp8_.scale = reinterpret_cast<float*>(hb + o_sc);
    launch_dflash2_fp8_gather_lm_head(d_target_lm_head_w, d_target_lm_head_row_scale,
                                      d_hot_vocab_ids_, hot_n, kHidden, hot_lm_head_fp8_.w,
                                      hot_lm_head_fp8_.scale, stream);
    cudaStreamSynchronize(static_cast<cudaStream_t>(stream));
    hot_lm_head_is_fp8_ = true;
  } else {
    void* d_amax_tmp = nullptr;
    if (cudaMalloc(&d_amax_tmp, sizeof(std::uint32_t)) != cudaSuccess) {
      cudaFree(d_hot_lm_slab_);
      d_hot_lm_slab_ = nullptr;
      d_hot_vocab_ids_ = nullptr;
      if (err_out) *err_out = "DFlash2 cudaMalloc hot-49K amax tmp failed";
      return false;
    }
    hot_lm_head_.w = hb + o_w;
    hot_lm_head_.scales = hb + o_sc;
    hot_lm_head_.scale2 = launch_dflash2_nvfp4_gather_lm_head(
        d_target_lm_head_w, d_target_lm_head_row_scale, target_lm_head_is_fp8, d_hot_vocab_ids_,
        hot_n, kHidden, hot_lm_head_.w, hot_lm_head_.scales, d_amax_tmp, stream);
    cudaStreamSynchronize(static_cast<cudaStream_t>(stream));
    cudaFree(d_amax_tmp);
  }

  hot_vocab_size_ = hot_n;
  has_hot_lm_head_ = true;
  total_bytes_ += off;
  if (hot_lm_head_is_fp8_) {
    std::fprintf(stderr,
                 "[glitter-sparkqwen] DFlash2 hot-49K FP8 draft LM head built (%u rows, %.1f MiB)\n",
                 hot_n, static_cast<double>(off) / (1024.0 * 1024.0));
  } else {
    std::fprintf(stderr,
                 "[glitter-sparkqwen] DFlash2 hot-49K NVFP4 draft LM head built (%u rows, %.1f MiB, "
                 "scale2=%.6g)\n",
                 hot_n, static_cast<double>(off) / (1024.0 * 1024.0), hot_lm_head_.scale2);
  }
  return true;
#endif
}

void Qwen4DFlash2Drafter::reset_bank(int bank) {
  if (bank < 0 || bank >= num_banks_) return;
  bank_ctx_start_[bank] = 0;
  bank_ctx_end_[bank] = 0;
}

void Qwen4DFlash2Drafter::rewind_bank(int bank, std::uint32_t new_ctx_len) {
  if (bank < 0 || bank >= num_banks_) return;
  if (new_ctx_len <= bank_ctx_start_[bank]) {
    bank_ctx_start_[bank] = new_ctx_len;
    bank_ctx_end_[bank] = new_ctx_len;
  } else if (new_ctx_len < bank_ctx_end_[bank]) {
    bank_ctx_end_[bank] = new_ctx_len;
  }
}

bool Qwen4DFlash2Drafter::append_context(int bank, const void* d_taps_5h, std::uint32_t n_rows,
                                         std::uint32_t pos0, void* stream, std::string* err_out) {
#if !GLITTER_HAS_CUDA
  (void)bank;
  (void)d_taps_5h;
  (void)n_rows;
  (void)pos0;
  (void)stream;
  (void)err_out;
  return false;
#else
  if (!loaded_ || bank < 0 || bank >= num_banks_ || n_rows == 0) return true;
  auto s = static_cast<cudaStream_t>(stream);

  if (pos0 != bank_ctx_end_[bank]) {
    bank_ctx_start_[bank] = pos0;
    bank_ctx_end_[bank] = pos0;
  }

  const std::uint32_t skip = (n_rows > kSlidingWindow) ? (n_rows - kSlidingWindow) : 0u;
  if (skip > 0u) {
    bank_ctx_start_[bank] = pos0 + skip;
    bank_ctx_end_[bank] = pos0 + skip;
  }

  constexpr std::uint32_t kCtxChunk = 512u;
  constexpr std::uint32_t kCtxKvTotalRows = kNumLayers * 2u * kKvDim;
  Df2CtxLayerPtrs ctx_ptrs{};
  for (std::uint32_t l = 0; l < kNumLayers; ++l) {
    ctx_ptrs.k_norm[l] = layers_[l].k_norm;
    ctx_ptrs.k_ring[l] = d_k_ring_[bank][l];
    ctx_ptrs.v_ring[l] = d_v_ring_[bank][l];
  }

  auto run_lin = [&](const void* x, const LinearWeight& w, void* out, std::uint32_t rows,
                     std::uint32_t N, std::uint32_t K) {
    if (use_nvfp4_body_) {
      launch_dflash2_nvfp4_linear_bf16(x, w.nvfp4.w, w.nvfp4.scales, w.nvfp4.scale2, out, rows, N,
                                       K, stream);
    } else {
      launch_dflash2_fp8_linear_bf16(x, w.fp8.w, w.fp8.scale, out, rows, N, K, stream);
    }
  };

  for (std::uint32_t off = skip; off < n_rows; off += kCtxChunk) {
    const std::uint32_t cnt = std::min(kCtxChunk, n_rows - off);
    const std::uint32_t p_base = pos0 + off;

    const void* taps_ptr = static_cast<const unsigned char*>(d_taps_5h) +
                           static_cast<std::size_t>(off) * (kNumTaps * kHidden) * 2u;
    // 1-2. fc: [cnt, 10240] -> [cnt, 2048] -> hidden_norm
    run_lin(taps_ptr, fc_, d_ctx_hidden_, cnt, kHidden, kNumTaps * kHidden);
    launch_dflash2_rms_norm(d_ctx_hidden_, d_hidden_norm_, d_ctx_hidden_, cnt, kHidden, 1e-6f,
                            stream);

    // 3-4. Single fused 5-layer K/V GEMV ([cnt, 2048] -> [cnt, 2560]) + 1-launch K-norm+RoPE+scatter!
    run_lin(d_ctx_hidden_, fused_ctx_kv_, d_ctx_kv_, cnt, kCtxKvTotalRows, kHidden);
    launch_dflash2_ctx_kv_scatter(d_ctx_kv_, ctx_ptrs, cnt, p_base, kSlidingWindow, kNumKvHeads,
                                  kHeadDim, kRopeTheta, 1e-6f, stream);

    bank_ctx_end_[bank] = p_base + cnt;
    if (bank_ctx_end_[bank] - bank_ctx_start_[bank] > kSlidingWindow) {
      bank_ctx_start_[bank] = bank_ctx_end_[bank] - kSlidingWindow;
    }
  }
  (void)s;
  (void)err_out;
  return true;
#endif
}

bool Qwen4DFlash2Drafter::propose(int bank, std::uint32_t anchor_token, std::uint32_t position,
                                  const void* d_target_embed, const void* d_lm_head_w,
                                  const float* d_lm_head_row_scale, bool lm_head_is_fp8,
                                  void* d_shared_logits, std::uint32_t out_block[kBlockSize],
                                  float* out_conf, void* stream, std::string* err_out,
                                  const Q2LmHeadView* q2_lm_head) {
#if !GLITTER_HAS_CUDA
  (void)bank;
  (void)anchor_token;
  (void)position;
  (void)d_target_embed;
  (void)d_lm_head_w;
  (void)d_lm_head_row_scale;
  (void)lm_head_is_fp8;
  (void)d_shared_logits;
  (void)out_block;
  (void)out_conf;
  (void)stream;
  (void)q2_lm_head;
  if (err_out) *err_out = "Qwen4 DFlash2 requires CUDA";
  return false;
#else
  if (!loaded_ || bank < 0 || bank >= num_banks_) return false;
  auto s = static_cast<cudaStream_t>(stream);

  const std::uint32_t ctx_end = std::min(bank_ctx_end_[bank], position);
  std::uint32_t ctx_start = bank_ctx_start_[bank];
  if (ctx_end > ctx_start + kSlidingWindow) ctx_start = ctx_end - kSlidingWindow;
  const std::uint32_t ctx_count = (ctx_end > ctx_start) ? (ctx_end - ctx_start) : 0u;

  DraftHostPinned stack_pin{};
  auto* hp = h_pinned_ ? static_cast<DraftHostPinned*>(h_pinned_) : &stack_pin;
  hp->hdr.block_toks[0] = anchor_token;
  for (std::uint32_t i = 1; i < kBlockSize; ++i) hp->hdr.block_toks[i] = kMaskTokenId;
  for (std::uint32_t i = 0; i < kBlockSize; ++i) hp->hdr.block_pos[i] = position + i;
  hp->hdr.ctx_ring_info[0] = ctx_start;
  hp->hdr.ctx_ring_info[1] = ctx_count;
  hp->hdr.anchor = anchor_token;

  // Single packed H2D copy (76 bytes) for all step inputs instead of 4 separate copies.
  cudaMemcpyAsync(d_step_hdr_, &hp->hdr, sizeof(DraftStepHeader), cudaMemcpyHostToDevice, s);

  auto run_lin = [&](const void* x, const LinearWeight& w, void* out, std::uint32_t rows,
                     std::uint32_t N, std::uint32_t K) {
    if (use_nvfp4_body_) {
      launch_dflash2_nvfp4_linear_bf16(x, w.nvfp4.w, w.nvfp4.scales, w.nvfp4.scale2, out, rows, N,
                                       K, stream);
    } else {
      launch_dflash2_fp8_linear_bf16(x, w.fp8.w, w.fp8.scale, out, rows, N, K, stream);
    }
  };

  auto emit_draft_body = [&]() {
    // 1. Noise block embeddings: [anchor, mask x 7] from target's embed_tokens
    launch_embed_gather(d_block_toks_, d_target_embed, d_stream_, kBlockSize, kHidden,
                        valid_vocab_size_, stream);

    // 2. 5 bidirectional Qwen3 + DFlash2 grouped dynamic causal conv layers
    constexpr std::size_t kOutDeltaByteOff =
        static_cast<std::size_t>(kConvTaps) * kConvNumGroups * 2u;
    constexpr std::size_t kOutBaseByteOff =
        static_cast<std::size_t>(kConvTaps) * kHidden * 2u;

    for (std::uint32_t l = 0; l < kNumLayers; ++l) {
      const auto& lw = layers_[l];

      launch_dflash2_rms_norm(d_stream_, lw.input_norm, d_norm_, kBlockSize, kHidden, 1e-6f,
                              stream);
      run_lin(d_norm_, lw.attn_conv.proj, d_conv_delta_, kBlockSize, kConvDeltaDim, kHidden);
      launch_dflash2_conv(d_norm_, d_conv_delta_, lw.attn_conv.base_kernel, d_conv_out_, kBlockSize,
                          kHidden, kConvGroupSize, kConvNumGroups, kConvTaps, stream);

      run_lin(d_conv_out_, lw.qkv_proj, d_qkv_, kBlockSize, kQDim + 2u * kKvDim, kHidden);
      launch_dflash2_qkv_prep(d_qkv_, lw.q_norm, lw.k_norm, d_q_, d_k_, d_v_, d_block_pos_,
                              kBlockSize, kNumQHeads, kNumKvHeads, kHeadDim, kRopeTheta, 1e-6f,
                              stream);

      launch_dflash2_bidir_attn(d_q_, d_k_ring_[bank][l], d_v_ring_[bank][l], d_k_, d_v_,
                                d_attn_partials_, d_attn_out_, d_ctx_ring_info_, kBlockSize,
                                kSlidingWindow, kNumQHeads, kNumKvHeads, kHeadDim, stream);
      run_lin(d_attn_out_, lw.o_proj, d_acc_, kBlockSize, kHidden, kQDim);
      launch_dflash2_conv(d_acc_,
                          static_cast<const unsigned char*>(d_conv_delta_) + kOutDeltaByteOff,
                          static_cast<const unsigned char*>(lw.attn_conv.base_kernel) +
                              kOutBaseByteOff,
                          d_conv_out_, kBlockSize, kHidden, kConvGroupSize, kConvNumGroups,
                          kConvTaps, stream);
      launch_dflash2_res_add(d_stream_, d_conv_out_, kBlockSize * kHidden, stream);

      launch_dflash2_rms_norm(d_stream_, lw.post_attn_norm, d_norm_, kBlockSize, kHidden, 1e-6f,
                              stream);
      run_lin(d_norm_, lw.mlp_conv.proj, d_conv_delta_, kBlockSize, kConvDeltaDim, kHidden);
      launch_dflash2_conv(d_norm_, d_conv_delta_, lw.mlp_conv.base_kernel, d_conv_out_, kBlockSize,
                          kHidden, kConvGroupSize, kConvNumGroups, kConvTaps, stream);
      if (lw.gate_up_proj.nvfp4.w != nullptr && lw.gate_up_proj.nvfp4.scales != nullptr &&
          (kHidden % 256u == 0u) && (kInter % 16u == 0u)) {
        launch_dflash2_nvfp4_swiglu_packed(d_conv_out_, lw.gate_up_proj.nvfp4.w,
                                           lw.gate_up_proj.nvfp4.scales,
                                           lw.gate_up_proj.nvfp4.scale2, d_mlp_act_, kBlockSize,
                                           kInter, kHidden, stream);
      } else {
        run_lin(d_conv_out_, lw.gate_up_proj, d_mlp_gu_, kBlockSize, 2u * kInter, kHidden);
        launch_dflash2_silu_mul_packed(d_mlp_gu_, d_mlp_act_, kBlockSize, kInter, stream);
      }
      run_lin(d_mlp_act_, lw.down_proj, d_acc_, kBlockSize, kHidden, kInter);
      launch_dflash2_conv(d_acc_,
                          static_cast<const unsigned char*>(d_conv_delta_) + kOutDeltaByteOff,
                          static_cast<const unsigned char*>(lw.mlp_conv.base_kernel) +
                              kOutBaseByteOff,
                          d_conv_out_, kBlockSize, kHidden, kConvGroupSize, kConvNumGroups,
                          kConvTaps, stream);
      launch_dflash2_res_add(d_stream_, d_conv_out_, kBlockSize * kHidden, stream);
    }

    // 3. Final norm + hot-49K draft lm_head, or zero-overhead shared target Q2-exact 248K lm_head
    launch_dflash2_rms_norm(d_stream_, d_final_norm_, d_norm_, kBlockSize, kHidden, 1e-6f, stream);
    const std::uint32_t logit_cols = has_hot_lm_head_ ? hot_vocab_size_ : valid_vocab_size_;
    if (has_hot_lm_head_) {
      if (hot_lm_head_is_fp8_) {
        launch_dflash2_fp8_linear_bf16(d_norm_, hot_lm_head_fp8_.w, hot_lm_head_fp8_.scale,
                                       d_shared_logits, kBlockSize, hot_vocab_size_, kHidden,
                                       stream);
      } else {
        launch_dflash2_nvfp4_linear_bf16(d_norm_, hot_lm_head_.w, hot_lm_head_.scales,
                                         hot_lm_head_.scale2, d_shared_logits, kBlockSize,
                                         hot_vocab_size_, kHidden, stream);
      }
    } else if (q2_lm_head != nullptr && q2_lm_head->codes != nullptr &&
               q2_lm_head->scales != nullptr) {
      launch_lm_head_q2_exact(d_norm_, d_lm_head_w, d_lm_head_row_scale, lm_head_is_fp8,
                              q2_lm_head->codes, q2_lm_head->scales, q2_lm_head->row_max,
                              q2_lm_head->cand_count, q2_lm_head->cand_ids, d_shared_logits,
                              kBlockSize, valid_vocab_size_, kHidden, stream);
    } else {
      launch_lm_head(d_norm_, d_lm_head_w, d_lm_head_row_scale, lm_head_is_fp8, d_shared_logits,
                     kBlockSize, valid_vocab_size_, kHidden, stream);
    }

    // 4. Bilinear candidate selector with confidence scoring (maps hot-49K local IDs -> global)
    launch_dflash2_bf16_linear_small_m(d_norm_, d_sel_hproj_, d_proj_h_, kBlockSize, kSelectorRank,
                                       kHidden, stream);
    launch_dflash2_candidate_selector(
        d_shared_logits, d_proj_h_, d_sel_pred_cb_, d_sel_succ_cb_, d_draft_out_, d_anchor_,
        kBlockSize, logit_cols, valid_vocab_size_, has_hot_lm_head_ ? d_hot_vocab_ids_ : nullptr,
        kSelectorRank, kSelectorTopK, d_sel_scratch_, stream);
  };

  static const bool allow_draft_graph = []() {
    const char* ge = std::getenv("GLITTER_SPARKQWEN_GRAPHS");
    const char* pe = std::getenv("GLITTER_SPARKQWEN_PROFILE");
    if (ge && std::strcmp(ge, "0") == 0) return false;
    if (pe && std::strcmp(pe, "1") == 0) return false;
    return true;
  }();

  if (s != nullptr && allow_draft_graph) {
    if (draft_graph_exec_[bank] != nullptr && draft_graph_logits_[bank] != d_shared_logits) {
      cudaGraphExecDestroy(static_cast<cudaGraphExec_t>(draft_graph_exec_[bank]));
      draft_graph_exec_[bank] = nullptr;
      draft_graph_logits_[bank] = nullptr;
      draft_graph_failed_[bank] = false;
    }
    if (draft_graph_exec_[bank] == nullptr && !draft_graph_failed_[bank]) {
      cudaError_t ce0 = cudaStreamBeginCapture(s, cudaStreamCaptureModeRelaxed);
      if (ce0 == cudaSuccess) {
        emit_draft_body();
        cudaGraph_t graph = nullptr;
        cudaError_t ce1 = cudaStreamEndCapture(s, &graph);
        if (ce1 == cudaSuccess && graph != nullptr) {
          cudaGraphExec_t exec = nullptr;
          cudaError_t ce2 = cudaGraphInstantiate(&exec, graph, nullptr, nullptr, 0);
          if (ce2 == cudaSuccess && exec != nullptr) {
            draft_graph_exec_[bank] = exec;
            draft_graph_logits_[bank] = d_shared_logits;
            std::fprintf(stderr,
                         "[glitter-sparkqwen] DFlash2 CUDA graph captured (bank=%d)\n", bank);
          } else {
            draft_graph_failed_[bank] = true;
            std::fprintf(stderr,
                         "[glitter-sparkqwen] WARNING: DFlash2 graph instantiate failed (bank=%d): %s\n",
                         bank, cudaGetErrorString(ce2));
          }
          cudaGraphDestroy(graph);
        } else {
          draft_graph_failed_[bank] = true;
          (void)cudaGetLastError();
          std::fprintf(stderr,
                       "[glitter-sparkqwen] WARNING: DFlash2 graph end-capture failed (bank=%d): %s\n",
                       bank, cudaGetErrorString(ce1));
        }
      } else {
        draft_graph_failed_[bank] = true;
        (void)cudaGetLastError();
        std::fprintf(stderr,
                     "[glitter-sparkqwen] WARNING: DFlash2 graph begin-capture failed (bank=%d): %s\n",
                     bank, cudaGetErrorString(ce0));
      }
    }
    if (draft_graph_exec_[bank] != nullptr) {
      cudaError_t le = cudaGraphLaunch(static_cast<cudaGraphExec_t>(draft_graph_exec_[bank]), s);
      if (le != cudaSuccess) {
        if (err_out) *err_out = std::string("DFlash2 graph launch error: ") + cudaGetErrorString(le);
        return false;
      }
    } else {
      emit_draft_body();
    }
  } else {
    emit_draft_body();
  }

  cudaMemcpyAsync(hp->draft_out, d_draft_out_, sizeof(hp->draft_out), cudaMemcpyDeviceToHost, s);
  cudaError_t ce = cudaStreamSynchronize(s);
  if (ce != cudaSuccess) {
    if (err_out) *err_out = std::string("DFlash2 sync error: ") + cudaGetErrorString(ce);
    return false;
  }
  out_block[0] = anchor_token;
  for (std::uint32_t i = 1; i < kBlockSize; ++i) out_block[i] = hp->draft_out[i];
  if (out_conf) {
    out_conf[0] = 0.0f;
    for (std::uint32_t i = 1; i < kBlockSize; ++i) {
      float c = 0.0f;
      std::memcpy(&c, &hp->draft_out[kBlockSize + i], sizeof(float));
      out_conf[i] = c;
    }
  }
  (void)err_out;
  return true;
#endif
}

}  // namespace glitter::sparkqwen
