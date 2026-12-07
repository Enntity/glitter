#include "dflash2.hpp"

#include <algorithm>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <unordered_map>

#include "kernels_inkling.hpp"

#if GLITTER_HAS_CUDA
#include <cuda_runtime.h>
#endif

namespace glitter::inkling {

namespace {

inline std::size_t align256(std::size_t v) { return (v + 255u) & ~std::size_t(255u); }

struct SfTensorInfo {
  std::size_t offset{0};
  std::size_t nbytes{0};
};

// Minimal, zero-dependency safetensors header parser (extracts data_offsets for every tensor).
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

struct DraftHostPinned {
  std::uint32_t block_toks[DFlash2Drafter::kBlockSize];
  std::uint32_t block_pos[DFlash2Drafter::kBlockSize];
  std::uint32_t ctx_ring_info[2];
  std::uint32_t anchor;
  std::uint32_t draft_out[2u * DFlash2Drafter::kBlockSize];
};

}  // namespace

DFlash2Drafter::~DFlash2Drafter() { release(); }

void DFlash2Drafter::release() {
#if GLITTER_HAS_CUDA
  for (int b = 0; b < kMaxBanks; ++b) {
    if (draft_graph_exec_[b]) {
      cudaGraphExecDestroy(static_cast<cudaGraphExec_t>(draft_graph_exec_[b]));
      draft_graph_exec_[b] = nullptr;
      draft_graph_logits_[b] = nullptr;
    }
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
  if (d_weight_slab_) {
    cudaFree(d_weight_slab_);
    d_weight_slab_ = nullptr;
  }
#endif
  loaded_ = false;
  total_bytes_ = 0;
}

bool DFlash2Drafter::load(const std::string& safetensors_path, int num_banks,
                          std::uint32_t valid_vocab_size, std::string* err_out) {
#if !GLITTER_HAS_CUDA
  (void)safetensors_path;
  (void)num_banks;
  (void)valid_vocab_size;
  if (err_out) *err_out = "DFlash2 requires CUDA build";
  return false;
#else
  release();
  num_banks_ = std::clamp(num_banks, 1, kMaxBanks);
  valid_vocab_size_ = valid_vocab_size;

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

  // ── 1. Plan single weight slab (FP8 for all dense layer GEMMs + fc, BF16 for norms/codebooks) ──
  std::size_t woff = 0;
  auto wres = [&](std::size_t bytes) -> std::size_t {
    std::size_t cur = woff;
    woff = align256(woff + bytes);
    return cur;
  };
  struct Fp8Off {
    std::size_t w{0}, sc{0};
    std::uint32_t N{0}, K{0};
    std::string name;
  };
  struct Bf16Off {
    std::size_t p{0};
    std::size_t nbytes{0};
    std::string name;
  };
  std::vector<Fp8Off> fp8_specs;
  std::vector<Bf16Off> bf16_specs;

  auto add_fp8 = [&](const std::string& name, std::uint32_t N, std::uint32_t K) -> std::size_t {
    Fp8Off sp{};
    sp.w = wres(static_cast<std::size_t>(N) * K);
    sp.sc = wres(static_cast<std::size_t>(N) * sizeof(float));
    sp.N = N;
    sp.K = K;
    sp.name = name;
    fp8_specs.push_back(sp);
    return fp8_specs.size() - 1u;
  };
  auto add_bf16 = [&](const std::string& name, std::size_t nbytes) -> std::size_t {
    Bf16Off sp{};
    sp.p = wres(nbytes);
    sp.nbytes = nbytes;
    sp.name = name;
    bf16_specs.push_back(sp);
    return bf16_specs.size() - 1u;
  };

  const std::size_t idx_fc = add_fp8("fc.weight", kHidden, 4u * kHidden);
  const std::size_t idx_hnorm = add_bf16("hidden_norm.weight", kHidden * 2u);
  const std::size_t idx_fnorm = add_bf16("norm.weight", kHidden * 2u);
  const std::size_t idx_shproj =
      add_bf16("candidate_selector.hidden_projection.weight", kSelectorRank * kHidden * 2u);
  const std::size_t idx_predcb =
      add_bf16("candidate_selector.predecessor_codebook", 201024ull * kSelectorRank * 2u);
  const std::size_t idx_succcb =
      add_bf16("candidate_selector.successor_codebook", 201024ull * kSelectorRank * 2u);

  struct LayerIdx {
    std::size_t inorm, pnorm, qnorm, knorm;
    std::size_t q, k, v, o, gate, up, down;
    std::size_t ac_base, ac_proj, mc_base, mc_proj;
  };
  LayerIdx lidx[kNumLayers]{};
  for (std::uint32_t l = 0; l < kNumLayers; ++l) {
    const std::string pfx = "layers." + std::to_string(l) + ".";
    lidx[l].inorm = add_bf16(pfx + "input_layernorm.weight", kHidden * 2u);
    lidx[l].pnorm = add_bf16(pfx + "post_attention_layernorm.weight", kHidden * 2u);
    lidx[l].qnorm = add_bf16(pfx + "self_attn.q_norm.weight", kHeadDim * 2u);
    lidx[l].knorm = add_bf16(pfx + "self_attn.k_norm.weight", kHeadDim * 2u);
    lidx[l].q = add_fp8(pfx + "self_attn.q_proj.weight", kQDim, kHidden);
    lidx[l].k = add_fp8(pfx + "self_attn.k_proj.weight", kKvDim, kHidden);
    lidx[l].v = add_fp8(pfx + "self_attn.v_proj.weight", kKvDim, kHidden);
    lidx[l].o = add_fp8(pfx + "self_attn.o_proj.weight", kHidden, kQDim);
    lidx[l].gate = add_fp8(pfx + "mlp.gate_proj.weight", kInter, kHidden);
    lidx[l].up = add_fp8(pfx + "mlp.up_proj.weight", kInter, kHidden);
    lidx[l].down = add_fp8(pfx + "mlp.down_proj.weight", kHidden, kInter);
    lidx[l].ac_base = add_bf16(pfx + "attention_conv.base_kernel", 2u * kConvTaps * kHidden * 2u);
    lidx[l].ac_proj = add_fp8(pfx + "attention_conv.kernel_projection.weight", kConvDeltaDim, kHidden);
    lidx[l].mc_base = add_bf16(pfx + "mlp_conv.base_kernel", 2u * kConvTaps * kHidden * 2u);
    lidx[l].mc_proj = add_fp8(pfx + "mlp_conv.kernel_projection.weight", kConvDeltaDim, kHidden);
  }

  // Verify every required tensor exists before allocating
  for (const auto& sp : fp8_specs) {
    auto it = info.find(sp.name);
    if (it == info.end() || it->second.nbytes != static_cast<std::size_t>(sp.N) * sp.K * 2u) {
      if (err_out) *err_out = "DFlash2 missing or mismatched FP8 tensor: " + sp.name;
      return false;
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

  // Upload BF16 tensors directly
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

  // Upload & quantize FP8 tensors via one reusable temporary BF16 staging buffer (~42 MB max)
  std::size_t max_fp8_src = 0;
  for (const auto& sp : fp8_specs) {
    max_fp8_src = std::max(max_fp8_src, static_cast<std::size_t>(sp.N) * sp.K * 2u);
  }
  void* d_tmp_bf16 = nullptr;
  if (cudaMalloc(&d_tmp_bf16, max_fp8_src) != cudaSuccess) {
    release();
    if (err_out) *err_out = "DFlash2 cudaMalloc quant temp failed";
    return false;
  }
  for (const auto& sp : fp8_specs) {
    const auto& ti = info.at(sp.name);
    hbuf.resize(ti.nbytes);
    f.seekg(static_cast<std::streamoff>(data_base + ti.offset));
    f.read(reinterpret_cast<char*>(hbuf.data()), static_cast<std::streamsize>(ti.nbytes));
    if (!f || cudaMemcpy(d_tmp_bf16, hbuf.data(), ti.nbytes, cudaMemcpyHostToDevice) != cudaSuccess) {
      cudaFree(d_tmp_bf16);
      release();
      if (err_out) *err_out = "DFlash2 FP8 stage failed for " + sp.name;
      return false;
    }
    launch_fp8_quantize_rows(d_tmp_bf16, wb + sp.w, reinterpret_cast<float*>(wb + sp.sc), sp.N,
                             sp.K, nullptr);
  }
  cudaDeviceSynchronize();
  cudaFree(d_tmp_bf16);

  // Bind weight pointers
  auto bind_fp8 = [&](std::size_t idx) -> Fp8Weight {
    return {wb + fp8_specs[idx].w, reinterpret_cast<float*>(wb + fp8_specs[idx].sc)};
  };
  auto bind_bf16 = [&](std::size_t idx) -> void* { return wb + bf16_specs[idx].p; };
  fc_ = bind_fp8(idx_fc);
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
    lw.q_proj = bind_fp8(lidx[l].q);
    lw.k_proj = bind_fp8(lidx[l].k);
    lw.v_proj = bind_fp8(lidx[l].v);
    lw.o_proj = bind_fp8(lidx[l].o);
    lw.gate_proj = bind_fp8(lidx[l].gate);
    lw.up_proj = bind_fp8(lidx[l].up);
    lw.down_proj = bind_fp8(lidx[l].down);
    lw.attn_conv.base_kernel = bind_bf16(lidx[l].ac_base);
    lw.attn_conv.proj = bind_fp8(lidx[l].ac_proj);
    lw.mlp_conv.base_kernel = bind_bf16(lidx[l].mc_base);
    lw.mlp_conv.proj = bind_fp8(lidx[l].mc_proj);
  }

  // ── 2. Per-bank 2048-slot ring KV cache (2 banks * 5 layers * 2 * 2048 * 1024 * 2 B = 84 MB) ──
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
    std::size_t cur = soff;
    soff = align256(soff + bytes);
    return cur;
  };
  constexpr std::size_t kCtxChunk = 512u;
  const std::size_t o_ctx_h = sres(kCtxChunk * kHidden * 2u);
  const std::size_t o_ctx_k = sres(kCtxChunk * kKvDim * 2u);
  const std::size_t o_ctx_v = sres(kCtxChunk * kKvDim * 2u);
  const std::size_t o_ctx_pos = sres(kCtxChunk * sizeof(std::uint32_t));
  const std::size_t o_ctx_slots = sres(kCtxChunk * sizeof(std::uint32_t));
  const std::size_t o_stream = sres(kBlockSize * kHidden * 2u);
  const std::size_t o_norm = sres(kBlockSize * kHidden * 2u);
  const std::size_t o_cdelta = sres(kBlockSize * kConvDeltaDim * 2u);
  const std::size_t o_cout = sres(kBlockSize * kHidden * 2u);
  const std::size_t o_q = sres(kBlockSize * kQDim * 2u);
  const std::size_t o_k = sres(kBlockSize * kKvDim * 2u);
  const std::size_t o_v = sres(kBlockSize * kKvDim * 2u);
  const std::size_t o_aout = sres(kBlockSize * kQDim * 2u);
  const std::size_t o_apart =
      sres(static_cast<std::size_t>(kBlockSize) * kNumQHeads * 8u * (kHeadDim + 2u) * sizeof(float));
  const std::size_t o_acc = sres(kBlockSize * kHidden * 2u);
  const std::size_t o_mg = sres(kBlockSize * kInter * 2u);
  const std::size_t o_mu = sres(kBlockSize * kInter * 2u);
  const std::size_t o_ph = sres(kBlockSize * kSelectorRank * 2u);
  const std::size_t o_btoks = sres(kBlockSize * sizeof(std::uint32_t));
  const std::size_t o_bpos = sres(kBlockSize * sizeof(std::uint32_t));
  const std::size_t o_rinfo = sres(2u * sizeof(std::uint32_t));
  const std::size_t o_anc = sres(sizeof(std::uint32_t));
  const std::size_t o_dout = sres(2u * kBlockSize * sizeof(std::uint32_t));
  const std::size_t sel_words = 4u + 2u * kBlockSize * 16u * 16u + kBlockSize + 2u * kBlockSize * 16u;
  const std::size_t o_sel_sc = sres(sel_words * sizeof(std::uint32_t));

  if (cudaMalloc(&d_scratch_slab_, soff) != cudaSuccess) {
    release();
    if (err_out) *err_out = "DFlash2 cudaMalloc scratch failed";
    return false;
  }
  cudaMemset(d_scratch_slab_, 0, soff);
  auto* sb = static_cast<unsigned char*>(d_scratch_slab_);
  d_ctx_hidden_ = sb + o_ctx_h;
  d_ctx_k_ = sb + o_ctx_k;
  d_ctx_v_ = sb + o_ctx_v;
  d_ctx_pos_ = reinterpret_cast<std::uint32_t*>(sb + o_ctx_pos);
  d_ctx_slots_ = reinterpret_cast<std::uint32_t*>(sb + o_ctx_slots);
  d_stream_ = sb + o_stream;
  d_norm_ = sb + o_norm;
  d_conv_delta_ = sb + o_cdelta;
  d_conv_out_ = sb + o_cout;
  d_q_ = sb + o_q;
  d_k_ = sb + o_k;
  d_v_ = sb + o_v;
  d_attn_out_ = sb + o_aout;
  d_attn_partials_ = reinterpret_cast<float*>(sb + o_apart);
  d_acc_ = sb + o_acc;
  d_mlp_gate_ = sb + o_mg;
  d_mlp_up_ = sb + o_mu;
  d_proj_h_ = sb + o_ph;
  d_block_toks_ = reinterpret_cast<std::uint32_t*>(sb + o_btoks);
  d_block_pos_ = reinterpret_cast<std::uint32_t*>(sb + o_bpos);
  d_ctx_ring_info_ = reinterpret_cast<std::uint32_t*>(sb + o_rinfo);
  d_anchor_ = reinterpret_cast<std::uint32_t*>(sb + o_anc);
  d_draft_out_ = reinterpret_cast<std::uint32_t*>(sb + o_dout);
  d_sel_scratch_ = reinterpret_cast<std::uint32_t*>(sb + o_sel_sc);
  (void)cudaMallocHost(&h_pinned_, sizeof(DraftHostPinned));

  total_bytes_ = woff + kv_total + soff;
  loaded_ = true;
  std::fprintf(stderr,
               "[glitter-inkling] DFlash2 drafter loaded (5L FP8 + BF16 codebooks, %.1f MiB, %d banks)\n",
               static_cast<double>(total_bytes_) / (1024.0 * 1024.0), num_banks_);
  return true;
#endif
}

void DFlash2Drafter::reset_bank(int bank) {
  if (bank < 0 || bank >= num_banks_) return;
  bank_ctx_start_[bank] = 0;
  bank_ctx_end_[bank] = 0;
}

void DFlash2Drafter::rewind_bank(int bank, std::uint32_t new_ctx_len) {
  if (bank < 0 || bank >= num_banks_) return;
  if (new_ctx_len <= bank_ctx_start_[bank]) {
    bank_ctx_start_[bank] = new_ctx_len;
    bank_ctx_end_[bank] = new_ctx_len;
  } else if (new_ctx_len < bank_ctx_end_[bank]) {
    bank_ctx_end_[bank] = new_ctx_len;
  }
}

bool DFlash2Drafter::append_context(int bank, const void* d_taps_4h, std::uint32_t n_rows,
                                    std::uint32_t pos0, void* stream, std::string* err_out) {
#if !GLITTER_HAS_CUDA
  (void)bank;
  (void)d_taps_4h;
  (void)n_rows;
  (void)pos0;
  (void)stream;
  (void)err_out;
  return false;
#else
  if (!loaded_ || bank < 0 || bank >= num_banks_ || n_rows == 0) return true;
  auto s = static_cast<cudaStream_t>(stream);

  // If the new positions aren't contiguous with existing bank_ctx_end_, reset ring cleanly.
  if (pos0 != bank_ctx_end_[bank]) {
    bank_ctx_start_[bank] = pos0;
    bank_ctx_end_[bank] = pos0;
  }

  // Only keep the most recent kSlidingWindow rows if n_rows > kSlidingWindow
  std::uint32_t skip = (n_rows > kSlidingWindow) ? (n_rows - kSlidingWindow) : 0u;
  if (skip > 0u) {
    bank_ctx_start_[bank] = pos0 + skip;
    bank_ctx_end_[bank] = pos0 + skip;
  }

  constexpr std::uint32_t kCtxChunk = 512u;
  std::vector<std::uint32_t> h_pos(kCtxChunk);
  std::vector<std::uint32_t> h_slots(kCtxChunk);

  for (std::uint32_t off = skip; off < n_rows; off += kCtxChunk) {
    const std::uint32_t cnt = std::min(kCtxChunk, n_rows - off);
    const std::uint32_t p_base = pos0 + off;
    for (std::uint32_t i = 0; i < cnt; ++i) {
      h_pos[i] = p_base + i;
      h_slots[i] = (p_base + i) % kSlidingWindow;
    }
    cudaMemcpyAsync(d_ctx_pos_, h_pos.data(), cnt * sizeof(std::uint32_t), cudaMemcpyHostToDevice,
                    s);
    cudaMemcpyAsync(d_ctx_slots_, h_slots.data(), cnt * sizeof(std::uint32_t),
                    cudaMemcpyHostToDevice, s);

    const void* taps_ptr = static_cast<const unsigned char*>(d_taps_4h) +
                           static_cast<std::size_t>(off) * (4u * kHidden) * 2u;
    // fc: [cnt, 9216] -> [cnt, 2304] -> hidden_norm
    launch_fp8_linear_bf16(taps_ptr, fc_.w, fc_.scale, d_ctx_hidden_, cnt, kHidden, 4u * kHidden,
                           stream);
    launch_dflash2_rms_norm(d_ctx_hidden_, d_hidden_norm_, d_ctx_hidden_, cnt, kHidden, 1e-6f,
                            stream);

    // Project ctx K/V for each of the 5 drafter layers (NO input_layernorm on ctx!)
    for (std::uint32_t l = 0; l < kNumLayers; ++l) {
      const auto& lw = layers_[l];
      launch_fp8_linear_bf16(d_ctx_hidden_, lw.k_proj.w, lw.k_proj.scale, d_ctx_k_, cnt, kKvDim,
                             kHidden, stream);
      launch_fp8_linear_bf16(d_ctx_hidden_, lw.v_proj.w, lw.v_proj.scale, d_ctx_v_, cnt, kKvDim,
                             kHidden, stream);
      launch_dflash2_rms_norm(d_ctx_k_, lw.k_norm, d_ctx_k_, cnt * kNumKvHeads, kHeadDim, 1e-6f,
                              stream);
      launch_dflash2_rope_neox(nullptr, d_ctx_k_, d_ctx_pos_, cnt, 0u, kNumKvHeads, kHeadDim,
                               10000.0f, stream);
      launch_dflash2_ring_kv_write(d_ctx_k_, d_ctx_v_, d_k_ring_[bank][l], d_v_ring_[bank][l],
                                   d_ctx_slots_, cnt, kKvDim, stream);
    }
    bank_ctx_end_[bank] = p_base + cnt;
    if (bank_ctx_end_[bank] - bank_ctx_start_[bank] > kSlidingWindow) {
      bank_ctx_start_[bank] = bank_ctx_end_[bank] - kSlidingWindow;
    }
  }
  (void)err_out;
  return true;
#endif
}

bool DFlash2Drafter::propose(int bank, std::uint32_t anchor_token, std::uint32_t position,
                             const void* d_target_embed, const void* d_lm_head_w,
                             const void* d_lm_head_s, float lm_head_s2, void* d_shared_logits,
                             std::uint32_t out_block[kBlockSize], float* out_conf, void* stream,
                             std::string* err_out) {
#if !GLITTER_HAS_CUDA
  (void)bank;
  (void)anchor_token;
  (void)position;
  (void)d_target_embed;
  (void)d_lm_head_w;
  (void)d_lm_head_s;
  (void)lm_head_s2;
  (void)d_shared_logits;
  (void)out_block;
  (void)out_conf;
  (void)stream;
  if (err_out) *err_out = "DFlash2 requires CUDA";
  return false;
#else
  if (!loaded_ || bank < 0 || bank >= num_banks_) return false;
  auto s = static_cast<cudaStream_t>(stream);

  // Determine valid context window strictly before `position` (<= kSlidingWindow)
  std::uint32_t ctx_end = std::min(bank_ctx_end_[bank], position);
  std::uint32_t ctx_start = bank_ctx_start_[bank];
  if (ctx_end > ctx_start + kSlidingWindow) ctx_start = ctx_end - kSlidingWindow;
  const std::uint32_t ctx_count = (ctx_end > ctx_start) ? (ctx_end - ctx_start) : 0u;

  DraftHostPinned stack_pin{};
  auto* hp = h_pinned_ ? static_cast<DraftHostPinned*>(h_pinned_) : &stack_pin;
  hp->block_toks[0] = anchor_token;
  for (std::uint32_t i = 1; i < kBlockSize; ++i) hp->block_toks[i] = kMaskTokenId;
  for (std::uint32_t i = 0; i < kBlockSize; ++i) hp->block_pos[i] = position + i;
  hp->ctx_ring_info[0] = ctx_start;
  hp->ctx_ring_info[1] = ctx_count;
  hp->anchor = anchor_token;

  cudaMemcpyAsync(d_block_toks_, hp->block_toks, sizeof(hp->block_toks), cudaMemcpyHostToDevice, s);
  cudaMemcpyAsync(d_block_pos_, hp->block_pos, sizeof(hp->block_pos), cudaMemcpyHostToDevice, s);
  cudaMemcpyAsync(d_ctx_ring_info_, hp->ctx_ring_info, sizeof(hp->ctx_ring_info),
                  cudaMemcpyHostToDevice, s);
  cudaMemcpyAsync(d_anchor_, &hp->anchor, sizeof(hp->anchor), cudaMemcpyHostToDevice, s);

  auto emit_draft_body = [&]() {
    // 1. Noise block embeddings: [anchor, mask x 7] from target's pre-normed embed table
    launch_embed_gather(d_target_embed, d_block_toks_, d_stream_, kBlockSize, kHidden, stream);

    // 2. 5 bidirectional Qwen3 + DFlash2 grouped dynamic causal conv layers
    constexpr std::size_t kOutDeltaByteOff =
        static_cast<std::size_t>(kConvTaps) * kConvNumGroups * 2u;
    constexpr std::size_t kOutBaseByteOff =
        static_cast<std::size_t>(kConvTaps) * kHidden * 2u;

    for (std::uint32_t l = 0; l < kNumLayers; ++l) {
      const auto& lw = layers_[l];

      // 2a. input_layernorm + attention_conv prepare
      launch_dflash2_rms_norm(d_stream_, lw.input_norm, d_norm_, kBlockSize, kHidden, 1e-6f,
                              stream);
      launch_fp8_linear_bf16(d_norm_, lw.attn_conv.proj.w, lw.attn_conv.proj.scale, d_conv_delta_,
                             kBlockSize, kConvDeltaDim, kHidden, stream);
      launch_dflash2_conv(d_norm_, d_conv_delta_, lw.attn_conv.base_kernel, d_conv_out_, kBlockSize,
                          kHidden, kConvGroupSize, kConvNumGroups, kConvTaps, stream);

      // 2b. Q/K/V projections + per-head q_norm/k_norm + Neox RoPE
      launch_fp8_linear_bf16(d_conv_out_, lw.q_proj.w, lw.q_proj.scale, d_q_, kBlockSize, kQDim,
                             kHidden, stream);
      launch_fp8_linear_bf16(d_conv_out_, lw.k_proj.w, lw.k_proj.scale, d_k_, kBlockSize, kKvDim,
                             kHidden, stream);
      launch_fp8_linear_bf16(d_conv_out_, lw.v_proj.w, lw.v_proj.scale, d_v_, kBlockSize, kKvDim,
                             kHidden, stream);
      launch_dflash2_rms_norm(d_q_, lw.q_norm, d_q_, kBlockSize * kNumQHeads, kHeadDim, 1e-6f,
                              stream);
      launch_dflash2_rms_norm(d_k_, lw.k_norm, d_k_, kBlockSize * kNumKvHeads, kHeadDim, 1e-6f,
                              stream);
      launch_dflash2_rope_neox(d_q_, d_k_, d_block_pos_, kBlockSize, kNumQHeads, kNumKvHeads,
                               kHeadDim, 10000.0f, stream);

      // 2c. Shared-KV Bidirectional attention over [ctx_ring, noise_kv] + o_proj + attention_conv finish + residual
      launch_dflash2_bidir_attn(d_q_, d_k_ring_[bank][l], d_v_ring_[bank][l], d_k_, d_v_,
                                d_attn_partials_, d_attn_out_, d_ctx_ring_info_, kBlockSize,
                                kSlidingWindow, kNumQHeads, kNumKvHeads, kHeadDim, stream);
      launch_fp8_linear_bf16(d_attn_out_, lw.o_proj.w, lw.o_proj.scale, d_acc_, kBlockSize, kHidden,
                             kQDim, stream);
      launch_dflash2_conv(d_acc_,
                          static_cast<const unsigned char*>(d_conv_delta_) + kOutDeltaByteOff,
                          static_cast<const unsigned char*>(lw.attn_conv.base_kernel) +
                              kOutBaseByteOff,
                          d_conv_out_, kBlockSize, kHidden, kConvGroupSize, kConvNumGroups,
                          kConvTaps, stream);
      launch_dflash2_res_add(d_stream_, d_conv_out_, kBlockSize * kHidden, stream);

      // 2d. post_attention_layernorm + mlp_conv prepare + SwiGLU MLP + mlp_conv finish + residual
      launch_dflash2_rms_norm(d_stream_, lw.post_attn_norm, d_norm_, kBlockSize, kHidden, 1e-6f,
                              stream);
      launch_fp8_linear_bf16(d_norm_, lw.mlp_conv.proj.w, lw.mlp_conv.proj.scale, d_conv_delta_,
                             kBlockSize, kConvDeltaDim, kHidden, stream);
      launch_dflash2_conv(d_norm_, d_conv_delta_, lw.mlp_conv.base_kernel, d_conv_out_, kBlockSize,
                          kHidden, kConvGroupSize, kConvNumGroups, kConvTaps, stream);
      launch_fp8_linear_bf16(d_conv_out_, lw.gate_proj.w, lw.gate_proj.scale, d_mlp_gate_,
                             kBlockSize, kInter, kHidden, stream);
      launch_fp8_linear_bf16(d_conv_out_, lw.up_proj.w, lw.up_proj.scale, d_mlp_up_, kBlockSize,
                             kInter, kHidden, stream);
      launch_dflash2_silu_mul(d_mlp_gate_, d_mlp_up_, d_mlp_gate_, kBlockSize * kInter, stream);
      launch_fp8_linear_bf16(d_mlp_gate_, lw.down_proj.w, lw.down_proj.scale, d_acc_, kBlockSize,
                             kHidden, kInter, stream);
      launch_dflash2_conv(d_acc_,
                          static_cast<const unsigned char*>(d_conv_delta_) + kOutDeltaByteOff,
                          static_cast<const unsigned char*>(lw.mlp_conv.base_kernel) +
                              kOutBaseByteOff,
                          d_conv_out_, kBlockSize, kHidden, kConvGroupSize, kConvNumGroups,
                          kConvTaps, stream);
      launch_dflash2_res_add(d_stream_, d_conv_out_, kBlockSize * kHidden, stream);
    }

    // 3. Final norm + shared target NVFP4 lm_head (8 rows -> [8, kVocabStride]) + mask pad cols
    launch_dflash2_rms_norm(d_stream_, d_final_norm_, d_norm_, kBlockSize, kHidden, 1e-6f, stream);
    launch_skinny_w4a16(d_norm_, kBlockSize, kHidden, kVocabStride, d_lm_head_w, d_lm_head_s,
                        lm_head_s2, d_shared_logits, valid_vocab_size_, nullptr, nullptr, 1.0f,
                        nullptr, 0u, stream);
    launch_mask_pad_logits(d_shared_logits, kBlockSize, valid_vocab_size_, kVocabStride, stream);

    // 4. Bilinear candidate selector: proj_h [8, 256] + on-device greedy chain walk (< 0.05 ms!)
    launch_bf16_linear_small_m(d_norm_, d_sel_hproj_, d_proj_h_, kBlockSize, kSelectorRank, kHidden,
                               stream);
    launch_dflash2_candidate_selector(d_shared_logits, d_proj_h_, d_sel_pred_cb_, d_sel_succ_cb_,
                                      d_draft_out_, d_anchor_, kBlockSize, kVocabStride,
                                      kSelectorRank, kSelectorTopK, d_sel_scratch_, stream);
  };

  // Capture / replay CUDA graph for zero host launch overhead!
  if (s != nullptr) {
    if (draft_graph_exec_[bank] != nullptr && draft_graph_logits_[bank] != d_shared_logits) {
      cudaGraphExecDestroy(static_cast<cudaGraphExec_t>(draft_graph_exec_[bank]));
      draft_graph_exec_[bank] = nullptr;
      draft_graph_logits_[bank] = nullptr;
    }
    if (draft_graph_exec_[bank] == nullptr) {
      if (cudaStreamBeginCapture(s, cudaStreamCaptureModeRelaxed) == cudaSuccess) {
        emit_draft_body();
        cudaGraph_t graph = nullptr;
        if (cudaStreamEndCapture(s, &graph) == cudaSuccess && graph != nullptr) {
          cudaGraphExec_t exec = nullptr;
          if (cudaGraphInstantiate(&exec, graph, nullptr, nullptr, 0) == cudaSuccess &&
              exec != nullptr) {
            draft_graph_exec_[bank] = exec;
            draft_graph_logits_[bank] = d_shared_logits;
          }
          cudaGraphDestroy(graph);
        }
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
  return true;
#endif
}

}  // namespace glitter::inkling
