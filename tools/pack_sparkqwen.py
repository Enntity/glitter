#!/usr/bin/env python3
"""Streaming `.glit` v1 packer for SparkQwen (Qwen4-35B-A3B NVFP4) in Glitter (SM121).

Produces a unified, zero-copy 256B-aligned `.sparkle` bundle (`sparkle.json` +
`qwen4-35b-a3b.glit` + optional mmap'd `ple_ngram.bin` + optional DFlash2 drafter +
tokenizer assets):

  - Streams safetensors with minimal RAM overhead (no full-model load into RAM).
  - Strips unused `mtp.*` speculative-head weights (`1.60 GiB` saved).
  - Packs the native Qwen4 ViT-1152/16 multimodal vision tower (`model.visual.*` -> `vis.*`,
    `0.832 GiB` BF16, 333 tensors) by default so live camera vision works out of the box
    (pass `--no-vision` for a text-only bundle).
  - Quantizes `lm_head.weight` to per-row FP8 E4M3 by default (halving VRAM 0.95 -> 0.47 GiB
    and accelerating both target decode and DFlash2 propose; pass `--bf16-lm-head` for BF16).
  - Optionally bundles a RadixArk DFlash2 speculative drafter (`--dflash2-dir <path>`) as
    `dflash2.safetensors` inside the `.sparkle` directory.
  - Supports `--ple-mode mmap` (default, 0 GiB GPU WeightArena — concatenates the 128
    FP8 E4M3 n-gram shards into flat `ple_ngram.bin`, `19.07 GiB` on disk) and
    `--ple-mode resident` (streams `ple.ngram_table` into `.glit` for 0-page-fault GPU gather).
  - Pre-transposes every mHC `input_mix_weight_up` from `[hc*H, rank]` to `[rank, hc*H]`
    and widens `hc_norm` + `ple.norm_{key,query,conv}` + `gdn.dt_bias` to FP32 so runtime
    loads require zero layout transforms.
  - Interleaves GDN `in_proj_b` / `in_proj_a` into `L{i}.gdn.ba_w` (`[2*nv, H]`, groups of
    `vpg` beta rows followed by `vpg` alpha rows) matching `qwen4exp_decode_fuse.cu`.
  - Stacks per-expert ModelOpt NVFP4 weights, E4M3 scales, `weight_scale_2`, and calibrated
    `input_scale` contiguously per layer (`[256, N, K/2]`, `[256, N, K/16]`, `[256]`).
"""

from __future__ import annotations

import argparse
import json
import mmap
import shutil
import struct
import time
from pathlib import Path

import numpy as np

from pack_avatarlive import (
    ALIGN,
    DTYPE_BF16,
    DTYPE_F32,
    DTYPE_FP8_E4M3,
    DTYPE_NVFP4_E2M1,
    MAX_NAME_LEN,
    StreamingGlitWriter,
    align_up,
)

MODEL_KIND_LLM = 0


def bf16_to_f32(u16: np.ndarray) -> np.ndarray:
    return (u16.astype(np.uint32) << 16).view(np.float32)


def f32_to_bf16_rtne(x: np.ndarray) -> np.ndarray:
    u = np.ascontiguousarray(x, dtype=np.float32).view(np.uint32)
    lsb = (u >> 16) & np.uint32(1)
    u = u + np.uint32(0x7FFF) + lsb
    return (u >> 16).astype(np.uint16)


def quantize_f32_to_e4m3_rowwise(w_f32: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Per-row symmetric FP8 E4M3 quantization (max representable finite value = 448.0)."""
    amax = np.max(np.abs(w_f32), axis=1).astype(np.float32)
    row_scale = np.where(amax > 0.0, amax / 448.0, 1.0).astype(np.float32)
    inv_scale = np.divide(
        np.float32(448.0), amax, out=np.zeros_like(amax, dtype=np.float32), where=amax > 0.0
    )[:, None]
    scaled = np.clip(w_f32 * inv_scale, -448.0, 448.0)

    # Exact IEEE E4M3FN encoding via vectorized bit-packing (sign:1, exp:4 bias 7, mant:3).
    sign = (scaled < 0.0).astype(np.uint8) << 7
    ax = np.abs(scaled).astype(np.float32)
    u = ax.view(np.uint32)
    f_exp = ((u >> 23) & 0xFF).astype(np.int32) - 127
    f_man = (u & 0x7FFFFF).astype(np.uint32)

    out = np.zeros(ax.shape, dtype=np.uint8)
    # Normal E4M3: exp in [-6, 8] -> biased e in [1, 15]
    norm_mask = f_exp >= -6
    if np.any(norm_mask):
        e = f_exp[norm_mask] + 7
        m_full = f_man[norm_mask]
        # Round to nearest even on top 3 mantissa bits (shift right by 20).
        round_bit = (m_full >> 19) & 1
        sticky = (m_full & 0x7FFFF) != 0
        lsb = (m_full >> 20) & 1
        m = (m_full >> 20) + (round_bit & (sticky | lsb))
        carry = m >= 8
        e = np.where(carry, e + 1, e)
        m = np.where(carry, 0, m)
        # Clamp to max finite 448.0 -> e=15, m=6 (e=15, m=7 is NaN in E4M3FN).
        over = (e > 15) | ((e == 15) & (m >= 7))
        e = np.where(over, 15, e)
        m = np.where(over, 6, m)
        out[norm_mask] = ((e.astype(np.uint8) << 3) | m.astype(np.uint8))

    # Subnormal E4M3: step = 2^-9 -> value = m * 2^-9, m in [0..7]
    sub_mask = (~norm_mask) & (ax > 0.0)
    if np.any(sub_mask):
        q = np.rint(ax[sub_mask] * 512.0).astype(np.int32)
        q = np.clip(q, 0, 8)
        out[sub_mask] = np.where(q == 8, np.uint8(0x08), q.astype(np.uint8))

    # Avoid -0.0
    out = np.where(out == 0, np.uint8(0), out | sign)
    return out, row_scale


class SafetensorsStore:
    """Zero-dependency mmap reader supporting both sharded and single-file checkpoints."""

    def __init__(self, model_dir: Path):
        self.files: dict[str, tuple[object, mmap.mmap, int, dict]] = {}
        self.weight_map: dict[str, str] = {}
        idx_path = model_dir / "model.safetensors.index.json"
        if idx_path.exists():
            idx = json.loads(idx_path.read_text())["weight_map"]
            self.weight_map = dict(idx)
            sf_names = sorted(set(idx.values()))
        else:
            sf_files = sorted(p.name for p in model_dir.glob("*.safetensors"))
            if not sf_files:
                raise FileNotFoundError(f"No safetensors found in {model_dir}")
            sf_names = sf_files

        for sf_name in sf_names:
            p = model_dir / sf_name
            f = p.open("rb")
            mm = mmap.mmap(f.fileno(), 0, access=mmap.ACCESS_READ)
            hdr_len = struct.unpack("<Q", mm[:8])[0]
            hdr = json.loads(mm[8 : 8 + hdr_len])
            self.files[sf_name] = (f, mm, 8 + hdr_len, hdr)
            if not idx_path.exists():
                for k in hdr:
                    if k != "__metadata__":
                        self.weight_map[k] = sf_name

    def has(self, name: str) -> bool:
        return name in self.weight_map

    def _loc(self, name: str) -> tuple[mmap.mmap, int, int, list[int], str]:
        sf = self.weight_map[name]
        _, mm, base, hdr = self.files[sf]
        meta = hdr[name]
        lo, hi = meta["data_offsets"]
        return mm, base + lo, hi - lo, meta["shape"], meta["dtype"]

    def meta(self, name: str) -> tuple[list[int], str, int]:
        _, _, nbytes, shape, dtype = self._loc(name)
        return shape, dtype, nbytes

    def view_bytes(self, name: str) -> tuple[memoryview, list[int], str]:
        mm, off, nbytes, shape, dtype = self._loc(name)
        return memoryview(mm)[off : off + nbytes], shape, dtype

    def as_u8(self, name: str) -> np.ndarray:
        mm, off, nbytes, shape, _ = self._loc(name)
        return np.frombuffer(mm, dtype=np.uint8, count=nbytes, offset=off).reshape(shape).copy()

    def as_u16(self, name: str) -> np.ndarray:
        mm, off, nbytes, shape, _ = self._loc(name)
        return np.frombuffer(mm, dtype=np.uint16, count=nbytes // 2, offset=off).reshape(shape).copy()

    def as_f32(self, name: str) -> np.ndarray:
        mm, off, nbytes, shape, dtype = self._loc(name)
        if dtype == "F32":
            return (
                np.frombuffer(mm, dtype=np.float32, count=nbytes // 4, offset=off)
                .reshape(shape)
                .copy()
            )
        if dtype == "BF16":
            u16 = np.frombuffer(mm, dtype=np.uint16, count=nbytes // 2, offset=off).reshape(shape)
            return bf16_to_f32(u16)
        if dtype == "F16":
            return (
                np.frombuffer(mm, dtype=np.float16, count=nbytes // 2, offset=off)
                .reshape(shape)
                .astype(np.float32)
            )
        raise ValueError(f"unsupported scalar/f32 dtype {dtype} for {name}")

    def close(self) -> None:
        for f, mm, _, _ in self.files.values():
            mm.close()
            f.close()


def add_streamed_tensor(
    writer: StreamingGlitWriter,
    name: str,
    dtype_id: int,
    shape: tuple[int, ...],
    total_bytes: int,
    chunks_iter,
    tensor_scale: float = 1.0,
) -> None:
    """Stream multi-GB tensor slices directly into a `.glit` file without buffering in RAM."""
    nb = name.encode("utf-8")
    if not nb or len(nb) >= MAX_NAME_LEN:
        raise ValueError(f"bad tensor name length: {name!r}")
    if len(shape) > 4:
        raise ValueError(f"rank > 4 unsupported: {name!r} {shape}")
    if len(writer.descs) >= writer.max_tensors:
        raise RuntimeError(f"exceeded max_tensors={writer.max_tensors}")
    writer.descs.append((name, dtype_id, shape, writer.rel_off, total_bytes, float(tensor_scale)))
    written = 0
    for chunk in chunks_iter:
        mv = memoryview(chunk).cast("B")
        writer.f.write(mv)
        written += len(mv)
    if written != total_bytes:
        raise RuntimeError(f"streamed size mismatch for {name}: wrote {written} != {total_bytes}")
    pad = align_up(total_bytes, ALIGN) - total_bytes
    if pad:
        writer.f.write(b"\x00" * pad)
    writer.rel_off = align_up(writer.rel_off + total_bytes, ALIGN)


def pack_linear(
    writer: StreamingGlitWriter, st: SafetensorsStore, src_prefix: str, dst_prefix: str
) -> None:
    """Pack an MXFP8 (`F8_E4M3` + `weight_scale`) or BF16 linear projection."""
    w_key = f"{src_prefix}.weight"
    s_key = f"{src_prefix}.weight_scale"
    w_mv, w_sh, w_dt = st.view_bytes(w_key)
    try:
        if w_dt == "F8_E4M3" and st.has(s_key):
            s_mv, s_sh, _ = st.view_bytes(s_key)
            try:
                writer.add(f"{dst_prefix}.w", DTYPE_FP8_E4M3, tuple(w_sh), w_mv)
                writer.add(f"{dst_prefix}.s", DTYPE_FP8_E4M3, tuple(s_sh), s_mv)
            finally:
                s_mv.release()
        elif w_dt == "BF16":
            writer.add(dst_prefix, DTYPE_BF16, tuple(w_sh), w_mv)
        else:
            arr = f32_to_bf16_rtne(st.as_f32(w_key))
            writer.add(dst_prefix, DTYPE_BF16, tuple(w_sh), arr.tobytes())
    finally:
        w_mv.release()


def pack_hc(
    writer: StreamingGlitWriter,
    st: SafetensorsStore,
    src_prefix: str,
    dst_prefix: str,
    has_inject: bool,
) -> None:
    """Pack one mHC site: F32 hc_norm, BF16 down, pre-transposed BF16 up_t [rank, hc*H], inject."""
    norm_f32 = np.ascontiguousarray(st.as_f32(f"{src_prefix}.hc_norm.weight"), dtype=np.float32)
    writer.add(f"{dst_prefix}.hc_norm", DTYPE_F32, tuple(norm_f32.shape), norm_f32.tobytes())

    down_mv, down_sh, _ = st.view_bytes(f"{src_prefix}.input_mix_weight_down.weight")
    try:
        writer.add(f"{dst_prefix}.down", DTYPE_BF16, tuple(down_sh), down_mv)
    finally:
        down_mv.release()

    # Pre-transpose [hc*H, rank] -> [rank, hc*H] for coalesced decode `hc_pre_finish_x4`.
    up_u16 = st.as_u16(f"{src_prefix}.input_mix_weight_up.weight")
    up_t = np.ascontiguousarray(up_u16.T)
    writer.add(f"{dst_prefix}.up_t", DTYPE_BF16, tuple(up_t.shape), up_t.tobytes())

    if has_inject:
        inj_mv, inj_sh, _ = st.view_bytes(f"{src_prefix}.block_inject_weight.weight")
        try:
            writer.add(f"{dst_prefix}.inject", DTYPE_BF16, tuple(inj_sh), inj_mv)
        finally:
            inj_mv.release()


def discover_ple_shards(st: SafetensorsStore, ple_prefix: str) -> list[str]:
    """Find ordered `shard_0..N-1` keys under `ple_prefix`."""
    candidates = [
        f"{ple_prefix}.ple_embedding.ngram_embedding.shard_",
        f"{ple_prefix}.ple_embedding.ngram_embedding.embedding_shards.shard_",
        f"{ple_prefix}.ngram_embedding.shard_",
        f"{ple_prefix}.ngram_embedding.embedding_shards.shard_",
    ]
    for base in candidates:
        keys = []
        i = 0
        while True:
            k_w = f"{base}{i}.weight"
            k_raw = f"{base}{i}"
            if st.has(k_w):
                keys.append(k_w)
                i += 1
            elif st.has(k_raw):
                keys.append(k_raw)
                i += 1
            else:
                break
        if keys:
            return keys
    raise KeyError(f"Could not find PLE n-gram shards under {ple_prefix}")


def pack_bf16_tensor(
    writer: StreamingGlitWriter,
    st: SafetensorsStore,
    src_key: str,
    dst_name: str,
    reshape_to: tuple[int, ...] | None = None,
) -> int:
    """Pack a BF16 tensor (converting F32/F16 if needed), optionally reshaping its logical dims."""
    mv, sh, dt = st.view_bytes(src_key)
    try:
        out_shape = tuple(reshape_to) if reshape_to is not None else tuple(sh)
        if dt == "BF16":
            writer.add(dst_name, DTYPE_BF16, out_shape, mv)
            return len(mv)
        arr = f32_to_bf16_rtne(st.as_f32(src_key)).reshape(out_shape)
        raw = np.ascontiguousarray(arr).tobytes()
        writer.add(dst_name, DTYPE_BF16, out_shape, raw)
        return len(raw)
    finally:
        mv.release()


def pack_vision_tower(
    writer: StreamingGlitWriter, st: SafetensorsStore, vis_depth: int, vis_hidden: int
) -> tuple[int, int]:
    """Pack Qwen4 ViT (`model.visual.*` -> `vis.*`, BF16). Returns (tensor_count, byte_count)."""
    n_tensors = 0
    n_bytes = 0

    # Patch embed: Conv3d [H, 3, 2, 16, 16] flattened to 2D GEMM weight [H, 1536].
    pe_sh, _, _ = st.meta("model.visual.patch_embed.proj.weight")
    patch_in = int(np.prod(pe_sh[1:]))
    n_bytes += pack_bf16_tensor(
        writer,
        st,
        "model.visual.patch_embed.proj.weight",
        "vis.patch_embed.proj.weight",
        reshape_to=(int(pe_sh[0]), patch_in),
    )
    n_tensors += 1
    for suffix in ("patch_embed.proj.bias", "pos_embed.weight"):
        n_bytes += pack_bf16_tensor(writer, st, f"model.visual.{suffix}", f"vis.{suffix}")
        n_tensors += 1

    blk_suffixes = (
        "norm1.weight",
        "norm1.bias",
        "norm2.weight",
        "norm2.bias",
        "attn.qkv.weight",
        "attn.qkv.bias",
        "attn.proj.weight",
        "attn.proj.bias",
        "mlp.linear_fc1.weight",
        "mlp.linear_fc1.bias",
        "mlp.linear_fc2.weight",
        "mlp.linear_fc2.bias",
    )
    for b in range(vis_depth):
        for sfx in blk_suffixes:
            n_bytes += pack_bf16_tensor(
                writer, st, f"model.visual.blocks.{b}.{sfx}", f"vis.blocks.{b}.{sfx}"
            )
            n_tensors += 1

    for sfx in (
        "merger.norm.weight",
        "merger.norm.bias",
        "merger.linear_fc1.weight",
        "merger.linear_fc1.bias",
        "merger.linear_fc2.weight",
        "merger.linear_fc2.bias",
    ):
        n_bytes += pack_bf16_tensor(writer, st, f"model.visual.{sfx}", f"vis.{sfx}")
        n_tensors += 1

    _ = vis_hidden
    return n_tensors, n_bytes


def pack_sparkqwen(
    model_dir: Path,
    out_dir: Path,
    ple_mode: str = "mmap",
    fp8_lm_head: bool = True,
    include_vision: bool = True,
    dflash2_dir: Path | None = None,
    symlink_dflash2: bool = False,
    max_ctx: int = 65536,
    prefill_chunk: int = 1024,
    default_effort: str = "low",
) -> None:
    t0 = time.perf_counter()
    out_dir.mkdir(parents=True, exist_ok=True)
    cfg = json.loads((model_dir / "config.json").read_text())
    tc = cfg.get("text_config", cfg)

    n_layers = int(tc["num_hidden_layers"])
    hidden = int(tc["hidden_size"])
    vocab = int(tc["vocab_size"])
    eos_id = int(tc.get("eos_token_id", cfg.get("eos_token_id", 248044)))
    hc_count = int(tc.get("hc_count", 4))
    hc_lowrank = int(tc.get("hc_lowrank", 256))

    ple_ids = tc.get("ple_layer_ids", [2])
    # HuggingFace config `ple_layer_ids` is 1-indexed (2 -> layer index 1).
    ple_layer_id = int(ple_ids[0]) - 1 if ple_ids else 1
    ple_ngram_size = int(tc.get("ple_ngram_size", 3))
    ple_heads_per_ngram = int(tc.get("ple_heads_per_ngram", 8))
    ple_vocab_base = int(tc.get("ple_ngram_vocab_size_base", 10000000))
    ple_vocab_divisor = int(tc.get("ple_vocab_divisor", 512))
    ple_conv_k = int(tc.get("ple_conv_kernel_size", 4))
    ple_conv_dil = int(tc.get("ple_conv_dilation", 3))

    lin_nk = int(tc.get("linear_num_key_heads", 16))
    lin_nv = int(tc.get("linear_num_value_heads", 32))
    lin_hd = int(tc.get("linear_key_head_dim", 128))
    lin_conv_k = int(tc.get("linear_conv_kernel_dim", 4))

    nq = int(tc.get("num_attention_heads", 16))
    nkv = int(tc.get("num_key_value_heads", 2))
    attn_hd = int(tc.get("head_dim", 256))
    rope_params = tc.get("rope_parameters", {})
    rot_factor = float(rope_params.get("partial_rotary_factor", tc.get("partial_rotary_factor", 0.25)))
    attn_rot = int(round(attn_hd * rot_factor))
    rope_theta = float(rope_params.get("rope_theta", tc.get("rope_theta", 10000000.0)))

    idx_nh = int(tc.get("index_n_heads", 4))
    idx_hd = int(tc.get("index_head_dim", 128))
    idx_rot = int(round(idx_hd * rot_factor))
    idx_ratio = int(tc.get("index_ratio", 4))
    idx_topk = int(tc.get("index_topk", 2048))

    n_experts = int(tc.get("num_experts", 256))
    top_k = int(tc.get("num_experts_per_tok", 8))
    moe_inter = int(tc.get("moe_intermediate_size", 512))
    sh_inter = int(tc.get("shared_expert_intermediate_size", 512))
    rms_eps = float(tc.get("rms_norm_eps", 1e-6))

    st = SafetensorsStore(model_dir)
    try:
        lm_prefix = "model.language_model" if st.has("model.language_model.embed_tokens.weight") else "model"
        ple_prefix = f"{lm_prefix}.layers.{ple_layer_id}.ple"

        # Read PLE weight scale scalar.
        ple_scale_key = f"{ple_prefix}.ple_embedding.ngram_embedding.weight_scale"
        if not st.has(ple_scale_key):
            ple_scale_key = f"{ple_prefix}.ngram_embedding.weight_scale"
        ple_weight_scale = float(st.as_f32(ple_scale_key).reshape(-1)[0]) if st.has(ple_scale_key) else 1.0

        ple_shard_keys = discover_ple_shards(st, ple_prefix)
        shard_rows_total = 0
        shard_hd = 0
        for sk in ple_shard_keys:
            sh, dt, _ = st.meta(sk)
            if dt != "F8_E4M3":
                raise ValueError(f"Expected F8_E4M3 PLE shard, got {dt} for {sk}")
            shard_rows_total += int(sh[0])
            shard_hd = int(sh[1])

        vc = cfg.get("vision_config", {})
        has_vision = include_vision and st.has("model.visual.patch_embed.proj.weight")
        vis_depth = int(vc.get("depth", 27))
        vis_hidden = int(vc.get("hidden_size", 1152))
        vis_heads = int(vc.get("num_heads", 16))
        vis_inter = int(vc.get("intermediate_size", 4304))
        vis_patch = int(vc.get("patch_size", 16))
        vis_merge = int(vc.get("spatial_merge_size", 2))
        vis_npos = int(vc.get("num_position_embeddings", 2304))
        image_token_id = int(cfg.get("image_token_id", tc.get("image_token_id", 248056)))
        vis_start_id = int(cfg.get("vision_start_token_id", tc.get("vision_start_token_id", 248053)))
        vis_end_id = int(cfg.get("vision_end_token_id", tc.get("vision_end_token_id", 248054)))

        meta = {
            "arch": "sparkqwen",
            "model": "qwen4-35b-a3b",
            "num_hidden_layers": n_layers,
            "hidden_size": hidden,
            "vocab_size": vocab,
            "eos_token_id": eos_id,
            "hc_count": hc_count,
            "hc_lowrank": hc_lowrank,
            "ple_layer_id": ple_layer_id,
            "ple_ngram_size": ple_ngram_size,
            "ple_heads_per_ngram": ple_heads_per_ngram,
            "ple_vocab_size_base": ple_vocab_base,
            "ple_vocab_divisor": ple_vocab_divisor,
            "ple_conv_kernel": ple_conv_k,
            "ple_conv_dilation": ple_conv_dil,
            "ple_weight_scale": ple_weight_scale,
            "ple_total_rows": shard_rows_total,
            "ple_mode": ple_mode,
            "linear_num_key_heads": lin_nk,
            "linear_num_value_heads": lin_nv,
            "linear_head_dim": lin_hd,
            "linear_conv_kernel": lin_conv_k,
            "num_attention_heads": nq,
            "num_key_value_heads": nkv,
            "attn_head_dim": attn_hd,
            "attn_rotary_dim": attn_rot,
            "rope_theta": rope_theta,
            "index_n_heads": idx_nh,
            "index_head_dim": idx_hd,
            "index_rotary_dim": idx_rot,
            "index_ratio": idx_ratio,
            "index_topk": idx_topk,
            "num_experts": n_experts,
            "num_experts_per_tok": top_k,
            "moe_intermediate_size": moe_inter,
            "shared_expert_intermediate_size": sh_inter,
            "rms_norm_eps": rms_eps,
            "vision_packed": has_vision,
            "vision_depth": vis_depth,
            "vision_hidden_size": vis_hidden,
            "vision_num_heads": vis_heads,
            "vision_intermediate_size": vis_inter,
            "vision_patch_size": vis_patch,
            "vision_spatial_merge_size": vis_merge,
            "vision_num_position_embeddings": vis_npos,
            "image_token_id": image_token_id,
            "vision_start_token_id": vis_start_id,
            "vision_end_token_id": vis_end_id,
        }

        glit_name = "qwen4-35b-a3b.glit"
        glit_path = out_dir / glit_name
        w = StreamingGlitWriter(glit_path, MODEL_KIND_LLM, meta, max_tensors=4096)

        # 1. Embed tokens, final hc_head, lm_head.
        emb_mv, emb_sh, _ = st.view_bytes(f"{lm_prefix}.embed_tokens.weight")
        try:
            w.add("embed_tokens.weight", DTYPE_BF16, tuple(emb_sh), emb_mv)
        finally:
            emb_mv.release()

        pack_hc(w, st, f"{lm_prefix}.hyper_connection_mixer", "hc_head", has_inject=False)

        lm_key = "lm_head.weight" if st.has("lm_head.weight") else f"{lm_prefix}.embed_tokens.weight"
        if fp8_lm_head:
            lm_f32 = st.as_f32(lm_key)
            q8, rscale = quantize_f32_to_e4m3_rowwise(lm_f32)
            w.add("lm_head.weight", DTYPE_FP8_E4M3, tuple(q8.shape), q8.tobytes())
            w.add("lm_head.row_scale", DTYPE_F32, tuple(rscale.shape), rscale.tobytes())
            print(f"  quantized lm_head to per-row FP8 E4M3 ({q8.nbytes / 1e6:.1f} MB)", flush=True)
        else:
            lm_mv, lm_sh, _ = st.view_bytes(lm_key)
            try:
                w.add("lm_head.weight", DTYPE_BF16, tuple(lm_sh), lm_mv)
            finally:
                lm_mv.release()

        # 2. PLE projections, F32 norms, squeezed conv1d, and n-gram table (mmap or resident).
        pack_linear(w, st, f"{ple_prefix}.key_proj", "ple.key_proj")
        pack_linear(w, st, f"{ple_prefix}.value_proj", "ple.value_proj")
        ple_conv = st.as_u16(f"{ple_prefix}.conv1d.weight").reshape(hc_count * hidden, ple_conv_k)
        w.add("ple.conv1d", DTYPE_BF16, tuple(ple_conv.shape), np.ascontiguousarray(ple_conv).tobytes())
        for nm in ("norm_key", "norm_query", "norm_conv"):
            nf = np.ascontiguousarray(st.as_f32(f"{ple_prefix}.{nm}.weight"), dtype=np.float32)
            w.add(f"ple.{nm}", DTYPE_F32, tuple(nf.shape), nf.tobytes())
        w.add(
            "ple.weight_scale",
            DTYPE_F32,
            (1,),
            np.array([ple_weight_scale], dtype=np.float32).tobytes(),
        )

        ple_bin_name = ""
        if ple_mode == "resident":
            total_ple_bytes = shard_rows_total * shard_hd
            def _ple_chunks():
                for sk in ple_shard_keys:
                    mv, _, _ = st.view_bytes(sk)
                    try:
                        yield mv
                    finally:
                        mv.release()
            add_streamed_tensor(
                w,
                "ple.ngram_table",
                DTYPE_FP8_E4M3,
                (shard_rows_total, shard_hd),
                total_ple_bytes,
                _ple_chunks(),
            )
            print(
                f"  streamed resident PLE table ({len(ple_shard_keys)} shards, "
                f"{total_ple_bytes / (1024**3):.2f} GiB) into .glit",
                flush=True,
            )
        else:
            ple_bin_name = "ple_ngram.bin"
            ple_bin_path = out_dir / ple_bin_name
            written = 0
            with ple_bin_path.open("wb") as pf:
                for sk in ple_shard_keys:
                    mv, _, _ = st.view_bytes(sk)
                    try:
                        pf.write(mv)
                        written += len(mv)
                    finally:
                        mv.release()
            print(
                f"  wrote external mmap PLE table {ple_bin_name} ({len(ple_shard_keys)} shards, "
                f"{written / (1024**3):.2f} GiB)",
                flush=True,
            )

        # 3. All 40 layers (mHC + GDN/QSA + MoE).
        vpg = lin_nv // lin_nk
        for i in range(n_layers):
            lp = f"{lm_prefix}.layers.{i}"
            dp = f"L{i}"

            pack_hc(w, st, f"{lp}.attn_hyper_connection", f"{dp}.attn_hc", has_inject=True)
            pack_hc(w, st, f"{lp}.mlp_hyper_connection", f"{dp}.mlp_hc", has_inject=True)

            is_qsa = st.has(f"{lp}.self_attn.q_norm.weight")
            if is_qsa:
                ap = f"{lp}.self_attn"
                pack_linear(w, st, f"{ap}.q_proj", f"{dp}.qsa.q")
                pack_linear(w, st, f"{ap}.k_proj", f"{dp}.qsa.k")
                pack_linear(w, st, f"{ap}.v_proj", f"{dp}.qsa.v")
                pack_linear(w, st, f"{ap}.o_proj", f"{dp}.qsa.o")
                for nm in ("q_norm", "k_norm"):
                    mv, sh, _ = st.view_bytes(f"{ap}.{nm}.weight")
                    try:
                        w.add(f"{dp}.qsa.{nm}", DTYPE_BF16, tuple(sh), mv)
                    finally:
                        mv.release()
                pack_linear(w, st, f"{ap}.indexer.index_qk_proj", f"{dp}.qsa.idx_qk")
                for src_nm, dst_nm in (("q_layernorm", "idx_q_norm"), ("k_layernorm", "idx_k_norm")):
                    mv, sh, _ = st.view_bytes(f"{ap}.indexer.{src_nm}.weight")
                    try:
                        w.add(f"{dp}.qsa.{dst_nm}", DTYPE_BF16, tuple(sh), mv)
                    finally:
                        mv.release()
            else:
                gp = f"{lp}.linear_attn"
                pack_linear(w, st, f"{gp}.in_proj_qkv", f"{dp}.gdn.qkv")
                pack_linear(w, st, f"{gp}.in_proj_z", f"{dp}.gdn.z")
                pack_linear(w, st, f"{gp}.out_proj", f"{dp}.gdn.out")

                # Interleave in_proj_b / in_proj_a into groups of [vpg beta | vpg alpha] rows
                # matching `qwen4exp_decode_fuse.cu::qdf_gdn_block`.
                wb = st.as_u16(f"{gp}.in_proj_b.weight")  # [nv, H]
                wa = st.as_u16(f"{gp}.in_proj_a.weight")  # [nv, H]
                ba = np.empty((2 * lin_nv, hidden), dtype=np.uint16)
                for g in range(lin_nk):
                    ba[g * 2 * vpg : g * 2 * vpg + vpg] = wb[g * vpg : (g + 1) * vpg]
                    ba[g * 2 * vpg + vpg : (g + 1) * 2 * vpg] = wa[g * vpg : (g + 1) * vpg]
                w.add(f"{dp}.gdn.ba_w", DTYPE_BF16, tuple(ba.shape), ba.tobytes())

                conv_u16 = st.as_u16(f"{gp}.conv1d.weight").reshape(-1, lin_conv_k)
                w.add(
                    f"{dp}.gdn.conv1d",
                    DTYPE_BF16,
                    tuple(conv_u16.shape),
                    np.ascontiguousarray(conv_u16).tobytes(),
                )
                a_log = np.ascontiguousarray(st.as_f32(f"{gp}.A_log"), dtype=np.float32)
                dt_bias = np.ascontiguousarray(st.as_f32(f"{gp}.dt_bias"), dtype=np.float32)
                w.add(f"{dp}.gdn.a_log", DTYPE_F32, tuple(a_log.shape), a_log.tobytes())
                w.add(f"{dp}.gdn.dt_bias", DTYPE_F32, tuple(dt_bias.shape), dt_bias.tobytes())
                nm_mv, nm_sh, _ = st.view_bytes(f"{gp}.norm.weight")
                try:
                    w.add(f"{dp}.gdn.norm", DTYPE_BF16, tuple(nm_sh), nm_mv)
                finally:
                    nm_mv.release()

            # MoE router + shared expert + stacked NVFP4 routed experts.
            mp = f"{lp}.mlp"
            rt_mv, rt_sh, _ = st.view_bytes(f"{mp}.gate.weight")
            try:
                w.add(f"{dp}.moe.router", DTYPE_BF16, tuple(rt_sh), rt_mv)
            finally:
                rt_mv.release()

            pack_linear(w, st, f"{mp}.shared_expert.gate_proj", f"{dp}.moe.sh_gate")
            pack_linear(w, st, f"{mp}.shared_expert.up_proj", f"{dp}.moe.sh_up")
            pack_linear(w, st, f"{mp}.shared_expert.down_proj", f"{dp}.moe.sh_down")
            sg_u16 = st.as_u16(f"{mp}.shared_expert_gate.weight").reshape(hidden)
            w.add(
                f"{dp}.moe.sh_gate_w",
                DTYPE_BF16,
                (hidden,),
                np.ascontiguousarray(sg_u16).tobytes(),
            )

            for proj, dst_p, out_n, in_k in (
                ("gate_proj", "gate", moe_inter, hidden),
                ("up_proj", "up", moe_inter, hidden),
                ("down_proj", "down", hidden, moe_inter),
            ):
                q_stack = np.empty((n_experts, out_n, in_k // 2), dtype=np.uint8)
                sc_stack = np.empty((n_experts, out_n, in_k // 16), dtype=np.uint8)
                s2_stack = np.empty((n_experts,), dtype=np.float32)
                has_in = st.has(f"{mp}.experts.0.{proj}.input_scale")
                in_stack = np.empty((n_experts,), dtype=np.float32) if has_in else None

                for e in range(n_experts):
                    ep = f"{mp}.experts.{e}.{proj}"
                    q_stack[e] = st.as_u8(f"{ep}.weight")
                    sc_stack[e] = st.as_u8(f"{ep}.weight_scale")
                    s2_stack[e] = float(st.as_f32(f"{ep}.weight_scale_2").reshape(-1)[0])
                    if has_in and in_stack is not None:
                        in_stack[e] = float(st.as_f32(f"{ep}.input_scale").reshape(-1)[0])

                w.add(
                    f"{dp}.moe.{dst_p}.q",
                    DTYPE_NVFP4_E2M1,
                    (n_experts, out_n, in_k),
                    q_stack.tobytes(),
                )
                w.add(
                    f"{dp}.moe.{dst_p}.sc",
                    DTYPE_FP8_E4M3,
                    (n_experts, out_n, in_k // 16),
                    sc_stack.tobytes(),
                )
                w.add(f"{dp}.moe.{dst_p}.s2", DTYPE_F32, (n_experts,), s2_stack.tobytes())
                if has_in and in_stack is not None:
                    w.add(f"{dp}.moe.{dst_p}.in_sc", DTYPE_F32, (n_experts,), in_stack.tobytes())

            if (i + 1) % 8 == 0 or i + 1 == n_layers:
                print(
                    f"  packed layer {i + 1}/{n_layers} ({time.perf_counter() - t0:.1f}s)",
                    flush=True,
                )

        # 4. Optional native multimodal vision tower (`model.visual.*` -> `vis.*`, ~0.83 GiB BF16).
        if has_vision:
            vn, vb = pack_vision_tower(w, st, vis_depth, vis_hidden)
            print(
                f"  packed native vision tower ({vn} BF16 tensors, {vb / (1024**3):.3f} GiB)",
                flush=True,
            )
        elif include_vision:
            print("  warning: model.visual.* not found in checkpoint; packing text-only", flush=True)

        total_bytes = w.finish()
    finally:
        st.close()

    # Copy tokenizer assets into the `.sparkle` bundle.
    tok_asset = ""
    for cand in ("tiktoken.model", "tokenizer.json"):
        src_f = model_dir / cand
        if src_f.exists():
            shutil.copy2(src_f, out_dir / cand)
            if not tok_asset:
                tok_asset = cand
    tok_cfg_asset = ""
    for fname in ("tokenizer_config.json", "generation_config.json"):
        src_f = model_dir / fname
        if src_f.exists():
            shutil.copy2(src_f, out_dir / fname)
            if fname == "tokenizer_config.json":
                tok_cfg_asset = fname

    # Optional DFlash2 speculative drafter (`RadixArk/Qwen4-35B-A3B-Dflash2`).
    dflash2_asset = ""
    if dflash2_dir is not None:
        src_df = dflash2_dir if dflash2_dir.is_file() else (dflash2_dir / "model.safetensors")
        if not src_df.exists():
            raise FileNotFoundError(f"DFlash2 safetensors not found at {src_df}")
        dflash2_asset = "dflash2.safetensors"
        dst_df = out_dir / dflash2_asset
        if dst_df.exists() or dst_df.is_symlink():
            dst_df.unlink()
        if symlink_dflash2:
            dst_df.symlink_to(src_df.resolve())
        else:
            shutil.copy2(src_df, dst_df)
        print(
            f"  bundled DFlash2 drafter {dflash2_asset} "
            f"({src_df.stat().st_size / (1024**2):.1f} MiB, "
            f"{'symlink' if symlink_dflash2 else 'copied'})",
            flush=True,
        )

    assets: dict[str, str] = {}
    if tok_asset:
        assets["tokenizer"] = tok_asset
    if tok_cfg_asset:
        assets["tokenizer_config"] = tok_cfg_asset
    if ple_bin_name:
        assets["ple_table"] = ple_bin_name
    if dflash2_asset:
        assets["dflash2"] = dflash2_asset

    manifest = {
        "schema": "glitter.sparkle.pack.v1",
        "arch": "sparkqwen",
        "name": "qwen4-35b-a3b",
        "weights": glit_name,
        "assets": assets,
        "options": {
            "max_ctx": str(max_ctx),
            "prefill_chunk": str(prefill_chunk),
            "default_reasoning_effort": default_effort,
            "ple_mode": ple_mode,
        },
    }
    (out_dir / "sparkle.json").write_text(json.dumps(manifest, indent=2) + "\n")
    dt = time.perf_counter() - t0
    print(
        f"OK: {glit_path} ({total_bytes / (1024**3):.2f} GiB, {len(w.descs)} tensors, "
        f"ple_mode={ple_mode}, vision={has_vision}, fp8_lm_head={fp8_lm_head}, "
        f"dflash2={bool(dflash2_asset)}) in {dt:.1f}s",
        flush=True,
    )


def main() -> None:
    ap = argparse.ArgumentParser(description="Pack Qwen4-35B-A3B NVFP4 into a Glitter Sparkle bundle.")
    ap.add_argument("--model-dir", type=Path, required=True, help="Source HuggingFace checkpoint directory")
    ap.add_argument("--out-dir", type=Path, required=True, help="Output .sparkle directory")
    ap.add_argument(
        "--ple-mode",
        choices=("auto", "mmap", "resident"),
        default="auto",
        help="PLE 19.07 GiB n-gram table mode: auto (external ple_ngram.bin loaded GPU-resident w/ mmap fallback, default), mmap, or resident (embedded in .glit)",
    )
    lm_grp = ap.add_mutually_exclusive_group()
    lm_grp.add_argument(
        "--fp8-lm-head",
        dest="fp8_lm_head",
        action="store_true",
        default=True,
        help="Quantize lm_head.weight to per-row FP8 E4M3 (default ON; saves 0.47 GiB & speeds decode 2x)",
    )
    lm_grp.add_argument(
        "--bf16-lm-head",
        dest="fp8_lm_head",
        action="store_false",
        help="Keep lm_head.weight in BF16 instead of per-row FP8 E4M3",
    )
    ap.add_argument(
        "--no-vision",
        action="store_true",
        help="Skip packing model.visual.* (saves 0.83 GiB for text-only deployments)",
    )
    ap.add_argument(
        "--dflash2-dir",
        type=Path,
        default=None,
        help="Optional RadixArk Qwen4-35B-A3B DFlash2 drafter directory or model.safetensors path",
    )
    ap.add_argument(
        "--symlink-dflash2",
        action="store_true",
        help="Symlink dflash2.safetensors instead of copying when --dflash2-dir is provided",
    )
    ap.add_argument("--max-ctx", type=int, default=65536)
    ap.add_argument("--prefill-chunk", type=int, default=2048)
    ap.add_argument("--default-effort", type=str, default="low")
    args = ap.parse_args()
    pack_sparkqwen(
        model_dir=args.model_dir,
        out_dir=args.out_dir,
        ple_mode=args.ple_mode,
        fp8_lm_head=args.fp8_lm_head,
        include_vision=not args.no_vision,
        dflash2_dir=args.dflash2_dir,
        symlink_dflash2=args.symlink_dflash2,
        max_ctx=args.max_ctx,
        prefill_chunk=args.prefill_chunk,
        default_effort=args.default_effort,
    )


if __name__ == "__main__":
    main()
