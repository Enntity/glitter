#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Enntity Labs
"""Offline NVFP4 block-16 quantizer & `.glit` v1 model packer for Glitter (SM121).

Converts HuggingFace Qwen2 / Qwen2.5 / Qwen3 safetensors checkpoints into
Glitter's canonical 256B-aligned SM121 format:
  - Embeddings, RMSNorms, QK-Norms, QKV biases -> BF16
  - All Attention & MLP linear projections     -> NVFP4_E2M1 (block-16) + FP8_E4M3 scales
                                                  + FP32 per-tensor global scale in GlitTensorDesc

Zero PyTorch dependency — uses pure Python + NumPy for blazing-fast CPU packing.
"""

from __future__ import annotations

import argparse
import json
import struct
import time
from pathlib import Path
from typing import Iterable

MAGIC = b"GLITTER\x00"
VERSION = 1
ALIGN = 256
MAX_NAME_LEN = 96

DTYPE_F32 = 0
DTYPE_BF16 = 1
DTYPE_FP8_E4M3 = 2
DTYPE_NVFP4_E2M1 = 3
DTYPE_I32 = 4
DTYPE_U32 = 5

MODEL_KIND = {
    "llm": 0,
    "tts": 1,
    "stt": 2,
    "video_dit": 3,
    "video_vae": 4,
    "scorer": 5,
    "custom": 255,
}


def align_up(value: int, alignment: int = ALIGN) -> int:
    return (value + alignment - 1) & ~(alignment - 1)


def write_glit(
    out_path: Path | str,
    tensors: Iterable[tuple[str, int, tuple[int, ...], bytes, float] | tuple[str, int, tuple[int, ...], bytes]],
    model_kind: str = "custom",
    metadata: dict | None = None,
) -> None:
    """Write a 256B-aligned `.glit` v1 pack."""
    entries: list[tuple[str, int, tuple[int, ...], bytes, float]] = []
    for item in tensors:
        if len(item) == 4:
            name, dt, sh, raw = item
            entries.append((name, dt, sh, raw, 1.0))
        else:
            entries.append(item)

    meta_bytes = json.dumps(metadata, separators=(",", ":")).encode("utf-8") if metadata else b""

    header_size = 64
    desc_size = 160
    dir_bytes = len(entries) * desc_size
    meta_offset = header_size + dir_bytes if meta_bytes else 0
    data_offset = align_up(header_size + dir_bytes + len(meta_bytes), ALIGN)

    header = struct.pack(
        "<8sIIQQQQB15x",
        MAGIC,
        VERSION,
        0,
        len(entries),
        data_offset,
        meta_offset,
        len(meta_bytes),
        MODEL_KIND.get(model_kind, 255),
    )
    assert len(header) == header_size

    descs = bytearray()
    rel_off = 0
    for name, dtype_id, shape, raw, t_scale in entries:
        name_b = name.encode("utf-8")
        if not name_b or len(name_b) >= MAX_NAME_LEN:
            raise ValueError(f"invalid tensor name length: {name!r}")
        if len(shape) > 4:
            raise ValueError(f"tensor rank > 4 unsupported: {name!r} {shape}")
        padded_shape = list(shape) + [0] * (4 - len(shape))
        descs += struct.pack(
            f"<{MAX_NAME_LEN}sBB6x4QQQfI",
            name_b.ljust(MAX_NAME_LEN, b"\x00"),
            dtype_id,
            len(shape),
            padded_shape[0],
            padded_shape[1],
            padded_shape[2],
            padded_shape[3],
            rel_off,
            len(raw),
            float(t_scale),
            0,
        )
        rel_off = align_up(rel_off + len(raw), ALIGN)

    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("wb") as f:
        f.write(header)
        f.write(descs)
        if meta_bytes:
            f.write(meta_bytes)
        pad_hdr = data_offset - (header_size + dir_bytes + len(meta_bytes))
        if pad_hdr:
            f.write(b"\x00" * pad_hdr)
        for _, _, _, raw, _ in entries:
            f.write(raw)
            pad = align_up(len(raw), ALIGN) - len(raw)
            if pad:
                f.write(b"\x00" * pad)


def _build_fp8_e4m3_pos_lut():
    import numpy as np

    vals = np.zeros(127, dtype=np.float32)
    for code in range(1, 127):  # 0x01 .. 0x7E (max finite = 448.0; 0x7F is NaN)
        exp = code >> 3
        mant = code & 7
        if exp == 0:
            vals[code] = (mant / 8.0) * (2.0**-6)
        else:
            vals[code] = (1.0 + mant / 8.0) * (2.0 ** (exp - 7))
    mids = 0.5 * (vals[:-1] + vals[1:])
    return vals, mids


def quantize_nvfp4_b16(w_f32):
    """Vectorized block-16 NVFP4_E2M1 + FP8_E4M3 microscale quantization (bit-exact with SM121)."""
    import numpy as np

    assert w_f32.ndim == 2 and (w_f32.shape[1] % 16) == 0, f"bad NVFP4 shape {w_f32.shape}"
    M, K = w_f32.shape
    fp8_vals, fp8_mids = _build_fp8_e4m3_pos_lut()
    e2m1_mids = np.array([0.25, 0.75, 1.25, 1.75, 2.5, 3.5, 5.0], dtype=np.float32)

    amax = float(np.max(np.abs(w_f32)))
    # Anchor max block scale near 128.0 in FP8 E4M3 (max finite 448.0) so even 1000x smaller
    # blocks retain full 3-bit FP8 mantissa precision without subnormal loss.
    tensor_scale = (amax / (6.0 * 128.0)) if amax > 0.0 else 1.0
    w_norm = (w_f32 / tensor_scale).reshape(M, K // 16, 16)

    blk_max = np.max(np.abs(w_norm), axis=-1)  # [M, K//16]
    ideal_s = blk_max / 6.0
    s_codes = np.searchsorted(fp8_mids, ideal_s).astype(np.uint8)  # 0..126 (0x00..0x7E)
    s_dec = fp8_vals[s_codes]  # Exact value decoded by CUDA __nv_fp8_e4m3

    inv_s = np.where(s_dec > 0.0, 1.0 / np.where(s_dec > 0.0, s_dec, 1.0), 0.0)
    w_q = w_norm * inv_s[..., None]

    mag_idx = np.searchsorted(e2m1_mids, np.abs(w_q)).astype(np.uint8)  # 0..7
    nibbles = mag_idx | np.where(w_q < 0.0, np.uint8(8), np.uint8(0))  # [M, K//16, 16]
    nibbles_flat = nibbles.reshape(M, K)
    packed = (nibbles_flat[:, 0::2] | (nibbles_flat[:, 1::2] << 4)).astype(np.uint8)
    return packed.tobytes(), s_codes.tobytes(), float(tensor_scale)


def load_safetensors_raw(st_path: Path):
    """Zero-PyTorch safetensors reader returning (header_dict, data_start, mmapped_bytes)."""
    with st_path.open("rb") as f:
        hdr_len = struct.unpack("<Q", f.read(8))[0]
        hdr = json.loads(f.read(hdr_len).decode("utf-8"))
        data_start = 8 + hdr_len
    return hdr, data_start


def read_tensor_f32_and_bf16(st_file, meta: dict, data_start: int):
    """Read a tensor from an open safetensors file as (bf16_bytes, f32_ndarray)."""
    import numpy as np

    dtype = meta["dtype"]
    shape = tuple(meta["shape"])
    off0, off1 = meta["data_offsets"]
    st_file.seek(data_start + off0)
    raw = st_file.read(off1 - off0)

    if dtype == "BF16":
        u16 = np.frombuffer(raw, dtype=np.uint16).reshape(shape)
        f32 = (u16.astype(np.uint32) << 16).view(np.float32)
        return raw, f32
    if dtype == "F16":
        f32 = np.frombuffer(raw, dtype=np.float16).astype(np.float32).reshape(shape)
        u16 = (f32.view(np.uint32) >> 16).astype(np.uint16)
        return u16.tobytes(), f32
    if dtype == "F32":
        f32 = np.frombuffer(raw, dtype=np.float32).reshape(shape)
        u16 = (f32.view(np.uint32) >> 16).astype(np.uint16)
        return u16.tobytes(), f32
    raise ValueError(f"unsupported safetensors dtype: {dtype}")


def pack_hf_qwen(model_dir: Path, out_glit: Path, model_kind: str, is_embedding: bool) -> None:
    t0 = time.perf_counter()
    cfg = json.loads((model_dir / "config.json").read_text())

    # Collect all safetensors shards
    st_paths = sorted(model_dir.glob("*.safetensors"))
    if not st_paths:
        raise FileNotFoundError(f"no .safetensors found in {model_dir}")

    key_map: dict[str, tuple[Path, dict, int]] = {}
    for p in st_paths:
        hdr, data_start = load_safetensors_raw(p)
        for k, v in hdr.items():
            if k == "__metadata__":
                continue
            canon = k[6:] if k.startswith("model.") else k
            key_map[canon] = (p, v, data_start)

    num_layers = int(cfg["num_hidden_layers"])
    hidden = int(cfg["hidden_size"])
    num_heads = int(cfg["num_attention_heads"])
    head_dim = int(cfg.get("head_dim") or (hidden // num_heads))
    eos = cfg.get("eos_token_id", 151645)
    if isinstance(eos, list):
        eos = eos[0]

    metadata = {
        "model_type": cfg.get("model_type", "qwen2"),
        "hidden_size": hidden,
        "intermediate_size": int(cfg["intermediate_size"]),
        "num_hidden_layers": num_layers,
        "num_attention_heads": num_heads,
        "num_key_value_heads": int(cfg["num_key_value_heads"]),
        "head_dim": head_dim,
        "vocab_size": int(cfg["vocab_size"]),
        "rms_norm_eps": float(cfg.get("rms_norm_eps", 1e-6)),
        "rope_theta": float(cfg.get("rope_theta", 1000000.0)),
        "eos_token_id": int(eos),
        "is_embedding": bool(is_embedding),
    }

    open_files = {p: p.open("rb") for p in st_paths}
    packed_tensors: list[tuple[str, int, tuple[int, ...], bytes, float]] = []

    def add_bf16(src_key: str, dst_name: str, required: bool = True):
        if src_key not in key_map:
            if required:
                raise KeyError(f"missing required tensor {src_key}")
            return
        p, meta, ds = key_map[src_key]
        bf16_bytes, _ = read_tensor_f32_and_bf16(open_files[p], meta, ds)
        packed_tensors.append((dst_name, DTYPE_BF16, tuple(meta["shape"]), bf16_bytes, 1.0))

    def add_nvfp4(src_key: str, dst_prefix: str):
        p, meta, ds = key_map[src_key]
        _, f32 = read_tensor_f32_and_bf16(open_files[p], meta, ds)
        M, K = f32.shape
        w_bytes, s_bytes, t_scale = quantize_nvfp4_b16(f32)
        packed_tensors.append((f"{dst_prefix}.w", DTYPE_NVFP4_E2M1, (M, K // 2), w_bytes, t_scale))
        packed_tensors.append((f"{dst_prefix}.s", DTYPE_FP8_E4M3, (M, K // 16), s_bytes, 1.0))

    try:
        add_bf16("embed_tokens.weight", "embed_tokens.weight")
        add_bf16("norm.weight", "norm.weight")
        if not cfg.get("tie_word_embeddings", True) and "lm_head.weight" in key_map:
            add_bf16("lm_head.weight", "lm_head.weight", required=False)

        for i in range(num_layers):
            lp = f"layers.{i}"
            dp = f"L{i}"
            add_bf16(f"{lp}.input_layernorm.weight", f"{dp}.in_norm")
            add_bf16(f"{lp}.post_attention_layernorm.weight", f"{dp}.post_norm")

            add_nvfp4(f"{lp}.self_attn.q_proj.weight", f"{dp}.q")
            add_nvfp4(f"{lp}.self_attn.k_proj.weight", f"{dp}.k")
            add_nvfp4(f"{lp}.self_attn.v_proj.weight", f"{dp}.v")
            add_nvfp4(f"{lp}.self_attn.o_proj.weight", f"{dp}.o")

            add_bf16(f"{lp}.self_attn.q_proj.bias", f"{dp}.q.b", required=False)
            add_bf16(f"{lp}.self_attn.k_proj.bias", f"{dp}.k.b", required=False)
            add_bf16(f"{lp}.self_attn.v_proj.bias", f"{dp}.v.b", required=False)

            add_bf16(f"{lp}.self_attn.q_norm.weight", f"{dp}.q_norm", required=False)
            add_bf16(f"{lp}.self_attn.k_norm.weight", f"{dp}.k_norm", required=False)

            add_nvfp4(f"{lp}.mlp.gate_proj.weight", f"{dp}.gate")
            add_nvfp4(f"{lp}.mlp.up_proj.weight", f"{dp}.up")
            add_nvfp4(f"{lp}.mlp.down_proj.weight", f"{dp}.down")
    finally:
        for f in open_files.values():
            f.close()

    write_glit(out_glit, packed_tensors, model_kind=model_kind, metadata=metadata)
    elapsed = time.perf_counter() - t0
    size_mb = out_glit.stat().st_size / (1024 * 1024)
    print(
        f"Packed {model_dir.name} ({metadata['model_type']} {num_layers}L H={hidden}) -> "
        f"{out_glit} ({size_mb:.1f} MiB, {len(packed_tensors)} tensors) in {elapsed:.2f}s"
    )


def main():
    ap = argparse.ArgumentParser(description="Pack HF Qwen2/2.5/3 checkpoint to Glitter .glit NVFP4")
    ap.add_argument("model_dir", type=Path)
    ap.add_argument("out_glit", type=Path)
    ap.add_argument("--kind", default="llm", choices=list(MODEL_KIND.keys()))
    ap.add_argument("--embedding", action="store_true")
    args = ap.parse_args()
    pack_hf_qwen(args.model_dir, args.out_glit, args.kind, args.embedding)


if __name__ == "__main__":
    main()
