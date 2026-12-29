#!/usr/bin/env python3
"""Streaming `.glit` v1 packer for the SparkLive stack in Glitter (SM121).

Produces zero-copy 256B-aligned canonical `.glit` packs for:
  1. `drama3`    — Fish Audio Drama 3 (Qwen3.5-35B-A3B NVFP4 MoE backbone +
                   13-layer NVFP4 AudioDecoder tower + sliced 4,097-row semantic head).
                   Preserves GPTQ-calibrated NVFP4 experts verbatim, stacked
                   contiguously `[256, N, K/2]` per layer (zero pointer indirection!).
  2. `flashhead` — SoulX-FlashHead 1.3B (`Model_Lite` WanModelAudioProject),
                   with pre-fused `self_qkv` in lossless `bf16` or SM121 `nvfp4`.

Uses PyTorch CUDA if available for fast quantization, falling back cleanly to NumPy.
"""

from __future__ import annotations

import argparse
import json
import math
import struct
import time
from pathlib import Path

import numpy as np

try:
    import torch

    HAS_TORCH = True
except ImportError:
    HAS_TORCH = False

MAGIC = b"GLITTER\x00"
VERSION = 1
ALIGN = 256
MAX_NAME_LEN = 96

DTYPE_F32 = 0
DTYPE_BF16 = 1
DTYPE_FP8_E4M3 = 2
DTYPE_NVFP4_E2M1 = 3
DTYPE_I32 = 4

MODEL_KIND_TTS = 1
MODEL_KIND_VIDEO_DIT = 3


def align_up(v: int, a: int = ALIGN) -> int:
    return (v + a - 1) & ~(a - 1)


class StreamingGlitWriter:
    """Streams 256B-aligned tensors straight to disk without buffering multi-GB packs in RAM."""

    def __init__(self, out_path: Path, model_kind: int, metadata: dict, max_tensors: int = 4096):
        self.out_path = Path(out_path)
        self.out_path.parent.mkdir(parents=True, exist_ok=True)
        self.model_kind = model_kind
        self.meta_bytes = json.dumps(metadata, separators=(",", ":")).encode("utf-8")
        self.max_tensors = max_tensors
        self.header_size = 64
        self.desc_size = 160
        self.data_offset = align_up(
            self.header_size + max_tensors * self.desc_size + len(self.meta_bytes), ALIGN
        )
        self.descs: list[tuple[str, int, tuple[int, ...], int, int, float]] = []
        self.rel_off = 0
        self.f = self.out_path.open("wb")
        self.f.seek(self.data_offset)

    def add(
        self,
        name: str,
        dtype_id: int,
        shape: tuple[int, ...],
        raw: bytes | memoryview,
        tensor_scale: float = 1.0,
    ) -> None:
        nb = name.encode("utf-8")
        if not nb or len(nb) >= MAX_NAME_LEN:
            raise ValueError(f"bad tensor name length: {name!r}")
        if len(shape) > 4:
            raise ValueError(f"rank > 4 unsupported: {name!r} {shape}")
        if len(self.descs) >= self.max_tensors:
            raise RuntimeError(f"exceeded max_tensors={self.max_tensors}")
        buf = memoryview(raw).cast("B")
        nbytes = len(buf)
        self.descs.append((name, dtype_id, shape, self.rel_off, nbytes, float(tensor_scale)))
        self.f.write(buf)
        pad = align_up(nbytes, ALIGN) - nbytes
        if pad:
            self.f.write(b"\x00" * pad)
        self.rel_off = align_up(self.rel_off + nbytes, ALIGN)

    def finish(self) -> int:
        dir_bytes = len(self.descs) * self.desc_size
        meta_offset = self.header_size + dir_bytes if self.meta_bytes else 0
        header = struct.pack(
            "<8sIIQQQQB15x",
            MAGIC,
            VERSION,
            0,
            len(self.descs),
            self.data_offset,
            meta_offset,
            len(self.meta_bytes),
            self.model_kind,
        )
        desc_buf = bytearray()
        for name, dt, shape, off, sz, sc in self.descs:
            padded = list(shape) + [0] * (4 - len(shape))
            desc_buf += struct.pack(
                f"<{MAX_NAME_LEN}sBB6x4QQQfI",
                name.encode("utf-8").ljust(MAX_NAME_LEN, b"\x00"),
                dt,
                len(shape),
                padded[0],
                padded[1],
                padded[2],
                padded[3],
                off,
                sz,
                sc,
                0,
            )
        self.f.seek(0)
        self.f.write(header)
        self.f.write(desc_buf)
        if self.meta_bytes:
            self.f.write(self.meta_bytes)
        pad = self.data_offset - (self.header_size + dir_bytes + len(self.meta_bytes))
        if pad:
            self.f.write(b"\x00" * pad)
        self.f.close()
        return self.data_offset + self.rel_off


def _fp8_e4m3_lut() -> tuple[np.ndarray, np.ndarray]:
    vals = np.zeros(127, dtype=np.float32)
    for code in range(1, 127):
        exp = code >> 3
        mant = code & 7
        vals[code] = (mant / 8.0) * (2.0**-6) if exp == 0 else (1.0 + mant / 8.0) * (2.0 ** (exp - 7))
    mids = 0.5 * (vals[:-1] + vals[1:])
    return vals, mids


_FP8_VALS, _FP8_MIDS = _fp8_e4m3_lut()
_E2M1_MIDS = np.array([0.25, 0.75, 1.25, 1.75, 2.5, 3.5, 5.0], dtype=np.float32)

_TORCH_DEV = None
_T_FP8_VALS = None
_T_FP8_MIDS = None
_T_E2M1_MIDS = None


def _init_torch_quant(use_cuda: bool):
    global _TORCH_DEV, _T_FP8_VALS, _T_FP8_MIDS, _T_E2M1_MIDS
    if _TORCH_DEV is not None:
        return
    if HAS_TORCH and use_cuda and torch.cuda.is_available():
        _TORCH_DEV = torch.device("cuda")
    elif HAS_TORCH:
        _TORCH_DEV = torch.device("cpu")
    else:
        _TORCH_DEV = False
        return
    _T_FP8_VALS = torch.from_numpy(_FP8_VALS).to(_TORCH_DEV)
    _T_FP8_MIDS = torch.from_numpy(_FP8_MIDS).to(_TORCH_DEV)
    _T_E2M1_MIDS = torch.from_numpy(_E2M1_MIDS).to(_TORCH_DEV)


def quantize_nvfp4_b16(w_f32: np.ndarray, use_cuda: bool = True) -> tuple[bytes, bytes, float]:
    """Block-16 NVFP4_E2M1 + FP8_E4M3 microscale quantization (bit-exact with SM121)."""
    assert w_f32.ndim == 2 and (w_f32.shape[1] % 16) == 0, f"bad shape {w_f32.shape}"
    M, K = w_f32.shape
    _init_torch_quant(use_cuda)
    if _TORCH_DEV is not False:
        t = torch.from_numpy(np.ascontiguousarray(w_f32)).to(_TORCH_DEV, dtype=torch.float32)
        amax = float(t.abs().max().item())
        tensor_scale = (amax / (6.0 * 128.0)) if amax > 0.0 else 1.0
        w_norm = (t / tensor_scale).view(M, K // 16, 16)
        blk_max = w_norm.abs().amax(dim=-1)
        s_codes = torch.bucketize(blk_max / 6.0, _T_FP8_MIDS, right=False).clamp_(0, 126)
        s_dec = _T_FP8_VALS[s_codes]
        inv_s = torch.where(s_dec > 0.0, 1.0 / torch.where(s_dec > 0.0, s_dec, torch.ones_like(s_dec)), torch.zeros_like(s_dec))
        w_q = w_norm * inv_s.unsqueeze(-1)
        mag = torch.bucketize(w_q.abs(), _T_E2M1_MIDS, right=False).to(torch.uint8)
        sign = torch.where(w_q < 0.0, torch.tensor(8, dtype=torch.uint8, device=_TORCH_DEV), torch.tensor(0, dtype=torch.uint8, device=_TORCH_DEV))
        nib = (mag | sign).view(M, K)
        packed = (nib[:, 0::2] | (nib[:, 1::2] << 4)).contiguous().cpu().numpy()
        scales = s_codes.to(torch.uint8).contiguous().cpu().numpy()
        return packed.tobytes(), scales.tobytes(), float(tensor_scale)

    amax = float(np.max(np.abs(w_f32)))
    tensor_scale = (amax / (6.0 * 128.0)) if amax > 0.0 else 1.0
    w_norm = (w_f32 / tensor_scale).reshape(M, K // 16, 16)
    blk_max = np.max(np.abs(w_norm), axis=-1)
    s_codes = np.searchsorted(_FP8_MIDS, blk_max / 6.0).astype(np.uint8)
    s_dec = _FP8_VALS[s_codes]
    inv_s = np.where(s_dec > 0.0, 1.0 / np.where(s_dec > 0.0, s_dec, 1.0), 0.0)
    w_q = w_norm * inv_s[..., None]
    mag = np.searchsorted(_E2M1_MIDS, np.abs(w_q)).astype(np.uint8)
    nib = (mag | np.where(w_q < 0.0, np.uint8(8), np.uint8(0))).reshape(M, K)
    packed = (nib[:, 0::2] | (nib[:, 1::2] << 4)).astype(np.uint8)
    return packed.tobytes(), s_codes.tobytes(), float(tensor_scale)


def quantize_mxfp8_b32(w_f32: np.ndarray, use_cuda: bool = True) -> tuple[bytes, bytes]:
    """E4M3 with one power of two (E8M0) for each 32 values, as `mxfp8_act_quant.cuh` does it on the GPU."""
    if w_f32.ndim != 2 or w_f32.shape[1] % 32:
        raise ValueError(f"bad shape {w_f32.shape}")
    _init_torch_quant(use_cuda)
    if _TORCH_DEV is False:
        raise RuntimeError("MXFP8 packs need torch")
    t = torch.from_numpy(np.ascontiguousarray(w_f32)).to(_TORCH_DEV, dtype=torch.float32).view(w_f32.shape[0], -1, 32)
    mant, exp = torch.frexp(t.abs().amax(dim=-1) / 448.0)  # ratio = mant * 2^exp, mant in [0.5, 1)
    e = torch.where(mant == 0.5, exp - 1, exp)  # the power of two at or above the ratio
    e = torch.where(mant == 0.0, torch.zeros_like(e), e).clamp_(-127, 127)
    q = torch.ldexp(t, -e.unsqueeze(-1)).clamp_(-448.0, 448.0).to(torch.float8_e4m3fn).view(torch.uint8)
    return q.cpu().numpy().tobytes(), (e + 127).to(torch.uint8).cpu().numpy().tobytes()


def rotate_rows(w: np.ndarray, group: int) -> np.ndarray:
    """Turn each `group` columns by ConvRot's regular Hadamard matrix. Doing it twice gives `w` back."""
    h4 = h = np.array([[1, 1, 1, -1], [1, 1, -1, 1], [1, -1, 1, 1], [-1, 1, 1, 1]], dtype=np.float32)
    while h.shape[0] < group:
        h = np.kron(h, h4)
    if h.shape[0] != group:
        raise ValueError(f"cannot rotate groups of {group}")
    return (w.reshape(-1, group) @ (h / math.sqrt(group))).reshape(w.shape)


class SafetensorsFile:
    def __init__(self, path: Path):
        self.path = path
        self.f = path.open("rb")
        n = struct.unpack("<Q", self.f.read(8))[0]
        self.hdr = json.loads(self.f.read(n).decode("utf-8"))
        self.base = 8 + n

    def has(self, name: str) -> bool:
        return name in self.hdr

    def raw(self, name: str) -> tuple[str, tuple[int, ...], bytes]:
        m = self.hdr[name]
        off0, off1 = m["data_offsets"]
        self.f.seek(self.base + off0)
        return m["dtype"], tuple(m["shape"]), self.f.read(off1 - off0)

    def as_f32(self, name: str) -> tuple[tuple[int, ...], np.ndarray]:
        dt, sh, raw = self.raw(name)
        if dt == "BF16":
            u16 = np.frombuffer(raw, dtype=np.uint16).reshape(sh)
            return sh, (u16.astype(np.uint32) << 16).view(np.float32)
        if dt == "F32":
            return sh, np.frombuffer(raw, dtype=np.float32).reshape(sh).copy()
        if dt == "F16":
            return sh, np.frombuffer(raw, dtype=np.float16).astype(np.float32).reshape(sh)
        if dt == "I8" and f"{name}_scale" in self.hdr:
            how = json.loads(self.raw(f"{name.removesuffix('.weight')}.comfy_quant")[2])
            if how.get("format") != "int8_tensorwise":
                raise ValueError(f"unsupported int8 format {how.get('format')} for {name}")
            w = np.frombuffer(raw, dtype=np.int8).reshape(sh) * self.as_f32(f"{name}_scale")[1]
            return sh, rotate_rows(w, how.get("convrot_groupsize", 256)) if how.get("convrot") else w
        raise ValueError(f"unsupported dtype {dt} for {name}")

    def as_bf16_bytes(self, name: str) -> tuple[tuple[int, ...], bytes]:
        dt, sh, raw = self.raw(name)
        if dt == "BF16":
            return sh, raw
        _, f32 = self.as_f32(name)
        return sh, (f32.view(np.uint32) >> 16).astype(np.uint16).tobytes()

    def close(self):
        self.f.close()


class IndexedSafetensors:
    """Transparent reader over HF `model.safetensors.index.json` multi-shard checkpoints."""

    def __init__(self, model_dir: Path):
        self.model_dir = model_dir
        idx = json.loads((model_dir / "model.safetensors.index.json").read_text())
        self.wmap: dict[str, str] = idx["weight_map"]
        self.shards: dict[str, SafetensorsFile] = {}

    def _shard(self, name: str) -> SafetensorsFile:
        fname = self.wmap[name]
        sf = self.shards.get(fname)
        if sf is None:
            sf = SafetensorsFile(self.model_dir / fname)
            self.shards[fname] = sf
        return sf

    def has(self, name: str) -> bool:
        return name in self.wmap

    def raw(self, name: str) -> tuple[str, tuple[int, ...], bytes]:
        return self._shard(name).raw(name)

    def as_f32(self, name: str) -> tuple[tuple[int, ...], np.ndarray]:
        return self._shard(name).as_f32(name)

    def as_bf16_bytes(self, name: str) -> tuple[tuple[int, ...], bytes]:
        return self._shard(name).as_bf16_bytes(name)

    def close(self):
        for sf in self.shards.values():
            sf.close()
        self.shards.clear()


def f32_to_bf16_bytes(arr: np.ndarray) -> bytes:
    f32 = np.ascontiguousarray(arr, dtype=np.float32)
    return (f32.view(np.uint32) >> 16).astype(np.uint16).tobytes()


def interleave_q_gate_bf16(raw: bytes, n_head: int, head_dim: int, in_dim: int) -> bytes:
    """Interleave `[Q | Gate | K | V]` -> per-head `[Q_h, Gate_h]` + `[K | V]`."""
    row_bytes = in_dim * 2
    q_rows = n_head * head_dim
    qg_bytes = 2 * q_rows * row_bytes
    q_blk = raw[: q_rows * row_bytes]
    g_blk = raw[q_rows * row_bytes : qg_bytes]
    kv_blk = raw[qg_bytes:]
    head_bytes = head_dim * row_bytes
    out = bytearray(len(raw))
    pos = 0
    for h in range(n_head):
        off = h * head_bytes
        out[pos : pos + head_bytes] = q_blk[off : off + head_bytes]
        pos += head_bytes
        out[pos : pos + head_bytes] = g_blk[off : off + head_bytes]
        pos += head_bytes
    out[pos:] = kv_blk
    return bytes(out)


def pack_drama3(model_dir: Path, out_path: Path, use_cuda: bool, precision: str = "tensorfold") -> None:
    t0 = time.perf_counter()
    cfg = json.loads((model_dir / "config.json").read_text())
    tc = cfg["text_config"]
    ac = cfg["audio_decoder_config"]

    keep_dense_bf16 = precision == "tensorfold"
    keep_tower_bf16 = precision in ("tensorfold", "hybrid")
    keep_heads_bf16 = precision in ("tensorfold", "hybrid")

    num_layers = int(tc["num_hidden_layers"])
    hidden = int(tc["hidden_size"])
    num_experts = int(tc["num_experts"])
    moe_inter = int(tc["moe_intermediate_size"])
    sem_start = int(cfg["semantic_start_token_id"])
    sem_end = int(cfg["semantic_end_token_id"])
    eos_id = int(cfg["eos_token_id"])
    n_shared = int(ac["shared_enrichment_layers"])
    n_res = int(ac["num_codebooks"]) - 1

    meta = {
        "arch": "drama3",
        "precision": precision,
        "hidden_size": hidden,
        "num_layers": num_layers,
        "full_attn_interval": int(tc.get("full_attention_interval", 4)),
        "num_q_heads": int(tc["num_attention_heads"]),
        "num_kv_heads": int(tc["num_key_value_heads"]),
        "head_dim": int(tc["head_dim"]),
        "rotary_dim": int(round(int(tc["head_dim"]) * float(tc.get("partial_rotary_factor", 0.25)))),
        "rope_theta": float(tc.get("rope_theta", 10000000.0)),
        "rms_eps": float(tc.get("rms_norm_eps", 1e-6)),
        "linear_num_k_heads": int(tc["linear_num_key_heads"]),
        "linear_num_v_heads": int(tc["linear_num_value_heads"]),
        "linear_k_dim": int(tc["linear_key_head_dim"]),
        "linear_v_dim": int(tc["linear_value_head_dim"]),
        "linear_conv_kernel": int(tc["linear_conv_kernel_dim"]),
        "num_experts": num_experts,
        "top_k": int(tc["num_experts_per_tok"]),
        "moe_inter": moe_inter,
        "shared_inter": int(tc["shared_expert_intermediate_size"]),
        "vocab_size": int(tc["vocab_size"]),
        "eos_token_id": eos_id,
        "semantic_start_token_id": sem_start,
        "semantic_end_token_id": sem_end,
        "tower_shared_layers": n_shared,
        "tower_residual_layers": n_res,
        "tower_num_codebooks": int(ac["num_codebooks"]),
        "tower_vocab_size": int(ac["vocab_size"]),
        "tower_inter": int(ac["intermediate_size"]),
        "tower_n_head": int(ac["n_head"]),
        "tower_n_kv_head": int(ac["n_local_heads"]),
        "tower_head_dim": int(ac["head_dim"]),
        "tower_rotary_dim": int(round(int(ac["head_dim"]) * float(ac["rotary_percent"]))),
        "tower_rope_base": float(ac["rope_base"]),
        "tower_vq_backbone_codebooks": int(ac["vq_backbone_codebooks"]),
    }

    writer = StreamingGlitWriter(out_path, MODEL_KIND_TTS, meta, max_tensors=4096)
    use_index = (model_dir / "model.safetensors.index.json").is_file()
    aux = IndexedSafetensors(model_dir) if use_index else SafetensorsFile(model_dir / "model-aux.safetensors")

    def emit_bf16(src: str, dst: str, reshape: tuple[int, ...] | None = None):
        sh, raw = aux.as_bf16_bytes(src)
        writer.add(dst, DTYPE_BF16, reshape or sh, raw)

    def emit_f32(src: str, dst: str):
        sh, arr = aux.as_f32(src)
        writer.add(dst, DTYPE_F32, sh, np.ascontiguousarray(arr, dtype=np.float32).tobytes())

    def emit_nvfp4(src: str, dst_prefix: str):
        sh, arr = aux.as_f32(src)
        M, K = sh
        packed, scales, sc = quantize_nvfp4_b16(arr, use_cuda)
        writer.add(f"{dst_prefix}.w", DTYPE_NVFP4_E2M1, (M, K // 2), packed, sc)
        writer.add(f"{dst_prefix}.s", DTYPE_FP8_E4M3, (M, K // 16), scales, 1.0)

    def emit_lin(src: str, dst_prefix: str, as_bf16: bool):
        if as_bf16:
            emit_bf16(src, f"{dst_prefix}.w")
        else:
            emit_nvfp4(src, dst_prefix)

    print(
        f"[pack-drama3] packing embeddings & sliced semantic lm_head "
        f"(precision={precision}: dense={'bf16' if keep_dense_bf16 else 'nvfp4'}, "
        f"tower={'bf16' if keep_tower_bf16 else 'nvfp4'}, heads={'bf16' if keep_heads_bf16 else 'nvfp4'})..."
    )
    emit_bf16("model.language_model.embed_tokens.weight", "embed_tokens")
    emit_bf16("model.language_model.norm.weight", "norm")
    emit_bf16("audio_decoder.codebook_embeddings.weight", "cb_embed")

    # Sliced semantic lm_head: row 0 = eos_token_id, rows 1..4096 = semantic_start..=semantic_end
    n_sem = sem_end - sem_start + 1
    active_rows = 1 + n_sem
    padded_rows = ((active_rows + 15) // 16) * 16
    if keep_heads_bf16:
        lm_sh, lm_raw = aux.as_bf16_bytes("lm_head.weight")
        lm_u16 = np.frombuffer(lm_raw, dtype=np.uint16).reshape(lm_sh)
        sliced_u16 = np.zeros((padded_rows, hidden), dtype=np.uint16)
        sliced_u16[0] = lm_u16[eos_id]
        sliced_u16[1 : 1 + n_sem] = lm_u16[sem_start : sem_end + 1]
        writer.add("sem_head.w", DTYPE_BF16, (padded_rows, hidden), sliced_u16.tobytes())
        del sliced_u16, lm_u16, lm_raw
    else:
        _, lm_f32 = aux.as_f32("lm_head.weight")
        sliced = np.zeros((padded_rows, hidden), dtype=np.float32)
        sliced[0] = lm_f32[eos_id]
        sliced[1 : 1 + n_sem] = lm_f32[sem_start : sem_end + 1]
        del lm_f32
        p_w, p_s, p_sc = quantize_nvfp4_b16(sliced, use_cuda)
        writer.add("sem_head.w", DTYPE_NVFP4_E2M1, (padded_rows, hidden // 2), p_w, p_sc)
        writer.add("sem_head.s", DTYPE_FP8_E4M3, (padded_rows, hidden // 16), p_s, 1.0)
        del sliced

    # 40 backbone layers
    interval = meta["full_attn_interval"]
    total_kept_experts = 0
    for i in range(num_layers):
        t_l = time.perf_counter()
        lp = f"model.language_model.layers.{i}"
        emit_bf16(f"{lp}.input_layernorm.weight", f"l{i}.in_ln")
        emit_bf16(f"{lp}.post_attention_layernorm.weight", f"l{i}.post_ln")
        emit_bf16(f"{lp}.mlp.gate.weight", f"l{i}.router")
        emit_bf16(f"{lp}.mlp.shared_expert_gate.weight", f"l{i}.sh_gate", (hidden,))
        emit_lin(f"{lp}.mlp.shared_expert.gate_proj.weight", f"l{i}.sh.gate", keep_dense_bf16)
        emit_lin(f"{lp}.mlp.shared_expert.up_proj.weight", f"l{i}.sh.up", keep_dense_bf16)
        emit_lin(f"{lp}.mlp.shared_expert.down_proj.weight", f"l{i}.sh.down", keep_dense_bf16)

        is_full = ((i + 1) % interval) == 0
        if not is_full:
            emit_lin(f"{lp}.linear_attn.in_proj_qkv.weight", f"l{i}.gdn.qkv", keep_dense_bf16)
            emit_lin(f"{lp}.linear_attn.in_proj_z.weight", f"l{i}.gdn.z", keep_dense_bf16)
            emit_bf16(f"{lp}.linear_attn.in_proj_a.weight", f"l{i}.gdn.a")
            emit_bf16(f"{lp}.linear_attn.in_proj_b.weight", f"l{i}.gdn.b")
            emit_bf16(f"{lp}.linear_attn.conv1d.weight", f"l{i}.gdn.conv", (8192, 4))
            emit_f32(f"{lp}.linear_attn.A_log", f"l{i}.gdn.a_log")
            emit_f32(f"{lp}.linear_attn.dt_bias", f"l{i}.gdn.dt_bias")
            emit_bf16(f"{lp}.linear_attn.norm.weight", f"l{i}.gdn.norm")
            emit_lin(f"{lp}.linear_attn.out_proj.weight", f"l{i}.gdn.out", keep_dense_bf16)
        else:
            emit_lin(f"{lp}.self_attn.q_proj.weight", f"l{i}.attn.q", keep_dense_bf16)
            emit_lin(f"{lp}.self_attn.k_proj.weight", f"l{i}.attn.k", keep_dense_bf16)
            emit_lin(f"{lp}.self_attn.v_proj.weight", f"l{i}.attn.v", keep_dense_bf16)
            emit_lin(f"{lp}.self_attn.o_proj.weight", f"l{i}.attn.o", keep_dense_bf16)
            emit_bf16(f"{lp}.self_attn.q_norm.weight", f"l{i}.attn.qn")
            emit_bf16(f"{lp}.self_attn.k_norm.weight", f"l{i}.attn.kn")

        # Pack surviving GPTQ NVFP4 experts compactly into [K_kept, N, K/2] slabs + int32[256] remap!
        # Saves ~5.08 GB of zero-padded pruned experts on drama-3-NVFP4-Pruned (7,369 / 10,240 kept).
        lf = aux if use_index else SafetensorsFile(model_dir / f"model-layer{i:02d}.safetensors")
        kept_ids = [e for e in range(num_experts) if lf.has(f"{lp}.mlp.experts.{e}.gate_proj.weight")]
        k_kept = len(kept_ids)
        total_kept_experts += k_kept
        remap = np.full((num_experts,), -1, dtype=np.int32)
        for slot_idx, e in enumerate(kept_ids):
            remap[e] = slot_idx
        if k_kept < num_experts:
            writer.add(f"l{i}.moe.remap", DTYPE_I32, (num_experts,), remap.tobytes(), 1.0)

        for proj, N, K in [("gate", moe_inter, hidden), ("up", moe_inter, hidden), ("down", hidden, moe_inter)]:
            w_slab = bytearray(k_kept * N * (K // 2))
            s_slab = bytearray(k_kept * N * (K // 16))
            s2_arr = np.empty(k_kept, dtype=np.float32)
            w_stride = N * (K // 2)
            s_stride = N * (K // 16)
            for slot_idx, e in enumerate(kept_ids):
                ep = f"{lp}.mlp.experts.{e}.{proj}_proj"
                _, _, wb = lf.raw(f"{ep}.weight")
                _, _, sb = lf.raw(f"{ep}.weight_scale")
                _, _, s2b = lf.raw(f"{ep}.weight_scale_2")
                w_slab[slot_idx * w_stride : (slot_idx + 1) * w_stride] = wb
                s_slab[slot_idx * s_stride : (slot_idx + 1) * s_stride] = sb
                s2_arr[slot_idx] = struct.unpack("<f", s2b)[0]
            writer.add(f"l{i}.moe.{proj}.w", DTYPE_NVFP4_E2M1, (k_kept, N, K // 2), w_slab, 1.0)
            writer.add(f"l{i}.moe.{proj}.s", DTYPE_FP8_E4M3, (k_kept, N, K // 16), s_slab, 1.0)
            writer.add(f"l{i}.moe.{proj}.s2", DTYPE_F32, (k_kept,), s2_arr.tobytes(), 1.0)
        if not use_index:
            lf.close()
        if (i + 1) % 8 == 0 or i == 0:
            print(f"  layer {i+1:2d}/{num_layers} packed (kept={k_kept}/{num_experts}, {time.perf_counter()-t_l:.2f}s)")

    # 13 AudioDecoder tower layers (4 shared + 9 residual) + 9 codebook heads
    print(f"[pack-drama3] packing 13-layer {'BF16' if keep_tower_bf16 else 'NVFP4'} AudioDecoder tower...")
    tn_head = meta["tower_n_head"]
    thd = meta["tower_head_dim"]

    def emit_tower_layer(src_p: str, dst_p: str, emb_key: str):
        emit_bf16(f"{src_p}.{emb_key}.weight", f"{dst_p}.tok_emb")
        emit_bf16(f"{src_p}.enorm.weight", f"{dst_p}.enorm")
        emit_bf16(f"{src_p}.hnorm.weight", f"{dst_p}.hnorm")
        emit_lin(f"{src_p}.eh_proj.weight", f"{dst_p}.eh", keep_tower_bf16)
        emit_bf16(f"{src_p}.transformer_layer.attention_norm.weight", f"{dst_p}.in_ln")
        # Interleave [Q | Gate | K | V] -> per-head [Q_h, Gate_h] + [K | V]!
        qkv_sh, qkv_raw = aux.as_bf16_bytes(f"{src_p}.transformer_layer.attention.wqkv.weight")
        qkv_inter = interleave_q_gate_bf16(qkv_raw, tn_head, thd, hidden)
        if keep_tower_bf16:
            writer.add(f"{dst_p}.qkv.w", DTYPE_BF16, qkv_sh, qkv_inter)
        else:
            qkv_u16 = np.frombuffer(qkv_inter, dtype=np.uint16).reshape(qkv_sh)
            qkv_f32 = (qkv_u16.astype(np.uint32) << 16).view(np.float32)
            pw, ps, psc = quantize_nvfp4_b16(qkv_f32, use_cuda)
            writer.add(f"{dst_p}.qkv.w", DTYPE_NVFP4_E2M1, (qkv_sh[0], qkv_sh[1] // 2), pw, psc)
            writer.add(f"{dst_p}.qkv.s", DTYPE_FP8_E4M3, (qkv_sh[0], qkv_sh[1] // 16), ps, 1.0)
        emit_bf16(f"{src_p}.transformer_layer.attention.q_norm.weight", f"{dst_p}.qn")
        emit_bf16(f"{src_p}.transformer_layer.attention.k_norm.weight", f"{dst_p}.kn")
        emit_lin(f"{src_p}.transformer_layer.attention.wo.weight", f"{dst_p}.o", keep_tower_bf16)
        emit_bf16(f"{src_p}.transformer_layer.ffn_norm.weight", f"{dst_p}.post_ln")
        emit_lin(f"{src_p}.transformer_layer.feed_forward.w1.weight", f"{dst_p}.w1", keep_tower_bf16)
        emit_lin(f"{src_p}.transformer_layer.feed_forward.w3.weight", f"{dst_p}.w3", keep_tower_bf16)
        emit_lin(f"{src_p}.transformer_layer.feed_forward.w2.weight", f"{dst_p}.w2", keep_tower_bf16)
        emit_bf16(f"{src_p}.final_layernorm.weight", f"{dst_p}.fin_ln")

    for i in range(n_shared):
        emit_tower_layer(f"audio_decoder_mtp_shared.layers.{i}", f"ts{i}", "semantic_embedding")
    for i in range(n_res):
        emit_tower_layer(f"audio_decoder_mtp.layers.{i}", f"tr{i}", "codebook_embedding")
        emit_lin(f"audio_decoder_mtp.heads.{i}.weight", f"tr{i}.head", keep_heads_bf16)

    aux.close()
    total = writer.finish()
    dt = time.perf_counter() - t0
    print(
        f"[pack-drama3] wrote {out_path} ({precision}, {total / (1024**3):.2f} GiB, "
        f"{len(writer.descs)} tensors, experts={total_kept_experts}/{num_layers * num_experts}) in {dt:.1f}s"
    )


def pack_flashhead(model_dir: Path, out_path: Path, precision: str, use_cuda: bool) -> None:
    t0 = time.perf_counter()
    cfg = json.loads((model_dir / "config.json").read_text())
    num_layers = int(cfg["num_layers"])
    meta = {
        "arch": "flashhead_lite",
        "precision": precision,
        "dim": int(cfg["dim"]),
        "ffn_dim": int(cfg["ffn_dim"]),
        "freq_dim": int(cfg["freq_dim"]),
        "in_dim": int(cfg["in_dim"]),
        "out_dim": int(cfg["out_dim"]),
        "num_heads": int(cfg["num_heads"]),
        "num_layers": num_layers,
        "eps": float(cfg["eps"]),
    }

    writer = StreamingGlitWriter(out_path, MODEL_KIND_VIDEO_DIT, meta, max_tensors=2048)
    st = SafetensorsFile(model_dir / "diffusion_pytorch_model.safetensors")

    def emit_bf16(src: str, dst: str, flatten_2d: bool = False):
        sh, f32 = st.as_f32(src)
        if flatten_2d and len(sh) > 2:
            sh = (sh[0], int(np.prod(sh[1:])))
        writer.add(dst, DTYPE_BF16, sh, f32_to_bf16_bytes(f32))

    def emit_bf16_lin(src_p: str, dst_p: str):
        emit_bf16(f"{src_p}.weight", f"{dst_p}.w", flatten_2d=True)
        emit_bf16(f"{src_p}.bias", f"{dst_p}.b")

    def emit_dit_lin_arr(w_f32: np.ndarray, b_f32: np.ndarray, dst_p: str):
        M, K = w_f32.shape
        if precision == "nvfp4":
            pw, ps, psc = quantize_nvfp4_b16(w_f32, use_cuda)
            writer.add(f"{dst_p}.w", DTYPE_NVFP4_E2M1, (M, K // 2), pw, psc)
            writer.add(f"{dst_p}.s", DTYPE_FP8_E4M3, (M, K // 16), ps, 1.0)
        else:
            writer.add(f"{dst_p}.w", DTYPE_BF16, (M, K), f32_to_bf16_bytes(w_f32))
        writer.add(f"{dst_p}.b", DTYPE_BF16, (M,), f32_to_bf16_bytes(b_f32))

    def emit_dit_lin(src_p: str, dst_p: str):
        _, w = st.as_f32(f"{src_p}.weight")
        _, b = st.as_f32(f"{src_p}.bias")
        emit_dit_lin_arr(w, b, dst_p)

    # Front/back/audio_proj (always BF16)
    emit_bf16_lin("patch_embedding", "patch")
    emit_bf16_lin("time_embedding.0", "t0")
    emit_bf16_lin("time_embedding.2", "t2")
    emit_bf16_lin("time_projection.1", "tp")
    emit_bf16_lin("audio_proj.proj1", "ap1")
    emit_bf16_lin("audio_proj.proj1_vf", "ap1vf")
    emit_bf16_lin("audio_proj.proj2", "ap2")
    emit_bf16_lin("audio_proj.proj3", "ap3")
    emit_bf16("audio_proj.norm.weight", "ap_norm.w")
    emit_bf16("audio_proj.norm.bias", "ap_norm.b")
    emit_bf16("head.modulation", "head.mod")
    emit_bf16_lin("head.head", "head")

    for i in range(num_layers):
        p = f"blocks.{i}"
        bp = f"b{i}"
        emit_bf16(f"{p}.modulation", f"{bp}.mod")
        # Pre-fuse self_attn.{q,k,v} into [4608, 1536]
        _, wq = st.as_f32(f"{p}.self_attn.q.weight")
        _, wk = st.as_f32(f"{p}.self_attn.k.weight")
        _, wv = st.as_f32(f"{p}.self_attn.v.weight")
        _, bq = st.as_f32(f"{p}.self_attn.q.bias")
        _, bk = st.as_f32(f"{p}.self_attn.k.bias")
        _, bv = st.as_f32(f"{p}.self_attn.v.bias")
        emit_dit_lin_arr(np.concatenate([wq, wk, wv], axis=0), np.concatenate([bq, bk, bv], axis=0), f"{bp}.sqkv")
        emit_dit_lin(f"{p}.self_attn.o", f"{bp}.so")
        emit_bf16(f"{p}.self_attn.norm_q.weight", f"{bp}.sqn")
        emit_bf16(f"{p}.self_attn.norm_k.weight", f"{bp}.skn")
        emit_bf16(f"{p}.norm3.weight", f"{bp}.n3w")
        emit_bf16(f"{p}.norm3.bias", f"{bp}.n3b")
        emit_dit_lin(f"{p}.cross_attn.q", f"{bp}.cq")
        emit_dit_lin(f"{p}.cross_attn.k", f"{bp}.ck")
        emit_dit_lin(f"{p}.cross_attn.v", f"{bp}.cv")
        emit_dit_lin(f"{p}.cross_attn.o", f"{bp}.co")
        emit_bf16(f"{p}.cross_attn.norm_q.weight", f"{bp}.cqn")
        emit_bf16(f"{p}.cross_attn.norm_k.weight", f"{bp}.ckn")
        emit_dit_lin(f"{p}.ffn.0", f"{bp}.f0")
        emit_dit_lin(f"{p}.ffn.2", f"{bp}.f2")

    st.close()
    total = writer.finish()
    dt = time.perf_counter() - t0
    print(
        f"[pack-flashhead] wrote {out_path} ({precision}, {total / (1024**3):.2f} GiB, "
        f"{len(writer.descs)} tensors) in {dt:.1f}s"
    )


def main() -> None:
    ap = argparse.ArgumentParser(description="Pack SparkLive models into Glitter .glit packs")
    sub = ap.add_subparsers(dest="cmd", required=True)

    d3 = sub.add_parser("drama3")
    d3.add_argument("--model-dir", required=True, type=Path)
    d3.add_argument("--out", required=True, type=Path)
    # Single-box GB10 default: hybrid (NVFP4 dense + lossless BF16 tower/heads, 18.6 ms/f) leaves
    # ~180 ms/chunk for concurrent FlashHead video + SparkQwen LLM while keeping full prosody/whispers.
    d3.add_argument("--precision", choices=["tensorfold", "hybrid", "nvfp4"], default="hybrid")
    d3.add_argument("--no-cuda", action="store_true")

    fh = sub.add_parser("flashhead")
    fh.add_argument("--model-dir", required=True, type=Path)
    fh.add_argument("--out", required=True, type=Path)
    fh.add_argument("--precision", choices=["bf16", "nvfp4"], default="bf16")
    fh.add_argument("--no-cuda", action="store_true")

    args = ap.parse_args()
    if args.cmd == "drama3":
        pack_drama3(args.model_dir, args.out, not args.no_cuda, args.precision)
    else:
        pack_flashhead(args.model_dir, args.out, args.precision, not args.no_cuda)


if __name__ == "__main__":
    main()
