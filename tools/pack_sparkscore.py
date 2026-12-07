#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Streaming `.glit` v2 packer for SparkScore (`d3-ultra-NVFP4` 27B) in Glitter (SM121).

Produces a zero-copy 256B-aligned SparkScore `.glit` pack:
  - Default `--layout cublaslt`: fuses `mlp.gate_proj` + `mlp.up_proj` into row-major
    `[2*I, K/2]` + 128x4 swizzled UE4M3 scales for Blackwell cuBLASLt NVFP4 (`VEC16_UE4M3`),
    plus row-major `mlp.down_proj` `[H, I/2]` + swizzled scales.
  - Optional `--layout custom`: transposed `[K/2, N]` + `[K/16, N]` for custom W4A4 / W4A8.
  - Optional `--attn-fp4` / `--gdn-qkvz-fp4`: block-16 NVFP4 quantization of FP8 projections
    into cuBLASLt 128x4 swizzled layout (halves weight bandwidth and doubles Tensor Core peak).
  - Default `--include-vision`: packs `model.visual.*` BF16 Qwen3.5/3.8 ViT weights (~830 MB).
  - Embeds exact FP32 `readout.safetensors` (`weight [255, 5120]`, 5.22 MB).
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
    DTYPE_BF16,
    DTYPE_F32,
    DTYPE_FP8_E4M3,
    DTYPE_NVFP4_E2M1,
    StreamingGlitWriter,
)

MODEL_KIND_SCORER = 5


def _build_fp8_e4m3_lut() -> np.ndarray:
    lut = np.zeros(256, dtype=np.float32)
    for b in range(256):
        sign = -1.0 if (b & 0x80) else 1.0
        exp = (b >> 3) & 0xF
        mant = b & 0x7
        if exp == 0:
            lut[b] = sign * (mant / 8.0) * (2.0 ** -6)
        elif exp == 15 and mant == 7:
            lut[b] = 0.0
        else:
            lut[b] = sign * (1.0 + mant / 8.0) * (2.0 ** (exp - 7))
    return lut


FP8_E4M3_LUT = _build_fp8_e4m3_lut()
FP8_POS_LUT = FP8_E4M3_LUT[:127].copy()  # 0x00..0x7E: 0.0 .. 448.0 strictly ascending


def swizzle_sf_128x4(scales_u8: np.ndarray) -> np.ndarray:
    """Swizzle [R, K_blks] UE4M3 scales into cuBLASLt 128x4 tiled layout."""
    R, K_blks = scales_u8.shape
    r_pad = (R + 127) & ~127
    k_pad = (K_blks + 3) & ~3
    padded = np.zeros((r_pad, k_pad), dtype=np.uint8)
    padded[:R, :K_blks] = scales_u8
    return (
        padded.reshape(r_pad // 128, 4, 32, k_pad // 4, 4)
        .transpose(0, 3, 2, 1, 4)
        .reshape(-1)
        .copy()
    )


def quantize_f32_to_nvfp4_lt(w_f32: np.ndarray) -> tuple[np.ndarray, np.ndarray, float]:
    """Quantize row-major [N, K] float32 weight to cuBLASLt NVFP4 [N, K/2] + 128x4 swizzled scales."""
    N, K = w_f32.shape
    assert K % 16 == 0
    g_amax = float(np.max(np.abs(w_f32)))
    s2 = (g_amax / (448.0 * 6.0)) if g_amax > 0.0 else 1.0

    wb = w_f32.reshape(N, K // 16, 16)
    b_amax = np.max(np.abs(wb), axis=-1)  # [N, K//16]
    raw_sf = np.clip(b_amax / (6.0 * s2), 0.0, 448.0)

    # Round-to-nearest positive OCP E4M3 via binary search on 127-entry monotonic LUT
    idx = np.searchsorted(FP8_POS_LUT, raw_sf, side="left")
    idx = np.clip(idx, 0, 126)
    prev = np.maximum(idx - 1, 0)
    d_hi = np.abs(FP8_POS_LUT[idx] - raw_sf)
    d_lo = np.abs(FP8_POS_LUT[prev] - raw_sf)
    s_u8 = np.where(d_lo <= d_hi, prev, idx).astype(np.uint8)

    dec_sf = (FP8_POS_LUT[s_u8] * np.float32(s2))[..., None]
    inv_sf = np.where(dec_sf > 0.0, 1.0 / dec_sf, 0.0).astype(np.float32)
    ws = wb * inv_sf

    # Exact E2M1 round-to-nearest-even magnitudes: {0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0}
    sign_bit = (ws < 0.0).astype(np.uint8) << 3
    a = np.abs(ws)
    # Midpoints with ties-to-even (even indices: 0, 2, 4, 6 -> 0.0, 1.0, 2.0, 4.0)
    mag = np.zeros(a.shape, dtype=np.uint8)
    mag = np.where(a > 0.25, 1, mag)
    mag = np.where(a >= 0.75, 2, mag)
    mag = np.where(a > 1.25, 3, mag)
    mag = np.where(a >= 1.75, 4, mag)
    mag = np.where(a > 2.50, 5, mag)
    mag = np.where(a >= 3.50, 6, mag)
    mag = np.where(a > 5.00, 7, mag)
    nib = (sign_bit | mag).reshape(N, K // 2, 2)
    packed = (nib[:, :, 0] | (nib[:, :, 1] << 4)).astype(np.uint8)
    swz = swizzle_sf_128x4(s_u8)
    return np.ascontiguousarray(packed), swz, float(s2)


class SafetensorsDir:
    """Zero-dependency mmap reader across sharded `.safetensors` files."""

    def __init__(self, model_dir: Path):
        self.files: list[tuple[object, mmap.mmap, int]] = []
        self.index: dict[str, tuple[int, dict]] = {}
        for sf in sorted(model_dir.glob("model*.safetensors")):
            f = sf.open("rb")
            mm = mmap.mmap(f.fileno(), 0, access=mmap.ACCESS_READ)
            hdr_len = struct.unpack("<Q", mm[:8])[0]
            hdr = json.loads(mm[8 : 8 + hdr_len])
            base = 8 + hdr_len
            fid = len(self.files)
            self.files.append((f, mm, base))
            for k, v in hdr.items():
                if k != "__metadata__":
                    self.index[k] = (fid, v)

    def has(self, name: str) -> bool:
        return name in self.index

    def raw_bytes(self, name: str) -> tuple[bytes, list[int], str]:
        fid, meta = self.index[name]
        _, mm, base = self.files[fid]
        lo, hi = meta["data_offsets"]
        return bytes(mm[base + lo : base + hi]), meta["shape"], meta["dtype"]

    def as_u8(self, name: str) -> np.ndarray:
        fid, meta = self.index[name]
        _, mm, base = self.files[fid]
        lo, hi = meta["data_offsets"]
        return np.frombuffer(mm, dtype=np.uint8, count=hi - lo, offset=base + lo).reshape(meta["shape"]).copy()

    def as_u16(self, name: str) -> np.ndarray:
        fid, meta = self.index[name]
        _, mm, base = self.files[fid]
        lo, hi = meta["data_offsets"]
        return np.frombuffer(mm, dtype=np.uint16, count=(hi - lo) // 2, offset=base + lo).reshape(meta["shape"]).copy()

    def as_f32(self, name: str) -> np.ndarray:
        fid, meta = self.index[name]
        _, mm, base = self.files[fid]
        lo, hi = meta["data_offsets"]
        dtype = meta["dtype"]
        shape = meta["shape"]
        if dtype == "F32":
            return np.frombuffer(mm, dtype=np.float32, count=(hi - lo) // 4, offset=base + lo).reshape(shape).copy()
        if dtype == "BF16":
            u16 = np.frombuffer(mm, dtype=np.uint16, count=(hi - lo) // 2, offset=base + lo).reshape(shape)
            return (u16.astype(np.uint32) << 16).view(np.float32)
        raise ValueError(f"unsupported dtype {dtype} for {name}")

    def close(self) -> None:
        for f, mm, _ in self.files:
            mm.close()
            f.close()


def read_single_safetensor(path: Path, key: str) -> tuple[bytes, list[int], str]:
    with path.open("rb") as f:
        hdr_len = struct.unpack("<Q", f.read(8))[0]
        hdr = json.loads(f.read(hdr_len))
        meta = hdr[key]
        lo, hi = meta["data_offsets"]
        f.seek(8 + hdr_len + lo)
        return f.read(hi - lo), meta["shape"], meta["dtype"]


def pack_sparkscore(
    model_dir: Path,
    out_dir: Path,
    layout: str = "cublaslt",
    attn_fp4: bool = False,
    gdn_qkvz_fp4: bool = False,
    gdn_out_fp4: bool = False,
    include_vision: bool = True,
) -> None:
    t0 = time.perf_counter()
    out_dir.mkdir(parents=True, exist_ok=True)
    cfg = json.loads((model_dir / "config.json").read_text())
    tc = cfg.get("text_config", cfg)
    vc = cfg.get("vision_config", {})
    dec_cfg = json.loads((model_dir / "decision_config.json").read_text())

    n_layers = int(tc["num_hidden_layers"])
    hidden = int(tc["hidden_size"])
    inter = int(tc["intermediate_size"])
    vocab = int(tc["vocab_size"])
    nq = int(tc["num_attention_heads"])
    nkv = int(tc["num_key_value_heads"])
    hd = int(tc["head_dim"])
    nk = int(tc["linear_num_key_heads"])
    kd = int(tc["linear_key_head_dim"])
    nv = int(tc["linear_num_value_heads"])
    vd = int(tc["linear_value_head_dim"])
    d_conv = int(tc["linear_conv_kernel_dim"])
    full_interval = int(tc["full_attention_interval"])
    rms_eps = float(tc.get("rms_norm_eps", 1e-6))
    rope_theta = float(tc.get("rope_parameters", {}).get("rope_theta", tc.get("rope_theta", 10000000.0)))
    partial_rotary = float(tc.get("rope_parameters", {}).get("partial_rotary_factor", 0.25))
    rotary_dim = int(round(hd * partial_rotary))

    st = SafetensorsDir(model_dir)
    has_vision = include_vision and st.has("model.visual.patch_embed.proj.weight")

    meta = {
        "arch": "sparkscore_d3_ultra",
        "model_type": "qwen3_5_text",
        "layout": layout,
        "attn_fp4": attn_fp4,
        "gdn_qkvz_fp4": gdn_qkvz_fp4,
        "has_vision": has_vision,
        "num_layers": n_layers,
        "hidden_size": hidden,
        "intermediate_size": inter,
        "vocab_size": vocab,
        "num_attention_heads": nq,
        "num_key_value_heads": nkv,
        "head_dim": hd,
        "rotary_dim": rotary_dim,
        "rope_theta": rope_theta,
        "rms_norm_eps": rms_eps,
        "full_attention_interval": full_interval,
        "linear_num_key_heads": nk,
        "linear_key_head_dim": kd,
        "linear_num_value_heads": nv,
        "linear_value_head_dim": vd,
        "linear_conv_kernel_dim": d_conv,
        "num_readout_codes": len(dec_cfg["codes"]),
    }
    if has_vision and vc:
        meta["vision_depth"] = int(vc.get("depth", 27))
        meta["vision_hidden_size"] = int(vc.get("hidden_size", 1152))
        meta["vision_num_heads"] = int(vc.get("num_heads", 16))
        meta["vision_intermediate_size"] = int(vc.get("intermediate_size", 4304))
        meta["vision_patch_size"] = int(vc.get("patch_size", 16))
        meta["vision_spatial_merge_size"] = int(vc.get("spatial_merge_size", 2))
        meta["vision_num_position_embeddings"] = int(vc.get("num_position_embeddings", 2304))

    glit_path = out_dir / "d3_ultra_nvfp4.glit"
    w = StreamingGlitWriter(glit_path, MODEL_KIND_SCORER, meta, max_tensors=3072)

    try:
        emb_raw, emb_shape, _ = st.raw_bytes("model.language_model.embed_tokens.weight")
        w.add("embed_tokens.weight", DTYPE_BF16, tuple(emb_shape), emb_raw)

        norm_raw, norm_shape, _ = st.raw_bytes("model.language_model.norm.weight")
        w.add("norm.weight", DTYPE_BF16, tuple(norm_shape), norm_raw)

        ro_raw, ro_shape, ro_dtype = read_single_safetensor(model_dir / "readout.safetensors", "weight")
        assert ro_dtype == "F32", f"expected F32 readout, got {ro_dtype}"
        w.add("readout.weight", DTYPE_F32, tuple(ro_shape), ro_raw)

        vpg = nv // nk

        for i in range(n_layers):
            pfx = f"model.language_model.layers.{i}"
            in_n, in_s, _ = st.raw_bytes(f"{pfx}.input_layernorm.weight")
            po_n, po_s, _ = st.raw_bytes(f"{pfx}.post_attention_layernorm.weight")
            w.add(f"l{i}.in_norm", DTYPE_BF16, tuple(in_s), in_n)
            w.add(f"l{i}.post_norm", DTYPE_BF16, tuple(po_s), po_n)

            if layout == "cublaslt":
                gp = f"{pfx}.mlp.gate_proj"
                up = f"{pfx}.mlp.up_proj"
                dp = f"{pfx}.mlp.down_proj"
                gw = st.as_u8(f"{gp}.weight")
                gs = st.as_u8(f"{gp}.weight_scale")
                gs2 = float(st.as_f32(f"{gp}.weight_scale_2").reshape(()))
                uw = st.as_u8(f"{up}.weight")
                us = st.as_u8(f"{up}.weight_scale")
                us2 = float(st.as_f32(f"{up}.weight_scale_2").reshape(()))
                gu_w = np.ascontiguousarray(np.concatenate([gw, uw], axis=0))
                gu_s = swizzle_sf_128x4(np.concatenate([gs, us], axis=0))
                w.add(f"l{i}.mlp.gu.w", DTYPE_NVFP4_E2M1, gu_w.shape, gu_w.tobytes(), tensor_scale=gs2)
                w.add(f"l{i}.mlp.gu.s", DTYPE_FP8_E4M3, gu_s.shape, gu_s.tobytes(), tensor_scale=us2)

                dw = np.ascontiguousarray(st.as_u8(f"{dp}.weight"))
                ds = swizzle_sf_128x4(st.as_u8(f"{dp}.weight_scale"))
                ds2 = float(st.as_f32(f"{dp}.weight_scale_2").reshape(()))
                w.add(f"l{i}.mlp.down.w", DTYPE_NVFP4_E2M1, dw.shape, dw.tobytes(), tensor_scale=ds2)
                w.add(f"l{i}.mlp.down.s", DTYPE_FP8_E4M3, ds.shape, ds.tobytes(), tensor_scale=ds2)
            else:
                for part in ("gate", "up", "down"):
                    mp = f"{pfx}.mlp.{part}_proj"
                    wt = np.ascontiguousarray(st.as_u8(f"{mp}.weight").T)
                    sc = np.ascontiguousarray(st.as_u8(f"{mp}.weight_scale").T)
                    s2 = float(st.as_f32(f"{mp}.weight_scale_2").reshape(()))
                    w.add(f"l{i}.mlp.{part}.w", DTYPE_NVFP4_E2M1, wt.shape, wt.tobytes(), tensor_scale=s2)
                    w.add(f"l{i}.mlp.{part}.s", DTYPE_FP8_E4M3, sc.shape, sc.tobytes(), tensor_scale=s2)

            is_full = ((i + 1) % full_interval) == 0
            if not is_full:
                gp = f"{pfx}.linear_attn"
                qkv_w = st.as_u8(f"{gp}.in_proj_qkv.weight")
                z_w = st.as_u8(f"{gp}.in_proj_z.weight")
                qkv_sc = float(st.as_f32(f"{gp}.in_proj_qkv.weight_scale").reshape(()))
                z_sc = float(st.as_f32(f"{gp}.in_proj_z.weight_scale").reshape(()))
                if gdn_qkvz_fp4:
                    qkv_in = float(st.as_f32(f"{gp}.in_proj_qkv.input_scale").reshape(())) if st.has(f"{gp}.in_proj_qkv.input_scale") else 0.25
                    z_in = float(st.as_f32(f"{gp}.in_proj_z.input_scale").reshape(())) if st.has(f"{gp}.in_proj_z.input_scale") else qkv_in
                    # Calibrated NVFP4 activation scale with 2x outlier headroom (`inv_g_a = 3.0 / fp8_input_scale`)
                    inv_ga_qkvz = float(np.clip(3.0 / max(qkv_in, z_in, 1e-4), 4.0, 256.0))
                    wf = np.concatenate(
                        [FP8_E4M3_LUT[qkv_w] * np.float32(qkv_sc), FP8_E4M3_LUT[z_w] * np.float32(z_sc)],
                        axis=0,
                    )
                    pq, ps, s2 = quantize_f32_to_nvfp4_lt(wf)
                    w.add(f"l{i}.gdn.qkvz.w", DTYPE_NVFP4_E2M1, pq.shape, pq.tobytes(), tensor_scale=s2)
                    w.add(f"l{i}.gdn.qkvz.s", DTYPE_FP8_E4M3, ps.shape, ps.tobytes(), tensor_scale=inv_ga_qkvz)
                else:
                    qkvz_t = np.ascontiguousarray(np.concatenate([qkv_w, z_w], axis=0).T)
                    qkvz_s = np.empty((qkvz_t.shape[1] // 128,), dtype=np.float32)
                    qkvz_s[: qkv_w.shape[0] // 128] = qkv_sc
                    qkvz_s[qkv_w.shape[0] // 128 :] = z_sc
                    w.add(f"l{i}.gdn.qkvz.w", DTYPE_FP8_E4M3, qkvz_t.shape, qkvz_t.tobytes())
                    w.add(f"l{i}.gdn.qkvz.s", DTYPE_F32, qkvz_s.shape, qkvz_s.tobytes())

                out_w_u8 = st.as_u8(f"{gp}.out_proj.weight")
                out_sc = float(st.as_f32(f"{gp}.out_proj.weight_scale").reshape(()))
                if gdn_out_fp4:
                    out_in = float(st.as_f32(f"{gp}.out_proj.input_scale").reshape(())) if st.has(f"{gp}.out_proj.input_scale") else 0.25
                    inv_ga_out = float(np.clip(3.0 / max(out_in, 1e-4), 4.0, 256.0))
                    out_f = FP8_E4M3_LUT[out_w_u8] * np.float32(out_sc)
                    pq, ps, s2 = quantize_f32_to_nvfp4_lt(out_f)
                    w.add(f"l{i}.gdn.out.w", DTYPE_NVFP4_E2M1, pq.shape, pq.tobytes(), tensor_scale=s2)
                    w.add(f"l{i}.gdn.out.s", DTYPE_FP8_E4M3, ps.shape, ps.tobytes(), tensor_scale=inv_ga_out)
                else:
                    out_t = np.ascontiguousarray(out_w_u8.T)
                    out_s = np.full((out_t.shape[1] // 128,), out_sc, dtype=np.float32)
                    w.add(f"l{i}.gdn.out.w", DTYPE_FP8_E4M3, out_t.shape, out_t.tobytes())
                    w.add(f"l{i}.gdn.out.s", DTYPE_F32, out_s.shape, out_s.tobytes())

                a_w = st.as_u16(f"{gp}.in_proj_a.weight")
                b_w = st.as_u16(f"{gp}.in_proj_b.weight")
                ba = np.empty((2 * nv, hidden), dtype=np.uint16)
                for g in range(nk):
                    ba[g * 2 * vpg : g * 2 * vpg + vpg] = b_w[g * vpg : (g + 1) * vpg]
                    ba[g * 2 * vpg + vpg : (g + 1) * 2 * vpg] = a_w[g * vpg : (g + 1) * vpg]
                w.add(f"l{i}.gdn.ba.w", DTYPE_BF16, ba.shape, ba.tobytes())

                conv_raw, conv_shape, _ = st.raw_bytes(f"{gp}.conv1d.weight")
                w.add(f"l{i}.gdn.conv.w", DTYPE_BF16, (conv_shape[0], conv_shape[-1]), conv_raw)

                a_log = np.ascontiguousarray(st.as_f32(f"{gp}.A_log"))
                dt_bias = np.ascontiguousarray(st.as_f32(f"{gp}.dt_bias"))
                w.add(f"l{i}.gdn.A_log", DTYPE_F32, a_log.shape, a_log.tobytes())
                w.add(f"l{i}.gdn.dt_bias", DTYPE_F32, dt_bias.shape, dt_bias.tobytes())

                gn_raw, gn_shape, _ = st.raw_bytes(f"{gp}.norm.weight")
                w.add(f"l{i}.gdn.norm", DTYPE_BF16, tuple(gn_shape), gn_raw)
            else:
                ap = f"{pfx}.self_attn"
                qw = st.as_u8(f"{ap}.q_proj.weight")
                kw = st.as_u8(f"{ap}.k_proj.weight")
                vw = st.as_u8(f"{ap}.v_proj.weight")
                qs = float(st.as_f32(f"{ap}.q_proj.weight_scale").reshape(()))
                ks = float(st.as_f32(f"{ap}.k_proj.weight_scale").reshape(()))
                vs = float(st.as_f32(f"{ap}.v_proj.weight_scale").reshape(()))
                ow = st.as_u8(f"{ap}.o_proj.weight")
                os_val = float(st.as_f32(f"{ap}.o_proj.weight_scale").reshape(()))

                if attn_fp4:
                    q_in = float(st.as_f32(f"{ap}.q_proj.input_scale").reshape(())) if st.has(f"{ap}.q_proj.input_scale") else 0.25
                    o_in = float(st.as_f32(f"{ap}.o_proj.input_scale").reshape(())) if st.has(f"{ap}.o_proj.input_scale") else 0.25
                    inv_ga_aqkv = float(np.clip(3.0 / max(q_in, 1e-4), 4.0, 256.0))
                    inv_ga_ao = float(np.clip(3.0 / max(o_in, 1e-4), 4.0, 256.0))
                    qkv_f = np.concatenate(
                        [
                            FP8_E4M3_LUT[qw] * np.float32(qs),
                            FP8_E4M3_LUT[kw] * np.float32(ks),
                            FP8_E4M3_LUT[vw] * np.float32(vs),
                        ],
                        axis=0,
                    )
                    pq, ps, s2 = quantize_f32_to_nvfp4_lt(qkv_f)
                    w.add(f"l{i}.attn.qkv.w", DTYPE_NVFP4_E2M1, pq.shape, pq.tobytes(), tensor_scale=s2)
                    w.add(f"l{i}.attn.qkv.s", DTYPE_FP8_E4M3, ps.shape, ps.tobytes(), tensor_scale=inv_ga_aqkv)

                    o_f = FP8_E4M3_LUT[ow] * np.float32(os_val)
                    poq, pos, os2 = quantize_f32_to_nvfp4_lt(o_f)
                    w.add(f"l{i}.attn.o.w", DTYPE_NVFP4_E2M1, poq.shape, poq.tobytes(), tensor_scale=os2)
                    w.add(f"l{i}.attn.o.s", DTYPE_FP8_E4M3, pos.shape, pos.tobytes(), tensor_scale=inv_ga_ao)
                else:
                    qkv_t = np.ascontiguousarray(np.concatenate([qw, kw, vw], axis=0).T)
                    qkv_s = np.empty((qkv_t.shape[1] // 128,), dtype=np.float32)
                    nq_blk = qw.shape[0] // 128
                    nk_blk = kw.shape[0] // 128
                    qkv_s[:nq_blk] = qs
                    qkv_s[nq_blk : nq_blk + nk_blk] = ks
                    qkv_s[nq_blk + nk_blk :] = vs
                    w.add(f"l{i}.attn.qkv.w", DTYPE_FP8_E4M3, qkv_t.shape, qkv_t.tobytes())
                    w.add(f"l{i}.attn.qkv.s", DTYPE_F32, qkv_s.shape, qkv_s.tobytes())

                    ot = np.ascontiguousarray(ow.T)
                    os_arr = np.full((ot.shape[1] // 128,), os_val, dtype=np.float32)
                    w.add(f"l{i}.attn.o.w", DTYPE_FP8_E4M3, ot.shape, ot.tobytes())
                    w.add(f"l{i}.attn.o.s", DTYPE_F32, os_arr.shape, os_arr.tobytes())

                qn_raw, qn_shape, _ = st.raw_bytes(f"{ap}.q_norm.weight")
                kn_raw, kn_shape, _ = st.raw_bytes(f"{ap}.k_norm.weight")
                w.add(f"l{i}.attn.q_norm", DTYPE_BF16, tuple(qn_shape), qn_raw)
                w.add(f"l{i}.attn.k_norm", DTYPE_BF16, tuple(kn_shape), kn_raw)

            if (i + 1) % 16 == 0:
                print(f"  packed layers 0..{i} ({time.perf_counter() - t0:.1f}s)", flush=True)

        # 3. Optional Vision Encoder (Qwen3.5/3.8 ViT BF16)
        if has_vision:
            v_keys = sorted(k for k in st.index if k.startswith("model.visual."))
            for vk in v_keys:
                raw, shape, dtype = st.raw_bytes(vk)
                short = "vis." + vk[len("model.visual.") :]
                dt = DTYPE_BF16 if dtype == "BF16" else DTYPE_F32
                if len(shape) > 4:
                    flat_tail = 1
                    for d in shape[1:]:
                        flat_tail *= int(d)
                    shape = [int(shape[0]), flat_tail]
                w.add(short, dt, tuple(shape), raw)
            print(f"  packed {len(v_keys)} vision tensors ({time.perf_counter() - t0:.1f}s)", flush=True)

        total_bytes = w.finish()
    finally:
        st.close()

    shutil.copy2(model_dir / "tokenizer.json", out_dir / "tokenizer.json")
    shutil.copy2(model_dir / "decision_config.json", out_dir / "decision_config.json")

    manifest = {
        "schema": "glitter.sparkle.pack.v1",
        "arch": "sparkscore",
        "name": "sparkscore-d3",
        "weights": "d3_ultra_nvfp4.glit",
        "assets": {
            "tokenizer": "tokenizer.json",
            "decision_config": "decision_config.json",
        },
        "options": {
            "max_tokens": "16384",
            "max_branches": "128",
        },
    }
    (out_dir / "sparkle.json").write_text(json.dumps(manifest, indent=2) + "\n")
    dt = time.perf_counter() - t0
    print(
        f"OK: {glit_path} ({total_bytes / (1024**3):.2f} GiB, {len(w.descs)} tensors) in {dt:.1f}s",
        flush=True,
    )


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model-dir", type=Path, required=True)
    ap.add_argument("--out-dir", type=Path, required=True)
    ap.add_argument("--layout", choices=("cublaslt", "custom"), default="cublaslt")
    ap.add_argument("--attn-fp4", action="store_true")
    ap.add_argument("--gdn-qkvz-fp4", action="store_true")
    ap.add_argument("--gdn-out-fp4", action="store_true")
    ap.add_argument("--all-fp4", action="store_true")
    ap.add_argument("--no-vision", action="store_true")
    args = ap.parse_args()
    pack_sparkscore(
        args.model_dir,
        args.out_dir,
        layout=args.layout,
        attn_fp4=args.attn_fp4 or args.all_fp4,
        gdn_qkvz_fp4=args.gdn_qkvz_fp4 or args.all_fp4,
        gdn_out_fp4=args.gdn_out_fp4 or args.all_fp4,
        include_vision=not args.no_vision,
    )


if __name__ == "__main__":
    main()
