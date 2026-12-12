#!/usr/bin/env python3
"""Pack BennyDaBall/Qwen-Image-2.1-Turbo-NVFP4 into a native Glitter SM121 Sparkle pack.

Produces a two-stage NVMe-streamable Sparkle directory (`<= 8.2 GiB` peak, `0 GiB` steady-state):
  - `qwen_image_dit_nvfp4.glit`  (~5.3 GiB) : 32-block DiT (144 pre-swizzled NVFP4 + 48 BF16)
  - `qwen_image_enc_nvfp4.glit`  (~7.5 GiB) : Qwen3-VL-8B ViT + 36L LLM (lm_head stripped!)
  - `qwen_image_vae_enc_bf16.plan`          : TRT BF16 RGBA VAE encoder (built separately)
  - `qwen_image_vae_dec_bf16.plan`          : TRT BF16 RGBA VAE decoder (built separately)
  - `vocab.json`, `merges.txt`              : Qwen2.5/Qwen3 BPE tokenizer
  - `sparkle.json`                          : Glitter SparklePack manifest

All NVFP4 `weight_scale` tensors are pre-swizzled into Blackwell cuBLASLt 128x4 block-scaled
layout at pack time so on-demand NVMe swap-in requires ZERO extra swizzle memory or latency!
"""

import argparse
import json
import os
import shutil
import struct
import sys
import time
from pathlib import Path

import numpy as np
import torch
from safetensors import safe_open

GLIT_MAGIC = b"GLITTER\x00"
GLIT_VERSION = 1
ALIGN = 256
MAX_NAME = 96

DTYPE_BF16 = 0
DTYPE_FP16 = 1
DTYPE_FP8_E4M3 = 2
DTYPE_NVFP4_E2M1 = 3
DTYPE_F32 = 4

MODEL_KIND_CUSTOM = 255


def align_up(v: int, a: int = ALIGN) -> int:
    return (v + a - 1) & ~(a - 1)


def swizzle_nvfp4_scales_128x4(sf_u8: np.ndarray) -> np.ndarray:
    """Swizzle [M, K_sf] row-major UE4M3 block-16 scales into cuBLASLt SM120/SM121 128x4 layout.

    Exact Blackwell `NVFP4` (128x4) scale factor tile layout:
      M_pad = align_up(M, 128), K_pad = align_up(K_sf, 4)
      For tile (tm = r // 128, tk = c // 4), inner r_in = r % 128, c_in = c % 4:
        dst_idx = ((tm * (K_pad // 4) + tk) * 512) + ((r_in % 32) * 16 + (r_in // 32) * 4 + c_in)
    """
    assert sf_u8.ndim == 2 and sf_u8.dtype == np.uint8
    m, k_sf = sf_u8.shape
    m_pad = align_up(m, 128)
    k_pad = align_up(k_sf, 4)
    if m_pad != m or k_pad != k_sf:
        padded = np.zeros((m_pad, k_pad), dtype=np.uint8)
        padded[:m, :k_sf] = sf_u8
    else:
        padded = sf_u8
    # Reshape [m_pad/128, 4, 32, k_pad/4, 4] -> transpose [0, 3, 2, 1, 4] -> contiguous [m_pad, k_pad]
    t = padded.reshape(m_pad // 128, 4, 32, k_pad // 4, 4)
    t = np.ascontiguousarray(t.transpose(0, 3, 2, 1, 4))
    return t.reshape(m_pad, k_pad)


def tensor_to_raw_bytes(t: torch.Tensor, target_dtype: int) -> tuple[bytes, list[int]]:
    if target_dtype == DTYPE_BF16:
        arr = t.to(torch.bfloat16).contiguous().view(torch.uint16).cpu().numpy()
        return arr.tobytes(), list(t.shape)
    if target_dtype == DTYPE_F32:
        arr = t.to(torch.float32).contiguous().cpu().numpy()
        return arr.tobytes(), list(t.shape)
    if target_dtype == DTYPE_NVFP4_E2M1:
        arr = t.contiguous().view(torch.uint8).cpu().numpy()
        return arr.tobytes(), list(arr.shape)
    if target_dtype == DTYPE_FP8_E4M3:
        arr = t.contiguous().view(torch.uint8).cpu().numpy()
        return arr.tobytes(), list(arr.shape)
    raise ValueError(f"Unsupported target dtype {target_dtype}")


def write_glit(out_path: Path, metadata: dict, entries: list[tuple[str, int, list[int], bytes, float]]):
    meta_bytes = json.dumps(metadata, separators=(",", ":")).encode("utf-8")
    dir_offset = 64
    dir_bytes = len(entries) * 160
    meta_offset = dir_offset + dir_bytes
    data_offset = align_up(meta_offset + len(meta_bytes), ALIGN)

    descs = bytearray()
    rel_off = 0
    for name, dtype, shape, raw, tscale in entries:
        nb = name.encode("utf-8")
        if len(nb) >= MAX_NAME:
            raise ValueError(f"Tensor name too long ({len(nb)} >= {MAX_NAME}): {name}")
        if len(shape) > 4:
            raise ValueError(f"Tensor rank > 4: {name} {shape}")
        padded_shape = list(shape) + [0] * (4 - len(shape))
        name_field = nb + b"\x00" * (MAX_NAME - len(nb))
        desc = struct.pack(
            "<96sBB6s4QQQfI",
            name_field,
            dtype,
            len(shape),
            b"\x00" * 6,
            padded_shape[0],
            padded_shape[1],
            padded_shape[2],
            padded_shape[3],
            rel_off,
            len(raw),
            float(tscale),
            0,
        )
        assert len(desc) == 160
        descs.extend(desc)
        rel_off = align_up(rel_off + len(raw), ALIGN)

    hdr = struct.pack(
        "<8sIIQQQQB15s",
        GLIT_MAGIC,
        GLIT_VERSION,
        0,
        len(entries),
        data_offset,
        meta_offset if meta_bytes else 0,
        len(meta_bytes),
        MODEL_KIND_CUSTOM,
        b"\x00" * 15,
    )
    assert len(hdr) == 64

    tmp_path = out_path.with_suffix(out_path.suffix + ".tmp")
    with open(tmp_path, "wb") as f:
        f.write(hdr)
        f.write(descs)
        f.write(meta_bytes)
        pad_hdr = data_offset - (meta_offset + len(meta_bytes))
        if pad_hdr > 0:
            f.write(b"\x00" * pad_hdr)
        for _, _, _, raw, _ in entries:
            f.write(raw)
            pad = align_up(len(raw), ALIGN) - len(raw)
            if pad > 0:
                f.write(b"\x00" * pad)
    tmp_path.replace(out_path)
    sz_gib = out_path.stat().st_size / (1024**3)
    print(f"  wrote {out_path.name}: {len(entries)} tensors, {sz_gib:.2f} GiB")


def pack_safetensors_nvfp4(
    src_path: Path,
    out_path: Path,
    meta: dict,
    skip_prefixes: tuple[str, ...] = (),
    reshape_map: dict[str, tuple[int, ...]] | None = None,
):
    t0 = time.time()
    entries = []
    n_nvfp4 = 0
    n_bf16 = 0
    with safe_open(str(src_path), framework="pt", device="cpu") as sf:
        keys = sorted(sf.keys())
        key_set = set(keys)
        for k in keys:
            if any(k.startswith(p) for p in skip_prefixes):
                continue
            if k.endswith(".comfy_quant") or k.endswith(".weight_scale") or k.endswith(".weight_scale_2"):
                continue
            # Check if this weight is NVFP4 quantized (paired with .weight_scale + .weight_scale_2)
            base = k[:-7] if k.endswith(".weight") else None
            if base and f"{base}.weight_scale" in key_set and f"{base}.weight_scale_2" in key_set:
                w = sf.get_tensor(k)
                ws = sf.get_tensor(f"{base}.weight_scale")
                ws2 = float(sf.get_tensor(f"{base}.weight_scale_2").to(torch.float32).item())
                w_raw, w_shape = tensor_to_raw_bytes(w, DTYPE_NVFP4_E2M1)
                sf_u8 = ws.contiguous().view(torch.uint8).cpu().numpy()
                # ComfyUI / comfy_kitchen TensorCoreNVFP4Layout checkpoints store weight_scale
                # ALREADY pre-swizzled in Blackwell 128x4 layout (and hi_first=True nibbles).
                # Do NOT double-swizzle when comfy_quant == {"format":"nvfp4"}!
                is_comfy_preswizzled = False
                if f"{base}.comfy_quant" in key_set:
                    cq = json.loads(bytes(sf.get_tensor(f"{base}.comfy_quant").tolist()).decode("utf-8"))
                    is_comfy_preswizzled = (cq.get("format") == "nvfp4")
                if is_comfy_preswizzled:
                    sf_swz = np.ascontiguousarray(sf_u8)
                else:
                    sf_swz = swizzle_nvfp4_scales_128x4(sf_u8)
                entries.append((k, DTYPE_NVFP4_E2M1, w_shape, w_raw, ws2))
                entries.append(
                    (f"{base}.weight_scale", DTYPE_FP8_E4M3, list(sf_swz.shape), sf_swz.tobytes(), 1.0)
                )
                n_nvfp4 += 1
            else:
                t = sf.get_tensor(k)
                if reshape_map and k in reshape_map:
                    t = t.reshape(*reshape_map[k])
                if t.ndim > 4:
                    # Flatten spatial/temporal patch conv weight [out, C, T, H, W] -> [out, C*T*H*W]
                    t = t.reshape(t.shape[0], -1)
                raw, shape = tensor_to_raw_bytes(t, DTYPE_BF16)
                entries.append((k, DTYPE_BF16, shape, raw, 1.0))
                n_bf16 += 1
    meta = dict(meta)
    meta["nvfp4_matrices"] = n_nvfp4
    meta["bf16_tensors"] = n_bf16
    meta["scales_preswizzled_128x4"] = True
    write_glit(out_path, meta, entries)
    print(f"    packed {n_nvfp4} NVFP4 + {n_bf16} BF16 tensors in {time.time() - t0:.1f}s")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--src-dir", required=True, help="BennyDaBall--Qwen-Image-2.1-Turbo-NVFP4 dir")
    ap.add_argument("--out-dir", required=True, help="Output Sparkle pack dir")
    ap.add_argument("--tokenizer-dir", default="", help="Optional Qwen2.5 tokenizer dir (vocab.json + merges.txt)")
    ap.add_argument("--skip-dit", action="store_true")
    ap.add_argument("--skip-enc", action="store_true")
    args = ap.parse_args()

    src = Path(args.src_dir)
    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)

    dit_src = src / "diffusion_models" / "qwen_image_2.1_turbo_nvfp4.safetensors"
    enc_src = src / "text_encoders" / "qwen3vl_8b_turbo_nvfp4.safetensors"

    if not args.skip_dit:
        print(f"[1/2] Packing DiT: {dit_src}")
        pack_safetensors_nvfp4(
            dit_src,
            out / "qwen_image_dit_nvfp4.glit",
            {
                "arch": "qwen_image",
                "stage": "dit",
                "model": "Qwen/Qwen-Image-2.1-Turbo",
                "quant": "nvfp4_mixed",
                "num_layers": 32,
                "hidden_size": 4096,
                "num_heads": 32,
                "head_dim": 128,
                "mlp_hidden": 12288,
                "in_channels": 64,
                "out_channels": 64,
                "steps": 8,
            },
        )

    if not args.skip_enc:
        print(f"[2/2] Packing Qwen3-VL-8B encoder (dropping unused lm_head + final norm): {enc_src}")
        pack_safetensors_nvfp4(
            enc_src,
            out / "qwen_image_enc_nvfp4.glit",
            {
                "arch": "qwen_image",
                "stage": "encoder",
                "model": "Qwen3-VL-8B-Turbo-NVFP4",
                "quant": "nvfp4_mixed",
                "num_layers": 36,
                "hidden_size": 4096,
                "num_heads": 32,
                "num_kv_heads": 8,
                "head_dim": 128,
                "intermediate_size": 12288,
                "vocab_size": 151936,
                "rope_theta": 5000000.0,
                "vit_depth": 27,
                "vit_hidden": 1152,
                "vit_heads": 16,
                "vit_intermediate": 4304,
                "vit_patch": 16,
                "vit_temporal_patch": 2,
                "vit_merge": 2,
                "vit_pos_embeds": 2304,
            },
            skip_prefixes=("lm_head.", "model.norm."),
        )

    if args.tokenizer_dir:
        td = Path(args.tokenizer_dir)
        for fn in ("vocab.json", "merges.txt", "tokenizer_config.json", "tokenizer.json"):
            sp = td / fn
            if sp.exists():
                shutil.copy2(sp, out / fn)
                print(f"  copied tokenizer asset: {fn}")
        if not (out / "tokenizer.json").exists() and (out / "vocab.json").exists() and (out / "merges.txt").exists():
            vocab = json.loads((out / "vocab.json").read_text(encoding="utf-8"))
            merges = [
                ln.strip()
                for ln in (out / "merges.txt").read_text(encoding="utf-8").splitlines()
                if ln.strip() and not ln.startswith("#")
            ]
            specials = [
                (151643, "<|endoftext|>"), (151644, "<|im_start|>"), (151645, "<|im_end|>"),
                (151646, "<|object_ref_start|>"), (151647, "<|object_ref_end|>"),
                (151648, "<|box_start|>"), (151649, "<|box_end|>"),
                (151650, "<|quad_start|>"), (151651, "<|quad_end|>"),
                (151652, "<|vision_start|>"), (151653, "<|vision_end|>"),
                (151654, "<|vision_pad|>"), (151655, "<|image_pad|>"), (151656, "<|video_pad|>"),
            ]
            tok_obj = {
                "version": "1.0",
                "added_tokens": [
                    {"id": tid, "content": txt, "single_word": False, "lstrip": False,
                     "rstrip": False, "normalized": False, "special": True}
                    for tid, txt in specials
                ],
                "model": {"type": "BPE", "vocab": vocab, "merges": merges},
            }
            (out / "tokenizer.json").write_text(json.dumps(tok_obj), encoding="utf-8")
            print(f"  synthesized tokenizer.json ({len(vocab)} vocab, {len(merges)} merges)")

    manifest = {
        "name": "qwen-image-2.1-turbo-nvfp4",
        "arch": "qwen_image",
        "weights": "qwen_image_dit_nvfp4.glit",
        "assets": {
            "encoder_glit": "qwen_image_enc_nvfp4.glit",
            "vae_enc_plan": "qwen_image_vae_enc_bf16.plan",
            "vae_dec_plan": "qwen_image_vae_dec_bf16.plan",
            "tokenizer": "tokenizer.json",
            "vocab": "vocab.json",
            "merges": "merges.txt",
        },
        "options": {
            "staged_nvme": "true",
            "default_resolution": "512",
            "default_steps": "8",
        },
    }
    (out / "sparkle.json").write_text(json.dumps(manifest, indent=2) + "\n")
    print(f"Done! Pack ready at {out}")


if __name__ == "__main__":
    main()
