#!/usr/bin/env python3
"""Canonical `.glit` v1 packer & Gemma-4 prompt encoder for the Glitter `ltx25` Sparkle.

Subcommands:
  dit       Pack `ltx-2.5-22b-distilled-transformer-bf16.safetensors` -> `ltx25_nvfp4.glit`
            (~10.2 GiB, 256B-aligned SM121 NVFP4 weights for all 48 AV transformer blocks +
            fused self QKV + zero-padded bias for ff_bias=False + `v_keyframe_emb` +
            BF16 AdaLN/norms/gates + exact Slaney Mel filterbank & Hann window).
  prompts   Encode named prompts via Gemma-4-12B + LTX-2.5 connectors -> `prompts_ltx25.glit`.

Note: LTX-2.5's causal Video Encoder (`86` tensors + per-channel stats) and Audio Encoder
are bit-for-bit identical (`max_abs_diff = 0.0`) to LTX-2.3, so the existing TensorRT
Video Encoder, Conv Video Decoder, and Audio Encoder plans are 100% compatible with LTX-2.5!
"""

from __future__ import annotations

import argparse
import json
import math
import sys
import time
from pathlib import Path

import numpy as np

# Reuse Glitter's canonical StreamingGlitWriter + SM121 bit-exact NVFP4 quantizer
sys.path.insert(0, str(Path(__file__).resolve().parent))
from pack_avatarlive import (  # noqa: E402
    DTYPE_BF16,
    DTYPE_F32,
    DTYPE_FP8_E4M3,
    DTYPE_NVFP4_E2M1,
    MODEL_KIND_VIDEO_DIT,
    SafetensorsFile,
    StreamingGlitWriter,
    f32_to_bf16_bytes,
    quantize_mxfp8_b32,
    quantize_nvfp4_b16,
)


def slaney_mel_filterbank(
    sr: int = 16000, n_fft: int = 1024, n_mels: int = 64, fmin: float = 0.0, fmax: float = 8000.0
) -> np.ndarray:
    """Exact librosa.filters.mel(htk=False, norm='slaney') filterbank `[n_mels, n_fft//2+1]`."""
    try:
        import librosa

        return librosa.filters.mel(
            sr=sr, n_fft=n_fft, n_mels=n_mels, fmin=fmin, fmax=fmax, htk=False, norm="slaney"
        ).astype(np.float32)
    except ImportError:
        pass

    def hz_to_mel(f: np.ndarray) -> np.ndarray:
        f_sp = 200.0 / 3.0
        min_log_hz = 1000.0
        min_log_mel = min_log_hz / f_sp
        logstep = math.log(6.4) / 27.0
        f = np.asarray(f, dtype=np.float64)
        return np.where(
            f >= min_log_hz, min_log_mel + np.log(np.maximum(f, 1e-12) / min_log_hz) / logstep, f / f_sp
        )

    def mel_to_hz(m: np.ndarray) -> np.ndarray:
        f_sp = 200.0 / 3.0
        min_log_hz = 1000.0
        min_log_mel = min_log_hz / f_sp
        logstep = math.log(6.4) / 27.0
        m = np.asarray(m, dtype=np.float64)
        return np.where(m >= min_log_mel, min_log_hz * np.exp(logstep * (m - min_log_mel)), f_sp * m)

    n_freqs = n_fft // 2 + 1
    fftfreqs = np.linspace(0.0, sr / 2.0, n_freqs, dtype=np.float64)
    mels = np.linspace(float(hz_to_mel(fmin)), float(hz_to_mel(fmax)), n_mels + 2, dtype=np.float64)
    mel_f = mel_to_hz(mels)
    fdiff = np.diff(mel_f)
    ramps = np.subtract.outer(mel_f, fftfreqs)
    weights = np.zeros((n_mels, n_freqs), dtype=np.float64)
    for i in range(n_mels):
        lower = -ramps[i] / fdiff[i]
        upper = ramps[i + 2] / fdiff[i + 1]
        weights[i] = np.maximum(0.0, np.minimum(lower, upper))
    enorm = 2.0 / (mel_f[2 : n_mels + 2] - mel_f[:n_mels])
    weights *= enorm[:, np.newaxis]
    return weights.astype(np.float32)


def periodic_hann_window(n_fft: int = 1024) -> np.ndarray:
    """Exact torch.hann_window(n_fft, periodic=True) in FP32."""
    n = np.arange(n_fft, dtype=np.float64)
    return (0.5 - 0.5 * np.cos(2.0 * math.pi * n / n_fft)).astype(np.float32)


def pack_dit(
    ckpt_path: Path,
    out_path: Path,
    precision: str = "nvfp4",
    use_cuda: bool = True,
    bf16_last_blocks: int = 0,
) -> None:
    t0 = time.perf_counter()
    st = SafetensorsFile(ckpt_path)
    meta_raw = st.hdr.get("__metadata__", {})
    cfg_all = json.loads(meta_raw.get("config", "{}"))
    tcfg = cfg_all.get("transformer", {})
    acfg = cfg_all.get("audio_vae", {}).get("preprocessing", {})

    num_layers = int(tcfg.get("num_layers", 48))
    v_heads = int(tcfg.get("num_attention_heads", 32))
    v_hd = int(tcfg.get("attention_head_dim", 128))
    v_dim = v_heads * v_hd
    v_ffn = v_dim * 4
    a_heads = int(tcfg.get("audio_num_attention_heads", 32))
    a_hd = int(tcfg.get("audio_attention_head_dim", 64))
    a_dim = a_heads * a_hd
    a_ffn = a_dim * 4

    has_kf_emb = "model.diffusion_model.keyframes_abs_pos_embedding" in st.hdr
    model_ver = str(meta_raw.get("model_version", "2.5.0"))

    meta = {
        "arch": "ltx25",
        "model_version": model_ver,
        "precision": precision,
        "bf16_last_blocks": int(bf16_last_blocks),
        "num_layers": num_layers,
        "v_dim": v_dim,
        "v_heads": v_heads,
        "v_head_dim": v_hd,
        "v_ffn": v_ffn,
        "v_in_ch": int(tcfg.get("in_channels", 128)),
        "v_out_ch": int(tcfg.get("out_channels", 128)),
        "a_dim": a_dim,
        "a_heads": a_heads,
        "a_head_dim": a_hd,
        "a_ffn": a_ffn,
        "a_in_ch": int(tcfg.get("audio_out_channels", 128)),
        "a_out_ch": int(tcfg.get("audio_out_channels", 128)),
        "norm_eps": float(tcfg.get("norm_eps", 1e-6)),
        "rope_theta": float(tcfg.get("positional_embedding_theta", 10000.0)),
        "v_max_pos": list(tcfg.get("positional_embedding_max_pos", [20, 2048, 2048])),
        "a_max_pos": list(tcfg.get("audio_positional_embedding_max_pos", [20])),
        "cross_max_pos": int(
            max(
                tcfg.get("positional_embedding_max_pos", [20])[0],
                tcfg.get("audio_positional_embedding_max_pos", [20])[0],
            )
        ),
        "timestep_scale": float(tcfg.get("timestep_scale_multiplier", 1000.0)),
        "av_ca_timestep_scale": float(tcfg.get("av_ca_timestep_scale_multiplier", 1000.0)),
        "cross_attention_adaln": bool(tcfg.get("cross_attention_adaln", True)),
        "apply_gated_attention": bool(tcfg.get("apply_gated_attention", True)),
        "ff_bias": bool(tcfg.get("ff_bias", False)),
        "use_keyframes_abs_pos_embedding": bool(has_kf_emb),
        "rope_type": str(tcfg.get("rope_type", "split")),
        "fps": 25.0,
        "audio_sr": int(acfg.get("audio", {}).get("sampling_rate", 16000)),
        "audio_n_fft": int(acfg.get("stft", {}).get("filter_length", 1024)),
        "audio_hop": int(acfg.get("stft", {}).get("hop_length", 160)),
        "audio_n_mels": int(acfg.get("mel", {}).get("n_mel_channels", 64)),
        "audio_ds": 4,
    }

    writer = StreamingGlitWriter(out_path, MODEL_KIND_VIDEO_DIT, meta, max_tensors=6144)
    P = "model.diffusion_model"

    def emit_bf16(src: str, dst: str):
        sh, raw = st.as_bf16_bytes(src)
        writer.add(dst, DTYPE_BF16, sh, raw)

    def emit_bf16_lin(src_p: str, dst_p: str):
        emit_bf16(f"{src_p}.weight", f"{dst_p}.w")
        b_key = f"{src_p}.bias"
        if b_key in st.hdr:
            emit_bf16(b_key, f"{dst_p}.b")
        else:
            out_dim = int(st.hdr[f"{src_p}.weight"]["shape"][0])
            writer.add(f"{dst_p}.b", DTYPE_BF16, (out_dim,), f32_to_bf16_bytes(np.zeros((out_dim,), dtype=np.float32)))

    def emit_adaln(src_p: str, dst_p: str):
        emit_bf16_lin(f"{src_p}.emb.timestep_embedder.linear_1", f"{dst_p}.l1")
        emit_bf16_lin(f"{src_p}.emb.timestep_embedder.linear_2", f"{dst_p}.l2")
        emit_bf16_lin(f"{src_p}.linear", f"{dst_p}.lin")

    def emit_quant_arr(w_f32: np.ndarray, b_f32: np.ndarray, dst_p: str, prec: str = precision):
        M, K = w_f32.shape
        if prec == "nvfp4":
            pw, ps, psc = quantize_nvfp4_b16(w_f32, use_cuda)
            writer.add(f"{dst_p}.w", DTYPE_NVFP4_E2M1, (M, K // 2), pw, psc)
            writer.add(f"{dst_p}.s", DTYPE_FP8_E4M3, (M, K // 16), ps, 1.0)
        elif prec == "mxfp8":
            pw, ps = quantize_mxfp8_b32(w_f32, use_cuda)
            writer.add(f"{dst_p}.w", DTYPE_FP8_E4M3, (M, K), pw)
            writer.add(f"{dst_p}.s", DTYPE_FP8_E4M3, (M, K // 32), ps)  # the bytes are E8M0
        else:
            writer.add(f"{dst_p}.w", DTYPE_BF16, (M, K), f32_to_bf16_bytes(w_f32))
        writer.add(f"{dst_p}.b", DTYPE_BF16, (M,), f32_to_bf16_bytes(b_f32))

    def emit_quant_lin(src_p: str, dst_p: str, prec: str = precision):
        _, w = st.as_f32(f"{src_p}.weight")
        b_key = f"{src_p}.bias"
        if b_key in st.hdr:
            _, b = st.as_f32(b_key)
        else:
            b = np.zeros((w.shape[0],), dtype=np.float32)
        emit_quant_arr(w, b, dst_p, prec)

    def emit_fused_qkv(src_attn: str, dst_p: str, prec: str = precision):
        _, wq = st.as_f32(f"{src_attn}.to_q.weight")
        _, wk = st.as_f32(f"{src_attn}.to_k.weight")
        _, wv = st.as_f32(f"{src_attn}.to_v.weight")
        _, bq = st.as_f32(f"{src_attn}.to_q.bias")
        _, bk = st.as_f32(f"{src_attn}.to_k.bias")
        _, bv = st.as_f32(f"{src_attn}.to_v.bias")
        emit_quant_arr(
            np.concatenate([wq, wk, wv], axis=0),
            np.concatenate([bq, bk, bv], axis=0),
            dst_p,
            prec,
        )

    print(
        f"[pack-ltx25] Packing LTX-{model_ver} top-level projections, 8 AdaLN MLPs, "
        f"keyframe_emb={has_kf_emb}, ff_bias={meta['ff_bias']} "
        f"({precision}, bf16_last_blocks={bf16_last_blocks})...",
        flush=True,
    )
    emit_bf16_lin(f"{P}.patchify_proj", "v_patch")
    emit_bf16_lin(f"{P}.proj_out", "v_proj_out")
    emit_bf16(f"{P}.scale_shift_table", "v_out_sst")
    emit_bf16_lin(f"{P}.audio_patchify_proj", "a_patch")
    emit_bf16_lin(f"{P}.audio_proj_out", "a_proj_out")
    emit_bf16(f"{P}.audio_scale_shift_table", "a_out_sst")
    if has_kf_emb:
        _, ke = st.as_f32(f"{P}.keyframes_abs_pos_embedding")
        ke_1d = ke.reshape(-1)
        writer.add("v_keyframe_emb", DTYPE_BF16, (int(ke_1d.shape[0]),), f32_to_bf16_bytes(ke_1d))

    emit_adaln(f"{P}.adaln_single", "v_adaln")
    emit_adaln(f"{P}.prompt_adaln_single", "v_p_adaln")
    emit_adaln(f"{P}.av_ca_video_scale_shift_adaln_single", "v_cass_adaln")
    emit_adaln(f"{P}.av_ca_a2v_gate_adaln_single", "v_cag_adaln")
    emit_adaln(f"{P}.audio_adaln_single", "a_adaln")
    emit_adaln(f"{P}.audio_prompt_adaln_single", "a_p_adaln")
    emit_adaln(f"{P}.av_ca_audio_scale_shift_adaln_single", "a_cass_adaln")
    emit_adaln(f"{P}.av_ca_v2a_gate_adaln_single", "a_cag_adaln")

    mel_fb = slaney_mel_filterbank(
        sr=meta["audio_sr"], n_fft=meta["audio_n_fft"], n_mels=meta["audio_n_mels"], fmin=0.0, fmax=meta["audio_sr"] / 2.0
    )
    hann_w = periodic_hann_window(meta["audio_n_fft"])
    writer.add("audio_mel_fb", DTYPE_F32, mel_fb.shape, mel_fb.tobytes())
    writer.add("audio_hann_win", DTYPE_F32, hann_w.shape, hann_w.tobytes())

    for i in range(num_layers):
        tl = time.perf_counter()
        sp = f"{P}.transformer_blocks.{i}"
        dp = f"b{i}"
        bp = "bf16" if (bf16_last_blocks > 0 and i >= num_layers - bf16_last_blocks) else precision

        emit_bf16(f"{sp}.scale_shift_table", f"{dp}.v_sst")
        emit_bf16(f"{sp}.prompt_scale_shift_table", f"{dp}.v_psst")
        emit_bf16(f"{sp}.scale_shift_table_a2v_ca_video", f"{dp}.v_avsst")
        emit_bf16(f"{sp}.audio_scale_shift_table", f"{dp}.a_sst")
        emit_bf16(f"{sp}.audio_prompt_scale_shift_table", f"{dp}.a_psst")
        emit_bf16(f"{sp}.scale_shift_table_a2v_ca_audio", f"{dp}.a_avsst")

        emit_fused_qkv(f"{sp}.attn1", f"{dp}.v1.qkv", bp)
        emit_quant_lin(f"{sp}.attn1.to_out.0", f"{dp}.v1.o", bp)
        emit_bf16(f"{sp}.attn1.q_norm.weight", f"{dp}.v1.qn")
        emit_bf16(f"{sp}.attn1.k_norm.weight", f"{dp}.v1.kn")
        emit_bf16_lin(f"{sp}.attn1.to_gate_logits", f"{dp}.v1.g")

        emit_quant_lin(f"{sp}.attn2.to_q", f"{dp}.v2.q", bp)
        emit_quant_lin(f"{sp}.attn2.to_k", f"{dp}.v2.k", bp)
        emit_quant_lin(f"{sp}.attn2.to_v", f"{dp}.v2.v", bp)
        emit_quant_lin(f"{sp}.attn2.to_out.0", f"{dp}.v2.o", bp)
        emit_bf16(f"{sp}.attn2.q_norm.weight", f"{dp}.v2.qn")
        emit_bf16(f"{sp}.attn2.k_norm.weight", f"{dp}.v2.kn")
        emit_bf16_lin(f"{sp}.attn2.to_gate_logits", f"{dp}.v2.g")

        emit_quant_lin(f"{sp}.ff.net.0.proj", f"{dp}.vff.0", bp)
        emit_quant_lin(f"{sp}.ff.net.2", f"{dp}.vff.2", bp)

        emit_quant_lin(f"{sp}.audio_to_video_attn.to_q", f"{dp}.a2v.q", bp)
        emit_quant_lin(f"{sp}.audio_to_video_attn.to_k", f"{dp}.a2v.k", bp)
        emit_quant_lin(f"{sp}.audio_to_video_attn.to_v", f"{dp}.a2v.v", bp)
        emit_quant_lin(f"{sp}.audio_to_video_attn.to_out.0", f"{dp}.a2v.o", bp)
        emit_bf16(f"{sp}.audio_to_video_attn.q_norm.weight", f"{dp}.a2v.qn")
        emit_bf16(f"{sp}.audio_to_video_attn.k_norm.weight", f"{dp}.a2v.kn")
        emit_bf16_lin(f"{sp}.audio_to_video_attn.to_gate_logits", f"{dp}.a2v.g")

        emit_fused_qkv(f"{sp}.audio_attn1", f"{dp}.a1.qkv", bp)
        emit_quant_lin(f"{sp}.audio_attn1.to_out.0", f"{dp}.a1.o", bp)
        emit_bf16(f"{sp}.audio_attn1.q_norm.weight", f"{dp}.a1.qn")
        emit_bf16(f"{sp}.audio_attn1.k_norm.weight", f"{dp}.a1.kn")
        emit_bf16_lin(f"{sp}.audio_attn1.to_gate_logits", f"{dp}.a1.g")

        emit_quant_lin(f"{sp}.audio_attn2.to_q", f"{dp}.a2.q", bp)
        emit_quant_lin(f"{sp}.audio_attn2.to_k", f"{dp}.a2.k", bp)
        emit_quant_lin(f"{sp}.audio_attn2.to_v", f"{dp}.a2.v", bp)
        emit_quant_lin(f"{sp}.audio_attn2.to_out.0", f"{dp}.a2.o", bp)
        emit_bf16(f"{sp}.audio_attn2.q_norm.weight", f"{dp}.a2.qn")
        emit_bf16(f"{sp}.audio_attn2.k_norm.weight", f"{dp}.a2.kn")
        emit_bf16_lin(f"{sp}.audio_attn2.to_gate_logits", f"{dp}.a2.g")

        emit_quant_lin(f"{sp}.video_to_audio_attn.to_q", f"{dp}.v2a.q", bp)
        emit_quant_lin(f"{sp}.video_to_audio_attn.to_k", f"{dp}.v2a.k", bp)
        emit_quant_lin(f"{sp}.video_to_audio_attn.to_v", f"{dp}.v2a.v", bp)
        emit_quant_lin(f"{sp}.video_to_audio_attn.to_out.0", f"{dp}.v2a.o", bp)
        emit_bf16(f"{sp}.video_to_audio_attn.q_norm.weight", f"{dp}.v2a.qn")
        emit_bf16(f"{sp}.video_to_audio_attn.k_norm.weight", f"{dp}.v2a.kn")
        emit_bf16_lin(f"{sp}.video_to_audio_attn.to_gate_logits", f"{dp}.v2a.g")

        emit_quant_lin(f"{sp}.audio_ff.net.0.proj", f"{dp}.aff.0", bp)
        emit_quant_lin(f"{sp}.audio_ff.net.2", f"{dp}.aff.2", bp)

        if (i + 1) % 8 == 0 or i == 0 or bp == "bf16":
            print(f"  block {i + 1:2d}/{num_layers} [{bp}] packed ({time.perf_counter() - tl:.2f}s)", flush=True)

    st.close()
    total = writer.finish()
    dt = time.perf_counter() - t0
    print(
        f"[pack-ltx25] wrote {out_path} ({precision}, {total / (1024**3):.2f} GiB, "
        f"{len(writer.descs)} tensors) in {dt:.1f}s",
        flush=True,
    )


# Canonical Standard Motion Catalog prompts (1-sentence plain English — matches avatar_server.cpp
# and SparkLive `studio/motions.py` so every standard idle/emotion/gesture runs natively in C++).
STANDARD_MOTION_PROMPTS: dict[str, str] = {
    "std_idle_warm": "A relaxed natural breathing idle with soft blinks and warm eye contact.",
    "std_idle_curious": "An attentive curious expression with a gentle head tilt and soft natural blinks.",
    "std_idle_think": "A brief thoughtful pause glancing slightly upward with relaxed natural motion.",
    "std_idle_smug": "A relaxed confident half-smile with calm eye contact and subtle breathing.",
    "std_idle_fidget": "A subtle natural posture shift and relaxed glance before settling back comfortably.",
    "std_smile": "A genuine warm smile slowly blooming with relaxed eyes.",
    "std_smile_idle": "A natural relaxed warm smile with soft twinkling eyes, gentle breathing, subtle head motion, and soft natural blinks.",
    "std_laugh": "A light natural joyful laugh with gentle shoulder movement.",
    "std_nod": "A natural friendly nod of agreement while keeping relaxed eye contact.",
    "std_head_shake": "A gentle natural side-to-side head shake.",
    "std_wave": "Give a natural friendly wave to the camera.",
    "std_thumbs_up": "Give a casual enthusiastic thumbs-up with a warm smile.",
    "std_peace": "Hold up a playful peace sign with a natural smile.",
    "std_shrug": "Give a casual natural shrug with relaxed shoulders and an expressive glance.",
    "std_wink": "Give a playful quick wink with a slight natural smile.",
    "std_eye_roll": "Give a lighthearted amused eye roll with a subtle smirk.",
    "std_return_home": "The person naturally relaxes and settles back into their calm resting pose looking at the camera.",
    "scene_ambient": "Smooth cinematic video with gentle natural camera motion, rich living atmospheric movement, soft lighting shifts, and natural detail.",
    "scene_walking": "Smooth natural handheld tracking shot following the person walking forward effortlessly through the vivid environment with natural posture, hair movement, and living background activity.",
    "scene_action": "Dynamic cinematic shot with smooth fluid camera motion, crisp natural movement, glowing light effects, and vivid atmosphere.",
    "scene_arcade": "Crisp animated retro arcade video game gameplay in motion with glowing sprites, flashing lasers, scrolling starfield, and lively arcade action.",
}


def swizzle_nvfp4_scales_128x4(sf_u8: np.ndarray) -> np.ndarray:
    """Swizzle [M, K_sf] row-major UE4M3 block-16 scales into SM121 cuBLASLt 128x4 layout."""
    assert sf_u8.ndim == 2 and sf_u8.dtype == np.uint8
    m, k_sf = sf_u8.shape
    m_pad = (m + 127) & ~127
    k_pad = (k_sf + 3) & ~3
    if m_pad != m or k_pad != k_sf:
        padded = np.zeros((m_pad, k_pad), dtype=np.uint8)
        padded[:m, :k_sf] = sf_u8
    else:
        padded = sf_u8
    t = padded.reshape(m_pad // 128, 4, 32, k_pad // 4, 4)
    return np.ascontiguousarray(t.transpose(0, 3, 2, 1, 4)).reshape(m_pad, k_pad)


def pack_text_enc(
    transformer_path: Path,
    text_encoder_path: Path,
    out_dir: Path,
    use_cuda: bool = True,
) -> None:
    """Pack Gemma-4-12B text backbone + FeatureExtractorV2 + LTX-2.5 1D connectors into a
    zero-steady-state staged-NVMe Glitter encoder bundle (`~7.1 GiB` GPU peak, `0 GiB` idle):
      - `ltx25_text_enc_nvfp4.glit`  : 48L Gemma-4 + V/A agg projections + 8L V/A connectors
      - `gemma4_embed_bf16.bin`      : `[262144, 3840]` raw BF16 embeddings (host mmap, 0 GPU RAM!)
      - `gemma4_tokenizer.json`      : HuggingFace BPE tokenizer extracted from checkpoint
    """
    t0 = time.perf_counter()
    out_dir.mkdir(parents=True, exist_ok=True)
    ste = SafetensorsFile(text_encoder_path)
    stf = SafetensorsFile(transformer_path)

    # 1. Extract embedded tokenizer.json
    _, _, tok_bytes = ste.raw("tokenizer_json")
    tok_out = out_dir / "gemma4_tokenizer.json"
    tok_out.write_bytes(tok_bytes)
    print(f"[pack-text-enc] wrote {tok_out} ({len(tok_bytes) / (1024**2):.1f} MiB)", flush=True)

    # 2. Extract raw BF16 embed_tokens table [262144, 3840] to host-mmap bin (0 GPU RAM!)
    emb_meta = ste.hdr["model.embed_tokens.weight"]
    eo0, eo1 = emb_meta["data_offsets"]
    emb_out = out_dir / "gemma4_embed_bf16.bin"
    ste.f.seek(ste.base + eo0)
    with emb_out.open("wb") as ef:
        rem = eo1 - eo0
        while rem > 0:
            chunk = ste.f.read(min(64 * 1024 * 1024, rem))
            if not chunk:
                break
            ef.write(chunk)
            rem -= len(chunk)
    print(
        f"[pack-text-enc] wrote {emb_out} (shape={emb_meta['shape']}, "
        f"{(eo1 - eo0) / (1024**3):.2f} GiB)",
        flush=True,
    )

    gc = json.loads(ste.hdr["__metadata__"]["gemma_config"])["text_config"]
    tcfg = json.loads(stf.hdr["__metadata__"]["config"])["transformer"]
    num_layers = int(gc["num_hidden_layers"])
    layer_types = list(gc["layer_types"])
    hidden_size = int(gc["hidden_size"])
    inter_size = int(gc["intermediate_size"])
    v_conn_layers = int(tcfg.get("connector_num_layers", 8))
    a_conn_layers = int(tcfg.get("audio_connector_num_layers", v_conn_layers))

    meta = {
        "arch": "ltx25_text_enc",
        "num_layers": num_layers,
        "hidden_size": hidden_size,
        "intermediate_size": inter_size,
        "vocab_size": int(gc["vocab_size"]),
        "bos_token_id": int(gc.get("bos_token_id", 2)),
        "num_heads": int(gc["num_attention_heads"]),
        "sliding_kv_heads": int(gc["num_key_value_heads"]),
        "sliding_head_dim": int(gc["head_dim"]),
        "global_kv_heads": int(gc["num_global_key_value_heads"]),
        "global_head_dim": int(gc["global_head_dim"]),
        "rms_norm_eps": float(gc.get("rms_norm_eps", 1e-6)),
        "rope_theta_sliding": float(gc["rope_parameters"]["sliding_attention"]["rope_theta"]),
        "rope_theta_full": float(gc["rope_parameters"]["full_attention"]["rope_theta"]),
        "partial_rotary_factor": float(gc["rope_parameters"]["full_attention"].get("partial_rotary_factor", 0.25)),
        "layer_types": layer_types,
        "v_dim": int(tcfg.get("connector_num_attention_heads", 32)) * int(tcfg.get("connector_attention_head_dim", 128)),
        "v_heads": int(tcfg.get("connector_num_attention_heads", 32)),
        "v_head_dim": int(tcfg.get("connector_attention_head_dim", 128)),
        "v_conn_layers": v_conn_layers,
        "a_dim": int(tcfg.get("audio_connector_num_attention_heads", 32)) * int(tcfg.get("audio_connector_attention_head_dim", 64)),
        "a_heads": int(tcfg.get("audio_connector_num_attention_heads", 32)),
        "a_head_dim": int(tcfg.get("audio_connector_attention_head_dim", 64)),
        "a_conn_layers": a_conn_layers,
        "num_registers": int(tcfg.get("connector_num_learnable_registers", 128)),
        "connector_max_pos": int(tcfg.get("connector_positional_embedding_max_pos", [4096])[0]),
        "scales_preswizzled": True,
        "agg_layout": "layer_major",
    }

    glit_out = out_dir / "ltx25_text_enc_nvfp4.glit"
    writer = StreamingGlitWriter(glit_out, MODEL_KIND_VIDEO_DIT, meta, max_tensors=2048)

    def emit_bf16(sf: SafetensorsFile, src: str, dst: str):
        sh, raw = sf.as_bf16_bytes(src)
        writer.add(dst, DTYPE_BF16, sh, raw)

    def emit_nvfp4_arr(w_f32: np.ndarray, dst_p: str, b_f32: np.ndarray | None = None):
        M, K = w_f32.shape
        pw, ps, psc = quantize_nvfp4_b16(w_f32, use_cuda)
        sf_swz = swizzle_nvfp4_scales_128x4(np.frombuffer(ps, dtype=np.uint8).reshape(M, K // 16))
        writer.add(f"{dst_p}.w", DTYPE_NVFP4_E2M1, (M, K // 2), pw, psc)
        writer.add(f"{dst_p}.s", DTYPE_FP8_E4M3, sf_swz.shape, sf_swz.tobytes(), 1.0)
        if b_f32 is not None:
            writer.add(f"{dst_p}.b", DTYPE_BF16, (M,), f32_to_bf16_bytes(b_f32))

    def emit_nvfp4_lin(sf: SafetensorsFile, src_p: str, dst_p: str, with_bias: bool = False):
        _, w = sf.as_f32(f"{src_p}.weight")
        b = None
        if with_bias:
            b_key = f"{src_p}.bias"
            if b_key in sf.hdr:
                _, b = sf.as_f32(b_key)
            else:
                b = np.zeros((w.shape[0],), dtype=np.float32)
        emit_nvfp4_arr(w, dst_p, b)

    print(f"[pack-text-enc] Packing 48L Gemma-4 text encoder (pre-swizzled NVFP4)...", flush=True)
    for i in range(num_layers):
        tl = time.perf_counter()
        sp = f"model.layers.{i}"
        dp = f"g{i}"
        is_full = layer_types[i] == "full_attention"

        emit_bf16(ste, f"{sp}.input_layernorm.weight", f"{dp}.in_ln")
        emit_bf16(ste, f"{sp}.post_attention_layernorm.weight", f"{dp}.pa_ln")
        emit_bf16(ste, f"{sp}.pre_feedforward_layernorm.weight", f"{dp}.pff_ln")
        emit_bf16(ste, f"{sp}.post_feedforward_layernorm.weight", f"{dp}.poff_ln")
        emit_bf16(ste, f"{sp}.self_attn.q_norm.weight", f"{dp}.qn")
        emit_bf16(ste, f"{sp}.self_attn.k_norm.weight", f"{dp}.kn")
        emit_bf16(ste, f"{sp}.layer_scalar", f"{dp}.sc")

        emit_nvfp4_lin(ste, f"{sp}.self_attn.q_proj", f"{dp}.q")
        emit_nvfp4_lin(ste, f"{sp}.self_attn.k_proj", f"{dp}.k")
        if not is_full:
            emit_nvfp4_lin(ste, f"{sp}.self_attn.v_proj", f"{dp}.v")
        emit_nvfp4_lin(ste, f"{sp}.self_attn.o_proj", f"{dp}.o")
        emit_nvfp4_lin(ste, f"{sp}.mlp.gate_proj", f"{dp}.gate")
        emit_nvfp4_lin(ste, f"{sp}.mlp.up_proj", f"{dp}.up")
        emit_nvfp4_lin(ste, f"{sp}.mlp.down_proj", f"{dp}.down")

        if (i + 1) % 8 == 0 or i == 0:
            print(f"  gemma layer {i + 1:2d}/{num_layers} ({time.perf_counter() - tl:.2f}s)", flush=True)

    emit_bf16(ste, "model.norm.weight", "g_final_norm")

    # FeatureExtractorV2 aggregate projections: transpose [out, D=3840, L=49] -> [out, L=49, D=3840]
    # so runtime concatenates per-layer normalized hidden states directly without transpose AND
    # NVFP4 block-16 scales stay within each layer!
    print("[pack-text-enc] Packing V/A aggregate projections (layer-major transpose)...", flush=True)
    for tag, skey in (("v_agg", "video_aggregate_embed"), ("a_agg", "audio_aggregate_embed")):
        _, w = ste.as_f32(f"text_embedding_projection.{skey}.weight")
        _, b = ste.as_f32(f"text_embedding_projection.{skey}.bias")
        out_dim = w.shape[0]
        w_lm = np.ascontiguousarray(w.reshape(out_dim, hidden_size, num_layers + 1).transpose(0, 2, 1)).reshape(
            out_dim, (num_layers + 1) * hidden_size
        )
        emit_nvfp4_arr(w_lm, tag, b)

    # Video & Audio Embeddings1DConnectors (8 blocks each) from transformer checkpoint
    print("[pack-text-enc] Packing 8L Video + 8L Audio 1D Connectors...", flush=True)
    for tag, prefix, n_blk in (
        ("vc", "model.diffusion_model.video_embeddings_connector", v_conn_layers),
        ("ac", "model.diffusion_model.audio_embeddings_connector", a_conn_layers),
    ):
        emit_bf16(stf, f"{prefix}.learnable_registers", f"{tag}.reg")
        for bi in range(n_blk):
            sp = f"{prefix}.transformer_1d_blocks.{bi}"
            dp = f"{tag}{bi}"
            emit_bf16(stf, f"{sp}.attn1.q_norm.weight", f"{dp}.qn")
            emit_bf16(stf, f"{sp}.attn1.k_norm.weight", f"{dp}.kn")
            emit_bf16(stf, f"{sp}.attn1.to_gate_logits.weight", f"{dp}.gw")
            emit_bf16(stf, f"{sp}.attn1.to_gate_logits.bias", f"{dp}.gb")
            emit_nvfp4_lin(stf, f"{sp}.attn1.to_q", f"{dp}.q", with_bias=True)
            emit_nvfp4_lin(stf, f"{sp}.attn1.to_k", f"{dp}.k", with_bias=True)
            emit_nvfp4_lin(stf, f"{sp}.attn1.to_v", f"{dp}.v", with_bias=True)
            emit_nvfp4_lin(stf, f"{sp}.attn1.to_out.0", f"{dp}.o", with_bias=True)
            emit_nvfp4_lin(stf, f"{sp}.ff.net.0.proj", f"{dp}.f0", with_bias=True)
            emit_nvfp4_lin(stf, f"{sp}.ff.net.2", f"{dp}.f2", with_bias=True)

    ste.close()
    stf.close()
    total = writer.finish()
    dt = time.perf_counter() - t0
    print(
        f"[pack-text-enc] wrote {glit_out} ({total / (1024**3):.2f} GiB, "
        f"{len(writer.descs)} tensors) in {dt:.1f}s",
        flush=True,
    )


def pack_prompts_dict(
    transformer_path: Path,
    text_encoder_path: Path,
    prompts_dict: dict[str, str],
    out_path: Path,
) -> None:
    """Encode a `{name: text}` dictionary through Gemma-4-12B + LTX-2.5 connectors -> `.glit`."""
    import torch
    from ltx_core.loader.registry import DummyRegistry
    from ltx_pipelines.utils.blocks import PromptEncoder
    from ltx_pipelines.utils.model_paths import ModelPaths
    from ltx_pipelines.utils.types import OffloadMode

    names = list(prompts_dict.keys())
    texts = [prompts_dict[k] for k in names]

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    dtype = torch.bfloat16
    model_paths = ModelPaths.from_split(
        transformer_path=str(transformer_path),
        text_encoder_path=str(text_encoder_path),
    )
    pe = PromptEncoder(model_paths, dtype, device, registry=DummyRegistry(), offload_mode=OffloadMode.NONE)
    with torch.inference_mode():
        ctxs = pe(texts)

    meta = {"arch": "ltx25_prompts", "names": names, "prompts": prompts_dict}
    writer = StreamingGlitWriter(out_path, MODEL_KIND_VIDEO_DIT, meta, max_tensors=max(256, len(names) * 4))
    for name, ctx in zip(names, ctxs, strict=True):
        v = ctx.video_encoding.squeeze(0).detach().cpu().to(torch.float32).numpy()  # [S_ctx, 4096]
        a = ctx.audio_encoding.squeeze(0).detach().cpu().to(torch.float32).numpy()  # [S_ctx, 2048]
        writer.add(f"{name}.v", DTYPE_BF16, v.shape, f32_to_bf16_bytes(v))
        writer.add(f"{name}.a", DTYPE_BF16, a.shape, f32_to_bf16_bytes(a))
        print(f"  prompt '{name}': v={v.shape} a={a.shape}", flush=True)
    total = writer.finish()
    print(f"[pack-ltx25] wrote {out_path} ({total / (1024**2):.2f} MiB, {len(names)} prompts)", flush=True)


def pack_prompts(transformer_path: Path, text_encoder_path: Path, prompts_json: Path, out_path: Path) -> None:
    """Encode named prompts through Gemma-4-12B + LTX-2.5 connectors -> `prompts_ltx25.glit`."""
    prompts_dict: dict[str, str] = json.loads(prompts_json.read_text())
    pack_prompts_dict(transformer_path, text_encoder_path, prompts_dict, out_path)


def main() -> None:
    ap = argparse.ArgumentParser(description="Glitter LTX-2.5 .glit packer & Gemma-4 prompt encoder")
    sub = ap.add_subparsers(dest="cmd", required=True)

    p_dit = sub.add_parser("dit", help="Pack LTX-2.5 22B transformer into .glit")
    p_dit.add_argument("--ckpt", type=Path, required=True)
    p_dit.add_argument("--out", type=Path, required=True)
    p_dit.add_argument("--precision", choices=["nvfp4", "mxfp8", "bf16"], default="nvfp4")
    p_dit.add_argument("--bf16-last-blocks", type=int, default=0,
                       help="Keep last N transformer blocks in full BF16 (6 = Lightricks official NVFP4 recipe)")
    p_dit.add_argument("--cpu", action="store_true")

    p_te = sub.add_parser("text-enc", help="Pack Gemma-4-12B + LTX-2.5 connectors into staged NVFP4 .glit")
    p_te.add_argument("--transformer", type=Path, required=True)
    p_te.add_argument("--text-encoder", type=Path, required=True)
    p_te.add_argument("--out-dir", type=Path, required=True)
    p_te.add_argument("--cpu", action="store_true")

    p_pr = sub.add_parser("prompts", help="Encode prompts via Gemma-4-12B + LTX-2.5 connectors")
    p_pr.add_argument("--transformer", type=Path, required=True)
    p_pr.add_argument("--text-encoder", type=Path, required=True)
    p_pr.add_argument("--prompts-json", type=Path, required=True)
    p_pr.add_argument("--out", type=Path, required=True)

    p_std = sub.add_parser("standard-prompts", help="Encode canonical Standard Motion Catalog prompts")
    p_std.add_argument("--transformer", type=Path, required=True)
    p_std.add_argument("--text-encoder", type=Path, required=True)
    p_std.add_argument("--extra-json", type=Path, default=None)
    p_std.add_argument("--out", type=Path, required=True)

    p_one = sub.add_parser("encode-one", help="Encode one free-text prompt into a `.glit` for hot injection")
    p_one.add_argument("--transformer", type=Path, required=True)
    p_one.add_argument("--text-encoder", type=Path, required=True)
    p_one.add_argument("--name", type=str, required=True)
    p_one.add_argument("--text", type=str, required=True)
    p_one.add_argument("--out", type=Path, required=True)

    args = ap.parse_args()
    if args.cmd == "dit":
        pack_dit(
            args.ckpt,
            args.out,
            precision=args.precision,
            use_cuda=not args.cpu,
            bf16_last_blocks=args.bf16_last_blocks,
        )
    elif args.cmd == "text-enc":
        pack_text_enc(args.transformer, args.text_encoder, args.out_dir, use_cuda=not args.cpu)
    elif args.cmd == "prompts":
        pack_prompts(args.transformer, args.text_encoder, args.prompts_json, args.out)
    elif args.cmd == "standard-prompts":
        merged = dict(STANDARD_MOTION_PROMPTS)
        if args.extra_json is not None and args.extra_json.is_file():
            merged.update(json.loads(args.extra_json.read_text()))
        pack_prompts_dict(args.transformer, args.text_encoder, merged, args.out)
    elif args.cmd == "encode-one":
        pack_prompts_dict(args.transformer, args.text_encoder, {args.name: args.text}, args.out)


if __name__ == "__main__":
    main()
