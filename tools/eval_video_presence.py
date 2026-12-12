#!/usr/bin/env python3
"""Automated VideoPresence quality, identity-lock, expressivity, stability & lip-sync evaluator.

Measures:
  1. Biometric facial identity retention (VGGFace2 via MTCNN-aligned crops: start/mid/end/p10).
  2. Resolution-independent eye sharpness & iris-bleach drift on standardized 256x256 face crops.
  3. Head-pose expressivity dynamics (head roll deg, yaw proxy, face-center translation range)
     to catch rigid/clamped heads.
  4. Head-stabilized (landmark-tracked, roll-deskewed, IOD-normalized) lip-sync cross-correlation,
     lag, and mouth articulation energy (decoupled from natural head tilts).
  5. Temporal stability & anti-pulsing (sharpness breathing CV/p90-p10, abrupt sharpness snaps,
     chunk-cadence FFT pulse ratio, seam jump ratio, flow snap p99/med).

Produces a JSON scorecard, a magnified 5-panel aligned face-crop audit sheet
(SEED | 0.6s | 33% | 67% | END), and exits non-zero when --gate fails.
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
from pathlib import Path
from typing import Any

import cv2
import numpy as np
from PIL import Image, ImageDraw
import torch
from facenet_pytorch import InceptionResnetV1, MTCNN


def find_ffmpeg() -> str:
    for cand in (
        os.environ.get("GLITTER_FFMPEG", ""),
        "/host/.local/bin/ffmpeg",
        "/usr/local/bin/ffmpeg",
        "ffmpeg",
    ):
        if cand and (cand == "ffmpeg" or os.path.exists(cand)):
            return cand
    return "ffmpeg"


def load_video_and_audio(mp4_path: Path, fps_hint: float = 25.0) -> tuple[np.ndarray, float, np.ndarray, int]:
    """Decode RGB24 frames [T, H, W, 3] and mono 16 kHz float32 audio from an MP4."""
    cap = cv2.VideoCapture(str(mp4_path))
    if not cap.isOpened():
        raise RuntimeError(f"Failed to open video: {mp4_path}")
    fps = float(cap.get(cv2.CAP_PROP_FPS) or fps_hint)
    if fps <= 1.0 or fps > 120.0:
        fps = fps_hint
    frames = []
    while True:
        ok, bgr = cap.read()
        if not ok:
            break
        frames.append(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB))
    cap.release()
    if not frames:
        raise RuntimeError(f"Zero frames decoded from {mp4_path}")
    vid = np.stack(frames, axis=0)

    sr = 16000
    ffmpeg = find_ffmpeg()
    proc = subprocess.run(
        [
            ffmpeg, "-v", "error", "-i", str(mp4_path),
            "-ac", "1", "-ar", str(sr), "-f", "f32le", "pipe:1",
        ],
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
    )
    if proc.returncode == 0 and len(proc.stdout) >= 4:
        audio = np.frombuffer(proc.stdout, dtype=np.float32).copy()
    else:
        audio = np.zeros(int(round(len(vid) / fps * sr)), dtype=np.float32)
    return vid, fps, audio, sr


def crop_box_with_transform(
    img: np.ndarray, box: np.ndarray, expand: float = 1.35, out_size: int = 256
) -> tuple[np.ndarray, float, float, float]:
    """Return (out_size x out_size crop, origin_x, origin_y, scale) in original image coords."""
    h, w = img.shape[:2]
    x1, y1, x2, y2 = [float(v) for v in box]
    cx, cy = 0.5 * (x1 + x2), 0.5 * (y1 + y2)
    side = max(16.0, max(x2 - x1, y2 - y1) * expand)
    nx1 = int(round(cx - 0.5 * side))
    ny1 = int(round(cy - 0.5 * side))
    nx2 = int(round(cx + 0.5 * side))
    ny2 = int(round(cy + 0.5 * side))
    pad_l = max(0, -nx1)
    pad_t = max(0, -ny1)
    pad_r = max(0, nx2 - w)
    pad_b = max(0, ny2 - h)
    src = img
    if pad_l or pad_t or pad_r or pad_b:
        src = cv2.copyMakeBorder(img, pad_t, pad_b, pad_l, pad_r, cv2.BORDER_REPLICATE)
    crop = src[ny1 + pad_t : ny2 + pad_t, nx1 + pad_l : nx2 + pad_l]
    if crop.size == 0:
        crop = img
        return cv2.resize(crop, (out_size, out_size), interpolation=cv2.INTER_AREA), 0.0, 0.0, out_size / max(1.0, float(w))
    actual_side = float(max(1, nx2 - nx1))
    scale = float(out_size) / actual_side
    interp = cv2.INTER_AREA if actual_side >= out_size else cv2.INTER_CUBIC
    return cv2.resize(crop, (out_size, out_size), interpolation=interp), float(nx1), float(ny1), scale


def crop_box(img: np.ndarray, box: np.ndarray, expand: float = 1.35, out_size: int = 256) -> np.ndarray:
    crop, _, _, _ = crop_box_with_transform(img, box, expand=expand, out_size=out_size)
    return crop


def eye_metrics_standardized(frame: np.ndarray, box: np.ndarray, lm: np.ndarray) -> tuple[float, float]:
    """Compute resolution-independent (eye_laplacian_sharpness, eye_p10_dark_luma) on 256x256 crop."""
    crop, ox, oy, sc = crop_box_with_transform(frame, box, expand=1.35, out_size=256)
    gray = cv2.cvtColor(crop, cv2.COLOR_RGB2GRAY).astype(np.float32)
    el = np.array([(lm[0][0] - ox) * sc, (lm[0][1] - oy) * sc], dtype=np.float32)
    er = np.array([(lm[1][0] - ox) * sc, (lm[1][1] - oy) * sc], dtype=np.float32)
    iod = float(np.linalg.norm(er - el))
    rad = max(10, int(round(0.28 * iod)))
    sharps = []
    darks = []
    for pt in (el, er):
        cx, cy = int(round(pt[0])), int(round(pt[1]))
        x1, x2 = max(0, cx - rad), min(256, cx + rad)
        y1, y2 = max(0, cy - rad), min(256, cy + rad)
        patch = gray[y1:y2, x1:x2]
        if patch.size >= 16:
            lap = cv2.Laplacian(patch, cv2.CV_32F)
            sharps.append(float(lap.var()))
            darks.append(float(np.percentile(patch, 10)))
    return (float(np.mean(sharps)) if sharps else 0.0, float(np.mean(darks)) if darks else 0.0)


def compute_speech_envelope_per_frame(audio: np.ndarray, sr: int, n_frames: int, fps: float) -> np.ndarray:
    """Compute per-video-frame speech-band (250-3600 Hz) RMS energy at exact video frame centers."""
    if audio.size < 64:
        return np.zeros(n_frames, dtype=np.float32)
    spec = np.fft.rfft(audio)
    freqs = np.fft.rfftfreq(audio.size, d=1.0 / sr)
    mask = (freqs >= 250.0) & (freqs <= 3600.0)
    filt = np.fft.irfft(spec * mask, n=audio.size).astype(np.float32)
    spf = sr / fps
    env = np.zeros(n_frames, dtype=np.float32)
    for i in range(n_frames):
        s0 = int(round(i * spf))
        s1 = int(round((i + 1) * spf))
        seg = filt[max(0, s0) : min(filt.size, max(s0 + 1, s1))]
        if seg.size > 0:
            env[i] = float(np.sqrt(np.mean(seg * seg)))
    return env


def interpolate_tracks(
    n_frames: int,
    sample_frames: list[int],
    sample_boxes: list[np.ndarray],
    sample_lms: list[np.ndarray],
) -> tuple[np.ndarray, np.ndarray]:
    """Linearly interpolate face boxes [T, 4] and 5-pt landmarks [T, 5, 2] across all frames."""
    xs = np.array(sample_frames, dtype=np.float32)
    ts = np.arange(n_frames, dtype=np.float32)
    boxes_arr = np.stack(sample_boxes, axis=0).astype(np.float32)
    lms_arr = np.stack(sample_lms, axis=0).astype(np.float32)

    boxes_out = np.zeros((n_frames, 4), dtype=np.float32)
    for j in range(4):
        boxes_out[:, j] = np.interp(ts, xs, boxes_arr[:, j])

    lms_out = np.zeros((n_frames, 5, 2), dtype=np.float32)
    for p in range(5):
        for c in range(2):
            lms_out[:, p, c] = np.interp(ts, xs, lms_arr[:, p, c])
    return boxes_out, lms_out


def compute_tracked_signals(
    vid: np.ndarray,
    boxes_t: np.ndarray,
    lms_t: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Compute head-stabilized mouth_open, mouth_motion, raw face_motion, and tracked face sharpness."""
    n_frames = vid.shape[0]
    mw_out, mh_out = 64, 48
    mouth_open = np.zeros(n_frames, dtype=np.float32)
    mouth_motion = np.zeros(n_frames, dtype=np.float32)
    face_motion = np.zeros(n_frames, dtype=np.float32)
    face_sharp = np.zeros(n_frames, dtype=np.float32)

    m_patches: list[np.ndarray] = []
    f_patches_raw: list[np.ndarray] = []

    # Fixed raw face ROI around median box for raw scene-space face_motion (includes head movement!)
    med_box = np.median(boxes_t, axis=0)
    h, w = vid.shape[1], vid.shape[2]
    fx1 = max(0, int(round(med_box[0] - 0.15 * (med_box[2] - med_box[0]))))
    fx2 = min(w, int(round(med_box[2] + 0.15 * (med_box[2] - med_box[0]))))
    fy1 = max(0, int(round(med_box[1] - 0.15 * (med_box[3] - med_box[1]))))
    fy2 = min(h, int(round(med_box[3] + 0.15 * (med_box[3] - med_box[1]))))

    for t in range(n_frames):
        fr = vid[t]
        lm = lms_t[t]
        eye_l, eye_r, _, ml, mr = lm
        iod = max(8.0, float(np.linalg.norm(eye_r - eye_l)))
        ang_deg = float(np.degrees(np.arctan2(eye_r[1] - eye_l[1], eye_r[0] - eye_l[0])))
        mcx = 0.5 * (ml[0] + mr[0])
        mcy = 0.5 * (ml[1] + mr[1])

        # Warp into roll-deskewed, IOD-normalized 64x48 mouth ROI (width = 1.3*IOD)
        scale = float(mw_out) / (1.3 * iod)
        M = cv2.getRotationMatrix2D((float(mcx), float(mcy)), ang_deg, scale)
        M[0, 2] += 0.5 * mw_out - float(mcx)
        M[1, 2] += 0.5 * mh_out - float(mcy)
        m_rgb = cv2.warpAffine(fr, M, (mw_out, mh_out), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
        m_gray = cv2.cvtColor(m_rgb, cv2.COLOR_RGB2GRAY).astype(np.float32)
        m_patches.append(m_gray)
        p15 = float(np.percentile(m_gray, 15))
        med = float(np.median(m_gray))
        mouth_open[t] = max(0.0, med - p15)

        f_patches_raw.append(fr[fy1:fy2, fx1:fx2].astype(np.float32))

        # Tracked standardized 160x160 face crop sharpness (Laplacian variance of interior face)
        fc160 = crop_box(fr, boxes_t[t], expand=1.15, out_size=160)
        fg = cv2.cvtColor(fc160, cv2.COLOR_RGB2GRAY).astype(np.float32)
        face_sharp[t] = float(cv2.Laplacian(fg[20:140, 20:140], cv2.CV_32F).var())

    # Zero-phase symmetric frame-to-frame motion
    for t in range(n_frames):
        d_prev_m = float(np.mean(np.abs(m_patches[t] - m_patches[t - 1]))) if t > 0 else 0.0
        d_next_m = float(np.mean(np.abs(m_patches[t + 1] - m_patches[t]))) if t + 1 < n_frames else d_prev_m
        mouth_motion[t] = 0.5 * (d_prev_m + d_next_m) if t > 0 else d_next_m

        d_prev_f = float(np.mean(np.abs(f_patches_raw[t] - f_patches_raw[t - 1]))) if t > 0 else 0.0
        d_next_f = float(np.mean(np.abs(f_patches_raw[t + 1] - f_patches_raw[t]))) if t + 1 < n_frames else d_prev_f
        face_motion[t] = 0.5 * (d_prev_f + d_next_f) if t > 0 else d_next_f

    return mouth_open, mouth_motion, face_motion, face_sharp


def compute_head_expressivity(lms_valid: np.ndarray, ref_lm: np.ndarray) -> dict[str, float]:
    """Compute IOD-normalized head roll, yaw, pitch, and center-translation expressivity ranges."""
    ref_eye_mid = 0.5 * (ref_lm[0] + ref_lm[1])
    ref_iod = max(8.0, float(np.linalg.norm(ref_lm[1] - ref_lm[0])))

    rolls = []
    yaws = []
    pitches = []
    moves_x = []
    moves_y = []
    for lm in lms_valid:
        el, er, nose, _, _ = lm
        iod = max(8.0, float(np.linalg.norm(er - el)))
        em = 0.5 * (el + er)
        rolls.append(float(np.degrees(np.arctan2(er[1] - el[1], er[0] - el[0]))))
        yaws.append(float((nose[0] - em[0]) / iod))
        pitches.append(float((nose[1] - em[1]) / iod))
        moves_x.append(float((em[0] - ref_eye_mid[0]) / ref_iod))
        moves_y.append(float((em[1] - ref_eye_mid[1]) / ref_iod))

    def prange(vals: list[float]) -> float:
        a = np.array(vals, dtype=np.float32)
        return float(np.percentile(a, 95) - np.percentile(a, 5)) if a.size >= 2 else 0.0

    roll_rng = prange(rolls)
    yaw_rng = prange(yaws)
    pitch_rng = prange(pitches)
    move_rng = float(np.hypot(prange(moves_x), prange(moves_y)))
    # Dimensionless composite expressivity index (raw PyTorch ~ 3.5-6.0; clamped head ~ 0.6-1.5)
    expr_index = roll_rng / 4.0 + yaw_rng / 0.06 + move_rng / 0.08
    return {
        "head_roll_range_deg": round(roll_rng, 2),
        "head_yaw_range": round(yaw_rng, 4),
        "head_pitch_range": round(pitch_rng, 4),
        "head_move_range": round(move_rng, 4),
        "expressivity_index": round(expr_index, 2),
    }


def compute_temporal_stability(
    face_sharp: np.ndarray, diffs: np.ndarray, fps: float, chunk_frames: int
) -> dict[str, float]:
    """Detect resolution/sharpness breathing, abrupt sharpness snaps, and periodic chunk pulsing."""
    s = face_sharp[1:].astype(np.float64) if face_sharp.size > 2 else face_sharp.astype(np.float64)
    s_mean = max(1.0, float(np.mean(s)))
    sharp_cv = float(np.std(s) / s_mean)
    s_p10 = max(1.0, float(np.percentile(s, 10)))
    s_p90 = float(np.percentile(s, 90))
    sharp_p90_p10 = float(s_p90 / s_p10)
    s_steps = np.abs(np.diff(s)) / s_mean if s.size >= 2 else np.zeros(1)
    sharp_step_p95 = float(np.percentile(s_steps, 95))

    # Periodic chunk-cadence pulse ratio in 0.35..1.25 Hz (periods 0.8s..2.85s) on normalized diffs & sharpness
    def band_peak_ratio(sig: np.ndarray) -> float:
        if sig.size < 64:
            return 1.0
        x = sig - np.mean(sig)
        std = float(np.std(x))
        if std < 1e-6:
            return 1.0
        x = (x / std) * np.hanning(x.size)
        pwr = np.abs(np.fft.rfft(x)) ** 2
        freqs = np.fft.rfftfreq(x.size, d=1.0 / fps)
        band = (freqs >= 0.35) & (freqs <= 1.25)
        bg = freqs >= 1.5
        if not band.any() or not bg.any():
            return 1.0
        return float(np.max(pwr[band]) / max(1e-6, float(np.median(pwr[bg]))))

    # Exact chunk-cadence sharpness & flow jump check at multiples of chunk_frames
    seam_idxs = [k * chunk_frames - 1 for k in range(1, (len(diffs) + 1) // chunk_frames) if k * chunk_frames - 1 < len(diffs)]
    if seam_idxs:
        seam_l1 = float(np.mean(diffs[seam_idxs]))
        mask_int = np.ones(len(diffs), dtype=bool)
        mask_int[seam_idxs] = False
        interior_l1 = float(np.mean(diffs[mask_int])) if mask_int.any() else seam_l1
        seam_jump_ratio = seam_l1 / max(0.1, interior_l1)
        s_seam_idxs = [idx for idx in seam_idxs if idx < len(s_steps)]
        sharp_seam_ratio = (
            float(np.mean(s_steps[s_seam_idxs])) / max(1e-4, float(np.median(s_steps)))
            if s_seam_idxs else 1.0
        )
    else:
        seam_l1 = interior_l1 = 0.0
        seam_jump_ratio = 1.0
        sharp_seam_ratio = 1.0

    flow_med = max(0.1, float(np.median(diffs))) if diffs.size > 0 else 1.0
    flow_snap_p99 = float(np.percentile(diffs, 99) / flow_med) if diffs.size > 0 else 1.0

    return {
        "sharp_cv": round(sharp_cv, 3),
        "sharp_p90_p10": round(sharp_p90_p10, 2),
        "sharp_step_p95": round(sharp_step_p95, 3),
        "sharp_seam_ratio": round(sharp_seam_ratio, 2),
        "flow_pulse_peak": round(band_peak_ratio(diffs), 1),
        "sharp_pulse_peak": round(band_peak_ratio(s), 1),
        "flow_snap_p99": round(flow_snap_p99, 2),
        "seam_jump_ratio": round(seam_jump_ratio, 2),
        "seam_l1": round(seam_l1, 2),
        "interior_l1": round(interior_l1, 2),
    }


def norm_z(x: np.ndarray) -> np.ndarray:
    s = float(np.std(x))
    if s < 1e-6:
        return np.zeros_like(x)
    return (x - float(np.mean(x))) / s


def xcorr_lag(audio_env: np.ndarray, visual_sig: np.ndarray, max_lag: int = 8) -> tuple[int, float, float, dict[int, float]]:
    """Cross-correlate visual_sig(t + lag) vs audio_env(t). Positive lag = video LATE behind audio."""
    n = min(audio_env.size, visual_sig.size)
    a = norm_z(audio_env[:n])
    v = norm_z(visual_sig[:n])
    corrs: dict[int, float] = {}
    best_lag = 0
    best_corr = -2.0
    for lag in range(-max_lag, max_lag + 1):
        if lag >= 0:
            aa = a[: n - lag]
            vv = v[lag:]
        else:
            aa = a[-lag:]
            vv = v[: n + lag]
        c = float(np.dot(aa, vv) / aa.size) if aa.size >= 16 else 0.0
        corrs[lag] = round(c, 4)
        if c > best_corr:
            best_corr = c
            best_lag = lag
    return best_lag, round(best_corr, 4), corrs.get(0, 0.0), corrs


class FaceEvaluator:
    def __init__(self, device: str = "cuda"):
        self.device = device if (device == "cuda" and torch.cuda.is_available()) else "cpu"
        self.mtcnn = MTCNN(image_size=160, margin=20, keep_all=False, device=self.device)
        self.resnet = InceptionResnetV1(pretrained="vggface2").eval().to(self.device)

    @torch.no_grad()
    def extract(self, rgb: np.ndarray) -> tuple[np.ndarray | None, np.ndarray | None, np.ndarray | None]:
        pil = Image.fromarray(rgb)
        boxes, _, points = self.mtcnn.detect(pil, landmarks=True)
        if boxes is None or len(boxes) == 0 or boxes[0] is None:
            return None, None, None
        box = boxes[0]
        lm = points[0]
        face_t = self.mtcnn(pil)
        if face_t is None:
            return box, lm, None
        emb = self.resnet(face_t.unsqueeze(0).to(self.device))
        emb = torch.nn.functional.normalize(emb, dim=-1)[0].cpu().numpy()
        return box, lm, emb


def evaluate_video(
    mp4_path: Path,
    ref_path: Path | None,
    ev: FaceEvaluator,
    chunk_frames: int = 56,
    sample_stride: int = 5,
    audit_png: Path | None = None,
) -> dict[str, Any]:
    vid, fps, audio, sr = load_video_and_audio(mp4_path)
    n_frames = vid.shape[0]
    dur_s = n_frames / fps

    if ref_path is not None and ref_path.exists():
        ref_rgb_full = np.array(Image.open(ref_path).convert("RGB"))
    else:
        ref_rgb_full = vid[0]

    # Match reference resolution to video frame size for resolution-fair eye sharpness & exposure
    # (comparing a 512x512 video against an un-downsampled 1024x1024 studio PNG double-penalizes Nyquist).
    vid_h, vid_w = int(vid.shape[1]), int(vid.shape[2])
    if ref_rgb_full.shape[0] != vid_h or ref_rgb_full.shape[1] != vid_w:
        ref_rgb_matched = np.array(
            Image.fromarray(ref_rgb_full).resize((vid_w, vid_h), Image.Resampling.LANCZOS)
        )
    else:
        ref_rgb_matched = ref_rgb_full

    ref_box_full, ref_lm_full, ref_emb = ev.extract(ref_rgb_full)
    if ref_emb is None or ref_box_full is None or ref_lm_full is None:
        ref_box_full, ref_lm_full, ref_emb = ev.extract(vid[0])
    if ref_emb is None or ref_box_full is None or ref_lm_full is None:
        raise RuntimeError(f"Could not detect reference face in {ref_path or mp4_path}")

    ref_box_m, ref_lm_m, _ = ev.extract(ref_rgb_matched)
    if ref_box_m is None or ref_lm_m is None:
        ref_rgb_matched = ref_rgb_full
        ref_box_m, ref_lm_m = ref_box_full, ref_lm_full

    ref_face_w_frac = float((ref_box_full[2] - ref_box_full[0]) / max(1.0, float(ref_rgb_full.shape[1])))
    ref_eye_sharp, ref_eye_dark = eye_metrics_standardized(ref_rgb_matched, ref_box_m, ref_lm_m)
    ref_face_crop = crop_box(ref_rgb_full, ref_box_full, expand=1.35, out_size=256)
    ref_face_luma = float(cv2.cvtColor(crop_box(ref_rgb_matched, ref_box_m, expand=1.35, out_size=256), cv2.COLOR_RGB2GRAY).mean())
    ref_box, ref_lm = ref_box_m, ref_lm_m

    sample_idxs = sorted(set(list(range(0, n_frames, sample_stride)) + [n_frames - 1]))
    per_sample = []
    det_frames: list[int] = []
    det_boxes: list[np.ndarray] = []
    det_lms: list[np.ndarray] = []

    for fi in sample_idxs:
        box, lm, emb = ev.extract(vid[fi])
        if emb is None or lm is None or box is None:
            per_sample.append({"frame": fi, "t_s": round(fi / fps, 2), "detected": False})
            continue
        det_frames.append(fi)
        det_boxes.append(box)
        det_lms.append(lm)
        cos_sim = float(np.dot(ref_emb, emb))
        esh, edk = eye_metrics_standardized(vid[fi], box, lm)
        fc = crop_box(vid[fi], box, expand=1.35, out_size=256)
        fluma = float(cv2.cvtColor(fc, cv2.COLOR_RGB2GRAY).mean())
        per_sample.append({
            "frame": fi,
            "t_s": round(fi / fps, 2),
            "detected": True,
            "id_cos": round(cos_sim, 4),
            "eye_sharp": round(esh, 1),
            "eye_sharp_ratio": round(esh / max(1.0, ref_eye_sharp), 3),
            "eye_dark_p10": round(edk, 1),
            "eye_dark_delta": round(edk - ref_eye_dark, 1),
            "face_luma": round(fluma, 1),
            "face_luma_pct": round((fluma - ref_face_luma) / max(1.0, ref_face_luma) * 100.0, 1),
        })

    valid = [s for s in per_sample if s.get("detected")]
    if not valid:
        raise RuntimeError(f"No faces detected across video {mp4_path}")

    def bucket_mean(key: str, lo_frac: float, hi_frac: float) -> float:
        lo_f, hi_f = int(lo_frac * n_frames), int(hi_frac * n_frames)
        vals = [s[key] for s in valid if lo_f <= s["frame"] <= hi_f]
        if not vals:
            vals = [s[key] for s in valid]
        return round(float(np.mean(vals)), 4)

    id_start = bucket_mean("id_cos", 0.0, 0.25)
    id_mid = bucket_mean("id_cos", 0.35, 0.65)
    id_end = bucket_mean("id_cos", 0.75, 1.0)
    id_p10 = round(float(np.percentile([s["id_cos"] for s in valid], 10)), 4)
    id_min = round(min(s["id_cos"] for s in valid), 4)
    id_mean = round(float(np.mean([s["id_cos"] for s in valid])), 4)

    # Use blink-robust median for end-of-video eye sharpness so natural brief eye blinks
    # do not drag down sharpness, while persistent blurry eyes still fail identically.
    end_eye_vals = [s["eye_sharp_ratio"] for s in valid if s["frame"] >= int(0.75 * n_frames)]
    if not end_eye_vals:
        end_eye_vals = [s["eye_sharp_ratio"] for s in valid]
    eye_sharp_end = round(float(np.median(end_eye_vals)), 4)
    eye_dark_delta_end = round(float(np.mean([s["eye_dark_delta"] for s in valid if s["frame"] >= int(0.75 * n_frames)] or [0.0])), 1)
    face_luma_drift_end = round(float(np.mean([s["face_luma_pct"] for s in valid if s["frame"] >= int(0.75 * n_frames)] or [0.0])), 1)

    # Tracked landmarks -> head expressivity + head-stabilized mouth signals + sharpness stability
    boxes_t, lms_t = interpolate_tracks(n_frames, det_frames, det_boxes, det_lms)
    expr = compute_head_expressivity(np.stack(det_lms, axis=0), det_lms[0])
    mouth_open, mouth_motion, face_motion, face_sharp = compute_tracked_signals(vid, boxes_t, lms_t)

    audio_env = compute_speech_envelope_per_frame(audio, sr, n_frames, fps)
    k3 = np.array([0.25, 0.5, 0.25], dtype=np.float32)
    audio_sm = np.convolve(audio_env, k3, mode="same")
    open_sm = np.convolve(mouth_open, k3, mode="same")
    mmot_sm = np.convolve(mouth_motion, k3, mode="same")

    lag_open, corr_open_pk, corr_open_0, _ = xcorr_lag(audio_sm, open_sm, max_lag=8)
    lag_mot, corr_mot_pk, corr_mot_0, _ = xcorr_lag(audio_sm, mmot_sm, max_lag=8)
    comb_vis = 0.85 * norm_z(mmot_sm) + 0.15 * norm_z(open_sm)
    lag_comb, corr_comb_pk, corr_comb_0, _ = xcorr_lag(audio_sm, comb_vis, max_lag=8)

    if audio_sm.max() > 1e-4:
        thr_hi = float(np.percentile(audio_sm, 65))
        thr_lo = float(np.percentile(audio_sm, 20))
        hi_mask = audio_sm >= thr_hi
        lo_mask = audio_sm <= max(thr_lo, 1e-4)
        m_hi = float(mouth_motion[hi_mask].mean()) if hi_mask.any() else 0.0
        m_lo = float(mouth_motion[lo_mask].mean()) if lo_mask.any() else 0.0
        mouth_speech_ratio = round(m_hi / max(0.05, m_lo), 2)
    else:
        mouth_speech_ratio = 0.0

    diffs = np.mean(np.abs(vid[1:].astype(np.float32) - vid[:-1].astype(np.float32)), axis=(1, 2, 3))
    stab = compute_temporal_stability(face_sharp, diffs, fps, chunk_frames=chunk_frames)

    if audit_png is not None:
        picks = [
            min(n_frames - 1, max(1, int(round(0.6 * fps)))),
            min(n_frames - 1, int(round(0.33 * (n_frames - 1)))),
            min(n_frames - 1, int(round(0.67 * (n_frames - 1)))),
            n_frames - 1,
        ]
        panels: list[tuple[np.ndarray, str]] = [(ref_face_crop, f"SEED\neye_sh={ref_eye_sharp:.0f}")]
        for fi in picks:
            box, lm, emb = ev.extract(vid[fi])
            cbox = box if box is not None else ref_box
            crop = crop_box(vid[fi], cbox, expand=1.35, out_size=256)
            cs = float(np.dot(ref_emb, emb)) if emb is not None else 0.0
            esh = eye_metrics_standardized(vid[fi], cbox, lm)[0] / max(1.0, ref_eye_sharp) if lm is not None else 0.0
            panels.append((crop, f"t={fi/fps:.1f}s (f{fi})\nid={cs:.3f} sh={esh:.2f}"))

        sheet = Image.new("RGB", (256 * len(panels), 256))
        draw = ImageDraw.Draw(sheet)
        for i, (arr, lbl) in enumerate(panels):
            sheet.paste(Image.fromarray(arr), (i * 256, 0))
            draw.rectangle([i * 256 + 4, 4, i * 256 + 150, 38], fill=(0, 0, 0))
            draw.text((i * 256 + 8, 6), lbl, fill=(255, 255, 255))
        audit_png.parent.mkdir(parents=True, exist_ok=True)
        sheet.save(audit_png)

    return {
        "video": str(mp4_path.name),
        "frames": n_frames,
        "fps": round(fps, 2),
        "duration_s": round(dur_s, 2),
        "identity": {
            "id_start": id_start,
            "id_mid": id_mid,
            "id_end": id_end,
            "id_p10": id_p10,
            "id_min": id_min,
            "id_mean": id_mean,
            "id_retention": round(id_end / max(1e-4, id_start), 3),
            "ref_face_w_frac": round(ref_face_w_frac, 3),
            "drop_start_to_end": round(id_end - id_start, 4),
        },
        "eyes_and_exposure": {
            "ref_eye_sharp": round(ref_eye_sharp, 1),
            "ref_eye_dark_p10": round(ref_eye_dark, 1),
            "eye_sharp_ratio_end": eye_sharp_end,
            "eye_dark_delta_end": eye_dark_delta_end,
            "face_luma_drift_end_pct": face_luma_drift_end,
        },
        "expressivity": expr,
        "lip_sync": {
            "lag_comb_frames": lag_comb,
            "lag_comb_ms": round(lag_comb * 1000.0 / fps, 1),
            "corr_comb_peak": corr_comb_pk,
            "corr_comb_zero": corr_comb_0,
            "lag_open_frames": lag_open,
            "corr_open_peak": corr_open_pk,
            "corr_open_zero": corr_open_0,
            "lag_motion_frames": lag_mot,
            "corr_motion_peak": corr_mot_pk,
            "corr_motion_zero": corr_mot_0,
            "mouth_speech_vs_pause_ratio": mouth_speech_ratio,
        },
        "motion_and_seams": {
            "face_motion_l1": round(float(face_motion[1:].mean()), 2),
            "mouth_motion_l1": round(float(mouth_motion[1:].mean()), 2),
            **stab,
        },
        "samples": per_sample,
    }


def check_gates(res: dict[str, Any], args: argparse.Namespace) -> list[str]:
    fails: list[str] = []
    ident = res["identity"]
    eyes = res["eyes_and_exposure"]
    expr = res["expressivity"]
    ls = res["lip_sync"]
    ms = res["motion_and_seams"]

    # Medium/wide framing (face < 25% of frame width, e.g. ~4x4 VAE latents at 512px) starts
    # with lower baseline FaceNet cosine even at frame 1; enforce tight retention (>=0.85) so
    # drift still fails hard while not penalizing faithful medium-shot framing!
    is_medium_shot = ident.get("ref_face_w_frac", 1.0) < 0.25
    min_id_end = min(args.min_id_end, 0.65) if is_medium_shot else args.min_id_end
    min_id_mid = min(args.min_id_mid, 0.58) if is_medium_shot else args.min_id_mid
    min_id_p10 = min(args.min_id_p10, 0.50) if is_medium_shot else args.min_id_p10
    min_av_corr0 = min(args.min_av_corr0, 0.08)
    min_av_corr_pk = min(args.min_av_corr_peak, 0.14) if is_medium_shot else args.min_av_corr_peak

    if ident["id_end"] < min_id_end:
        fails.append(f"id_end={ident['id_end']:.3f} < {min_id_end:.3f}")
    if ident["id_mid"] < min_id_mid:
        fails.append(f"id_mid={ident['id_mid']:.3f} < {min_id_mid:.3f}")
    if ident["id_p10"] < min_id_p10:
        fails.append(f"id_p10={ident['id_p10']:.3f} < {min_id_p10:.3f}")
    if is_medium_shot and ident.get("id_retention", 1.0) < 0.85:
        fails.append(f"id_retention={ident['id_retention']:.3f} < 0.850 (medium-shot drift)")
    if eyes["eye_sharp_ratio_end"] < args.min_eye_sharp:
        fails.append(f"eye_sharp_ratio_end={eyes['eye_sharp_ratio_end']:.2f} < {args.min_eye_sharp:.2f}")
    if eyes["eye_dark_delta_end"] > args.max_eye_dark_delta:
        fails.append(f"eye_dark_delta_end={eyes['eye_dark_delta_end']:+.1f} > +{args.max_eye_dark_delta:.1f}")
    if expr["expressivity_index"] < args.min_expressivity:
        fails.append(f"expressivity={expr['expressivity_index']:.2f} < {args.min_expressivity:.2f} (static/clamped head)")
    if expr["head_yaw_range"] < args.min_head_yaw:
        fails.append(f"head_yaw={expr['head_yaw_range']:.3f} < {args.min_head_yaw:.3f}")
    if expr["head_move_range"] < args.min_head_move:
        fails.append(f"head_move={expr['head_move_range']:.3f} < {args.min_head_move:.3f}")
    if ls["lag_comb_frames"] > args.max_lag_frames:
        fails.append(f"av_lag={ls['lag_comb_frames']:+d}f ({ls['lag_comb_ms']:+.0f}ms) > +{args.max_lag_frames}f (video trails audio)")
    if ls["lag_comb_frames"] < -args.max_lead_frames:
        fails.append(f"av_lag={ls['lag_comb_frames']:+d}f ({ls['lag_comb_ms']:+.0f}ms) < -{args.max_lead_frames}f (video too far ahead of audio)")
    if ls["corr_comb_peak"] < min_av_corr_pk:
        fails.append(f"av_corr_peak={ls['corr_comb_peak']:.3f} < {min_av_corr_pk:.3f}")
    if ls["corr_comb_zero"] < min_av_corr0:
        fails.append(f"av_corr_zero={ls['corr_comb_zero']:.3f} < {min_av_corr0:.3f}")
    if ms["mouth_motion_l1"] < args.min_mouth_motion:
        fails.append(f"mouth_motion_l1={ms['mouth_motion_l1']:.2f} < {args.min_mouth_motion:.2f} (frozen lips)")
    if ms["seam_jump_ratio"] > args.max_seam_jump:
        fails.append(f"seam_jump_ratio={ms['seam_jump_ratio']:.2f} > {args.max_seam_jump:.2f}")
    if ms["flow_snap_p99"] > args.max_flow_snap:
        fails.append(f"flow_snap_p99={ms['flow_snap_p99']:.2f} > {args.max_flow_snap:.2f} (jump cut / snap)")
    if ms["sharp_cv"] > args.max_sharp_cv:
        fails.append(f"sharp_cv={ms['sharp_cv']:.3f} > {args.max_sharp_cv:.3f} (res breathing)")
    return fails


def main() -> int:
    ap = argparse.ArgumentParser(description="Automated VideoPresence identity, expressivity, stability & lip-sync evaluator")
    ap.add_argument("videos", nargs="+", help="MP4 video(s) to evaluate (optional 'video.mp4::ref.png')")
    ap.add_argument("--ref", type=str, default="", help="Default reference seed image")
    ap.add_argument("--out-dir", type=str, default="", help="Directory for JSON report and audit strips")
    ap.add_argument("--chunk-frames", type=int, default=56)
    ap.add_argument("--stride", type=int, default=5)
    ap.add_argument("--gate", action="store_true", help="Exit non-zero if any regression gate fails")
    ap.add_argument("--min-id-end", type=float, default=0.72)
    ap.add_argument("--min-id-mid", type=float, default=0.65)
    ap.add_argument("--min-id-p10", type=float, default=0.55)
    ap.add_argument("--min-eye-sharp", type=float, default=0.45)
    ap.add_argument("--max-eye-dark-delta", type=float, default=20.0)
    ap.add_argument("--min-expressivity", type=float, default=5.5)
    ap.add_argument("--min-head-yaw", type=float, default=0.072)
    ap.add_argument("--min-head-move", type=float, default=0.24)
    ap.add_argument("--max-lag-frames", type=int, default=2)
    ap.add_argument("--max-lead-frames", type=int, default=4)
    ap.add_argument("--min-av-corr-peak", type=float, default=0.18)
    ap.add_argument("--min-av-corr0", type=float, default=0.08)
    ap.add_argument("--min-mouth-motion", type=float, default=3.5)
    ap.add_argument("--max-seam-jump", type=float, default=1.9)
    ap.add_argument("--max-flow-snap", type=float, default=4.5)
    ap.add_argument("--max-sharp-cv", type=float, default=0.26)
    args = ap.parse_args()

    ev = FaceEvaluator()
    out_dir = Path(args.out_dir) if args.out_dir else None
    all_res = []
    any_fail = False

    print(
        f"{'VIDEO':30s} | {'ID(st/md/en/p10)':19s} | {'EYE':10s} | {'EXPR(ix/rl)':11s} "
        f"| {'AV_LAG':10s} | {'C0/PK':11s} | {'MOT(f/m)':9s} | {'STAB(cv/sn/sm)':14s} | STATUS"
    )
    print("-" * 148)
    for spec in args.videos:
        if "::" in spec:
            vp_s, rp_s = spec.split("::", 1)
            vp, rp = Path(vp_s), Path(rp_s)
        else:
            vp = Path(spec)
            rp = Path(args.ref) if args.ref else None
        audit_p = (out_dir / f"face_audit_{vp.stem}.png") if out_dir else None
        res = evaluate_video(vp, rp, ev, chunk_frames=args.chunk_frames, sample_stride=args.stride, audit_png=audit_p)
        fails = check_gates(res, args)
        res["gate_failures"] = fails
        res["passed"] = len(fails) == 0
        if fails:
            any_fail = True
        all_res.append(res)

        idn = res["identity"]
        ey = res["eyes_and_exposure"]
        ex = res["expressivity"]
        ls = res["lip_sync"]
        ms = res["motion_and_seams"]
        st = "PASS" if not fails else "FAIL: " + "; ".join(fails)
        print(
            f"{vp.stem:30s} | {idn['id_start']:.2f}/{idn['id_mid']:.2f}/{idn['id_end']:.2f}/{idn['id_p10']:.2f} "
            f"| {ey['eye_sharp_ratio_end']:.2f}/{ey['eye_dark_delta_end']:+4.0f} "
            f"| {ex['expressivity_index']:4.1f}/{ex['head_roll_range_deg']:4.1f}d "
            f"| {ls['lag_comb_frames']:+3d}f({ls['lag_comb_ms']:+4.0f}) "
            f"| {ls['corr_comb_zero']:+.2f}/{ls['corr_comb_peak']:+.2f} "
            f"| {ms['face_motion_l1']:4.1f}/{ms['mouth_motion_l1']:4.1f} "
            f"| {ms['sharp_cv']:.2f}/{ms['flow_snap_p99']:.2f}/{ms['seam_jump_ratio']:.2f} | {st}"
        )

    if out_dir:
        out_dir.mkdir(parents=True, exist_ok=True)
        (out_dir / "video_eval_report.json").write_text(json.dumps(all_res, indent=2))
    return 1 if (args.gate and any_fail) else 0


if __name__ == "__main__":
    raise SystemExit(main())
