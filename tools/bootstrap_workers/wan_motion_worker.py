#!/usr/bin/env python3
"""On-demand Glitter Bootstrap Bookended Motion Video Worker (`Wan2.2-TI2V-5B`).

Generates a silent closed-mouth bookended (`first_frame == last_frame`) idle or gesture clip
normalized to 720x720 25 fps H.264 with a 4-frame alpha ease onto the anchor frame at both ends
so FlashHead LTX-VAE wander banks loop with zero seam hitch. Exits immediately afterward so
100% of GPU memory returns to Glitter live presence.
"""

from __future__ import annotations

import argparse
import shutil
import subprocess
import tempfile
from pathlib import Path


def normalize_bookended_mp4(raw_mp4: Path, home_png: Path, out_mp4: Path, size: int, fps: int, duration: float) -> None:
    fade = max(0.12, min(0.20, 0.04 * duration))
    fade_out_end = fade
    fade_in_start = max(fade, duration - fade)
    out_mp4.parent.mkdir(parents=True, exist_ok=True)
    if not shutil.which("ffmpeg"):
        shutil.copy2(raw_mp4, out_mp4)
        return
    fc = (
        f"[0:v]scale={size}:{size}:flags=lanczos,fps={fps},format=rgba[v];"
        f"[1:v]scale={size}:{size}:flags=lanczos,loop=-1:size=1:start=0,fps={fps},format=rgba,"
        f"geq=r='r(X,Y)':g='g(X,Y)':b='b(X,Y)':"
        f"a='255*if(lt(T,{fade_out_end:.3f}),1-T/{fade_out_end:.3f},"
        f"if(gt(T,{fade_in_start:.3f}),(T-{fade_in_start:.3f})/{fade:.3f},0))'[anchor];"
        f"[v][anchor]overlay=shortest=1:format=auto,format=yuv420p[out]"
    )
    subprocess.run(
        [
            "ffmpeg", "-y", "-loglevel", "error",
            "-i", str(raw_mp4),
            "-i", str(home_png),
            "-filter_complex", fc,
            "-map", "[out]",
            "-c:v", "libx264", "-crf", "16", "-pix_fmt", "yuv420p", "-movflags", "+faststart",
            str(out_mp4),
        ],
        check=True,
    )


def main() -> int:
    ap = argparse.ArgumentParser(description="Glitter on-demand Wan2.2 bookended motion worker")
    ap.add_argument("--prompt", required=True)
    ap.add_argument("--first-frame", type=Path, required=True)
    ap.add_argument("--last-frame", type=Path, required=True)
    ap.add_argument("--output", type=Path, required=True)
    ap.add_argument("--fps", type=int, default=25)
    ap.add_argument("--duration", type=int, default=5)
    ap.add_argument("--size", type=int, default=720)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--model", default="Wan-AI/Wan2.2-TI2V-5B")
    args = ap.parse_args()

    import torch
    from PIL import Image
    from diffusers import AutoencoderKLWan, WanImageToVideoPipeline
    from diffusers.utils import export_to_video

    device = "cuda" if torch.cuda.is_available() else "cpu"
    dtype = torch.bfloat16 if device == "cuda" else torch.float32
    first_img = Image.open(args.first_frame).convert("RGB").resize((args.size, args.size), Image.LANCZOS)
    last_img = Image.open(args.last_frame).convert("RGB").resize((args.size, args.size), Image.LANCZOS)

    try:
        vae = AutoencoderKLWan.from_pretrained(args.model, subfolder="vae", dtype=torch.float32, local_files_only=True)
        pipe = WanImageToVideoPipeline.from_pretrained(args.model, vae=vae, dtype=dtype, local_files_only=True)
    except Exception:
        vae = AutoencoderKLWan.from_pretrained(args.model, subfolder="vae", dtype=torch.float32)
        pipe = WanImageToVideoPipeline.from_pretrained(args.model, vae=vae, dtype=dtype)
    if device == "cuda":
        for comp in pipe.components.values():
            if isinstance(comp, torch.nn.Module):
                for p in comp.parameters():
                    p.data = p.data.clone().to(device)
                for b in comp.buffers():
                    b.data = b.data.clone().to(device)
    else:
        pipe.to(device)

    gen = torch.Generator(device=device)
    if args.seed:
        gen.manual_seed(args.seed)

    # Wan2.2 expects 4k+1 frames (e.g. 121 frames @ 24fps ~= 5.0s)
    num_frames = max(17, ((args.duration * 24) // 4) * 4 + 1)
    kwargs = dict(
        image=first_img,
        prompt=args.prompt,
        negative_prompt="talking, open mouth, lip movement, camera cut, morphing face, extra hands, text, watermark",
        height=args.size,
        width=args.size,
        num_frames=num_frames,
        guidance_scale=4.0,
        num_inference_steps=20,
        generator=gen,
    )
    if "last_image" in pipe.__call__.__code__.co_varnames:
        kwargs["last_image"] = last_img
    frames = pipe(**kwargs).frames[0]

    with tempfile.TemporaryDirectory() as td:
        raw_mp4 = Path(td) / "raw.mp4"
        export_to_video(frames, str(raw_mp4), fps=24)
        normalize_bookended_mp4(raw_mp4, args.first_frame, args.output, args.size, args.fps, float(args.duration))

    del pipe, vae
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
