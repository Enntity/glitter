#!/usr/bin/env python3
"""On-demand Glitter Bootstrap Portrait Worker (`FLUX.2-klein-4B` / Diffusers).

Invoked transiently by `libglitter_sparkle_flux2.so` at entity creation time and exits
immediately after saving the PNG so 100% of GPU memory returns to Glitter live presence.
"""

from __future__ import annotations

import argparse
from pathlib import Path


def main() -> int:
    ap = argparse.ArgumentParser(description="Glitter on-demand FLUX.2-klein-4B portrait worker")
    ap.add_argument("--prompt", required=True)
    ap.add_argument("--output", type=Path, required=True)
    ap.add_argument("--width", type=int, default=1024)
    ap.add_argument("--height", type=int, default=1024)
    ap.add_argument("--steps", type=int, default=4)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--model", default="black-forest-labs/FLUX.2-klein-4B")
    args = ap.parse_args()

    import torch
    from diffusers import Flux2KleinPipeline

    device = "cuda" if torch.cuda.is_available() else "cpu"
    dtype = torch.bfloat16 if device == "cuda" else torch.float32
    try:
        pipe = Flux2KleinPipeline.from_pretrained(args.model, dtype=dtype, local_files_only=True)
    except Exception:
        pipe = Flux2KleinPipeline.from_pretrained(args.model, dtype=dtype)
    if device == "cuda":
        # On GB10 unified memory, calling `.to("cuda")` directly on file-backed mmap safetensors
        # triggers slow per-page faults (~94 s). Cloning out of mmap first drops transfer to ~3 s.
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

    result = pipe(
        prompt=args.prompt,
        width=args.width,
        height=args.height,
        num_inference_steps=args.steps,
        guidance_scale=1.0,
        generator=gen,
    )
    img = result.images[0].convert("RGB")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    img.save(args.output, format="PNG")
    del pipe
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
