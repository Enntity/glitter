#!/usr/bin/env python3
"""Create portable Glitter `.sparkle` packs for on-demand bootstrap models & embeddings:
  - `qwen3-embedding-4b.sparkle` (co-resident single-box memory embeddings)
  - `flux2-klein-4b.sparkle`     (on-demand portrait image generation at entity creation)
  - `wan22-ti2v-5b.sparkle`      (on-demand bookended motion clip generation at entity creation)
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
from pathlib import Path


def rel(from_dir: Path, target: Path) -> str:
    return os.path.relpath(target.resolve(), start=from_dir.resolve())


def write_pack(pack_dir: Path, manifest: dict) -> Path:
    pack_dir.mkdir(parents=True, exist_ok=True)
    out = pack_dir / "sparkle.json"
    out.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    return out


def main() -> int:
    ap = argparse.ArgumentParser(description="Create Glitter bootstrap & embedding .sparkle packs")
    ap.add_argument("--out-dir", type=Path, required=True, help="Output directory for *.sparkle packs")
    ap.add_argument("--python", default="python3", help="Python binary with diffusers/torch for bootstrap workers")
    ap.add_argument("--flux2-model", default="black-forest-labs/FLUX.2-klein-4B")
    ap.add_argument("--wan-model", default="Wan-AI/Wan2.2-TI2V-5B")
    ap.add_argument("--embed-glit", type=Path, default=None, help="Optional packed qwen3_embedding .glit file")
    ap.add_argument("--embed-tokenizer", type=Path, default=None, help="Optional Qwen3-Embedding tokenizer.json")
    ap.add_argument("--embed-name", default="qwen3-embedding-4b")
    args = ap.parse_args()

    out_dir = args.out_dir.resolve()
    workers_src = Path(__file__).resolve().parent

    # 1. FLUX.2-klein-4B on-demand portrait Sparkle
    flux_dir = out_dir / "flux2-klein-4b.sparkle"
    flux_dir.mkdir(parents=True, exist_ok=True)
    shutil.copy2(workers_src / "flux2_worker.py", flux_dir / "flux2_worker.py")
    p_flux = write_pack(
        flux_dir,
        {
            "schema": "glitter.sparkle.v1",
            "name": "flux2-klein-4b",
            "arch": "flux2",
            "assets": {"worker_script": "flux2_worker.py"},
            "options": {
                "model_id": args.flux2_model,
                "python": args.python,
                "steps": 4,
                "size": 1024,
                "estimated_vram_mib": 256,
            },
        },
    )
    print(f"Wrote {p_flux}")

    # 2. Wan2.2-TI2V-5B on-demand bookended motion Sparkle
    wan_dir = out_dir / "wan22-ti2v-5b.sparkle"
    wan_dir.mkdir(parents=True, exist_ok=True)
    shutil.copy2(workers_src / "wan_motion_worker.py", wan_dir / "wan_motion_worker.py")
    p_wan = write_pack(
        wan_dir,
        {
            "schema": "glitter.sparkle.v1",
            "name": "wan22-ti2v-5b",
            "arch": "wan_motion",
            "assets": {"worker_script": "wan_motion_worker.py"},
            "options": {
                "model_id": args.wan_model,
                "python": args.python,
                "fps": 25,
                "duration_secs": 5,
                "size": 720,
                "estimated_vram_mib": 256,
            },
        },
    )
    print(f"Wrote {p_wan}")

    # 3. Optional Qwen3-Embedding Sparkle
    if args.embed_glit and args.embed_glit.is_file():
        emb_dir = out_dir / f"{args.embed_name}.sparkle"
        emb_dir.mkdir(parents=True, exist_ok=True)
        assets = {}
        if args.embed_tokenizer and args.embed_tokenizer.is_file():
            assets["tokenizer"] = rel(emb_dir, args.embed_tokenizer)
        p_emb = write_pack(
            emb_dir,
            {
                "schema": "glitter.sparkle.v1",
                "name": args.embed_name,
                "arch": "qwen3_embedding",
                "weights": rel(emb_dir, args.embed_glit),
                "assets": assets,
                "options": {
                    "kind": "embedding",
                    "append_eos": True,
                    "max_embed_tokens": 4096,
                },
            },
        )
        print(f"Wrote {p_emb}")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
