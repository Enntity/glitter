#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Put your own avatars on a published Sparkle pack without touching the pack.

A published pack is a model: weights and engines, sealed with checksums, and no avatars. A
hand-made avatar adds files of its own to a model: voice references to the voice pack, a motion
bank to the video pack, a portrait and prompts to the motion pack. This writes a small manifest
in a folder of its own that points at the published pack's files and adds yours. Serve that
manifest in place of the pack; the pack stays as installed and still passes `glitter verify`.

    python3 tools/overlay_pack.py /packs/drama3-nvfp4 /packs/mine-drama3.sparkle \\
        --asset voice_ref.nova=/assets/banks/nova_voice_ref.json --option entity=nova

    # or carry over everything an older private manifest added to the same model
    python3 tools/overlay_pack.py /packs/drama3-nvfp4 /packs/mine-drama3.sparkle --like /packs/old-drama3.sparkle

A relative path given with --asset is read against the new folder. Run it again after a pack is
updated: the manifest it writes names the pack's files, which an update may rename.
"""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

MANIFEST = "sparkle.json"


def overlay(
    published: Path,
    out_dir: Path,
    *,
    assets: dict[str, str] | None = None,
    options: dict[str, object] | None = None,
    like: Path | None = None,
) -> Path:
    published, out_dir = published.resolve(), out_dir.resolve()
    if out_dir == published or (out_dir / MANIFEST).is_file() and "files" in json.loads((out_dir / MANIFEST).read_text()):
        raise SystemExit(f"{out_dir} is a published pack: write the private manifest to a folder of its own")
    if out_dir.parent != published.parent:
        raise SystemExit("the private manifest's folder must sit beside the published pack")
    pack = json.loads((published / MANIFEST).read_text())
    up = f"../{published.name}/"

    own_assets, own_options = dict(assets or {}), dict(options or {})
    if like is not None:
        old = json.loads((like / MANIFEST).read_text())
        for key, path in old.get("assets", {}).items():  # where they were: beside the old manifest
            there = path if path.startswith("/") else os.path.relpath(like.resolve() / path, out_dir)
            own_assets.setdefault(key, there)
        for key, value in (old.get("options") or old.get("defaults") or {}).items():
            own_options.setdefault(key, value)

    made = {k: pack[k] for k in ("schema", "name", "arch") if k in pack}
    made["weights"] = up + pack["weights"]
    # The model's own files and settings come from the published pack, whatever else is asked for.
    made["assets"] = {k: up + v for k, v in pack.get("assets", {}).items()}
    made["assets"].update({k: v for k, v in own_assets.items() if k not in made["assets"]})
    made["options"] = dict(pack.get("options") or pack.get("defaults") or {})
    made["options"].update({k: v for k, v in own_options.items() if k not in made["options"]})

    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / MANIFEST).write_text(json.dumps(made, indent=2) + "\n")
    return out_dir / MANIFEST


def _pairs(items: list[str]) -> dict[str, str]:
    return dict(item.split("=", 1) for item in items)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("published", type=Path, help="An installed pack folder")
    ap.add_argument("out_dir", type=Path, help="The new folder for the private manifest, beside the pack")
    ap.add_argument("--asset", action="append", default=[], metavar="KEY=PATH")
    ap.add_argument("--option", action="append", default=[], metavar="KEY=VALUE")
    ap.add_argument("--like", type=Path, help="An older private manifest folder for the same model")
    args = ap.parse_args()
    out = overlay(args.published, args.out_dir, assets=_pairs(args.asset), options=_pairs(args.option), like=args.like)
    made = json.loads(out.read_text())
    added = sorted(k for k, v in made["assets"].items() if not v.startswith(f"../{args.published.resolve().name}/"))
    print(f"{out}: {made['name']} with {len(added)} of your own files ({', '.join(added) or 'none'})")


if __name__ == "__main__":
    main()
