#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Seal a Sparkle pack for publishing.

A pack is a folder with a `sparkle.json` and everything that manifest points at. Sealing checks
that the folder is complete on its own, then lists every file in the manifest with its size and
SHA-256, which is what `glitter install` fetches and checks.

    python3 tools/seal_pack.py /path/to/drama3-nvfp4
    glitter verify /path/to/drama3-nvfp4
"""

from __future__ import annotations

import argparse
import hashlib
import json
import re
from pathlib import Path

MANIFEST = "sparkle.json"
INSTALLABLE = re.compile(r"[A-Za-z0-9_-][A-Za-z0-9._-]*(/[A-Za-z0-9_-][A-Za-z0-9._-]*)*")


class SealError(Exception):
    pass


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        while chunk := f.read(1 << 22):
            h.update(chunk)
    return h.hexdigest()


def seal(pack_dir: Path) -> dict:
    """Write the "files" list into the pack's manifest and return the manifest."""
    manifest_path = pack_dir / MANIFEST
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    for key in ("name", "arch", "version"):
        if not manifest.get(key):
            raise SealError(f'{MANIFEST} needs "{key}"')
    license_file = (manifest.get("license") or {}).get("file")
    if not (manifest.get("license") or {}).get("name") or not license_file:
        raise SealError(f'{MANIFEST} needs "license" with a "name" and the "file" that holds its text')

    files = {}
    for path in sorted(pack_dir.rglob("*")):
        rel = path.relative_to(pack_dir)
        if any(part.startswith(".") for part in rel.parts) or rel.as_posix() == MANIFEST:
            continue
        if path.is_symlink():
            raise SealError(f"{rel} is a link: a pack carries its own files, so copy the file in")
        if not path.is_file():
            continue
        rel = rel.as_posix()
        # The same rule `glitter install` applies to what it will fetch.
        if not INSTALLABLE.fullmatch(rel) or rel.lower().endswith(".part") or rel.lower() == MANIFEST:
            raise SealError(f"{rel} cannot be installed: use letters, digits, '.', '_' and '-' in names, and no .part files")
        if not path.stat().st_size:
            raise SealError(f"{rel} is empty: remove it, a pack lists only files with something in them")
        files[rel] = {"bytes": path.stat().st_size, "sha256": sha256(path)}

    # The pack has to load wherever it is installed, so it brings what it points at.
    needs = {"license": license_file, "weights": manifest.get("weights"), **(manifest.get("assets") or {})}
    for key, rel in needs.items():
        if rel is not None and rel not in files:
            raise SealError(f'"{key}" points at {rel}, which is not a file in {pack_dir}')

    manifest["files"] = files
    manifest_path.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    return manifest


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("pack_dir", type=Path)
    args = ap.parse_args()
    try:
        manifest = seal(args.pack_dir)
    except SealError as e:
        raise SystemExit(f"not sealed: {e}")
    total = sum(f["bytes"] for f in manifest["files"].values())
    print(f'{manifest["name"]} {manifest["version"]}: {len(manifest["files"])} files, {total / 2**30:.2f} GiB')
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
