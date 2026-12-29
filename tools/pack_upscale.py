#!/usr/bin/env python3
"""Train and export the small network of an `upscale` Sparkle pack: live pictures of 512 x 512 to 1024 x 1024.

It learns to do what a RealESRGAN Compact network (64 wide, 16 deep) does with the same picture, at about a tenth of
the time. The one in use learned from "2x-NomosUni-compact-otf-medium" by helaman (CC BY 4.0: name it in the pack).
Some of the pieces have their colours swapped, so that it does not learn those of the films. Give it many people and
styles, in films and in pictures: pictures are made as soft as films are, here and there.

    pack_upscale.py --teacher 2xNomosUni_compact_otf_medium.pth --from DIR_OF_MP4 DIR_OF_PNG --out-dir OUT
    trtexec --onnx=OUT/upscale_2x.onnx --saveEngine=OUT/upscale_2x_fp16.plan --fp16
"""

from __future__ import annotations

import argparse
import io
import json
import random
import time
from pathlib import Path

import av
import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image, ImageFilter
from torch import Tensor, nn

SIDE, PIECE, BATCH = 512, 96, 16


def convs(ins: int, width: int, depth: int, outs: int) -> list[nn.Module]:
    layers: list[nn.Module] = [nn.Conv2d(ins, width, 3, 1, 1), nn.PReLU(width)]
    for _ in range(depth):
        layers += [nn.Conv2d(width, width, 3, 1, 1), nn.PReLU(width)]
    return [*layers, nn.Conv2d(width, outs, 3, 1, 1)]


class Compact(nn.Module):
    """RealESRGAN Compact, 2x."""

    def __init__(self) -> None:
        super().__init__()
        self.body = nn.ModuleList(convs(3, 64, 16, 12))

    def forward(self, x: Tensor) -> Tensor:
        y = x
        for layer in self.body:
            y = layer(y)
        return F.pixel_shuffle(y, 2) + F.interpolate(x, scale_factor=2, mode="nearest")


class Folded(nn.Module):
    """Works on squares of four pixels, so at a quarter of the places: its pictures stay in the cache."""

    def __init__(self, width: int, depth: int) -> None:
        super().__init__()
        self.body = nn.Sequential(*convs(12, width, depth, 48))

    def forward(self, x: Tensor) -> Tensor:
        return F.pixel_shuffle(self.body(F.pixel_unshuffle(x, 2)), 4) + F.interpolate(x, scale_factor=2, mode="nearest")


class Bytes(nn.Module):
    """Pictures in and out as the engine holds them. TensorRT moves the axes of floats only."""

    def __init__(self, net: nn.Module) -> None:
        super().__init__()
        self.net = net

    def forward(self, x: Tensor) -> Tensor:
        y = self.net(x.float().permute(0, 3, 1, 2) / 255)
        return (y.clamp(0, 1) * 255 + 0.5).permute(0, 2, 3, 1).to(torch.uint8)


def pictures(folders: list[Path], each: int) -> Tensor:
    """`each` frames of every film, and every picture at one of several sizes, some blurred and some compressed."""
    found = []
    for path in sorted(p for folder in folders for p in folder.rglob("*")):
        if path.suffix == ".mp4":
            with av.open(str(path)) as film:
                frames = [f.to_ndarray(format="rgb24") for f in film.decode(video=0)]
            found += [f for f in random.sample(frames, min(each, len(frames))) if f.shape == (SIDE, SIDE, 3)]
        elif path.suffix in (".png", ".jpg"):
            whole = Image.open(path).convert("RGB")
            side = min(whole.size)
            for part in (1.0, random.uniform(0.5, 0.9)):  # all of it, and a piece from closer by
                cut = round(side * part)
                x, y = (random.randint(0, n - cut) for n in whole.size)
                small = whole.crop((x, y, x + cut, y + cut)).resize((SIDE, SIDE), Image.LANCZOS)
                if random.random() < 0.6:
                    small = small.filter(ImageFilter.GaussianBlur(random.uniform(0.3, 1.1)))
                if random.random() < 0.5:
                    data = io.BytesIO()
                    small.save(data, "JPEG", quality=random.randint(60, 95))
                    small = Image.open(data).convert("RGB")
                found.append(np.asarray(small))
    if not found:
        raise SystemExit(f"no films of {SIDE} x {SIDE} and no pictures in {', '.join(map(str, folders))}")
    return torch.from_numpy(np.stack(found)).permute(0, 3, 1, 2)


def edges(x: Tensor) -> tuple[Tensor, Tensor]:
    return x[..., 1:] - x[..., :-1], x[..., 1:, :] - x[..., :-1, :]


def train(net: nn.Module, teacher: nn.Module, seen: Tensor, seconds: float, device: str) -> int:
    opt = torch.optim.AdamW(net.parameters(), 1e-3, weight_decay=0)
    began, steps = time.monotonic(), 0
    while (done := (time.monotonic() - began) / seconds) < 1:
        for group in opt.param_groups:
            group["lr"] = 1e-3 * min(1, steps / 100 + 0.01) * (1 - done) + 1e-5
        batch = []
        for _ in range(BATCH):
            y, x = (random.randrange(0, SIDE - PIECE, 2) for _ in range(2))
            piece = seen[random.randrange(len(seen)), :, y:y + PIECE, x:x + PIECE]
            if random.random() < 0.5:
                piece = piece.flip(-1)
            batch.append(piece[torch.randperm(3)] if random.random() < 0.3 else piece)
        small = torch.stack(batch).float().div(255).to(device)
        with torch.no_grad():
            want = teacher(small)
        got = net(small)
        loss = (got - want).abs().mean() + 0.5 * sum((a - b).abs().mean() for a, b in zip(edges(got), edges(want)))
        opt.zero_grad()
        loss.backward()
        nn.utils.clip_grad_norm_(net.parameters(), 1.0)
        opt.step()
        steps += 1
    return steps


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--teacher", type=Path, required=True)
    ap.add_argument("--from", dest="folders", type=Path, nargs="+", required=True)
    ap.add_argument("--out-dir", type=Path, required=True)
    ap.add_argument("--width", type=int, default=64)
    ap.add_argument("--depth", type=int, default=6)
    ap.add_argument("--seconds", type=float, default=420)
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu")
    args = ap.parse_args()
    random.seed(1)
    torch.manual_seed(1)
    weights = torch.load(args.teacher, map_location="cpu", weights_only=True)
    teacher = Compact()
    teacher.load_state_dict(weights.get("params_ema", weights.get("params", weights)))
    teacher = teacher.to(args.device).eval()
    net = Folded(args.width, args.depth).to(args.device)
    seen = pictures(args.folders, 5)
    steps = train(net, teacher, seen, args.seconds, args.device)
    args.out_dir.mkdir(parents=True, exist_ok=True)
    net = net.cpu().eval()
    torch.save(net.state_dict(), args.out_dir / "upscale_2x.pt")
    torch.onnx.export(Bytes(net), (torch.zeros(1, SIDE, SIDE, 3, dtype=torch.uint8),), str(args.out_dir / "upscale_2x.onnx"),
                      input_names=["x"], output_names=["y"], opset_version=17, dynamo=False)
    (args.out_dir / "sparkle.json").write_text(json.dumps({
        "schema": "glitter.sparkle.v1", "name": "upscale-2x", "arch": "upscale", "version": "1.0.0",
        "source": "trained on the output of 2x-NomosUni-compact-otf-medium by helaman (Philip Hofmann), CC BY 4.0",
        "weights": "upscale_2x_fp16.plan", "options": {"workspace_mib": "48"}}, indent=2) + "\n")
    print(f"[pack_upscale] {steps} steps on {len(seen)} pictures; now build {args.out_dir / 'upscale_2x.onnx'} with trtexec --fp16")


if __name__ == "__main__":
    main()
