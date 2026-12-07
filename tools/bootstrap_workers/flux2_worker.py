#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""On-demand Glitter Bootstrap Portrait Worker (`FLUX.2-klein-4B` / Diffusers).

Supports a self-managing warm local Unix-socket daemon (default 45 s idle TTL):
  - Portrait #1 loads FLUX.2-klein-4B onto GPU once (~5.5 s using GB10 mmap-clone transfer)
    and renders in ~1.5-2.0 s.
  - Portraits #2, #3, and "Generate 3 more" reuse the warm GPU pipeline (~1.5 s each,
    zero Python/torch re-import overhead!).
  - After 45 s of inactivity (or `--release`), the daemon exits and returns 100% of GPU
    memory to Glitter live presence.
"""

from __future__ import annotations

import argparse
import fcntl
import json
import os
from pathlib import Path
import random
import socket
import subprocess
import sys
import time
from typing import Any

SOCK_PATH = Path(os.environ.get("GLITTER_FLUX2_SOCK", "/tmp/glitter_flux2_daemon.sock"))
LOCK_PATH = Path(os.environ.get("GLITTER_FLUX2_LOCK", "/tmp/glitter_flux2_daemon.lock"))
LOG_PATH = Path(os.environ.get("GLITTER_FLUX2_LOG", "/tmp/glitter_flux2_daemon.log"))


def _send_daemon_request(payload: dict[str, Any], timeout: float = 180.0) -> dict[str, Any] | None:
    if not SOCK_PATH.exists():
        return None
    s = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
    s.settimeout(timeout)
    try:
        s.connect(str(SOCK_PATH))
        s.sendall((json.dumps(payload) + "\n").encode("utf-8"))
        buf = bytearray()
        while True:
            chunk = s.recv(65536)
            if not chunk:
                break
            buf.extend(chunk)
            if b"\n" in chunk:
                break
        if not buf:
            return None
        return json.loads(buf.decode("utf-8").splitlines()[0])
    except OSError:
        return None
    finally:
        s.close()


def _load_pipeline(model_id: str):
    import torch
    from diffusers import Flux2KleinPipeline

    device = "cuda" if torch.cuda.is_available() else "cpu"
    dtype = torch.bfloat16 if device == "cuda" else torch.float32
    try:
        pipe = Flux2KleinPipeline.from_pretrained(model_id, dtype=dtype, local_files_only=True)
    except Exception:
        pipe = Flux2KleinPipeline.from_pretrained(model_id, dtype=dtype)
    if device == "cuda":
        # On GB10 unified memory, `.to("cuda")` on file-backed mmap safetensors triggers
        # slow per-page faults (~94 s). Cloning out of mmap first drops transfer to ~3 s.
        for comp in pipe.components.values():
            if isinstance(comp, torch.nn.Module):
                for p in comp.parameters():
                    p.data = p.data.clone().to(device)
                for b in comp.buffers():
                    b.data = b.data.clone().to(device)
    else:
        pipe.to(device)
    return pipe, device


def _render_one(pipe: Any, device: str, req: dict[str, Any]) -> None:
    import torch

    seed = int(req.get("seed") or 0)
    if seed <= 0:
        seed = random.SystemRandom().randint(1, 2_147_483_646)
    gen = torch.Generator(device=device).manual_seed(seed)
    result = pipe(
        prompt=str(req["prompt"]),
        width=int(req.get("width") or 768),
        height=int(req.get("height") or 768),
        num_inference_steps=int(req.get("steps") or 4),
        guidance_scale=1.0,
        generator=gen,
    )
    img = result.images[0].convert("RGB")
    out_path = Path(str(req["output"]))
    out_path.parent.mkdir(parents=True, exist_ok=True)
    img.save(out_path, format="PNG")


def run_daemon(model_id: str, idle_timeout: float) -> int:
    import torch

    if SOCK_PATH.exists():
        try:
            SOCK_PATH.unlink()
        except OSError:
            pass

    pipe, device = _load_pipeline(model_id)
    srv = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
    srv.bind(str(SOCK_PATH))
    os.chmod(SOCK_PATH, 0o666)
    srv.listen(8)
    srv.settimeout(idle_timeout)

    try:
        while True:
            try:
                conn, _ = srv.accept()
            except socket.timeout:
                break
            with conn:
                conn.settimeout(10.0)
                buf = bytearray()
                while True:
                    chunk = conn.recv(65536)
                    if not chunk:
                        break
                    buf.extend(chunk)
                    if b"\n" in chunk:
                        break
                if not buf:
                    continue
                try:
                    req = json.loads(buf.decode("utf-8").splitlines()[0])
                except Exception as exc:
                    conn.sendall((json.dumps({"ok": False, "error": str(exc)}) + "\n").encode("utf-8"))
                    continue

                action = req.get("action") or "generate"
                if action == "release":
                    conn.sendall((json.dumps({"ok": True, "released": True}) + "\n").encode("utf-8"))
                    break
                if action == "ping":
                    conn.sendall((json.dumps({"ok": True, "model": model_id}) + "\n").encode("utf-8"))
                    continue
                req_model = str(req.get("model") or model_id)
                if req_model != model_id:
                    del pipe
                    if torch.cuda.is_available():
                        torch.cuda.empty_cache()
                    model_id = req_model
                    pipe, device = _load_pipeline(model_id)
                try:
                    _render_one(pipe, device, req)
                    conn.sendall((json.dumps({"ok": True}) + "\n").encode("utf-8"))
                except Exception as exc:
                    conn.sendall((json.dumps({"ok": False, "error": str(exc)}) + "\n").encode("utf-8"))
    finally:
        srv.close()
        try:
            SOCK_PATH.unlink()
        except OSError:
            pass
        del pipe
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    return 0


def _ensure_daemon_and_request(req: dict[str, Any], idle_timeout: float) -> dict[str, Any]:
    # Fast path: warm daemon already running (0 ms torch import!)
    res = _send_daemon_request(req)
    if res is not None:
        return res

    # Serialized spawn under lock so concurrent clicks never double-load FLUX.2
    with LOCK_PATH.open("w") as lf:
        fcntl.flock(lf.fileno(), fcntl.LOCK_EX)
        res = _send_daemon_request(req)
        if res is not None:
            return res
        if SOCK_PATH.exists():
            try:
                SOCK_PATH.unlink()
            except OSError:
                pass
        log_fh = LOG_PATH.open("wb")
        try:
            proc = subprocess.Popen(
                [
                    sys.executable,
                    str(Path(__file__).resolve()),
                    "--daemon",
                    "--model",
                    str(req["model"]),
                    "--idle-timeout",
                    str(idle_timeout),
                ],
                stdin=subprocess.DEVNULL,
                stdout=log_fh,
                stderr=subprocess.STDOUT,
                start_new_session=True,
                close_fds=True,
            )
        finally:
            log_fh.close()
        deadline = time.monotonic() + 180.0
        while time.monotonic() < deadline:
            ping = _send_daemon_request({"action": "ping"}, timeout=2.0)
            if ping and ping.get("ok"):
                break
            rc = proc.poll()
            if rc is not None:
                tail = ""
                try:
                    tail = LOG_PATH.read_text(encoding="utf-8", errors="replace")[-1200:]
                except OSError:
                    pass
                raise RuntimeError(f"FLUX.2 daemon exited early (rc={rc}): {tail.strip()}")
            time.sleep(0.15)
    res = _send_daemon_request(req)
    if res is None:
        raise RuntimeError("FLUX.2 warm worker daemon failed to respond")
    return res


def main() -> int:
    ap = argparse.ArgumentParser(description="Glitter on-demand FLUX.2-klein-4B portrait worker")
    ap.add_argument("--prompt", default="")
    ap.add_argument("--output", type=Path, default=None)
    ap.add_argument("--width", type=int, default=768)
    ap.add_argument("--height", type=int, default=768)
    ap.add_argument("--steps", type=int, default=4)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--model", default="black-forest-labs/FLUX.2-klein-4B")
    ap.add_argument("--daemon", action="store_true", help="Internal: run warm Unix-socket worker daemon")
    ap.add_argument("--idle-timeout", type=float, default=45.0, help="Idle seconds before daemon releases GPU VRAM")
    ap.add_argument("--release", action="store_true", help="Shut down any warm daemon and release GPU VRAM immediately")
    ap.add_argument("--no-daemon", action="store_true", help="Run one-shot without keeping warm daemon")
    args = ap.parse_args()

    if args.daemon:
        return run_daemon(args.model, args.idle_timeout)
    if args.release:
        _send_daemon_request({"action": "release"}, timeout=5.0)
        return 0
    if not args.prompt or not args.output:
        ap.error("--prompt and --output are required unless --daemon or --release is set")

    req = {
        "action": "generate",
        "prompt": args.prompt,
        "output": str(args.output),
        "width": args.width,
        "height": args.height,
        "steps": args.steps,
        "seed": args.seed,
        "model": args.model,
    }
    if args.no_daemon:
        import torch

        pipe, device = _load_pipeline(args.model)
        _render_one(pipe, device, req)
        del pipe
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        return 0

    res = _ensure_daemon_and_request(req, args.idle_timeout)
    if not res.get("ok"):
        sys.stderr.write(f"flux2 daemon error: {res.get('error')}\n")
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
