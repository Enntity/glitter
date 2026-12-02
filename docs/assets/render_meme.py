# SPDX-License-Identifier: Apache-2.0
"""Render Glitter's animated launch meme GIF (960x540) and H.264 MP4 (1280x720)
from docs/assets/meme.html using headless Chromium + ffmpeg.

    python3 docs/assets/render_meme.py
    python3 docs/assets/render_meme.py --preview   # render 3 keyframes only
"""
import asyncio
import os
import pathlib
import subprocess
import sys
import tempfile

HERE = pathlib.Path(__file__).resolve().parent
DURATION_S = 4.0
MP4_FPS = 30
GIF_FPS = 14


async def render(preview_only: bool = False):
    from playwright.async_api import async_playwright

    async with async_playwright() as p:
        browser = await p.chromium.launch()
        page = await browser.new_page(viewport={"width": 1280, "height": 720})
        base_url = (HERE / "meme.html").as_uri()

        if preview_only:
            for name, t in [("beat1_setup", 0.65), ("beat2_boom", 1.32), ("beat3_glory", 2.35)]:
                await page.goto(f"{base_url}?t={t:.4f}")
                await page.wait_for_selector("body[data-ready]")
                out = pathlib.Path(f"/tmp/glitter_meme_{name}.png")
                await page.screenshot(path=str(out))
                print(out)
            await browser.close()
            return

        total_frames = int(round(DURATION_S * MP4_FPS))
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = pathlib.Path(tmp)
            for i in range(total_frames):
                t = i / MP4_FPS
                await page.goto(f"{base_url}?t={t:.5f}")
                await page.wait_for_selector("body[data-ready]")
                await page.screenshot(path=str(tmp_path / f"f_{i:04d}.png"))
            await browser.close()

            mp4_out = HERE / "glitter-meme.mp4"
            subprocess.run(
                [
                    "ffmpeg", "-y", "-v", "warning",
                    "-framerate", str(MP4_FPS),
                    "-i", str(tmp_path / "f_%04d.png"),
                    "-c:v", "libx264", "-preset", "slow", "-crf", "18",
                    "-pix_fmt", "yuv420p", "-movflags", "+faststart",
                    str(mp4_out),
                ],
                check=True,
            )
            print(mp4_out, os.path.getsize(mp4_out), "bytes")

            gif_out = HERE / "glitter-meme.gif"
            vf = (
                f"fps={GIF_FPS},scale=800:450:flags=lanczos,"
                f"split[s0][s1];"
                f"[s0]palettegen=max_colors=192:stats_mode=diff[p];"
                f"[s1][p]paletteuse=dither=bayer:bayer_scale=4:diff_mode=rectangle"
            )
            subprocess.run(
                [
                    "ffmpeg", "-y", "-v", "warning",
                    "-framerate", str(MP4_FPS),
                    "-i", str(tmp_path / "f_%04d.png"),
                    "-vf", vf,
                    "-loop", "0",
                    str(gif_out),
                ],
                check=True,
            )
            print(gif_out, os.path.getsize(gif_out), "bytes")


if __name__ == "__main__":
    asyncio.run(render(preview_only="--preview" in sys.argv))
