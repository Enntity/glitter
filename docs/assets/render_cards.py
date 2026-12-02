# SPDX-License-Identifier: Apache-2.0
"""Render Glitter's README hero (banner.png + animated banner.gif) and GitHub
social preview cards (social-preview.png / social-preview.jpg) with Chromium.

    python3 docs/assets/render_cards.py

Needs Playwright Chromium (`pip install playwright && playwright install chromium`),
Pillow, and ffmpeg (for the animated README hero GIF).
"""
import asyncio
import os
import pathlib
import subprocess
import sys
import tempfile

HERE = pathlib.Path(__file__).resolve().parent
CARDS = {"banner": (2172, 724), "social": (1280, 640)}
GIF_SIZE = (1440, 480)
GIF_FRAMES = 36
GIF_FPS = 15


async def render(skip_gif: bool = False):
    from playwright.async_api import async_playwright

    async with async_playwright() as p:
        browser = await p.chromium.launch()
        for card, (w, h) in CARDS.items():
            page = await browser.new_page(viewport={"width": w, "height": h})
            await page.goto(f"{(HERE / 'cards.html').as_uri()}?card={card}&t=0.04")
            await page.wait_for_selector("body[data-ready]")
            problems = await page.evaluate("document.body.dataset.problems")
            if problems:
                print(f"WARNING {card}: {problems}", file=sys.stderr)
            out = HERE / ("banner.png" if card == "banner" else "social-preview.png")
            await page.screenshot(path=str(out))
            print(out, os.path.getsize(out), "bytes")
            await page.close()

        if not skip_gif:
            with tempfile.TemporaryDirectory() as tmp:
                tmp_path = pathlib.Path(tmp)
                page = await browser.new_page(viewport={"width": 2172, "height": 724})
                for i in range(GIF_FRAMES):
                    t = i / GIF_FRAMES
                    await page.goto(f"{(HERE / 'cards.html').as_uri()}?card=banner&t={t:.6f}")
                    await page.wait_for_selector("body[data-ready]")
                    await page.screenshot(path=str(tmp_path / f"f_{i:03d}.png"))
                await page.close()

                gif_out = HERE / "banner.gif"
                w, h = GIF_SIZE
                vf = (
                    f"scale={w}:{h}:flags=lanczos,"
                    f"split[s0][s1];"
                    f"[s0]palettegen=max_colors=256:stats_mode=diff[p];"
                    f"[s1][p]paletteuse=dither=bayer:bayer_scale=3:diff_mode=rectangle"
                )
                subprocess.run(
                    [
                        "ffmpeg",
                        "-y",
                        "-v",
                        "warning",
                        "-framerate",
                        str(GIF_FPS),
                        "-i",
                        str(tmp_path / "f_%03d.png"),
                        "-vf",
                        vf,
                        "-loop",
                        "0",
                        str(gif_out),
                    ],
                    check=True,
                )
                print(gif_out, os.path.getsize(gif_out), "bytes")
        await browser.close()


def main():
    skip_gif = "--no-gif" in sys.argv
    asyncio.run(render(skip_gif=skip_gif))
    png, jpg = HERE / "social-preview.png", HERE / "social-preview.jpg"
    from PIL import Image

    Image.open(png).convert("RGB").save(jpg, quality=92)
    print(jpg, os.path.getsize(jpg), "bytes")


if __name__ == "__main__":
    main()
