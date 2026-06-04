"""Generate large-scale browser-rendered scan documents using local text corpus.

Renders each page in Chromium with the exact target font (base64 embedded),
then applies heavy scan distortions (blur, noise, skew, paper texture, JPEG).
No API key needed — uses the existing Project Gutenberg + legal text bank.

Usage:
    python -m src.generate_browser_scans --per-class 500 --out dataset_browser
"""

from __future__ import annotations

import argparse
import base64
import io
import random
import sys
from pathlib import Path

import numpy as np
from PIL import Image, ImageFilter, ImageEnhance
from playwright.sync_api import sync_playwright
from tqdm import tqdm

from .font_config import LEGAL_AND_COMMON_FONTS
from .generate_fullpage_dataset import TextBank, SEED


def _apply_scan_distortions(img: Image.Image) -> Image.Image:
    # Random slight rotation
    angle = random.uniform(-1.5, 1.5)
    img = img.rotate(angle, resample=Image.BICUBIC, expand=False, fillcolor=(253, 251, 247))

    # Gaussian blur (scan softness)
    img = img.filter(ImageFilter.GaussianBlur(radius=random.uniform(0.5, 1.3)))

    # Additive Gaussian noise
    arr = np.array(img, dtype=np.float32)
    noise = np.random.normal(0, random.uniform(4, 9), arr.shape)
    arr = np.clip(arr + noise, 0, 255).astype(np.uint8)
    img = Image.fromarray(arr)

    # Brightness / contrast drift
    img = ImageEnhance.Brightness(img).enhance(random.uniform(0.88, 0.97))
    img = ImageEnhance.Contrast(img).enhance(random.uniform(0.82, 0.93))

    # Paper texture overlay
    texture_color = (
        random.randint(235, 248),
        random.randint(230, 243),
        random.randint(215, 230),
    )
    texture = Image.new("RGB", img.size, texture_color)
    img = Image.blend(img, texture, alpha=random.uniform(0.08, 0.18))

    # JPEG compression artefacts
    quality = random.randint(48, 72)
    buf = io.BytesIO()
    img.save(buf, format="JPEG", quality=quality)
    buf.seek(0)
    return Image.open(buf).convert("RGB")


def _render_page(spec, text_paras: list[str], width: int, height: int, font_size: int) -> Image.Image:
    font_path = spec.paths[0]
    font_b64 = base64.b64encode(font_path.read_bytes()).decode()

    body = "\n".join(f"<p>{p}</p>" for p in text_paras)
    if random.random() < 0.35:
        body = f"<h1>{random.choice(['Report', 'Memo', 'Letter', 'Excerpt', 'Notes', 'Document'])}</h1>\n" + body

    html = (
        "<!DOCTYPE html><html><head><meta charset='UTF-8'><style>"
        f"@font-face {{ font-family: 'TF'; src: url(data:font/truetype;charset=utf-8;base64,{font_b64}) format('truetype'); }}"
        f"body {{ font-family: 'TF', serif; font-size: {font_size}px; line-height: 1.6; color: #1a1a1a; margin: 60px 70px; width: {width - 140}px; background: #fdfbf7; }}"
        "p { margin: 0 0 1.2em 0; text-align: justify; }"
        f"h1 {{ font-size: {font_size + 6}px; margin-bottom: 0.8em; font-weight: bold; }}"
        "</style></head><body>" + body + "</body></html>"
    )

    with sync_playwright() as p:
        browser = p.chromium.launch()
        page = browser.new_page(viewport={"width": width, "height": height})
        page.set_content(html)
        page.wait_for_timeout(500)
        png = page.screenshot(type="png")
        browser.close()

    return Image.open(io.BytesIO(png)).convert("RGB")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--per-class", type=int, default=500)
    parser.add_argument("--out", type=Path, default=Path("dataset_browser"))
    parser.add_argument("--img-size", type=int, nargs=2, default=[900, 1200])
    parser.add_argument("--seed", type=int, default=SEED)
    args = parser.parse_args()

    random.seed(args.seed)
    out_dir: Path = args.out
    out_dir.mkdir(parents=True, exist_ok=True)

    bank = TextBank()
    specs = list(LEGAL_AND_COMMON_FONTS)
    w, h = args.img_size

    for spec in specs:
        cls_dir = out_dir / spec.name
        cls_dir.mkdir(parents=True, exist_ok=True)
        existing = len(list(cls_dir.glob("*.jpg")))
        to_make = args.per_class - existing
        if to_make <= 0:
            print(f"{spec.name}: already has {existing} images, skipping.")
            continue

        print(f"\nGenerating {to_make} browser scans for {spec.name} ...")
        for i in tqdm(range(to_make), desc=spec.name):
            # Sample 3-6 paragraphs to fill the page
            n_paras = random.randint(3, 6)
            category = random.choice(["prose", "legal", "prose"])  # 2:1 prose:legal
            paras = []
            for _ in range(n_paras):
                paras.append(bank.sample(category))

            img = _render_page(
                spec, paras, width=w, height=h,
                font_size=random.randint(15, 22),
            )
            img = _apply_scan_distortions(img)
            img.save(cls_dir / f"{existing + i:05d}.jpg", quality=random.randint(65, 85))

        print(f"{spec.name}: done.")

    print(f"\nAll done. Output: {out_dir}")


if __name__ == "__main__":
    main()
