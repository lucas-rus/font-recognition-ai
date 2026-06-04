"""Fast multiprocessed augmentation generator for Arial and lookalikes.

Generates 5,000 images per target class using all CPU cores.
Layout mimics the user's screenshot: wide image, large sans-serif text,
white background, single paragraph.

Usage:
    python generate_aug.py --per-class 5000 --classes Arial,Open_Sans,Source_Sans_3,Liberation_Sans,Carlito,Verdana,Trebuchet_MS
"""

from __future__ import annotations

import argparse
import multiprocessing as mp
import random
import textwrap
from pathlib import Path
from typing import Sequence

from PIL import Image, ImageDraw, ImageFont
from tqdm import tqdm

from src.font_config import FONTS_DIR, LEGAL_AND_COMMON_FONTS

SEED = 42


def _load_text(corpus_dir: Path) -> list[str]:
    texts = []
    for name in ("prose.txt", "legal.txt"):
        p = corpus_dir / name
        if p.exists():
            text = p.read_text(encoding="utf-8", errors="ignore")
            paras = [p.strip() for p in text.split("\n\n") if len(p.strip()) > 80]
            texts.extend(paras)
    random.shuffle(texts)
    return texts


def _generate_one(args: tuple) -> bool:
    """Worker function — must be top-level for multiprocessing."""
    font_path, font_size, width, height, text, out_path, text_color, bg_color = args
    try:
        font = ImageFont.truetype(str(font_path), font_size)
    except Exception:
        return False

    img = Image.new("RGB", (width, height), bg_color)
    draw = ImageDraw.Draw(img)

    sample_bbox = font.getbbox("A")
    avg_char_width = (sample_bbox[2] - sample_bbox[0]) if sample_bbox else font_size * 0.5
    wrap_width = max(1, (width - 40) // max(1, avg_char_width))
    lines = textwrap.wrap(text, width=wrap_width) or [""]

    line_heights = []
    for line in lines:
        bbox = draw.textbbox((0, 0), line, font=font)
        line_heights.append(bbox[3] - bbox[1] + 5)
    total_height = sum(line_heights)

    current_y = max(10, (height - total_height) // 2)
    for idx, line in enumerate(lines):
        bbox = draw.textbbox((0, 0), line, font=font)
        w = bbox[2] - bbox[0]
        x = (width - w) // 2
        if current_y + line_heights[idx] > height - 10:
            break
        draw.text((x, current_y), line, fill=text_color, font=font)
        current_y += line_heights[idx]

    img.save(out_path, quality=95)
    return True


def _build_tasks(spec, texts: list[str], out_dir: Path, n: int) -> list[tuple]:
    """Build a list of (args) tuples for the worker pool."""
    font_path = [p for p in spec.paths if p.exists() and "Regular" in p.name][0]
    tasks = []
    for i in range(n):
        text = random.choice(texts)
        font_size = random.randint(18, 56)
        width = random.choice([600, 800, 1000, 1200, 1400])
        height = random.randint(250, 600)
        # slight color variations (dark gray to black text, white to off-white bg)
        gray = random.randint(0, 40)
        text_color = (gray, gray, gray)
        bg_gray = random.randint(245, 255)
        bg_color = (bg_gray, bg_gray, bg_gray)
        out_path = out_dir / f"{i:05d}.jpg"
        tasks.append((font_path, font_size, width, height, text, out_path, text_color, bg_color))
    return tasks


def generate_class(spec, texts: list[str], out_dir: Path, n: int) -> int:
    """Generate n images for one class using all CPUs."""
    out_dir.mkdir(parents=True, exist_ok=True)
    tasks = _build_tasks(spec, texts, out_dir, n)
    ok = 0
    # Use 75% of cores to leave headroom
    workers = max(1, int(mp.cpu_count() * 0.75))
    with mp.Pool(workers) as pool:
        for result in tqdm(pool.imap_unordered(_generate_one, tasks), total=n, desc=spec.name):
            if result:
                ok += 1
    return ok


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--per-class", type=int, default=5000)
    parser.add_argument("--classes", type=str, default="Arial,Open_Sans,Source_Sans_3,Liberation_Sans,Carlito,Verdana,Trebuchet_MS")
    parser.add_argument("--out", type=Path, default=Path("dataset_aug_sans"))
    parser.add_argument("--text-dir", type=Path, default=Path("text_corpus"))
    args = parser.parse_args()

    random.seed(SEED)

    wanted = {s.strip() for s in args.classes.split(",") if s.strip()}
    specs = [s for s in LEGAL_AND_COMMON_FONTS if s.name in wanted]
    if not specs:
        print("No matching classes.")
        return

    texts = _load_text(args.text_dir)
    if not texts:
        print("No text corpus found. Run: python -m src.download_text")
        return
    print(f"Loaded {len(texts)} paragraphs from text corpus.")

    for spec in specs:
        out_dir = args.out / spec.name
        print(f"\nGenerating {args.per_class} images for {spec.name} into {out_dir} ...")
        ok = generate_class(spec, texts, out_dir, args.per_class)
        print(f"  Done: {ok}/{args.per_class} succeeded.")

    print(f"\nAll done. Output: {args.out}")


if __name__ == "__main__":
    main()
