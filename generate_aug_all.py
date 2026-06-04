"""Heavy-duty augmentation generator — 5,000 images × ALL 26 classes.

Uses every CPU core.  Layouts mimic real screenshots / documents.
Images are saved to dataset_aug_all/<class>/.

Usage:
    python generate_aug_all.py
"""

from __future__ import annotations

import multiprocessing as mp
import random
import sys
import textwrap
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont
from tqdm import tqdm

from src.font_config import FONTS_DIR, LEGAL_AND_COMMON_FONTS, TEXT_DIR

SEED = 42
random.seed(SEED)


def _load_texts() -> list[str]:
    texts = []
    for name in ("prose.txt", "legal.txt", "forms.txt"):
        p = TEXT_DIR / name
        if p.exists():
            txt = p.read_text(encoding="utf-8", errors="ignore")
            paras = [p.strip() for p in txt.split("\n\n") if 60 <= len(p.strip()) <= 800]
            texts.extend(paras)
    random.shuffle(texts)
    return texts


# Precompute shared data
ALL_TEXTS = _load_texts()
FONT_MAP: dict[str, Path] = {}
for spec in LEGAL_AND_COMMON_FONTS:
    for p in spec.paths:
        if p.exists():
            FONT_MAP[spec.name] = p
            break


def _worker_init():
    """Per-process cache."""
    pass


def _gen_one(args: tuple) -> bool:
    """Generate a single image."""
    class_name, font_path_str, width, height, font_size, text, out_path = args
    try:
        font = ImageFont.truetype(font_path_str, font_size)
    except Exception:
        return False

    # Background: white to off-white
    bg = random.choice([
        (255, 255, 255), (252, 251, 245), (245, 245, 240),
        (250, 250, 250), (248, 248, 248),
    ])
    img = Image.new("RGB", (width, height), bg)
    draw = ImageDraw.Draw(img)

    # Text color: very dark gray to black
    tc = random.randint(0, 30)
    text_color = (tc, tc, tc)

    # Wrap text
    bbox = font.getbbox("A")
    char_w = max(1, (bbox[2] - bbox[0]) if bbox else font_size * 0.5)
    wrap_w = max(1, (width - 40) // char_w)
    lines = textwrap.wrap(text, width=wrap_w) or [""]

    # Measure and center vertically
    line_h = []
    for line in lines:
        bb = draw.textbbox((0, 0), line, font=font)
        line_h.append(bb[3] - bb[1] + 5)
    total_h = sum(line_h)
    y = max(10, (height - total_h) // 2)

    for idx, line in enumerate(lines):
        if y + line_h[idx] > height - 10:
            break
        bb = draw.textbbox((0, 0), line, font=font)
        w = bb[2] - bb[0]
        x = (width - w) // 2
        draw.text((x, y), line, fill=text_color, font=font)
        y += line_h[idx]

    img.save(out_path, quality=85)
    return True


def _build_tasks(class_name: str, font_path: Path, out_dir: Path, n: int) -> list[tuple]:
    tasks = []
    for i in range(n):
        text = random.choice(ALL_TEXTS)
        font_size = random.randint(18, 52)
        width = random.choice([600, 800, 1000, 1200, 1400, 1600])
        height = random.randint(200, 500)
        out_path = out_dir / f"{i:05d}.jpg"
        tasks.append((class_name, str(font_path), width, height, font_size, text, out_path))
    return tasks


def generate_class(class_name: str, n: int, out_root: Path) -> int:
    font_path = FONT_MAP.get(class_name)
    if font_path is None:
        print(f"  [SKIP] {class_name}: no font file found.")
        return 0

    out_dir = out_root / class_name
    out_dir.mkdir(parents=True, exist_ok=True)
    tasks = _build_tasks(class_name, font_path, out_dir, n)

    workers = max(1, mp.cpu_count())
    ok = 0
    with mp.Pool(workers) as pool:
        for result in tqdm(pool.imap_unordered(_gen_one, tasks), total=n, desc=class_name):
            if result:
                ok += 1
    return ok


def main() -> None:
    PER_CLASS = 5000
    OUT_ROOT = Path("dataset_aug_all")
    classes = [f.name for f in LEGAL_AND_COMMON_FONTS]

    total_target = len(classes) * PER_CLASS
    print(f"Generating {PER_CLASS} images × {len(classes)} classes = {total_target} total images")
    print(f"Using {mp.cpu_count()} CPU cores")
    print(f"Output: {OUT_ROOT.resolve()}\n")

    total_ok = 0
    for cls in classes:
        ok = generate_class(cls, PER_CLASS, OUT_ROOT)
        total_ok += ok
        print(f"  {cls}: {ok}/{PER_CLASS} done.\n")

    print(f"\n=== DONE ===")
    print(f"Total generated: {total_ok}/{total_target}")
    print(f"Output directory: {OUT_ROOT.resolve()}")


if __name__ == "__main__":
    main()
