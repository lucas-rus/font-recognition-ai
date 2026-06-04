"""Generate diverse, mixed-layout document images per font.

Adds variety to combat metric-twins confusion (Arial vs Verdana vs Open_Sans etc.):

  * Mixed font sizes  (heading + body in one image)
  * Variable line spacing (1.0x, 1.2x, 1.5x, 2.0x)
  * Variable margins  (tight / standard / wide)
  * Variable text color  (warm / cool / neutral tints)
  * Random bold spans within paragraphs
  * Multiple alignments  (left / center / right)
  * Multiple aspect ratios (portrait, square, landscape)
  * Optional background tints (white / cream / light gray)

The generator can be re-run safely: it counts existing files and only
adds the missing images up to a target.

Usage:
    python generate_diverse_docs.py --per-class 4000
"""

from __future__ import annotations

import argparse
import multiprocessing as mp
import random
import re
import textwrap
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont
from tqdm import tqdm

from src.font_config import LEGAL_AND_COMMON_FONTS, TEXT_DIR

SEED = 47
random.seed(SEED)


def _load_texts() -> list[str]:
    texts: list[str] = []
    for name in ("prose.txt", "legal.txt", "forms.txt"):
        p = TEXT_DIR / name
        if p.exists():
            txt = p.read_text(encoding="utf-8", errors="ignore")
            paras = [s.strip() for s in txt.split("\n\n") if 60 <= len(s.strip()) <= 800]
            texts.extend(paras)
            sents = re.split(r"(?<=[.!?])\s+", txt)
            texts.extend([s.strip() for s in sents if 20 <= len(s.strip()) <= 200])
    if not texts:
        texts = ["The quick brown fox jumps over the lazy dog. " * 10]
    return texts


# Make copies of long-enough paragraphs to have plenty to work with.
ALL_TEXTS = _load_texts() * 4
random.shuffle(ALL_TEXTS)

FONT_MAP: dict[str, Path] = {}
for spec in LEGAL_AND_COMMON_FONTS:
    for p in spec.paths:
        if p.exists():
            FONT_MAP[spec.name] = p
            break


# Background tints and text-color tints sampled to mimic real documents
BG_OPTIONS: list[tuple[int, int, int]] = [
    (255, 255, 255),  # pure white
    (252, 251, 245),  # very faint warm
    (248, 248, 248),  # very faint cool
    (245, 245, 240),  # cream
    (240, 240, 240),  # light gray
    (250, 245, 240),  # warm cream
    (250, 248, 255),  # cool cream
    (255, 255, 252),  # off-white
    (243, 246, 248),  # very faint blue
    (252, 248, 240),  # paper
]

TEXT_COLORS: list[tuple[int, int, int]] = [
    (0, 0, 0),  # pure black
    (15, 15, 15),
    (25, 25, 25),
    (10, 10, 30),  # slightly cool
    (30, 10, 10),  # slightly warm
    (20, 20, 20),
    (40, 40, 40),  # dark gray
    (5, 5, 20),  # ink-blue
    (25, 5, 5),  # ink-red
    (0, 0, 10),  # near black
]

# Slightly tinted text — these push the model to be robust to color shifts.
TINTED_TEXT_OPTIONS: list[tuple[int, int, int]] = [
    (10, 10, 40),
    (40, 10, 10),
    (10, 40, 10),
    (30, 30, 60),
    (60, 30, 30),
    (50, 0, 0),
    (0, 0, 50),
    (20, 20, 50),
    (40, 20, 0),
    (0, 0, 0),
]


def _line_height_for(font: ImageFont.FreeTypeFont, multiplier: float) -> int:
    bbox = font.getbbox("Ag")
    base = max(1, (bbox[3] - bbox[1]) if bbox else 24)
    return int(base * multiplier)


def _wrap_for_width(font: ImageFont.FreeTypeFont, text: str, width: int) -> list[str]:
    bbox = font.getbbox("A")
    char_w = max(1, (bbox[2] - bbox[0]) if bbox else 16)
    wrap_w = max(10, (width - 40) // char_w)
    return textwrap.wrap(text, width=wrap_w) or [""]


def _try_load_bold(font_path: Path, size: int):
    """Try common bold suffixes for the given font file."""
    candidates = [
        str(font_path).replace("-Regular", "-Bold"),
        str(font_path).replace("Regular.ttf", "Bold.ttf"),
    ]
    for c in candidates:
        if Path(c).exists():
            try:
                return ImageFont.truetype(c, size)
            except Exception:
                pass
    return None


def _draw_paragraph(
    draw: ImageDraw.ImageDraw,
    text: str,
    font: ImageFont.FreeTypeFont,
    bold_font: ImageFont.FreeTypeFont | None,
    *,
    x_left: int,
    x_right: int,
    y: int,
    bottom: int,
    line_h_mult: float,
    alignment: str,
    use_bold: bool,
    text_color: tuple[int, int, int],
) -> int:
    """Draw a paragraph and return the new y position. Returns y unchanged if
    no room remains."""
    width = x_right - x_left
    lines = _wrap_for_width(font, text, width)
    line_h = _line_height_for(font, line_h_mult)

    for line in lines:
        if y + line_h > bottom:
            return y
        # optionally render half of a line in bold
        if use_bold and bold_font is not None and random.random() < 0.3 and len(line) > 8:
            cut = random.randint(4, len(line) - 4)
            left_part = line[:cut]
            right_part = line[cut:]
            bb_l = draw.textbbox((0, 0), left_part, font=font)
            w_l = bb_l[2] - bb_l[0]
            bb_full = draw.textbbox((0, 0), line, font=font)
            w_full = bb_full[2] - bb_full[0]
            if alignment == "left":
                x = x_left
            elif alignment == "right":
                x = x_right - w_full
            else:  # center
                x = x_left + (width - w_full) // 2
            draw.text((x, y), left_part, fill=text_color, font=bold_font)
            draw.text((x + w_l, y), right_part, fill=text_color, font=font)
        else:
            bb = draw.textbbox((0, 0), line, font=font)
            w = bb[2] - bb[0]
            if alignment == "left":
                x = x_left
            elif alignment == "right":
                x = x_right - w
            else:  # center
                x = x_left + (width - w) // 2
            draw.text((x, y), line, fill=text_color, font=font)
        y += line_h
    return y


def _gen_diverse(args: tuple) -> bool:
    class_name, font_path_str, idx, out_dir = args
    try:
        # Font size — extend up to 60px so the model sees large body text
        # (real Word documents often use 30-60px).  Previous range 16-42
        # missed the size regime the user has in their real documents.
        font_size = random.randint(18, 60)
        font = ImageFont.truetype(font_path_str, font_size)
        bold_font = _try_load_bold(Path(font_path_str), font_size)
    except Exception:
        return False

    # Layout parameters with strong diversity — truly random sizes.
    # Width / height are random integers, not a small set of choices.
    # Capped at Full HD (1920 x 1080) per user request.
    # Aspect ratio constrained to 0.25-4.0 to avoid super-thin strips.
    MAX_W, MAX_H = 1920, 1080
    MIN_W, MIN_H = 220, 140
    while True:
        width = random.randint(MIN_W, MAX_W)
        height = random.randint(MIN_H, MAX_H)
        ar = width / height
        if 0.25 <= ar <= 4.0:
            break
    margin = random.randint(4, 90)
    line_mult = random.uniform(1.05, 2.0)
    alignment = random.choice(["left", "left", "left", "center", "right"])
    bg = random.choice(BG_OPTIONS)
    use_tinted = random.random() < 0.25
    text_color = random.choice(TINTED_TEXT_OPTIONS if use_tinted else TEXT_COLORS)
    use_heading = random.random() < 0.45  # 45% of images have a heading
    use_bold = random.random() < 0.35

    img = Image.new("RGB", (width, height), bg)
    draw = ImageDraw.Draw(img)

    x_left = margin
    x_right = width - margin
    y = margin

    # Optional heading — bigger, bold, with extra space below.
    if use_heading:
        try:
            heading_size = int(font_size * random.uniform(1.4, 1.9))
            heading_font = ImageFont.truetype(font_path_str, heading_size)
            heading_bold = _try_load_bold(Path(font_path_str), heading_size) or heading_font
        except Exception:
            heading_font = font
            heading_bold = font
        heading_text = random.choice(ALL_TEXTS)
        # Trim heading to a short title (4-7 words).
        words = heading_text.split()
        if len(words) > 7:
            heading_text = " ".join(words[: random.randint(4, 7)])
        y = _draw_paragraph(
            draw,
            heading_text,
            heading_font,
            heading_bold,
            x_left=x_left,
            x_right=x_right,
            y=y,
            bottom=height - margin,
            line_h_mult=1.1,
            alignment=alignment,
            use_bold=False,
            text_color=text_color,
        )
        y += int(font_size * 0.6)  # extra space after heading

    # 1–3 body paragraphs
    n_para = random.randint(1, 3)
    for _ in range(n_para):
        if y + 20 > height - margin:
            break
        text = random.choice(ALL_TEXTS)
        y = _draw_paragraph(
            draw,
            text,
            font,
            bold_font,
            x_left=x_left,
            x_right=x_right,
            y=y,
            bottom=height - margin,
            line_h_mult=line_mult,
            alignment=alignment,
            use_bold=use_bold,
            text_color=text_color,
        )
        y += int(font_size * 0.4)  # paragraph break

    if y <= margin + 5:
        # Empty image — bail.
        return False

    img.save(Path(out_dir) / f"{idx:05d}.jpg", quality=92)
    return True


def generate_class(class_name: str, font_path: Path, out_dir: Path, n: int) -> int:
    out_dir.mkdir(parents=True, exist_ok=True)
    existing = len(list(out_dir.glob("*.jpg")))
    if existing >= n:
        return 0
    needed = n - existing
    tasks = [
        (class_name, str(font_path), existing + i, str(out_dir))
        for i in range(needed)
    ]
    ok = 0
    workers = max(1, mp.cpu_count())
    with mp.Pool(workers) as pool:
        for r in tqdm(
            pool.imap_unordered(_gen_diverse, tasks),
            total=needed,
            desc=class_name,
        ):
            if r:
                ok += 1
    return ok


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--per-class", type=int, default=4000,
                        help="Target number of images per class.")
    parser.add_argument("--out", type=Path, default=Path("dataset_aug_all"),
                        help="Output root directory.")
    args = parser.parse_args()

    out_root = args.out
    per_class = args.per_class

    print(f"Targeting {per_class} images per class (existing files are kept).")
    print(f"Output: {out_root.resolve()}")
    print(f"CPU cores: {mp.cpu_count()}\n")

    total_target = len(LEGAL_AND_COMMON_FONTS) * per_class
    total_ok = 0
    for spec in LEGAL_AND_COMMON_FONTS:
        fp = FONT_MAP.get(spec.name)
        if fp is None:
            print(f"  [SKIP] {spec.name}: no font file found.")
            continue
        out = out_root / spec.name
        before = len(list(out.glob("*.jpg")))
        ok = generate_class(spec.name, fp, out, per_class)
        after = len(list(out.glob("*.jpg")))
        added = after - before
        total_ok += added
        print(f"  {spec.name}: +{added} new images, total now {after}")

    print(f"\n=== DONE ===")
    print(f"New images added: {total_ok}")
    print(f"Target total: {total_target}")


if __name__ == "__main__":
    main()
