"""Render realistic book / legal / form pages for the target fonts.

Pipeline
--------
1. Read each text corpus file (`text_corpus/{prose,legal,forms}.txt`).
2. For every class in `font_config.LEGAL_AND_COMMON_FONTS`:
      * Sample a random font file (regular or bold).
      * Sample a random layout template (book_page / legal_opinion / form).
      * Sample real text from the matching corpus.
      * Render with Pillow, applying scan-like effects.
      * Save to `dataset_realdocs/{train,val,test}/<ClassName>/NNNN.png`.

The output layout is ImageFolder-compatible so `torchvision.datasets.
ImageFolder` and `src.train` work without modification.

Augmentations (per image) to mimic real scans:

  * Background tint  - off-white / cream / light gray
  * Paper texture    - subtle low-frequency noise
  * Slight rotation  - +/- 1.5 deg
  * Perspective skew - small horizontal skew
  * Gaussian blur    - 0.0-0.5 px (ink bleed)
  * JPEG artefact    - saved at 75-95% quality in-memory then re-decoded
  * Per-line random brightness jitter

Usage:
    python -m src.generate_dataset --per-class 3000 --img-size 224
    python -m src.generate_dataset --per-class 500 --img-size 224 --val-frac 0.1
    python -m src.generate_dataset --only Times_New_Roman,Arial
"""

from __future__ import annotations

import argparse
import io
import random
import re
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Sequence

import numpy as np
from PIL import Image, ImageDraw, ImageFont, ImageFilter
from tqdm import tqdm

from .font_config import (DATASET_DIR, LEGAL_AND_COMMON_FONTS, TEXT_DIR,
                           FontSpec, all_class_names)

SEED = 42


# ---- Layout templates -----------------------------------------------------
@dataclass(frozen=True)
class Layout:
    name: str
    lines: tuple[int, int]
    body_size: tuple[int, int]
    header_size: tuple[int, int]
    header_prob: float
    justify: bool
    page_number_prob: float
    margins: tuple[int, int, int, int]   # top, right, bottom, left
    line_spacing: float
    corpus: str                          # which corpus file to draw from


LAYOUTS: dict[str, Layout] = {
    "book_page": Layout(
        name="book_page", lines=(6, 14), body_size=(18, 26),
        header_size=(26, 34), header_prob=0.4, justify=True,
        page_number_prob=0.3, margins=(40, 40, 40, 40),
        line_spacing=1.35, corpus="prose",
    ),
    "legal_opinion": Layout(
        name="legal_opinion", lines=(8, 18), body_size=(16, 20),
        header_size=(20, 28), header_prob=0.5, justify=True,
        page_number_prob=0.5, margins=(60, 50, 50, 50),
        line_spacing=1.5, corpus="legal",
    ),
    "form": Layout(
        name="form", lines=(3, 9), body_size=(16, 22),
        header_size=(18, 24), header_prob=0.7, justify=False,
        page_number_prob=0.0, margins=(30, 30, 30, 30),
        line_spacing=1.2, corpus="forms",
    ),
}


# ---- Text sampling --------------------------------------------------------
class TextBank:
    """Loads the corpus files once and provides random paragraph sampling."""

    # Split on sentence boundaries followed by whitespace + capital. We
    # also split on newlines as a fallback.
    _SENT_SPLIT = re.compile(r"(?<=[\.\!\?])\s+(?=[A-Z\"\'\(])")

    def __init__(self) -> None:
        self.paragraphs: dict[str, list[str]] = {}
        for cat in ("prose", "legal", "forms"):
            path = TEXT_DIR / f"{cat}.txt"
            if not path.exists():
                self.paragraphs[cat] = []
                continue
            text = path.read_text(encoding="utf-8", errors="ignore")
            paras = self._split_into_paragraphs(text)
            # Keep paragraphs of realistic length; allow wide range.
            self.paragraphs[cat] = [
                p for p in paras if 40 <= len(p) <= 1500
            ]

    def _split_into_paragraphs(self, text: str) -> list[str]:
        """Split a possibly whitespace-collapsed text into pseudo-paragraphs.

        Because the downloader normalizes whitespace, the file is one
        huge line. We split into sentences first, then group 2-5
        sentences into "paragraphs" of 60-600 chars.
        """
        # Split on sentence terminators followed by capital letter or quote.
        sentences = [s.strip() for s in self._SENT_SPLIT.split(text) if s.strip()]
        if not sentences:
            return []

        paragraphs: list[str] = []
        i = 0
        n = len(sentences)
        while i < n:
            # Take 2-5 sentences per paragraph
            size = random.randint(2, 5)
            chunk = sentences[i: i + size]
            i += size
            if not chunk:
                continue
            para = " ".join(chunk)
            # If too short, grab more sentences until it hits 80 chars.
            while len(para) < 80 and i < n:
                para += " " + sentences[i]
                i += 1
            if 40 <= len(para) <= 1500:
                paragraphs.append(para)
        return paragraphs

    def sample(self, category: str, min_chars: int = 60,
               max_chars: int = 500) -> str:
        paras = self.paragraphs.get(category) or self.paragraphs.get("prose") or []
        if not paras:
            return ("The quick brown fox jumps over the lazy dog. " * 8).strip()
        # Try a few candidates, take the first one that fits the size window.
        for _ in range(8):
            p = random.choice(paras)
            if min_chars <= len(p) <= max_chars:
                return p
        return random.choice(paras)

    @property
    def sizes(self) -> dict[str, int]:
        return {k: len(v) for k, v in self.paragraphs.items()}


# ---- Background / scan effects -------------------------------------------
_BG_TINTS = [
    (255, 255, 255),  # bright white
    (252, 251, 245),  # warm cream
    (245, 245, 240),  # off-white
    (240, 240, 240),  # light gray
    (235, 232, 225),  # aged paper
]


def _paper_texture(size: tuple[int, int], intensity: float) -> Image.Image:
    """Return a low-frequency grayscale noise image simulating paper grain."""
    h, w = size[1], size[0]
    # Generate low-res noise then upscale so the texture is smooth, not pixel.
    low_h, low_w = max(1, h // 16), max(1, w // 16)
    noise = np.random.normal(0, intensity, (low_h, low_w)).astype(np.float32)
    img = Image.fromarray(noise, mode="F").resize((w, h), Image.BICUBIC)
    arr = np.asarray(img)
    arr = np.clip(arr + 128, 0, 255).astype(np.uint8)
    return Image.fromarray(arr, mode="L").convert("RGB")


def _add_scan_effects(img: Image.Image, layout: Layout) -> Image.Image:
    """Apply the post-render scan effects in-place on a copy of the image."""
    # 1. JPEG artefact (round-trip through BytesIO).
    buf = io.BytesIO()
    img.save(buf, format="JPEG", quality=random.randint(75, 95))
    img = Image.open(buf).convert("RGB")

    # 2. Small rotation.
    if random.random() < 0.9:
        angle = random.uniform(-1.5, 1.5)
        img = img.rotate(angle, resample=Image.BICUBIC, fillcolor=(255, 255, 255))

    # 3. Slight Gaussian blur (ink bleed).
    if random.random() < 0.5:
        radius = random.uniform(0.0, 0.5)
        if radius > 0.05:
            img = img.filter(ImageFilter.GaussianBlur(radius=radius))

    return img


# ---- Rendering helpers ----------------------------------------------------
def _wrap_for_width(draw: ImageDraw.ImageDraw, text: str,
                    font: ImageFont.FreeTypeFont, max_w: int) -> list[str]:
    """Greedy word-wrap; respects explicit newlines."""
    out: list[str] = []
    for paragraph in text.split("\n"):
        words = paragraph.split()
        if not words:
            out.append("")
            continue
        line = words[0]
        for w in words[1:]:
            trial = line + " " + w
            bbox = draw.textbbox((0, 0), trial, font=font)
            if bbox[2] - bbox[0] <= max_w:
                line = trial
            else:
                out.append(line)
                line = w
        out.append(line)
    return out


def _justify_line(line: str, draw: ImageDraw.ImageDraw,
                  font: ImageFont.FreeTypeFont, target_w: int) -> str:
    """Best-effort justification: spread spaces so the line is target_w wide."""
    words = line.split()
    if len(words) < 3:
        return line
    bbox = draw.textbbox((0, 0), line, font=font)
    cur_w = bbox[2] - bbox[0]
    gap = target_w - cur_w
    if gap <= 0:
        return line
    extra = gap // (len(words) - 1) // 4  # px of extra space per gap
    if extra < 1:
        return line
    return (" " * 1).join(words).replace(" ", " " + " " * (1 + extra))


def _measure(draw: ImageDraw.ImageDraw, text: str, font: ImageFont.FreeTypeFont
             ) -> tuple[int, int]:
    bbox = draw.textbbox((0, 0), text, font=font)
    return bbox[2] - bbox[0], bbox[3] - bbox[1]


def _render_layout(layout: Layout, lines: list[str], header: str | None,
                   font_regular: ImageFont.FreeTypeFont,
                   font_bold: ImageFont.FreeTypeFont,
                   img_size: tuple[int, int]) -> Image.Image:
    """Compose a single page with the given text and fonts."""
    # 1. Pick background.
    bg = random.choice(_BG_TINTS)
    img = Image.new("RGB", img_size, color=bg)
    # 2. Overlay paper texture.
    img = Image.blend(img, _paper_texture(img_size, 4.0), alpha=random.uniform(0.04, 0.12))

    draw = ImageDraw.Draw(img)
    mt, mr, mb, ml = layout.margins
    usable_w = img_size[0] - ml - mr
    x_left = ml
    y = mt

    # Optional section header in bold.
    if header and random.random() < layout.header_prob:
        h_size = random.randint(*layout.header_size)
        try:
            font_h = font_bold.font_variant(size=h_size)
        except Exception:
            font_h = ImageFont.truetype(font_bold.path, h_size)
        # Truncate header to fit.
        while _measure(draw, header, font_h)[0] > usable_w and len(header) > 5:
            header = header[:-2]
        if _measure(draw, header, font_h)[0] <= usable_w:
            draw.text((x_left, y), header, fill=(0, 0, 0), font=font_h)
            y += int(h_size * 1.6)
            # Underline.
            uw, _ = _measure(draw, header, font_h)
            draw.line([(x_left, y - 4), (x_left + uw, y - 4)],
                      fill=(0, 0, 0), width=1)
            y += 10

    # Body lines.
    body_size = random.randint(*layout.body_size)
    try:
        font_body = font_regular.font_variant(size=body_size)
    except Exception:
        font_body = ImageFont.truetype(font_regular.path, body_size)

    line_h = int(body_size * layout.line_spacing)
    for line in lines:
        if y + line_h > img_size[1] - mb:
            break
        if not line:
            y += line_h
            continue
        if layout.justify:
            line = _justify_line(line, draw, font_body, usable_w)
        draw.text((x_left, y), line, fill=(0, 0, 0), font=font_body)
        y += line_h

    # Optional page number in the bottom-right.
    if random.random() < layout.page_number_prob:
        pn = str(random.randint(1, 999))
        try:
            font_pn = font_regular.font_variant(size=max(8, body_size - 6))
        except Exception:
            font_pn = ImageFont.truetype(font_regular.path, max(8, body_size - 6))
        pw, ph = _measure(draw, pn, font_pn)
        draw.text((img_size[0] - mr - pw, img_size[1] - mb - ph + 4),
                  pn, fill=(80, 80, 80), font=font_pn)

    return img


# ---- Per-image generation -------------------------------------------------
def _generate_one(spec: FontSpec, font_paths: list[Path], bank: TextBank,
                  img_size: tuple[int, int], split: str, idx: int,
                  out_dir: Path) -> bool:
    """Render and save one image. Returns True on success."""
    if not font_paths:
        return False
    regular_path = font_paths[0]
    bold_path = font_paths[1] if len(font_paths) > 1 else font_paths[0]
    body_size_hint = random.randint(18, 26)
    try:
        font_reg = ImageFont.truetype(str(regular_path), body_size_hint)
        font_bld = ImageFont.truetype(str(bold_path), body_size_hint)
    except OSError as e:
        print(f"  font load failed for {spec.name}: {e}")
        return False

    layout = LAYOUTS[random.choice(list(LAYOUTS))]
    text = bank.sample(layout.corpus)
    header = None
    if layout.header_prob > 0:
        # Try to pick the first 5 words as a "header".
        header = " ".join(text.split()[:5]).rstrip(",.;:") if text else None
    body = text

    # Build the wrapped line list directly from the raw text.
    tmp = Image.new("RGB", img_size, color=(255, 255, 255))
    draw = ImageDraw.Draw(tmp)
    mt, mr, mb, ml = layout.margins
    usable_w = img_size[0] - ml - mr
    n_lines = random.randint(*layout.lines)
    # Wrap the entire body, then truncate to n_lines.
    wrapped = _wrap_for_width(draw, body, font_reg, usable_w)
    if len(wrapped) > n_lines:
        wrapped = wrapped[:n_lines]

    try:
        img = _render_layout(layout, wrapped, header, font_reg, font_bld, img_size)
    except Exception as e:
        print(f"  render failed for {spec.name} #{idx}: {e}")
        return False

    img = _add_scan_effects(img, layout)

    out_path = out_dir / f"{idx:05d}.jpg"
    img.save(out_path, format="JPEG", quality=random.randint(80, 95))
    return True


# ---- Top-level driver -----------------------------------------------------
def _seed_all(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)


def _splits_for(total: int, val_frac: float, test_frac: float
                ) -> list[tuple[str, int]]:
    """Return [(split_name, count), ...] honouring val/test fractions."""
    n_test = int(total * test_frac) if test_frac > 0 else 0
    n_val = int(total * val_frac)
    n_train = total - n_test - n_val
    out = [("train", n_train)]
    if n_val:
        out.append(("val", n_val))
    if n_test:
        out.append(("test", n_test))
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--per-class", type=int, default=3000)
    parser.add_argument("--img-size", type=int, default=224)
    parser.add_argument("--val-frac", type=float, default=0.15)
    parser.add_argument("--test-frac", type=float, default=0.05)
    parser.add_argument("--out", type=Path, default=DATASET_DIR)
    parser.add_argument("--only", type=str, default="",
                        help="Comma-separated class names (default: all).")
    parser.add_argument("--seed", type=int, default=SEED)
    args = parser.parse_args()

    _seed_all(args.seed)
    img_size = (args.img_size, args.img_size)

    bank = TextBank()
    print("Text corpora available:")
    for cat, n in bank.sizes.items():
        flag = "OK" if n > 0 else "EMPTY (run: python -m src.download_text)"
        print(f"  {cat:<6}  {n:>6} paragraphs  [{flag}]")

    selected = list(LEGAL_AND_COMMON_FONTS)
    if args.only:
        wanted = {s.strip() for s in args.only.split(",") if s.strip()}
        selected = [s for s in selected if s.name in wanted]
        if not selected:
            print(f"No matching classes for --only={args.only!r}", file=sys.stderr)
            sys.exit(1)

    # Verify the on-disk fonts exist for every selected class.
    usable: list[tuple[FontSpec, list[Path]]] = []
    for spec in selected:
        present = [p for p in spec.paths if p.exists() and p.stat().st_size > 0]
        if not present:
            print(f"  [skip] {spec.name}: no .ttf files in {spec.paths[0].parent}")
            continue
        usable.append((spec, present))
    if not usable:
        print("No fonts available. Run: python -m src.download_fonts", file=sys.stderr)
        sys.exit(2)
    print(f"\nGenerating {args.per_class} image(s) per class "
          f"for {len(usable)} class(es) into {args.out} ...\n")

    splits = _splits_for(args.per_class, args.val_frac, args.test_frac)
    print("Split sizes per class:", {s: c for s, c in splits})

    counts: dict[str, dict[str, int]] = {}
    for spec, paths in usable:
        cls_dir = args.out  # placeholder
        counts[spec.name] = {}
        for split, n in splits:
            out_dir = args.out / split / spec.name
            out_dir.mkdir(parents=True, exist_ok=True)
            ok = 0
            for i in tqdm(range(n), desc=f"{spec.name}/{split}"):
                if _generate_one(spec, paths, bank, img_size, split, i, out_dir):
                    ok += 1
            counts[spec.name][split] = ok

    print("\nDone. Counts per class:")
    for cls, by_split in counts.items():
        line = "  " + cls + ": " + "  ".join(
            f"{s}={by_split.get(s, 0)}" for s, _ in splits
        )
        print(line)


if __name__ == "__main__":
    main()
