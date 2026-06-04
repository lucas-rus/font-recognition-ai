"""Generate full-page synthetic documents and extract random crops for training.

This is the key fix for the distribution mismatch: instead of generating
only 224x224 dense patches, we render realistic full-page documents
(A4 / US Letter proportions at various resolutions) and then extract
random 224x224 crops during training.  This teaches the model to recognise
fonts from arbitrary regions of a larger page, including sparse single-line
areas and margin-heavy layouts.

New layouts added:
  * single_line       – one line of text centred on a white canvas
  * sparse_paragraph  – a single short paragraph with large margins
  * full_page_a4      – multi-paragraph A4-like page with header/footer
  * full_page_letter  – US-Letter-like page
  * scanned_page      – like full_page_a4 but with heavy scan artifacts

Usage:
    python -m src.generate_fullpage_dataset --per-class 2000 --out dataset_fullpage
"""

from __future__ import annotations

import argparse
import io
import math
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


# ---- Extended layout templates --------------------------------------------
@dataclass(frozen=True)
class Layout:
    name: str
    page_size: tuple[int, int]          # (width, height) in px
    lines: tuple[int, int]              # min/max body lines
    body_size: tuple[int, int]
    header_size: tuple[int, int]
    header_prob: float
    justify: bool
    page_number_prob: float
    margins: tuple[int, int, int, int]  # top, right, bottom, left
    line_spacing: float
    corpus: str


LAYOUTS: dict[str, Layout] = {
    # Original dense 224x224 layouts (kept for compatibility)
    "book_page": Layout(
        name="book_page", page_size=(224, 224), lines=(6, 14),
        body_size=(18, 26), header_size=(26, 34), header_prob=0.4,
        justify=True, page_number_prob=0.3,
        margins=(40, 40, 40, 40), line_spacing=1.35, corpus="prose",
    ),
    "legal_opinion": Layout(
        name="legal_opinion", page_size=(224, 224), lines=(8, 18),
        body_size=(16, 20), header_size=(20, 28), header_prob=0.5,
        justify=True, page_number_prob=0.5,
        margins=(60, 50, 50, 50), line_spacing=1.5, corpus="legal",
    ),
    "form": Layout(
        name="form", page_size=(224, 224), lines=(3, 9),
        body_size=(16, 22), header_size=(18, 24), header_prob=0.7,
        justify=False, page_number_prob=0.0,
        margins=(30, 30, 30, 30), line_spacing=1.2, corpus="forms",
    ),
    # NEW sparse / full-page layouts
    "single_line": Layout(
        name="single_line", page_size=(800, 200), lines=(1, 1),
        body_size=(28, 48), header_size=(0, 0), header_prob=0.0,
        justify=False, page_number_prob=0.0,
        margins=(60, 60, 60, 60), line_spacing=1.0, corpus="prose",
    ),
    "sparse_paragraph": Layout(
        name="sparse_paragraph", page_size=(600, 400), lines=(3, 6),
        body_size=(20, 32), header_size=(24, 32), header_prob=0.3,
        justify=True, page_number_prob=0.0,
        margins=(80, 80, 80, 80), line_spacing=1.5, corpus="prose",
    ),
    "full_page_a4": Layout(
        name="full_page_a4", page_size=(900, 1273), lines=(20, 40),
        body_size=(18, 26), header_size=(24, 32), header_prob=0.6,
        justify=True, page_number_prob=0.4,
        margins=(100, 100, 100, 100), line_spacing=1.4, corpus="prose",
    ),
    "full_page_letter": Layout(
        name="full_page_letter", page_size=(930, 1200), lines=(20, 40),
        body_size=(18, 26), header_size=(24, 32), header_prob=0.6,
        justify=True, page_number_prob=0.4,
        margins=(100, 100, 100, 100), line_spacing=1.4, corpus="legal",
    ),
    "scanned_page": Layout(
        name="scanned_page", page_size=(900, 1273), lines=(18, 35),
        body_size=(16, 24), header_size=(22, 30), header_prob=0.5,
        justify=True, page_number_prob=0.3,
        margins=(90, 90, 90, 90), line_spacing=1.45, corpus="prose",
    ),
}


# ---- Text sampling --------------------------------------------------------
class TextBank:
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
            self.paragraphs[cat] = [p for p in paras if 40 <= len(p) <= 1500]

    def _split_into_paragraphs(self, text: str) -> list[str]:
        sentences = [s.strip() for s in self._SENT_SPLIT.split(text) if s.strip()]
        if not sentences:
            return []
        paragraphs: list[str] = []
        i = 0
        n = len(sentences)
        while i < n:
            size = random.randint(2, 5)
            chunk = sentences[i:i + size]
            i += size
            if not chunk:
                continue
            para = " ".join(chunk)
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
        for _ in range(8):
            p = random.choice(paras)
            if min_chars <= len(p) <= max_chars:
                return p
        return random.choice(paras)

    def sample_many(self, category: str, n_sentences: int) -> str:
        paras = self.paragraphs.get(category) or self.paragraphs.get("prose") or []
        if not paras:
            return ("The quick brown fox jumps over the lazy dog. " * 8).strip()
        sentences = []
        for p in random.sample(paras, min(n_sentences, len(paras))):
            sents = [s.strip() for s in self._SENT_SPLIT.split(p) if s.strip()]
            sentences.extend(sents)
        if not sentences:
            return random.choice(paras)
        return " ".join(random.sample(sentences, min(n_sentences, len(sentences))))

    @property
    def sizes(self) -> dict[str, int]:
        return {k: len(v) for k, v in self.paragraphs.items()}


# ---- Background / scan effects -------------------------------------------
_BG_TINTS = [
    (255, 255, 255),
    (252, 251, 245),
    (245, 245, 240),
    (240, 240, 240),
    (235, 232, 225),
    (250, 248, 240),
    (230, 230, 230),
]


def _paper_texture(size: tuple[int, int], intensity: float) -> Image.Image:
    h, w = size[1], size[0]
    low_h, low_w = max(1, h // 16), max(1, w // 16)
    noise = np.random.normal(0, intensity, (low_h, low_w)).astype(np.float32)
    img = Image.fromarray(noise, mode="F").resize((w, h), Image.BICUBIC)
    arr = np.asarray(img)
    arr = np.clip(arr + 128, 0, 255).astype(np.uint8)
    return Image.fromarray(arr, mode="L").convert("RGB")


def _add_scan_effects(img: Image.Image, layout: Layout,
                      heavy: bool = False) -> Image.Image:
    # 1. JPEG artefact
    buf = io.BytesIO()
    quality = random.randint(65, 90) if heavy else random.randint(75, 95)
    img.save(buf, format="JPEG", quality=quality)
    img = Image.open(buf).convert("RGB")

    # 2. Rotation
    if random.random() < (0.95 if heavy else 0.9):
        angle = random.uniform(-2.0, 2.0) if heavy else random.uniform(-1.5, 1.5)
        img = img.rotate(angle, resample=Image.BICUBIC, fillcolor=(255, 255, 255))

    # 3. Gaussian blur
    if random.random() < (0.7 if heavy else 0.5):
        radius = random.uniform(0.0, 0.8) if heavy else random.uniform(0.0, 0.5)
        if radius > 0.05:
            img = img.filter(ImageFilter.GaussianBlur(radius=radius))

    # 4. Heavy noise for scanned_page
    if heavy:
        arr = np.array(img, dtype=np.float32)
        noise = np.random.normal(0, random.uniform(2, 6), arr.shape)
        arr = np.clip(arr + noise, 0, 255).astype(np.uint8)
        img = Image.fromarray(arr)

    # 5. Subtle skew / perspective warp (simulate page curl)
    if heavy and random.random() < 0.4:
        img = _perspective_skew(img)

    return img


def _perspective_skew(img: Image.Image) -> Image.Image:
    """Apply a mild perspective warp to simulate a scanned page."""
    w, h = img.size
    # Random mild skew: shift top/bottom corners by up to 2% of width
    max_dx = int(w * 0.02)
    dx_tl = random.randint(-max_dx, max_dx)
    dx_tr = random.randint(-max_dx, max_dx)
    dx_bl = random.randint(-max_dx, max_dx)
    dx_br = random.randint(-max_dx, max_dx)
    coeffs = _find_coeffs(
        [(dx_tl, 0), (w + dx_tr, 0), (w + dx_br, h), (dx_bl, h)],
        [(0, 0), (w, 0), (w, h), (0, h)],
    )
    return img.transform((w, h), Image.Transform.PERSPECTIVE,
                         coeffs, Image.BICUBIC)


def _find_coeffs(pa, pb):
    """Solve for perspective transform coefficients."""
    matrix = []
    for p1, p2 in zip(pa, pb):
        matrix.append([p1[0], p1[1], 1, 0, 0, 0, -p2[0]*p1[0], -p2[0]*p1[1]])
        matrix.append([0, 0, 0, p1[0], p1[1], 1, -p2[1]*p1[0], -p2[1]*p1[1]])
    a = np.matrix(matrix, dtype=float)
    b = np.array(pb).reshape(8, 1)
    res = np.dot(np.linalg.inv(a.T * a) * a.T, b)
    return np.array(res).reshape(8).tolist()


# ---- Rendering helpers ----------------------------------------------------
def _wrap_for_width(draw: ImageDraw.ImageDraw, text: str,
                    font: ImageFont.FreeTypeFont, max_w: int) -> list[str]:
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
    words = line.split()
    if len(words) < 3:
        return line
    bbox = draw.textbbox((0, 0), line, font=font)
    cur_w = bbox[2] - bbox[0]
    gap = target_w - cur_w
    if gap <= 0:
        return line
    extra = gap // (len(words) - 1) // 4
    if extra < 1:
        return line
    return (" " * 1).join(words).replace(" ", " " + " " * (1 + extra))


def _measure(draw: ImageDraw.ImageDraw, text: str, font: ImageFont.FreeTypeFont
             ) -> tuple[int, int]:
    bbox = draw.textbbox((0, 0), text, font=font)
    return bbox[2] - bbox[0], bbox[3] - bbox[1]


def _render_layout(layout: Layout, lines: list[str], header: str | None,
                   font_regular: ImageFont.FreeTypeFont,
                   font_bold: ImageFont.FreeTypeFont) -> Image.Image:
    bg = random.choice(_BG_TINTS)
    img = Image.new("RGB", layout.page_size, color=bg)
    img = Image.blend(img, _paper_texture(layout.page_size, 4.0),
                      alpha=random.uniform(0.03, 0.10))

    draw = ImageDraw.Draw(img)
    mt, mr, mb, ml = layout.margins
    usable_w = layout.page_size[0] - ml - mr
    y = mt

    if header and random.random() < layout.header_prob:
        h_size = random.randint(*layout.header_size)
        try:
            font_h = font_bold.font_variant(size=h_size)
        except Exception:
            font_h = ImageFont.truetype(font_bold.path, h_size)
        while _measure(draw, header, font_h)[0] > usable_w and len(header) > 5:
            header = header[:-2]
        if _measure(draw, header, font_h)[0] <= usable_w:
            draw.text((ml, y), header, fill=(0, 0, 0), font=font_h)
            y += int(h_size * 1.6)
            uw, _ = _measure(draw, header, font_h)
            draw.line([(ml, y - 4), (ml + uw, y - 4)], fill=(0, 0, 0), width=1)
            y += 10

    body_size = random.randint(*layout.body_size)
    try:
        font_body = font_regular.font_variant(size=body_size)
    except Exception:
        font_body = ImageFont.truetype(font_regular.path, body_size)

    line_h = int(body_size * layout.line_spacing)
    for line in lines:
        if y + line_h > layout.page_size[1] - mb:
            break
        if not line:
            y += line_h
            continue
        if layout.justify:
            line = _justify_line(line, draw, font_body, usable_w)
        draw.text((ml, y), line, fill=(0, 0, 0), font=font_body)
        y += line_h

    if random.random() < layout.page_number_prob:
        pn = str(random.randint(1, 999))
        try:
            font_pn = font_regular.font_variant(size=max(8, body_size - 6))
        except Exception:
            font_pn = ImageFont.truetype(font_regular.path, max(8, body_size - 6))
        pw, ph = _measure(draw, pn, font_pn)
        draw.text((layout.page_size[0] - mr - pw, layout.page_size[1] - mb - ph + 4),
                  pn, fill=(80, 80, 80), font=font_pn)

    return img


# ---- Per-image generation -------------------------------------------------
def _generate_one(spec: FontSpec, font_paths: list[Path], bank: TextBank,
                  layout: Layout, idx: int, out_dir: Path) -> bool:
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

    # Pick text length based on layout
    if layout.name == "single_line":
        text = bank.sample_many(layout.corpus, n_sentences=random.randint(1, 3))
        header = None
    elif layout.name in ("sparse_paragraph",):
        text = bank.sample(layout.corpus, min_chars=200, max_chars=800)
        header = " ".join(text.split()[:5]).rstrip(",.;:") if text else None
    else:
        text = bank.sample(layout.corpus, min_chars=400, max_chars=1200)
        header = " ".join(text.split()[:5]).rstrip(",.;:") if text else None

    tmp = Image.new("RGB", layout.page_size, color=(255, 255, 255))
    draw = ImageDraw.Draw(tmp)
    mt, mr, mb, ml = layout.margins
    usable_w = layout.page_size[0] - ml - mr
    n_lines = random.randint(*layout.lines)
    wrapped = _wrap_for_width(draw, text, font_reg, usable_w)
    if len(wrapped) > n_lines:
        wrapped = wrapped[:n_lines]

    try:
        img = _render_layout(layout, wrapped, header, font_reg, font_bld)
    except Exception as e:
        print(f"  render failed for {spec.name} #{idx}: {e}")
        return False

    heavy = layout.name == "scanned_page"
    img = _add_scan_effects(img, layout, heavy=heavy)

    out_path = out_dir / f"{idx:05d}.jpg"
    img.save(out_path, format="JPEG", quality=random.randint(75, 95))
    return True


# ---- Top-level driver -----------------------------------------------------
def _seed_all(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)


def _splits_for(total: int, val_frac: float, test_frac: float
                ) -> list[tuple[str, int]]:
    n_test = int(total * test_frac) if test_frac > 0 else 0
    n_val = int(total * val_frac)
    n_train = total - n_test - n_val
    out = [("train", n_train)]
    if n_val:
        out.append(("val", n_val))
    if n_test:
        out.append(("test", n_test))
    return out


def _layout_pool() -> list[str]:
    """Return a weighted list of layout names so larger pages are common."""
    # 40% full pages, 30% sparse paragraph, 20% single line, 10% dense legacy
    return (
        ["full_page_a4"] * 20 +
        ["full_page_letter"] * 15 +
        ["scanned_page"] * 5 +
        ["sparse_paragraph"] * 25 +
        ["single_line"] * 20 +
        ["book_page"] * 5 +
        ["legal_opinion"] * 5 +
        ["form"] * 5
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--per-class", type=int, default=2000)
    parser.add_argument("--val-frac", type=float, default=0.15)
    parser.add_argument("--test-frac", type=float, default=0.05)
    parser.add_argument("--out", type=Path, default=DATASET_DIR.parent / "dataset_fullpage")
    parser.add_argument("--only", type=str, default="",
                        help="Comma-separated class names (default: all).")
    parser.add_argument("--seed", type=int, default=SEED)
    args = parser.parse_args()

    _seed_all(args.seed)
    args.out.mkdir(parents=True, exist_ok=True)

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

    layout_pool = _layout_pool()

    counts: dict[str, dict[str, int]] = {}
    for spec, paths in usable:
        counts[spec.name] = {}
        for split, n in splits:
            out_dir = args.out / split / spec.name
            out_dir.mkdir(parents=True, exist_ok=True)
            ok = 0
            for i in tqdm(range(n), desc=f"{spec.name}/{split}"):
                layout_name = random.choice(layout_pool)
                layout = LAYOUTS[layout_name]
                if _generate_one(spec, paths, bank, layout, i, out_dir):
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
