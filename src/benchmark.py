"""Benchmark the font classifier on synthetic full-page / book-page images.

Generates a fresh set of out-of-distribution test images (never seen during
training) using the sparse and full-page layouts, then measures top-1 and
top-3 accuracy with the new patch-based inference pipeline.

Usage:
    python -m src.benchmark --checkpoint checkpoints/best_v2.pth \
                            --n-per-class 20 \
                            --backbone resnet50
"""

from __future__ import annotations

import argparse
import json
import random
import tempfile
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont
from tqdm import tqdm

from .font_config import LEGAL_AND_COMMON_FONTS, TEXT_DIR, FontSpec
from .generate_fullpage_dataset import (_add_scan_effects, _paper_texture,
                                        _wrap_for_width)
from .inference_v2 import DocumentFontPredictor


_BG_TINTS = [
    (255, 255, 255),
    (252, 251, 245),
    (245, 245, 240),
    (240, 240, 240),
    (235, 232, 225),
]


def _load_text(corpus: str = "prose") -> list[str]:
    path = TEXT_DIR / f"{corpus}.txt"
    if not path.exists():
        return ["The quick brown fox jumps over the lazy dog."] * 50
    text = path.read_text(encoding="utf-8", errors="ignore")
    # Simple sentence split
    import re
    sents = [s.strip() for s in re.split(r"(?<=[\.\!\?])\s+", text) if s.strip()]
    return sents


def _render_single_line(spec: FontSpec, font_path: Path, text: str) -> Image.Image:
    size = (900, 160)
    bg = random.choice(_BG_TINTS)
    img = Image.new("RGB", size, color=bg)
    img = Image.blend(img, _paper_texture(size, 3.0), alpha=0.05)
    draw = ImageDraw.Draw(img)
    font_size = random.randint(28, 44)
    font = ImageFont.truetype(str(font_path), font_size)
    bbox = draw.textbbox((0, 0), text, font=font)
    tw, th = bbox[2] - bbox[0], bbox[3] - bbox[1]
    x = max(0, (size[0] - tw) // 2)
    y = max(0, (size[1] - th) // 2)
    draw.text((x, y), text, fill=(0, 0, 0), font=font)
    return _add_scan_effects(img, type("L", (), {"name": "single_line"})(), heavy=False)


def _render_sparse_paragraph(spec: FontSpec, font_path: Path, text: str) -> Image.Image:
    size = (700, 450)
    bg = random.choice(_BG_TINTS)
    img = Image.new("RGB", size, color=bg)
    img = Image.blend(img, _paper_texture(size, 3.0), alpha=0.06)
    draw = ImageDraw.Draw(img)
    font_size = random.randint(20, 30)
    font = ImageFont.truetype(str(font_path), font_size)
    mt, mr, mb, ml = 60, 60, 60, 60
    usable_w = size[0] - ml - mr
    wrapped = _wrap_for_width(draw, text, font, usable_w)
    line_h = int(font_size * 1.5)
    y = mt
    for line in wrapped[:6]:
        if y + line_h > size[1] - mb:
            break
        draw.text((ml, y), line, fill=(0, 0, 0), font=font)
        y += line_h
    return _add_scan_effects(img, type("L", (), {"name": "sparse_paragraph"})(), heavy=False)


def _render_full_page(spec: FontSpec, font_path: Path, text: str) -> Image.Image:
    size = (900, 1200)
    bg = random.choice(_BG_TINTS)
    img = Image.new("RGB", size, color=bg)
    img = Image.blend(img, _paper_texture(size, 4.0), alpha=0.06)
    draw = ImageDraw.Draw(img)
    font_size = random.randint(18, 24)
    font = ImageFont.truetype(str(font_path), font_size)
    mt, mr, mb, ml = 90, 90, 90, 90
    usable_w = size[0] - ml - mr
    wrapped = _wrap_for_width(draw, text, font, usable_w)
    line_h = int(font_size * 1.4)
    y = mt
    for line in wrapped:
        if y + line_h > size[1] - mb:
            break
        draw.text((ml, y), line, fill=(0, 0, 0), font=font)
        y += line_h
    return _add_scan_effects(img, type("L", (), {"name": "full_page"})(), heavy=False)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--n-per-class", type=int, default=20,
                        help="Number of test images to generate per class.")
    parser.add_argument("--out", type=Path, default=Path("benchmark_results.json"))
    parser.add_argument("--seed", type=int, default=123)
    args = parser.parse_args()

    random.seed(args.seed)
    np.random.seed(args.seed)

    predictor = DocumentFontPredictor(args.checkpoint)
    classes = predictor.classes
    sentences = _load_text("prose")

    # Test layouts
    layouts = ["single_line", "sparse_paragraph", "full_page"]
    results = {layout: {"top1": 0, "top3": 0, "n": 0, "confidences": []} for layout in layouts}

    print(f"Benchmarking on {args.n_per_class} images per class x {len(classes)} classes "
          f"x {len(layouts)} layouts = {args.n_per_class * len(classes) * len(layouts)} total images")

    with tempfile.TemporaryDirectory() as tmpdir:
        tmpdir = Path(tmpdir)
        for layout_name in layouts:
            print(f"\n--- Layout: {layout_name} ---")
            for spec in tqdm(LEGAL_AND_COMMON_FONTS, desc=layout_name):
                if spec.name not in classes:
                    continue
                font_path = spec.paths[0]
                if not font_path.exists():
                    continue
                true_idx = classes.index(spec.name)
                for i in range(args.n_per_class):
                    text = " ".join(random.sample(sentences, min(5, len(sentences))))
                    text = text[:800]
                    if layout_name == "single_line":
                        img = _render_single_line(spec, font_path, text)
                    elif layout_name == "sparse_paragraph":
                        img = _render_sparse_paragraph(spec, font_path, text)
                    else:
                        img = _render_full_page(spec, font_path, text)

                    img_path = tmpdir / f"{layout_name}_{spec.name}_{i}.jpg"
                    img.save(img_path, quality=90)

                    preds = predictor.predict_document(
                        img_path, top_k=3,
                        use_sliding_window=True,
                        use_text_blocks=True,
                        multi_scale=True,
                    )
                    pred_classes = [p[0] for p in preds]
                    confidence = preds[0][1]

                    results[layout_name]["n"] += 1
                    results[layout_name]["confidences"].append(confidence)
                    if spec.name in pred_classes[:1]:
                        results[layout_name]["top1"] += 1
                    if spec.name in pred_classes[:3]:
                        results[layout_name]["top3"] += 1

    print("\n" + "=" * 60)
    print("BENCHMARK RESULTS")
    print("=" * 60)
    summary = {}
    for layout_name in layouts:
        n = results[layout_name]["n"]
        if n == 0:
            continue
        top1 = results[layout_name]["top1"] / n
        top3 = results[layout_name]["top3"] / n
        avg_conf = float(np.mean(results[layout_name]["confidences"]))
        print(f"{layout_name:20s}  top-1: {top1*100:5.1f}%  top-3: {top3*100:5.1f}%  "
              f"avg conf: {avg_conf:.3f}  (n={n})")
        summary[layout_name] = {
            "top1": top1, "top3": top3, "avg_confidence": avg_conf, "n": n,
        }

    # Overall across all layouts
    total_n = sum(results[l]["n"] for l in layouts)
    total_top1 = sum(results[l]["top1"] for l in layouts) / total_n
    total_top3 = sum(results[l]["top3"] for l in layouts) / total_n
    print(f"{'OVERALL':20s}  top-1: {total_top1*100:5.1f}%  top-3: {total_top3*100:5.1f}%")
    summary["overall"] = {"top1": total_top1, "top3": total_top3, "n": total_n}

    args.out.write_text(json.dumps(summary, indent=2))
    print(f"\nSaved results to {args.out}")


if __name__ == "__main__":
    main()
