"""End-to-end pipeline orchestrator.

Steps:
  1. Generate diverse training data (mixed sizes, weights, alignments, tints)
     until each class hits a target count.
  2. Train an EfficientNet-B0 font classifier on the augmented dataset.
  3. Evaluate on held-out generated images for each class.
  4. Evaluate on the user's two real images (Arial Word doc, Verdana doc).
  5. Report results.  Hard-fail (non-zero exit) on any error.

Usage:
    python automate_pipeline.py
    python automate_pipeline.py --per-class 4500 --epochs 12

The script is designed to be re-runnable: data generation skips already-
existing files, and training always resumes / restarts cleanly.
"""

from __future__ import annotations

import argparse
import json
import os
import random
import subprocess
import sys
import textwrap
import time
import traceback
from pathlib import Path

import numpy as np
import torch
from PIL import Image, ImageDraw, ImageFont, UnidentifiedImageError

PROJECT_ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(PROJECT_ROOT))

from src.font_config import LEGAL_AND_COMMON_FONTS, TEXT_DIR  # noqa: E402

USER_ARIAL = Path(r"C:\Users\lucas\Downloads\download.png")
USER_VERDANA = Path(r"C:\Users\lucas\OneDrive\Desktop\image.png")


# ---------------------------------------------------------------------------
# Step 0: clean up corrupt images
# ---------------------------------------------------------------------------
def clean_corrupt_images(root: Path) -> int:
    removed = 0
    if not root.exists():
        return 0
    for jpg in list(root.rglob("*.jpg")):
        try:
            with Image.open(jpg) as im:
                im.verify()
        except (UnidentifiedImageError, OSError, ValueError):
            print(f"  [CORRUPT] removing {jpg}")
            try:
                jpg.unlink()
                removed += 1
            except OSError:
                pass
    return removed


# ---------------------------------------------------------------------------
# Step 1: data generation
# ---------------------------------------------------------------------------
def run_data_generation(per_class: int, out_dir: Path, timeout_s: int) -> bool:
    print("\n" + "=" * 70)
    print(f"STEP 1: Data generation (target {per_class} per class)")
    print("=" * 70)

    cmd = [
        sys.executable,
        str(PROJECT_ROOT / "generate_diverse_docs.py"),
        "--per-class", str(per_class),
        "--out", str(out_dir),
    ]
    print(f"  Running: {' '.join(cmd)}")
    try:
        result = subprocess.run(
            cmd, cwd=str(PROJECT_ROOT), timeout=timeout_s, check=False)
    except subprocess.TimeoutExpired:
        print(f"  [ERROR] Data generation exceeded {timeout_s}s timeout.")
        return False

    if result.returncode != 0:
        print(f"  [ERROR] Data generation failed with returncode {result.returncode}.")
        return False
    return True


# ---------------------------------------------------------------------------
# Step 2: training
# ---------------------------------------------------------------------------
def run_training(epochs: int, batch_size: int, lr: float, data_dir: Path,
                 out_path: Path, timeout_s: int) -> bool:
    print("\n" + "=" * 70)
    print(f"STEP 2: Training (backbone=efficientnet_b0, epochs={epochs})")
    print("=" * 70)

    cmd = [
        sys.executable,
        str(PROJECT_ROOT / "train_efficientnet.py"),
        "--data", str(data_dir),
        "--epochs", str(epochs),
        "--batch-size", str(batch_size),
        "--lr", str(lr),
        "--backbone", "efficientnet_b0",
        "--out", str(out_path),
    ]
    print(f"  Running: {' '.join(cmd)}")
    try:
        result = subprocess.run(
            cmd, cwd=str(PROJECT_ROOT), timeout=timeout_s, check=False)
    except subprocess.TimeoutExpired:
        print(f"  [ERROR] Training exceeded {timeout_s}s timeout.")
        return False

    if result.returncode != 0:
        print(f"  [ERROR] Training failed with returncode {result.returncode}.")
        return False
    return True


# ---------------------------------------------------------------------------
# Step 3: held-out synthetic test images
# ---------------------------------------------------------------------------
GEN_TEXTS = [
    "The agreement shall be governed by the laws of the State of New York.",
    "All parties agree to the terms and conditions set forth herein.",
    "This document constitutes the entire agreement between the parties.",
    "Neither party may assign this agreement without prior written consent.",
    "The quick brown fox jumps over the lazy dog repeatedly for testing.",
    "Section 1: definitions. Section 2: scope. Section 3: termination.",
    "Please review the attached memorandum and provide your signature below.",
    "Annual revenue increased by twelve percent compared to the prior fiscal year.",
] * 4


def _make_test_image(class_name: str, font_path: Path, out_path: Path) -> bool:
    try:
        font = ImageFont.truetype(str(font_path), 22)
    except Exception:
        return False
    img = Image.new("RGB", (1100, 350), (255, 255, 255))
    draw = ImageDraw.Draw(img)
    text = " ".join(random.sample(GEN_TEXTS, 6))
    text = textwrap.fill(text, width=70)
    y = 20
    for line in text.split("\n"):
        draw.text((30, y), line, fill=(0, 0, 0), font=font)
        y += 30
    out_path.parent.mkdir(parents=True, exist_ok=True)
    img.save(out_path, quality=92)
    return True


def _gen_holdout_images(out_dir: Path, n_per_class: int = 2) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    for spec in LEGAL_AND_COMMON_FONTS:
        for p in spec.paths:
            if p.exists():
                font = p
                break
        else:
            print(f"  [SKIP] {spec.name}: no font")
            continue
        for i in range(n_per_class):
            _make_test_image(spec.name, font, out_dir / f"{spec.name}_{i:02d}.png")


# ---------------------------------------------------------------------------
# Step 4: evaluation
# ---------------------------------------------------------------------------
def _load_predictor(checkpoint: Path):
    from src.inference_v2 import DocumentFontPredictor
    return DocumentFontPredictor(str(checkpoint))


def evaluate_user_images(predictor) -> dict:
    out: dict = {}
    for name, path in [("download_Arial", USER_ARIAL), ("verdana_Desktop", USER_VERDANA)]:
        if not path.exists():
            print(f"  [WARN] {name} not found at {path}")
            out[name] = {"exists": False}
            continue
        try:
            preds = predictor.predict_document(path, top_k=5)
            print(f"\n  {name} ({path}):")
            for cls, p in preds:
                print(f"    {cls:<30s} {p*100:6.2f}%")
            out[name] = {"exists": True, "predictions": preds}
        except Exception as e:
            print(f"  [ERROR] Failed to predict {name}: {e}")
            traceback.print_exc()
            out[name] = {"exists": True, "error": str(e)}
    return out


def evaluate_holdout(predictor, holdout_dir: Path) -> dict:
    out: dict = {"per_class": {}, "overall_correct": 0, "overall_total": 0}
    if not holdout_dir.exists():
        return out
    for img_path in sorted(holdout_dir.glob("*.png")):
        # filename is <class>_<i>.png
        stem = img_path.stem
        true_class = "_".join(stem.split("_")[:-1]) if "_" in stem else stem
        try:
            preds = predictor.predict_document(img_path, top_k=1)
            pred_cls = preds[0][0] if preds else "?"
        except Exception as e:
            print(f"  [ERROR] failed to predict {img_path}: {e}")
            pred_cls = "?"
        correct = pred_cls == true_class
        out["overall_total"] += 1
        if correct:
            out["overall_correct"] += 1
        out["per_class"].setdefault(true_class, {"correct": 0, "total": 0})
        out["per_class"][true_class]["total"] += 1
        if correct:
            out["per_class"][true_class]["correct"] += 1
        marker = "OK" if correct else "MISS"
        print(f"  {marker} {img_path.name:<35s} true={true_class:<22s} pred={pred_cls}")
    return out


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------
def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--per-class", type=int, default=4500,
                        help="Target images per class in dataset_aug_all.")
    parser.add_argument("--epochs", type=int, default=10)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--lr", type=float, default=3e-4)
    parser.add_argument("--data", type=Path, default=Path("dataset_aug_all"))
    parser.add_argument("--out", type=Path,
                        default=Path("checkpoints_v3_effnet/best_v3.pth"))
    parser.add_argument("--holdout", type=Path,
                        default=Path("dataset_holdout_v3"))
    parser.add_argument("--gen-timeout", type=int, default=60 * 60 * 2)
    parser.add_argument("--train-timeout", type=int, default=60 * 60 * 5)
    parser.add_argument("--skip-gen", action="store_true",
                        help="Skip data generation (assume data is ready).")
    parser.add_argument("--skip-train", action="store_true",
                        help="Skip training (assume checkpoint is ready).")
    args = parser.parse_args()

    t_start = time.time()
    print("=" * 70)
    print("FONT RECOGNITION PIPELINE")
    print("=" * 70)
    print(f"Working dir: {PROJECT_ROOT}")
    print(f"Per-class target: {args.per_class}")
    print(f"Epochs: {args.epochs}")
    print(f"Backbone: EfficientNet-B0")
    print(f"Output checkpoint: {args.out}")

    if torch.cuda.is_available():
        print(f"GPU: {torch.cuda.get_device_name(0)}")
        print(f"VRAM: {torch.cuda.get_device_properties(0).total_memory / 1e9:.1f} GB")
    else:
        print("[WARN] No CUDA GPU available — training will be very slow.")

    # 0. Clean corrupt images
    print("\n[0/4] Cleaning corrupt images ...")
    removed = clean_corrupt_images(args.data)
    print(f"  Removed {removed} corrupt images.")

    # 1. Data generation
    if not args.skip_gen:
        if not run_data_generation(args.per_class, args.data, args.gen_timeout):
            print("\n[FATAL] Data generation failed.")
            return 2
    else:
        print("\n[1/4] Data generation skipped.")

    # Count per class to report
    counts = {}
    for cls_dir in args.data.iterdir():
        if cls_dir.is_dir():
            counts[cls_dir.name] = len(list(cls_dir.glob("*.jpg")))
    total = sum(counts.values())
    print(f"  Total images: {total}")
    for cls in sorted(counts):
        print(f"    {cls:<25s} {counts[cls]}")
    if total < 50000:
        print(f"[WARN] Less than 50k images total — may be insufficient for "
              f"the target accuracy. Consider raising --per-class.")

    # 2. Training
    if not args.skip_train:
        if not run_training(args.epochs, args.batch_size, args.lr,
                            args.data, args.out, args.train_timeout):
            print("\n[FATAL] Training failed.")
            return 3
    else:
        print("\n[2/4] Training skipped.")

    if not args.out.exists():
        print(f"\n[FATAL] No checkpoint found at {args.out}.")
        return 4

    # 3. Build hold-out test set
    print("\n[3/4] Building held-out test images ...")
    _gen_holdout_images(args.holdout, n_per_class=2)

    # 4. Evaluate
    print("\n[4/4] Evaluating ...")
    print("-" * 70)
    print("  Loading predictor ...")
    try:
        predictor = _load_predictor(args.out)
    except Exception as e:
        print(f"\n[FATAL] Failed to load predictor: {e}")
        traceback.print_exc()
        return 5

    print("\n  Hold-out generated images:")
    holdout_results = evaluate_holdout(predictor, args.holdout)
    if holdout_results["overall_total"]:
        acc = holdout_results["overall_correct"] / holdout_results["overall_total"]
        print(f"\n  Hold-out accuracy: {acc*100:.2f}% "
              f"({holdout_results['overall_correct']}/"
              f"{holdout_results['overall_total']})")
    else:
        print("  No hold-out images were evaluated.")

    print("\n  User's real images:")
    user_results = evaluate_user_images(predictor)

    elapsed = time.time() - t_start
    print("\n" + "=" * 70)
    print("PIPELINE COMPLETE")
    print("=" * 70)
    print(f"Total time: {elapsed/60:.1f} min")
    print(f"Checkpoint: {args.out}")
    print(f"Backbone: EfficientNet-B0")
    print(f"Total training images: {total}")

    summary = {
        "checkpoint": str(args.out),
        "backbone": "efficientnet_b0",
        "per_class": args.per_class,
        "epochs": args.epochs,
        "total_images": total,
        "holdout": holdout_results,
        "user_images": user_results,
        "elapsed_seconds": elapsed,
    }
    summary_path = args.out.with_suffix(".summary.json")
    summary_path.write_text(json.dumps(summary, indent=2, default=str))
    print(f"Summary: {summary_path}")

    return 0


if __name__ == "__main__":
    sys.exit(main())
