"""Evaluate a trained font classifier on a val/test split.

Produces:
  * Confusion matrix PNG (saved next to the checkpoint)
  * Per-class precision / recall / F1
  * Top-1 and top-3 accuracy
  * JSON metrics dump

Usage:
    python -m src.evaluate --checkpoint checkpoints/best.pth --data dataset_realdocs
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader

# sklearn is optional — only required at evaluation time, not for import.
def _sklearn_metrics(labels, preds, classes):
    from sklearn.metrics import (classification_report, confusion_matrix,
                                  precision_recall_fscore_support)
    report = classification_report(labels, preds, target_names=classes,
                                   digits=4, output_dict=True)
    cm = confusion_matrix(labels, preds, labels=list(range(len(classes))))
    precision, recall, f1, support = precision_recall_fscore_support(
        labels, preds, labels=list(range(len(classes))))
    return report, cm, precision, recall, f1, support

from .dataset import build_imagefolder
from .model import build_model


def get_device() -> torch.device:
    if torch.cuda.is_available():
        return torch.device("cuda")
    if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--data", type=Path, required=True,
                        help="Folder containing train/val (or just val).")
    parser.add_argument("--split", default="val", choices=("val", "test"))
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--out-dir", type=Path, default=None,
                        help="Defaults to <checkpoint>.eval/.")
    args = parser.parse_args()

    device = get_device()
    out_dir = args.out_dir or args.checkpoint.with_suffix(args.checkpoint.suffix + ".eval")
    out_dir.mkdir(parents=True, exist_ok=True)

    ckpt = torch.load(args.checkpoint, map_location=device, weights_only=False)
    classes = ckpt["classes"]
    backbone = ckpt.get("backbone", "resnet18")

    model = build_model(backbone, len(classes), pretrained=False).to(device)
    model.load_state_dict(ckpt["model_state_dict"])
    model.eval()

    ds = build_imagefolder(args.data, args.split)
    loader = DataLoader(ds, batch_size=args.batch_size, shuffle=False, num_workers=0)

    all_labels, all_preds, all_top3 = [], [], []
    with torch.no_grad():
        for inputs, labels in loader:
            inputs, labels = inputs.to(device), labels.to(device)
            outputs = model(inputs)
            _, top1 = outputs.max(1)
            top3 = outputs.topk(min(3, outputs.size(1)), dim=1).indices
            all_labels.extend(labels.cpu().tolist())
            all_preds.extend(top1.cpu().tolist())
            all_top3.extend(top3.cpu().tolist())

    labels_np = np.array(all_labels)
    preds_np = np.array(all_preds)
    top3_np = np.array(all_top3)
    top1_acc = float((preds_np == labels_np).mean())
    top3_acc = float((top3_np == labels_np[:, None]).any(axis=1).mean())

    report, cm, precision, recall, f1, support = _sklearn_metrics(
        labels_np, preds_np, classes)

    # Plot confusion matrix (matplotlib imported lazily so the module is
    # usable even without it for the JSON-only workflow).
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt

        fig, ax = plt.subplots(figsize=(max(6, len(classes) * 0.6),
                                        max(5, len(classes) * 0.5)))
        im = ax.imshow(cm, cmap="Blues")
        ax.set_xticks(range(len(classes)))
        ax.set_xticklabels(classes, rotation=45, ha="right", fontsize=8)
        ax.set_yticks(range(len(classes)))
        ax.set_yticklabels(classes, fontsize=8)
        ax.set_xlabel("Predicted")
        ax.set_ylabel("True")
        ax.set_title(f"Confusion matrix — top-1 {top1_acc:.3f}, top-3 {top3_acc:.3f}")
        for i in range(cm.shape[0]):
            for j in range(cm.shape[1]):
                if cm[i, j] > 0:
                    ax.text(j, i, str(cm[i, j]), ha="center", va="center",
                            color="white" if cm[i, j] > cm.max() / 2 else "black",
                            fontsize=7)
        fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
        fig.tight_layout()
        fig.savefig(out_dir / "confusion_matrix.png", dpi=150)
        plt.close(fig)
    except ImportError:
        print("matplotlib not installed — skipping confusion-matrix PNG.")

    metrics = {
        "checkpoint": str(args.checkpoint),
        "split": args.split,
        "n_samples": int(len(labels_np)),
        "top1": top1_acc,
        "top3": top3_acc,
        "per_class": {
            cls: {"precision": float(precision[i]), "recall": float(recall[i]),
                  "f1": float(f1[i]), "support": int(support[i])}
            for i, cls in enumerate(classes)
        },
        "confusion_matrix": cm.tolist(),
        "report": report,
    }
    (out_dir / "metrics.json").write_text(json.dumps(metrics, indent=2))
    print(f"top-1: {top1_acc:.4f}  top-3: {top3_acc:.4f}")
    print(f"Saved confusion matrix to {out_dir/'confusion_matrix.png'}")
    print(f"Saved metrics to {out_dir/'metrics.json'}")


if __name__ == "__main__":
    main()
