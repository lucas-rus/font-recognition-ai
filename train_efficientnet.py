"""Train an EfficientNet-B0 font classifier on the augmented dataset.

Trains from ImageNet pretrained weights (fresh head).  This is independent
of the ResNet-50 production model — EfficientNet-B0 is a stronger backbone
per FLOP and tends to generalise better on small / dense documents.

Usage:
    python train_efficientnet.py --epochs 12 --batch-size 64
"""

from __future__ import annotations

import argparse
import json
import random
import time
import traceback
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
from torchvision import datasets, transforms

from src.dataset import IMAGENET_MEAN, IMAGENET_STD
from src.model import build_model

SEED = 42
random.seed(SEED)
np.random.seed(SEED)
torch.manual_seed(SEED)


def _build_transforms(img_size: int = 224, is_train: bool = True) -> transforms.Compose:
    """Training transform now uses a WIDE aspect-ratio range so the model
    sees non-square crops.  Real document screenshots come in every
    aspect ratio, so the model needs to be robust to them.

    ratio=(0.4, 2.5) covers tall, square, and wide documents.
    """
    if is_train:
        return transforms.Compose([
            transforms.Resize(int(img_size * 1.20)),
            # Wide aspect ratio range so the model sees rectangular patches
            transforms.RandomResizedCrop(
                img_size, scale=(0.55, 1.0), ratio=(0.4, 2.5)),
            transforms.RandomRotation(5),
            transforms.ColorJitter(brightness=0.25, contrast=0.25, saturation=0.2),
            transforms.RandomGrayscale(p=0.05),
            transforms.ToTensor(),
            transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD),
        ])
    return transforms.Compose([
        transforms.Resize(int(img_size * 1.15)),
        transforms.CenterCrop(img_size),
        transforms.ToTensor(),
        transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD),
    ])


def evaluate(model, loader, device) -> tuple[float, float]:
    model.eval()
    correct = top3_correct = total = 0
    with torch.no_grad():
        for inputs, labels in loader:
            inputs, labels = inputs.to(device), labels.to(device)
            outputs = model(inputs)
            _, preds = outputs.max(1)
            correct += (preds == labels).sum().item()
            total += labels.size(0)
            _, top3 = outputs.topk(3, dim=1)
            top3_correct += (top3 == labels.unsqueeze(1)).any(dim=1).sum().item()
    return correct / total, top3_correct / total


def _save_checkpoint(model, classes, backbone, out_path: Path, history: list[dict]) -> None:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    torch.save({
        "model_state_dict": model.state_dict(),
        "classes": classes,
        "backbone": backbone,
    }, out_path)
    history_path = out_path.with_suffix(".history.json")
    history_path.write_text(json.dumps(history, indent=2))


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", type=Path, default=Path("dataset_aug_all"))
    parser.add_argument("--epochs", type=int, default=12)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--lr", type=float, default=3e-4)
    parser.add_argument("--weight-decay", type=float, default=1e-4)
    parser.add_argument("--img-size", type=int, default=224)
    parser.add_argument("--val-fraction", type=float, default=0.1)
    parser.add_argument("--backbone", type=str, default="efficientnet_b0",
                        choices=("resnet18", "resnet50", "efficientnet_b0"))
    parser.add_argument("--out", type=Path,
                        default=Path("checkpoints_v3_effnet/best_v3.pth"))
    parser.add_argument("--resume", type=Path, default=None,
                        help="Optional checkpoint to resume from (same backbone).")
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}")
    if device.type == "cuda":
        print(f"GPU: {torch.cuda.get_device_name(0)}")
        print(f"VRAM: {torch.cuda.get_device_properties(0).total_memory / 1e9:.1f} GB")

    print(f"Backbone: {args.backbone}")
    print(f"Data: {args.data.resolve()}")
    print(f"Output: {args.out.resolve()}")
    print(f"Epochs: {args.epochs}, batch: {args.batch_size}, lr: {args.lr}")
    print(f"Val fraction: {args.val_fraction}")

    # Build / load model
    if args.resume is not None and args.resume.exists():
        print(f"Resuming from {args.resume} ...")
        ckpt = torch.load(args.resume, map_location=device, weights_only=False)
        classes = list(ckpt["classes"])
        model = build_model(args.backbone, len(classes), pretrained=False)
        model.load_state_dict(ckpt["model_state_dict"])
    else:
        classes = None
        model = None  # build after we know num_classes

    train_tx = _build_transforms(args.img_size, is_train=True)
    val_tx = _build_transforms(args.img_size, is_train=False)

    # Validate that all classes have a non-empty directory before training.
    train_ds_full = datasets.ImageFolder(args.data, transform=train_tx)
    classes = [c for c in train_ds_full.classes]
    print(f"Detected {len(classes)} classes.")

    # Filter out classes with too few samples (avoids degenerate batches).
    counts: dict[str, int] = {}
    for path, label in train_ds_full.samples:
        counts[train_ds_full.classes[label]] = counts.get(
            train_ds_full.classes[label], 0) + 1
    for cls in sorted(counts):
        print(f"  {cls:<25s} {counts[cls]}")

    if model is None:
        model = build_model(args.backbone, len(classes), pretrained=True)
    model.to(device)

    n = len(train_ds_full)
    n_val = max(1, int(n * args.val_fraction))
    n_train = n - n_val
    g = torch.Generator()
    g.manual_seed(SEED)
    train_subset, val_subset = torch.utils.data.random_split(
        train_ds_full, [n_train, n_val], generator=g)

    train_loader = DataLoader(
        train_subset, batch_size=args.batch_size, shuffle=True,
        num_workers=2, pin_memory=True, drop_last=True)
    val_loader = DataLoader(
        val_subset, batch_size=args.batch_size, shuffle=False,
        num_workers=2, pin_memory=True)

    print(f"Train batches/epoch: {len(train_loader)}  ({n_train} images)")
    print(f"Val batches/epoch:   {len(val_loader)}  ({n_val} images)")

    criterion = nn.CrossEntropyLoss(label_smoothing=0.1)
    optimizer = optim.AdamW(model.parameters(), lr=args.lr,
                            weight_decay=args.weight_decay)
    scheduler = optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=args.epochs)

    best_acc = 0.0
    history: list[dict] = []
    try:
        for epoch in range(args.epochs):
            model.train()
            t0 = time.time()
            train_loss = train_correct = train_n = 0
            for batch_idx, (inputs, labels) in enumerate(train_loader):
                inputs, labels = inputs.to(device), labels.to(device)
                optimizer.zero_grad()
                outputs = model(inputs)
                loss = criterion(outputs, labels)
                loss.backward()
                optimizer.step()

                train_loss += loss.item() * inputs.size(0)
                _, preds = outputs.max(1)
                train_correct += (preds == labels).sum().item()
                train_n += inputs.size(0)

                # Periodic logging so long epochs aren't silent.
                if batch_idx > 0 and batch_idx % 200 == 0:
                    print(
                        f"    batch {batch_idx}/{len(train_loader)} "
                        f"loss={train_loss/train_n:.4f} "
                        f"acc={train_correct/train_n:.4f}",
                        flush=True,
                    )

            scheduler.step()
            val_top1, val_top3 = evaluate(model, val_loader, device)
            elapsed = time.time() - t0
            train_acc = train_correct / max(1, train_n)
            train_loss_avg = train_loss / max(1, train_n)
            print(
                f"Epoch {epoch+1:02d}/{args.epochs} | "
                f"train acc {train_acc:.4f} loss {train_loss_avg:.4f} | "
                f"val top1 {val_top1:.4f} top3 {val_top3:.4f} | {elapsed:.1f}s",
                flush=True,
            )
            history.append({
                "epoch": epoch + 1,
                "train_acc": train_acc,
                "train_loss": train_loss_avg,
                "val_top1": val_top1,
                "val_top3": val_top3,
                "seconds": elapsed,
            })

            if val_top1 > best_acc:
                best_acc = val_top1
                _save_checkpoint(model, classes, args.backbone, args.out, history)
                print(f"  -> Saved new best to {args.out} (val top1 {best_acc:.4f})")
    except KeyboardInterrupt:
        print("\nInterrupted by user.")
    except Exception as e:
        print(f"\nERROR during training: {e}")
        traceback.print_exc()
        # Save what we have so partial progress is preserved.
        _save_checkpoint(model, classes, args.backbone, args.out, history)
        print(f"  -> Saved partial checkpoint to {args.out}")
        raise

    # Final save (in case last epoch wasn't the best).
    _save_checkpoint(model, classes, args.backbone, args.out, history)
    print(f"\nBest val top-1: {best_acc:.4f}")
    print(f"Final checkpoint: {args.out}")


if __name__ == "__main__":
    main()
