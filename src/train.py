"""Unified trainer for the real-document font classifier.

Mirrors the legacy `train_7fonts.py` but with a richer feature set:

  - Configurable backbone (resnet18 / resnet50 / efficientnet_b0)
  - Mixed-precision training (torch.cuda.amp / torch.amp)
  - Cosine LR schedule with linear warmup
  - Label smoothing
  - Early stopping on validation loss
  - Saves best + last checkpoints (incl. optimizer state for resume)
  - Optional resume from --resume checkpoint
  - Per-class precision / recall logged at end
  - Full training history dumped to JSON

Usage:
    python -m src.train --data dataset_realdocs --backbone resnet50 --epochs 20
"""

from __future__ import annotations

import argparse
import json
import os
import random
import time
from copy import deepcopy
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader

# sklearn is optional — only used at the end of training for the
# per-class report. Imported lazily so this module loads without it.
def _classification_report(*args, **kwargs):
    from sklearn.metrics import classification_report
    return classification_report(*args, **kwargs)

from .dataset import build_imagefolder
from .font_config import CHECKPOINTS_DIR
from .model import build_model

SEED = 42


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False


def get_device() -> torch.device:
    if torch.cuda.is_available():
        return torch.device("cuda")
    if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def build_loaders(data_dir: Path, batch_size: int, num_workers: int
                  ) -> tuple[DataLoader, DataLoader, DataLoader | None, list[str]]:
    train_ds = build_imagefolder(data_dir, "train")
    val_ds = build_imagefolder(data_dir, "val")
    test_ds = build_imagefolder(data_dir, "test") if (data_dir / "test").is_dir() else None

    safe_workers = min(num_workers, 4)
    common = {"num_workers": safe_workers, "pin_memory": torch.cuda.is_available()}
    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True, **common)
    val_loader = DataLoader(val_ds, batch_size=batch_size, shuffle=False, **common)
    test_loader = (DataLoader(test_ds, batch_size=batch_size, shuffle=False, **common)
                   if test_ds else None)
    return train_loader, val_loader, test_loader, train_ds.classes


def cosine_warmup(optimizer, warmup_steps: int, total_steps: int) -> optim.lr_scheduler.LambdaLR:
    """Linear warmup for `warmup_steps`, then cosine decay to 0."""
    import math
    def lr_lambda(step: int) -> float:
        if step < warmup_steps:
            return float(step) / max(1, warmup_steps)
        progress = (step - warmup_steps) / max(1, total_steps - warmup_steps)
        return 0.5 * (1.0 + math.cos(math.pi * progress))
    return optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)


def evaluate(model, loader, device) -> tuple[float, float, float, list[int], list[int]]:
    """Return (loss, top1, top3, all_labels, all_preds)."""
    model.eval()
    loss_fn = nn.CrossEntropyLoss()
    total_loss, correct1, correct3, n = 0.0, 0, 0, 0
    all_labels, all_preds = [], []
    with torch.no_grad():
        for inputs, labels in loader:
            inputs, labels = inputs.to(device), labels.to(device)
            outputs = model(inputs)
            total_loss += loss_fn(outputs, labels).item() * inputs.size(0)
            _, top1 = outputs.max(1)
            top3 = outputs.topk(min(3, outputs.size(1)), dim=1).indices
            correct1 += (top1 == labels).sum().item()
            correct3 += (top3 == labels.unsqueeze(1)).any(dim=1).sum().item()
            n += inputs.size(0)
            all_labels.extend(labels.cpu().tolist())
            all_preds.extend(top1.cpu().tolist())
    return total_loss / n, correct1 / n, correct3 / n, all_labels, all_preds


def train_one_epoch(model, loader, criterion, optimizer, scheduler_step,
                    device, scaler) -> tuple[float, float]:
    model.train()
    total_loss, correct, n = 0.0, 0, 0
    use_amp = scaler is not None
    autocast_ctx = (torch.amp.autocast("cuda", enabled=use_amp)
                    if device.type == "cuda" else
                    torch.amp.autocast("cpu", enabled=False))
    for inputs, labels in loader:
        inputs, labels = inputs.to(device), labels.to(device)
        optimizer.zero_grad()
        with autocast_ctx:
            outputs = model(inputs)
            loss = criterion(outputs, labels)
        if use_amp:
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
        else:
            loss.backward()
            optimizer.step()
        scheduler_step()

        total_loss += loss.item() * inputs.size(0)
        _, preds = outputs.max(1)
        correct += (preds == labels).sum().item()
        n += inputs.size(0)
    return total_loss / n, correct / n


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", type=Path, default=Path("dataset_realdocs"))
    parser.add_argument("--backbone", default="resnet50",
                        choices=("resnet18", "resnet50", "efficientnet_b0"))
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--weight-decay", type=float, default=1e-4)
    parser.add_argument("--label-smoothing", type=float, default=0.1)
    parser.add_argument("--warmup-epochs", type=int, default=1)
    parser.add_argument("--patience", type=int, default=5)
    parser.add_argument("--out", type=Path, default=CHECKPOINTS_DIR / "best.pth")
    parser.add_argument("--resume", type=Path, default=None)
    parser.add_argument("--num-workers", type=int,
                        default=max(1, (os.cpu_count() or 2) // 2))
    parser.add_argument("--no-amp", action="store_true")
    args = parser.parse_args()

    set_seed(SEED)
    device = get_device()
    print(f"Device: {device}  Backbone: {args.backbone}")

    train_loader, val_loader, test_loader, classes = build_loaders(
        args.data, args.batch_size, args.num_workers,
    )
    print(f"Classes ({len(classes)}): {classes}")

    model = build_model(args.backbone, len(classes), pretrained=True).to(device)
    criterion = nn.CrossEntropyLoss(label_smoothing=args.label_smoothing)
    optimizer = optim.AdamW(model.parameters(), lr=args.lr,
                            weight_decay=args.weight_decay)

    steps_per_epoch = len(train_loader)
    scheduler = cosine_warmup(
        optimizer,
        warmup_steps=args.warmup_epochs * steps_per_epoch,
        total_steps=args.epochs * steps_per_epoch,
    )
    # AMP only makes sense on CUDA; CPU/MPS paths fall back to fp32.
    use_amp = (not args.no_amp) and device.type == "cuda"
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp) if device.type == "cuda" else None

    start_epoch, best_val_loss, best_acc, epochs_no_improve = 0, float("inf"), 0.0, 0
    history: list[dict] = []

    if args.resume and args.resume.exists():
        ckpt = torch.load(args.resume, map_location=device, weights_only=False)
        model.load_state_dict(ckpt["model_state_dict"])
        optimizer.load_state_dict(ckpt["optimizer_state_dict"])
        start_epoch = ckpt.get("epoch", 0)
        best_val_loss = ckpt.get("best_val_loss", float("inf"))
        history = ckpt.get("history", [])
        print(f"Resumed from {args.resume} at epoch {start_epoch}")

    args.out.parent.mkdir(parents=True, exist_ok=True)

    for epoch in range(start_epoch, args.epochs):
        t0 = time.time()
        train_loss, train_acc = train_one_epoch(
            model, train_loader, criterion, optimizer, scheduler.step,
            device, scaler,
        )
        val_loss, val_top1, val_top3, _, _ = evaluate(model, val_loader, device)
        elapsed = time.time() - t0

        history.append({
            "epoch": epoch + 1, "train_loss": train_loss, "train_acc": train_acc,
            "val_loss": val_loss, "val_top1": val_top1, "val_top3": val_top3,
            "lr": optimizer.param_groups[0]["lr"], "elapsed_s": elapsed,
        })
        print(
            f"Epoch {epoch+1:02d}/{args.epochs} | "
            f"train loss {train_loss:.4f} acc {train_acc:.4f} | "
            f"val loss {val_loss:.4f} top1 {val_top1:.4f} top3 {val_top3:.4f} | "
            f"{elapsed:.1f}s"
        )

        # Save last (for resume) every epoch.
        torch.save({
            "model_state_dict": model.state_dict(),
            "optimizer_state_dict": optimizer.state_dict(),
            "epoch": epoch + 1,
            "best_val_loss": best_val_loss,
            "classes": classes,
            "backbone": args.backbone,
            "history": history,
            "config": vars(args),
        }, args.out.with_name("last.pth"))

        if val_top1 > best_acc:
            best_acc = val_top1
        if val_loss < best_val_loss:
            best_val_loss = val_loss
            epochs_no_improve = 0
            torch.save({
                "model_state_dict": model.state_dict(),
                "classes": classes,
                "backbone": args.backbone,
                "history": history,
                "config": vars(args),
            }, args.out)
        else:
            epochs_no_improve += 1
            if epochs_no_improve >= args.patience:
                print(f"Early stopping at epoch {epoch+1} "
                      f"(no val-loss improvement for {args.patience} epochs).")
                break

    # Final per-class report on the val set.
    _, _, _, val_labels, val_preds = evaluate(model, val_loader, device)
    print("\nValidation classification report:")
    print(_classification_report(val_labels, val_preds, target_names=classes, digits=4))

    if test_loader is not None:
        _, test_top1, test_top3, _, _ = evaluate(model, test_loader, device)
        print(f"Test top-1: {test_top1:.4f}  top-3: {test_top3:.4f}")

    history_path = args.out.with_suffix(".history.json")
    history_path.write_text(json.dumps(history, indent=2))
    print(f"Best val top-1: {best_acc:.4f}  Model: {args.out}  History: {history_path}")


if __name__ == "__main__":
    main()
