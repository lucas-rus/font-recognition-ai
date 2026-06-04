"""Train on a MIXED dataset: dense 224x224 patches + random crops from full pages.

This is the key fix for the book-page distribution mismatch.  By showing the
model crops extracted from larger documents, it learns to recognise fonts
regardless of whether the text is dense or sparse, centred or in a corner.

Usage:
    # Step 1: generate the two datasets
    python -m src.generate_dataset --per-class 1000 --out dataset_realdocs
    python -m src.generate_fullpage_dataset --per-class 1000 --out dataset_fullpage

    # Step 2: train on the mix
    python -m src.train_v2 \
        --dense-data dataset_realdocs \
        --fullpage-data dataset_fullpage \
        --backbone resnet50 --epochs 15 \
        --p-fullpage 0.6 --crops-per-image 4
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
from torchvision import transforms

from .dataset import IMAGENET_MEAN, IMAGENET_STD, build_imagefolder
from .dataset_fullpage import FullPageCropDataset, MixedDataset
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


def _build_transforms(img_size: int = 224, is_train: bool = True):
    if is_train:
        return transforms.Compose([
            transforms.Resize(int(img_size * 1.15)),
            transforms.RandomResizedCrop(img_size, scale=(0.6, 1.0)),
            transforms.RandomRotation(8),
            transforms.ColorJitter(brightness=0.3, contrast=0.3, saturation=0.2),
            transforms.RandomGrayscale(p=0.05),
            transforms.ToTensor(),
            transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD),
        ])
    else:
        return transforms.Compose([
            transforms.Resize(int(img_size * 1.15)),
            transforms.CenterCrop(img_size),
            transforms.ToTensor(),
            transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD),
        ])


def cosine_warmup(optimizer, warmup_steps: int, total_steps: int):
    import math
    def lr_lambda(step: int) -> float:
        if step < warmup_steps:
            return float(step) / max(1, warmup_steps)
        progress = (step - warmup_steps) / max(1, total_steps - warmup_steps)
        return 0.5 * (1.0 + math.cos(math.pi * progress))
    return optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)


def evaluate(model, loader, device):
    model.eval()
    loss_fn = nn.CrossEntropyLoss()
    total_loss, correct1, correct3, n = 0.0, 0, 0, 0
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
    return total_loss / n, correct1 / n, correct3 / n


def train_one_epoch(model, loader, criterion, optimizer, scheduler_step,
                    device, scaler):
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
    parser.add_argument("--dense-data", type=Path, default=Path("dataset_realdocs"))
    parser.add_argument("--fullpage-data", type=Path, default=Path("dataset_fullpage"))
    parser.add_argument("--browser-data", type=Path, default=None,
                        help="Optional browser-rendered scan dataset.")
    parser.add_argument("--backbone", default="resnet50",
                        choices=("resnet18", "resnet50", "efficientnet_b0"))
    parser.add_argument("--epochs", type=int, default=15)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--weight-decay", type=float, default=1e-4)
    parser.add_argument("--label-smoothing", type=float, default=0.1)
    parser.add_argument("--warmup-epochs", type=int, default=1)
    parser.add_argument("--patience", type=int, default=5)
    parser.add_argument("--out", type=Path, default=CHECKPOINTS_DIR / "best_v2.pth")
    parser.add_argument("--resume", type=Path, default=None)
    parser.add_argument("--num-workers", type=int,
                        default=max(1, (os.cpu_count() or 2) // 2))
    parser.add_argument("--no-amp", action="store_true")
    # Mixing parameters
    parser.add_argument("--p-fullpage", type=float, default=0.5,
                        help="Probability of drawing a sample from the fullpage dataset.")
    parser.add_argument("--p-browser", type=float, default=0.0,
                        help="Probability of drawing a sample from the browser dataset (requires --browser-data).")
    parser.add_argument("--crops-per-image", type=int, default=4,
                        help="How many 224x224 crops each fullpage image yields per epoch.")
    args = parser.parse_args()

    set_seed(SEED)
    device = get_device()
    print(f"Device: {device}  Backbone: {args.backbone}")

    # Build datasets
    train_dense_tx = _build_transforms(224, is_train=True)
    val_tx = _build_transforms(224, is_train=False)

    train_dense_ds = build_imagefolder(args.dense_data, "train", img_size=224)
    # Override transform because build_imagefolder uses its own; we patch it
    train_dense_ds.transform = train_dense_tx
    val_dense_ds = build_imagefolder(args.dense_data, "val", img_size=224)
    val_dense_ds.transform = val_tx

    train_fullpage_ds = FullPageCropDataset(
        args.fullpage_data / "train",
        crop_size=224,
        crops_per_image=args.crops_per_image,
        transform=train_dense_tx,
    )

    # Mixed training dataset
    browser_root = args.browser_data / "train" if args.browser_data else None
    mixed_train = MixedDataset(
        dense_root=args.dense_data / "train",
        fullpage_root=args.fullpage_data / "train",
        browser_root=browser_root,
        p_fullpage=args.p_fullpage,
        p_browser=args.p_browser,
        crop_size=224,
        crops_per_image=args.crops_per_image,
        transform_dense=train_dense_tx,
        transform_fullpage=train_dense_tx,
        transform_browser=train_dense_tx,
    )

    safe_workers = min(args.num_workers, 4)
    common = {"num_workers": safe_workers, "pin_memory": torch.cuda.is_available()}
    train_loader = DataLoader(mixed_train, batch_size=args.batch_size,
                              shuffle=True, **common)
    val_loader = DataLoader(val_dense_ds, batch_size=args.batch_size,
                            shuffle=False, **common)

    classes = train_dense_ds.classes
    print(f"Classes ({len(classes)}): {classes}")
    print(f"Train batches: {len(train_loader)}  Val batches: {len(val_loader)}")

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
        val_loss, val_top1, val_top3 = evaluate(model, val_loader, device)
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

        torch.save({
            "model_state_dict": model.state_dict(),
            "optimizer_state_dict": optimizer.state_dict(),
            "epoch": epoch + 1,
            "best_val_loss": best_val_loss,
            "classes": classes,
            "backbone": args.backbone,
            "history": history,
            "config": vars(args),
        }, args.out.with_name("last_v2.pth"))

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

    # Evaluate on all available test sets
    test_sources = [("dense", args.dense_data)]
    if args.fullpage_data and (args.fullpage_data / "test").is_dir():
        test_sources.append(("fullpage", args.fullpage_data))
    if args.browser_data and (args.browser_data / "test").is_dir():
        test_sources.append(("browser", args.browser_data))
    
    for name, root in test_sources:
        if (root / "test").is_dir():
            try:
                test_ds = build_imagefolder(root, "test", img_size=224)
                test_ds.transform = val_tx
                test_loader = DataLoader(test_ds, batch_size=args.batch_size,
                                         shuffle=False, **common)
                _, test_top1, test_top3 = evaluate(model, test_loader, device)
                print(f"Test [{name}] top-1: {test_top1:.4f}  top-3: {test_top3:.4f}")
            except Exception as e:
                print(f"Test [{name}] failed: {e}")

    history_path = args.out.with_suffix(".history.json")
    history_path.write_text(json.dumps(history, indent=2))
    print(f"Best val top-1: {best_acc:.4f}  Model: {args.out}  History: {history_path}")


if __name__ == "__main__":
    main()
