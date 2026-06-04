"""Fine-tune the existing checkpoint on the augmented dataset.

Usage:
    python finetune_aug.py --checkpoint checkpoints_v2_realfonts/best_v2.pth --epochs 10
"""

from __future__ import annotations

import argparse
import json
import random
import time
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
    if is_train:
        return transforms.Compose([
            transforms.Resize(int(img_size * 1.15)),
            transforms.RandomResizedCrop(img_size, scale=(0.7, 1.0)),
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


def evaluate(model, loader, device):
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


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", type=Path, default=Path("checkpoints_v2_realfonts/best_v2.pth"))
    parser.add_argument("--aug-data", type=Path, default=Path("dataset_aug_all"))
    parser.add_argument("--epochs", type=int, default=10)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--lr", type=float, default=1e-4)  # lower LR for fine-tuning
    parser.add_argument("--out", type=Path, default=Path("checkpoints_v2_realfonts/best_v2_aug.pth"))
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}")

    # Load checkpoint
    ckpt = torch.load(args.checkpoint, map_location=device, weights_only=False)
    classes = list(ckpt["classes"])
    backbone = ckpt.get("backbone", "resnet50")
    print(f"Loaded checkpoint: {args.checkpoint} ({len(classes)} classes, {backbone})")

    model = build_model(backbone, len(classes), pretrained=False)
    model.load_state_dict(ckpt["model_state_dict"])
    model.to(device)

    # Use augmented data as training data
    train_tx = _build_transforms(224, is_train=True)
    val_tx = _build_transforms(224, is_train=False)

    train_ds = datasets.ImageFolder(args.aug_data, transform=train_tx)
    # Split 90% train / 10% val from aug data
    n = len(train_ds)
    n_val = max(1, int(n * 0.1))
    n_train = n - n_val
    train_subset, val_subset = torch.utils.data.random_split(train_ds, [n_train, n_val])

    train_loader = DataLoader(train_subset, batch_size=args.batch_size, shuffle=True, num_workers=2, pin_memory=True)
    val_loader = DataLoader(val_subset, batch_size=args.batch_size, shuffle=False, num_workers=2, pin_memory=True)

    criterion = nn.CrossEntropyLoss(label_smoothing=0.1)
    optimizer = optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
    scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs)

    best_acc = 0.0
    for epoch in range(args.epochs):
        model.train()
        t0 = time.time()
        train_loss = train_correct = train_n = 0
        for inputs, labels in train_loader:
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

        scheduler.step()
        val_top1, val_top3 = evaluate(model, val_loader, device)
        elapsed = time.time() - t0
        train_acc = train_correct / train_n
        print(f"Epoch {epoch+1:02d}/{args.epochs} | train acc {train_acc:.4f} | val top1 {val_top1:.4f} top3 {val_top3:.4f} | {elapsed:.1f}s")

        if val_top1 > best_acc:
            best_acc = val_top1
            torch.save({
                "model_state_dict": model.state_dict(),
                "classes": classes,
                "backbone": backbone,
            }, args.out)
            print(f"  -> Saved new best to {args.out}")

    print(f"\nBest val top-1: {best_acc:.4f}")
    print(f"Checkpoint: {args.out}")


if __name__ == "__main__":
    main()
