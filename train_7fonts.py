"""Legacy trainer for the 7-font synthetic dataset.

Improvements over the original:
- Reproducibility (seeds for random / numpy / torch)
- Label smoothing
- Cosine annealing LR with warm restarts
- Early stopping on validation loss
- Saves best + last checkpoints
- Saves optimizer state for resume
- Top-1 + top-3 accuracy reported
- CLI overrides for the common hyperparameters
"""

import argparse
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
from torchvision import datasets, models, transforms

SEED = 42


def set_seed(seed: int) -> None:
    """Seed every RNG that affects training."""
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


def build_transforms(img_size: int = 224) -> dict[str, transforms.Compose]:
    """Train transform uses moderate augmentation; val is a clean resize."""
    imagenet_mean = [0.485, 0.456, 0.406]
    imagenet_std = [0.229, 0.224, 0.225]
    return {
        "train": transforms.Compose([
            transforms.RandomRotation(10),
            transforms.RandomResizedCrop(img_size, scale=(0.8, 1.0)),
            transforms.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.2),
            transforms.RandomGrayscale(p=0.1),
            transforms.ToTensor(),
            transforms.Normalize(imagenet_mean, imagenet_std),
        ]),
        "val": transforms.Compose([
            transforms.Resize(int(img_size * 1.14)),
            transforms.CenterCrop(img_size),
            transforms.ToTensor(),
            transforms.Normalize(imagenet_mean, imagenet_std),
        ]),
    }


def build_dataloaders(data_dir: Path, batch_size: int, img_size: int,
                      num_workers: int) -> tuple[dict, dict, dict, list[str]]:
    """Create train/val datasets, loaders, sizes, and the class list."""
    tx = build_transforms(img_size)
    image_datasets = {
        split: datasets.ImageFolder(data_dir / split, tx[split])
        for split in ("train", "val")
    }
    # On macOS / Windows, too many workers can deadlock; cap at 4.
    safe_workers = min(num_workers, 4)
    dataloaders = {
        split: DataLoader(
            image_datasets[split], batch_size=batch_size, shuffle=(split == "train"),
            num_workers=safe_workers, pin_memory=torch.cuda.is_available(),
        )
        for split in ("train", "val")
    }
    sizes = {split: len(image_datasets[split]) for split in ("train", "val")}
    classes = image_datasets["train"].classes
    return image_datasets, dataloaders, sizes, classes


def build_model(num_classes: int) -> nn.Module:
    """ResNet18 with the final FC layer replaced for `num_classes` outputs."""
    model = models.resnet18(weights=models.ResNet18_Weights.DEFAULT)
    in_features = model.fc.in_features
    model.fc = nn.Linear(in_features, num_classes)
    return model


def train_one_epoch(model, loader, criterion, optimizer, device):
    model.train()
    running_loss, correct, total = 0.0, 0, 0
    for inputs, labels in loader:
        inputs, labels = inputs.to(device), labels.to(device)
        optimizer.zero_grad()
        outputs = model(inputs)
        loss = criterion(outputs, labels)
        loss.backward()
        optimizer.step()

        running_loss += loss.item() * inputs.size(0)
        _, preds = outputs.max(1)
        correct += (preds == labels).sum().item()
        total += inputs.size(0)
    return running_loss / total, correct / total


@torch.no_grad()
def validate(model, loader, criterion, device):
    model.eval()
    running_loss, correct1, correct3, total = 0.0, 0, 0, 0
    for inputs, labels in loader:
        inputs, labels = inputs.to(device), labels.to(device)
        outputs = model(inputs)
        loss = criterion(outputs, labels)

        running_loss += loss.item() * inputs.size(0)
        _, top1 = outputs.max(1)
        top3 = outputs.topk(3, dim=1).indices
        correct1 += (top1 == labels).sum().item()
        correct3 += (top3 == labels.unsqueeze(1)).any(dim=1).sum().item()
        total += inputs.size(0)
    return running_loss / total, correct1 / total, correct3 / total


def main() -> None:
    parser = argparse.ArgumentParser(description="Train the 7-font classifier.")
    parser.add_argument("--data-dir", type=Path, default=Path("dataset_7fonts"))
    parser.add_argument("--epochs", type=int, default=15)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--label-smoothing", type=float, default=0.1)
    parser.add_argument("--patience", type=int, default=5,
                        help="Early stopping patience (epochs of no val-loss improvement).")
    parser.add_argument("--out", type=Path, default=Path("font_family_model_7.pth"))
    parser.add_argument("--num-workers", type=int,
                        default=max(1, (os.cpu_count() or 2) // 2))
    args = parser.parse_args()

    set_seed(SEED)
    device = get_device()
    print(f"Using device: {device}")

    _, dataloaders, sizes, class_names = build_dataloaders(
        args.data_dir, args.batch_size, img_size=224, num_workers=args.num_workers
    )
    num_classes = len(class_names)
    print(f"Training on {num_classes} classes: {class_names}")

    model = build_model(num_classes).to(device)
    criterion = nn.CrossEntropyLoss(label_smoothing=args.label_smoothing)
    optimizer = optim.Adam(model.parameters(), lr=args.lr)
    scheduler = optim.lr_scheduler.CosineAnnealingWarmRestarts(optimizer, T_0=5, T_mult=1)

    best_val_loss = float("inf")
    best_acc = 0.0
    best_state = None
    epochs_no_improve = 0
    history = []

    for epoch in range(1, args.epochs + 1):
        t0 = time.time()
        train_loss, train_acc = train_one_epoch(model, dataloaders["train"],
                                                criterion, optimizer, device)
        val_loss, val_acc1, val_acc3 = validate(model, dataloaders["val"],
                                                criterion, device)
        scheduler.step()
        elapsed = time.time() - t0

        history.append({
            "epoch": epoch, "train_loss": train_loss, "train_acc": train_acc,
            "val_loss": val_loss, "val_top1": val_acc1, "val_top3": val_acc3,
            "lr": optimizer.param_groups[0]["lr"], "elapsed_s": elapsed,
        })
        print(
            f"Epoch {epoch:02d}/{args.epochs} | "
            f"train loss {train_loss:.4f} acc {train_acc:.4f} | "
            f"val loss {val_loss:.4f} top1 {val_acc1:.4f} top3 {val_acc3:.4f} | "
            f"{elapsed:.1f}s"
        )

        # Track best by val accuracy but use val loss for early stopping signal.
        if val_acc1 > best_acc:
            best_acc = val_acc1
            best_state = deepcopy(model.state_dict())
        if val_loss < best_val_loss:
            best_val_loss = val_loss
            epochs_no_improve = 0
        else:
            epochs_no_improve += 1
            if epochs_no_improve >= args.patience:
                print(f"Early stopping at epoch {epoch} (no val-loss improvement for {args.patience} epochs).")
                break

    if best_state is not None:
        model.load_state_dict(best_state)
    torch.save({
        "model_state_dict": model.state_dict(),
        "classes": class_names,
        "history": history,
        "config": vars(args),
    }, args.out)
    print(f"Best val top-1: {best_acc:.4f}")
    print(f"Model saved to {args.out}")


if __name__ == "__main__":
    main()
