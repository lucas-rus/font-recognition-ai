"""PyTorch Dataset + transforms for the real-document font dataset.

Folder layout expected on disk (ImageFolder-style):
    dataset_realdocs/
        train/<FontClassName>/0000.png
        val/<FontClassName>/0000.png
        test/<FontClassName>/0000.png  (optional)
"""

from __future__ import annotations

from pathlib import Path
from typing import Callable

from torch.utils.data import Dataset
from torchvision import datasets, transforms

IMAGENET_MEAN = [0.485, 0.456, 0.406]
IMAGENET_STD = [0.229, 0.224, 0.225]


def build_transforms(img_size: int = 224) -> dict[str, transforms.Compose]:
    """Standard training augmentations + clean eval transform."""
    return {
        "train": transforms.Compose([
            transforms.Resize(int(img_size * 1.15)),
            transforms.RandomResizedCrop(img_size, scale=(0.7, 1.0)),
            transforms.RandomRotation(5),
            transforms.ColorJitter(brightness=0.25, contrast=0.25, saturation=0.2),
            transforms.RandomGrayscale(p=0.05),
            transforms.ToTensor(),
            transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD),
        ]),
        "val": transforms.Compose([
            transforms.Resize(int(img_size * 1.15)),
            transforms.CenterCrop(img_size),
            transforms.ToTensor(),
            transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD),
        ]),
        "test": transforms.Compose([
            transforms.Resize(int(img_size * 1.15)),
            transforms.CenterCrop(img_size),
            transforms.ToTensor(),
            transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD),
        ]),
    }


def build_imagefolder(data_dir: Path, split: str,
                      img_size: int = 224) -> datasets.ImageFolder:
    """Return an ImageFolder for the given split (train/val/test)."""
    tx = build_transforms(img_size)[split]
    return datasets.ImageFolder(data_dir / split, tx)


# Re-export so callers can `from src.dataset import FontDataset` even though
# the real implementation is just torchvision's ImageFolder.
FontDataset = datasets.ImageFolder
