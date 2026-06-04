"""PyTorch dataset that extracts random 224x224 crops from larger images.

This solves the training/inference distribution mismatch for book pages:
instead of only seeing dense 224x224 patches, the model learns from
crops taken anywhere on a full-page document, so it recognises fonts
whether they appear in a dense block, a single line, or a wide margin.

Usage:
    from src.dataset_fullpage import FullPageCropDataset
    ds = FullPageCropDataset("dataset_fullpage/train", crops_per_image=4)
    # each __getitem__ returns one 224x224 crop + label
"""

from __future__ import annotations

import random
from pathlib import Path
from typing import Callable

import numpy as np
from PIL import Image
from torch.utils.data import Dataset
from torchvision import transforms

from .dataset import IMAGENET_MEAN, IMAGENET_STD


class FullPageCropDataset(Dataset):
    """Load images of arbitrary size, return random 224x224 crops.

    Parameters
    ----------
    root : Path
        ImageFolder-style root, e.g. ``dataset_fullpage/train``.
    crop_size : int
        Size of the square crop to extract (default 224).
    crops_per_image : int
        How many distinct crops to yield per underlying image.
    transform : callable
        Optional transform applied *after* cropping.  If None, the standard
        train transform (resize, jitter, normalize) is used.
    min_ink_frac : float
        Reject crops whose ink-pixel fraction is below this threshold.
        Keeps the model from seeing all-white margin crops.
    """

    def __init__(
        self,
        root: Path,
        crop_size: int = 224,
        crops_per_image: int = 4,
        transform: Callable | None = None,
        min_ink_frac: float = 0.005,
    ) -> None:
        self.root = Path(root)
        self.crop_size = crop_size
        self.crops_per_image = crops_per_image
        self.min_ink_frac = min_ink_frac

        # Walk the directory exactly like ImageFolder
        self.classes = sorted([d.name for d in self.root.iterdir() if d.is_dir()])
        self.class_to_idx = {cls_name: i for i, cls_name in enumerate(self.classes)}
        self.samples: list[tuple[Path, int]] = []
        for cls_name in self.classes:
            cls_dir = self.root / cls_name
            for img_path in cls_dir.iterdir():
                if img_path.suffix.lower() in {".png", ".jpg", ".jpeg", ".bmp", ".gif"}:
                    self.samples.append((img_path, self.class_to_idx[cls_name]))

        if transform is None:
            self.transform = transforms.Compose([
                transforms.ToTensor(),
                transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD),
            ])
        else:
            self.transform = transform

    def __len__(self) -> int:
        return len(self.samples) * self.crops_per_image

    def _ink_fraction(self, img_gray: np.ndarray) -> float:
        """Approximate ink fraction on a grayscale crop."""
        # Simple threshold: pixels darker than 200 are "ink"
        return float((img_gray < 200).mean())

    def __getitem__(self, index: int):
        img_idx = index // self.crops_per_image
        path, label = self.samples[img_idx]

        # Open once per underlying image, but each index gets its own crop
        img = Image.open(path).convert("RGB")
        w, h = img.size

        # If image is smaller than crop, resize up; otherwise random crop
        if w < self.crop_size or h < self.crop_size:
            img = img.resize((max(w, self.crop_size), max(h, self.crop_size)),
                             Image.LANCZOS)
            w, h = img.size

        # Try a few times to get a crop with enough ink
        for _ in range(10):
            left = random.randint(0, w - self.crop_size)
            top = random.randint(0, h - self.crop_size)
            crop = img.crop((left, top, left + self.crop_size, top + self.crop_size))
            gray = np.array(crop.convert("L"))
            if self._ink_fraction(gray) >= self.min_ink_frac:
                break
        else:
            # Fallback: centre crop
            left = max(0, (w - self.crop_size) // 2)
            top = max(0, (h - self.crop_size) // 2)
            crop = img.crop((left, top, left + self.crop_size, top + self.crop_size))

        if self.transform:
            crop = self.transform(crop)
        return crop, label


class MixedDataset(Dataset):
    """Combine a regular ImageFolder dataset and FullPageCropDataset(s).

    Supports an optional third `browser_root` for browser-rendered scans.
    Each iteration yields one sample from dense with probability
    (1-p_fullpage-p_browser), from fullpage with probability p_fullpage,
    or from browser with probability p_browser.
    """

    def __init__(
        self,
        dense_root: Path,
        fullpage_root: Path,
        browser_root: Path | None = None,
        p_fullpage: float = 0.5,
        p_browser: float = 0.0,
        crop_size: int = 224,
        crops_per_image: int = 4,
        transform_dense: Callable | None = None,
        transform_fullpage: Callable | None = None,
        transform_browser: Callable | None = None,
    ) -> None:
        from torchvision import datasets
        self.dense_ds = datasets.ImageFolder(str(dense_root), transform=transform_dense)
        self.fullpage_ds = FullPageCropDataset(
            fullpage_root, crop_size=crop_size,
            crops_per_image=crops_per_image, transform=transform_fullpage,
        )
        self.browser_ds = None
        if browser_root is not None and browser_root.exists():
            self.browser_ds = FullPageCropDataset(
                browser_root, crop_size=crop_size,
                crops_per_image=crops_per_image, transform=transform_browser,
            )
        self.p_fullpage = p_fullpage
        self.p_browser = p_browser
        max_len = max(len(self.dense_ds), len(self.fullpage_ds))
        if self.browser_ds:
            max_len = max(max_len, len(self.browser_ds))
        self._len = max_len

    def __len__(self) -> int:
        return self._len

    def __getitem__(self, index: int):
        r = random.random()
        if self.browser_ds and r < self.p_browser:
            idx = index % len(self.browser_ds)
            return self.browser_ds[idx]
        elif r < self.p_browser + self.p_fullpage:
            idx = index % len(self.fullpage_ds)
            return self.fullpage_ds[idx]
        else:
            idx = index % len(self.dense_ds)
            return self.dense_ds[idx]
