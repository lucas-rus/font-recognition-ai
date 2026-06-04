"""Robust patch-based inference for arbitrary-size document images.

Given an image of any size (a full book page, a screenshot, a scan), this
module extracts a dense set of overlapping patches at multiple scales,
runs the classifier on each patch, and aggregates the results.

Aggregation strategy
--------------------
1. **Sliding window** – extract 224x224 tiles with a configurable stride.
2. **Text-aware crops** – use the text-block detector to find paragraphs
   and lines, then sample patches centred on each block.
3. **Multi-scale** – rescale the image so text height is roughly 20-40 px,
   then run the sliding window again.
4. **Aggregation** – mean of softmax probabilities across all patches,
   with optional weighting by the ink fraction of each patch (patches
   that are mostly white contribute less).

Usage (CLI):
    python -m src.inference_v2 --checkpoint checkpoints/best.pth --image page.png

Usage (programmatic):
    from src.inference_v2 import DocumentFontPredictor
    predictor = DocumentFontPredictor("checkpoints/best.pth")
    predictor.predict_document("page.png", top_k=3)
"""

from __future__ import annotations

import argparse
import math
import random
from pathlib import Path
from typing import Sequence

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image
from torchvision import transforms

from .dataset import IMAGENET_MEAN, IMAGENET_STD
from .model import build_model
from .preprocess import find_text_blocks

_IMG_SIZE = 224


def _letterbox(img: Image.Image, size: int = _IMG_SIZE) -> Image.Image:
    if img.mode != "RGB":
        img = img.convert("RGB")
    w, h = img.size
    if w >= h:
        new_w, new_h = size, max(1, int(size * h / w))
    else:
        new_w, new_h = max(1, int(size * w / h)), size
    img = img.resize((new_w, new_h), Image.LANCZOS)
    canvas = Image.new("RGB", (size, size), (255, 255, 255))
    canvas.paste(img, ((size - new_w) // 2, (size - new_h) // 2))
    return canvas


_preprocess = transforms.Compose([
    transforms.Lambda(lambda img: _letterbox(img, _IMG_SIZE)),
    transforms.ToTensor(),
    transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD),
])


def _ink_weight(img_pil: Image.Image) -> float:
    """Return a weight [0,1] based on how much ink is in the image."""
    gray = np.array(img_pil.convert("L"))
    return float((gray < 200).mean())


class DocumentFontPredictor:
    """Load a checkpoint and predict the dominant font in a document image."""

    def __init__(self, checkpoint: str | Path) -> None:
        self.device = (
            torch.device("cuda") if torch.cuda.is_available()
            else torch.device("mps") if getattr(torch.backends, "mps", None)
                 and torch.backends.mps.is_available()
            else torch.device("cpu")
        )
        ckpt = torch.load(checkpoint, map_location=self.device, weights_only=False)
        self.classes: list[str] = list(ckpt["classes"])
        self.backbone: str = ckpt.get("backbone", "resnet18")
        self.model = build_model(self.backbone, len(self.classes), pretrained=False)
        self.model.load_state_dict(ckpt["model_state_dict"])
        self.model.to(self.device).eval()

    @torch.no_grad()
    def _predict_tensor(self, tensor: torch.Tensor) -> torch.Tensor:
        tensor = tensor.unsqueeze(0).to(self.device)
        logits = self.model(tensor)[0]
        return F.softmax(logits, dim=0)

    @torch.no_grad()
    def _predict_pil(self, img: Image.Image) -> torch.Tensor:
        t = _preprocess(img)
        return self._predict_tensor(t)

    def _sliding_window_patches(
        self, image: Image.Image, patch_size: int = 224, stride: int = 112
    ) -> list[tuple[Image.Image, float]]:
        """Return (patch, weight) tuples from a sliding window."""
        w, h = image.size
        patches: list[tuple[Image.Image, float]] = []
        for y in range(0, h - patch_size + 1, stride):
            for x in range(0, w - patch_size + 1, stride):
                patch = image.crop((x, y, x + patch_size, y + patch_size))
                weight = _ink_weight(patch)
                if weight > 0.005:
                    patches.append((patch, weight))
        return patches

    def _multi_scale_patches(
        self, image: Image.Image, base_scales: Sequence[float] = (0.5, 0.75, 1.0, 1.5),
    ) -> list[tuple[Image.Image, float]]:
        """Run sliding window at several scales and merge results."""
        all_patches: list[tuple[Image.Image, float]] = []
        for scale in base_scales:
            if scale == 1.0:
                scaled = image
            else:
                new_w = max(224, int(image.width * scale))
                new_h = max(224, int(image.height * scale))
                scaled = image.resize((new_w, new_h), Image.LANCZOS)
            stride = max(56, 224 // 2)
            patches = self._sliding_window_patches(scaled, 224, stride)
            all_patches.extend(patches)
        return all_patches

    def _text_block_patches(
        self, image: Image.Image, max_per_block: int = 4
    ) -> list[tuple[Image.Image, float]]:
        """Find text blocks and extract centred / random crops from each."""
        blocks = find_text_blocks(image)
        patches: list[tuple[Image.Image, float]] = []
        for b in blocks:
            bw, bh = b.size
            # If block is already 224x224-ish, use it directly
            if bw >= 200 and bh >= 200:
                # Take a few random crops inside the block
                for _ in range(min(max_per_block, 3)):
                    if bw > 224 and bh > 224:
                        x = random.randint(0, bw - 224)
                        y = random.randint(0, bh - 224)
                        patch = b.crop((x, y, x + 224, y + 224))
                    else:
                        patch = _letterbox(b, 224)
                    patches.append((patch, _ink_weight(patch)))
            else:
                # Upscale small blocks so text is legible
                scale = 224 / max(bw, bh)
                new_w = max(224, int(bw * scale))
                new_h = max(224, int(bh * scale))
                scaled = b.resize((new_w, new_h), Image.LANCZOS)
                # Centre crop 224x224
                if new_w >= 224 and new_h >= 224:
                    x = (new_w - 224) // 2
                    y = (new_h - 224) // 2
                    patch = scaled.crop((x, y, x + 224, y + 224))
                else:
                    patch = _letterbox(scaled, 224)
                patches.append((patch, _ink_weight(patch)))
        return patches

    @torch.no_grad()
    def predict_document(
        self,
        image: Image.Image | str | Path,
        top_k: int = 3,
        use_sliding_window: bool = True,
        use_text_blocks: bool = True,
        multi_scale: bool = True,
    ) -> list[tuple[str, float]]:
        """Predict the dominant font in a document image.

        Parameters
        ----------
        image : PIL.Image or path
            The document image (any size).
        top_k : int
            Number of top predictions to return.
        use_sliding_window : bool
            Extract dense overlapping patches.
        use_text_blocks : bool
            First detect text blocks and sample crops from them.
        multi_scale : bool
            Run sliding window at 0.5x, 0.75x, 1.0x, 1.5x.
        """
        if isinstance(image, (str, Path)):
            img = Image.open(image).convert("RGB")
        else:
            img = image.convert("RGB")

        all_probs: list[torch.Tensor] = []
        all_weights: list[float] = []

        if use_text_blocks:
            for patch, weight in self._text_block_patches(img):
                if weight > 0.005:
                    probs = self._predict_pil(patch)
                    all_probs.append(probs)
                    all_weights.append(weight)

        if use_sliding_window:
            if multi_scale:
                sw_patches = self._multi_scale_patches(img)
            else:
                sw_patches = self._sliding_window_patches(img)
            for patch, weight in sw_patches:
                if weight > 0.005:
                    probs = self._predict_pil(patch)
                    all_probs.append(probs)
                    all_weights.append(weight)

        if not all_probs:
            # Fallback: letterbox whole image
            probs = self._predict_pil(img)
            all_probs.append(probs)
            all_weights.append(1.0)

        # Weighted average of softmax probabilities
        weights_t = torch.tensor(all_weights, dtype=torch.float32, device=self.device)
        weights_t = weights_t / weights_t.sum()
        stacked = torch.stack(all_probs, dim=0)  # (N, C)
        avg_probs = (stacked * weights_t.unsqueeze(1)).sum(dim=0)

        topk = min(top_k, len(self.classes))
        idxs = avg_probs.topk(topk).indices.cpu().tolist()
        return [(self.classes[i], float(avg_probs[i])) for i in idxs]

    def predict(self, image_path: str | Path, top_k: int = 3,
                use_sliding_window: bool = True,
                use_text_blocks: bool = True,
                multi_scale: bool = True) -> list[tuple[str, float]]:
        return self.predict_document(
            image_path, top_k=top_k,
            use_sliding_window=use_sliding_window,
            use_text_blocks=use_text_blocks,
            multi_scale=multi_scale,
        )


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--image", type=Path, required=True)
    parser.add_argument("--top-k", type=int, default=3)
    parser.add_argument("--no-sliding-window", action="store_true")
    parser.add_argument("--no-text-blocks", action="store_true")
    parser.add_argument("--no-multi-scale", action="store_true")
    args = parser.parse_args()

    predictor = DocumentFontPredictor(args.checkpoint)
    preds = predictor.predict(
        args.image,
        top_k=args.top_k,
        use_sliding_window=not args.no_sliding_window,
        use_text_blocks=not args.no_text_blocks,
        multi_scale=not args.no_multi_scale,
    )
    print(f"Top-{len(preds)} predictions for {args.image}:")
    for cls, p in preds:
        print(f"  {cls:<30s}  {p*100:6.2f}%")


if __name__ == "__main__":
    main()
