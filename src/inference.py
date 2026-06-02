"""Predict the font in a single image using a trained checkpoint.

Usage (CLI):
    python -m src.inference --checkpoint checkpoints/best.pth --image foo.png
    python -m src.inference --checkpoint best.pth --image foo.png --top-k 5
    python -m src.inference --checkpoint best.pth --image foo.png --auto-crop

Usage (programmatic):
    from src.inference import FontPredictor
    predictor = FontPredictor("checkpoints/best.pth")
    predictor.predict("foo.png", top_k=3)
    predictor.predict_pil(pil_image, top_k=3)
    predictor.predict_pil(pil_image, top_k=3, auto_crop=True)
"""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Sequence

import torch
import torch.nn.functional as F
from PIL import Image
from torchvision import transforms

from .dataset import IMAGENET_MEAN, IMAGENET_STD
from .model import build_model
from .preprocess import find_text_blocks

_IMG_SIZE = 224

# Same letterbox resize used by `app_final.py` so training and inference
# match.
def _smart_resize(img: Image.Image, size: int = _IMG_SIZE) -> Image.Image:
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


_PREPROCESS = transforms.Compose([
    transforms.Lambda(lambda img: _smart_resize(img, _IMG_SIZE)),
    transforms.ToTensor(),
    transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD),
])


class FontPredictor:
    """Loads a checkpoint once and serves predictions."""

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
    def _probs_for(self, image: Image.Image, fit_mode: str = "letterbox") -> torch.Tensor:
        """Run the model on one image, return softmax probs as a 1-D tensor.

        fit_mode:
            "letterbox"  — preserve aspect ratio, pad with white (default)
            "squish"     — stretch to 224x224, used for sparse text blocks
            "fit_height" — upscale so text is ~150 px tall, then letterbox.
                           Used for wide-and-thin blocks (e.g. one line of
                           book text) so the text ends up at training-
                           distribution density.
        """
        if fit_mode == "squish":
            img = image.convert("RGB").resize((_IMG_SIZE, _IMG_SIZE), Image.LANCZOS)
        elif fit_mode == "fit_height":
            target_h = 150
            w, h = image.size
            if h < target_h:
                scale = target_h / max(1, h)
                new_w, new_h = int(w * scale), target_h
                img = image.convert("RGB").resize((new_w, new_h), Image.LANCZOS)
            else:
                img = image.convert("RGB")
            img = _smart_resize(img, _IMG_SIZE)
        else:
            img = _smart_resize(image.convert("RGB"), _IMG_SIZE)

        tensor = transforms.functional.to_tensor(img)
        tensor = transforms.functional.normalize(tensor, IMAGENET_MEAN, IMAGENET_STD)
        tensor = tensor.unsqueeze(0).to(self.device)
        logits = self.model(tensor)[0]
        return F.softmax(logits, dim=0)

    @torch.no_grad()
    def predict_pil(
        self,
        image: Image.Image,
        top_k: int = 3,
        auto_crop: bool = False,
    ) -> list[tuple[str, float]]:
        """Predict the font. If `auto_crop` is True, locate text blocks
        first and aggregate predictions across them. Wide-and-thin blocks
        are upscaled to a target text height so the ink density lands in
        the training distribution."""
        if not auto_crop:
            probs = self._probs_for(image, fit_mode="letterbox")
            probs_list = [probs]
        else:
            blocks = find_text_blocks(image)
            if not blocks:
                probs = self._probs_for(image, fit_mode="letterbox")
                probs_list = [probs]
            else:
                probs_list = []
                for b in blocks:
                    w, h = b.size
                    aspect = w / max(1, h)
                    if aspect > 3.0:
                        # Single-line / wide-thin block: upscale height.
                        probs_list.append(self._probs_for(b, fit_mode="fit_height"))
                    else:
                        probs_list.append(self._probs_for(b, fit_mode="letterbox"))
                probs = torch.stack(probs_list, dim=0).mean(dim=0)

        topk = min(top_k, len(self.classes))
        idxs = probs.topk(topk).indices.cpu().tolist()
        return [(self.classes[i], float(probs[i])) for i in idxs]

    def predict(self, image_path: str | Path, top_k: int = 3, auto_crop: bool = False) -> list[tuple[str, float]]:
        img = Image.open(image_path)
        return self.predict_pil(img, top_k=top_k, auto_crop=auto_crop)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--image", type=Path, required=True)
    parser.add_argument("--top-k", type=int, default=3)
    parser.add_argument(
        "--auto-crop",
        action="store_true",
        help="Detect text blocks automatically and aggregate predictions "
        "across them. Use for full pages or sparse text images.",
    )
    args = parser.parse_args()

    predictor = FontPredictor(args.checkpoint)
    preds: Sequence[tuple[str, float]] = predictor.predict(
        args.image, top_k=args.top_k, auto_crop=args.auto_crop
    )
    print(f"Top-{len(preds)} predictions for {args.image}:")
    for cls, p in preds:
        print(f"  {cls:<30s}  {p*100:6.2f}%")


if __name__ == "__main__":
    main()
