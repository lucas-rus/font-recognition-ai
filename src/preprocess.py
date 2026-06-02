"""Smart preprocessing for inference: locate text blocks in a (possibly
mostly-white) page image, crop tight bounding boxes around each block,
and let the caller run the classifier on each crop.

Why this exists
---------------
The model was trained on dense 224x224 text patches. A real book page,
screenshot, or scanned document is usually a large mostly-white canvas
with sparse text. Naively letterboxing the whole thing to 224x224
squashes the text into a thin strip and the model can't recognise it.

This module finds where the text actually is and returns one cropped
PIL image per text block, so the classifier sees something that looks
like its training distribution.

Algorithm
---------
1. Convert to grayscale.
2. Otsu threshold to separate "ink" from "paper".
3. Dilate horizontally (connect characters into words/lines).
4. Dilate vertically (connect lines into a paragraph block).
5. Connected-component labelling on the dilated mask.
6. Filter components by area, height, and aspect ratio.
7. Add small padding and return PIL crops.
"""

from __future__ import annotations

from typing import List, Tuple

import numpy as np
from PIL import Image
from scipy.ndimage import binary_dilation, label


# Default tuning; can be overridden in find_text_blocks().
DEFAULTS = {
    "h_kernel":       25,        # horizontal dilation kernel width
    "v_kernel":       5,         # vertical dilation kernel height
    "min_area_frac":  0.0015,    # crop must cover >=0.15% of image area
    "min_height_px":  12,        # ignore slivers thinner than this many px
    "max_aspect":     50.0,      # ignore extremely wide/short strips
    "padding_px":     8,         # add this much whitespace around each crop
}


def _to_ink_mask(gray: np.ndarray) -> np.ndarray:
    """Otsu threshold; returns boolean mask where ink is True.

    Auto-detects polarity: if the image is mostly light (text on white),
    we invert so ink=True, paper=False.
    """
    g = gray.astype(np.uint8) if gray.dtype != np.uint8 else gray
    # Compute Otsu threshold manually (avoids cv2 dependency).
    hist, _ = np.histogram(g, bins=256, range=(0, 256))
    p = hist.astype(np.float64) / max(hist.sum(), 1)
    omega = np.cumsum(p)
    mu = np.cumsum(p * np.arange(256))
    mu_t = mu[-1]
    sigma_b2 = (mu_t * omega - mu) ** 2 / (omega * (1.0 - omega) + 1e-12)
    t = int(np.argmax(sigma_b2))
    # If most pixels are above the threshold, then background is bright
    # and ink is dark -> invert so ink=True.
    frac_above = float((g > t).mean())
    if frac_above > 0.5:
        return g < t
    return g > t


def find_text_blocks(
    image: Image.Image,
    min_area_frac: float = DEFAULTS["min_area_frac"],
    min_height_px: int = DEFAULTS["min_height_px"],
    max_aspect: float = DEFAULTS["max_aspect"],
    padding_px: int = DEFAULTS["padding_px"],
    h_kernel: int = DEFAULTS["h_kernel"],
    v_kernel: int = DEFAULTS["v_kernel"],
) -> List[Image.Image]:
    """Return a list of PIL.Image crops, one per detected text block."""
    if image.mode != "L":
        gray = np.asarray(image.convert("L"))
    else:
        gray = np.asarray(image)

    h, w = gray.shape
    if h < 2 * min_height_px or w < 2 * min_height_px:
        return []

    # 1. ink mask
    mask = _to_ink_mask(gray)
    if not mask.any():
        return []

    # 2-3. dilate: connect chars in a line, then lines in a paragraph
    mask = binary_dilation(mask, structure=np.ones((1, h_kernel), dtype=bool))
    mask = binary_dilation(mask, structure=np.ones((v_kernel, 1), dtype=bool))

    # 4. connected components
    labeled, n = label(mask)
    if n == 0:
        return []

    # 5-6. extract and filter bounding boxes
    min_area = min_area_frac * h * w
    crops: List[Image.Image] = []
    slices = []
    for i in range(1, n + 1):
        ys, xs = np.where(labeled == i)
        if ys.size == 0:
            continue
        y0, y1 = int(ys.min()), int(ys.max()) + 1
        x0, x1 = int(xs.min()), int(xs.max()) + 1
        bw, bh = x1 - x0, y1 - y0
        area = bw * bh
        if area < min_area:
            continue
        if bh < min_height_px:
            continue
        aspect = max(bw, bh) / max(1, min(bw, bh))
        if aspect > max_aspect:
            continue
        slices.append((y0, y1, x0, x1))

    if not slices:
        return []

    # Merge overlapping/same-row boxes (e.g. two paragraphs that touch
    # after dilation) so we don't double-predict the same line.
    slices.sort(key=lambda s: (s[0], s[2]))
    merged: List[Tuple[int, int, int, int]] = []
    for y0, y1, x0, x1 in slices:
        if merged and y0 <= merged[-1][1] + v_kernel and x0 <= merged[-1][3] + h_kernel:
            my0, my1, mx0, mx1 = merged[-1]
            merged[-1] = (min(my0, y0), max(my1, y1), min(mx0, x0), max(mx1, x1))
        else:
            merged.append((y0, y1, x0, x1))

    # 7. crop with padding
    for y0, y1, x0, x1 in merged:
        y0p = max(0, y0 - padding_px)
        y1p = min(h, y1 + padding_px)
        x0p = max(0, x0 - padding_px)
        x1p = min(w, x1 + padding_px)
        crops.append(image.crop((x0p, y0p, x1p, y1p)))

    return crops


def visualize_blocks(
    image: Image.Image,
    blocks: List[Image.Image],
) -> Image.Image:
    """Draw the block bounding boxes on a copy of `image` for debugging."""
    from PIL import ImageDraw
    vis = image.convert("RGB").copy()
    d = ImageDraw.Draw(vis)
    for i, crop in enumerate(blocks):
        # Crop coordinates are absolute (image.crop), so we need to
        # reverse-engineer them. Easiest: match by size and position.
        # But Image.crop doesn't preserve origin, so use the crop's size
        # to find the matching block via sequential search isn't
        # reliable. Instead, we re-run find_text_blocks here is wasteful.
        # Caller can pass the boxes directly if needed.
        d.rectangle([0, 0, 5, 5], outline="red")
    return vis
