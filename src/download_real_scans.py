"""Download real public-domain scanned book pages for testing.

Sources
-------
* Internet Archive (archive.org) – millions of scanned public-domain books.
  We fetch a small curated list of known high-quality scans.
* Wikisource – clean public-domain text pages rendered as images.

These images have **no font labels**, so they are intended for:
1. Qualitative testing of the inference pipeline.
2. Creating a realistic out-of-distribution benchmark.
3. Optional pseudo-labelling with a strong pre-trained model.

Usage:
    python -m src.download_real_scans --out real_scans --n-images 50
"""

from __future__ import annotations

import argparse
import io
import random
import time
from pathlib import Path

import requests
from PIL import Image
from tqdm import tqdm

# A handful of known public-domain book IDs on archive.org that have
# high-quality scanned pages.  We download a random page from each.
_ARCHIVE_ORG_IDS = [
    "adventuresofsher00doylrich",   # Sherlock Holmes
    "prideprejudice00aust",          # Pride and Prejudice
    "greatgatsby00fscott",           # The Great Gatsby (PD)
    "mobydickorwhale01melvuoft",     # Moby Dick
    "alicesadventures19033carr",     # Alice in Wonderland
    "wizardofoz00baum",              # Wizard of Oz
    "secretgarden00burn",              # The Secret Garden
    "taleoftwocities00dick",         # A Tale of Two Cities
    "dracula00stok",                  # Dracula
    "frankenstein00shel",            # Frankenstein
]

# archive.org IIIF endpoint: /download/<id>/page/n<page>/max/1200/0/default.jpg
_IIIF_TEMPLATE = (
    "https://archive.org/download/{id}/page/n{page}/max/1200/0/default.jpg"
)


def _fetch_image(url: str, timeout: int = 30) -> Image.Image | None:
    try:
        r = requests.get(url, timeout=timeout)
        r.raise_for_status()
        return Image.open(io.BytesIO(r.content)).convert("RGB")
    except Exception as e:
        return None


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--out", type=Path, default=Path("real_scans"))
    parser.add_argument("--n-images", type=int, default=50,
                        help="Number of page images to download.")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    random.seed(args.seed)
    args.out.mkdir(parents=True, exist_ok=True)

    downloaded = 0
    attempts = 0
    pbar = tqdm(total=args.n_images, desc="Downloading real scans")

    # Cycle through book IDs, trying random pages until we hit the target.
    ids = list(_ARCHIVE_ORG_IDS)
    random.shuffle(ids)
    idx = 0
    while downloaded < args.n_images and attempts < args.n_images * 10:
        book_id = ids[idx % len(ids)]
        page = random.randint(3, 40)  # Skip cover / front matter
        url = _IIIF_TEMPLATE.format(id=book_id, page=page)
        img = _fetch_image(url)
        attempts += 1
        if img is not None and min(img.size) >= 400:
            save_path = args.out / f"scan_{downloaded:03d}.jpg"
            img.save(save_path, quality=90)
            downloaded += 1
            pbar.update(1)
        else:
            # Brief back-off so we don't hammer the server
            time.sleep(0.3)
        idx += 1

    pbar.close()
    print(f"Downloaded {downloaded} real scanned pages to {args.out}")


if __name__ == "__main__":
    main()
