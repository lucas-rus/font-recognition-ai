"""Generate 1,000 dense document-style images per font.

Mimics real Word/book pages: tight line spacing, minimal margins,
full paragraphs.  Adds to dataset_aug_all/<class>/.
"""

from __future__ import annotations

import multiprocessing as mp
import random
import re
import textwrap
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont
from tqdm import tqdm

from src.font_config import LEGAL_AND_COMMON_FONTS, TEXT_DIR

SEED = 43
random.seed(SEED)


def _load_sentences() -> list[str]:
    texts = []
    for name in ("prose.txt", "legal.txt"):
        p = TEXT_DIR / name
        if p.exists():
            txt = p.read_text(encoding="utf-8", errors="ignore")
            sents = re.split(r"(?<=[.!?])\s+", txt)
            texts.extend([s.strip() for s in sents if 20 <= len(s.strip()) <= 200])
    return texts


SENTENCES = _load_sentences()
FONT_MAP = {spec.name: [p for p in spec.paths if p.exists()][0] for spec in LEGAL_AND_COMMON_FONTS if any(p.exists() for p in spec.paths)}


def _gen_dense(args: tuple) -> bool:
    class_name, font_path_str, idx, out_dir = args
    try:
        font = ImageFont.truetype(font_path_str, 32)
    except Exception:
        return False

    n_sent = random.randint(4, 10)
    start = random.randint(0, max(0, len(SENTENCES) - n_sent))
    para = " ".join(SENTENCES[start:start + n_sent])

    width = random.choice([900, 1000, 1100, 1200])
    height = random.randint(400, 700)
    img = Image.new("RGB", (width, height), (255, 255, 255))
    draw = ImageDraw.Draw(img)

    # Tight wrap
    bbox = font.getbbox("A")
    char_w = max(1, bbox[2] - bbox[0]) if bbox else 16
    wrap_w = max(1, (width - 30) // char_w)
    lines = textwrap.wrap(para, width=wrap_w)

    line_h = 36
    y = 15
    for line in lines:
        if y + line_h > height - 15:
            break
        draw.text((15, y), line, fill=(0, 0, 0), font=font)
        y += line_h

    img.save(Path(out_dir) / f"{idx:05d}.jpg", quality=95)
    return True


def generate_class(class_name: str, font_path: Path, out_dir: Path, n: int) -> int:
    out_dir.mkdir(parents=True, exist_ok=True)
    existing = len(list(out_dir.glob("*.jpg")))
    tasks = [(class_name, str(font_path), existing + i, str(out_dir)) for i in range(n)]
    ok = 0
    workers = max(1, mp.cpu_count())
    with mp.Pool(workers) as pool:
        for r in tqdm(pool.imap_unordered(_gen_dense, tasks), total=n, desc=class_name):
            if r:
                ok += 1
    return ok


def main() -> None:
    N = 1000
    ROOT = Path("dataset_aug_all")
    for spec in LEGAL_AND_COMMON_FONTS:
        fp = FONT_MAP.get(spec.name)
        if fp is None:
            print(f"[SKIP] {spec.name}: no font")
            continue
        out = ROOT / spec.name
        ok = generate_class(spec.name, fp, out, N)
        print(f"  {spec.name}: {ok}/{N} done. Total: {len(list(out.glob('*.jpg')))}")
    print(f"\nDone. All classes have +{N} dense document images.")


if __name__ == "__main__":
    main()
