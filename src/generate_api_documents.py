"""Generate realistic scanned documents using an LLM API (OpenRouter) for text.

Pipeline
--------
1. Prompt an LLM to write realistic document text (letter, legal, academic,
   form, novel excerpt) with a specific theme.
2. Render the text in an HTML page styled with the target font (via
   Playwright + @font-face base64 embedding).
3. Apply scan distortions (noise, blur, skew, paper texture, JPEG artefacts).
4. Save the final image for training.

Usage:
    $env:OPENROUTER_API_KEY = "sk-or-..."
    python -m src.generate_api_documents --per-class 50 --out dataset_api
"""

from __future__ import annotations

import argparse
import base64
import io
import json
import os
import random
import sys
import time
from pathlib import Path

import numpy as np
import requests
from PIL import Image, ImageFilter, ImageEnhance
from playwright.sync_api import sync_playwright
from tqdm import tqdm

from .font_config import all_class_names, LEGAL_AND_COMMON_FONTS, FontSpec
from .generate_fullpage_dataset import TextBank, SEED

API_URL = "https://openrouter.ai/api/v1/chat/completions"
DEFAULT_MODEL = "google/gemini-2.5-flash-preview:free"

_DOC_TYPES = [
    ("business_letter", "a formal business letter body (3-4 paragraphs)"),
    ("legal_opinion", "a legal opinion excerpt (2-3 paragraphs with formal language)"),
    ("academic_paper", "an academic paper abstract and introduction (3 paragraphs)"),
    ("form", "a structured government form with labeled fields and short answers"),
    ("novel_excerpt", "a novel excerpt with dialogue and descriptive prose (3-4 paragraphs)"),
    ("memo", "an internal company memo (2-3 paragraphs)"),
    ("receipt", "a detailed itemised receipt with line items and totals"),
]


def _api_key() -> str:
    key = os.environ.get("OPENROUTER_API_KEY", "")
    if not key:
        print("[ERROR] Set OPENROUTER_API_KEY environment variable.", file=sys.stderr)
        sys.exit(1)
    return key


def _generate_text(doc_type: str, description: str, model: str, api_key: str) -> str | None:
    """Ask the LLM for realistic document text. Returns plain text or None on failure."""
    themes = [
        "quarterly financial results", "new HR policy changes", "a contract dispute",
        "climate change research findings", "a product launch", "historical fiction set in Victorian London",
        "a travel itinerary", "medical diagnostic guidelines", "software engineering best practices",
        "urban planning proposals", "ancient Roman politics", "a detective mystery",
    ]
    theme = random.choice(themes)

    system_msg = (
        "You are a helpful document generator. "
        "Write only the body text of the document. "
        "Do NOT include metadata, markdown formatting, signatures, addresses, or headers. "
        "Output plain paragraphs separated by blank lines."
    )
    user_msg = (
        f"Write {description} about: {theme}. "
        f"Total length should be roughly 200-400 words. "
        "Use realistic, natural language. No markdown, no headers."
    )

    payload = {
        "model": model,
        "messages": [
            {"role": "system", "content": system_msg},
            {"role": "user", "content": user_msg},
        ],
        "temperature": 0.8,
        "max_tokens": 600,
    }
    headers = {
        "Authorization": f"Bearer {api_key}",
        "Content-Type": "application/json",
        "HTTP-Referer": "https://localhost",
        "X-Title": "FontRecognitionDocGen",
    }

    try:
        r = requests.post(API_URL, headers=headers, json=payload, timeout=60)
        r.raise_for_status()
        data = r.json()
        if "choices" not in data or not data["choices"]:
            print(f"[warn] Empty choices: {data}", file=sys.stderr)
            return None
        content = data["choices"][0]["message"]["content"]
        # Clean up
        lines = [line.strip() for line in content.splitlines() if line.strip()]
        return "\n\n".join(lines)
    except Exception as e:
        print(f"[warn] API call failed: {e}", file=sys.stderr)
        return None


def _load_font_b64(spec: FontSpec, bold: bool = False) -> str:
    """Return base64-encoded font data for the first available path."""
    paths = spec.paths
    path = paths[1] if bold and len(paths) > 1 else paths[0]
    if not path.exists():
        # Fallback
        path = paths[0]
    return base64.b64encode(path.read_bytes()).decode()


def _render_html_to_image(
    text: str,
    font_b64: str,
    font_family_name: str,
    width: int = 900,
    height: int = 1200,
    font_size: int = 18,
) -> Image.Image:
    """Use Playwright to render HTML and return a PIL image."""
    html = f"""<!DOCTYPE html>
<html>
<head>
<meta charset="UTF-8">
<style>
  @font-face {{
    font-family: 'TargetFont';
    src: url(data:font/truetype;charset=utf-8;base64,{font_b64}) format('truetype');
  }}
  body {{
    font-family: 'TargetFont', serif;
    font-size: {font_size}px;
    line-height: 1.6;
    color: #1a1a1a;
    margin: 60px 70px;
    width: {width - 140}px;
    background: #fdfbf7;
  }}
  p {{
    margin: 0 0 1.2em 0;
    text-align: justify;
    hyphens: auto;
  }}
  h1 {{
    font-size: {font_size + 6}px;
    margin-bottom: 0.8em;
    font-weight: bold;
  }}
</style>
</head>
<body>
{text}
</body>
</html>"""

    with sync_playwright() as p:
        browser = p.chromium.launch()
        page = browser.new_page(viewport={"width": width, "height": height})
        page.set_content(html)
        # Wait for fonts to load
        page.wait_for_timeout(500)
        png_bytes = page.screenshot(type="png")
        browser.close()

    img = Image.open(io.BytesIO(png_bytes)).convert("RGB")
    return img


def _apply_scan_distortions(img: Image.Image) -> Image.Image:
    """Make a clean digital render look like a scanned page."""
    # 1. Slight random rotation (-1.0 to +1.0 deg)
    angle = random.uniform(-1.0, 1.0)
    img = img.rotate(angle, resample=Image.BICUBIC, expand=False, fillcolor=(253, 251, 247))

    # 2. Gaussian blur (0.3-0.8 px) to simulate scan softness
    radius = random.uniform(0.3, 0.8)
    img = img.filter(ImageFilter.GaussianBlur(radius=radius))

    # 3. Additive noise
    arr = np.array(img, dtype=np.float32)
    noise = np.random.normal(0, random.uniform(2, 5), arr.shape)
    arr = np.clip(arr + noise, 0, 255).astype(np.uint8)
    img = Image.fromarray(arr)

    # 4. Brightness / contrast shift
    factor_b = random.uniform(0.92, 1.08)
    factor_c = random.uniform(0.9, 1.1)
    img = ImageEnhance.Brightness(img).enhance(factor_b)
    img = ImageEnhance.Contrast(img).enhance(factor_c)

    # 5. JPEG artefacts (save and re-open)
    quality = random.randint(65, 90)
    buf = io.BytesIO()
    img.save(buf, format="JPEG", quality=quality)
    buf.seek(0)
    img = Image.open(buf).convert("RGB")

    return img


def _one_document(
    spec: FontSpec,
    doc_type: str,
    doc_desc: str,
    model: str,
    api_key: str,
    img_size: tuple[int, int],
) -> Image.Image | None:
    text = _generate_text(doc_type, doc_desc, model, api_key)
    if not text:
        return None
    # Wrap in simple HTML paragraphs
    paragraphs = text.split("\n\n")
    html_body = "\n".join(f"<p>{p.replace(chr(10), ' ')}</p>" for p in paragraphs)
    # Occasionally add a heading
    if random.random() < 0.3:
        html_body = f"<h1>{doc_type.replace('_', ' ').title()}</h1>\n" + html_body

    font_b64 = _load_font_b64(spec, bold=random.random() < 0.3)
    img = _render_html_to_image(
        html_body, font_b64, spec.name,
        width=img_size[0], height=img_size[1],
        font_size=random.randint(16, 22),
    )
    img = _apply_scan_distortions(img)
    return img


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--per-class", type=int, default=50)
    parser.add_argument("--out", type=Path, default=Path("dataset_api"))
    parser.add_argument("--model", type=str, default=DEFAULT_MODEL)
    parser.add_argument("--img-size", type=int, nargs=2, default=[900, 1200])
    parser.add_argument("--seed", type=int, default=SEED)
    args = parser.parse_args()

    random.seed(args.seed)
    api_key = _api_key()
    out_dir: Path = args.out
    out_dir.mkdir(parents=True, exist_ok=True)

    specs = list(LEGAL_AND_COMMON_FONTS)
    bank = TextBank()

    for spec in specs:
        cls_dir = out_dir / spec.name
        cls_dir.mkdir(parents=True, exist_ok=True)
        existing = len(list(cls_dir.glob("*.jpg")))
        to_make = args.per_class - existing
        if to_make <= 0:
            print(f"{spec.name}: already has {existing} images, skipping.")
            continue

        print(f"\nGenerating {to_make} API documents for {spec.name} ...")
        ok = 0
        for i in tqdm(range(to_make), desc=spec.name):
            doc_type, doc_desc = random.choice(_DOC_TYPES)
            img = _one_document(spec, doc_type, doc_desc, args.model, api_key, tuple(args.img_size))
            if img is not None:
                img.save(cls_dir / f"{ok:05d}.jpg", quality=random.randint(75, 95))
                ok += 1
            else:
                # API failure: fall back to local text bank + simple render
                text = bank.sample("prose")
                paragraphs = text.split("\n\n")[:4]
                html_body = "\n".join(f"<p>{p}</p>" for p in paragraphs)
                font_b64 = _load_font_b64(spec)
                img = _render_html_to_image(
                    html_body, font_b64, spec.name,
                    width=args.img_size[0], height=args.img_size[1],
                    font_size=random.randint(16, 22),
                )
                img = _apply_scan_distortions(img)
                img.save(cls_dir / f"{ok:05d}.jpg", quality=random.randint(75, 95))
                ok += 1
            # Brief pause to be polite to the API
            time.sleep(0.5)

        print(f"{spec.name}: saved {ok} images.")

    print(f"\nDone. Output: {out_dir}")


if __name__ == "__main__":
    main()
