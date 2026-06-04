"""Generate 2 demo scan documents using local text (no API needed)."""

import io
import base64
import random
from pathlib import Path
from PIL import Image, ImageFilter, ImageEnhance
from playwright.sync_api import sync_playwright
import numpy as np

from src.generate_fullpage_dataset import TextBank
from src.font_config import LEGAL_AND_COMMON_FONTS

random.seed(42)
bank = TextBank()

def make_doc(spec, idx: int):
    text = bank.sample("prose")
    paras = text.split("\n\n")[:4]
    body = "\n".join(f"<p>{p}</p>" for p in paras)

    font_path = spec.paths[0]
    font_b64 = base64.b64encode(font_path.read_bytes()).decode()

    html = (
        "<!DOCTYPE html><html><head><meta charset='UTF-8'><style>"
        f"@font-face {{ font-family: 'TF'; src: url(data:font/truetype;charset=utf-8;base64,{font_b64}) format('truetype'); }}"
        "body { font-family: 'TF', serif; font-size: 18px; line-height: 1.6; color: #1a1a1a; margin: 60px 70px; width: 760px; background: #fdfbf7; }"
        "p { margin: 0 0 1.2em 0; text-align: justify; }"
        "h1 { font-size: 24px; margin-bottom: 0.8em; font-weight: bold; }"
        "</style></head><body>"
        f"<h1>Document {idx+1} – {spec.name.replace('_', ' ')}</h1>"
        + body +
        "</body></html>"
    )

    with sync_playwright() as p:
        browser = p.chromium.launch()
        page = browser.new_page(viewport={"width": 900, "height": 1200})
        page.set_content(html)
        page.wait_for_timeout(600)
        png = page.screenshot(type="png")
        browser.close()

    img = Image.open(io.BytesIO(png)).convert("RGB")

    # Scan distortions
    angle = random.uniform(-1.5, 1.5)
    img = img.rotate(angle, resample=Image.BICUBIC, expand=False, fillcolor=(253, 251, 247))
    img = img.filter(ImageFilter.GaussianBlur(radius=random.uniform(0.6, 1.2)))
    arr = np.array(img, dtype=np.float32)
    noise = np.random.normal(0, random.uniform(4, 8), arr.shape)
    arr = np.clip(arr + noise, 0, 255).astype(np.uint8)
    img = Image.fromarray(arr)
    img = ImageEnhance.Brightness(img).enhance(random.uniform(0.88, 0.96))
    img = ImageEnhance.Contrast(img).enhance(random.uniform(0.82, 0.92))
    texture = Image.new("RGB", img.size, (random.randint(235,245), random.randint(230,240), random.randint(215,225)))
    img = Image.blend(img, texture, alpha=random.uniform(0.1, 0.2))
    buf = io.BytesIO()
    img.save(buf, format="JPEG", quality=random.randint(50, 65))
    buf.seek(0)
    img = Image.open(buf).convert("RGB")
    return img

specs = list(LEGAL_AND_COMMON_FONTS)
for i in range(2):
    spec = random.choice(specs)
    img = make_doc(spec, i)
    out_name = f"demo_scan_{i+1}_{spec.name}.jpg"
    img.save(out_name, quality=70)
    print(f"Saved {out_name}  ({img.size})")
