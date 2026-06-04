import io
import base64
import random
from pathlib import Path
from PIL import Image, ImageFilter, ImageEnhance
from playwright.sync_api import sync_playwright
import numpy as np

font_path = Path("fonts/Arimo-Regular.ttf")
font_b64 = base64.b64encode(font_path.read_bytes()).decode()

text = "<p>The quick brown fox jumps over the lazy dog.</p><p>This is a heavily distorted scan test with noise, blur, and paper texture.</p>"

html = (
    "<!DOCTYPE html><html><head><meta charset='UTF-8'><style>"
    f"@font-face {{ font-family: 'TF'; src: url(data:font/truetype;charset=utf-8;base64,{font_b64}) format('truetype'); }}"
    "body { font-family: 'TF', serif; font-size: 18px; line-height: 1.6; color: #1a1a1a; margin: 60px 70px; width: 760px; background: #fdfbf7; }"
    "p { margin: 0 0 1.2em 0; text-align: justify; }"
    "</style></head><body>" + text + "</body></html>"
)

with sync_playwright() as p:
    browser = p.chromium.launch()
    page = browser.new_page(viewport={"width": 900, "height": 1200})
    page.set_content(html)
    page.wait_for_timeout(500)
    png = page.screenshot(type="png")
    browser.close()

img = Image.open(io.BytesIO(png)).convert("RGB")

angle = random.uniform(-1.5, 1.5)
img = img.rotate(angle, resample=Image.BICUBIC, expand=False, fillcolor=(253, 251, 247))
img = img.filter(ImageFilter.GaussianBlur(radius=1.2))
arr = np.array(img, dtype=np.float32)
noise = np.random.normal(0, 8, arr.shape)
arr = np.clip(arr + noise, 0, 255).astype(np.uint8)
img = Image.fromarray(arr)
img = ImageEnhance.Brightness(img).enhance(0.9)
img = ImageEnhance.Contrast(img).enhance(0.85)

texture = Image.new("RGB", img.size, (240, 235, 220))
img = Image.blend(img, texture, alpha=0.15)

buf = io.BytesIO()
img.save(buf, format="JPEG", quality=55)
buf.seek(0)
img = Image.open(buf).convert("RGB")
img.save("test_heavy_scan.jpg", quality=60)
print("Saved test_heavy_scan.jpg")
