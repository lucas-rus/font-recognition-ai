import io
import base64
import random
from pathlib import Path
from PIL import Image, ImageFilter, ImageEnhance
from playwright.sync_api import sync_playwright
import numpy as np

font_path = Path("fonts/Arimo-Regular.ttf")
font_b64 = base64.b64encode(font_path.read_bytes()).decode()

text = "<p>The quick brown fox jumps over the lazy dog.</p><p>This is a test paragraph for the browser rendering pipeline.</p>"

html = (
    "<!DOCTYPE html>"
    "<html><head><meta charset='UTF-8'><style>"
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
print("Rendered size:", img.size)

angle = random.uniform(-1.0, 1.0)
img = img.rotate(angle, resample=Image.BICUBIC, expand=False, fillcolor=(253, 251, 247))
img = img.filter(ImageFilter.GaussianBlur(radius=0.5))
arr = np.array(img, dtype=np.float32)
noise = np.random.normal(0, 3, arr.shape)
arr = np.clip(arr + noise, 0, 255).astype(np.uint8)
img = Image.fromarray(arr)
img = ImageEnhance.Brightness(img).enhance(1.0)
img = ImageEnhance.Contrast(img).enhance(1.0)
buf = io.BytesIO()
img.save(buf, format="JPEG", quality=80)
buf.seek(0)
img = Image.open(buf).convert("RGB")
img.save("test_browser_scan.jpg", quality=85)
print("Saved test_browser_scan.jpg")
