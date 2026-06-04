"""Render the same text in Arial and Verdana at the same size to verify fonts.

This compares the user's real images against genuine Arial/Verdana renders
so we can see which one they actually match.
"""

from __future__ import annotations

import sys
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont, ImageChops

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))
from src.font_config import LEGAL_AND_COMMON_FONTS

ARIAL = ROOT / "fonts" / "windows" / "Arial-Regular.ttf"
VERDANA = ROOT / "fonts" / "windows" / "Verdana-Regular.ttf"
ARIAL_BOLD = ROOT / "fonts" / "windows" / "Arial-Bold.ttf"
VERDANA_BOLD = ROOT / "fonts" / "windows" / "Verdana-Bold.ttf"

LOREM = ("Sed ut perspiciatis unde omnis iste natus error sit voluptatem "
         "accusantium doloremque laudantium, totam rem aperiam, eaque ipsa "
         "quae ab illo inventore veritatis et quasi architecto beatae vitae "
         "dicta sunt explicabo. Nemo enim ipsam voluptatem quia voluptas sit "
         "aspernatur aut odit aut fugit, sed quia consequuntur magni dolores "
         "eos qui ratione voluptatem sequi nesciunt. Neque porro quisquam "
         "est, qui dolorem ipsum quia dolor sit amet, consectetur, adipisci "
         "velit, sed quia non numquam eius modi tempora incidunt ut labore "
         "et dolore magnam aliquam quaerat voluptatem. Ut enim ad minima "
         "veniam, quis nostrum exercitationem ullam corporis suscipit "
         "laboriosam, nisi ut aliquid ex ea commodi consequatur? Quis autem "
         "vel eum iure reprehenderit qui in ea voluptate velit esse quam "
         "nihil molestiae consequatur, vel illum qui dolorem eum fugiat quo "
         "voluptas nulla pariatur?")

PEPSI = "Pepsi Pepsi max max max"


def render_text(text: str, font_path: Path, size: int, width: int, height: int,
                line_h_mult: float = 1.4, alignment: str = "left",
                margin: int = 0) -> Image.Image:
    img = Image.new("RGB", (width, height), (255, 255, 255))
    draw = ImageDraw.Draw(img)
    font = ImageFont.truetype(str(font_path), size)
    import textwrap
    bbox = font.getbbox("A")
    char_w = max(1, (bbox[2] - bbox[0]) if bbox else size * 0.5)
    wrap_w = max(1, (width - 2 * margin) // char_w)
    lines = textwrap.wrap(text, width=wrap_w) or [""]
    bbox_h = font.getbbox("Ag")
    line_h = int((bbox_h[3] - bbox_h[1]) * line_h_mult) if bbox_h else int(size * line_h_mult)
    y = margin
    for line in lines:
        if y + line_h > height - margin:
            break
        bb = draw.textbbox((0, 0), line, font=font)
        w = bb[2] - bb[0]
        if alignment == "left":
            x = margin
        elif alignment == "right":
            x = width - margin - w
        else:
            x = (width - w) // 2
        draw.text((x, y), line, fill=(0, 0, 0), font=font)
        y += line_h
    return img


def best_match(target: Image.Image, candidates: list[tuple[str, Image.Image]]
               ) -> list[tuple[str, float]]:
    """Lower MSE = better match.  Return sorted list of (name, mse)."""
    target_gray = target.convert("L")
    results = []
    for name, img in candidates:
        # Resize candidate to match target size
        img_r = img.convert("L").resize(target.size, Image.LANCZOS)
        diff = ImageChops.difference(target_gray, img_r)
        mse = sum(p * p for p in diff.getdata()) / (target.width * target.height)
        results.append((name, mse))
    results.sort(key=lambda x: x[1])
    return results


def main():
    # Load user images
    arial_user = Image.open(ROOT / "download.png").convert("RGB")
    verdana_user = Image.open(r"C:\Users\lucas\OneDrive\Desktop\image.png").convert("RGB")

    # Render Lorem Ipsum in Arial and Verdana at sizes that match
    # download.png is 1912x702 — text spans almost full width with normal margins
    # Render at size ~36px with no margin
    print(f"download.png size: {arial_user.size}")
    print(f"image.png size: {verdana_user.size}")
    print()

    # For download.png: render Lorem at matching size and width
    candidates_dl = [
        ("Arial (s=34)",  render_text(LOREM, ARIAL, 34, 1912, 702, line_h_mult=1.4, margin=10)),
        ("Verdana (s=34)", render_text(LOREM, VERDANA, 34, 1912, 702, line_h_mult=1.4, margin=10)),
        ("Arial (s=32)",  render_text(LOREM, ARIAL, 32, 1912, 702, line_h_mult=1.4, margin=10)),
        ("Verdana (s=32)", render_text(LOREM, VERDANA, 32, 1912, 702, line_h_mult=1.4, margin=10)),
        ("Arial (s=30)",  render_text(LOREM, ARIAL, 30, 1912, 702, line_h_mult=1.4, margin=10)),
        ("Verdana (s=30)", render_text(LOREM, VERDANA, 30, 1912, 702, line_h_mult=1.4, margin=10)),
    ]

    print("=== download.png match scores (lower MSE = better) ===")
    for name, mse in best_match(arial_user, candidates_dl):
        print(f"  {name:<20s}  MSE = {mse:.1f}")

    # For image.png: render Pepsi in Arial and Verdana
    # image.png is 1484x844 — text is widely spaced (slide style)
    candidates_im = [
        ("Arial (s=60, ws=1.0)",  render_text(PEPSI, ARIAL, 60, 1484, 844, line_h_mult=1.4, margin=10)),
        ("Verdana (s=60, ws=1.0)", render_text(PEPSI, VERDANA, 60, 1484, 844, line_h_mult=1.4, margin=10)),
        ("Arial (s=72, ws=1.0)",  render_text(PEPSI, ARIAL, 72, 1484, 844, line_h_mult=1.4, margin=10)),
        ("Verdana (s=72, ws=1.0)", render_text(PEPSI, VERDANA, 72, 1484, 844, line_h_mult=1.4, margin=10)),
        ("Arial (s=80, ws=1.0)",  render_text(PEPSI, ARIAL, 80, 1484, 844, line_h_mult=1.4, margin=10)),
        ("Verdana (s=80, ws=1.0)", render_text(PEPSI, VERDANA, 80, 1484, 844, line_h_mult=1.4, margin=10)),
    ]

    print()
    print("=== image.png match scores (lower MSE = better) ===")
    for name, mse in best_match(verdana_user, candidates_im):
        print(f"  {name:<25s}  MSE = {mse:.1f}")

    # Save side-by-side comparisons for visual inspection
    out = ROOT / "compare_fonts.png"
    canvas = Image.new("RGB", (1484 * 2 + 20, 844), (255, 255, 255))
    canvas.paste(arial_user, (0, 0))
    canvas.paste(verdana_user, (1484 + 20, 0))
    canvas.save(out)
    print(f"\nSaved side-by-side comparison: {out}")


if __name__ == "__main__":
    main()
