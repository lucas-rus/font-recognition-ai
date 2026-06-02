"""Legacy 7-font synthetic dataset generator.

Generates ~35k labeled images of text rendered in 7 common system fonts,
with random colors, positions, and "internet noise" (blur, grain, lines).
"""

import os
import random
from pathlib import Path
from typing import Sequence

import numpy as np
from PIL import Image, ImageDraw, ImageFont, ImageFilter
from tqdm import tqdm

# Configuration
NUM_TRAIN = 3000
NUM_VAL = 2000
IMAGE_SIZE: tuple[int, int] = (224, 224)
FONTS_DIR = Path("fonts")
DATASET_DIR = Path("dataset_7fonts")
SEED = 42

# 7 core fonts. Each entry is a list of .ttf files; one is sampled per image.
FONT_FAMILIES: dict[str, list[str]] = {
    "Arial": ["Arial.ttf", "Arial_Bold.ttf"],
    "Times_New_Roman": ["Times_New_Roman.ttf", "Times_New_Roman_Bold.ttf"],
    "Impact": ["Impact.ttf", "Impact.ttf"],  # only one variant available
    "Verdana": ["Verdana.ttf", "Verdana_Bold.ttf"],
    "Courier_New": ["Courier_New.ttf", "Courier_New_Bold.ttf"],
    "Comic_Sans_MS": ["Comic_Sans_MS.ttf", "Comic_Sans_MS_Bold.ttf"],
    "Georgia": ["Georgia.ttf", "Georgia_Bold.ttf"],
}

_FALLBACK_WORDS = [
    "Hello", "World", "Font", "Style", "Bold", "Regular",
    "Detection", "Machine", "Learning",
]

try:
    with open("words.txt", "r", encoding="utf-8") as f:
        WORD_LIST: list[str] = [
            w.strip() for w in f.readlines() if len(w.strip()) > 2
        ]
except FileNotFoundError:
    WORD_LIST = _FALLBACK_WORDS


def generate_random_text() -> str:
    """Pick 1-3 random words and join them with spaces."""
    num_words = random.choices([1, 2, 3], weights=[0.5, 0.4, 0.1])[0]
    if num_words > len(WORD_LIST):
        num_words = len(WORD_LIST)
    return " ".join(random.sample(WORD_LIST, num_words))


def _luminance(rgb: tuple[int, int, int]) -> float:
    """Perceived luminance using the Rec. 709 coefficients."""
    r, g, b = (c / 255.0 for c in rgb)
    return 0.2126 * r + 0.7152 * g + 0.0722 * b


def _contrasting_pair() -> tuple[tuple[int, int, int], tuple[int, int, int]]:
    """Return a (background, text) color pair with guaranteed contrast.

    Picks dark/light text and light/dark background, with at least 0.4
    luminance difference so text is always readable.
    """
    is_dark_bg = random.random() > 0.5
    if is_dark_bg:
        bg = (random.randint(0, 80), random.randint(0, 80), random.randint(0, 80))
        text = (random.randint(180, 255), random.randint(180, 255), random.randint(180, 255))
    else:
        bg = (random.randint(180, 255), random.randint(180, 255), random.randint(180, 255))
        text = (random.randint(0, 80), random.randint(0, 80), random.randint(0, 80))
    if abs(_luminance(bg) - _luminance(text)) < 0.4:
        # Force contrast: invert text brightness
        text = (0, 0, 0) if _luminance(bg) > 0.5 else (255, 255, 255)
    return bg, text


def _fits(draw: ImageDraw.ImageDraw, text: str, font: ImageFont.FreeTypeFont,
          max_w: int) -> bool:
    bbox = draw.textbbox((0, 0), text, font=font)
    return (bbox[2] - bbox[0]) <= max_w


def generate_image(font_family: str, font_files: Sequence[str], save_path: Path) -> None:
    """Render a single synthetic training image and save it to disk."""
    font_file = random.choice(font_files)
    font_path = FONTS_DIR / font_file

    font_size = random.randint(24, 55)
    try:
        font = ImageFont.truetype(str(font_path), font_size)
    except OSError as e:
        print(f"Error loading {font_path}: {e}")
        return

    bg_color, text_color = _contrasting_pair()
    img = Image.new("RGB", IMAGE_SIZE, color=bg_color)
    draw = ImageDraw.Draw(img)

    text = generate_random_text()
    if not _fits(draw, text, font, IMAGE_SIZE[0] - 10):
        text = random.choice(WORD_LIST)
        if not _fits(draw, text, font, IMAGE_SIZE[0] - 10):
            return  # Skip: this single word is still too wide for the size

    bbox = draw.textbbox((0, 0), text, font=font)
    w, h = bbox[2] - bbox[0], bbox[3] - bbox[1]

    max_x = max(0, IMAGE_SIZE[0] - w - 10)
    max_y = max(0, IMAGE_SIZE[1] - h - 10)
    x = random.randint(0, max_x)
    y = random.randint(0, max_y)

    draw.text((x, y), text, fill=text_color, font=font)

    # Synthetic "internet noise" to simulate pasted-from-the-web images.

    if random.random() > 0.7:
        for _ in range(random.randint(1, 3)):
            draw.line(
                [
                    random.randint(0, 223), random.randint(0, 223),
                    random.randint(0, 223), random.randint(0, 223),
                ],
                fill=(random.randint(0, 255), random.randint(0, 255), random.randint(0, 255)),
                width=random.randint(1, 2),
            )

    if random.random() > 0.8:
        img = img.filter(ImageFilter.GaussianBlur(radius=random.uniform(0.5, 1.0)))

    if random.random() > 0.8:
        pixels = np.array(img)
        noise = np.random.normal(0, 5, pixels.shape).astype(np.uint8)
        pixels = np.clip(pixels + noise, 0, 255).astype(np.uint8)
        img = Image.fromarray(pixels)

    img.save(save_path)


def create_dataset(split: str, num_per_class: int) -> None:
    """Generate all images for a given split (train/val)."""
    base_dir = DATASET_DIR / split
    for cls in FONT_FAMILIES:
        (base_dir / cls).mkdir(parents=True, exist_ok=True)

    print(f"Generating {split} dataset with colors and noise...")
    for cls, font_files in FONT_FAMILIES.items():
        for i in tqdm(range(num_per_class), desc=cls):
            save_path = base_dir / cls / f"{i:04d}.png"
            generate_image(cls, font_files, save_path)


if __name__ == "__main__":
    random.seed(SEED)
    np.random.seed(SEED)
    create_dataset("train", NUM_TRAIN)
    create_dataset("val", NUM_VAL)
    print("Dataset generation complete!")
