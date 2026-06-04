"""Check text size in user images vs training data."""
import sys
sys.path.insert(0, '.')
from PIL import Image
import numpy as np
from pathlib import Path

def measure_text_size(img_path):
    """Estimate average character height by finding dark pixels."""
    img = Image.open(img_path).convert('L')
    arr = np.array(img)
    # Find dark pixels (text)
    dark = arr < 100
    # For each row, count dark pixels
    row_counts = dark.sum(axis=1)
    # Find rows with text
    text_rows = np.where(row_counts > 5)[0]
    if len(text_rows) == 0:
        return None
    # Group consecutive text rows into lines
    lines = []
    current = [text_rows[0]]
    for r in text_rows[1:]:
        if r - current[-1] <= 3:
            current.append(r)
        else:
            lines.append(current)
            current = [r]
    lines.append(current)
    heights = [len(line) for line in lines]
    return {
        'image_size': img.size,
        'num_lines': len(lines),
        'avg_line_height_px': np.mean(heights),
        'min_height': min(heights),
        'max_height': max(heights),
    }

paths = [
    ('download.png (Arial)', r'C:\Users\lucas\ai-font-recognition\font-recognition-ai\download.png'),
    ('image.png (Verdana)', r'C:\Users\lucas\OneDrive\Desktop\image.png'),
    ('Screenshot 010912', r'C:\Users\lucas\OneDrive\Desktop\Screenshot 2026-06-04 010912.png'),
    ('Screenshot 010615', r'C:\Users\lucas\OneDrive\Desktop\Screenshot 2026-06-04 010615.png'),
    ('test_known_arial', 'test_known_arial.png'),
    ('test_known_opensans', 'test_known_opensans.png'),
]
for label, p in paths:
    try:
        info = measure_text_size(p)
        if info:
            print(f"{label}: {info['image_size']}  lines={info['num_lines']}  avg_h={info['avg_line_height_px']:.0f}px  min={info['min_height']}  max={info['max_height']}")
    except Exception as e:
        print(f"{label}: error {e}")

# Sample training images
print("\nTraining data samples:")
import random
for cls_dir in random.sample(list(Path('dataset_aug_all').iterdir()), 3):
    jpgs = random.sample(list(cls_dir.glob('*.jpg')), 3)
    for jpg in jpgs:
        info = measure_text_size(str(jpg))
        if info:
            print(f"  {cls_dir.name}: {info['image_size']}  lines={info['num_lines']}  avg_h={info['avg_line_height_px']:.0f}px")
