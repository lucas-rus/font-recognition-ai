"""Test if resizing the user's image to a standard aspect helps.

The download.png has aspect 2.72 (very wide), while the screenshot has 1.78.
If the model is overfit to specific layouts, resizing to match training
distribution should fix the prediction.
"""

import sys
import os
from pathlib import Path

sys.path.insert(0, '.')
from PIL import Image
from src.inference_v2 import DocumentFontPredictor

predictor = DocumentFontPredictor('checkpoints_v3_effnet/best_v3.pth')
predictor_dense = DocumentFontPredictor('checkpoints_v2_realfonts/best_v2_dense.pth')

orig = Image.open(r'C:\Users\lucas\ai-font-recognition\font-recognition-ai\download.png').convert('RGB')
print(f"download.png: {orig.size}  aspect={orig.size[0]/orig.size[1]:.2f}")

# Try a few resizing strategies
def predict(predictor, img, label):
    preds = predictor.predict_document(img, top_k=3)
    top = ', '.join(f'{c} {p*100:.1f}%' for c, p in preds)
    print(f"  [{predictor.backbone:>12s}] {label}: {top}")

# 1. Original
predict(predictor, orig, "Original 1912x702")
predict(predictor_dense, orig, "Original 1912x702")

# 2. Resize to 1.78 aspect (same as screenshot)
new_w = 1912
new_h = int(1912 / 1.78)
resized_178 = orig.resize((new_w, new_h), Image.LANCZOS)
print(f"\nResized to {resized_178.size} aspect=1.78")
predict(predictor, resized_178, "1.78 aspect")
predict(predictor_dense, resized_178, "1.78 aspect")

# 3. Letterbox to square 1000x1000
sq = Image.new('RGB', (1000, 1000), (255, 255, 255))
sq.paste(orig, (0, 0))
predict(predictor, sq, "Square 1000x1000")
predict(predictor_dense, sq, "Square 1000x1000")

# 4. Just the top half (first 4 lines)
top_half = orig.crop((0, 0, orig.width, orig.height // 2))
print(f"\nTop half: {top_half.size}")
predict(predictor, top_half, "Top half (4 lines)")
predict(predictor_dense, top_half, "Top half (4 lines)")

# 5. Center crop to 1.0 aspect
w, h = orig.size
side = min(w, h)
cx, cy = w // 2, h // 2
center_crop = orig.crop((cx - side // 2, cy - side // 2, cx + side // 2, cy + side // 2))
print(f"\nCenter crop: {center_crop.size} aspect=1.00")
predict(predictor, center_crop, "Center crop 1.0")
predict(predictor_dense, center_crop, "Center crop 1.0")
