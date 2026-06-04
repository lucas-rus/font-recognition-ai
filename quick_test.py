"""Quick test of the trained model on user images."""
import sys
import os
from pathlib import Path

sys.path.insert(0, '.')
from src.inference_v2 import DocumentFontPredictor

predictor = DocumentFontPredictor('checkpoints_v3_effnet/best_v3.pth')
print(f"Backbone: {predictor.backbone}")
print()

paths = [
    ('download.png (Arial Word doc)', r'C:\Users\lucas\Downloads\download.png'),
    ('image.png (Verdana, Desktop)', r'C:\Users\lucas\OneDrive\Desktop\image.png'),
    ('test_known_arial.png', 'test_known_arial.png'),
    ('test_known_opensans.png', 'test_known_opensans.png'),
]

for label, path in paths:
    if not os.path.exists(path):
        print(f"{label}: NOT FOUND at {path}")
        continue
    print(f"{label}:")
    preds = predictor.predict_document(path, top_k=5)
    for cls, prob in preds:
        print(f"  {cls:<25s} {prob*100:6.2f}%")
    print()
