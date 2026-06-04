"""Test the EfficientNet model on a new screenshot."""
import sys
import os
from pathlib import Path

sys.path.insert(0, '.')
from src.inference_v2 import DocumentFontPredictor

# Load all three models
models = [
    ('best_v2 (resnet50, real fonts)', 'checkpoints_v2_realfonts/best_v2.pth'),
    ('best_v2_dense (resnet50, dense)', 'checkpoints_v2_realfonts/best_v2_dense.pth'),
    ('best_v3 (efficientnet, diverse)', 'checkpoints_v3_effnet/best_v3.pth'),
]

paths = [
    ('Screenshot (this one)', r'C:\Users\lucas\OneDrive\Desktop\Screenshot 2026-06-04 010615.png'),
    ('download.png (original)', r'C:\Users\lucas\ai-font-recognition\font-recognition-ai\download.png'),
    ('image.png (Verdana)', r'C:\Users\lucas\OneDrive\Desktop\image.png'),
]

for name, ckpt in models:
    if not os.path.exists(ckpt):
        continue
    print(f'\n=== {name}: {ckpt} ===')
    predictor = DocumentFontPredictor(ckpt)
    for label, path in paths:
        if not os.path.exists(path):
            print(f'  {label}: NOT FOUND')
            continue
        print(f'  {label}:')
        preds = predictor.predict_document(path, top_k=5)
        for cls, prob in preds:
            print(f'    {cls:<25s} {prob*100:6.2f}%')
