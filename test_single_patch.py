"""Test: does a single 224x224 patch from the user's image get it right?"""
import sys, os
sys.path.insert(0, '.')
from PIL import Image
import numpy as np
from src.inference_v2 import DocumentFontPredictor, _preprocess

predictor = DocumentFontPredictor('checkpoints_v3_effnet/best_v3_v3.pth')

for label, path, true_label in [
    ('download.png (Arial)', r'C:\Users\lucas\ai-font-recognition\font-recognition-ai\download.png', 'Arial'),
    ('image.png (Verdana)', r'C:\Users\lucas\OneDrive\Desktop\image.png', 'Verdana'),
]:
    img = Image.open(path).convert('RGB')
    print(f'\n=== {label}  ({img.size}) ===')
    # Try many different patches across the image
    w, h = img.size
    np.random.seed(42)
    for y_frac in [0.05, 0.2, 0.4, 0.6, 0.8, 0.95]:
        for x_frac in [0.1, 0.3, 0.5, 0.7, 0.9]:
            x = int(w * x_frac)
            y = int(h * y_frac)
            x = max(0, min(x, w - 224))
            y = max(0, min(y, h - 224))
            patch = img.crop((x, y, x + 224, y + 224))
            t = _preprocess(patch)
            probs = predictor._predict_tensor(t)
            top = probs.argmax().item()
            conf = probs[top].item()
            top3 = probs.topk(3)
            mark = 'OK' if predictor.classes[top] == true_label else 'X '
            print(f'  [{mark}] patch ({x_frac:.1f},{y_frac:.1f}) -> {predictor.classes[top]} {conf*100:.1f}% | ' + ', '.join(f'{predictor.classes[i.item()]}({float(v)*100:.1f}%)' for v, i in zip(top3.values, top3.indices)))
