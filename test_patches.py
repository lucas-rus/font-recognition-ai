"""Test if a single 224x224 patch of the user's text predicts correctly.

The model should be able to identify Arial from a single patch.
If it can't even do that, then the letterforms are truly ambiguous.
"""

import sys
import os
from pathlib import Path

sys.path.insert(0, '.')
from PIL import Image
from src.inference_v2 import DocumentFontPredictor

predictor = DocumentFontPredictor('checkpoints_v3_effnet/best_v3.pth')
predictor_v2 = DocumentFontPredictor('checkpoints_v2_realfonts/best_v2_dense.pth')

orig = Image.open(r'C:\Users\lucas\ai-font-recognition\font-recognition-ai\download.png').convert('RGB')
print(f"download.png: {orig.size}")

# Crop a 224x224 patch from the middle of the image
w, h = orig.size
patch = orig.crop((w // 2 - 112, h // 2 - 112, w // 2 + 112, h // 2 + 112))
patch.save('patch_arial_middle.png')
print(f"Middle patch: {patch.size}")

# Predict the patch directly
for p in [predictor, predictor_v2]:
    t = p._preprocess if hasattr(p, '_preprocess') else None
    from src.inference_v2 import _preprocess
    t_img = _preprocess(patch)
    out = p._predict_tensor(t_img)
    top3 = out.topk(3)
    print(f"\n[{p.backbone}] Middle patch top-3:")
    for prob, idx in zip(top3.values, top3.indices):
        print(f"  {p.classes[idx]:<25s} {float(prob)*100:6.2f}%")

# Now crop multiple patches
print("\n--- 5 patches from top, middle, bottom of download.png ---")
for y_start_frac in [0.1, 0.3, 0.5, 0.7, 0.9]:
    y = int(h * y_start_frac)
    p = orig.crop((100, y, 100 + 224, y + 224))
    t = _preprocess(p)
    out = predictor._predict_tensor(t)
    pred_idx = out.argmax().item()
    pred = predictor.classes[pred_idx]
    conf = out[pred_idx].item() * 100
    top2 = out.topk(2)
    print(f"  y={y_start_frac:.1f} -> {pred} {conf:.1f}% | " + ', '.join(f'{predictor.classes[i.item()]}({float(v)*100:.1f}%)' for v, i in zip(top2.values, top2.indices)))
