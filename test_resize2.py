"""Quick test: does resizing to standard size fix the prediction?"""
import sys, os
sys.path.insert(0, '.')
from PIL import Image
from src.inference_v2 import DocumentFontPredictor

predictor = DocumentFontPredictor('checkpoints_v3_effnet/best_v3.pth')

paths = [
    ('download.png (Arial)', r'C:\Users\lucas\ai-font-recognition\font-recognition-ai\download.png'),
    ('image.png (Verdana)', r'C:\Users\lucas\OneDrive\Desktop\image.png'),
]

# Try a few standard sizes that the model might have been biased toward
for label, path in paths:
    if not os.path.exists(path):
        continue
    img = Image.open(path).convert('RGB')
    print(f'\n=== {label}  orig={img.size}  pixels={img.size[0]*img.size[1]/1e3:.0f}k ===')
    for target in [(1000, 600), (1200, 800), (1500, 1000), (1600, 1200), (1920, 1080)]:
        resized = img.resize(target, Image.LANCZOS)
        preds = predictor.predict_document(resized, top_k=3)
        top = ', '.join(f'{c} {p*100:.1f}%' for c, p in preds)
        print(f'  {target}  ar={target[0]/target[1]:.2f}: {top}')
