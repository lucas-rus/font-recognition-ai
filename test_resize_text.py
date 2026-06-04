"""Test if resizing fixes the prediction on user images."""
import sys, os
sys.path.insert(0, '.')
from PIL import Image
from src.inference_v2 import DocumentFontPredictor

predictor = DocumentFontPredictor('checkpoints_v3_effnet/best_v3_v2.pth')

for label, path, true_label in [
    ('download.png (true Arial)', r'C:\Users\lucas\ai-font-recognition\font-recognition-ai\download.png', 'Arial'),
    ('image.png (true Verdana)', r'C:\Users\lucas\OneDrive\Desktop\image.png', 'Verdana'),
]:
    img = Image.open(path).convert('RGB')
    print(f'\n=== {label} (orig {img.size}) ===')
    for scale, target_h in [(1.0, '~44px (orig)'), (0.7, '~31px'), (0.5, '~22px'), (0.4, '~18px')]:
        new = img.resize((int(img.width*scale), int(img.height*scale)), Image.LANCZOS)
        preds = predictor.predict_document(new, top_k=3)
        top = ', '.join(f'{c} {p*100:.1f}%' for c, p in preds)
        mark = 'OK' if preds[0][0] == true_label else 'X '
        print(f'  [{mark}] scale={scale} target_h={target_h} {new.size}: {top}')
