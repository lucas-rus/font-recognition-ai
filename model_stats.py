"""Print model parameter counts and checkpoint sizes."""
import sys
import os
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(PROJECT_ROOT))

import torch
from src.model import build_model

print('=' * 60)
print('Model parameter counts (26-class classifier head)')
print('=' * 60)
for name in ['resnet18', 'resnet50', 'efficientnet_b0']:
    m = build_model(name, 26, pretrained=False)
    n_total = sum(p.numel() for p in m.parameters())
    n_backbone = sum(p.numel() for n, p in m.named_parameters()
                     if 'classifier' not in n and 'fc' not in n)
    n_head = sum(p.numel() for n, p in m.named_parameters()
                 if 'classifier' in n or 'fc' in n)
    bytes_total = n_total * 4
    print(f'  {name:<20s}  total={n_total/1e6:6.2f}M '
          f'backbone={n_backbone/1e6:6.2f}M  '
          f'head={n_head/1e6:6.2f}M  '
          f'fp32={bytes_total/1e6:5.1f}MB')

print()
print('=' * 60)
print('Saved checkpoints on disk')
print('=' * 60)
for ckpt in [
    'checkpoints_v3_effnet/best_v3.pth',
    'checkpoints_v3_effnet/best_v3_v2.pth',
    'checkpoints_v3_effnet/best_v3_v3.pth',
    'checkpoints_v2_realfonts/best_v2.pth',
    'checkpoints_v2_realfonts/best_v2_dense.pth',
]:
    p = PROJECT_ROOT / ckpt
    if p.exists():
        size_mb = p.stat().st_size / 1e6
        # also load and report backbone
        try:
            ck = torch.load(p, map_location='cpu', weights_only=False)
            backbone = ck.get('backbone', '?')
            classes = len(ck.get('classes', []))
            acc = ck.get('val_acc', None)
            print(f'  {ckpt:<45s} {size_mb:5.1f}MB  '
                  f'backbone={backbone}  classes={classes}')
        except Exception as e:
            print(f'  {ckpt}: {size_mb:.1f}MB (could not read: {e})')
