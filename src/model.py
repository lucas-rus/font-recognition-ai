"""Backbone factory for the font classifier.

Supports the same backbones used by both the legacy `train_7fonts.py`
script and the new `src.train` entrypoint, so checkpoints are portable.
"""

from __future__ import annotations

import torch.nn as nn
from torchvision import models

SUPPORTED = ("resnet18", "resnet50", "efficientnet_b0")


def build_model(name: str, num_classes: int, pretrained: bool = True) -> nn.Module:
    """Return a backbone with the classifier head replaced for `num_classes`."""
    name = name.lower()
    if name not in SUPPORTED:
        raise ValueError(f"Unknown backbone {name!r}; expected one of {SUPPORTED}.")

    if name == "resnet18":
        weights = models.ResNet18_Weights.DEFAULT if pretrained else None
        model = models.resnet18(weights=weights)
        model.fc = nn.Linear(model.fc.in_features, num_classes)
    elif name == "resnet50":
        weights = models.ResNet50_Weights.DEFAULT if pretrained else None
        model = models.resnet50(weights=weights)
        model.fc = nn.Linear(model.fc.in_features, num_classes)
    else:  # efficientnet_b0
        weights = models.EfficientNet_B0_Weights.DEFAULT if pretrained else None
        model = models.efficientnet_b0(weights=weights)
        in_features = model.classifier[1].in_features
        model.classifier[1] = nn.Linear(in_features, num_classes)
    return model
