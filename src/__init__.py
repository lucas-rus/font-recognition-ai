"""Real-document font recognition pipeline (scaffold).

Modules:
    font_config      - canonical font list and filesystem paths
    download_fonts   - fetch .ttf files for the target fonts
    download_text    - fetch public-domain text corpora
    generate_dataset - render realistic book / legal / form pages
    dataset          - PyTorch Dataset and transforms
    model            - ResNet / EfficientNet factory
    train            - training loop with mixed precision + early stopping
    evaluate         - confusion matrix + per-class metrics
    inference        - predict on a single image
"""

__all__ = []
