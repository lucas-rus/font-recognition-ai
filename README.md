# Font Recognition AI

A 26-class classifier that predicts which font family was used in a document image.

I built this to identify fonts in screenshots, scanned book pages, and digital documents. It takes an entire page image (any size) and predicts the dominant font by extracting and voting on hundreds of overlapping text patches.

## Supported fonts (26 classes)

Serif: Times_New_Roman, Liberation_Serif, EB_Garamond, Crimson_Text, Cormorant_Garamond, Lora, Merriweather, PT_Serif, Playfair_Display, Georgia, Palatino

Sans: Arial, Liberation_Sans, Carlito, Open_Sans, Roboto, Lato, Source_Sans_3, PT_Sans, Verdana, Trebuchet_MS

Mono: Courier_New, Liberation_Mono, Source_Code_Pro, DejaVu_Sans_Mono

Display: Impact

## How it works

1. **Text block detection** — finds paragraphs and lines using image processing (Otsu threshold + connected components).
2. **Patch extraction** — samples 224×224 crops centred on each text block, plus a dense multi-scale sliding window (0.5×, 0.75×, 1.0×, 1.5×).
3. **Classification** — runs an EfficientNet-B0 backbone on every patch.
4. **Aggregation** — weighted mean of softmax probabilities, weighted by ink density so whitespace patches contribute less.

## Model

- **Architecture:** EfficientNet-B0 (pretrained on ImageNet, head replaced for 26 classes)
- **Parameters:** 4.04 M total (3.37 M backbone + 0.67 M classifier head)
- **Checkpoint size:** ~16 MB (FP32)
- **Training data:** 312 000 synthetic document renders of public-domain text (Project Gutenberg + legal documents) at random sizes, aspect ratios, and font sizes (18–60 px)
- **Validation accuracy:** 93.82 % top-1, 96.53 % top-3 on a held-out test set

## Installation

```bash
python -m venv venv
source venv/bin/activate  # Windows: venv\Scripts\activate
pip install -r requirements.txt
```

## Usage

### 1. Quick demo (Gradio UI)

```bash
python app_final.py
```

Launches a web UI. Upload a document image and see the top-5 predicted fonts.

### 2. Comprehensive test UI

```bash
python test_ui.py
```

Provides five tabs:
- **Single Image Test** — upload and predict
- **Generate & Test** — render text in any of the 26 fonts and see if the model gets it right
- **Batch Test** — upload multiple images at once
- **Settings Comparison** — compare sliding-window / text-block / multi-scale combinations
- **Visualize Patches** — see which 224×224 crops the model actually looks at

### 3. Programmatic inference

```python
from src.inference_v2 import DocumentFontPredictor

predictor = DocumentFontPredictor("checkpoints_v3_effnet/best_v3_v3.pth")
result = predictor.predict_document("page.png", top_k=5)
for font, prob in result:
    print(f"{font:<25s} {prob*100:6.2f}%")
```

## Training your own model

The repository contains only the inference code. To train from scratch you need:

1. **Font files** — place `.ttf` files in `fonts/` (open-source fonts auto-downloaded, Windows fonts must be copied from `C:\Windows\Fonts`).
2. **Training data** — generate synthetic renders:
   ```bash
   python generate_diverse_docs.py --output dataset_aug_all --count 12000
   ```
3. **Train**:
   ```bash
   python train_efficientnet.py --data dataset_aug_all --epochs 10 --amp --patience 3
   ```

Training on the full 312k-image dataset takes ~25 min per epoch on CPU (or ~5 min on an RTX 3070 with CUDA).

## Parameter counts by backbone

| Backbone        | Total     | Backbone  | Head    | FP32 size |
|-----------------|-----------|-----------|---------|-----------|
| ResNet-18       | 11.19 M   | 11.18 M   | 0.01 M  | 44.8 MB   |
| ResNet-50       | 23.56 M   | 23.51 M   | 0.05 M  | 94.2 MB   |
| **EfficientNet-B0 (prod)** | **4.04 M** | **3.37 M** | **0.67 M** | **16.2 MB** |

## License

The inference code and open-source fonts are freely usable. Windows system fonts (Arial, Times New Roman, etc.) are proprietary and must be supplied by the user.
