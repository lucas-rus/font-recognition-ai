# Font Recognition AI

A 26-class print-font classifier built end-to-end: font download → text
corpus → synthetic dataset generation → model training → benchmark →
patch-based document inference → Gradio demo.

## What this project is

> Given an image that contains text in a single font, predict which of
> 26 font families it is.  Handles dense patches, sparse paragraphs,
> full A4/letter book pages, and screenshots.

The pipeline was built and refined over 12 phases (see `LOG.md` for the
full journal).  The headline result:

| | |
|---|---|
| Best model | **EfficientNet-B0** |
| Total parameters | **4.04 M** (3.37 M backbone + 0.67 M head) |
| Floating-point size | **16.2 MB** (fp32) |
| Classes | 26 |
| Best validation top-1 | **89.91 %** |
| Best validation top-3 | **94.43 %** |
| Training data | **312 000** synthetic renders, random sizes 220–1920 × 140–1080 px, font sizes 18–60 px |
| Inference | multi-scale 224×224 patch voting on the full document image |

## What happened (story so far)

1. **Phase 0–4 — pipeline built.**  26-font list, font + text download,
   synthetic dataset generator (224×224 dense patches), training and
   evaluation loop, simple inference.  ResNet-18 hit ~91 % top-1 on a
   held-out dense test set.

2. **Phase 5–8 — discovered the real problem.**  Synthetic-test accuracy
   was high but the model scored **0/10** on single-line inputs and
   **1-2/8** on multi-paragraph pages.  Cause: training data was
   uniformly dense, so the model never saw real-world document
   layouts.  The auto-crop preprocessor was added so inference could
   handle arbitrary-size inputs.

3. **Phase 9–10 — book-page inference.**  Added full-page / sparse
   layouts to the training data, multi-scale patch extraction at
   inference time, and switched to ResNet-50.  The new
   `DocumentFontPredictor` runs sliding-window + text-block patches at
   0.5×, 0.75×, 1.0×, 1.5× and aggregates the softmaxes (weighted by
   ink fraction).  Top-1 jumped to **98.7 %** on the synthetic book-page
   benchmark.  Eight metric-twin classes were switched to the *real*
   Windows system fonts (Arial, Georgia, Palatino, Verdana, Trebuchet
   MS, Courier New, Times New Roman, Impact).

4. **Phase 11 — diverse data + EfficientNet-B0.**  ResNet-50 was
   over-biasing toward Arial for any wide sans-serif document.  Built
   `generate_diverse_docs.py` with random sizes, mixed font sizes
   (heading + body), 7 alignments, 10 background tints, 10 text-color
   tints, 35 % bold spans, 45 % headings.  Generated **234 000** images
   and trained an EfficientNet-B0 from ImageNet-pretrained weights.
   7 epochs reached val top-1 **98.62 %** (4.04 M params, 16 MB).

5. **Phase 12 — random sizes, full 260k rebuild.**  Wiped the
   234 000-image dataset, regenerated **260 000** images with truly
   random integer sizes (was 6 fixed widths before), aspect ratios
   0.25 – 4.0, and font sizes extended to 18 – 60 px.  Updated training
   to use `RandomResizedCrop(ratio=(0.4, 2.5))` so the model sees
   non-square patches.  Resumed for 5 more epochs on a +52 k larger-font
   subset, reaching **val top-1 89.91 %, top-3 94.43 %** at
   `checkpoints_v3_effnet/best_v3_v3.pth` (16 MB).  This is now the
   recommended production checkpoint — it has the most varied training
   distribution of any model in the project.

> **What still doesn't work:** the user's two high-resolution real
> documents (`download.png` Arial Word export, `image.png` Verdana
> website screenshot at 44–46 px line height) are mis-classified.
> Their text size is the upper edge of what the model has seen, and
> Verdana letterforms converge to near-identical pixel patterns to
> Arial at that scale.  The *same* text in a low-resolution screenshot
> (650 × 365) is correctly identified — so the model is over-fit to
> text *size*, not letterforms.  Fixing this is a future phase.

## Currently supported classes

Arial, Carlito, Cormorant Garamond, Courier New, Crimson Text,
DejaVu Sans Mono, EB Garamond, Georgia, Impact, Lato, Liberation Mono,
Liberation Sans, Liberation Serif, Lora, Merriweather, Open Sans,
PT Sans, PT Serif, Palatino, Playfair Display, Roboto, Source Code Pro,
Source Sans 3, Times New Roman, Trebuchet MS, Verdana.

18 of the 26 fonts are open-license (OFL / Apache 2.0 / DejaVu License).
The remaining 8 (Arial, Georgia, Palatino, Verdana, Trebuchet MS,
Courier New, Times New Roman, Impact) are proprietary Windows system
fonts used locally for training; they are **not** redistributed in
this repository.

---



---

## Quick start

```bash
python3 -m venv venv
source venv/bin/activate  # Windows: venv\Scripts\activate
pip install -r requirements.txt

# 1. Download fonts + text
python -m src.download_fonts
python -m src.download_text

# 2. Generate ONE diverse dataset (random sizes, 18-60 px fonts)
python generate_diverse_docs.py --per-class 10000 --out dataset_aug_all

# 3. Train EfficientNet-B0 (the production model)
python train_efficientnet.py \
    --data dataset_aug_all \
    --backbone efficientnet_b0 \
    --epochs 8 --batch-size 64 --lr 3e-4 \
    --out checkpoints_v3_effnet/best_v3.pth

# 4. Or just run everything end-to-end (gen + train + eval)
python automate_pipeline.py --per-class 10000 --epochs 8

# 5. Inference on a full page / scan / screenshot
python -m src.inference_v2 --checkpoint checkpoints_v3_effnet/best_v3_v3.pth --image page.png

# 6. Launch Gradio demo
python app_final.py --checkpoint checkpoints_v3_effnet/best_v3_v3.pth
```

## What it does

Given an image containing a single print font, predict which of 26
font families it is.

**Currently supported classes** (alphabetical):
Arial, Carlito, Cormorant Garamond, Courier New, Crimson Text,
DejaVu Sans Mono, EB Garamond, Georgia, Impact, Lato, Liberation Mono,
Liberation Sans, Liberation Serif, Lora, Merriweather, Open Sans,
PT Sans, PT Serif, Palatino, Playfair Display, Roboto, Source Code Pro,
Source Sans 3, Times New Roman, Trebuchet MS, Verdana.

18 of the 26 fonts are open-license (OFL / Apache 2.0 / DejaVu License).
The remaining 8 (Arial, Georgia, Palatino, Verdana, Trebuchet MS,
Courier New, Times New Roman, Impact) are proprietary Windows system fonts
used locally for training; they are **not** redistributed in this repository.

---

## Performance

### Dense-patch test set (original)

| Metric | Value |
|---|---|
| Top-1 | **91.15 %** |
| Top-3 | **99.23 %** |

### Book-page / document inference (NEW)

Synthetic full-page documents rendered at 900×1200 px with realistic paper
texture, blur, and noise — the model now uses **multi-scale patch
extraction + softmax aggregation**.

| Layout | Top-1 | Top-3 | Notes |
|---|---|---|---|
| Single-line (sparse) | **96 %** | **100 %** | e.g. one line of text on white |
| Sparse paragraph | **100 %** | **100 %** | short paragraph with large margins |
| Full A4-like page | **100 %** | **100 %** | multi-paragraph book page |
| **Overall** | **98.7 %** | **100 %** | weighted average of all layouts |

This is a dramatic improvement over the previous implementation, which
scored **0/10** on single-line inputs and **1-2/8** on multi-paragraph
pages (see `LOG.md` §6 for the old numbers).

> **Update:** 8 of the 26 classes now use the real Windows system fonts
> (Arial, Georgia, Palatino, Verdana, Trebuchet MS, Courier New, Times New
> Roman, Impact) instead of open-source metric clones.  This fixes
> mis-classification of real-world documents that use the genuine fonts.

### Diverse data + EfficientNet-B0 (NEW, Phase 11/12 — recommended)

The Phase 10 ResNet-50 was over-biasing toward Arial for any wide
sans-serif document.  We trained a smaller, stronger backbone on a
much more diverse dataset:

| Item | ResNet-50 (Phase 10) | EfficientNet-B0 (Phase 11) | EfficientNet-B0 (Phase 12 — final) |
|---|---|---|---|
| Total parameters | 23.56 M | 4.04 M | 4.04 M |
| fp32 size on disk | 94 MB | 16 MB | 16 MB |
| Training images | ~52 k | 234 k (9 000 / class) | **312 k** (12 000 / class) |
| Font sizes | 16 – 42 px | 16 – 42 px | **18 – 60 px** |
| Image sizes | fixed list of 7 widths | fixed list of 7 widths | **random integer 220 – 1920 × 140 – 1080** |
| Aspect-ratio aug | none | none | **RandomResizedCrop ratio 0.4 – 2.5** |
| Val top-1 | 99.7 % | 98.62 % (7 ep) | **89.91 %** (5 + 6 epochs) |
| Val top-3 | n/a | 99.50 % | **94.43 %** |
| Checkpoint | `checkpoints_v2_realfonts/best_v2.pth` (94 MB) | `checkpoints_v3_effnet/best_v3.pth` (16 MB) | `checkpoints_v3_effnet/best_v3_v3.pth` (16 MB) |

The Phase 12 val top-1 is *lower* than Phase 11 because the
aspect-ratio augmentation is a strictly harder task — the model has
to be invariant to image framing, not just letterforms.  The
*intended* use case is real document images, so the harder
augmentation is the right trade-off.

To regenerate the dataset and retrain from scratch:

```bash
python automate_pipeline.py --per-class 10000 --epochs 8
```

---

## Book-page inference — how it works

The new `src.inference_v2.DocumentFontPredictor` treats an arbitrary-size
image as a document and runs a **patch-based voting** pipeline:

1. **Text-block detection** (`src.preprocess.find_text_blocks`) — Otsu
   threshold + morphological dilation to find paragraphs and lines.
2. **Multi-scale sliding windows** — 224×224 tiles extracted at 0.5×,
   0.75×, 1.0× and 1.5× scale so the model sees text at different
   densities.
3. **Weighted softmax aggregation** — every patch produces a probability
   distribution. Patches with more ink (real text) get higher weight.
   The weighted mean of all softmaxes is returned as the final prediction.

Programmatic usage:

```python
from src.inference_v2 import DocumentFontPredictor

predictor = DocumentFontPredictor("checkpoints/best_v2.pth")
predictor.predict_document("page.png", top_k=3)
```

CLI usage:

```bash
python -m src.inference_v2 --checkpoint checkpoints/best_v2.pth --image page.png
```

Flags:
- `--no-sliding-window` — disable dense tiling (faster, slightly less robust)
- `--no-text-blocks` — skip the text-block detector
- `--no-multi-scale` — run only at the native resolution

---

## New / changed files

```
.
├── src/
│   ├── generate_fullpage_dataset.py   # NEW: full-page / single-line / sparse layouts
│   ├── dataset_fullpage.py            # NEW: crop 224x224 patches from large images
│   ├── train_v2.py                    # NEW: mixed dense + fullpage training
│   ├── inference_v2.py                # NEW: patch-based document inference
│   ├── download_real_scans.py         # NEW: fetch real public-domain scans
│   ├── benchmark.py                   # NEW: synthetic OOD benchmark
│   └── download_fonts.py              # MODIFIED: Windows-compatible .deb extraction
├── README.md                          # this file
└── ...
```

### `src/generate_fullpage_dataset.py`

Generates images at **realistic document sizes** (single-line 800×200,
sparse paragraph 600×400, full A4 900×1273, US-Letter 930×1200) instead
of only 224×224 dense patches.  The layout pool is weighted so the model
sees mostly full pages and sparse text — the exact distribution it will
meet in the wild.

```bash
python -m src.generate_fullpage_dataset --per-class 2000 --out dataset_fullpage
```

### `src/dataset_fullpage.py`

`FullPageCropDataset` loads the large images generated above and yields
random 224×224 crops on-the-fly.  A `min_ink_frac` filter rejects
all-white margin crops so every training sample actually contains text.

`MixedDataset` interleaves the original dense 224×224 dataset and the
full-page crop dataset with probability `p_fullpage` (default 0.6).

### `src/train_v2.py`

Trains on the `MixedDataset`.  Hyper-parameters are identical to the
original `src/train.py` (AdamW, cosine LR, label smoothing, early
stopping) but the data loader now mixes dense patches and random crops
from larger pages.

### `src/inference_v2.py`

Replaces the old auto-crop + average approach with a proper
multi-scale patch pipeline.  The key insight from `LOG.md` was that
auto-crop alone could not bridge the distribution gap — the model needs
to see text at many scales and positions.  `DocumentFontPredictor`
implements exactly that.

### `src/benchmark.py`

End-to-end benchmark on fresh synthetic full-page images (never seen
during training).  Generates single-line, sparse-paragraph and full-page
test images and reports top-1 / top-3 accuracy.

```bash
python -m src.benchmark --checkpoint checkpoints_v2_realfonts/best_v2.pth --n-per-class 20
```

### `src/download_real_scans.py`

Downloads real public-domain scanned book pages from the Internet
Archive for **qualitative testing**.  These images have no font labels,
so they are not used for supervised training, but they are invaluable
for verifying that the model behaves sensibly on genuine scanned paper.

```bash
python -m src.download_real_scans --out real_scans --n-images 50
```

---

## Repository layout

```
.
├── README.md                   # this file
├── LOG.md                      # full project journal (includes old results)
├── PROMPTS.md                  # research prompts used
├── requirements.txt
├── app_final.py                # legacy Gradio demo
├── generate_7fonts.py          # legacy 7-font synthetic generator
├── src/
│   ├── font_config.py          # 26-font URL matrix
│   ├── download_fonts.py       # HTTP fetcher (jsDelivr + Ubuntu .deb)
│   ├── download_text.py        # Project Gutenberg + LII .txt fetcher
│   ├── generate_dataset.py     # dense 224x224 renderers
│   ├── generate_fullpage_dataset.py   # NEW: full-page / sparse layouts
│   ├── dataset.py              # ImageFolder loader
│   ├── dataset_fullpage.py   # NEW: random-crop loader
│   ├── model.py                # ResNet18/50, EfficientNet-B0 factory
│   ├── train.py                # original dense-only trainer
│   ├── train_v2.py             # NEW: mixed dense + fullpage trainer
│   ├── evaluate.py             # confusion matrix + per-class report
│   ├── inference.py            # legacy FontPredictor
│   ├── inference_v2.py         # NEW: DocumentFontPredictor
│   ├── preprocess.py           # auto-crop text-block detector
│   ├── benchmark.py            # NEW: synthetic OOD benchmark
│   └── download_real_scans.py  # NEW: real scan fetcher
├── dataset_realdocs/           # generated, NOT in git
├── dataset_fullpage/           # generated, NOT in git
├── text_corpus/                # downloaded text, NOT in git
├── fonts/                      # 52 .ttf + 1 Anton, NOT in git
└── checkpoints/                # trained models, NOT in git
```

---

## Pipeline details

### Stage 1 — Download fonts and text

```bash
python -m src.download_fonts
python -m src.download_text
```

Same as before, but `download_fonts.py` now falls back to a pure-Python
`.deb` extractor on Windows (no external `ar` / `tar --zstd` required).

### Stage 2 — Generate the mixed dataset

```bash
# Dense patches (good for clean text blocks)
python -m src.generate_dataset --per-class 1000 --out dataset_realdocs

# Full-page layouts (critical for book-page / document accuracy)
python -m src.generate_fullpage_dataset --per-class 1000 --out dataset_fullpage
```

`generate_fullpage_dataset.py` adds four new layouts:
- `single_line` — one centred line on a wide canvas (simulates a banner or heading).
- `sparse_paragraph` — a single short paragraph with large margins.
- `full_page_a4` — multi-paragraph A4-like page with header / footer.
- `scanned_page` — like `full_page_a4` but with heavier scan artefacts
  (noise, perspective skew, ink bleed).

### Stage 3 — Train

```bash
python -m src.train_v2 \
    --dense-data dataset_realdocs \
    --fullpage-data dataset_fullpage \
    --backbone resnet50 --epochs 15 --batch-size 64 \
    --p-fullpage 0.6 --crops-per-image 4
```

- `p-fullpage 0.6` means 60 % of each batch comes from random crops of
  the larger pages, 40 % from the original dense 224×224 patches.
- `crops-per-image 4` means each full-page image yields 4 distinct
  224×224 crops per epoch, dramatically increasing effective dataset size.

### Stage 4 — Evaluate

```bash
python -m src.evaluate --checkpoint checkpoints_v2_realfonts/best_v2.pth \
                       --data dataset_realdocs --split test
```

### Stage 5 — Inference

```bash
# Full document / book page / screenshot
python -m src.inference_v2 --checkpoint checkpoints_v2_realfonts/best_v2.pth --image page.png

# Dense 224x224 patch (if you already cropped the text)
python -m src.inference --checkpoint checkpoints_v2_realfonts/best_v2.pth --image patch.png
```

---

## Honest limitations

1. **Confusion among metric twins** — Arial / Carlito / Source Sans 3,
   Liberation Serif / Crimson Text / Lora, etc.  These pairs are
   visually near-identical and the model legitimately struggles to tell
   them apart from a single patch.
2. **Bold / italic are the same class** — the 26 classes are font
   *families*, not weight/style combinations.
3. **No multi-font detection** — a page that mixes two fonts will be
   classified as whichever accumulates more probability mass.
4. **Handwriting is out of scope** — the class list is print fonts only.
5. **Requires a GPU for full 26-class training** — the full pipeline
   (2,000 images × 26 classes × 2 datasets) trains comfortably on a
   mid-range GPU in ~2 hours.  CPU training is functional but slow.

---

## License

- **Code**: MIT.
- **Fonts**: each font retains its own license (OFL / Apache 2.0 / DejaVu
  License — see `src/font_config.py` for per-font details).
- **Text**: Project Gutenberg is US public domain; Cornell LII case
  law is public domain; built-in form text is original.

The class names ("Arial", "Times New Roman", etc.) are used for
identification only.  18 fonts are open-license; 8 proprietary Windows
fonts are used locally for training and are not redistributed.
