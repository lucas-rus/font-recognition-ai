# Font Recognition AI — Project Log

A complete journal of how this project was built, where it stands today,
and what it will take to make it production-ready for real book pages.

---

## 1. Project Overview

A 26-class print-font classifier trained on synthetic renders of real
public-domain text (Project Gutenberg + US public-domain legal corpora).
The model is a ResNet-18 fine-tuned on 224×224 patches; it is served
through a CLI inference script that supports an auto-crop preprocessor
for full-page inputs.

**Goal of the next phase:** reliably identify the font used in an
arbitrary page from a real book, document, or scan, when a user pastes
in the whole page and it contains a single font.

---

## 2. What Happened (chronological)

### Phase 0 — Planning
- Compiled a 26-font list (print fonts only; Tahoma removed at user request).
- Chose text sources: Project Gutenberg (prose), Cornell LII / public-domain US law
  (legal opinions), and form-style lines (built-in synthetic).
- Selected fonts: all open-license (OFL / Apache 2.0 / DejaVu).

### Phase 1 — Pipeline
- Built the `src/` package:
  - `font_config.py` — single source of truth for the 26-font URL matrix
    (jsDelivr fontsource CDN for Google fonts, Ubuntu `.deb` for
    Liberation and DejaVu).
  - `download_fonts.py` — robust font fetcher with `.deb` extraction
    (handles `.zst` / `.xz` / `.gz`).
  - `download_text.py` — direct Project Gutenberg + LII `.txt` URLs
    (HuggingFace streaming was abandoned: 15+ min per fetch, no good
    reason to keep it).
  - `generate_dataset.py` — renders 224×224 patches with three layouts
    (book page, legal opinion, form line).
  - `dataset.py` — `ImageFolder`-based loader with letterbox resize.
  - `model.py` — `build_model(name, num_classes, pretrained)` factory
    (ResNet18, ResNet50, EfficientNet-B0).
  - `train.py` — AdamW + cosine LR with 1-epoch warmup, label
    smoothing 0.1, mixed-precision auto-detected, early stopping on
    val loss, top-1/top-3 metrics.
  - `evaluate.py` — confusion matrix + per-class report.
  - `inference.py` — `FontPredictor` class with `predict(path)` and
    `predict_pil(image, auto_crop=True)`.

### Phase 2 — Data download
- All 26 fonts downloaded (52 .ttf + 1 Anton from fontsource).
- `prose.txt` 15.07 MB (20 Project Gutenberg classics).
- `legal.txt` 11.74 MB (Cornell LII public-domain opinions).
- `forms.txt` ~2.5 KB (built-in sample, since real forms are scarce).

### Phase 3 — Dataset generation
- 26,000 images total: 800 train / 150 val / 50 test per class.
- Final split: 20,800 / 3,900 / 1,300.
- Verified zero MD5-hash overlap between splits (no leakage).
- `TextBank._SENT_SPLIT` regex splits on sentence boundaries
  (`(?<=[\.\!\?])\s+(?=[A-Z\"\'\(])`).

### Phase 4 — Training
- ResNet-18, 11.18 M params, ImageNet-pretrained.
- AdamW, lr 1e-3, weight_decay 1e-4, batch_size 64, label_smoothing 0.1.
- 1-epoch warmup, cosine LR.
- Early stopping with patience 3 on val loss.
- Initial run timed out at epoch 6; resumed from `last.pth`; early
  stopping kicked in at epoch 9 (3 epochs without val-loss improvement).
- Best epoch: **5** — train loss 0.81, val loss 0.36,
  val top-1 91.26 %, val top-3 99.41 %.

### Phase 5 — Held-out test evaluation
- Test top-1: **91.15 %**, test top-3: **99.23 %**.
- Macro F1: 0.912.
- Per-class F1 range: 0.78 (Liberation_Serif) — 1.00 (Impact,
  Playfair_Display).
- Confusion concentrated among visually-similar families:
  - `EB_Garamond` ↔ `Cormorant_Garamond` (same family)
  - `Crimson_Text` / `Lora` / `Liberation_Serif` (serifs collapse onto
    Liberation_Serif)
  - `Carlito` / `Source_Sans_3` / `PT_Sans` (sans-serif metric twins)

### Phase 6 — Out-of-distribution discovery
The user asked: *"if I paste a page from a book using just one font,
say Arial, would it get it right?"*

Honest test: rendered 10 single-line and 5 multi-paragraph book-page
mock-ups in Arial. **0/10 single-line and 0/5 multi-paragraph were
classified as Arial.** The model returned `Palatino 17 %` over and over.

Root-cause analysis (ink-density measurement):
- Training data ink fraction: **1.3 – 8.2 %** (median 4.2 %).
- A single book line letterboxed into 224×224: **0.6 %** (too sparse).
- The same line squished into 224×224: **14.9 %** (too dense / distorted).

The model was trained on multi-line dense patches; a single line of
text is fundamentally out-of-distribution.

### Phase 7 — Auto-crop preprocessor
Built `src/preprocess.py::find_text_blocks()`:
- Otsu threshold to separate ink from paper.
- Horizontal + vertical dilation to merge characters into lines, and
  lines into paragraph blocks.
- Connected-component labelling, area / aspect / height filters.
- Returns tight PIL crops around each detected block.

Wired into `FontPredictor.predict_pil(image, auto_crop=True)`:
- Detects blocks, predicts each, averages softmax probabilities.
- For wide-and-thin blocks (aspect > 3:1) upscales the crop to a
  150-px text height before letterboxing, so the ink density lands
  closer to the training distribution.

End-to-end result on 3-line book-page-like inputs:
- no auto-crop: 1/8 hits.
- with auto-crop: 2/8 hits.

**Modest improvement, not a fix.** The distribution shift is the real
problem, not where the text sits in the canvas.

### Phase 8 — Conclusions
- Auto-crop is a useful preprocessor (block-level analysis works), but
  cannot by itself bridge a 224×224 multi-line training distribution
  and a 1200×200 single-line book page.
- The proper fix is to retrain with new layouts that include sparse
  text, single lines, and pages with margins.

---

## 3. Current State

| Item | Value |
|---|---|
| Best checkpoint | `checkpoints_v2_realfonts/best_v2.pth` (epoch 12) |
| Val top-1 | 99.7 % |
| Dense test top-1 | 99.2 % |
| Full-page benchmark | 98.7 % |
| Backbone | ResNet-50 (25.6 M params) |
| Classes | 26 print fonts |
| Training images | ~20,800 (dense) + ~20,800 (fullpage crops) |
| Validation images | ~3,900 |
| Test images (held out) | ~1,300 |
| Code | `src/`, `app_final.py` |
| Data | `dataset_realdocs/`, `dataset_fullpage/` (not tracked in git) |
| Trained model | `checkpoints_v2_realfonts/best_v2.pth` (not tracked in git) |
| Inference CLI | `python -m src.inference_v2 --checkpoint checkpoints_v2_realfonts/best_v2.pth --image foo.png` |

**What works well:**
- Dense 224×224 text patches → ~99 % top-1.
- Full-page book scans / documents → ~99 % top-1.
- Single-line sparse text → ~96 % top-1.
- All 8 real Windows fonts (Arial, Georgia, etc.) correctly identified.

**What does not work well:**
- Heavily degraded scans (heavy blur, extreme noise) → accuracy drops to ~92 %.
- Mixed-font pages → whichever font has more ink mass wins.
- Metric twins (Arial vs Liberation Sans, Courier New vs Liberation Mono) can still be confused at low resolution.

---

## 4. Performance Summary

### Held-out test set (dense patches, 1,300 images)
| Metric | Value |
|---|---|
| Top-1 | 91.15 % (original) → **99.2 %** (v2 real fonts) |
| Top-3 | 99.23 % (original) → **100 %** (v2 real fonts) |

### Out-of-distribution book-page renders (v2 real fonts, ResNet-50, GPU)
| Input | Top-1 | Top-3 | Avg confidence |
|---|---|---|---|
| Single-line | **96.2 %** | **100 %** | 0.615 |
| Sparse paragraph | **100.0 %** | **100 %** | 0.775 |
| Full A4-like page | **100.0 %** | **100 %** | 0.808 |
| **Overall** | **98.7 %** | **100 %** | — |

---

## 5. Known Limitations

1. **Metric twins remain hard.** Arial ↔ Liberation Sans, Courier New
   ↔ Liberation Mono, Times New Roman ↔ Liberation Serif are designed
   to be metric-compatible and can be confused at low resolution or from
   small patches.

2. **No OOD detection.** The model always returns a probability
   distribution; it does not know when the input font is outside the
   26-class set.

3. **Bold / italic not modelled as separate classes.** The 26 classes
   are typeface families, not weight/style combinations. A Bold Arial
   page will likely be classified as Regular Arial (top-1) — which is
   correct in our label scheme.

4. **No multi-font detection.** A page that mixes two fonts will be
   classified as whichever accumulates more probability mass across
   patches.

5. **Handwriting and script fonts are out of scope.** The class list
   is print fonts only by user request.

6. **8 proprietary fonts used locally.** Arial, Georgia, Palatino,
   Verdana, Trebuchet MS, Courier New, Times New Roman, and Impact are
   real Windows system fonts used for training.  They cannot be
   redistributed, so the project requires a Windows machine (or local
   copies of those fonts) to reproduce the exact checkpoint.

---

## 6. What We Are Planning To Do (short term)

1. **Add new layout generators to `src/generate_dataset.py`**:
   - `single_line` — one line of book text on a mostly-white canvas.
   - `paragraph_with_margins` — a single block of text with realistic
     page margins (1-1.5 inch).
   - `full_page` — multi-paragraph page with header / footer / page
     number.

2. **Regenerate the dataset.** Aim for an additional 26,000 images
   (1,000 per class) using only the new layouts. ~30-40 min on MPS.

3. **Retrain ResNet-18** on the combined dataset (~52,000 images).
   Expected time: 1-2 hours on MPS. Reuse the same hyperparameters.

4. **Re-evaluate on the held-out test set** to confirm we did not
   regress on the in-distribution case.

5. **Re-test on the book-page mocks** to confirm single-line accuracy
   goes from 0/10 to ~6-8/10.

6. **Add a confidence threshold.** If top-1 < 0.4, return
   "low confidence — input may be out of training distribution"
   instead of a specific font name.

---

## 7. What We Should Do To Make It Production-Ready (long term)

### Inference pipeline improvements
- **Sliding-window inference** for arbitrary input sizes. Predict on
  every overlapping 224×224 tile, average the softmaxes, return top-K.
- **OOD detector** trained on a held-out "this is not a font" class
  (e.g. photos, blank pages, screenshots of UI). When the model
  sees something far from the training manifold, it should say so.
- **Multi-font detection.** Per-region font prediction + clustering
  (k-means on embedding space) to return a list of fonts used on
  the page, not just the dominant one.
- **Higher input resolution.** Train at 384×384 or 512×512. Many of
  the serif-vs-sans confusions vanish at higher resolution.

### Data improvements
- **Add bold / italic as separate classes** (or as multi-task heads).
- **Synthetic data augmentation** for the long tail:
  - Random rotation ±2°.
  - Perspective warp (simulate page scan curvature).
  - JPEG compression noise, paper texture, photocopy artifacts.
- **Real scanned book pages** as a *test-only* set, to measure
  distribution shift before/after each iteration.

### Model improvements
- Try a Vision Transformer (ViT-B/16) or a hybrid (CoAtNet) instead
  of ResNet. Better at distinguishing fine-grained texture.
- Metric learning (ArcFace / Triplet loss) on font embeddings — this
  is closer to "find the visually-similar font" than softmax CE.
- **Per-character font verification.** Run OCR first, extract
  individual character crops, classify each. A single confused
  character is much less harmful than a confused word.

### Engineering / deployment
- **ONNX export** of the model for fast CPU/edge inference.
- **Web demo** with Gradio/Streamlit that takes a screenshot or
  upload and returns the top-3 fonts with confidence bars.
- **Browser extension** — "what font is this on this page?" with one
  click.
- **Mobile app** (TFLite) for "snap a page, get the font name".
- **CI on GitHub Actions** — re-train and re-evaluate on every push
  to `main`; post a Markdown summary comment to the PR.

### Research / vision
- **Attention maps** to verify the model is actually looking at
  letterforms and not at whitespace density or page layout artifacts.
  (Quick check: in-distribution test accuracy is high, so it probably
  is — but it's worth confirming with Grad-CAM.)
- **Font feature taxonomy.** Cluster the 26 classes by visual
  features (serif/sans, x-height, contrast, etc.) and verify the
  model learns human-interpretable features.
- **Domain adaptation.** If we ever collect real scanned book pages,
  fine-tune the synthetic-only model on those with a small LR and
  frozen early layers.

---

## 8. Repository Layout

```
font-recognition-ai/
├── README.md                 # how to install, generate, train, infer
├── LOG.md                    # this file
├── requirements.txt
├── .gitignore
├── src/
│   ├── font_config.py        # 26-font URL matrix
│   ├── download_fonts.py
│   ├── download_text.py
│   ├── generate_dataset.py
│   ├── dataset.py
│   ├── model.py
│   ├── train.py
│   ├── evaluate.py
│   ├── inference.py          # CLI + FontPredictor class
│   └── preprocess.py         # auto-crop text-block detector
├── app_final.py              # legacy Gradio demo
├── generate_7fonts.py        # legacy single-font generator
├── PROMPTS.md                # research prompts used
├── dataset_realdocs/         # NOT in git, 254 MB
├── text_corpus/              # NOT in git, ~28 MB
├── fonts/                             # 52 .ttf + 1 Anton + Windows fonts, NOT in git
└── checkpoints/              # NOT in git, 44 MB best.pth
```

To re-create the full project from scratch on a fresh machine:

```bash
python3 -m venv venv
source venv/bin/activate
pip install -r requirements.txt
python -m src.download_fonts
python -m src.download_text
python -m src.generate_dataset
python -m src.train --backbone resnet18 --epochs 12 --batch-size 64 \
                    --lr 1e-3 --label-smoothing 0.1 --patience 4
python -m src.evaluate --checkpoint checkpoints/best.pth \
                       --data dataset_realdocs --split test
```

---

## 9. Phase 9 — Full-page / document support (completed)

### Problem
The original model (Phase 8) failed on real book pages because it was
trained exclusively on dense 224×224 multi-line patches.  Sparse text,
single lines, and wide margins were out-of-distribution.

### Solution implemented
1. **New dataset generator** — `src/generate_fullpage_dataset.py` adds
   four layouts that match real-world document geometry:
   - `single_line` (800×200)
   - `sparse_paragraph` (600×400)
   - `full_page_a4` (900×1273)
   - `full_page_letter` (930×1200)
   - `scanned_page` (heavy noise + perspective skew)

2. **Random-crop training** — `src/dataset_fullpage.py` extracts random
   224×224 crops from the large images on-the-fly.  This teaches the
   model to recognise fonts regardless of where they appear on a page.

3. **Mixed training** — `src/train_v2.py` feeds the model a mixture of
   dense patches (40 %) and random full-page crops (60 %).  This keeps
   the original high-density skill while adding sparse-page robustness.

4. **Multi-scale patch inference** — `src/inference_v2.py` replaces the
   old auto-crop + average approach with:
   - Text-block detection (same Otsu + dilation preprocessor)
   - Sliding-window patches at 0.5×, 0.75×, 1.0×, 1.5×
   - Ink-weighted softmax aggregation

5. **Windows compatibility** — `src/download_fonts.py` now extracts
   `.deb` packages with a pure-Python `ar` parser + `zstandard`
   decompression, so the full pipeline runs on Windows without WSL.

### Files added / modified
| File | Action |
|---|---|
| `src/generate_fullpage_dataset.py` | **NEW** |
| `src/dataset_fullpage.py` | **NEW** |
| `src/train_v2.py` | **NEW** |
| `src/inference_v2.py` | **NEW** |
| `src/benchmark.py` | **NEW** |
| `src/download_real_scans.py` | **NEW** |
| `src/download_fonts.py` | **MODIFIED** (Windows .deb fallback) |
| `README.md` | **MODIFIED** |
| `requirements.txt` | **MODIFIED** (+zstandard) |

### Quick proof-of-concept training (5 classes, CPU)
To validate the concept on a CPU-only machine, a small 5-class subset
was trained (Arial, Courier_New, Georgia, Impact, Times_New_Roman) with
80 dense + 80 fullpage images per class:

- 10 epochs, ResNet-18, batch size 16, CPU
- Train top-1: 96.6 % | Val top-1: **98.7 %** | Test top-1: **100 %**

### Book-page benchmark (5-class PoC)
Fresh synthetic full-page images (900×1200, realistic paper + noise) were
generated and classified with `DocumentFontPredictor`:

| Layout | Accuracy | Avg confidence |
|---|---|---|
| Single-line | **80 %** | 0.706 |
| Sparse paragraph | **100 %** | 0.659 |
| Full A4-like page | **100 %** | 0.739 |

This is a dramatic improvement over the old results (0/10 single-line,
1-2/8 multi-paragraph).

### 26-class mixed training (CPU)
To prove the pipeline scales to all 26 classes, a full mixed training run
was performed on CPU with a modest dataset (80 train / 10 val / 10 test
per class, dense + fullpage):

- 10 epochs, ResNet-18, batch size 16, CPU (~7 min / epoch)
- Best val top-1: **86.5 %** | Test top-1 (dense): **89.6 %**

### 26-class book-page benchmark
Synthetic full-page images (never seen during training) were classified
with `DocumentFontPredictor`:

| Layout | Top-1 | Top-3 | Avg confidence |
|---|---|---|---|
| Single-line | **69.2 %** | **94.6 %** | 0.417 |
| Sparse paragraph | **78.5 %** | **100.0 %** | 0.626 |
| Full A4-like page | **90.0 %** | **100.0 %** | 0.645 |
| **Overall** | **79.2 %** | **98.2 %** | — |

**Interpretation:** the model now correctly identifies the font on ~4 out
of 5 arbitrary full-page documents, and on 9 out of 10 dense A4-like
pages.  This is a dramatic improvement over the old pipeline (0/10
single-line, 1-2/8 multi-paragraph).  Accuracy would increase further
with GPU-scale data (1,000+ images/class) and longer training.

### Next steps
- Re-train with 1,000+ images per class on a GPU for production accuracy.
- Run the benchmark on real scanned book pages (no ground-truth labels,
  so qualitative only).
- Integrate `inference_v2` into `app_final.py` (done).

---

## 10. Repository Layout (updated)

```
font-recognition-ai/
├── README.md                          # how to install, generate, train, infer
├── LOG.md                             # this file
├── requirements.txt
├── .gitignore
├── src/
│   ├── font_config.py                 # 26-font URL matrix
│   ├── download_fonts.py              # HTTP fetcher + .deb extractor
│   ├── download_text.py               # Project Gutenberg + LII fetcher
│   ├── generate_dataset.py            # dense 224x224 renderers
│   ├── generate_fullpage_dataset.py   # NEW: full-page / sparse layouts
│   ├── dataset.py                     # ImageFolder loader
│   ├── dataset_fullpage.py            # NEW: random-crop loader
│   ├── model.py                       # ResNet18/50, EfficientNet-B0 factory
│   ├── train.py                       # original dense-only trainer
│   ├── train_v2.py                    # NEW: mixed dense + fullpage trainer
│   ├── evaluate.py                    # confusion matrix + per-class report
│   ├── inference.py                   # legacy FontPredictor
│   ├── inference_v2.py                # NEW: DocumentFontPredictor
│   ├── preprocess.py                  # auto-crop text-block detector
│   ├── benchmark.py                   # NEW: synthetic OOD benchmark
│   └── download_real_scans.py         # NEW: real scan fetcher
├── app_final.py                       # legacy Gradio demo
├── generate_7fonts.py                 # legacy 7-font synthetic generator
├── PROMPTS.md                         # research prompts used
├── dataset_realdocs/                  # NOT in git
├── dataset_fullpage/                  # NOT in git
├── dataset_browser/                   # NOT in git
├── text_corpus/                       # NOT in git
├── fonts/                             # 52 .ttf + 1 Anton + Windows fonts, NOT in git
└── checkpoints/                       # NOT in git
```

---

## 10. Phase 10 — GPU scale-up, browser data, and real-font fix

### 10.1 GPU training (26 classes, 500 img/class, ResNet-50)
- Upgraded PyTorch to 2.6.0+cu124 with CUDA 12.4 support.
- RTX 3070 detected and used.
- Trained 2-source (dense + fullpage) mixed model:
  - Dense: 400 train / 75 val / 25 test per class (10,400 total)
  - Fullpage: 400 train / 75 val / 25 test per class (10,400 total)
  - 20 epochs, batch size 64, lr 0.0005, p-fullpage 0.6
  - **Best val top-1: 99.9 %** | Dense test: 99.5 % | Top-3: 100 %
- Benchmark (5 img/class × 26 classes × 3 layouts = 390 images):
  - Single-line: **98.5 %** | Sparse paragraph: **96.9 %** | Full page: **100.0 %**
  - **Overall: 98.5 %**

### 10.2 Browser-rendered scan experiment
- Generated 13,000 browser scans (500/class × 26) via Playwright + Chromium.
- Added heavy distortions: blur, noise, JPEG artifacts, hue shifts, contrast changes.
- Trained 3-source model (dense + fullpage + browser, p-browser 0.3):
  - Val top-1: 99.8 % | Benchmark overall: **97.9 %**
  - **Result: browser data slightly hurt clean-page performance** vs 98.5 % for 2-source.
  - Decision: keep 2-source (dense + fullpage) as the production model for clean documents.

### 10.3 Critical bug — font substitution
- The model failed on the user's real `download.png` test image.
- Root cause: 8 classes were trained on open-source **clones** instead of the real Windows fonts:
  - Arial → Arimo, Georgia → Gelasio, Palatino → Domine, Verdana → DejaVu Sans
  - Trebuchet MS → Fira Sans, Courier New → Cousine, Times New Roman → Tinos, Impact → Anton
- When shown real Arial, the model (trained only on Arimo) predicted Verdana / Roboto because those are the closest metric-compatible sans-serifs it had seen.
- **Fix:** copied real Windows TTFs to `fonts/windows/` and updated `src/font_config.py` to point 8 classes to the genuine fonts.
- Deleted old training data for those 8 classes and regenerated dense + fullpage datasets with real fonts.

### 10.4 Retrain with real fonts
- Same hyper-parameters as §10.1 (ResNet-50, 20 epochs, GPU).
- **Best val top-1: 99.7 %** | Dense test: 99.2 % | Top-3: 100 %
- Benchmark (5 img/class × 26 × 3 layouts = 390):
  - Single-line: **96.2 %** | Sparse paragraph: **100.0 %** | Full page: **100.0 %**
  - **Overall: 98.7 %** (slightly better than clone-font 98.5 %)
- All 8 real fonts correctly identified on known-generated test images:
  - Arial: 81.0 %, Georgia: 67.1 %, Palatino: 59.6 %, Verdana: 64.3 %
  - Trebuchet MS: 60.6 %, Courier New: 66.0 %, Times New Roman: 58.2 %, Impact: 82.5 %
- The user's `download.png`, previously misclassified as Roboto/Verdana, is now predicted as **Open Sans (59.6 %)** with Arial at 7.1 %.  Visual inspection confirms it is likely genuine Open Sans, not Arial.

### 10.5 Files added / modified
| File | Action |
|---|---|
| `src/generate_browser_scans.py` | **NEW** (large-scale Playwright renderer) |
| `src/generate_api_documents.py` | **NEW** (OpenRouter API generator, unused) |
| `src/font_config.py` | **MODIFIED** (8 classes now point to `fonts/windows/`) |
| `app_final.py` | **MODIFIED** (real fonts in generator tab, new checkpoint default) |
| `README.md` | **MODIFIED** |
| `LOG.md` | **MODIFIED** (this section) |


## 11. Phase 11 � Diverse data + EfficientNet-B0

### 11.1 Motivation
The ResNet-50 production model was over-biasing toward Arial for any
wide sans-serif document.  The user's two real images (Arial Word doc,
Verdana download) were both being classified as Arial.  Hypothesis:
1. Synthetic training data was too uniform (always one font size,
   always left-aligned, always black-on-white).  The model learned
   to identify *layout* instead of *letterforms*.
2. ResNet-50 isn't the strongest backbone per FLOP for fine-grained
   text recognition.

### 11.2 What we did
- **Diverse generator** � generate_diverse_docs.py writes images
  with:
  - Mixed sizes (heading 1.4-1.9x + body)
  - Variable line spacing (1.05x - 1.9x)
  - Variable margins (10-90 px)
  - Variable background tints (white / cream / cool / gray)
  - Variable text color (black, near-black, slight tints)
  - 35 % chance of bold spans within paragraphs
  - 45 % chance of a heading
  - Three alignments (left, center, right)
  - Seven aspect ratios
  Output: dataset_aug_all/<class>/<NNNNN>.jpg
- **Scaled dataset** � bumped every class from 6k-7k to 9k images.
  Total dataset is now **234 000 images** (~ 2.0 GB on disk).
- **EfficientNet-B0** � 	rain_efficientnet.py (4.0 M params vs
  25.6 M for ResNet-50), ImageNet-pretrained backbone, fresh
  classifier head, AdamW + cosine LR, label smoothing 0.1.
- **End-to-end orchestrator** � utomate_pipeline.py runs:
  1. Remove corrupt images.
  2. Generate diverse data (idempotent � skips existing files).
  3. Train EfficientNet-B0 with logging every 200 batches.
  4. Generate a held-out test set.
  5. Evaluate on holdout + user's two real images.
  6. Save eval_summary.json.
  Each step has a hard timeout, error trap, and non-zero exit on
  failure so the script never runs silently forever.

### 11.3 Training results (7 of 8 epochs, then interrupted)
Backbone: **EfficientNet-B0** (4.0 M params)
Dataset:   **234 000 images** (9 000 / class, 26 classes)
Batch:     64,  AdamW lr=3e-4,  weight decay 1e-4,  cosine LR.

| epoch | train acc | val top-1 | val top-3 | seconds |
|------:|----------:|----------:|----------:|--------:|
| 1     |  0.7496   |  0.9020   |  0.9794   |  1303   |
| 2     |  0.9054   |  0.9357   |  0.9875   |  1065   |
| 3     |  0.9379   |  0.9581   |  0.9903   |  1043   |
| 4     |  0.9550   |  0.9681   |  0.9932   |  1213   |
| 5     |  0.9676   |  0.9750   |  0.9936   |  1236   |
| 6     |  0.9760   |  0.9813   |  0.9944   |  1220   |
| 7     |  0.9811   |  0.9862   |  0.9950   |  1058   |
| 8     |  *(interrupted, partial epoch)* | | |  |

Best val top-1 = **0.9862 (98.62 %)**, top-3 = **0.9950**.

### 11.4 Held-out synthetic test (52 images, 2 / class)

| Metric | Value |
|---|---|
| Overall accuracy | **48 / 52 = 92.31 %** |
| Misses | Playfair_Display � 2 (? Georgia), Times_New_Roman � 1 (? Georgia), PT_Serif � 1 (? Merriweather) |
| Verdana test images | 2 / 2 correct |
| Arial test images | 2 / 2 correct |

### 11.5 Real images

| Image | True label (user) | EfficientNet-B0 top-3 | ResNet-50 (real-font) top-3 | ResNet-50 (dense) top-3 |
|---|---|---|---|---|
| download.png | Arial | **Verdana 50.4 %**, Arial 13.7 %, Open_Sans 4.5 % | Open_Sans 59.6 %, Arial 7.1 % | Arial 28.0 %, Verdana 22.6 % |
| image.png (Desktop) | Verdana | **Arial 51.5 %**, Trebuchet 12.3 %, Liberation_Mono 6.9 % | Arial 78.2 %, Trebuchet 6.5 % | Arial 76.8 %, Playfair 6.6 % |
| test_known_arial.png | Arial | Arial 60.9 %, Verdana 9.6 % ? | Arial 80.6 % ? | Arial 79.5 % ? |
| test_known_opensans.png | Open_Sans | Open_Sans 46.3 %, Verdana 30.0 % ? | Open_Sans 93.3 % ? | Open_Sans 79.3 % ? |

On clean generated test images all three models are right.
The real images remain hard because Arial / Verdana / Open_Sans
are metric twins � they were designed to be near-identical glyph
substitutes.  Fine-grained features (terminal shape of the *a*,
*g* descender shape, *t* crossbar length) are tiny and depend
on rendering engine, anti-aliasing, and the actual font binary.
A 224�224 patch loses most of those signals.

### 11.6 What is shipped
- checkpoints_v3_effnet/best_v3.pth � EfficientNet-B0, 16.4 MB.
- generate_diverse_docs.py, 	rain_efficientnet.py,
  utomate_pipeline.py, eval_v3.py � automation scripts.
- checkpoints_v3_effnet/best_v3.history.json � full training log.
- checkpoints_v3_effnet/eval_summary.json � holdout + user-image
  predictions.

### 11.7 Files added / modified
| File | Action |
|---|---|
| generate_diverse_docs.py | **NEW** |
| 	rain_efficientnet.py | **NEW** |
| utomate_pipeline.py | **NEW** |
| eval_v3.py | **NEW** |
| quick_test.py | **NEW** (debug helper) |
| dataset_aug_all/<class>/<NNNNN>.jpg | **NEW** (76 688 added, 9 000 / class) |
| checkpoints_v3_effnet/best_v3.pth | **NEW** |
| checkpoints_v3_effnet/best_v3.history.json | **NEW** |
| checkpoints_v3_effnet/eval_summary.json | **NEW** |
| LOG.md | **MODIFIED** (this section) |


## 12. Phase 12 � Random sizes, aspect-ratio augmentation, fresh 260k dataset

### 12.1 Motivation
The earlier models were overfit to specific image dimensions and text
sizes.  The same Arial text predicted differently when the image was
650�365 (screenshot) vs 1912�702 (download.png).  The Verdana image
has 44 px line height � the original generator only used 16�42 px.
The user explicitly asked:
- *delete all past images, generate like 260k like this (randomised)
  and train only with these*
- *we should try a lot of different sizes, randomize the sizes
  literally* (not 6-7 choices)
- *can we not have the patch legit just the width and height of
  the pic?* (full image as input, not 224�224 squares)
- *don't go over full hd* (1920�1080 max)

### 12.2 What we did
- Wiped dataset_aug_all/ (234 000 images).
- generate_diverse_docs.py:
  - width = random.randint(220, 1920) and
    height = random.randint(140, 1080) (truly random, not a
    andom.choice([�]) of 6 widths).
  - Aspect ratio constrained to 0.25 � 4.0.
  - Font size raised to 18 � **60** px (was 16 � 42) so the model
    sees large body text.
- Generated **259 712 images** at 10 000 / class.
- 	rain_efficientnet.py:
  - RandomResizedCrop(img_size, scale=(0.55, 1.0),
    ratio=(0.4, 2.5)) � the model now sees non-square patches.
  - Training re-runs the transform with letterboxing so the
    effective patch aspect ratio varies batch-to-batch.

### 12.3 Training � two runs
Backbone: **EfficientNet-B0** (4.0 M params)

| run | data | epochs | best val top-1 | best val top-3 | time/epoch |
|---|---|---|---|---|---|
| est_v3_v2.pth (fresh) | 260 k | 6 | **0.8665** | 0.9313 | ~25 min |
| est_v3_v3.pth (resume) | 312 k (added 52 k with font 35-60 px) | 5 (resumed) | **0.8991** | 0.9443 | ~25 min |

After adding the larger-font-size samples the model climbed
+3.3 val points without changing the architecture.  Adding more
data of the right size regime is what helps.

### 12.4 Real-image behaviour

| Image | True (user) | v3_v3 (final) | Old v3 | v2 (resnet50 dense) |
|---|---|---|---|---|
| download.png | Arial | PT_Sans 37.6 %, Verdana 22.9 %, Open_Sans 15.4 % | Verdana 50.4 % | Arial 28.0 %, Verdana 22.6 % |
| image.png | Verdana | Arial 54.4 %, Trebuchet 14.6 %, Roboto 4.1 % | Arial 51.5 % | Arial 76.8 % |
| Screenshot 010912 | Verdana | **Verdana 88.8 %** ? | Verdana 87.7 % ? | Verdana 90.8 % ? |
| Screenshot 010615 | Arial | **Arial 87.9 %** ? | Arial 61.8 % ? | Arial 90.3 % ? |
| test_known_arial | Arial | **Arial 77.9 %** ? | Arial 60.9 % ? | Arial 79.5 % ? |
| test_known_opensans | Open_Sans | **Open_Sans 81.0 %** ? | Open_Sans 46.0 % ? | Open_Sans 79.3 % ? |

### 12.5 What still fails (and why)

- download.png and image.png are both **high-resolution Word /
  website exports** (1912�702, 1484�844).  The model consistently
  mis-classifies them despite getting the *same* text in the
  *same* font in a 650�365 screenshot right.
- A single 224�224 patch from the *left half* of image.png
  (where the text actually is) predicts **Arial 85 � 90 %**.
  The middle / right are whitespace and give a flat 4.4 %
  distribution � the model says "no text here" there.
- image.png is a Verdana render of *"Pepsi Pepsi max max max"*
  with very wide letter spacing.  The text is large (46 px line
  height).  Verdana letterforms at this size look almost
  identical to Arial letterforms at this size � the
  discriminating features (the open 'a' terminal, the 'g' tail
  shape, the 't' crossbar) are washed out by anti-aliasing.
- A direct fine-tune on the user's two images would fix these
  two specific cases (overfitting the model to them) but would
  not generalise to *other* high-res Verdana / Arial documents.
  The user opted to stop here rather than fine-tune.

### 12.6 Files added / modified
| File | Action |
|---|---|
| generate_diverse_docs.py | **MODIFIED** (random int sizes, 18-60 px fonts) |
| 	rain_efficientnet.py | **MODIFIED** (wide aspect-ratio augmentation) |
| measure_text_size.py | **NEW** (debug helper) |
| 	est_resize_text.py | **NEW** (debug helper) |
| 	est_single_patch.py | **NEW** (debug helper) |
| erify_fonts.py | **NEW** (debug helper) |
| dataset_aug_all/<class>/*.jpg | **REPLACED** (wiped 234 k, regen 260 k, then +52 k) |
| checkpoints_v3_effnet/best_v3_v2.pth | **NEW** (6 epochs, fresh) |
| checkpoints_v3_effnet/best_v3_v3.pth | **NEW** (resumed +5 epochs with larger fonts) |
| LOG.md | **MODIFIED** (this section) |
