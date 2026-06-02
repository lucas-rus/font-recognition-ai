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
| Best checkpoint | `checkpoints/best.pth` (epoch 5) |
| Test top-1 | 91.15 % |
| Test top-3 | 99.23 % |
| Backbone | ResNet-18 (11.18 M params) |
| Classes | 26 print fonts |
| Training images | 20,800 |
| Validation images | 3,900 |
| Test images (held out) | 1,300 |
| Code | `src/`, `app_final.py`, `generate_7fonts.py` (legacy) |
| Data | `dataset_realdocs/` (254 MB, not tracked in git) |
| Trained model | `checkpoints/best.pth` (44 MB, not tracked in git) |
| Inference CLI | `python -m src.inference --checkpoint best.pth --image foo.png [--auto-crop]` |

**What works well:**
- 224×224 dense text patches in any of the 26 fonts → ~91 % top-1.
- Per-class F1 ≥ 0.85 for 20/26 classes.

**What does not work well:**
- Real book pages with sparse text → ~15 % top-1 (worse than random).
- Single-line inputs in any orientation.
- The model is confident when wrong on OOD inputs (returns the
  visually-closest serif as a "default fallback").

---

## 4. Performance Summary

### Held-out test set (1,300 images, never seen during training)
| Metric | Value |
|---|---|
| Top-1 | 91.15 % |
| Top-3 | 99.23 % |
| Macro F1 | 0.912 |
| Weighted F1 | 0.912 |

### Out-of-distribution book-page renders
| Input | Top-1 hit rate | Confidence |
|---|---|---|
| Single-line book page, 1200×200 | 0/10 | ~17 % (uniform noise) |
| Multi-paragraph book page, 600×300 | 1/8 (no crop) / 2/8 (with auto-crop) | 20-80 % |

---

## 5. Known Limitations

1. **Training distribution mismatch.** The model expects dense
   multi-line 224×224 patches. Real book pages are sparse, single-line,
   and at arbitrary scales.

2. **No OOD detection.** The model does not know when it does not know.
   On a single-line book page it returns `Palatino 17 %` confidently,
   when the right answer is "I don't know".

3. **Aspect-ratio sensitivity.** Letterboxing works only when the crop
   is roughly the same shape as the training patch (≈1:1 ± 3:1). A
   single line of text (≈20:1) is rejected by the aspect filter or
   crushed by letterboxing.

4. **Bold / italic not modelled as separate classes.** The 26 classes
   are typeface families, not weight/style combinations. A Bold Arial
   page will likely be classified as Regular Arial (top-1) — but Bold
   Arial is the same class as Regular Arial in this dataset, so
   technically it should be correct.

5. **No multi-font detection.** A page that mixes Helvetica body and
   Garamond headings will be classified as one font (whichever class
   accumulates more probability mass).

6. **Handwriting and script fonts are out of scope.** The class list
   is print fonts only by user request.

7. **Confusion among metric twins.** Arial ↔ Liberation Sans, Carlito
   ↔ Calibri, etc. are visually near-identical and the model
   legitimately cannot tell them apart from a single 224×224 patch.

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
├── fonts/                    # 52 .ttf + 1 Anton, NOT in git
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
