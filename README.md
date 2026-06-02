# Font Recognition AI

A 26-class print-font classifier trained on synthetic renders of real
public-domain text (Project Gutenberg + US public-domain legal corpora).
Built end-to-end: font download → text download → dataset generation →
training → evaluation → inference with an auto-crop preprocessor.

> **See `LOG.md` for the full project journal** — what happened, what
> the current state is, and the concrete plan to make this work on
> real book pages (where it currently fails due to a training /
> inference distribution gap).

---

## Quick start

```bash
python3 -m venv venv
source venv/bin/activate
pip install -r requirements.txt

# Re-create the dataset + model (full pipeline)
python -m src.download_fonts
python -m src.download_text
python -m src.generate_dataset
python -m src.train --backbone resnet18 --epochs 12 \
                    --batch-size 64 --lr 1e-3 \
                    --label-smoothing 0.1 --patience 4

# Evaluate on the held-out test set
python -m src.evaluate --checkpoint checkpoints/best.pth \
                       --data dataset_realdocs --split test

# Use the trained model
python -m src.inference --checkpoint checkpoints/best.pth --image foo.png
python -m src.inference --checkpoint checkpoints/best.pth --image foo.png --auto-crop
```

---

## What it does

Given an image containing a single print font, predict which of 26
font families it is.

**Currently supported classes** (alphabetical):
Arial, Carlito, Cormorant Garamond, Courier New, Crimson Text,
DejaVu Sans Mono, EB Garamond, Georgia, Impact, Lato, Liberation Mono,
Liberation Sans, Liberation Serif, Lora, Merriweather, Open Sans,
PT Sans, PT Serif, Palatino, Playfair Display, Roboto, Source Code Pro,
Source Sans 3, Times New Roman, Trebuchet MS, Verdana.

All fonts are open-license (OFL / Apache 2.0 / DejaVu License). The
"Tahoma" class that was originally in the list has been removed at the
user's request.

**Two inference modes:**

| Mode | Use case | Behaviour |
|---|---|---|
| `predict(path)` | 224×224 dense text patches | Letterbox-resize, single forward pass |
| `predict_pil(img, auto_crop=True)` | Real book pages, screenshots, full documents | Find text blocks, predict each, average softmax probs |

---

## Current performance (held-out test set, 1,300 images)

| Metric | Value |
|---|---|
| Top-1 | **91.15 %** |
| Top-3 | **99.23 %** |
| Macro F1 | 0.912 |

Per-class F1 ranges from 0.78 (Liberation_Serif) to 1.00 (Impact,
Playfair Display). Confusion is concentrated among visually-similar
families: Garamond / Cormorant Garamond, the Liberation / Liberation_Serif
default-fallback for many serifs, and the Arial / Carlito / Source_Sans_3
metric-twin cluster.

**Honest limitation:** the model was trained on dense 224×224 text
patches. It does *not* yet work on real book pages or single-line
inputs (confidence drops to ~17 % and predictions are unreliable). See
`LOG.md` §5 for details and §6-7 for the fix plan.

---

## Repository layout

```
.
├── README.md                   # this file
├── LOG.md                      # full project journal
├── PROMPTS.md                  # research prompts used
├── requirements.txt
├── app_final.py                # legacy Gradio demo
├── generate_7fonts.py          # legacy 7-font synthetic generator
├── src/
│   ├── font_config.py          # 26-font URL matrix
│   ├── download_fonts.py       # HTTP fetcher (jsDelivr + Ubuntu .deb)
│   ├── download_text.py        # Project Gutenberg + LII .txt fetcher
│   ├── generate_dataset.py     # book_page / legal / form renderers
│   ├── dataset.py              # ImageFolder loader + letterbox resize
│   ├── model.py                # ResNet18/50, EfficientNet-B0 factory
│   ├── train.py                # AdamW + cosine LR + early stop
│   ├── evaluate.py             # confusion matrix + per-class report
│   ├── inference.py            # FontPredictor + CLI
│   └── preprocess.py           # auto-crop text-block detector
├── dataset_realdocs/           # generated, 254 MB, NOT in git
├── text_corpus/                # downloaded text, NOT in git
├── fonts/                      # 52 .ttf + 1 Anton, NOT in git
└── checkpoints/                # trained model, NOT in git
```

---

## Pipeline details

### Stage 1 — Download the 26 fonts

```bash
python -m src.download_fonts
```

- 25 fonts come from the **jsDelivr fontsource CDN** (`@latest/latin-*.ttf`).
- **Liberation** (Sans / Serif / Mono) and **DejaVu** (Sans / Mono) come
  from Ubuntu `.deb` packages (extracted with `ar` / `tar --zstd`).
- Already-downloaded files are skipped, so re-running is safe.

### Stage 2 — Download the text corpora

```bash
python -m src.download_text
```

Direct Project Gutenberg + LII `.txt` URLs — no HuggingFace streaming
(was tried, abandoned for being slow and unreliable).

| File | Source | Size |
|---|---|---|
| `prose.txt` | 20 Project Gutenberg classics | ~15 MB |
| `legal.txt` | Cornell LII public-domain US opinions | ~12 MB |
| `forms.txt` | Built-in synthetic sample | ~2.5 KB |

### Stage 3 — Render the training dataset

```bash
python -m src.generate_dataset
```

For each of the 26 classes, generates 1,000 images across 3 layouts:
- `book_page` — multi-paragraph text on a soft paper background.
- `legal_opinion` — full-width block with hanging indent.
- `form` — labelled form fields with blank-fill lines.

Each image is 224×224, RGB, JPEG, with random font size, rotation
(±2°), paper texture, mild blur, and JPEG compression noise.

Final split: 80 / 15 / 5 (train / val / test), perfectly balanced, no
overlap (verified by MD5 hash). Total: 20,800 / 3,900 / 1,300.

### Stage 4 — Train

```bash
python -m src.train --backbone resnet18 --epochs 12 \
                    --batch-size 64 --lr 1e-3 \
                    --label-smoothing 0.1 --patience 4
```

- AdamW, lr 1e-3, weight_decay 1e-4, batch_size 64.
- 1-epoch linear warmup, then cosine LR.
- Label smoothing 0.1, mixed precision auto-detected (MPS / CUDA / CPU).
- Top-1 and top-3 accuracy on val every epoch.
- Early stopping on val loss with patience 4.
- `best.pth` saved on every val-loss improvement.
- `last.pth` saved at end of every epoch (use `--resume` to continue).
- `best.pth` carries full epoch history in `history` field.

### Stage 5 — Evaluate

```bash
python -m src.evaluate --checkpoint checkpoints/best.pth \
                       --data dataset_realdocs --split test
```

Reports top-1, top-3, per-class precision/recall/F1, and saves a
confusion-matrix PNG + `metrics.json`. The `--split` flag lets you
evaluate on `val` or `test`.

### Stage 6 — Inference

```bash
# Simple: 224x224 patch
python -m src.inference --checkpoint checkpoints/best.pth --image foo.png

# Smart: full page, auto-crop text blocks, aggregate
python -m src.inference --checkpoint checkpoints/best.pth --image page.png --auto-crop
```

Programmatic:

```python
from src.inference import FontPredictor
predictor = FontPredictor("checkpoints/best.pth")
predictor.predict_pil(image, top_k=3)             # single 224x224
predictor.predict_pil(image, top_k=3, auto_crop=True)  # full page
```

---

## License

- **Code**: MIT.
- **Fonts**: each font retains its own license (OFL / Apache 2.0 / DejaVu
  License — see `src/font_config.py` for per-font details).
- **Text**: Project Gutenberg is US public domain; Cornell LII case
  law is public domain; built-in form text is original.

The class names ("Arial", "Times New Roman", etc.) are used for
identification only — the actual model is trained on metric-compatible
open clones (Arimo, Tinos, Liberation, Carlito, etc.) so the project
remains fully redistributable.
