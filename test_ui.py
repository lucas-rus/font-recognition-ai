"""Comprehensive testing UI for the font recognition model.

Provides:
  * Single-image upload with confidence visualization
  * Generate text in any of the 26 fonts and auto-test
  * Batch test multiple images
  * Settings comparison (sliding window / text blocks / multi-scale)
  * Visualize extracted patches

Usage:
    python test_ui.py --checkpoint checkpoints_v2_realfonts/best_v2.pth
"""

from __future__ import annotations

import argparse
import base64
import io
import textwrap
from pathlib import Path
from typing import Sequence

import gradio as gr
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from src.font_config import FONTS_DIR, LEGAL_AND_COMMON_FONTS
from src.inference_v2 import DocumentFontPredictor
from src.preprocess import find_text_blocks

ALL_FONTS = sorted([f.name for f in LEGAL_AND_COMMON_FONTS])

# Map font class name -> actual .ttf path (use Regular if available)
_FONT_PATHS: dict[str, Path] = {}
for spec in LEGAL_AND_COMMON_FONTS:
    for p in spec.paths:
        if p.exists() and "Regular" in p.name:
            _FONT_PATHS[spec.name] = p
            break
    if spec.name not in _FONT_PATHS:
        for p in spec.paths:
            if p.exists():
                _FONT_PATHS[spec.name] = p
                break


def _generate_image(text: str, font_name: str, font_size: int, width: int = 800,
                    height: int = 400) -> Image.Image | None:
    """Render text in the chosen font."""
    font_path = _FONT_PATHS.get(font_name)
    if not font_path:
        return None
    try:
        font = ImageFont.truetype(str(font_path), font_size)
    except OSError:
        return None

    img = Image.new("RGB", (width, height), (255, 255, 255))
    draw = ImageDraw.Draw(img)

    sample_bbox = font.getbbox("A")
    avg_char_width = (sample_bbox[2] - sample_bbox[0]) if sample_bbox else 15
    wrap_width = max(1, (width - 40) // max(1, avg_char_width))
    lines = textwrap.wrap(text, width=wrap_width) or [""]

    line_heights = []
    for line in lines:
        bbox = draw.textbbox((0, 0), line, font=font)
        line_heights.append(bbox[3] - bbox[1] + 5)
    total_height = sum(line_heights)

    current_y = max(10, (height - total_height) // 2)
    for idx, line in enumerate(lines):
        bbox = draw.textbbox((0, 0), line, font=font)
        w = bbox[2] - bbox[0]
        x = (width - w) // 2
        if current_y + line_heights[idx] > height - 10:
            break
        draw.text((x, current_y), line, fill=(0, 0, 0), font=font)
        current_y += line_heights[idx]
    return img


def _confidence_bars_html(predictions: list[tuple[str, float]], max_bars: int = 5) -> str:
    """Return HTML snippet with horizontal confidence bars."""
    if not predictions:
        return "<p>No predictions</p>"
    top_prob = predictions[0][1]
    lines = ['<div style="font-family:monospace;font-size:14px;">']
    for name, prob in predictions[:max_bars]:
        pct = prob * 100
        bar_w = int(prob / top_prob * 300) if top_prob > 0 else 0
        bar_color = "#4CAF50" if prob == top_prob else "#2196F3"
        lines.append(
            f'<div style="margin:4px 0;">'
            f'<div style="display:inline-block;width:180px;overflow:hidden;text-overflow:ellipsis;white-space:nowrap;">{name}</div>'
            f'<div style="display:inline-block;width:{bar_w}px;height:18px;background:{bar_color};border-radius:3px;vertical-align:middle;margin:0 8px;"></div>'
            f'<span>{pct:.1f}%</span>'
            f'</div>'
        )
    lines.append("</div>")
    return "\n".join(lines)


def _predict_with_settings(image: Image.Image | None, predictor: DocumentFontPredictor,
                           use_sliding: bool, use_blocks: bool, use_multi: bool) -> list[tuple[str, float]]:
    if image is None or predictor is None:
        return []
    return predictor.predict_document(
        image, top_k=5,
        use_sliding_window=use_sliding,
        use_text_blocks=use_blocks,
        multi_scale=use_multi,
    )


# ---------------------------------------------------------------------------
# Tab handlers
# ---------------------------------------------------------------------------

def tab_single_predict(image: Image.Image | None,
                       predictor: DocumentFontPredictor,
                       use_sliding: bool, use_blocks: bool, use_multi: bool) -> tuple[str, str]:
    if image is None:
        return "Please upload an image.", ""
    preds = _predict_with_settings(image, predictor, use_sliding, use_blocks, use_multi)
    html = _confidence_bars_html(preds)
    text = "\n".join(f"{name}: {prob:.4f}" for name, prob in preds)
    return html, text


def tab_generate_and_test(text: str, font_name: str, font_size: int,
                          predictor: DocumentFontPredictor,
                          use_sliding: bool, use_blocks: bool, use_multi: bool) -> tuple[Image.Image | None, str, str]:
    img = _generate_image(text, font_name, font_size)
    if img is None:
        return None, "Could not generate image (font missing?).", ""
    preds = _predict_with_settings(img, predictor, use_sliding, use_blocks, use_multi)
    html = _confidence_bars_html(preds)
    text = f"Ground truth: **{font_name}**\n\n" + "\n".join(f"{n}: {p:.4f}" for n, p in preds)
    top = preds[0][0] if preds else "None"
    correct = "✅ CORRECT" if top == font_name else "❌ WRONG"
    text += f"\n\n{correct} (predicted: {top})"
    return img, html, text


def tab_batch_predict(images: list[Image.Image] | None,
                      predictor: DocumentFontPredictor,
                      use_sliding: bool, use_blocks: bool, use_multi: bool) -> str:
    if not images:
        return "Upload at least one image."
    rows = []
    rows.append("| # | Top Prediction | Confidence | Top-3 |")
    rows.append("|---|----------------|------------|-------|")
    for idx, img in enumerate(images, 1):
        preds = _predict_with_settings(img, predictor, use_sliding, use_blocks, use_multi)
        top_name, top_prob = preds[0] if preds else ("—", 0.0)
        top3 = ", ".join(f"{n}" for n, _ in preds[:3])
        rows.append(f"| {idx} | **{top_name}** | {top_prob*100:.1f}% | {top3} |")
    return "\n".join(rows)


def tab_compare_settings(image: Image.Image | None,
                         predictor: DocumentFontPredictor) -> str:
    if image is None or predictor is None:
        return "Please upload an image."
    configs = [
        ("Full pipeline", True, True, True),
        ("No sliding window", False, True, True),
        ("No text blocks", True, False, True),
        ("No multi-scale", True, True, False),
        ("Text blocks only", False, True, False),
        ("Sliding window only", True, False, False),
    ]
    rows = []
    rows.append("| Setting | Top-1 | Prob | Top-3 |")
    rows.append("|---------|-------|------|-------|")
    for label, sw, tb, ms in configs:
        preds = _predict_with_settings(image, predictor, sw, tb, ms)
        top = preds[0][0] if preds else "—"
        prob = preds[0][1] if preds else 0.0
        top3 = ", ".join(f"{n}" for n, _ in preds[:3])
        rows.append(f"| {label} | **{top}** | {prob*100:.1f}% | {top3} |")
    return "\n".join(rows)


def _make_patch_grid(image: Image.Image, max_patches: int = 16) -> Image.Image | None:
    """Extract patches and render them as a grid."""
    predictor = _state["predictor"]
    if predictor is None:
        return None
    # Gather patches using the same logic as inference
    all_patches: list[tuple[Image.Image, float]] = []
    all_patches.extend(predictor._text_block_patches(image, max_per_block=3))
    all_patches.extend(predictor._multi_scale_patches(image))
    # Sort by ink weight (descending) and take top
    all_patches.sort(key=lambda x: x[1], reverse=True)
    selected = all_patches[:max_patches]
    if not selected:
        return None
    n = len(selected)
    cols = min(4, n)
    rows = (n + cols - 1) // cols
    cell = 224
    grid = Image.new("RGB", (cols * cell, rows * cell), (255, 255, 255))
    for idx, (patch, weight) in enumerate(selected):
        c = idx % cols
        r = idx // cols
        patch = patch.resize((cell, cell), Image.LANCZOS)
        grid.paste(patch, (c * cell, r * cell))
    return grid


def tab_visualize_patches(image: Image.Image | None) -> tuple[Image.Image | None, str]:
    if image is None:
        return None, "Upload an image."
    grid = _make_patch_grid(image)
    if grid is None:
        return None, "No text patches found."
    n_patches = (grid.width // 224) * (grid.height // 224)
    info = f"Showing top {n_patches} patches extracted by text-block + multi-scale sliding window."
    return grid, info


# Global state for the Gradio app
_state: dict = {"predictor": None}


def build_test_ui(predictor: DocumentFontPredictor | None) -> gr.Blocks:
    status = f"✅ Loaded ({len(predictor.classes)} classes)" if predictor else "❌ NOT loaded"
    _state["predictor"] = predictor

    with gr.Blocks(title="Font Recognition Test UI") as demo:
        gr.Markdown("# Font Recognition AI — Test & Debug UI")
        gr.Markdown(
            f"Model status: **{status}**.  Use this interface to test predictions, "
            "generate known-font images, compare inference settings, and visualize patches."
        )

        # ------------------------------------------------------------------
        # Tab 1: Single Image Test
        # ------------------------------------------------------------------
        with gr.Tab("1. Single Image Test"):
            with gr.Row():
                with gr.Column(scale=1):
                    single_img = gr.Image(type="pil", label="Upload / paste image")
                    with gr.Accordion("Inference Settings", open=False):
                        single_sw = gr.Checkbox(label="Sliding window", value=True)
                        single_tb = gr.Checkbox(label="Text blocks", value=True)
                        single_ms = gr.Checkbox(label="Multi-scale", value=True)
                    single_btn = gr.Button("Predict", variant="primary")
                with gr.Column(scale=2):
                    single_html = gr.HTML(label="Confidence")
                    single_text = gr.Textbox(label="Raw scores", lines=6)
            single_btn.click(
                lambda img, sw, tb, ms: tab_single_predict(img, _state["predictor"], sw, tb, ms),
                inputs=[single_img, single_sw, single_tb, single_ms],
                outputs=[single_html, single_text],
            )

        # ------------------------------------------------------------------
        # Tab 2: Generate & Test (validation)
        # ------------------------------------------------------------------
        with gr.Tab("2. Generate & Test"):
            with gr.Row():
                with gr.Column(scale=1):
                    gen_text = gr.Textbox(
                        label="Text",
                        value="The quick brown fox jumps over the lazy dog. Sphinx of black quartz, judge my vow.",
                        lines=3,
                    )
                    gen_font = gr.Dropdown(choices=ALL_FONTS, label="Font", value="Arial")
                    gen_size = gr.Slider(minimum=12, maximum=72, value=32, step=1, label="Font size")
                    gen_w = gr.Slider(minimum=400, maximum=1200, value=800, step=50, label="Image width")
                    gen_h = gr.Slider(minimum=200, maximum=800, value=300, step=50, label="Image height")
                    with gr.Accordion("Inference Settings", open=False):
                        gen_sw = gr.Checkbox(label="Sliding window", value=True)
                        gen_tb = gr.Checkbox(label="Text blocks", value=True)
                        gen_ms = gr.Checkbox(label="Multi-scale", value=True)
                    gen_btn = gr.Button("Generate & Predict", variant="primary")
                with gr.Column(scale=2):
                    gen_out_img = gr.Image(type="pil", label="Generated image")
                    gen_out_html = gr.HTML(label="Predictions")
                    gen_out_text = gr.Textbox(label="Results", lines=8)
            gen_btn.click(
                lambda txt, fn, fs, w, h, sw, tb, ms: tab_generate_and_test(
                    txt, fn, fs, _state["predictor"], sw, tb, ms
                ),
                inputs=[gen_text, gen_font, gen_size, gen_w, gen_h, gen_sw, gen_tb, gen_ms],
                outputs=[gen_out_img, gen_out_html, gen_out_text],
            )

        # ------------------------------------------------------------------
        # Tab 3: Batch Test
        # ------------------------------------------------------------------
        with gr.Tab("3. Batch Test"):
            with gr.Row():
                with gr.Column(scale=1):
                    batch_imgs = gr.File(
                        label="Upload images",
                        file_count="multiple",
                        file_types=[".png", ".jpg", ".jpeg", ".bmp", ".gif"],
                    )
                    with gr.Accordion("Inference Settings", open=False):
                        batch_sw = gr.Checkbox(label="Sliding window", value=True)
                        batch_tb = gr.Checkbox(label="Text blocks", value=True)
                        batch_ms = gr.Checkbox(label="Multi-scale", value=True)
                    batch_btn = gr.Button("Run Batch Prediction", variant="primary")
                with gr.Column(scale=2):
                    batch_md = gr.Markdown(label="Results")
            # We need to convert files to PIL images
            def _batch_from_files(files, sw, tb, ms):
                if not files:
                    return "Upload at least one image."
                images = []
                for f in files:
                    try:
                        images.append(Image.open(f.name).convert("RGB"))
                    except Exception as e:
                        return f"Error loading {f.name}: {e}"
                return tab_batch_predict(images, _state["predictor"], sw, tb, ms)
            batch_btn.click(
                _batch_from_files,
                inputs=[batch_imgs, batch_sw, batch_tb, batch_ms],
                outputs=batch_md,
            )

        # ------------------------------------------------------------------
        # Tab 4: Settings Comparison
        # ------------------------------------------------------------------
        with gr.Tab("4. Settings Comparison"):
            with gr.Row():
                with gr.Column(scale=1):
                    compare_img = gr.Image(type="pil", label="Upload image")
                    compare_btn = gr.Button("Compare All Settings", variant="primary")
                with gr.Column(scale=2):
                    compare_md = gr.Markdown(label="Comparison table")
            compare_btn.click(
                lambda img: tab_compare_settings(img, _state["predictor"]),
                inputs=compare_img,
                outputs=compare_md,
            )

        # ------------------------------------------------------------------
        # Tab 5: Visualize Patches
        # ------------------------------------------------------------------
        with gr.Tab("5. Visualize Patches"):
            with gr.Row():
                with gr.Column(scale=1):
                    viz_img = gr.Image(type="pil", label="Upload image")
                    viz_btn = gr.Button("Extract Patches", variant="primary")
                with gr.Column(scale=2):
                    viz_grid = gr.Image(type="pil", label="Extracted patches (top by ink weight)")
                    viz_info = gr.Textbox(label="Info", lines=2)
            viz_btn.click(
                tab_visualize_patches,
                inputs=viz_img,
                outputs=[viz_grid, viz_info],
            )

    return demo


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", type=Path,
                        default=Path("checkpoints_v3_effnet/best_v3_v3.pth"))
    parser.add_argument("--port", type=int, default=7860)
    parser.add_argument("--no-share", action="store_true")
    args = parser.parse_args()

    predictor = None
    if args.checkpoint.exists():
        try:
            predictor = DocumentFontPredictor(args.checkpoint)
            print(f"Loaded: {args.checkpoint} ({len(predictor.classes)} classes)")
        except Exception as e:
            print(f"[error] Could not load checkpoint: {e}")
    else:
        print(f"[warn] Checkpoint not found: {args.checkpoint}")

    demo = build_test_ui(predictor)
    demo.launch(server_port=args.port, share=not args.no_share)


if __name__ == "__main__":
    main()
