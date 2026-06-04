"""Gradio UI for the font detector (v2 — full-page support).

Usage:
    python app_final.py --checkpoint checkpoints_v2
"""

import argparse
import textwrap
from pathlib import Path

import gradio as gr
from PIL import Image, ImageDraw, ImageFont

from src.inference_v2 import DocumentFontPredictor
from src.font_config import all_class_names

FONTS_DIR = Path("fonts")

# For the generator tab we still need a small subset of fonts that are
# guaranteed to be present.  We use the same mapping as before.
GENERATOR_FONTS = {
    "Arial": "windows/arial.ttf",
    "Times_New_Roman": "windows/times.ttf",
    "Impact": "windows/impact.ttf",
    "Verdana": "windows/verdana.ttf",
    "Courier_New": "windows/cour.ttf",
    "Georgia": "windows/georgia.ttf",
}
FONT_LIST = sorted(GENERATOR_FONTS.keys())


def generate_image_ui(text: str, font_family: str, font_size: float) -> Image.Image | None:
    font_file = GENERATOR_FONTS.get(font_family)
    if not font_file:
        return None
    font_path = FONTS_DIR / font_file
    img = Image.new("RGB", (600, 400), color=(255, 255, 255))
    draw = ImageDraw.Draw(img)
    try:
        font = ImageFont.truetype(str(font_path), int(font_size))
    except OSError:
        return None

    sample_bbox = font.getbbox("A")
    avg_char_width = (sample_bbox[2] - sample_bbox[0]) if sample_bbox else 15
    wrap_width = max(1, 560 // max(1, avg_char_width))
    lines = textwrap.wrap(text, width=wrap_width) or [""]

    line_heights = []
    for line in lines:
        bbox = draw.textbbox((0, 0), line, font=font)
        line_heights.append(bbox[3] - bbox[1] + 5)
    total_height = sum(line_heights)

    current_y = (400 - total_height) // 2
    for idx, line in enumerate(lines):
        bbox = draw.textbbox((0, 0), line, font=font)
        w = bbox[2] - bbox[0]
        x = (600 - w) // 2
        draw.text((x, current_y), line, fill=(0, 0, 0), font=font)
        current_y += line_heights[idx]
    return img


def predict_font(image: Image.Image | None, predictor: DocumentFontPredictor | None) -> dict:
    if predictor is None:
        return {"Error: model not loaded.": 1.0}
    if image is None:
        return {"Please upload an image.": 1.0}
    results = predictor.predict_document(image, top_k=5)
    return {name: round(prob, 4) for name, prob in results}


def build_demo(predictor: DocumentFontPredictor | None) -> gr.Blocks:
    status = f"loaded ({len(predictor.classes)} classes)" if predictor else "NOT loaded"
    with gr.Blocks() as demo:
        gr.Markdown("# AI Font Detector — v2 (full-page / scan support)")
        gr.Markdown(
            f"Model status: **{status}**.  "
            "Upload an entire book page, document, or screenshot and the model "
            "will identify the dominant font."
        )

        with gr.Tab("1. Generate Text Image"):
            with gr.Row():
                with gr.Column():
                    text_input = gr.Textbox(label="Text", value="Machine Learning")
                    font_dropdown = gr.Dropdown(choices=FONT_LIST, label="Font", value="Arial")
                    size_slider = gr.Slider(minimum=20, maximum=60, value=40, step=1, label="Size")
                    generate_btn = gr.Button("Generate", variant="primary")
                with gr.Column():
                    generated_image = gr.Image(type="pil", label="Output")

        with gr.Tab("2. Detect Font"):
            with gr.Row():
                with gr.Column():
                    detect_input = gr.Image(type="pil", label="Upload / paste image")
                    detect_btn = gr.Button("Predict Font", variant="primary")
                with gr.Column():
                    detect_output = gr.Label(num_top_classes=5, label="Predictions")

        generate_btn.click(
            generate_image_ui,
            inputs=[text_input, font_dropdown, size_slider],
            outputs=generated_image,
        )
        detect_btn.click(
            lambda img: predict_font(img, predictor),
            inputs=detect_input,
            outputs=detect_output,
        )
    return demo


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", type=Path, default=Path("checkpoints_v3_effnet/best_v3_v3.pth"))
    parser.add_argument("--no-share", action="store_true",
                        help="Disable Gradio public share link.")
    args = parser.parse_args()

    if args.checkpoint.exists():
        try:
            predictor = DocumentFontPredictor(args.checkpoint)
            print(f"Loaded checkpoint: {args.checkpoint} ({len(predictor.classes)} classes)")
        except Exception as e:
            print(f"[error] Could not load {args.checkpoint}: {e}")
            predictor = None
    else:
        print(f"[warn] Checkpoint not found at {args.checkpoint}; predictions disabled.")
        predictor = None

    demo = build_demo(predictor)
    demo.launch(share=not args.no_share, theme=gr.themes.Default())


if __name__ == "__main__":
    main()
