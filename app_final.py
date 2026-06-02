"""Gradio UI for the font detector.

- Works with the legacy 7-font checkpoint AND any new checkpoint saved by
  `src.train` (as long as it stores a `classes` list and `model_state_dict`).
- Falls back to a "no model" mode instead of crashing if the file is missing.
- Resizes user uploads with letterboxing (preserves aspect ratio).
"""

import argparse
import os
import textwrap
from pathlib import Path

import gradio as gr
import torch
import torch.nn as nn
from PIL import Image, ImageDraw, ImageFont
from torchvision import models, transforms

MODEL_PATH = Path("font_family_model_7.pth")
FONTS_DIR = Path("fonts")

FONT_FAMILIES = {
    "Arial": ["Arial.ttf", "Arial_Bold.ttf"],
    "Times_New_Roman": ["Times_New_Roman.ttf", "Times_New_Roman_Bold.ttf"],
    "Impact": ["Impact.ttf", "Impact.ttf"],
    "Verdana": ["Verdana.ttf", "Verdana_Bold.ttf"],
    "Courier_New": ["Courier_New.ttf", "Courier_New_Bold.ttf"],
    "Comic_Sans_MS": ["Comic_Sans_MS.ttf", "Comic_Sans_MS_Bold.ttf"],
    "Georgia": ["Georgia.ttf", "Georgia_Bold.ttf"],
}
FONT_LIST = sorted(FONT_FAMILIES.keys())


def get_device() -> torch.device:
    if torch.cuda.is_available():
        return torch.device("cuda")
    if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def load_model(path: Path, device: torch.device) -> tuple[nn.Module | None, list[str], bool]:
    """Return (model, classes, ok). If loading fails, returns (None, [...], False)."""
    if not path.exists():
        print(f"[warn] No checkpoint at {path}; predictions will be disabled.")
        return None, FONT_LIST, False

    try:
        checkpoint = torch.load(path, map_location=device, weights_only=False)
        classes = checkpoint.get("classes", FONT_LIST)
        num_classes = len(classes)
        backbone = checkpoint.get("backbone", "resnet18")

        if backbone == "resnet18":
            model = models.resnet18(weights=None)
        elif backbone == "resnet50":
            model = models.resnet50(weights=None)
        elif backbone == "efficientnet_b0":
            model = models.efficientnet_b0(weights=None)
        else:
            raise ValueError(f"Unknown backbone in checkpoint: {backbone}")

        # Recreate the final classifier head. For ResNet it's `fc`, for
        # EfficientNet it's `classifier[1]`.
        if backbone.startswith("resnet"):
            model.fc = nn.Linear(model.fc.in_features, num_classes)
        else:
            in_features = model.classifier[1].in_features
            model.classifier[1] = nn.Linear(in_features, num_classes)

        model.load_state_dict(checkpoint["model_state_dict"])
        model.to(device).eval()
        return model, classes, True
    except Exception as e:
        print(f"[error] Could not load {path}: {e}")
        return None, FONT_LIST, False


def smart_resize(img: Image.Image, size: int = 224) -> Image.Image:
    """Letterbox-resize so the longer side is `size`, then pad with white."""
    if img.mode != "RGB":
        img = img.convert("RGB")
    w, h = img.size
    if w >= h:
        new_w, new_h = size, max(1, int(size * h / w))
    else:
        new_w, new_h = max(1, int(size * w / h)), size
    img = img.resize((new_w, new_h), Image.LANCZOS)
    canvas = Image.new("RGB", (size, size), (255, 255, 255))
    canvas.paste(img, ((size - new_w) // 2, (size - new_h) // 2))
    return canvas


PREPROCESS = transforms.Compose([
    transforms.Lambda(lambda img: smart_resize(img, 224)),
    transforms.ToTensor(),
    transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
])


def generate_image_ui(text: str, font_family: str, font_size: float) -> Image.Image | None:
    font_files = FONT_FAMILIES.get(font_family)
    if not font_files:
        return None
    font_path = FONTS_DIR / font_files[0]
    img = Image.new("RGB", (224, 224), color=(255, 255, 255))
    draw = ImageDraw.Draw(img)
    try:
        font = ImageFont.truetype(str(font_path), int(font_size))
    except OSError:
        return None

    sample_bbox = font.getbbox("A")
    avg_char_width = (sample_bbox[2] - sample_bbox[0]) if sample_bbox else 15
    wrap_width = max(1, 200 // max(1, avg_char_width))
    lines = textwrap.wrap(text, width=wrap_width) or [""]

    line_heights = []
    for line in lines:
        bbox = draw.textbbox((0, 0), line, font=font)
        line_heights.append(bbox[3] - bbox[1] + 5)
    total_height = sum(line_heights)

    current_y = (224 - total_height) // 2
    for idx, line in enumerate(lines):
        bbox = draw.textbbox((0, 0), line, font=font)
        w = bbox[2] - bbox[0]
        x = (224 - w) // 2
        draw.text((x, current_y), line, fill=(0, 0, 0), font=font)
        current_y += line_heights[idx]
    return img


def predict_font(image: Image.Image, model, classes, ok: bool) -> dict:
    if not ok or model is None:
        return {"Error: model not loaded.": 1.0}
    if image is None:
        return {"Please upload an image.": 1.0}
    tensor = PREPROCESS(image).unsqueeze(0).to(next(model.parameters()).device)
    with torch.no_grad():
        logits = model(tensor)
        probs = torch.nn.functional.softmax(logits[0], dim=0)
    return {classes[i]: float(probs[i]) for i in range(len(classes))}


def build_demo(model, classes, ok) -> gr.Blocks:
    status = f"loaded ({len(classes)} classes)" if ok else "NOT loaded"
    with gr.Blocks() as demo:
        gr.Markdown("# AI Font Detector")
        gr.Markdown(f"Model status: **{status}**. "
                    "Trained on rendered text in print fonts; best on clean crops of 1–5 words.")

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
                    detect_output = gr.Label(num_top_classes=min(5, len(classes)),
                                              label="Predictions")

        generate_btn.click(generate_image_ui,
                           inputs=[text_input, font_dropdown, size_slider],
                           outputs=generated_image)
        detect_btn.click(lambda img: predict_font(img, model, classes, ok),
                         inputs=detect_input, outputs=detect_output)
    return demo


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", type=Path, default=MODEL_PATH)
    parser.add_argument("--no-share", action="store_true",
                        help="Disable Gradio public share link.")
    args = parser.parse_args()

    device = get_device()
    model, classes, ok = load_model(args.model, device)
    demo = build_demo(model, classes, ok)
    demo.launch(share=not args.no_share, theme=gr.themes.Default())


if __name__ == "__main__":
    main()
