"""Checkpoint-backed inference for uploaded images; never writes research data."""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import BinaryIO

import torch
from PIL import Image, ImageOps, UnidentifiedImageError
from torchvision import transforms
from torchvision.transforms import InterpolationMode


APP_DIR = Path(__file__).resolve().parent
STUDY_ROOT = APP_DIR.parent
CHECKPOINT_DIR = STUDY_ROOT / "checkpoints" / "baseline"
CONFIG_PATH = STUDY_ROOT / "configs" / "baseline.yaml"
if str(STUDY_ROOT) not in sys.path:
    sys.path.insert(0, str(STUDY_ROOT))

MODEL_NAMES = {
    "custom_cnn": "Custom CNN",
    "mobilenet": "MobileNetV3-Small",
}
RESOLUTIONS = (28, 64, 128)
MAX_IMAGE_EDGE = 8192
MAX_IMAGE_PIXELS = 40_000_000


def _load_model(model_name: str, resolution: int):
    """Instantiate the original architecture and strictly load its saved state."""
    from src.models import CustomCNN, MobileNetV3Small

    checkpoint_path = CHECKPOINT_DIR / model_name / f"{model_name}_size{resolution}_seed42.pt"
    if not checkpoint_path.is_file():
        raise FileNotFoundError(f"Missing checkpoint: {checkpoint_path.name}")
    with CONFIG_PATH.open("r", encoding="utf-8") as stream:
        config = json.load(stream)
    model_options = {
        "in_channels": int(config["dataset"]["input_channels"]),
        "num_classes": int(config["dataset"]["num_classes"]),
        "dropout": float(config["models"][model_name]["dropout"]),
    }
    model = CustomCNN(**model_options) if model_name == "custom_cnn" else MobileNetV3Small(**model_options)
    checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
    if checkpoint.get("model_name") != model_name or int(checkpoint.get("resolution", -1)) != resolution:
        raise ValueError(f"Checkpoint identity does not match {MODEL_NAMES[model_name]} at {resolution} × {resolution}.")
    model.load_state_dict(checkpoint["model_state_dict"], strict=True)
    model.eval()
    return model


def _read_uploaded_image(stream: BinaryIO, filename: str) -> Image.Image:
    suffix = Path(filename).suffix.lower()
    if suffix not in {".png", ".jpg", ".jpeg"}:
        raise ValueError("Only PNG and JPG/JPEG image files are supported.")
    try:
        stream.seek(0)
        with Image.open(stream) as check:
            if check.format not in {"PNG", "JPEG"}:
                raise ValueError("The file contents are not a valid PNG or JPEG image.")
            if (suffix == ".png") != (check.format == "PNG"):
                raise ValueError("The file extension does not match its PNG/JPEG image format.")
            width, height = check.size
            if width < 1 or height < 1 or width > MAX_IMAGE_EDGE or height > MAX_IMAGE_EDGE or width * height > MAX_IMAGE_PIXELS:
                raise ValueError("Image dimensions are too large. Use an image no larger than 8192 pixels per side and 40 megapixels total.")
            check.verify()
        stream.seek(0)
        with Image.open(stream) as source:
            image = ImageOps.exif_transpose(source).convert("L")
            image.load()
            return image
    except ValueError:
        raise
    except (UnidentifiedImageError, OSError, SyntaxError) as exc:
        raise ValueError("Could not read the uploaded image. Choose a valid PNG or JPG/JPEG file.") from exc


def _predict_one(image: Image.Image, model_name: str, resolution: int) -> dict:
    checkpoint_name = f"{model_name}_size{resolution}_seed42.pt"
    try:
        model = _load_model(model_name, resolution)
    except FileNotFoundError as exc:
        return {"model": MODEL_NAMES[model_name], "model_key": model_name, "resolution": resolution, "status": str(exc), "ok": False}

    # Training/evaluation use grayscale ToTensor() to scale uint8 pixels to [0,1].
    # The upload path adds explicit bilinear, antialiased sizing to the checkpoint's
    # native dimensions because arbitrary uploaded images do not have MedMNIST sizing.
    transform = transforms.Compose([
        transforms.Grayscale(num_output_channels=1),
        transforms.Resize((resolution, resolution), interpolation=InterpolationMode.BILINEAR, antialias=True),
        transforms.ToTensor(),
    ])
    try:
        tensor = transform(image).unsqueeze(0).to(dtype=torch.float32)
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        model = model.to(device)
        tensor = tensor.to(device)
        with torch.inference_mode():
            logits = model(tensor)
            if tuple(logits.shape) != (1, 2):
                raise ValueError(f"Unexpected model output shape {tuple(logits.shape)}; expected (1, 2).")
            probabilities = torch.softmax(logits, dim=1)[0]
            predicted_class = int(torch.argmax(probabilities).item())
            normal_probability = float(probabilities[0].item())
            pneumonia_probability = float(probabilities[1].item())
        del model
        if not torch.isfinite(torch.tensor([normal_probability, pneumonia_probability])).all():
            raise ValueError("The model returned non-finite confidence scores.")
        label = "Pneumonia" if predicted_class == 1 else "Normal"
        return {
            "model": MODEL_NAMES[model_name],
            "model_key": model_name,
            "resolution": resolution,
            "checkpoint": checkpoint_name,
            "label": label,
            "confidence": max(normal_probability, pneumonia_probability),
            "normal_probability": normal_probability,
            "pneumonia_probability": pneumonia_probability,
            "status": "Complete",
            "ok": True,
        }
    except Exception as exc:
        return {"model": MODEL_NAMES[model_name], "model_key": model_name, "resolution": resolution, "status": f"Inference failed: {exc}", "ok": False}


def predict_uploaded_image(stream: BinaryIO, filename: str, choice: str, resolution: str) -> list[dict]:
    image = _read_uploaded_image(stream, filename)
    if choice == "all":
        configurations = [(model_name, size) for model_name in MODEL_NAMES for size in RESOLUTIONS]
    elif choice in MODEL_NAMES and resolution in {str(size) for size in RESOLUTIONS}:
        configurations = [(choice, int(resolution))]
    else:
        raise ValueError("Choose a supported model and resolution.")
    return [_predict_one(image, model_name, size) for model_name, size in configurations]
