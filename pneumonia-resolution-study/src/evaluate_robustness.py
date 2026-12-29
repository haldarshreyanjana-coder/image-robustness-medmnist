"""Checkpoint-only smoke and full corruption robustness evaluation."""

from __future__ import annotations

import csv
import json
import platform
import sys
from pathlib import Path
from typing import Any

import medmnist
import numpy as np
import sklearn
import torch
import torchvision
from PIL import Image, ImageDraw

from src.corruptions import (
    CORRUPTION_NAMES,
    DEFAULT_CORRUPTION_CONFIG,
    apply_corruption,
    load_corruption_config,
    parameters_for_size,
    per_image_seed,
)
from src.data import make_test_loader
from src.evaluate import calculate_test_metrics
from src.train import PROJECT_ROOT, SUPPORTED_MODELS, SUPPORTED_RESOLUTIONS, create_model, load_config


ROBUSTNESS_ROOT = PROJECT_ROOT / "results" / "corruption_robustness"
SMOKE_OUTPUT_DIR = ROBUSTNESS_ROOT / "smoke_test"
FULL_OUTPUT_DIR = ROBUSTNESS_ROOT / "full_evaluation"


def checkpoint_path(model_name: str, resolution: int, baseline_config: dict[str, Any]) -> Path:
    seed = int(baseline_config["training"]["seed"])
    return (
        PROJECT_ROOT
        / baseline_config["outputs"]["checkpoints"]
        / "baseline"
        / model_name
        / f"{model_name}_size{resolution}_seed{seed}.pt"
    )


def load_models_for_resolution(
    resolution: int, baseline_config: dict[str, Any], device: torch.device
) -> dict[str, torch.nn.Module]:
    """Load both immutable best checkpoints for one native resolution."""
    models: dict[str, torch.nn.Module] = {}
    for model_name in SUPPORTED_MODELS:
        path = checkpoint_path(model_name, resolution, baseline_config)
        if not path.is_file():
            raise FileNotFoundError(f"Required baseline checkpoint is missing: {path}")
        checkpoint = torch.load(path, map_location=device, weights_only=False)
        if checkpoint.get("model_name") != model_name or checkpoint.get("resolution") != resolution:
            raise ValueError(f"Checkpoint metadata does not match {model_name} at {resolution}: {path}")
        model = create_model(model_name, baseline_config).to(device)
        model.load_state_dict(checkpoint["model_state_dict"], strict=True)
        model.eval()
        models[model_name] = model
    return models


def _evaluate_models_on_loader(
    models: dict[str, torch.nn.Module],
    resolution: int,
    loader,
    corruption: str,
    severity: int,
    corruption_config: dict[str, Any],
    device: torch.device,
    sample_limit: int | None = None,
) -> dict[str, dict[str, Any]]:
    """Iterate one test loader once and feed identical corrupted batches to both models."""
    targets_by_model = {name: [] for name in models}
    predictions_by_model = {name: [] for name in models}
    probabilities_by_model = {name: [] for name in models}
    sample_index = 0
    base_seed = int(corruption_config["seed"])

    with torch.inference_mode():
        for images, labels in loader:
            original_labels = labels.reshape(-1).to(dtype=torch.long)
            if torch.any(original_labels < 0) or torch.any(original_labels > 1):
                raise ValueError("Test labels must retain the official mapping 0=normal, 1=pneumonia.")
            take = images.shape[0]
            if sample_limit is not None:
                take = min(take, sample_limit - sample_index)
                if take <= 0:
                    break
            images = images[:take].to(dtype=torch.float32, device="cpu")
            batch_labels = original_labels[:take].cpu()
            labels_before_corruption = batch_labels.clone()

            corrupted_images = []
            for offset, image in enumerate(images):
                index = sample_index + offset
                seed = per_image_seed(base_seed, index, corruption, corruption_config)
                corrupted_images.append(
                    apply_corruption(image, corruption, severity, seed, corruption_config)
                )
            batch = torch.stack(corrupted_images).to(device)
            if not torch.equal(batch_labels, labels_before_corruption):
                raise AssertionError("Corruption handling changed test labels.")
            sample_index += take

            for model_name, model in models.items():
                logits = model(batch)
                if tuple(logits.shape) != (take, 2):
                    raise ValueError(
                        f"{model_name} at {resolution} returned {tuple(logits.shape)}; expected ({take}, 2)."
                    )
                if not torch.isfinite(logits).all().item():
                    raise ValueError(f"Non-finite logits from {model_name} at {resolution}.")
                probabilities = torch.softmax(logits, dim=1)[:, 1]
                targets_by_model[model_name].extend(int(v) for v in batch_labels.tolist())
                predictions_by_model[model_name].extend(
                    int(v) for v in logits.argmax(dim=1).cpu().tolist()
                )
                probabilities_by_model[model_name].extend(
                    float(v) for v in probabilities.cpu().tolist()
                )
            if sample_limit is not None and sample_index >= sample_limit:
                break

    if sample_index == 0:
        raise ValueError("The test loader yielded no images.")
    results = {}
    for model_name in models:
        metrics, confusion, report, _ = calculate_test_metrics(
            targets_by_model[model_name],
            predictions_by_model[model_name],
            probabilities_by_model[model_name],
        )
        results[model_name] = {
            "test_samples": sample_index,
            "metrics": metrics,
            "confusion_matrix": confusion,
            "classification_report": report,
        }
    return results


def verify_corruption_implementations(
    corruption_config: dict[str, Any], test_image: torch.Tensor
) -> dict[str, list[float]]:
    """Check range, shape, determinism, clean identity, and increasing severity."""
    clean = test_image.clone()
    if not torch.equal(apply_corruption(clean, "clean", 0, 0, corruption_config), clean):
        raise AssertionError("Clean reference changed the image.")

    # A broad bright stripe makes stronger blur progressively measurable.
    # A checkerboard is a poor probe here: even the mildest configured blur
    # removes nearly all of its high-frequency contrast, leaving only rounding
    # noise to compare across the larger blur severities.
    height, width = clean.shape[-2:]
    stripe = torch.zeros((1, height, width), dtype=clean.dtype)
    stripe_start = width * 3 // 8
    stripe_end = width * 5 // 8
    stripe[:, :, stripe_start:stripe_end] = 1.0
    distortion_by_corruption: dict[str, list[float]] = {}
    for corruption in CORRUPTION_NAMES:
        distortions = []
        for severity in range(1, 6):
            seed = per_image_seed(int(corruption_config["seed"]), 7, corruption, corruption_config)
            first = apply_corruption(stripe, corruption, severity, seed, corruption_config)
            repeated = apply_corruption(stripe, corruption, severity, seed, corruption_config)
            if not torch.equal(first, repeated):
                raise AssertionError(f"{corruption} severity {severity} is not deterministic.")
            if first.shape != stripe.shape:
                raise AssertionError(f"{corruption} changed image dimensions.")
            if not torch.isfinite(first).all() or first.min().item() < 0 or first.max().item() > 1:
                raise AssertionError(f"{corruption} output is outside [0,1].")
            distortions.append(float((first - stripe).abs().mean().item()))
        if any(right <= left for left, right in zip(distortions, distortions[1:])):
            raise AssertionError(f"{corruption} did not increase monotonically on verification pattern: {distortions}")
        distortion_by_corruption[corruption] = distortions

    # Exercise every corruption on a real official test image too.
    for corruption in CORRUPTION_NAMES:
        for severity in range(1, 6):
            seed = per_image_seed(int(corruption_config["seed"]), 0, corruption, corruption_config)
            result = apply_corruption(clean, corruption, severity, seed, corruption_config)
            if result.shape != clean.shape or result.min().item() < 0 or result.max().item() > 1:
                raise AssertionError(f"Invalid real-image result for {corruption} severity {severity}.")
    return distortion_by_corruption


def save_visual_grid(
    image: torch.Tensor, output_path: Path, corruption_config: dict[str, Any]
) -> None:
    """Save clean plus severity 1–5 for each corruption in a compact PNG grid."""
    image_width = image.shape[-1]
    tile_size = image_width
    label_height = 34
    margin = 8
    columns = 6
    rows = len(CORRUPTION_NAMES)
    row_label_width = 150
    canvas = Image.new(
        "RGB",
        (row_label_width + columns * (tile_size + margin) + margin,
         margin + rows * (tile_size + label_height + margin)),
        color="white",
    )
    draw = ImageDraw.Draw(canvas)
    column_labels = ["clean", "sev 1", "sev 2", "sev 3", "sev 4", "sev 5"]
    for row, corruption in enumerate(CORRUPTION_NAMES):
        y = margin + row * (tile_size + label_height + margin)
        draw.text((margin, y + 6), corruption, fill="black")
        tile_y = y + label_height
        for col in range(columns):
            x = row_label_width + col * (tile_size + margin)
            draw.text((x, y), column_labels[col], fill="black")
            if col == 0:
                shown = image
            else:
                severity = col
                seed = per_image_seed(
                    int(corruption_config["seed"]), 0, corruption, corruption_config
                )
                shown = apply_corruption(image, corruption, severity, seed, corruption_config)
            pixels = (shown[0].clamp(0, 1).mul(255).round().byte().numpy())
            tile = Image.fromarray(pixels, mode="L").convert("RGB")
            canvas.paste(tile, (x, tile_y))
    output_path.parent.mkdir(parents=True, exist_ok=True)
    canvas.save(output_path)


def _write_metadata(
    output_path: Path,
    baseline_config: dict[str, Any],
    corruption_config: dict[str, Any],
    device: torch.device,
    mode: str,
    evaluated_conditions: list[dict[str, Any]],
) -> None:
    metadata = {
        "mode": mode,
        "status": "complete",
        "device": str(device),
        "seed": corruption_config["seed"],
        "corruption_configuration": corruption_config,
        "baseline_training_configuration": baseline_config["training"],
        "software_versions": {
            "python": sys.version.split()[0],
            "pytorch": str(torch.__version__),
            "torchvision": str(torchvision.__version__),
            "medmnist": str(medmnist.__version__),
            "numpy": str(np.__version__),
            "scikit_learn": str(sklearn.__version__),
        },
        "operating_system": {
            "system": platform.system(),
            "release": platform.release(),
            "platform": platform.platform(),
        },
        "checkpoints": {
            f"{model}_{resolution}": str(checkpoint_path(model, resolution, baseline_config))
            for model in SUPPORTED_MODELS
            for resolution in SUPPORTED_RESOLUTIONS
        },
        "evaluated_conditions": evaluated_conditions,
        "test_only": True,
        "model_weights_modified": False,
    }
    output_path.write_text(json.dumps(metadata, indent=2), encoding="utf-8")


def run_smoke_test(
    baseline_config_path: Path,
    corruption_config_path: Path,
    output_dir: Path = SMOKE_OUTPUT_DIR,
) -> dict[str, Any]:
    """Load all six checkpoints, check corruptions, and score 32 test images per model."""
    if output_dir.exists():
        raise FileExistsError(f"Smoke output already exists; refusing to overwrite: {output_dir}")
    baseline_config = load_config(baseline_config_path)
    corruption_config = load_corruption_config(corruption_config_path)
    device = torch.device("cpu")

    output_dir.mkdir(parents=True)
    example_dir = output_dir / "examples"
    example_dir.mkdir()
    (output_dir / "corruptions_config.json").write_text(
        json.dumps(corruption_config, indent=2), encoding="utf-8"
    )
    log_path = output_dir / "evaluation.log"
    with log_path.open("w", encoding="utf-8") as log_file:
        log_file.write("Stage 8 corruption robustness smoke test; no training performed.\n")

    # All six checkpoint files and state dictionaries are checked before a test forward pass.
    for resolution in SUPPORTED_RESOLUTIONS:
        models = load_models_for_resolution(resolution, baseline_config, device)
        with log_path.open("a", encoding="utf-8") as log_file:
            for model_name in models:
                log_file.write(f"Loaded {model_name} checkpoint at {resolution}x{resolution}.\n")

    visual_loader = make_test_loader(128, batch_size=1, num_workers=0)
    visual_image, visual_label = next(iter(visual_loader))
    if visual_label.reshape(-1).numel() != 1:
        raise AssertionError("Unexpected label shape in visual example.")
    verify_values = verify_corruption_implementations(corruption_config, visual_image[0])
    save_visual_grid(
        visual_image[0], example_dir / "clean_and_corruption_severities_128.png", corruption_config
    )

    rows = []
    smoke_corruption = "gaussian_noise"
    smoke_severity = 1
    for resolution in SUPPORTED_RESOLUTIONS:
        models = load_models_for_resolution(resolution, baseline_config, device)
        loader = make_test_loader(
            resolution,
            batch_size=int(baseline_config["training"]["batch_size"]),
            num_workers=0,
        )
        result_by_model = _evaluate_models_on_loader(
            models,
            resolution,
            loader,
            smoke_corruption,
            smoke_severity,
            corruption_config,
            device,
            sample_limit=int(baseline_config["training"]["batch_size"]),
        )
        for model_name, result in result_by_model.items():
            rows.append(
                {
                    "model": model_name,
                    "resolution": resolution,
                    "corruption": smoke_corruption,
                    "severity": smoke_severity,
                    "test_samples": result["test_samples"],
                    **result["metrics"],
                }
            )
    csv_path = output_dir / "smoke_metrics.csv"
    with csv_path.open("w", newline="", encoding="utf-8") as csv_file:
        writer = csv.DictWriter(csv_file, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    metadata_path = output_dir / "experiment_metadata.json"
    _write_metadata(
        metadata_path,
        baseline_config,
        corruption_config,
        device,
        "smoke_test",
        [{"corruption": smoke_corruption, "severity": smoke_severity, "models": 6, "samples_per_model": 32}],
    )
    with log_path.open("a", encoding="utf-8") as log_file:
        log_file.write("Verified all six checkpoints, corruption invariants, and six 32-image smoke evaluations.\n")
        log_file.write("Distortion by severity on verification pattern: {}\n".format(verify_values))
    return {
        "rows": rows,
        "checkpoint_count": 6,
        "metrics_path": csv_path,
        "metadata_path": metadata_path,
        "log_path": log_path,
        "visual_path": example_dir / "clean_and_corruption_severities_128.png",
        "distortion_by_corruption": verify_values,
    }


def run_full_evaluation(
    baseline_config_path: Path,
    corruption_config_path: Path,
    output_dir: Path = FULL_OUTPUT_DIR,
) -> Path:
    """Run the 120 model/corruption/severity conditions after explicit approval."""
    if output_dir.exists():
        raise FileExistsError(f"Full-evaluation output already exists; refusing to overwrite: {output_dir}")
    baseline_config = load_config(baseline_config_path)
    corruption_config = load_corruption_config(corruption_config_path)
    device = torch.device("cpu")
    # Fail before creating output or reading any test sample if a checkpoint is absent.
    for model_name in SUPPORTED_MODELS:
        for resolution in SUPPORTED_RESOLUTIONS:
            path = checkpoint_path(model_name, resolution, baseline_config)
            if not path.is_file():
                raise FileNotFoundError(f"Required checkpoint is missing: {path}")
    output_dir.mkdir(parents=True)
    examples_dir = output_dir / "examples"
    examples_dir.mkdir()
    csv_path = output_dir / "corruption_metrics.csv"
    log_path = output_dir / "evaluation.log"
    with log_path.open("w", encoding="utf-8") as log_file:
        log_file.write("Full Stage 8 corruption evaluation started. No training is performed.\n")
    (output_dir / "corruptions_config.json").write_text(
        json.dumps(corruption_config, indent=2), encoding="utf-8"
    )

    fields = [
        "model", "resolution", "corruption", "severity", "test_samples",
        "accuracy", "balanced_accuracy", "precision_pneumonia",
        "recall_sensitivity_pneumonia", "specificity_normal", "f1_score_pneumonia",
        "roc_auc_pneumonia_probability",
    ]
    evaluated_conditions: list[dict[str, Any]] = []
    with csv_path.open("w", newline="", encoding="utf-8") as csv_file:
        writer = csv.DictWriter(csv_file, fieldnames=fields)
        writer.writeheader()
        for resolution in SUPPORTED_RESOLUTIONS:
            models = load_models_for_resolution(resolution, baseline_config, device)
            visual_loader = make_test_loader(resolution, batch_size=1, num_workers=0)
            visual_image, _visual_label = next(iter(visual_loader))
            save_visual_grid(
                visual_image[0],
                examples_dir / f"clean_and_corruption_severities_{resolution}.png",
                corruption_config,
            )
            for corruption in CORRUPTION_NAMES:
                for severity in range(1, 6):
                    loader = make_test_loader(
                        resolution,
                        batch_size=int(baseline_config["training"]["batch_size"]),
                        num_workers=int(baseline_config["training"]["num_workers"]),
                    )
                    metrics_by_model = _evaluate_models_on_loader(
                        models,
                        resolution,
                        loader,
                        corruption,
                        severity,
                        corruption_config,
                        device,
                    )
                    for model_name, result in metrics_by_model.items():
                        row = {
                            "model": model_name,
                            "resolution": resolution,
                            "corruption": corruption,
                            "severity": severity,
                            "test_samples": result["test_samples"],
                            **result["metrics"],
                        }
                        writer.writerow(row)
                        csv_file.flush()
                        evaluated_conditions.append(
                            {"model": model_name, "resolution": resolution, "corruption": corruption, "severity": severity}
                        )
                    with log_path.open("a", encoding="utf-8") as log_file:
                        log_file.write(
                            f"PASS {resolution} {corruption} severity {severity}; both models evaluated.\n"
                        )
            del models

    metadata_path = output_dir / "experiment_metadata.json"
    _write_metadata(
        metadata_path,
        baseline_config,
        corruption_config,
        device,
        "full_evaluation",
        evaluated_conditions,
    )
    with log_path.open("a", encoding="utf-8") as log_file:
        log_file.write("Full Stage 8 corruption evaluation completed: 120 model-condition rows.\n")
    return csv_path

