"""Stage 10: save paired per-image clean and corrupted predictions."""

from __future__ import annotations

import csv
import json
import platform
import sys
from pathlib import Path
from typing import Any

import numpy as np
import torch

from src.corruptions import (
    CORRUPTION_NAMES,
    DEFAULT_CORRUPTION_CONFIG,
    apply_corruption,
    load_corruption_config,
    per_image_seed,
)
from src.data import EXPECTED_SPLIT_COUNTS, make_test_loader
from src.evaluate import calculate_test_metrics
from src.evaluate_robustness import checkpoint_path, load_models_for_resolution
from src.train import (
    DEFAULT_CONFIG,
    PROJECT_ROOT,
    SUPPORTED_MODELS,
    SUPPORTED_RESOLUTIONS,
    load_config,
)


DEFAULT_OUTPUT_DIR = PROJECT_ROOT / "results" / "stage10_per_image_predictions" / "extraction"
CLEAN_REFERENCE = PROJECT_ROOT / "results" / "test_evaluation" / "baseline_test_evaluation" / "test_metrics.csv"
CORRUPTION_REFERENCE = PROJECT_ROOT / "results" / "corruption_robustness" / "full_evaluation" / "corruption_metrics.csv"
METRIC_FIELDS = (
    "accuracy",
    "balanced_accuracy",
    "precision_pneumonia",
    "recall_sensitivity_pneumonia",
    "specificity_normal",
    "f1_score_pneumonia",
    "roc_auc_pneumonia_probability",
)
PREDICTION_FIELDS = (
    "model",
    "resolution",
    "condition",
    "corruption",
    "severity",
    "image_index",
    "true_label",
    "predicted_class",
    "probability_class_0",
    "probability_class_1",
    "corruption_seed",
)
AGGREGATE_FIELDS = (
    "model",
    "resolution",
    "condition",
    "corruption",
    "severity",
    "test_samples",
    *METRIC_FIELDS,
)
COMPARISON_FIELDS = (
    "model",
    "resolution",
    "condition",
    "corruption",
    "severity",
    "metric",
    "reference_value",
    "recomputed_value",
    "absolute_difference",
    "within_tolerance",
)


def _read_csv(path: Path) -> list[dict[str, str]]:
    if not path.is_file():
        raise FileNotFoundError(f"Required comparison file is missing: {path}")
    with path.open(newline="", encoding="utf-8") as file:
        return list(csv.DictReader(file))


def _condition_key(row: dict[str, Any]) -> tuple[str, int, str, int]:
    return row["model"], int(row["resolution"]), row["corruption"], int(row["severity"])


def _expected_conditions() -> list[tuple[str, int, str, int]]:
    return [
        (model, resolution, "clean", 0)
        for model in SUPPORTED_MODELS
        for resolution in SUPPORTED_RESOLUTIONS
    ] + [
        (model, resolution, corruption, severity)
        for model in SUPPORTED_MODELS
        for resolution in SUPPORTED_RESOLUTIONS
        for corruption in CORRUPTION_NAMES
        for severity in range(1, 6)
    ]


def _preflight(
    baseline_config: dict[str, Any],
    output_dir: Path,
) -> tuple[dict[tuple[str, int], Path], list[dict[str, str]], list[dict[str, str]]]:
    if output_dir.exists():
        raise FileExistsError(
            f"Stage 10 output directory already exists; refusing to overwrite: {output_dir}"
        )
    checkpoints = {
        (model, resolution): checkpoint_path(model, resolution, baseline_config)
        for model in SUPPORTED_MODELS
        for resolution in SUPPORTED_RESOLUTIONS
    }
    missing = [str(path) for path in checkpoints.values() if not path.is_file()]
    if missing:
        raise FileNotFoundError("Missing required baseline checkpoint(s):\n" + "\n".join(missing))
    clean_reference = _read_csv(CLEAN_REFERENCE)
    corruption_reference = _read_csv(CORRUPTION_REFERENCE)
    expected_clean = {(model, resolution) for model in SUPPORTED_MODELS for resolution in SUPPORTED_RESOLUTIONS}
    found_clean = {(row["model"], int(row["resolution"])) for row in clean_reference}
    if len(clean_reference) != 6 or found_clean != expected_clean:
        raise ValueError("Clean reference must contain exactly the six baseline model-resolution rows.")
    expected_corruptions = {
        (model, resolution, corruption, severity)
        for model in SUPPORTED_MODELS
        for resolution in SUPPORTED_RESOLUTIONS
        for corruption in CORRUPTION_NAMES
        for severity in range(1, 6)
    }
    found_corruptions = {_condition_key(row) for row in corruption_reference}
    if len(corruption_reference) != 120 or found_corruptions != expected_corruptions:
        raise ValueError("Corruption reference must contain exactly the 120 expected conditions.")
    for row in (*clean_reference, *corruption_reference):
        if int(row["test_samples"]) != EXPECTED_SPLIT_COUNTS["test"]:
            raise ValueError(f"Reference row has an unexpected test count: {row}")
    return checkpoints, clean_reference, corruption_reference


def _load_test_images(resolution: int, batch_size: int) -> tuple[list[torch.Tensor], list[int]]:
    """Read a native official split once in its stable, unshuffled array order."""
    loader = make_test_loader(resolution, batch_size=batch_size, num_workers=0)
    images: list[torch.Tensor] = []
    labels: list[int] = []
    for batch_images, batch_labels in loader:
        images.extend(image.detach().cpu().to(dtype=torch.float32) for image in batch_images)
        labels.extend(int(value) for value in batch_labels.reshape(-1).tolist())
    expected = EXPECTED_SPLIT_COUNTS["test"]
    if len(images) != expected or len(labels) != expected:
        raise ValueError(f"Expected {expected} test images at {resolution}, got {len(images)}.")
    if any(label not in (0, 1) for label in labels):
        raise ValueError(f"Unexpected class labels at resolution {resolution}: {sorted(set(labels))}")
    return images, labels


def _predict_condition(
    models: dict[str, torch.nn.Module],
    images: list[torch.Tensor],
    labels: list[int],
    resolution: int,
    corruption: str,
    severity: int,
    corruption_config: dict[str, Any],
    device: torch.device,
    batch_size: int,
) -> tuple[list[dict[str, Any]], dict[str, dict[str, float | None]]]:
    model_predictions: dict[str, list[int]] = {model: [] for model in models}
    model_probabilities: dict[str, list[float]] = {model: [] for model in models}
    records: list[dict[str, Any]] = []
    condition = "clean" if corruption == "clean" else f"{corruption}_s{severity}"
    base_seed = int(corruption_config["seed"])
    with torch.inference_mode():
        for start in range(0, len(images), batch_size):
            end = min(start + batch_size, len(images))
            batch_images: list[torch.Tensor] = []
            batch_seeds: list[int | str] = []
            for image_index in range(start, end):
                image = images[image_index]
                if corruption == "clean":
                    evaluated_image = image
                    image_seed: int | str = ""
                else:
                    image_seed = per_image_seed(base_seed, image_index, corruption, corruption_config)
                    evaluated_image = apply_corruption(
                        image, corruption, severity, image_seed, corruption_config
                    )
                batch_images.append(evaluated_image)
                batch_seeds.append(image_seed)
            batch = torch.stack(batch_images).to(device=device, dtype=torch.float32)
            for model_name, model in models.items():
                logits = model(batch)
                if tuple(logits.shape) != (end - start, 2) or not torch.isfinite(logits).all().item():
                    raise ValueError(f"Invalid logits from {model_name} at {resolution}, {condition}, images {start}:{end}.")
                probability_rows = torch.softmax(logits, dim=1).cpu().tolist()
                predicted_rows = logits.argmax(dim=1).cpu().tolist()
                for offset, (probabilities, predicted) in enumerate(zip(probability_rows, predicted_rows)):
                    image_index = start + offset
                    model_predictions[model_name].append(int(predicted))
                    model_probabilities[model_name].append(float(probabilities[1]))
                    records.append(
                        {
                            "model": model_name,
                            "resolution": resolution,
                            "condition": condition,
                            "corruption": corruption,
                            "severity": severity,
                            "image_index": image_index,
                            "true_label": labels[image_index],
                            "predicted_class": int(predicted),
                            "probability_class_0": float(probabilities[0]),
                            "probability_class_1": float(probabilities[1]),
                            "corruption_seed": batch_seeds[offset],
                        }
                    )
    aggregate: dict[str, dict[str, float | None]] = {}
    for model_name in models:
        metrics, _, _, _ = calculate_test_metrics(
            labels, model_predictions[model_name], model_probabilities[model_name]
        )
        aggregate[model_name] = metrics
    return records, aggregate


def _write_csv(path: Path, fields: tuple[str, ...], rows: list[dict[str, Any]]) -> None:
    with path.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)


def _validate_saved_predictions(
    path: Path, corruption_config: dict[str, Any]
) -> tuple[list[dict[str, str]], dict[str, Any]]:
    rows = _read_csv(path)
    expected_count = len(_expected_conditions()) * EXPECTED_SPLIT_COUNTS["test"]
    if len(rows) != expected_count:
        raise ValueError(f"Expected {expected_count} prediction rows, found {len(rows)}.")
    keys: set[tuple[str, int, str, int, int]] = set()
    label_by_resolution_index: dict[tuple[int, int], int] = {}
    for row in rows:
        expected_blank_fields = {"corruption_seed"} if row["corruption"] == "clean" else set()
        missing_fields = [
            field for field in PREDICTION_FIELDS
            if field not in expected_blank_fields and not row.get(field, "").strip()
        ]
        if missing_fields:
            raise ValueError(f"Missing prediction values for {missing_fields}: {row}")
        key = (row["model"], int(row["resolution"]), row["corruption"], int(row["severity"]), int(row["image_index"]))
        if key in keys:
            raise ValueError(f"Duplicate image-condition key: {key}")
        keys.add(key)
        index = int(row["image_index"])
        if not 0 <= index < EXPECTED_SPLIT_COUNTS["test"]:
            raise ValueError(f"Out-of-range official test image index: {index}")
        label = int(row["true_label"])
        predicted = int(row["predicted_class"])
        if label not in (0, 1) or predicted not in (0, 1):
            raise ValueError(f"Invalid class value in row: {row}")
        label_key = (int(row["resolution"]), index)
        previous = label_by_resolution_index.setdefault(label_key, label)
        if previous != label:
            raise ValueError(f"Ground-truth label changed within resolution/index {label_key}.")
        p0, p1 = float(row["probability_class_0"]), float(row["probability_class_1"])
        if not np.isfinite([p0, p1]).all() or not (0 <= p0 <= 1 and 0 <= p1 <= 1):
            raise ValueError(f"Invalid class probabilities in row: {row}")
        if not np.isclose(p0 + p1, 1.0, rtol=0, atol=1e-6):
            raise ValueError(f"Class probabilities do not sum to one in row: {row}")
        if predicted != int(p1 > p0):
            raise ValueError(f"Predicted class disagrees with saved class probabilities: {row}")
        if row["corruption"] == "clean":
            if row["condition"] != "clean" or int(row["severity"]) != 0 or row["corruption_seed"]:
                raise ValueError(f"Invalid clean-condition metadata: {row}")
        else:
            if row["condition"] != f"{row['corruption']}_s{int(row['severity'])}":
                raise ValueError(f"Condition name disagrees with corruption metadata: {row}")
            expected_seed = per_image_seed(
                int(corruption_config["seed"]),
                index,
                row["corruption"],
                corruption_config,
            )
            if int(row["corruption_seed"]) != expected_seed:
                raise ValueError(f"Corruption seed disagrees with configured formula: {row}")
    expected_keys = {
        (model, resolution, corruption, severity, image_index)
        for model, resolution, corruption, severity in _expected_conditions()
        for image_index in range(EXPECTED_SPLIT_COUNTS["test"])
    }
    if keys != expected_keys:
        raise ValueError(f"Prediction key coverage mismatch: missing={len(expected_keys-keys)}, extra={len(keys-expected_keys)}")
    return rows, {
        "prediction_rows": len(rows),
        "condition_count": len(_expected_conditions()),
        "images_per_condition": EXPECTED_SPLIT_COUNTS["test"],
        "duplicate_image_condition_keys": 0,
        "missing_values": 0,
        "probability_rows_valid": len(rows),
        "class_label_index_pairs": len(label_by_resolution_index),
    }


def _recompute_aggregates(rows: list[dict[str, str]]) -> list[dict[str, Any]]:
    grouped: dict[tuple[str, int, str, int], list[dict[str, str]]] = {}
    for row in rows:
        grouped.setdefault(_condition_key(row), []).append(row)
    aggregates = []
    for key in _expected_conditions():
        condition_rows = grouped[key]
        if len(condition_rows) != EXPECTED_SPLIT_COUNTS["test"]:
            raise ValueError(f"Condition {key} has {len(condition_rows)} rows instead of 624.")
        labels = [int(row["true_label"]) for row in condition_rows]
        predictions = [int(row["predicted_class"]) for row in condition_rows]
        probabilities = [float(row["probability_class_1"]) for row in condition_rows]
        metrics, _, _, _ = calculate_test_metrics(labels, predictions, probabilities)
        corruption = key[2]
        aggregates.append(
            {
                "model": key[0],
                "resolution": key[1],
                "condition": "clean" if corruption == "clean" else f"{corruption}_s{key[3]}",
                "corruption": corruption,
                "severity": key[3],
                "test_samples": len(condition_rows),
                **metrics,
            }
        )
    return aggregates


def _compare_aggregates(
    aggregates: list[dict[str, Any]],
    clean_reference: list[dict[str, str]],
    corruption_reference: list[dict[str, str]],
    tolerance: float = 1e-12,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    references: dict[tuple[str, int, str, int], dict[str, str]] = {
        (row["model"], int(row["resolution"]), "clean", 0): row for row in clean_reference
    }
    references.update({_condition_key(row): row for row in corruption_reference})
    comparisons = []
    maximum_difference = 0.0
    failures = []
    for aggregate in aggregates:
        key = _condition_key(aggregate)
        reference = references[key]
        for metric in METRIC_FIELDS:
            expected = float(reference[metric])
            actual = float(aggregate[metric])
            difference = abs(actual - expected)
            maximum_difference = max(maximum_difference, difference)
            passed = difference <= tolerance
            if not passed:
                failures.append({"key": key, "metric": metric, "difference": difference})
            comparisons.append(
                {
                    "model": key[0],
                    "resolution": key[1],
                    "condition": aggregate["condition"],
                    "corruption": key[2],
                    "severity": key[3],
                    "metric": metric,
                    "reference_value": expected,
                    "recomputed_value": actual,
                    "absolute_difference": difference,
                    "within_tolerance": passed,
                }
            )
    return comparisons, {
        "reference_rows_compared": len(aggregates),
        "metrics_compared": len(comparisons),
        "absolute_tolerance": tolerance,
        "maximum_absolute_difference": maximum_difference,
        "mismatches": failures,
    }


def run_extraction(
    baseline_config_path: Path = DEFAULT_CONFIG,
    corruption_config_path: Path = DEFAULT_CORRUPTION_CONFIG,
    output_dir: Path = DEFAULT_OUTPUT_DIR,
) -> dict[str, Path]:
    """Extract all 78,624 records, validate them, and compare aggregates."""
    baseline_config = load_config(baseline_config_path)
    corruption_config = load_corruption_config(corruption_config_path)
    checkpoint_paths, clean_reference, corruption_reference = _preflight(baseline_config, output_dir)
    device = torch.device("cpu")
    batch_size = int(baseline_config["training"]["batch_size"])
    output_dir.mkdir(parents=True)

    records: list[dict[str, Any]] = []
    canonical_labels: list[int] | None = None
    for resolution in SUPPORTED_RESOLUTIONS:
        images, labels = _load_test_images(resolution, batch_size)
        if canonical_labels is None:
            canonical_labels = labels
        elif labels != canonical_labels:
            raise ValueError(
                f"Official test labels or ordering differ at resolution {resolution}; "
                "cannot preserve cross-resolution image pairing."
            )
        models = load_models_for_resolution(resolution, baseline_config, device)
        # Checkpoint paths are preflighted explicitly above and match the loader's standard naming.
        if any(not checkpoint_paths[(model, resolution)].is_file() for model in models):
            raise FileNotFoundError(f"A checkpoint disappeared during extraction at {resolution}.")
        for corruption, severity in [("clean", 0)] + [
            (name, level) for name in CORRUPTION_NAMES for level in range(1, 6)
        ]:
            condition_records, _ = _predict_condition(
                models,
                images,
                labels,
                resolution,
                corruption,
                severity,
                corruption_config,
                device,
                batch_size,
            )
            records.extend(condition_records)

    predictions_path = output_dir / "predictions.csv"
    _write_csv(predictions_path, PREDICTION_FIELDS, records)
    saved_rows, validation = _validate_saved_predictions(predictions_path, corruption_config)
    aggregates = _recompute_aggregates(saved_rows)
    aggregate_path = output_dir / "aggregate_metrics.csv"
    _write_csv(aggregate_path, AGGREGATE_FIELDS, aggregates)
    comparisons, comparison_summary = _compare_aggregates(
        aggregates, clean_reference, corruption_reference
    )
    comparison_path = output_dir / "reference_metric_comparison.csv"
    _write_csv(comparison_path, COMPARISON_FIELDS, comparisons)
    if comparison_summary["mismatches"]:
        raise ValueError(
            "Recomputed Stage 10 aggregate metrics do not match Stage 7/8 references: "
            f"{comparison_summary['mismatches'][:10]}"
        )

    metadata = {
        "stage": 10,
        "status": "complete",
        "device": str(device),
        "test_split": "official PneumoniaMNIST test split",
        "class_mapping": {"0": "normal", "1": "pneumonia"},
        "official_test_image_count": EXPECTED_SPLIT_COUNTS["test"],
        "image_index_definition": "zero-based position in each official MedMNIST test split; DataLoader shuffle=False",
        "models": list(SUPPORTED_MODELS),
        "resolutions": list(SUPPORTED_RESOLUTIONS),
        "conditions": {"clean": 1, "corruptions": list(CORRUPTION_NAMES), "severities": [1, 2, 3, 4, 5]},
        "prediction_seed": "No stochastic inference; models are in eval mode and inference uses torch.inference_mode().",
        "corruption_seed": {
            "base_seed": int(corruption_config["seed"]),
            "formula": corruption_config["determinism"]["per_image_seed_formula"],
            "corruption_ids": corruption_config["determinism"]["corruption_ids"],
            "severity_in_seed": False,
        },
        "baseline_config": str(baseline_config_path),
        "corruption_config": str(corruption_config_path),
        "corruption_configuration": corruption_config,
        "checkpoint_paths": {f"{model}_{resolution}": str(path) for (model, resolution), path in checkpoint_paths.items()},
        "reference_files": {"clean": str(CLEAN_REFERENCE), "corrupted": str(CORRUPTION_REFERENCE)},
        "software": {"python": sys.version.split()[0], "pytorch": str(torch.__version__), "numpy": str(np.__version__), "platform": platform.platform()},
        "outputs": {"predictions": predictions_path.name, "aggregates": aggregate_path.name, "comparison": comparison_path.name},
        "validation": validation,
        "aggregate_comparison": comparison_summary,
    }
    metadata_path = output_dir / "metadata.json"
    metadata_path.write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    return {
        "predictions": predictions_path,
        "aggregates": aggregate_path,
        "comparison": comparison_path,
        "metadata": metadata_path,
    }
