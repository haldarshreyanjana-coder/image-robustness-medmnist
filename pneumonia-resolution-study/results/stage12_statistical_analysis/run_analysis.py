#!/usr/bin/env python3
"""Paired, label-stratified bootstrap analysis of Stage 10 predictions."""

from __future__ import annotations

import csv
import itertools
import json
from pathlib import Path
from typing import Any

import numpy as np


ROOT = Path(__file__).resolve().parents[2]
STAGE12 = Path(__file__).resolve().parent
PREDICTIONS = ROOT / "results/stage10_per_image_predictions/extraction/predictions.csv"
AGGREGATES = ROOT / "results/stage10_per_image_predictions/extraction/aggregate_metrics.csv"
STAGE7 = ROOT / "results/stage11_reproducibility/stage7_clean/test_metrics.csv"
STAGE8 = ROOT / "results/stage11_reproducibility/stage8_corruptions/corruption_metrics.csv"
OUT = STAGE12 / "tables"

BOOTSTRAP_REPLICATES = 10_000
BOOTSTRAP_SEED = 20261230
VALIDATION_TOLERANCE = 1e-12
EXPECTED_IMAGES = 624
MODELS = ("custom_cnn", "mobilenet")
RESOLUTIONS = (28, 64, 128)
CORRUPTIONS = ("gaussian_noise", "gaussian_blur", "contrast_reduction", "speckle_noise")
METRICS = ("balanced_accuracy", "accuracy")
KEY_FIELDS = ("model", "resolution", "corruption", "severity")
PREDICTION_FIELDS = {
    "model", "resolution", "condition", "corruption", "severity", "image_index",
    "true_label", "predicted_class", "probability_class_0", "probability_class_1",
}


def read_csv(path: Path) -> list[dict[str, str]]:
    if not path.is_file():
        raise FileNotFoundError(path)
    with path.open(newline="", encoding="utf-8") as stream:
        return list(csv.DictReader(stream))


def key_of(row: dict[str, Any]) -> tuple[str, int, str, int]:
    return str(row["model"]), int(row["resolution"]), str(row["corruption"]), int(row["severity"])


def expected_conditions() -> list[tuple[str, int, str, int]]:
    clean = [(model, resolution, "clean", 0) for model in MODELS for resolution in RESOLUTIONS]
    corrupted = [
        (model, resolution, corruption, severity)
        for model in MODELS for resolution in RESOLUTIONS
        for corruption in CORRUPTIONS for severity in range(1, 6)
    ]
    return clean + corrupted


def validate_and_load() -> tuple[dict[tuple[str, int, str, int], dict[str, Any]], np.ndarray, dict[str, Any]]:
    rows = read_csv(PREDICTIONS)
    expected_keys = set(expected_conditions())
    grouped: dict[tuple[str, int, str, int], list[dict[str, str]]] = {}
    labels_by_resolution_index: dict[tuple[int, int], int] = {}
    records_by_key: dict[tuple[str, int, str, int], dict[str, Any]] = {}
    if len(rows) != len(expected_keys) * EXPECTED_IMAGES:
        raise ValueError(f"Expected {len(expected_keys) * EXPECTED_IMAGES} prediction rows; found {len(rows)}.")
    for row in rows:
        missing = PREDICTION_FIELDS - row.keys()
        if missing:
            raise ValueError(f"Prediction CSV is missing fields: {sorted(missing)}")
        model, resolution, corruption, severity = key_of(row)
        key = (model, resolution, corruption, severity)
        if key not in expected_keys:
            raise ValueError(f"Unexpected model-condition key: {key}")
        index = int(row["image_index"])
        if not 0 <= index < EXPECTED_IMAGES:
            raise ValueError(f"Out-of-range image index: {index}")
        label = int(row["true_label"])
        predicted = int(row["predicted_class"])
        if label not in (0, 1) or predicted not in (0, 1):
            raise ValueError(f"Invalid class value at {key}, image {index}")
        pair = (resolution, index)
        prior = labels_by_resolution_index.setdefault(pair, label)
        if prior != label:
            raise ValueError(f"Label changes across conditions at resolution/index {pair}")
        p0, p1 = float(row["probability_class_0"]), float(row["probability_class_1"])
        if not np.isfinite([p0, p1]).all() or not np.isclose(p0 + p1, 1.0, atol=1e-6, rtol=0):
            raise ValueError(f"Invalid probability pair at {key}, image {index}")
        if predicted != int(p1 > p0):
            raise ValueError(f"Predicted class disagrees with probabilities at {key}, image {index}")
        grouped.setdefault(key, []).append(row)

    labels_by_resolution: dict[int, np.ndarray] = {}
    for resolution in RESOLUTIONS:
        labels = np.array([labels_by_resolution_index[(resolution, i)] for i in range(EXPECTED_IMAGES)], dtype=np.int8)
        labels_by_resolution[resolution] = labels
    canonical = labels_by_resolution[RESOLUTIONS[0]]
    for resolution in RESOLUTIONS[1:]:
        if not np.array_equal(canonical, labels_by_resolution[resolution]):
            raise ValueError(f"Official test labels/order do not align across resolutions (28 vs {resolution}).")
    if int((canonical == 0).sum()) != 234 or int((canonical == 1).sum()) != 390:
        raise ValueError("Unexpected official test class counts; expected 234 normal and 390 pneumonia.")

    for key in expected_conditions():
        condition_rows = grouped.get(key, [])
        if len(condition_rows) != EXPECTED_IMAGES:
            raise ValueError(f"Condition {key} has {len(condition_rows)} rows; expected {EXPECTED_IMAGES}.")
        condition_rows.sort(key=lambda item: int(item["image_index"]))
        indices = [int(item["image_index"]) for item in condition_rows]
        if indices != list(range(EXPECTED_IMAGES)):
            raise ValueError(f"Duplicate or missing image indices for condition {key}.")
        y = np.array([int(item["true_label"]) for item in condition_rows], dtype=np.int8)
        pred = np.array([int(item["predicted_class"]) for item in condition_rows], dtype=np.int8)
        correct0 = pred[y == 0] == 0
        correct1 = pred[y == 1] == 1
        ba = (correct0.mean() + correct1.mean()) / 2
        acc = (correct0.sum() + correct1.sum()) / EXPECTED_IMAGES
        records_by_key[key] = {"labels": y, "predictions": pred, "correct0": correct0, "correct1": correct1,
                               "balanced_accuracy": float(ba), "accuracy": float(acc)}

    aggregates = {key_of(row): row for row in read_csv(AGGREGATES)}
    if set(aggregates) != expected_keys:
        raise ValueError("Stage 10 aggregate condition keys do not match prediction conditions.")
    for key, record in records_by_key.items():
        for metric in METRICS:
            difference = abs(record[metric] - float(aggregates[key][metric]))
            if difference > VALIDATION_TOLERANCE:
                raise ValueError(f"Prediction-derived {metric} differs from Stage 10 aggregate at {key}: {difference}")

    stage7_rows = read_csv(STAGE7)
    stage8_rows = read_csv(STAGE8)
    stage7_map = {(r["model"], int(r["resolution"])): r for r in stage7_rows}
    stage8_map = {key_of(r): r for r in stage8_rows}
    stage7_max = {metric: 0.0 for metric in METRICS}
    stage8_max = {metric: 0.0 for metric in METRICS}
    for key, record in records_by_key.items():
        ref = stage7_map[(key[0], key[1])] if key[2] == "clean" else stage8_map[key]
        target = stage7_max if key[2] == "clean" else stage8_max
        for metric in METRICS:
            target[metric] = max(target[metric], abs(record[metric] - float(ref[metric])))
    if any(diff > VALIDATION_TOLERANCE for diff in (*stage7_max.values(), *stage8_max.values())):
        raise ValueError(f"Stage 7/8 paired-metric reconciliation failed: Stage 7 {stage7_max}, Stage 8 {stage8_max}")

    return records_by_key, canonical, {
        "prediction_rows": len(rows), "condition_count": len(records_by_key),
        "images_per_condition": EXPECTED_IMAGES,
        "unique_indices_per_condition": True,
        "labels_stable_within_resolution_across_conditions": True,
        "labels_and_index_order_match_across_resolutions": True,
        "class_counts": {"normal_0": int((canonical == 0).sum()), "pneumonia_1": int((canonical == 1).sum())},
        "stage10_aggregate_max_abs_difference": {
            metric: max(abs(records_by_key[k][metric] - float(aggregates[k][metric])) for k in records_by_key)
            for metric in METRICS
        },
        "stage11_reproduction_max_abs_difference": {"stage7_clean": stage7_max, "stage8_corruptions": stage8_max},
        "metric_validation_tolerance": VALIDATION_TOLERANCE,
    }


def bootstrap_samples(labels: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    rng = np.random.default_rng(BOOTSTRAP_SEED)
    zero = np.flatnonzero(labels == 0)
    one = np.flatnonzero(labels == 1)
    # One paired resample matrix is reused for every condition and contrast.
    sample0 = rng.choice(zero, size=(BOOTSTRAP_REPLICATES, len(zero)), replace=True).astype(np.int32)
    sample1 = rng.choice(one, size=(BOOTSTRAP_REPLICATES, len(one)), replace=True).astype(np.int32)
    return zero, sample0, sample1


def bootstrap_metrics(record: dict[str, Any], zero: np.ndarray, sample0: np.ndarray, sample1: np.ndarray) -> dict[str, np.ndarray]:
    pred = record["predictions"]
    c0 = pred[zero] == 0
    one = np.flatnonzero(record["labels"] == 1)
    c1 = pred[one] == 1
    recall0 = c0[np.searchsorted(zero, sample0)].mean(axis=1)
    recall1 = c1[np.searchsorted(one, sample1)].mean(axis=1)
    return {
        "balanced_accuracy": (recall0 + recall1) / 2,
        "accuracy": (len(zero) * recall0 + len(one) * recall1) / EXPECTED_IMAGES,
    }


def table_row(analysis: str, dimensions: dict[str, Any], name_a: str, name_b: str,
              a: dict[str, Any], b: dict[str, Any], boot_a: dict[str, np.ndarray], boot_b: dict[str, np.ndarray]) -> list[dict[str, Any]]:
    result = []
    for metric in METRICS:
        delta = boot_a[metric] - boot_b[metric]
        result.append({
            "analysis": analysis, **dimensions,
            "comparison_a": name_a, "comparison_b": name_b,
            "metric": metric,
            "estimate_a": a[metric], "estimate_b": b[metric],
            "difference_a_minus_b": a[metric] - b[metric],
            "ci95_lower": float(np.quantile(delta, 0.025)),
            "ci95_upper": float(np.quantile(delta, 0.975)),
            "bootstrap_replicates": BOOTSTRAP_REPLICATES,
            "bootstrap_seed": BOOTSTRAP_SEED,
            "resampling": "paired_stratified_test_image_indices",
        })
    return result


def condition_label(key: tuple[str, int, str, int]) -> str:
    model, resolution, corruption, severity = key
    return f"{model}_{resolution}_{corruption}_s{severity}" if corruption != "clean" else f"{model}_{resolution}_clean"


def write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    if not rows:
        raise ValueError(f"Refusing to write empty result table {path}")
    fields = list(rows[0])
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def run() -> None:
    if OUT.exists():
        raise FileExistsError(f"Stage 12 tables output exists; refusing to overwrite: {OUT}")
    records, labels, validation = validate_and_load()
    OUT.mkdir(parents=True)
    zero, sample0, sample1 = bootstrap_samples(labels)
    boots = {key: bootstrap_metrics(record, zero, sample0, sample1) for key, record in records.items()}

    point_rows = []
    for key in expected_conditions():
        record = records[key]
        point_rows.append({"model": key[0], "resolution": key[1], "corruption": key[2], "severity": key[3],
                           "condition": "clean" if key[2] == "clean" else f"{key[2]}_s{key[3]}",
                           "test_samples": EXPECTED_IMAGES, "balanced_accuracy": record["balanced_accuracy"], "accuracy": record["accuracy"]})
    write_csv(OUT / "condition_point_estimates.csv", point_rows)

    tables: dict[str, list[dict[str, Any]]] = {
        "clean_vs_corrupted.csv": [], "resolution_contrasts.csv": [], "architecture_contrasts.csv": [],
        "corruption_type_contrasts.csv": [], "severity_contrasts.csv": [],
    }
    for model in MODELS:
        for resolution in RESOLUTIONS:
            clean_key = (model, resolution, "clean", 0)
            for corruption in CORRUPTIONS:
                for severity in range(1, 6):
                    key = (model, resolution, corruption, severity)
                    tables["clean_vs_corrupted.csv"].extend(table_row(
                        "clean_vs_corrupted", {"model": model, "resolution": resolution, "corruption": corruption, "severity": severity},
                        condition_label(clean_key), condition_label(key), records[clean_key], records[key], boots[clean_key], boots[key]))

    for model in MODELS:
        for corruption, severity in [("clean", 0)] + [(c, s) for c in CORRUPTIONS for s in range(1, 6)]:
            for ra, rb in itertools.combinations(RESOLUTIONS, 2):
                ka, kb = (model, ra, corruption, severity), (model, rb, corruption, severity)
                tables["resolution_contrasts.csv"].extend(table_row(
                    "resolution_contrast", {"model": model, "corruption": corruption, "severity": severity, "resolution_a": ra, "resolution_b": rb},
                    condition_label(ka), condition_label(kb), records[ka], records[kb], boots[ka], boots[kb]))

    for resolution in RESOLUTIONS:
        for corruption, severity in [("clean", 0)] + [(c, s) for c in CORRUPTIONS for s in range(1, 6)]:
            ka, kb = ("custom_cnn", resolution, corruption, severity), ("mobilenet", resolution, corruption, severity)
            tables["architecture_contrasts.csv"].extend(table_row(
                "architecture_contrast", {"resolution": resolution, "corruption": corruption, "severity": severity},
                condition_label(ka), condition_label(kb), records[ka], records[kb], boots[ka], boots[kb]))

    for model in MODELS:
        for resolution in RESOLUTIONS:
            for severity in range(1, 6):
                for ca, cb in itertools.combinations(CORRUPTIONS, 2):
                    ka, kb = (model, resolution, ca, severity), (model, resolution, cb, severity)
                    tables["corruption_type_contrasts.csv"].extend(table_row(
                        "corruption_type_contrast", {"model": model, "resolution": resolution, "severity": severity, "corruption_a": ca, "corruption_b": cb},
                        condition_label(ka), condition_label(kb), records[ka], records[kb], boots[ka], boots[kb]))
            for corruption in CORRUPTIONS:
                for sa in range(1, 5):
                    sb = sa + 1
                    ka, kb = (model, resolution, corruption, sa), (model, resolution, corruption, sb)
                    tables["severity_contrasts.csv"].extend(table_row(
                        "adjacent_severity_contrast", {"model": model, "resolution": resolution, "corruption": corruption, "severity_a": sa, "severity_b": sb},
                        condition_label(ka), condition_label(kb), records[ka], records[kb], boots[ka], boots[kb]))

    for filename, rows in tables.items():
        write_csv(OUT / filename, rows)

    metadata = {
        "stage": 12, "status": "complete", "method": "paired stratified percentile bootstrap",
        "primary_metric": "balanced_accuracy", "secondary_metric": "accuracy",
        "confidence_level": 0.95, "bootstrap_replicates": BOOTSTRAP_REPLICATES, "bootstrap_seed": BOOTSTRAP_SEED,
        "stratification": "Sample normal and pneumonia image indices separately with replacement, preserving each observed class count.",
        "pairing": "The same sampled image indices are reused across both sides of every contrast and all model/resolution/condition predictions.",
        "difference_direction": "comparison_a minus comparison_b; positive values favor comparison_a.",
        "input_prediction_file": str(PREDICTIONS.relative_to(ROOT)),
        "validation": validation,
        "comparison_counts": {filename: len(rows) // 2 for filename, rows in tables.items()},
        "known_roc_auc_discrepancy": {
            "condition": "mobilenet, 28x28, gaussian_blur severity 2",
            "stage8_original_auc": 0.9105796625027394,
            "stage11_reproduction_auc": 0.9105906202060049,
            "absolute_difference": 1.0957703265535024e-05,
            "handling": "Reported transparently; ROC-AUC is not used for Stage 12 bootstrap endpoints. Accuracy and balanced accuracy reconcile within tolerance.",
        },
        "outputs": [f"tables/{name}" for name in ["condition_point_estimates.csv", *tables.keys()]],
    }
    (STAGE12 / "validation_summary.json").write_text(json.dumps(metadata, indent=2) + "\n", encoding="utf-8")
    print(f"Validated {validation['prediction_rows']} rows across {validation['condition_count']} conditions.")
    print(f"Wrote {sum(len(rows) for rows in tables.values())} contrast metric rows to {OUT}.")


if __name__ == "__main__":
    run()
