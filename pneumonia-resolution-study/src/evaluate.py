"""One-pass final evaluation of saved baseline checkpoints on official test data."""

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
from sklearn.metrics import classification_report, roc_auc_score

from src.data import make_test_loader
from src.train import (
    DEFAULT_CONFIG,
    PROJECT_ROOT,
    SUPPORTED_MODELS,
    SUPPORTED_RESOLUTIONS,
    choose_device,
    create_model,
    load_config,
)


DEFAULT_OUTPUT_DIR = PROJECT_ROOT / "results" / "test_evaluation" / "baseline_test_evaluation"
EXPERIMENTS = tuple(
    (model_name, resolution)
    for model_name in SUPPORTED_MODELS
    for resolution in SUPPORTED_RESOLUTIONS
)


def calculate_test_metrics(
    targets: list[int], predictions: list[int], pneumonia_probabilities: list[float]
) -> tuple[dict[str, float | None], list[list[int]], dict[str, Any], str]:
    """Calculate binary metrics with class 0=normal and class 1=pneumonia.

    Confusion matrix layout is [[TN, FP], [FN, TP]]. Undefined class-specific
    denominators are represented as None; precision/F1 use zero when undefined.
    ROC-AUC uses the probability for class 1 and is undefined if y has one class.
    """
    y_true = np.asarray(targets, dtype=np.int64)
    y_pred = np.asarray(predictions, dtype=np.int64)
    y_prob = np.asarray(pneumonia_probabilities, dtype=np.float64)
    if y_true.size == 0 or y_pred.shape != y_true.shape or y_prob.shape != y_true.shape:
        raise ValueError("Targets, predictions, and probabilities must have the same non-empty shape.")
    if not np.isin(y_true, [0, 1]).all() or not np.isin(y_pred, [0, 1]).all():
        raise ValueError("Test labels and predictions must use class IDs 0 and 1.")
    if not np.isfinite(y_prob).all() or (y_prob < 0).any() or (y_prob > 1).any():
        raise ValueError("Pneumonia probabilities must be finite values in [0, 1].")

    tn = int(np.sum((y_true == 0) & (y_pred == 0)))
    fp = int(np.sum((y_true == 0) & (y_pred == 1)))
    fn = int(np.sum((y_true == 1) & (y_pred == 0)))
    tp = int(np.sum((y_true == 1) & (y_pred == 1)))
    normal_support = tn + fp
    pneumonia_support = tp + fn
    normal_recall = tn / normal_support if normal_support else None
    pneumonia_recall = tp / pneumonia_support if pneumonia_support else None
    precision = tp / (tp + fp) if tp + fp else 0.0
    f1_score = 2 * tp / (2 * tp + fp + fn) if 2 * tp + fp + fn else 0.0
    accuracy = (tn + tp) / y_true.size
    balanced_accuracy = (
        (normal_recall + pneumonia_recall) / 2
        if normal_recall is not None and pneumonia_recall is not None
        else None
    )
    roc_auc = (
        float(roc_auc_score(y_true, y_prob))
        if np.unique(y_true).size == 2
        else None
    )
    metrics: dict[str, float | None] = {
        "accuracy": float(accuracy),
        "balanced_accuracy": float(balanced_accuracy) if balanced_accuracy is not None else None,
        "precision_pneumonia": float(precision),
        "recall_sensitivity_pneumonia": (
            float(pneumonia_recall) if pneumonia_recall is not None else None
        ),
        "specificity_normal": float(normal_recall) if normal_recall is not None else None,
        "f1_score_pneumonia": float(f1_score),
        "roc_auc_pneumonia_probability": roc_auc,
    }
    confusion = [[tn, fp], [fn, tp]]
    report_dict = classification_report(
        y_true,
        y_pred,
        labels=[0, 1],
        target_names=["normal", "pneumonia"],
        output_dict=True,
        zero_division=0,
    )
    report_text = classification_report(
        y_true,
        y_pred,
        labels=[0, 1],
        target_names=["normal", "pneumonia"],
        zero_division=0,
    )
    return metrics, confusion, report_dict, report_text


def evaluate_checkpoint(
    model_name: str,
    resolution: int,
    checkpoint_path: Path,
    config: dict[str, Any],
    device: torch.device,
) -> tuple[dict[str, Any], dict[str, Any], str]:
    """Load one checkpoint and make exactly one pass through its test loader."""
    checkpoint = torch.load(checkpoint_path, map_location=device, weights_only=False)
    if checkpoint.get("model_name") != model_name or checkpoint.get("resolution") != resolution:
        raise ValueError(
            f"Checkpoint identity mismatch at {checkpoint_path}: "
            f"contains {checkpoint.get('model_name')} / {checkpoint.get('resolution')}."
        )
    model = create_model(model_name, config).to(device)
    model.load_state_dict(checkpoint["model_state_dict"], strict=True)
    model.eval()
    loader = make_test_loader(
        resolution=resolution,
        batch_size=int(config["training"]["batch_size"]),
        num_workers=int(config["training"]["num_workers"]),
    )

    all_targets: list[int] = []
    all_predictions: list[int] = []
    all_probabilities: list[float] = []
    with torch.no_grad():
        for images, labels in loader:  # The test loader is iterated exactly once.
            images = images.to(device=device, dtype=torch.float32)
            targets = labels.reshape(-1).to(dtype=torch.long)
            if torch.any(targets < 0) or torch.any(targets > 1):
                raise ValueError("Official test labels must be 0=normal or 1=pneumonia.")
            logits = model(images)
            if tuple(logits.shape) != (images.shape[0], 2):
                raise ValueError(
                    f"{model_name} at {resolution} returned output shape "
                    f"{tuple(logits.shape)}, expected ({images.shape[0]}, 2)."
                )
            probabilities = torch.softmax(logits, dim=1)[:, 1]
            all_targets.extend(int(value) for value in targets.cpu().tolist())
            all_predictions.extend(int(value) for value in logits.argmax(dim=1).cpu().tolist())
            all_probabilities.extend(float(value) for value in probabilities.cpu().tolist())

    metrics, confusion, report_dict, report_text = calculate_test_metrics(
        all_targets, all_predictions, all_probabilities
    )
    result = {
        "model": model_name,
        "resolution": resolution,
        "seed": checkpoint["random_seed"],
        "checkpoint_path": str(checkpoint_path),
        "test_samples": len(all_targets),
        "best_epoch": checkpoint["epoch"],
        "validation_accuracy": checkpoint["validation_accuracy"],
        "validation_balanced_accuracy": checkpoint["validation_balanced_accuracy"],
        "validation_loss": checkpoint["validation_loss"],
        **metrics,
    }
    return result, {"matrix": confusion, "report": report_dict}, report_text


def evaluate_all(
    config_path: Path = DEFAULT_CONFIG,
    output_dir: Path = DEFAULT_OUTPUT_DIR,
) -> list[dict[str, Any]]:
    """Evaluate all six checkpoints sequentially without touching old outputs."""
    config = load_config(config_path)
    device = choose_device(config["training"]["device"])
    if output_dir.exists():
        raise FileExistsError(
            f"Evaluation output directory already exists: {output_dir}. "
            "Choose a new --output-dir; existing evaluation results are not overwritten."
        )

    checkpoint_paths = {
        (model, size): (
            PROJECT_ROOT
            / config["outputs"]["checkpoints"]
            / "baseline"
            / model
            / f"{model}_size{size}_seed{config['training']['seed']}.pt"
        )
        for model, size in EXPERIMENTS
    }
    missing = [str(path) for path in checkpoint_paths.values() if not path.is_file()]
    if missing:
        raise FileNotFoundError("Missing required best checkpoint(s):\n" + "\n".join(missing))

    # Preflight all expected inputs before any test sample is evaluated.
    output_dir.mkdir(parents=True)
    confusion_dir = output_dir / "confusion_matrices"
    reports_dir = output_dir / "classification_reports"
    confusion_dir.mkdir()
    reports_dir.mkdir()
    summary_path = output_dir / "test_metrics.csv"
    log_path = output_dir / "evaluation.log"
    config_path_out = output_dir / "evaluation_config.json"
    metadata = {
        "status": "running",
        "evaluation_split": "official test",
        "test_loader_passes_per_checkpoint": 1,
        "device": str(device),
        "batch_size": int(config["training"]["batch_size"]),
        "num_workers": int(config["training"]["num_workers"]),
        "class_mapping": {"0": "normal", "1": "pneumonia"},
        "models_and_resolutions": [
            {"model": model, "resolution": size} for model, size in EXPERIMENTS
        ],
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
        "metric_definitions": {
            "accuracy": "(TP + TN) / (TP + TN + FP + FN)",
            "balanced_accuracy": "(recall_normal + recall_pneumonia) / 2",
            "precision": "TP / (TP + FP), positive class is pneumonia",
            "pneumonia_recall_sensitivity": "TP / (TP + FN)",
            "normal_specificity": "TN / (TN + FP)",
            "pneumonia_f1": "2 * precision * recall / (precision + recall)",
            "roc_auc": "ROC-AUC using predicted probability for class 1 (pneumonia)",
            "confusion_matrix": "[[TN, FP], [FN, TP]] with labels [normal, pneumonia]",
        },
        "checkpoint_paths": {f"{model}_{size}": str(path) for (model, size), path in checkpoint_paths.items()},
        "evaluated_experiments": [],
    }
    config_path_out.write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    with log_path.open("w", encoding="utf-8") as log_file:
        log_file.write(f"Stage 7 test evaluation started on {device}.\n")
        log_file.write("Each checkpoint is evaluated once on its matching official test resolution.\n")

    summary_fields = [
        "model", "resolution", "seed", "best_epoch", "test_samples",
        "validation_accuracy", "validation_balanced_accuracy", "validation_loss",
        "accuracy", "balanced_accuracy", "precision_pneumonia",
        "recall_sensitivity_pneumonia", "specificity_normal", "f1_score_pneumonia",
        "roc_auc_pneumonia_probability", "checkpoint_path",
    ]
    results: list[dict[str, Any]] = []
    with summary_path.open("w", newline="", encoding="utf-8") as summary_file:
        writer = csv.DictWriter(summary_file, fieldnames=summary_fields)
        writer.writeheader()
        summary_file.flush()
        for model_name, resolution in EXPERIMENTS:
            checkpoint_path = checkpoint_paths[(model_name, resolution)]
            result, details, report_text = evaluate_checkpoint(
                model_name, resolution, checkpoint_path, config, device
            )
            stem = f"{model_name}_size{resolution}_seed{result['seed']}"
            confusion_path = confusion_dir / f"{stem}_confusion.csv"
            with confusion_path.open("w", newline="", encoding="utf-8") as confusion_file:
                confusion_writer = csv.writer(confusion_file)
                confusion_writer.writerow(
                    ["actual_class", "actual_label", "predicted_0_normal", "predicted_1_pneumonia"]
                )
                confusion_writer.writerow([0, "normal", *details["matrix"][0]])
                confusion_writer.writerow([1, "pneumonia", *details["matrix"][1]])

            report_json_path = reports_dir / f"{stem}_classification_report.json"
            report_json_path.write_text(
                json.dumps(details["report"], indent=2), encoding="utf-8"
            )
            report_text_path = reports_dir / f"{stem}_classification_report.txt"
            report_text_path.write_text(report_text, encoding="utf-8")
            writer.writerow({field: result.get(field) for field in summary_fields})
            summary_file.flush()
            results.append(result)
            with log_path.open("a", encoding="utf-8") as log_file:
                log_file.write(
                    f"PASS {model_name} {resolution}x{resolution}: "
                    f"accuracy={result['accuracy']:.6f}, "
                    f"balanced_accuracy={result['balanced_accuracy']:.6f}, "
                    f"ROC-AUC={result['roc_auc_pneumonia_probability']:.6f}\n"
                )
            metadata["evaluated_experiments"].append(
                {
                    "model": model_name,
                    "resolution": resolution,
                    "test_samples": result["test_samples"],
                    "confusion_matrix_path": str(confusion_path),
                    "classification_report_json": str(report_json_path),
                    "classification_report_text": str(report_text_path),
                }
            )
            config_path_out.write_text(json.dumps(metadata, indent=2), encoding="utf-8")
            print(
                f"Completed {model_name} {resolution}x{resolution}: "
                f"balanced accuracy={result['balanced_accuracy']:.4f}, "
                f"accuracy={result['accuracy']:.4f}, "
                f"ROC-AUC={result['roc_auc_pneumonia_probability']:.4f}",
                flush=True,
            )

    metadata["status"] = "complete"
    config_path_out.write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    with log_path.open("a", encoding="utf-8") as log_file:
        log_file.write("Stage 7 test evaluation completed successfully for all six checkpoints.\n")
    return results

