"""Reusable clean-image training and validation pipeline."""

from __future__ import annotations

import csv
import hashlib
import json
import os
import platform
import sys
from pathlib import Path
from typing import Any

import medmnist
import numpy as np
import torch
import torchvision
from torch import nn

from src.data import make_train_val_loaders
from src.models import CustomCNN, MobileNetV3Small
from src.reproducibility import set_seed


PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_CONFIG = PROJECT_ROOT / "configs" / "baseline.yaml"
SUPPORTED_MODELS = ("custom_cnn", "mobilenet")
SUPPORTED_RESOLUTIONS = (28, 64, 128)
SUPPORTED_CHECKPOINT_SELECTION = (
    "highest validation balanced accuracy; lower validation loss breaks ties"
)


def load_config(config_path: str | Path = DEFAULT_CONFIG) -> dict[str, Any]:
    """Read the JSON-syntax YAML file with Python's standard library.

    JSON is a valid subset of YAML 1.2. This keeps configuration loading
    dependency-free because PyYAML is not installed in the supplied venv.
    """
    path = Path(config_path)
    try:
        with path.open("r", encoding="utf-8") as file:
            config = json.load(file)
    except FileNotFoundError as exc:
        raise FileNotFoundError(f"Configuration file not found: {path}") from exc
    except json.JSONDecodeError as exc:
        raise ValueError(
            f"Could not parse {path}. Keep baseline.yaml in JSON-compatible YAML syntax."
        ) from exc
    for section in ("dataset", "training", "models", "outputs"):
        if section not in config:
            raise ValueError(f"Configuration is missing the {section!r} section.")
    return config


def create_model(model_name: str, config: dict[str, Any]) -> nn.Module:
    """Create the selected architecture from scratch with configured I/O size."""
    if model_name not in SUPPORTED_MODELS:
        raise ValueError(f"model_name must be one of {SUPPORTED_MODELS}, got {model_name!r}.")
    model_options = {
        "in_channels": int(config["dataset"]["input_channels"]),
        "num_classes": int(config["dataset"]["num_classes"]),
        "dropout": float(config["models"][model_name]["dropout"]),
    }
    if model_name == "custom_cnn":
        return CustomCNN(**model_options)
    return MobileNetV3Small(**model_options)


def choose_device(configured_device: str) -> torch.device:
    """Resolve auto to available CUDA or CPU without assuming CUDA exists."""
    if configured_device == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    device = torch.device(configured_device)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA was requested, but this PyTorch environment has no CUDA device.")
    if device.type not in ("cpu", "cuda"):
        raise ValueError("device must be 'auto', 'cpu', or 'cuda'.")
    return device


def _validate_targets(labels: torch.Tensor, num_classes: int) -> torch.Tensor:
    """Flatten MedMNIST labels to the class IDs expected by CrossEntropyLoss."""
    targets = labels.reshape(-1).to(dtype=torch.long)
    if targets.numel() == 0:
        raise ValueError("Received an empty label batch.")
    if torch.any(targets < 0) or torch.any(targets >= num_classes):
        found = sorted(set(int(value) for value in targets.detach().cpu().tolist()))
        raise ValueError(f"Labels {found} fall outside the expected class IDs 0..{num_classes - 1}.")
    return targets


def calculate_classification_metrics(
    targets: torch.Tensor | list[int],
    predictions: torch.Tensor | list[int],
    num_classes: int = 2,
) -> dict[str, float]:
    """Return accuracy, per-class recall, and macro-average recall.

    Balanced accuracy here is the unweighted mean of class recalls. A missing
    class is an error because its recall cannot be estimated from that split.
    """
    target_ids = torch.as_tensor(targets, dtype=torch.long).detach().cpu().reshape(-1)
    predicted_ids = torch.as_tensor(predictions, dtype=torch.long).detach().cpu().reshape(-1)
    if target_ids.numel() == 0 or target_ids.shape != predicted_ids.shape:
        raise ValueError("targets and predictions must have the same non-empty shape.")
    if num_classes < 2:
        raise ValueError("num_classes must be at least 2.")
    if (
        torch.any(target_ids < 0)
        or torch.any(target_ids >= num_classes)
        or torch.any(predicted_ids < 0)
        or torch.any(predicted_ids >= num_classes)
    ):
        raise ValueError(f"Targets and predictions must use class IDs 0..{num_classes - 1}.")

    # Rows are actual classes and columns are predicted classes.
    confusion = torch.bincount(
        target_ids * num_classes + predicted_ids,
        minlength=num_classes * num_classes,
    ).reshape(num_classes, num_classes)
    support = confusion.sum(dim=1)
    if torch.any(support == 0):
        absent = torch.where(support == 0)[0].tolist()
        raise ValueError(f"Cannot calculate balanced accuracy; actual class(es) absent: {absent}.")
    recalls = confusion.diag().to(torch.float64) / support.to(torch.float64)
    accuracy = confusion.diag().sum().item() / target_ids.numel()
    metrics = {
        "accuracy": float(accuracy),
        "balanced_accuracy": float(recalls.mean().item()),
    }
    for class_id, recall in enumerate(recalls.tolist()):
        metrics[f"recall_class_{class_id}"] = float(recall)
    return metrics


def is_better_checkpoint(
    candidate_balanced_accuracy: float,
    candidate_validation_loss: float,
    best_balanced_accuracy: float,
    best_validation_loss: float,
) -> bool:
    """Prefer higher validation balanced accuracy, then lower validation loss."""
    return candidate_balanced_accuracy > best_balanced_accuracy or (
        candidate_balanced_accuracy == best_balanced_accuracy
        and candidate_validation_loss < best_validation_loss
    )


def create_optimizer(
    optimizer_name: str,
    parameters,
    learning_rate: float,
    weight_decay: float,
) -> torch.optim.Optimizer:
    """Create an optimizer selected by configuration, with clear validation."""
    normalized_name = str(optimizer_name).strip().lower()
    if normalized_name == "adam":
        return torch.optim.Adam(
            parameters, lr=learning_rate, weight_decay=weight_decay
        )
    raise ValueError(
        f"Unsupported optimizer {optimizer_name!r}. Supported optimizer: Adam."
    )


def create_loss_function(loss_name: str) -> nn.Module:
    """Create the configured loss, with no softmax before CrossEntropyLoss."""
    normalized_name = str(loss_name).strip().lower()
    if normalized_name == "crossentropyloss":
        return nn.CrossEntropyLoss()
    raise ValueError(
        f"Unsupported loss function {loss_name!r}. Supported loss: CrossEntropyLoss."
    )


def _sha256_file(path: Path) -> str:
    """Calculate a dataset archive checksum in small chunks."""
    digest = hashlib.sha256()
    with path.open("rb") as dataset_file:
        for chunk in iter(lambda: dataset_file.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def build_experiment_metadata(
    model_name: str,
    resolution: int,
    seed: int,
    device: torch.device,
    effective_config: dict[str, Any],
    dataset_archive: Path,
) -> dict[str, Any]:
    """Build software, host, run, and dataset-provenance metadata."""
    return {
        "python_version": sys.version.split()[0],
        "pytorch_version": str(torch.__version__),
        "torchvision_version": str(torchvision.__version__),
        "medmnist_version": str(medmnist.__version__),
        "numpy_version": str(np.__version__),
        "operating_system": {
            "system": platform.system(),
            "release": platform.release(),
            "platform": platform.platform(),
        },
        "selected_device": str(device),
        "random_seed": seed,
        "model_name": model_name,
        "resolution": resolution,
        "initialization": "from_scratch; no pretrained weights",
        "effective_training_configuration": effective_config,
        "dataset_archive": {
            "file_name": dataset_archive.name,
            "sha256": _sha256_file(dataset_archive),
        },
    }


def _run_training_epoch(
    model: nn.Module,
    loader,
    loss_function: nn.Module,
    optimizer: torch.optim.Optimizer,
    device: torch.device,
    num_classes: int,
) -> tuple[float, float]:
    model.train()
    total_loss = 0.0
    total_correct = 0
    total_samples = 0
    for images, labels in loader:
        images = images.to(device=device, dtype=torch.float32)
        targets = _validate_targets(labels, num_classes).to(device)
        optimizer.zero_grad(set_to_none=True)
        logits = model(images)
        if logits.ndim != 2 or tuple(logits.shape) != (images.shape[0], num_classes):
            raise ValueError(
                f"Model returned logits with shape {tuple(logits.shape)}; expected "
                f"({images.shape[0]}, {num_classes})."
            )
        loss = loss_function(logits, targets)
        loss.backward()
        optimizer.step()
        batch_count = targets.size(0)
        total_loss += loss.item() * batch_count
        total_correct += (logits.argmax(dim=1) == targets).sum().item()
        total_samples += batch_count
    if total_samples == 0:
        raise ValueError("Training split produced no samples.")
    return total_loss / total_samples, total_correct / total_samples


def _evaluate_validation(
    model: nn.Module,
    loader,
    loss_function: nn.Module,
    device: torch.device,
    num_classes: int,
) -> dict[str, float]:
    model.eval()
    total_loss = 0.0
    total_samples = 0
    all_targets: list[torch.Tensor] = []
    all_predictions: list[torch.Tensor] = []
    with torch.no_grad():
        for images, labels in loader:
            images = images.to(device=device, dtype=torch.float32)
            targets = _validate_targets(labels, num_classes).to(device)
            logits = model(images)
            if logits.ndim != 2 or tuple(logits.shape) != (images.shape[0], num_classes):
                raise ValueError(
                    f"Model returned logits with shape {tuple(logits.shape)}; expected "
                    f"({images.shape[0]}, {num_classes})."
                )
            loss = loss_function(logits, targets)
            batch_count = targets.size(0)
            total_loss += loss.item() * batch_count
            total_samples += batch_count
            all_targets.append(targets.detach().cpu())
            all_predictions.append(logits.argmax(dim=1).detach().cpu())
    if total_samples == 0:
        raise ValueError("Validation split produced no samples.")
    metrics = calculate_classification_metrics(
        torch.cat(all_targets), torch.cat(all_predictions), num_classes=num_classes
    )
    metrics["loss"] = total_loss / total_samples
    return metrics


def _save_checkpoint(path: Path, checkpoint: dict[str, Any]) -> None:
    """Write through a temporary file to reduce partial-write risk."""
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary_path = path.with_suffix(path.suffix + ".tmp")
    torch.save(checkpoint, temporary_path)
    os.replace(temporary_path, path)


def train_experiment(
    model_name: str,
    resolution: int,
    config: dict[str, Any] | None = None,
    *,
    epochs: int | None = None,
    batch_size: int | None = None,
    learning_rate: float | None = None,
    seed: int | None = None,
    num_workers: int | None = None,
    device_name: str | None = None,
    run_label: str = "baseline",
) -> dict[str, Any]:
    """Train one model/resolution pair and save its best validation checkpoint.

    Only the official train and validation splits are constructed. The test
    split is not loaded or passed to training or checkpoint-selection code.
    """
    if model_name not in SUPPORTED_MODELS:
        raise ValueError(f"model must be one of {SUPPORTED_MODELS}, got {model_name!r}.")
    if resolution not in SUPPORTED_RESOLUTIONS:
        raise ValueError(f"size must be one of {SUPPORTED_RESOLUTIONS}, got {resolution!r}.")
    config = config or load_config()
    training_config = config["training"]
    model_config = config["models"][model_name]
    dataset_config = config["dataset"]
    configured_selection = training_config.get("checkpoint_selection")
    if configured_selection != SUPPORTED_CHECKPOINT_SELECTION:
        raise ValueError(
            "Unsupported checkpoint_selection setting. Expected "
            f"{SUPPORTED_CHECKPOINT_SELECTION!r}, got {configured_selection!r}."
        )

    epochs = int(epochs if epochs is not None else training_config["epochs"])
    batch_size = int(batch_size if batch_size is not None else training_config["batch_size"])
    learning_rate = float(
        learning_rate if learning_rate is not None else model_config["learning_rate"]
    )
    seed = int(seed if seed is not None else training_config["seed"])
    num_workers = int(num_workers if num_workers is not None else training_config["num_workers"])
    device_name = device_name or training_config["device"]
    if epochs <= 0 or batch_size <= 0 or learning_rate <= 0 or num_workers < 0:
        raise ValueError("epochs, batch size, and learning rate must be positive; workers cannot be negative.")
    if not run_label or any(character in run_label for character in '<>:"/\\|?*'):
        raise ValueError("run_label must be non-empty and cannot contain Windows path characters.")

    set_seed(seed)
    device = choose_device(device_name)
    optimizer_name = str(training_config["optimizer"])
    loss_name = str(training_config["loss"])
    # Validate configured choices before loading data or starting an experiment.
    loss_function = create_loss_function(loss_name)
    train_loader, validation_loader = make_train_val_loaders(
        resolution=resolution,
        batch_size=batch_size,
        num_workers=num_workers,
        random_seed=seed,
    )
    model = create_model(model_name, config).to(device)
    optimizer = create_optimizer(
        optimizer_name,
        model.parameters(),
        learning_rate=learning_rate,
        weight_decay=float(training_config["weight_decay"]),
    )

    experiment_config = {
        "model": model_name,
        "resolution": resolution,
        "epochs_requested": epochs,
        "batch_size": batch_size,
        "learning_rate": learning_rate,
        "model_settings": model_config,
        "optimizer": optimizer_name,
        "loss": loss_name,
        "weight_decay": float(training_config["weight_decay"]),
        "seed": seed,
        "num_workers": num_workers,
        "device": str(device),
        "input_channels": int(dataset_config["input_channels"]),
        "num_classes": int(dataset_config["num_classes"]),
        "class_labels": dataset_config["class_labels"],
        "normalization": dataset_config["normalization"],
        "checkpoint_selection": training_config["checkpoint_selection"],
        "full_config": config,
    }
    stem = f"{model_name}_size{resolution}_seed{seed}"
    checkpoint_path = (
        PROJECT_ROOT / config["outputs"]["checkpoints"] / run_label / model_name / f"{stem}.pt"
    )
    history_path = (
        PROJECT_ROOT / config["outputs"]["history"] / run_label / model_name / f"{stem}.csv"
    )
    log_path = PROJECT_ROOT / config["outputs"]["logs"] / run_label / f"{stem}.log"
    metadata_path = (
        PROJECT_ROOT / config["outputs"]["metadata"] / run_label / model_name / f"{stem}.json"
    )
    for existing_path in (checkpoint_path, history_path, log_path, metadata_path):
        if existing_path.exists():
            raise FileExistsError(
                f"Output already exists: {existing_path}. Choose a new --run-label "
                "to avoid overwriting a previous experiment."
            )
    history_path.parent.mkdir(parents=True, exist_ok=True)
    log_path.parent.mkdir(parents=True, exist_ok=True)
    metadata_path.parent.mkdir(parents=True, exist_ok=True)

    dataset = train_loader.dataset
    dataset_archive = Path(dataset.root) / f"{dataset.flag}{dataset.size_flag}.npz"
    if not dataset_archive.is_file():
        raise FileNotFoundError(f"Official dataset archive not found for metadata: {dataset_archive}")
    metadata = build_experiment_metadata(
        model_name=model_name,
        resolution=resolution,
        seed=seed,
        device=device,
        effective_config=experiment_config,
        dataset_archive=dataset_archive,
    )
    metadata_path.write_text(json.dumps(metadata, indent=2), encoding="utf-8")

    def report(message: str) -> None:
        print(message, flush=True)
        with log_path.open("a", encoding="utf-8") as log_file:
            log_file.write(message + "\n")

    report(f"Starting {model_name} at {resolution}x{resolution} on {device} (seed={seed}).")
    report("Test split is not loaded or iterated; only train and validation are used.")
    with log_path.open("a", encoding="utf-8") as log_file:
        log_file.write(json.dumps(experiment_config, indent=2) + "\n")

    best_accuracy = -1.0
    best_balanced_accuracy = -1.0
    best_loss = float("inf")
    best_epoch: int | None = None
    history_fields = [
        "epoch", "train_loss", "train_accuracy", "val_loss", "val_accuracy",
        "val_balanced_accuracy", "val_recall_class_0", "val_recall_class_1",
        "learning_rate", "seed", "resolution", "model",
    ]
    try:
        for epoch in range(1, epochs + 1):
            train_loss, train_accuracy = _run_training_epoch(
                model, train_loader, loss_function, optimizer, device,
                int(dataset_config["num_classes"]),
            )
            validation_metrics = _evaluate_validation(
                model, validation_loader, loss_function, device,
                int(dataset_config["num_classes"]),
            )
            val_loss = validation_metrics["loss"]
            val_accuracy = validation_metrics["accuracy"]
            val_balanced_accuracy = validation_metrics["balanced_accuracy"]
            row = {
                "epoch": epoch,
                "train_loss": f"{train_loss:.8f}",
                "train_accuracy": f"{train_accuracy:.8f}",
                "val_loss": f"{val_loss:.8f}",
                "val_accuracy": f"{val_accuracy:.8f}",
                "val_balanced_accuracy": f"{val_balanced_accuracy:.8f}",
                "val_recall_class_0": f"{validation_metrics['recall_class_0']:.8f}",
                "val_recall_class_1": f"{validation_metrics['recall_class_1']:.8f}",
                "learning_rate": learning_rate,
                "seed": seed,
                "resolution": resolution,
                "model": model_name,
            }
            write_header = not history_path.exists()
            with history_path.open("a", newline="", encoding="utf-8") as history_file:
                writer = csv.DictWriter(history_file, fieldnames=history_fields)
                if write_header:
                    writer.writeheader()
                writer.writerow(row)

            report(
                f"Epoch {epoch}/{epochs} | train loss {train_loss:.4f} "
                f"acc {train_accuracy:.4f} | val loss {val_loss:.4f} "
                f"acc {val_accuracy:.4f} | val balanced acc {val_balanced_accuracy:.4f} "
                f"recall class 0 {validation_metrics['recall_class_0']:.4f} "
                f"class 1 {validation_metrics['recall_class_1']:.4f}"
            )
            is_better = is_better_checkpoint(
                val_balanced_accuracy,
                val_loss,
                best_balanced_accuracy,
                best_loss,
            )
            if is_better:
                best_accuracy = val_accuracy
                best_balanced_accuracy = val_balanced_accuracy
                best_loss = val_loss
                best_epoch = epoch
                checkpoint = {
                    "model_state_dict": model.state_dict(),
                    "optimizer_state_dict": optimizer.state_dict(),
                    "model_name": model_name,
                    "resolution": resolution,
                    "epoch": epoch,
                    "validation_loss": val_loss,
                    "validation_accuracy": val_accuracy,
                    "validation_balanced_accuracy": val_balanced_accuracy,
                    "validation_recall_class_0": validation_metrics["recall_class_0"],
                    "validation_recall_class_1": validation_metrics["recall_class_1"],
                    "validation_metrics": validation_metrics,
                    "random_seed": seed,
                    "training_config": experiment_config,
                    "experiment_metadata": metadata,
                }
                _save_checkpoint(checkpoint_path, checkpoint)
                report(f"Saved best validation checkpoint: {checkpoint_path}")
    except KeyboardInterrupt:
        report("Interrupted by user. Completed epoch history and the best checkpoint are retained.")

    result = {
        "model": model_name,
        "resolution": resolution,
        "best_epoch": best_epoch,
        "best_validation_loss": best_loss if best_epoch is not None else None,
        "best_validation_accuracy": best_accuracy if best_epoch is not None else None,
        "best_validation_balanced_accuracy": (
            best_balanced_accuracy if best_epoch is not None else None
        ),
        "checkpoint_path": str(checkpoint_path) if checkpoint_path.exists() else None,
        "history_path": str(history_path) if history_path.exists() else None,
        "metadata_path": str(metadata_path),
        "log_path": str(log_path),
    }
    report(f"Experiment complete. Best epoch: {best_epoch}; outputs: {run_label}.")
    return result

