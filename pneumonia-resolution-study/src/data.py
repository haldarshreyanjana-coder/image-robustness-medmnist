"""Official PneumoniaMNIST loading and reproducible DataLoader helpers."""

from __future__ import annotations

import random

try:
    import numpy as np
    import torch
    from medmnist import PneumoniaMNIST
    from torch.utils.data import DataLoader
    from torchvision import transforms
except ImportError as exc:  # Give a useful hint if this file is run outside venv313.
    raise ImportError(
        "Dataset loading needs MedMNIST, PyTorch, torchvision, and NumPy. "
        "Run this project with the Python interpreter in MedMNIST-main/venv313."
    ) from exc


SUPPORTED_RESOLUTIONS = (28, 64, 128)
DEFAULT_BATCH_SIZE = 32
DEFAULT_NUM_WORKERS = 0  # Safe default for Windows and CPU-only training.
DEFAULT_RANDOM_SEED = 42
EXPECTED_SPLIT_COUNTS = {"train": 4708, "val": 524, "test": 624}


def _seed_worker(worker_id: int) -> None:
    """Seed Python and NumPy inside each DataLoader worker."""
    worker_seed = torch.initial_seed() % (2**32)
    random.seed(worker_seed)
    np.random.seed(worker_seed)


def _validate_resolution(resolution: int) -> None:
    if resolution not in SUPPORTED_RESOLUTIONS:
        supported = ", ".join(str(size) for size in SUPPORTED_RESOLUTIONS)
        raise ValueError(
            f"Unsupported resolution {resolution!r}. Choose one of: {supported}."
        )


def _make_official_dataset(split: str, resolution: int):
    """Load a native resolution and let MedMNIST download its official file."""
    image_transform = transforms.Compose(
        [
            # Make the expected one-channel grayscale format explicit.
            transforms.Grayscale(num_output_channels=1),
            # ToTensor converts pixels from 0..255 to float values in 0..1.
            # This same scale-only normalization is used at every resolution.
            transforms.ToTensor(),
        ]
    )

    try:
        dataset = PneumoniaMNIST(
            split=split,
            size=resolution,
            download=True,
            as_rgb=False,
            transform=image_transform,
        )
    except ImportError as exc:
        raise ImportError(
            "Could not load PneumoniaMNIST because a required package is missing. "
            "Check that MedMNIST, PyTorch, torchvision, and NumPy are installed "
            "in the venv313 environment."
        ) from exc
    except Exception as exc:
        message = str(exc)
        if "Automatic download failed" in message:
            raise RuntimeError(
                f"MedMNIST could not download the official {resolution}x{resolution} "
                f"PneumoniaMNIST file for the {split!r} split. Check the network "
                "connection and try again. No other resolution will be substituted."
            ) from exc
        if "Dataset not found" in message:
            raise FileNotFoundError(
                f"The official {resolution}x{resolution} PneumoniaMNIST file is "
                f"missing after MedMNIST's download attempt ({split!r} split). "
                "Try running the verification script again with network access."
            ) from exc
        raise RuntimeError(
            f"Could not initialize the official PneumoniaMNIST {resolution}x{resolution} "
            f"{split!r} split: {message}"
        ) from exc

    expected_count = EXPECTED_SPLIT_COUNTS[split]
    if len(dataset) != expected_count:
        raise ValueError(
            f"Unexpected {split} split length at {resolution}x{resolution}: "
            f"found {len(dataset)}, expected {expected_count}."
        )

    # Check one actual sample now so an incompatible dataset fails with a clear message.
    image, label = dataset[0]
    expected_shape = (1, resolution, resolution)
    if not isinstance(image, torch.Tensor) or tuple(image.shape) != expected_shape:
        actual_shape = tuple(image.shape) if hasattr(image, "shape") else type(image).__name__
        raise ValueError(
            f"Invalid image shape in {split} at {resolution}x{resolution}: "
            f"found {actual_shape}, expected {expected_shape}."
        )
    if not isinstance(label, (np.ndarray, np.generic, int, np.integer)):
        raise ValueError(
            f"Unexpected label type in {split} at {resolution}x{resolution}: "
            f"{type(label).__name__}. The original MedMNIST label should be preserved."
        )
    if not torch.isfinite(image).all() or image.min().item() < 0 or image.max().item() > 1:
        raise ValueError(
            f"Image values for {split} at {resolution}x{resolution} are outside [0, 1]."
        )
    return dataset


def make_dataloaders(
    resolution: int,
    batch_size: int = DEFAULT_BATCH_SIZE,
    num_workers: int = DEFAULT_NUM_WORKERS,
    random_seed: int = DEFAULT_RANDOM_SEED,
) -> tuple[DataLoader, DataLoader, DataLoader]:
    """Return train, validation, and test loaders for an official resolution.

    Training samples are shuffled using a seeded generator. Validation and test
    samples stay in their official split order. No samples are dropped.
    """
    _validate_resolution(resolution)
    if batch_size <= 0:
        raise ValueError("batch_size must be a positive integer.")
    if num_workers < 0:
        raise ValueError("num_workers cannot be negative.")

    datasets = {
        split: _make_official_dataset(split, resolution)
        for split in ("train", "val", "test")
    }
    generator = torch.Generator()
    generator.manual_seed(random_seed)

    common_options = {
        "batch_size": batch_size,
        "num_workers": num_workers,
        "drop_last": False,
        "worker_init_fn": _seed_worker,
    }
    train_loader = DataLoader(
        datasets["train"], shuffle=True, generator=generator, **common_options
    )
    val_loader = DataLoader(datasets["val"], shuffle=False, **common_options)
    test_loader = DataLoader(datasets["test"], shuffle=False, **common_options)
    return train_loader, val_loader, test_loader


def make_train_val_loaders(
    resolution: int,
    batch_size: int = DEFAULT_BATCH_SIZE,
    num_workers: int = DEFAULT_NUM_WORKERS,
    random_seed: int = DEFAULT_RANDOM_SEED,
) -> tuple[DataLoader, DataLoader]:
    """Return only the official train and validation loaders.

    Unlike :func:`make_dataloaders`, this helper does not construct or read the
    test split, which keeps it unavailable to the training/checkpoint pipeline.
    """
    _validate_resolution(resolution)
    if batch_size <= 0:
        raise ValueError("batch_size must be a positive integer.")
    if num_workers < 0:
        raise ValueError("num_workers cannot be negative.")

    train_dataset = _make_official_dataset("train", resolution)
    val_dataset = _make_official_dataset("val", resolution)
    generator = torch.Generator()
    generator.manual_seed(random_seed)
    common_options = {
        "batch_size": batch_size,
        "num_workers": num_workers,
        "drop_last": False,
        "worker_init_fn": _seed_worker,
    }
    train_loader = DataLoader(
        train_dataset, shuffle=True, generator=generator, **common_options
    )
    val_loader = DataLoader(val_dataset, shuffle=False, **common_options)
    return train_loader, val_loader


def make_test_loader(
    resolution: int,
    batch_size: int = DEFAULT_BATCH_SIZE,
    num_workers: int = DEFAULT_NUM_WORKERS,
) -> DataLoader:
    """Construct only the official test split for one-pass final evaluation.

    This function does not inspect a sample before returning the loader, so
    each image is passed through the model only in the evaluation loop.
    """
    _validate_resolution(resolution)
    if batch_size <= 0:
        raise ValueError("batch_size must be a positive integer.")
    if num_workers < 0:
        raise ValueError("num_workers cannot be negative.")
    image_transform = transforms.Compose(
        [
            transforms.Grayscale(num_output_channels=1),
            transforms.ToTensor(),
        ]
    )
    try:
        dataset = PneumoniaMNIST(
            split="test",
            size=resolution,
            download=False,
            as_rgb=False,
            transform=image_transform,
        )
    except Exception as exc:
        raise RuntimeError(
            f"Could not open the official {resolution}x{resolution} PneumoniaMNIST "
            f"test split without downloading: {exc}"
        ) from exc
    expected_shape = (EXPECTED_SPLIT_COUNTS["test"], resolution, resolution)
    if tuple(dataset.imgs.shape) != expected_shape:
        raise ValueError(
            f"Unexpected test image array at {resolution}x{resolution}: "
            f"found {tuple(dataset.imgs.shape)}, expected {expected_shape}."
        )
    if len(dataset) != EXPECTED_SPLIT_COUNTS["test"]:
        raise ValueError(
            f"Unexpected test split length at {resolution}x{resolution}: "
            f"found {len(dataset)}, expected {EXPECTED_SPLIT_COUNTS['test']}."
        )
    return DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        drop_last=False,
        worker_init_fn=_seed_worker,
    )

