"""Deterministic image corruptions for normalized grayscale tensors."""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any

import torch
from torchvision.transforms import functional as vision_functional


PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_CORRUPTION_CONFIG = PROJECT_ROOT / "configs" / "corruptions.yaml"
CORRUPTION_NAMES = (
    "gaussian_noise",
    "gaussian_blur",
    "contrast_reduction",
    "speckle_noise",
)


def load_corruption_config(path: str | Path = DEFAULT_CORRUPTION_CONFIG) -> dict[str, Any]:
    """Load JSON-syntax YAML without adding a YAML dependency."""
    with Path(path).open("r", encoding="utf-8") as config_file:
        config = json.load(config_file)
    if tuple(config["severity_levels"]) != (1, 2, 3, 4, 5):
        raise ValueError("Corruption severity_levels must be exactly [1, 2, 3, 4, 5].")
    if set(config["corruptions"]) != set(CORRUPTION_NAMES):
        raise ValueError(f"Corruption config must define exactly {CORRUPTION_NAMES}.")
    return config


def parameters_for_size(
    corruption: str,
    severity: int,
    image_width: int,
    config: dict[str, Any],
) -> dict[str, float | int]:
    """Return the exact numeric parameter(s) for one size/severity."""
    if corruption not in CORRUPTION_NAMES:
        raise ValueError(f"Unsupported corruption {corruption!r}.")
    if severity not in (1, 2, 3, 4, 5):
        raise ValueError("severity must be an integer from 1 through 5.")
    values = config["corruptions"][corruption]["parameters"]
    index = severity - 1
    if corruption == "gaussian_noise":
        return {"sigma_normalized": float(values["sigma_normalized"][index])}
    if corruption == "gaussian_blur":
        sigma = float(values["sigma_fraction_of_image_width"][index]) * image_width
        kernel_size = 2 * math.ceil(float(values["kernel_radius_in_sigmas"]) * sigma) + 1
        return {"sigma_pixels": sigma, "kernel_size": kernel_size}
    if corruption == "contrast_reduction":
        return {"contrast_factor": float(values["contrast_factor"][index])}
    return {"multiplicative_noise_std": float(values["multiplicative_noise_std"][index])}


def apply_corruption(
    image: torch.Tensor,
    corruption: str,
    severity: int,
    seed: int,
    config: dict[str, Any],
) -> torch.Tensor:
    """Corrupt one CPU grayscale image tensor with shape (1, H, W).

    Input and output are float tensors in [0,1]. Images are not resized, and
    the caller's tensor is never modified in place.
    """
    if image.device.type != "cpu":
        raise ValueError("Corruptions are generated on CPU for deterministic pairing.")
    if image.ndim != 3 or image.shape[0] != 1 or image.shape[1] != image.shape[2]:
        raise ValueError(f"Expected a single-channel square (1,H,W) tensor, got {tuple(image.shape)}.")
    if not torch.is_floating_point(image) or not torch.isfinite(image).all():
        raise ValueError("Input image must contain finite floating-point values.")
    if image.min().item() < 0.0 or image.max().item() > 1.0:
        raise ValueError("Input image values must be in [0,1].")
    if corruption == "clean":
        if severity != 0:
            raise ValueError("The clean reference uses severity 0.")
        return image.clone()

    height, width = image.shape[-2:]
    params = parameters_for_size(corruption, severity, width, config)
    if corruption in ("gaussian_noise", "speckle_noise"):
        generator = torch.Generator(device="cpu")
        generator.manual_seed(int(seed))
        noise = torch.randn(image.shape, generator=generator, dtype=image.dtype)
        if corruption == "gaussian_noise":
            corrupted = image + noise * float(params["sigma_normalized"])
        else:
            corrupted = image + image * noise * float(params["multiplicative_noise_std"])
    elif corruption == "contrast_reduction":
        factor = float(params["contrast_factor"])
        corrupted = 0.5 + factor * (image - 0.5)
    elif corruption == "gaussian_blur":
        corrupted = vision_functional.gaussian_blur(
            image,
            kernel_size=[int(params["kernel_size"]), int(params["kernel_size"])],
            sigma=[float(params["sigma_pixels"]), float(params["sigma_pixels"])],
        )
    else:
        raise ValueError(f"Unsupported corruption {corruption!r}.")

    if tuple(corrupted.shape) != (1, height, width):
        raise RuntimeError("Corruption unexpectedly changed image dimensions.")
    return corrupted.clamp(0.0, 1.0)


def per_image_seed(
    base_seed: int,
    image_index: int,
    corruption: str,
    config: dict[str, Any],
) -> int:
    """Stable seed shared across severities and models for a given image."""
    try:
        corruption_id = int(config["determinism"]["corruption_ids"][corruption])
    except KeyError as exc:
        raise ValueError(f"No deterministic corruption ID for {corruption!r}.") from exc
    return int(base_seed + image_index * 1009 + corruption_id * 1000003)

