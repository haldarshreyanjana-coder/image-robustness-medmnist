"""Check that CustomCNN handles all study resolutions without training."""

from __future__ import annotations

import torch
import sys
from pathlib import Path

# When Python runs a file by path, it puts `scripts` rather than the project
# root on sys.path. Add the project root so the documented command can import src.
PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.models import CustomCNN
from src.models.custom_cnn import count_trainable_parameters


def main() -> None:
    torch.manual_seed(42)
    model = CustomCNN(in_channels=1, num_classes=2, dropout=0.30)
    model.eval()  # Disable dropout for deterministic verification.
    parameter_count = count_trainable_parameters(model)

    print("CustomCNN architecture:")
    print(model)
    print(f"Trainable parameters: {parameter_count:,}")
    if parameter_count <= 0:
        raise RuntimeError("The model has no trainable parameters.")

    with torch.no_grad():
        for resolution in (28, 64, 128):
            images = torch.rand(2, 1, resolution, resolution)
            scores = model(images)
            expected_shape = (2, 2)
            if tuple(scores.shape) != expected_shape:
                raise AssertionError(
                    f"{resolution}x{resolution}: expected output shape "
                    f"{expected_shape}, got {tuple(scores.shape)}."
                )
            if not torch.isfinite(scores).all().item():
                raise AssertionError(
                    f"{resolution}x{resolution}: output contains non-finite values."
                )
            print(
                f"PASS {resolution}x{resolution}: input {tuple(images.shape)} -> "
                f"output {tuple(scores.shape)}, all values finite"
            )


if __name__ == "__main__":
    main()

