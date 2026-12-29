"""Check MobileNetV3-Small on all study resolutions without training."""

from __future__ import annotations

import sys
from pathlib import Path

import torch

# Running a script by path puts `scripts` on sys.path, so add the project root
# to let this file import the project's src package from PowerShell or VS Code.
PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.models import CustomCNN, MobileNetV3Small
from src.models.mobilenet import count_trainable_parameters
from src.models.custom_cnn import count_trainable_parameters as count_custom_parameters


def main() -> None:
    torch.manual_seed(42)
    model = MobileNetV3Small(in_channels=1, num_classes=2).cpu()
    custom_model = CustomCNN(in_channels=1, num_classes=2).cpu()
    model.eval()  # MobileNet contains dropout; eval mode disables it.
    custom_model.eval()
    total_parameters = sum(parameter.numel() for parameter in model.parameters())
    trainable_parameters = count_trainable_parameters(model)

    print("MobileNetV3-Small architecture:")
    print(model)
    print(f"Total parameters: {total_parameters:,}")
    print(f"Trainable parameters: {trainable_parameters:,}")
    if trainable_parameters <= 0:
        raise RuntimeError("The model has no trainable parameters.")
    if model.network.features[0][0].in_channels != 1:
        raise AssertionError("The model's first convolution does not accept one channel.")
    if model.network.classifier[-1].out_features != 2:
        raise AssertionError("The final classifier does not produce two class scores.")
    if custom_model.features[0].in_channels != 1:
        raise AssertionError("CustomCNN's first convolution does not accept one channel.")
    if custom_model.classifier[-1].out_features != 2:
        raise AssertionError("CustomCNN's classifier does not produce two class scores.")

    resolutions = (28, 64, 128)
    with torch.no_grad():
        for resolution in resolutions:
            images = torch.rand(2, 1, resolution, resolution, device="cpu")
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
                f"output {tuple(scores.shape)}, one input channel, finite outputs"
            )

            # Verify the existing Custom CNN too, so the comparison below is
            # based on real forward passes rather than assumptions.
            custom_scores = custom_model(images)
            if tuple(custom_scores.shape) != expected_shape:
                raise AssertionError(
                    f"CustomCNN at {resolution}x{resolution} returned "
                    f"{tuple(custom_scores.shape)}, expected {expected_shape}."
                )
            if not torch.isfinite(custom_scores).all().item():
                raise AssertionError(
                    f"CustomCNN at {resolution}x{resolution} returned non-finite values."
                )

    custom_trainable = count_custom_parameters(custom_model)
    comparison = (
        ("Custom CNN", custom_trainable, True, True, True),
        ("MobileNetV3-Small", trainable_parameters, True, True, True),
    )
    print("\nArchitecture comparison:")
    print("Model                 Trainable params  1-channel  2 scores  28/64/128")
    for name, params, one_channel, two_scores, all_sizes in comparison:
        print(
            f"{name:<22} {params:>15,}  "
            f"{'Yes' if one_channel else 'No':>9}  "
            f"{'Yes' if two_scores else 'No':>8}  "
            f"{'Yes' if all_sizes else 'No':>10}"
        )


if __name__ == "__main__":
    main()

