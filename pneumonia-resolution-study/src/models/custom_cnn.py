"""A compact CNN that accepts all supported PneumoniaMNIST image sizes."""

from __future__ import annotations

import torch
from torch import nn


class CustomCNN(nn.Module):
    """Small three-stage CNN with a shared classifier for 28/64/128 inputs.

    The convolution and pooling layers are identical for every resolution.
    Adaptive average pooling converts their final feature maps to one value
    per channel, so the classifier does not depend on input width or height.
    """

    def __init__(
        self,
        in_channels: int = 1,
        num_classes: int = 2,
        dropout: float = 0.30,
    ) -> None:
        super().__init__()
        if in_channels <= 0:
            raise ValueError("in_channels must be a positive integer.")
        if num_classes <= 0:
            raise ValueError("num_classes must be a positive integer.")
        if not 0.0 <= dropout < 1.0:
            raise ValueError("dropout must be in the range [0.0, 1.0).")

        # A convolution looks at small image neighborhoods and learns filters
        # for patterns such as edges or texture. Its output channels are called
        # feature maps: each map shows where one learned pattern was detected.
        # ReLU adds a non-linear step, allowing layers to learn richer patterns.
        # Max pooling downsamples each feature map, keeping strong local signals
        # while reducing later computation (helpful on this CPU-only machine).
        self.features = nn.Sequential(
            nn.Conv2d(in_channels, 16, kernel_size=3, padding=1),
            nn.ReLU(inplace=True),
            nn.Conv2d(16, 16, kernel_size=3, padding=1),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=2),

            nn.Conv2d(16, 32, kernel_size=3, padding=1),
            nn.ReLU(inplace=True),
            nn.Conv2d(32, 32, kernel_size=3, padding=1),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=2),

            nn.Conv2d(32, 64, kernel_size=3, padding=1),
            nn.ReLU(inplace=True),
            nn.Conv2d(64, 64, kernel_size=3, padding=1),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=2),
        )

        # Regardless of whether the input is 28, 64, or 128 pixels wide,
        # adaptive pooling makes the result 1x1 per feature map.
        self.pool = nn.AdaptiveAvgPool2d((1, 1))

        # The linear layer maps the 64 pooled features to one score per class.
        # These are raw logits; a training/evaluation caller can apply the
        # appropriate loss or probability conversion outside this model.
        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Dropout(p=dropout),
            nn.Linear(64, num_classes),
        )

    def forward(self, images: torch.Tensor) -> torch.Tensor:
        """Return one raw classification score for each requested class."""
        features = self.features(images)
        pooled = self.pool(features)
        return self.classifier(pooled)


def count_trainable_parameters(model: nn.Module) -> int:
    """Count parameters that an optimizer could update during training."""
    return sum(parameter.numel() for parameter in model.parameters() if parameter.requires_grad)

