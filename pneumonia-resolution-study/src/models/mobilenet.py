"""Torchvision MobileNetV3-Small adapted for grayscale classification."""

from __future__ import annotations

import torch
from torch import nn
from torchvision.models import mobilenet_v3_small


class MobileNetV3Small(nn.Module):
    """MobileNetV3-Small initialized from scratch for one-channel images.

    The native feature extractor and classifier design are kept. Only the
    first convolution's input channels and final linear layer's output count
    are adapted for the requested dataset/task.
    """

    def __init__(
        self,
        in_channels: int = 1,
        num_classes: int = 2,
        dropout: float = 0.2,
    ) -> None:
        super().__init__()
        if in_channels <= 0:
            raise ValueError("in_channels must be a positive integer.")
        if num_classes <= 0:
            raise ValueError("num_classes must be a positive integer.")
        if not 0.0 <= dropout < 1.0:
            raise ValueError("dropout must be in the range [0.0, 1.0).")

        # weights=None means all parameters start with torchvision's standard
        # random initialization; no ImageNet pretrained weights are loaded.
        self.network = mobilenet_v3_small(weights=None)

        # Retain the original classifier layout and make its existing dropout
        # probability configurable instead of replacing the classifier block.
        classifier_dropout = self.network.classifier[-2]
        if not isinstance(classifier_dropout, nn.Dropout):
            raise TypeError("Unexpected dropout layer in torchvision classifier.")
        classifier_dropout.p = dropout

        # The first stem layer is the convolution inside features[0]. Build a
        # fresh layer with the same convolution settings, changing only its
        # input channel count. The grayscale input is consumed directly; it is
        # not copied into three channels.
        original_conv = self.network.features[0][0]
        if not isinstance(original_conv, nn.Conv2d):
            raise TypeError("Unexpected torchvision MobileNetV3-Small stem structure.")
        self.network.features[0][0] = nn.Conv2d(
            in_channels=in_channels,
            out_channels=original_conv.out_channels,
            kernel_size=original_conv.kernel_size,
            stride=original_conv.stride,
            padding=original_conv.padding,
            dilation=original_conv.dilation,
            groups=original_conv.groups,
            bias=original_conv.bias is not None,
            padding_mode=original_conv.padding_mode,
            device=original_conv.weight.device,
            dtype=original_conv.weight.dtype,
        )

        # Keep torchvision's existing classifier layers and replace only its
        # last Linear layer, so it returns one raw score (logit) per class.
        original_output = self.network.classifier[-1]
        if not isinstance(original_output, nn.Linear):
            raise TypeError("Unexpected final classifier layer in torchvision model.")
        self.network.classifier[-1] = nn.Linear(
            in_features=original_output.in_features,
            out_features=num_classes,
            bias=original_output.bias is not None,
            device=original_output.weight.device,
            dtype=original_output.weight.dtype,
        )

    def forward(self, images: torch.Tensor) -> torch.Tensor:
        """Return raw class scores (logits), without a final softmax."""
        return self.network(images)


def count_trainable_parameters(model: nn.Module) -> int:
    """Count parameters that are marked trainable."""
    return sum(parameter.numel() for parameter in model.parameters() if parameter.requires_grad)

