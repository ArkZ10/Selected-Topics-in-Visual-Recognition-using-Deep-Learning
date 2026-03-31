"""
model.py
--------
ResNet-152 with Squeeze-and-Excitation (SE) channel attention.

Architecture
------------
Backbone   ResNet-152 pretrained on ImageNet-1K (V2 weights).
SE blocks  Injected after each of the four residual stages (layer1-layer4).
Head       Linear(2048->512) -> BN -> ReLU -> Dropout(0.4) -> Linear(512->N).

Reference
---------
Hu et al., "Squeeze-and-Excitation Networks", CVPR 2018.
https://arxiv.org/abs/1709.01507
"""

import torch
import torch.nn as nn
from torchvision.models import ResNet152_Weights, resnet152


class SEBlock(nn.Module):
    """Squeeze-and-Excitation channel attention block.

    Parameters
    ----------
    channels  : int  Number of input channels.
    reduction : int  Reduction ratio for the bottleneck FC layers (default 16).
    """

    def __init__(self, channels: int, reduction: int = 16):
        super().__init__()
        self.se = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Flatten(),
            nn.Linear(channels, channels // reduction),
            nn.ReLU(inplace=True),
            nn.Linear(channels // reduction, channels),
            nn.Sigmoid(),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x * self.se(x).view(x.size(0), -1, 1, 1)


class SELayer(nn.Module):
    """Wraps a ResNet residual stage and applies SE attention after it."""

    def __init__(self, layer: nn.Module, channels: int):
        super().__init__()
        self.layer = layer
        self.se = SEBlock(channels)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.se(self.layer(x))


def build_model(num_classes: int = 100) -> nn.Module:
    """Build ResNet-152 + SE with a custom classifier head.

    Parameters
    ----------
    num_classes : int  Number of output classes (default 100).

    Returns
    -------
    nn.Module  Model ready to be moved to a device with .to(device).
    """
    model = resnet152(weights=ResNet152_Weights.IMAGENET1K_V2)

    # Inject SE attention after each residual stage
    model.layer1 = SELayer(model.layer1, 256)
    model.layer2 = SELayer(model.layer2, 512)
    model.layer3 = SELayer(model.layer3, 1024)
    model.layer4 = SELayer(model.layer4, 2048)

    # Replace the original FC with a deeper classifier head
    model.fc = nn.Sequential(
        nn.Linear(2048, 512),
        nn.BatchNorm1d(512),
        nn.ReLU(inplace=True),
        nn.Dropout(0.4),
        nn.Linear(512, num_classes),
    )
    return model
