"""Perceptual loss (Johnson et al. 2016): VGG feature-matching for sharper output.

MSE/L1 compare raw pixels, which rewards the *average* and produces blur. A
perceptual loss instead compares the images in the feature space of a pretrained
VGG, which better tracks what humans see as sharp edges and structure. This is
the practical, widely-used form of "LPIPS-style" perceptual loss (LPIPS adds
learned per-layer calibration weights; here we use plain feature MSE).

`torchvision` is imported lazily inside the constructor so the default MSE
training path never needs it. The VGG weights download (~500 MB) on first use.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F


class PerceptualLoss(nn.Module):
    """Sum of MSE over several VGG16 feature layers, for images in [0, 1]."""

    def __init__(self, device="cpu", layers=(4, 9, 16, 23), weights=None):
        super().__init__()
        try:
            from torchvision import models
        except ImportError as e:  # pragma: no cover
            raise RuntimeError("LOSS='lpips' requires torchvision: run `uv sync`") from e

        vgg = models.vgg16(weights=models.VGG16_Weights.IMAGENET1K_V1).features
        vgg.eval()
        for p in vgg.parameters():
            p.requires_grad_(False)
        self.vgg = vgg

        # `layers` are exclusive slice endpoints; the target ReLU is the layer
        # just before each endpoint (relu1_2->3, relu2_2->8, relu3_3->15, relu4_3->22).
        self.targets = [end - 1 for end in layers]
        if weights is None:
            weights = (1.0,) * len(layers)
        self.weight_by_target = dict(zip(self.targets, weights))

        self.register_buffer("mean", torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1))
        self.register_buffer("std", torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1))
        self.to(device)

    def forward(self, x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
        # x, y: (B, C, H, W) in [0, 1] -> scalar feature-space loss
        x = (x - self.mean) / self.std
        y = (y - self.mean) / self.std
        loss = 0.0
        for i, layer in enumerate(self.vgg):
            x = layer(x)
            y = layer(y)
            if i in self.weight_by_target:
                loss = loss + self.weight_by_target[i] * F.mse_loss(x, y)
        return loss
