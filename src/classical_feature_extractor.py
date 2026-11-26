from __future__ import annotations

import torch
from torch import nn


class ConvBlock(nn.Sequential):
    def __init__(self, in_channels: int, out_channels: int) -> None:
        super().__init__(
            nn.Conv2d(in_channels, out_channels, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2),
        )


class ConvBackbone(nn.Module):
    def __init__(self, channels: tuple[int, ...] = (8, 16), pooled_size: int = 4) -> None:
        super().__init__()
        widths = (1, *channels)
        self.blocks = nn.Sequential(*(ConvBlock(c_in, c_out) for c_in, c_out in zip(widths[:-1], widths[1:])))
        self.pool = nn.AdaptiveAvgPool2d(pooled_size)
        self.out_dim = channels[-1] * pooled_size * pooled_size

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return torch.flatten(self.pool(self.blocks(x)), start_dim=1)


class CNNFeatureExtractor(nn.Module):
    def __init__(
        self,
        n_features: int = 4,
        channels: tuple[int, ...] = (8, 16),
        hidden_dim: int = 32,
        dropout: float = 0.1,
        pooled_size: int = 4,
    ) -> None:
        super().__init__()
        self.n_features = n_features
        self.backbone = ConvBackbone(channels, pooled_size)
        self.projection = nn.Sequential(
            nn.Linear(self.backbone.out_dim, hidden_dim),
            nn.ReLU(inplace=True),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, n_features),
            nn.BatchNorm1d(n_features),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return torch.tanh(self.projection(self.backbone(x)))
