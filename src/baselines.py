from __future__ import annotations

import torch
from torch import nn

from .classical_feature_extractor import ConvBackbone, CNNFeatureExtractor
from .utils import count_parameters


def mlp_head_parameters(n_features: int, hidden_dim: int, n_classes: int) -> int:
    return (n_features + 1) * hidden_dim + (hidden_dim + 1) * n_classes


def matched_hidden_dim(target_parameters: int, n_features: int, n_classes: int) -> int:
    hidden = max(1, round((target_parameters - n_classes) / (n_features + 1 + n_classes)))
    return hidden


class ClassicalCNN(nn.Module):
    def __init__(
        self,
        n_classes: int,
        channels: tuple[int, ...] = (8, 16),
        hidden_dim: int = 32,
        dropout: float = 0.1,
        pooled_size: int = 4,
    ) -> None:
        super().__init__()
        self.backbone = ConvBackbone(channels, pooled_size)
        self.embedding = nn.Sequential(
            nn.Linear(self.backbone.out_dim, hidden_dim),
            nn.ReLU(inplace=True),
            nn.Dropout(dropout),
        )
        self.classifier = nn.Linear(hidden_dim, n_classes)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.classifier(self.embedding(self.backbone(x)))

    def parameter_breakdown(self) -> dict[str, int]:
        extractor = count_parameters(self.backbone) + count_parameters(self.embedding)
        head = count_parameters(self.classifier)
        return {"feature_extractor": extractor, "head": head, "total": extractor + head}


class FeatureMLP(nn.Module):
    def __init__(self, n_features: int, n_classes: int, hidden_dim: int) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(n_features, hidden_dim),
            nn.Tanh(),
            nn.Linear(hidden_dim, n_classes),
        )

    def forward(self, features: torch.Tensor) -> torch.Tensor:
        return self.net(features)


class BottleneckMLPClassifier(nn.Module):
    def __init__(
        self,
        n_classes: int,
        n_features: int = 4,
        head_hidden_dim: int = 4,
        channels: tuple[int, ...] = (8, 16),
        hidden_dim: int = 32,
        dropout: float = 0.1,
    ) -> None:
        super().__init__()
        self.feature_extractor = CNNFeatureExtractor(n_features, channels, hidden_dim, dropout)
        self.head = FeatureMLP(n_features, n_classes, head_hidden_dim)

    def extract_features(self, x: torch.Tensor) -> torch.Tensor:
        return self.feature_extractor(x)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.head(self.feature_extractor(x))

    def parameter_breakdown(self) -> dict[str, int]:
        extractor = count_parameters(self.feature_extractor)
        head = count_parameters(self.head)
        return {"feature_extractor": extractor, "head": head, "total": extractor + head}
