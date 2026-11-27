from __future__ import annotations

from typing import Any

import torch
from torch import nn

from .classical_feature_extractor import CNNFeatureExtractor
from .quantum_circuit import QuantumCircuitConfig, QuantumLayer
from .utils import count_parameters


class HybridQuantumClassifier(nn.Module):
    def __init__(
        self,
        n_classes: int,
        n_features: int = 4,
        n_layers: int = 2,
        ansatz: str = "strongly_entangling",
        reupload: bool = False,
        diff_method: str = "backprop",
        noise_prob: float = 0.0,
        init_std: float | None = 0.1,
        channels: tuple[int, ...] = (8, 16),
        hidden_dim: int = 32,
        dropout: float = 0.1,
        output_scale_init: float = 2.0,
    ) -> None:
        super().__init__()
        if n_classes > n_features:
            raise ValueError("each class is read out from one qubit, so n_classes <= n_features is required")
        self.feature_extractor = CNNFeatureExtractor(n_features, channels, hidden_dim, dropout)
        self.circuit_config = QuantumCircuitConfig(
            n_qubits=n_features,
            n_layers=n_layers,
            n_outputs=n_classes,
            ansatz=ansatz,
            reupload=reupload,
            diff_method=diff_method,
            noise_prob=noise_prob,
            init_std=init_std,
        )
        self.quantum_head = QuantumLayer(self.circuit_config)
        self.output_scale = nn.Parameter(torch.full((n_classes,), output_scale_init))
        self.output_bias = nn.Parameter(torch.zeros(n_classes))

    def extract_features(self, x: torch.Tensor) -> torch.Tensor:
        return self.feature_extractor(x)

    def expectation_values(self, x: torch.Tensor) -> torch.Tensor:
        return self.quantum_head(self.feature_extractor(x))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.expectation_values(x) * self.output_scale + self.output_bias

    def set_noise(self, noise_prob: float) -> None:
        self.quantum_head.reconfigure(noise_prob=noise_prob)

    def set_shots(self, shots: int | None) -> None:
        self.quantum_head.reconfigure(shots=shots)

    def quantum_parameters(self) -> list[nn.Parameter]:
        return [self.quantum_head.weights]

    def classical_parameters(self) -> list[nn.Parameter]:
        quantum_ids = {id(p) for p in self.quantum_parameters()}
        return [p for p in self.parameters() if id(p) not in quantum_ids]

    def parameter_breakdown(self) -> dict[str, int]:
        extractor = count_parameters(self.feature_extractor)
        circuit = count_parameters(self.quantum_head)
        scaling = self.output_scale.numel() + self.output_bias.numel()
        return {
            "feature_extractor": extractor,
            "quantum_circuit": circuit,
            "output_scaling": scaling,
            "head": circuit + scaling,
            "total": extractor + circuit + scaling,
        }

    def describe(self) -> dict[str, Any]:
        return {**self.quantum_head.config.describe(), **{f"params_{k}": v for k, v in self.parameter_breakdown().items()}}
