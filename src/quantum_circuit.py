from __future__ import annotations

import math
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any, Callable, Sequence

import matplotlib.pyplot as plt
import pennylane as qml
import torch
from torch import nn

ANSATZE = ("strongly_entangling", "hardware_efficient")


@dataclass(frozen=True)
class QuantumCircuitConfig:
    n_qubits: int = 4
    n_layers: int = 2
    n_outputs: int = 2
    ansatz: str = "strongly_entangling"
    reupload: bool = False
    diff_method: str = "backprop"
    noise_prob: float = 0.0
    shots: int | None = None
    input_scale: float = math.pi
    init_std: float | None = 0.1
    seed: int = 0

    def __post_init__(self) -> None:
        if self.ansatz not in ANSATZE:
            raise ValueError(f"ansatz must be one of {ANSATZE}, got {self.ansatz!r}")
        if not 1 <= self.n_outputs <= self.n_qubits:
            raise ValueError("n_outputs must be between 1 and n_qubits")
        if self.n_layers < 1:
            raise ValueError("n_layers must be >= 1")

    @property
    def weight_shape(self) -> tuple[int, ...]:
        if self.ansatz == "strongly_entangling":
            return tuple(qml.StronglyEntanglingLayers.shape(self.n_layers, self.n_qubits))
        return (self.n_layers, self.n_qubits, 2)

    @property
    def n_parameters(self) -> int:
        return math.prod(self.weight_shape)

    @property
    def n_encoding_layers(self) -> int:
        return self.n_layers if self.reupload else 1

    @property
    def device_name(self) -> str:
        return "default.mixed" if self.noise_prob > 0 else "default.qubit"

    @property
    def resolved_diff_method(self) -> str:
        if self.shots is not None:
            return "parameter-shift"
        if self.noise_prob > 0 and self.diff_method == "adjoint":
            return "backprop"
        return self.diff_method

    def describe(self) -> dict[str, Any]:
        return {
            "n_qubits": self.n_qubits,
            "n_layers": self.n_layers,
            "ansatz": self.ansatz,
            "data_reuploading": self.reupload,
            "encoding_layers": self.n_encoding_layers,
            "measured_qubits": self.n_outputs,
            "trainable_circuit_parameters": self.n_parameters,
            "device": self.device_name,
            "diff_method": self.resolved_diff_method,
            "noise_prob": self.noise_prob,
            "shots": self.shots,
        }


def entangler_ranges(n_qubits: int, n_layers: int) -> list[int]:
    if n_qubits < 2:
        return [0] * n_layers
    return [(layer % (n_qubits - 1)) + 1 for layer in range(n_layers)]


def ring_pairs(wires: Sequence[int]) -> list[tuple[int, int]]:
    if len(wires) < 2:
        return []
    if len(wires) == 2:
        return [(wires[0], wires[1])]
    return [(wires[i], wires[(i + 1) % len(wires)]) for i in range(len(wires))]


def hardware_efficient_layer(weights: torch.Tensor, wires: Sequence[int]) -> None:
    for i, wire in enumerate(wires):
        qml.RY(weights[..., i, 0], wires=wire)
        qml.RZ(weights[..., i, 1], wires=wire)
    for control, target in ring_pairs(wires):
        qml.CNOT(wires=[control, target])


def apply_ansatz_layer(config: QuantumCircuitConfig, weights: torch.Tensor, layer: int, wires: Sequence[int]) -> None:
    if config.ansatz == "strongly_entangling":
        ranges = entangler_ranges(config.n_qubits, config.n_layers)
        qml.StronglyEntanglingLayers(weights[..., layer : layer + 1, :, :], wires=wires, ranges=ranges[layer : layer + 1])
    else:
        hardware_efficient_layer(weights[..., layer, :, :], wires)


def apply_noise(config: QuantumCircuitConfig, wires: Sequence[int]) -> None:
    if config.noise_prob > 0:
        for wire in wires:
            qml.DepolarizingChannel(config.noise_prob, wires=wire)


def make_circuit(config: QuantumCircuitConfig) -> Callable[[torch.Tensor, torch.Tensor], list]:
    wires = list(range(config.n_qubits))

    def circuit(inputs: torch.Tensor, weights: torch.Tensor) -> list:
        for layer in range(config.n_layers):
            if layer == 0 or config.reupload:
                qml.AngleEmbedding(inputs * config.input_scale, wires=wires, rotation="Y")
            apply_ansatz_layer(config, weights, layer, wires)
            apply_noise(config, wires)
        return [qml.expval(qml.PauliZ(wire)) for wire in range(config.n_outputs)]

    return circuit


def build_qnode(config: QuantumCircuitConfig, device: Any | None = None) -> qml.QNode:
    if device is None:
        device_kwargs = {"seed": config.seed} if config.shots is not None else {}
        device = qml.device(config.device_name, wires=config.n_qubits, **device_kwargs)
    qnode = qml.QNode(make_circuit(config), device, interface="torch", diff_method=config.resolved_diff_method)
    if config.shots is not None:
        qnode = qml.set_shots(qnode, shots=config.shots)
    return qnode


def initial_weights(config: QuantumCircuitConfig, generator: torch.Generator | None = None) -> torch.Tensor:
    shape = config.weight_shape
    if config.init_std is None:
        return torch.rand(shape, generator=generator) * 2 * math.pi
    return torch.randn(shape, generator=generator) * config.init_std


class QuantumLayer(nn.Module):
    def __init__(self, config: QuantumCircuitConfig) -> None:
        super().__init__()
        self.config = config
        self.weights = nn.Parameter(initial_weights(config))
        self.qnode = build_qnode(config)

    def reconfigure(self, **changes: Any) -> None:
        self.config = replace(self.config, **changes)
        self.qnode = build_qnode(self.config)

    def set_device(self, device: Any) -> None:
        self.qnode = build_qnode(self.config, device=device)

    def forward(self, inputs: torch.Tensor) -> torch.Tensor:
        outputs = self.qnode(inputs, self.weights)
        return torch.stack(list(outputs), dim=-1).to(inputs.dtype)

    def extra_repr(self) -> str:
        c = self.config
        return f"n_qubits={c.n_qubits}, n_layers={c.n_layers}, ansatz={c.ansatz}, reupload={c.reupload}, params={c.n_parameters}"


def _as_layer(module: nn.Module) -> QuantumLayer:
    if isinstance(module, QuantumLayer):
        return module
    if isinstance(getattr(module, "quantum_head", None), QuantumLayer):
        return module.quantum_head
    raise TypeError("expected a QuantumLayer or a model with a `quantum_head` QuantumLayer")


def _drawing_qnode(layer: QuantumLayer) -> qml.QNode:
    return build_qnode(replace(layer.config, noise_prob=0.0, shots=None, diff_method="backprop"))


def _example_inputs(config: QuantumCircuitConfig) -> torch.Tensor:
    return torch.linspace(-0.5, 0.5, config.n_qubits)


def draw_text(module: nn.Module, level: str = "top", decimals: int | None = 2) -> str:
    layer = _as_layer(module)
    qnode = _drawing_qnode(layer)
    return qml.draw(qnode, level=level, decimals=decimals, max_length=200)(
        _example_inputs(layer.config), layer.weights.detach()
    )


def draw_figure(module: nn.Module, path: str | Path | None = None, level: str = "top") -> plt.Figure:
    layer = _as_layer(module)
    qnode = _drawing_qnode(layer)
    fig, _ = qml.draw_mpl(qnode, level=level, decimals=None, style="pennylane")(
        _example_inputs(layer.config), layer.weights.detach()
    )
    if path is not None:
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(path, dpi=200, bbox_inches="tight")
    return fig


def gradient_variance(
    n_qubits: int,
    n_layers: int,
    init_std: float | None,
    ansatz: str = "strongly_entangling",
    n_samples: int = 200,
    seed: int = 0,
) -> dict[str, float]:
    config = QuantumCircuitConfig(n_qubits=n_qubits, n_layers=n_layers, n_outputs=1, ansatz=ansatz, init_std=init_std)
    wires = list(range(n_qubits))
    device = qml.device("default.qubit", wires=n_qubits)

    @qml.qnode(device, interface="torch", diff_method="backprop")
    def cost(weights: torch.Tensor) -> Any:
        for layer in range(n_layers):
            apply_ansatz_layer(config, weights, layer, wires)
        return qml.expval(qml.PauliZ(0))

    generator = torch.Generator().manual_seed(seed)
    weights = torch.stack([initial_weights(config, generator) for _ in range(n_samples)]).requires_grad_(True)
    cost(weights).sum().backward()
    grads = weights.grad.reshape(n_samples, -1)
    return {
        "n_qubits": n_qubits,
        "n_layers": n_layers,
        "mean_variance": grads.var(dim=0).mean().item(),
        "median_variance": grads.var(dim=0).median().item(),
    }
