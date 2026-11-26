from __future__ import annotations

import json
from dataclasses import asdict, dataclass, fields
from pathlib import Path
from typing import Any

DATASETS = ("mnist", "fashion_mnist")
MODELS = ("hybrid", "cnn", "mlp")
ANSATZE = ("strongly_entangling", "hardware_efficient")
DIFF_METHODS = ("backprop", "adjoint", "parameter-shift")

CLASS_NAMES = {
    "mnist": tuple(str(digit) for digit in range(10)),
    "fashion_mnist": (
        "T-shirt/top",
        "Trouser",
        "Pullover",
        "Dress",
        "Coat",
        "Sandal",
        "Shirt",
        "Sneaker",
        "Bag",
        "Ankle boot",
    ),
}

NOISE_LEVELS = (0.0, 0.005, 0.01, 0.02, 0.05, 0.1)


@dataclass
class ExperimentConfig:
    dataset: str = "mnist"
    classes: tuple[int, ...] = (0, 1)
    n_train_per_class: int = 500
    n_val_per_class: int = 100
    n_test_per_class: int | None = None
    batch_size: int = 32
    epochs: int = 15
    lr: float = 1e-2
    quantum_lr: float | None = 5e-2
    weight_decay: float = 1e-4
    n_features: int = 4
    n_layers: int = 6
    ansatz: str = "strongly_entangling"
    reupload: bool = False
    diff_method: str = "backprop"
    train_noise: float = 0.0
    init_std: float | None = 0.1
    hidden_dim: int = 32
    channels: tuple[int, ...] = (8, 16)
    dropout: float = 0.1
    seed: int = 0
    data_dir: str = "data"
    output_dir: str = "results"
    tag: str = ""

    def __post_init__(self) -> None:
        self.classes = tuple(int(c) for c in self.classes)
        self.channels = tuple(int(c) for c in self.channels)
        if self.dataset not in DATASETS:
            raise ValueError(f"dataset must be one of {DATASETS}, got {self.dataset!r}")
        if self.ansatz not in ANSATZE:
            raise ValueError(f"ansatz must be one of {ANSATZE}, got {self.ansatz!r}")
        if self.diff_method not in DIFF_METHODS:
            raise ValueError(f"diff_method must be one of {DIFF_METHODS}, got {self.diff_method!r}")
        if len(set(self.classes)) != len(self.classes) or len(self.classes) < 2:
            raise ValueError("classes must contain at least two distinct labels")
        if any(c < 0 or c > 9 for c in self.classes):
            raise ValueError("class labels must be in [0, 9]")
        if self.n_classes > self.n_features:
            raise ValueError(
                f"{self.n_classes} classes need at least {self.n_classes} qubits; "
                f"increase n_features (currently {self.n_features})"
            )
        if not 0.0 <= self.train_noise < 1.0:
            raise ValueError("train_noise must be in [0, 1)")

    @property
    def n_classes(self) -> int:
        return len(self.classes)

    @property
    def task(self) -> str:
        return "binary" if self.n_classes == 2 else "multiclass"

    @property
    def class_names(self) -> list[str]:
        return [CLASS_NAMES[self.dataset][c] for c in self.classes]

    @property
    def title(self) -> str:
        dataset = "MNIST" if self.dataset == "mnist" else "Fashion-MNIST"
        if self.n_classes == 2:
            return f"{dataset} · {self.class_names[0]} vs {self.class_names[1]}"
        return f"{dataset} · {self.n_classes} classes ({', '.join(map(str, self.classes))})"

    @property
    def run_name(self) -> str:
        name = f"{self.dataset}_{self.task}_{'-'.join(map(str, self.classes))}"
        return f"{name}_{self.tag}" if self.tag else name

    @property
    def run_dir(self) -> Path:
        return Path(self.output_dir) / self.run_name

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    def save(self, path: str | Path) -> None:
        Path(path).write_text(json.dumps(self.to_dict(), indent=2))

    @classmethod
    def from_dict(cls, values: dict[str, Any]) -> "ExperimentConfig":
        known = {f.name for f in fields(cls)}
        return cls(**{k: v for k, v in values.items() if k in known})

    @classmethod
    def load(cls, path: str | Path) -> "ExperimentConfig":
        return cls.from_dict(json.loads(Path(path).read_text()))
