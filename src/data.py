from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import torch
from torch.utils.data import DataLoader, TensorDataset
from torchvision import datasets

from .config import ExperimentConfig

NORMALIZATION = {
    "mnist": (0.1307, 0.3081),
    "fashion_mnist": (0.2860, 0.3530),
}

_DATASET_CLASSES = {
    "mnist": datasets.MNIST,
    "fashion_mnist": datasets.FashionMNIST,
}


@dataclass
class DataSplits:
    train: TensorDataset
    val: TensorDataset
    test: TensorDataset
    class_names: list[str]

    def loaders(self, batch_size: int, seed: int) -> tuple[DataLoader, DataLoader, DataLoader]:
        generator = torch.Generator().manual_seed(seed)
        train = DataLoader(self.train, batch_size=batch_size, shuffle=True, generator=generator)
        val = DataLoader(self.val, batch_size=256, shuffle=False)
        test = DataLoader(self.test, batch_size=256, shuffle=False)
        return train, val, test


def load_raw(dataset: str, train: bool, data_dir: str | Path = "data") -> tuple[torch.Tensor, torch.Tensor]:
    source = _DATASET_CLASSES[dataset](root=str(data_dir), train=train, download=True)
    images = source.data.float().div(255.0).unsqueeze(1)
    return images, source.targets.clone()


def normalize(images: torch.Tensor, dataset: str) -> torch.Tensor:
    mean, std = NORMALIZATION[dataset]
    return (images - mean) / std


def _per_class_indices(
    targets: torch.Tensor,
    classes: tuple[int, ...],
    generator: torch.Generator,
) -> dict[int, torch.Tensor]:
    result = {}
    for label in classes:
        candidates = torch.nonzero(targets == label, as_tuple=False).flatten()
        result[label] = candidates[torch.randperm(len(candidates), generator=generator)]
    return result


def _gather(
    images: torch.Tensor,
    targets: torch.Tensor,
    indices: list[torch.Tensor],
    label_map: dict[int, int],
    dataset: str,
) -> TensorDataset:
    index = torch.cat(indices)
    x = normalize(images[index], dataset)
    y = torch.tensor([label_map[int(t)] for t in targets[index]], dtype=torch.long)
    return TensorDataset(x, y)


def build_splits(config: ExperimentConfig) -> DataSplits:
    generator = torch.Generator().manual_seed(config.seed)
    label_map = {label: i for i, label in enumerate(config.classes)}

    train_images, train_targets = load_raw(config.dataset, True, config.data_dir)
    test_images, test_targets = load_raw(config.dataset, False, config.data_dir)

    train_pool = _per_class_indices(train_targets, config.classes, generator)
    test_pool = _per_class_indices(test_targets, config.classes, generator)

    n_train, n_val = config.n_train_per_class, config.n_val_per_class
    for label, pool in train_pool.items():
        if len(pool) < n_train + n_val:
            raise ValueError(f"class {label} has only {len(pool)} training images")

    train_idx = [pool[:n_train] for pool in train_pool.values()]
    val_idx = [pool[n_train : n_train + n_val] for pool in train_pool.values()]
    test_idx = [pool[: config.n_test_per_class] if config.n_test_per_class else pool for pool in test_pool.values()]

    return DataSplits(
        train=_gather(train_images, train_targets, train_idx, label_map, config.dataset),
        val=_gather(train_images, train_targets, val_idx, label_map, config.dataset),
        test=_gather(test_images, test_targets, test_idx, label_map, config.dataset),
        class_names=config.class_names,
    )
