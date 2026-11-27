from __future__ import annotations

import argparse
import logging
import time
from dataclasses import fields
from pathlib import Path
from typing import Any, Sequence

import matplotlib.pyplot as plt
import numpy as np
import torch
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import confusion_matrix, f1_score
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

from .baselines import BottleneckMLPClassifier, ClassicalCNN, FeatureMLP, matched_hidden_dim, mlp_head_parameters
from .config import ANSATZE, DATASETS, DIFF_METHODS, MODELS, NOISE_LEVELS, ExperimentConfig
from .data import DataSplits, build_splits
from .hybrid_model import HybridQuantumClassifier
from .plotting import (
    plot_accuracy_comparison,
    plot_confusion_matrix,
    plot_feature_space,
    plot_noise_robustness,
    plot_training_curves,
)
from .quantum_circuit import QuantumCircuitConfig, draw_figure, draw_text
from .utils import get_logger, load_json, mean_std, save_json, set_seed

SHOT_LEVELS = (10, 100, 1000)
SHOT_NOISE_LEVELS = (0.0, 0.05)
HISTORY_KEYS = ("train_loss", "train_acc", "val_loss", "val_acc", "epoch_time")


def quantum_head_size(config: ExperimentConfig) -> int:
    circuit = QuantumCircuitConfig(
        n_qubits=config.n_features,
        n_layers=config.n_layers,
        n_outputs=config.n_classes,
        ansatz=config.ansatz,
    )
    return circuit.n_parameters + 2 * config.n_classes


def mlp_hidden_dim(config: ExperimentConfig) -> int:
    return matched_hidden_dim(quantum_head_size(config), config.n_features, config.n_classes)


def build_model(name: str, config: ExperimentConfig) -> nn.Module:
    if name == "hybrid":
        return HybridQuantumClassifier(
            n_classes=config.n_classes,
            n_features=config.n_features,
            n_layers=config.n_layers,
            ansatz=config.ansatz,
            reupload=config.reupload,
            diff_method=config.diff_method,
            noise_prob=config.train_noise,
            init_std=config.init_std,
            channels=config.channels,
            hidden_dim=config.hidden_dim,
            dropout=config.dropout,
        )
    if name == "cnn":
        return ClassicalCNN(config.n_classes, config.channels, config.hidden_dim, config.dropout)
    if name == "mlp":
        return BottleneckMLPClassifier(
            n_classes=config.n_classes,
            n_features=config.n_features,
            head_hidden_dim=mlp_hidden_dim(config),
            channels=config.channels,
            hidden_dim=config.hidden_dim,
            dropout=config.dropout,
        )
    raise ValueError(f"unknown model {name!r}; expected one of {MODELS}")


def build_optimizer(model: nn.Module, config: ExperimentConfig) -> torch.optim.Optimizer:
    if isinstance(model, HybridQuantumClassifier) and config.quantum_lr is not None:
        groups = [
            {"params": model.classical_parameters(), "lr": config.lr, "weight_decay": config.weight_decay},
            {"params": model.quantum_parameters(), "lr": config.quantum_lr, "weight_decay": 0.0},
        ]
    else:
        groups = [{"params": list(model.parameters()), "lr": config.lr, "weight_decay": config.weight_decay}]
    return torch.optim.AdamW(groups)


def run_epoch(
    model: nn.Module,
    loader: DataLoader,
    criterion: nn.Module,
    optimizer: torch.optim.Optimizer | None = None,
) -> tuple[float, float]:
    training = optimizer is not None
    model.train(training)
    total_loss, correct, count = 0.0, 0, 0
    with torch.set_grad_enabled(training):
        for x, y in loader:
            logits = model(x)
            loss = criterion(logits, y)
            if training:
                optimizer.zero_grad(set_to_none=True)
                loss.backward()
                optimizer.step()
            total_loss += loss.item() * len(y)
            correct += (logits.argmax(dim=1) == y).sum().item()
            count += len(y)
    return total_loss / count, correct / count


@torch.no_grad()
def predict(model: nn.Module, loader: DataLoader) -> tuple[np.ndarray, np.ndarray, float]:
    model.eval()
    logits, targets = [], []
    for x, y in loader:
        logits.append(model(x))
        targets.append(y)
    logits_t, targets_t = torch.cat(logits), torch.cat(targets)
    loss = nn.functional.cross_entropy(logits_t, targets_t).item()
    return logits_t.argmax(dim=1).numpy(), targets_t.numpy(), loss


def fit(
    model: nn.Module,
    train_loader: DataLoader,
    val_loader: DataLoader,
    config: ExperimentConfig,
    logger: logging.Logger,
    label: str,
) -> tuple[dict[str, list[float]], int]:
    optimizer = build_optimizer(model, config)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=config.epochs)
    criterion = nn.CrossEntropyLoss()
    history: dict[str, list[float]] = {key: [] for key in HISTORY_KEYS}
    best_state: dict[str, torch.Tensor] | None = None
    best_key, best_epoch = (-1.0, -float("inf")), 0

    for epoch in range(1, config.epochs + 1):
        start = time.perf_counter()
        train_loss, train_acc = run_epoch(model, train_loader, criterion, optimizer)
        val_loss, val_acc = run_epoch(model, val_loader, criterion)
        scheduler.step()
        elapsed = time.perf_counter() - start
        for key, value in zip(HISTORY_KEYS, (train_loss, train_acc, val_loss, val_acc, elapsed)):
            history[key].append(value)
        if (val_acc, -val_loss) > best_key:
            best_key, best_epoch = (val_acc, -val_loss), epoch
            best_state = {k: v.detach().clone() for k, v in model.state_dict().items()}
        logger.info(
            "%-6s epoch %2d/%d | train loss %.4f acc %6.2f%% | val loss %.4f acc %6.2f%% | %.1fs",
            label,
            epoch,
            config.epochs,
            train_loss,
            train_acc * 100,
            val_loss,
            val_acc * 100,
            elapsed,
        )

    if best_state is not None:
        model.load_state_dict(best_state)
    return history, best_epoch


@torch.no_grad()
def extract_features(model: nn.Module, dataset: TensorDataset) -> TensorDataset:
    model.eval()
    loader = DataLoader(dataset, batch_size=512, shuffle=False)
    feats, labels = zip(*((model.extract_features(x), y) for x, y in loader))
    return TensorDataset(torch.cat(feats), torch.cat(labels))


def train_probe(
    model: nn.Module,
    splits: DataSplits,
    config: ExperimentConfig,
    steps: int = 600,
) -> dict[str, Any]:
    train, val, test = (extract_features(model, s) for s in (splits.train, splits.val, splits.test))
    hidden = mlp_hidden_dim(config)
    torch.manual_seed(config.seed)
    probe = FeatureMLP(config.n_features, config.n_classes, hidden)
    optimizer = torch.optim.AdamW(probe.parameters(), lr=1e-2, weight_decay=config.weight_decay)
    best_acc, best_state = -1.0, None
    for step in range(steps):
        probe.train()
        loss = nn.functional.cross_entropy(probe(train.tensors[0]), train.tensors[1])
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        optimizer.step()
        if step % 10 == 0 or step == steps - 1:
            probe.eval()
            with torch.no_grad():
                acc = (probe(val.tensors[0]).argmax(1) == val.tensors[1]).float().mean().item()
            if acc > best_acc:
                best_acc, best_state = acc, {k: v.clone() for k, v in probe.state_dict().items()}
    probe.load_state_dict(best_state)
    probe.eval()
    with torch.no_grad():
        mlp_acc = (probe(test.tensors[0]).argmax(1) == test.tensors[1]).float().mean().item()

    linear = LogisticRegression(max_iter=2000)
    linear.fit(train.tensors[0].numpy(), train.tensors[1].numpy())
    linear_acc = float(linear.score(test.tensors[0].numpy(), test.tensors[1].numpy()))
    return {
        "test_accuracy": mlp_acc,
        "linear_test_accuracy": linear_acc,
        "params": {"head": mlp_head_parameters(config.n_features, hidden, config.n_classes)},
        "hidden_dim": hidden,
    }


def evaluate_noise(model: HybridQuantumClassifier, loader: DataLoader, levels: Sequence[float]) -> list[dict[str, float]]:
    original = model.quantum_head.config.noise_prob
    results = []
    for level in levels:
        model.set_noise(level)
        preds, targets, loss = predict(model, loader)
        results.append({"noise_prob": level, "accuracy": float((preds == targets).mean()), "loss": loss})
    model.set_noise(original)
    return results


@torch.no_grad()
def collect_expectations(model: HybridQuantumClassifier, loader: DataLoader) -> tuple[torch.Tensor, torch.Tensor]:
    model.eval()
    values, labels = zip(*((model.expectation_values(x), y) for x, y in loader))
    return torch.cat(values), torch.cat(labels)


def recalibrate_readout(model: HybridQuantumClassifier, loader: DataLoader, steps: int = 300, lr: float = 0.05) -> None:
    expectations, labels = collect_expectations(model, loader)
    scale = model.output_scale.detach().clone().requires_grad_(True)
    bias = model.output_bias.detach().clone().requires_grad_(True)
    optimizer = torch.optim.Adam([scale, bias], lr=lr)
    for _ in range(steps):
        optimizer.zero_grad(set_to_none=True)
        nn.functional.cross_entropy(expectations * scale + bias, labels).backward()
        optimizer.step()
    with torch.no_grad():
        model.output_scale.copy_(scale)
        model.output_bias.copy_(bias)


def evaluate_shots(
    model: HybridQuantumClassifier,
    loader: DataLoader,
    shots: Sequence[int],
    noise_levels: Sequence[float] = SHOT_NOISE_LEVELS,
) -> list[dict[str, float]]:
    original = model.quantum_head.config.noise_prob
    results = []
    for level in noise_levels:
        model.set_noise(level)
        for n_shots in shots:
            model.set_shots(n_shots)
            preds, targets, loss = predict(model, loader)
            results.append({"noise_prob": level, "shots": n_shots, "accuracy": float((preds == targets).mean()), "loss": loss})
    model.set_shots(None)
    model.set_noise(original)
    return results


def run_seed(
    config: ExperimentConfig,
    model_names: Sequence[str],
    logger: logging.Logger,
    noise_eval: bool = True,
    probe: bool = True,
) -> dict[str, Any]:
    seed_dir = config.run_dir / f"seed_{config.seed}"
    set_seed(config.seed)
    splits = build_splits(config)
    train_loader, val_loader, test_loader = splits.loaders(config.batch_size, config.seed)
    logger.info(
        "seed %d | %s | classes %s | train %d / val %d / test %d",
        config.seed,
        config.dataset,
        config.class_names,
        len(splits.train),
        len(splits.val),
        len(splits.test),
    )

    results: dict[str, Any] = {}
    for name in model_names:
        set_seed(config.seed)
        model = build_model(name, config)
        breakdown = model.parameter_breakdown()
        logger.info("%s | parameters %s", name, breakdown)

        start = time.perf_counter()
        history, best_epoch = fit(model, train_loader, val_loader, config, logger, name)
        train_time = time.perf_counter() - start

        preds, targets, test_loss = predict(model, test_loader)
        metrics: dict[str, Any] = {
            "val_accuracy": history["val_acc"][best_epoch - 1],
            "test_accuracy": float((preds == targets).mean()),
            "test_loss": test_loss,
            "macro_f1": float(f1_score(targets, preds, average="macro")),
            "best_epoch": best_epoch,
            "train_time_s": train_time,
            "mean_epoch_time_s": float(np.mean(history["epoch_time"])),
            "params": breakdown,
            "confusion_matrix": confusion_matrix(targets, preds, labels=list(range(config.n_classes))),
        }

        model_dir = seed_dir / name
        model_dir.mkdir(parents=True, exist_ok=True)
        torch.save(model.state_dict(), model_dir / "best_model.pt")

        if isinstance(model, HybridQuantumClassifier):
            metrics["circuit"] = model.quantum_head.config.describe()
            if noise_eval and config.train_noise == 0.0:
                metrics["noise_robustness"] = evaluate_noise(model, test_loader, NOISE_LEVELS)
                metrics["shot_robustness"] = evaluate_shots(model, test_loader, SHOT_LEVELS)
            test_features = extract_features(model, splits.test)
            np.savez_compressed(
                model_dir / "test_features.npz",
                features=test_features.tensors[0].numpy(),
                labels=test_features.tensors[1].numpy(),
            )
            if probe:
                results["probe"] = {"metrics": train_probe(model, splits, config)}
                logger.info(
                    "probe | MLP on frozen features %.2f%% | logistic regression %.2f%%",
                    results["probe"]["metrics"]["test_accuracy"] * 100,
                    results["probe"]["metrics"]["linear_test_accuracy"] * 100,
                )

        save_json(history, model_dir / "history.json")
        save_json(metrics, model_dir / "metrics.json")
        logger.info("%s | test accuracy %.2f%% | macro-F1 %.4f | %.1fs", name, metrics["test_accuracy"] * 100, metrics["macro_f1"], train_time)
        results[name] = {"metrics": metrics, "history": history}

    if "probe" in results:
        save_json(results["probe"]["metrics"], seed_dir / "probe.json")
    return results


def aggregate(per_seed: list[dict[str, Any]]) -> dict[str, Any]:
    names = [n for n in ("hybrid", "cnn", "mlp", "probe") if all(n in r for r in per_seed)]
    summary: dict[str, Any] = {}
    for name in names:
        metrics = [r[name]["metrics"] for r in per_seed]
        acc_mean, acc_std = mean_std([m["test_accuracy"] for m in metrics])
        entry: dict[str, Any] = {
            "test_accuracy_mean": acc_mean,
            "test_accuracy_std": acc_std,
            "test_accuracy_per_seed": [m["test_accuracy"] for m in metrics],
            "n_seeds": len(metrics),
        }
        if name == "probe":
            entry["linear_test_accuracy_mean"], entry["linear_test_accuracy_std"] = mean_std([m["linear_test_accuracy"] for m in metrics])
            entry["params"] = metrics[0]["params"]
        else:
            entry["macro_f1_mean"], entry["macro_f1_std"] = mean_std([m["macro_f1"] for m in metrics])
            entry["test_loss_mean"], entry["test_loss_std"] = mean_std([m["test_loss"] for m in metrics])
            entry["mean_epoch_time_s"] = float(np.mean([m["mean_epoch_time_s"] for m in metrics]))
            entry["params"] = metrics[0]["params"]
            entry["confusion_matrix_sum"] = np.sum([np.asarray(m["confusion_matrix"]) for m in metrics], axis=0)
        if "noise_robustness" in metrics[0]:
            entry["noise_robustness"] = {
                "levels": [row["noise_prob"] for row in metrics[0]["noise_robustness"]],
                "accuracy": [[row["accuracy"] for row in m["noise_robustness"]] for m in metrics],
                "loss": [[row["loss"] for row in m["noise_robustness"]] for m in metrics],
            }
            entry["shot_robustness"] = {
                "shots": [row["shots"] for row in metrics[0]["shot_robustness"]],
                "noise_prob": [row["noise_prob"] for row in metrics[0]["shot_robustness"]],
                "accuracy": [[row["accuracy"] for row in m["shot_robustness"]] for m in metrics],
            }
        if "circuit" in metrics[0]:
            entry["circuit"] = metrics[0]["circuit"]
        summary[name] = entry
    return summary


def summary_markdown(config: ExperimentConfig, summary: dict[str, Any]) -> str:
    labels = {
        "hybrid": "Hybrid CNN → VQC",
        "cnn": "Classical CNN",
        "mlp": "CNN → MLP (bottleneck)",
        "probe": "MLP probe (frozen hybrid features)",
    }
    lines = [
        f"### {config.title} — {', '.join(config.class_names)}",
        "",
        "| Model | Test accuracy (%) | Macro-F1 | Total params | Head params | s / epoch |",
        "|---|---|---|---|---|---|",
    ]
    for name, entry in summary.items():
        acc = f"{entry['test_accuracy_mean'] * 100:.2f} ± {entry['test_accuracy_std'] * 100:.2f}"
        if name == "probe":
            lines.append(f"| {labels[name]} | {acc} | — | — | {entry['params']['head']} | — |")
            continue
        f1 = f"{entry['macro_f1_mean']:.4f}"
        params = entry["params"]
        lines.append(
            f"| {labels[name]} | {acc} | {f1} | {params['total']:,} | {params['head']:,} | {entry['mean_epoch_time_s']:.2f} |"
        )
    if "probe" in summary:
        probe = summary["probe"]
        lines += [
            "",
            f"Logistic regression on the same frozen {config.n_features}-D hybrid features: "
            f"{probe['linear_test_accuracy_mean'] * 100:.2f} ± {probe['linear_test_accuracy_std'] * 100:.2f}%.",
        ]
    seeds = next(iter(summary.values()))["n_seeds"]
    lines += ["", f"Mean ± sample std over {seeds} seed(s)."]
    return "\n".join(lines) + "\n"


def make_figures(config: ExperimentConfig, per_seed: list[dict[str, Any]], summary: dict[str, Any]) -> None:
    figures = config.run_dir / "figures"
    title = config.title
    histories = {n: [r[n]["history"] for r in per_seed] for n in ("hybrid", "cnn", "mlp") if n in per_seed[0]}
    plt.close(plot_training_curves(histories, figures / "training_curves.png", title=title))

    rows = [
        {
            "model": name,
            "mean": entry["test_accuracy_mean"],
            "std": entry["test_accuracy_std"],
            "params": entry["params"].get("total"),
        }
        for name, entry in summary.items()
    ]
    plt.close(plot_accuracy_comparison({title: rows}, figures / "accuracy_comparison.png"))

    for name in ("hybrid", "cnn"):
        if name in summary:
            plt.close(
                plot_confusion_matrix(
                    summary[name]["confusion_matrix_sum"],
                    config.class_names,
                    figures / f"confusion_matrix_{name}.png",
                    title=f"{name.upper() if name == 'cnn' else 'Hybrid'} confusion matrix (all seeds)",
                )
            )

    hybrid = summary.get("hybrid", {})
    if "noise_robustness" in hybrid:
        references = {"cnn": summary["cnn"]["test_accuracy_mean"]} if "cnn" in summary else None
        plt.close(
            plot_noise_robustness(
                hybrid["noise_robustness"]["levels"],
                np.asarray(hybrid["noise_robustness"]["accuracy"]),
                figures / "noise_robustness.png",
                references=references,
                losses=np.asarray(hybrid["noise_robustness"]["loss"]),
            )
        )

    features_path = config.run_dir / f"seed_{config.seed}" / "hybrid" / "test_features.npz"
    if features_path.exists():
        data = np.load(features_path)
        plt.close(plot_feature_space(data["features"], data["labels"], config.class_names, figures / "feature_space.png"))


def rebuild_figures(run_dir: str | Path) -> None:
    run_dir = Path(run_dir)
    saved = load_json(run_dir / "summary.json")
    config = ExperimentConfig.from_dict(saved["config"])
    config.output_dir = str(run_dir.parent)
    summary = saved["models"]
    per_seed = [
        {name: {"history": load_json(run_dir / f"seed_{seed}" / name / "history.json")} for name in summary if name != "probe"}
        for seed in saved["seeds"]
    ]
    (run_dir / "summary.md").write_text(summary_markdown(config, summary))
    make_figures(config, per_seed, summary)


def save_circuit_artifacts(config: ExperimentConfig) -> None:
    set_seed(config.seed)
    model = build_model("hybrid", config)
    (config.run_dir / "circuit.txt").write_text(
        draw_text(model, level="top") + "\n\n" + draw_text(model, level="device") + "\n"
    )
    plt.close(draw_figure(model, config.run_dir / "figures" / "circuit.png", level="top"))
    plt.close(draw_figure(model, config.run_dir / "figures" / "circuit_decomposed.png", level="device"))


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="python -m src.train",
        description="Train a hybrid CNN → variational-quantum-circuit classifier and its classical baselines.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    defaults = ExperimentConfig()
    parser.add_argument("--config", type=Path, default=None, help="JSON file with ExperimentConfig fields (CLI flags override it)")
    parser.add_argument("--model", choices=(*MODELS, "all"), default="all")
    parser.add_argument("--seeds", type=int, nargs="+", default=None, help="one or more seeds; results are aggregated")
    parser.add_argument("--dataset", choices=DATASETS, default=None, help=f"default: {defaults.dataset}")
    parser.add_argument("--classes", type=int, nargs="+", default=None, help=f"default: {list(defaults.classes)}")
    parser.add_argument("--n-train-per-class", type=int, default=None, help=f"default: {defaults.n_train_per_class}")
    parser.add_argument("--n-val-per-class", type=int, default=None, help=f"default: {defaults.n_val_per_class}")
    parser.add_argument("--n-test-per-class", type=int, default=None, help="default: full test set")
    parser.add_argument("--batch-size", type=int, default=None, help=f"default: {defaults.batch_size}")
    parser.add_argument("--epochs", type=int, default=None, help=f"default: {defaults.epochs}")
    parser.add_argument("--lr", type=float, default=None, help=f"default: {defaults.lr}")
    parser.add_argument("--quantum-lr", type=float, default=None, help=f"default: {defaults.quantum_lr}")
    parser.add_argument("--weight-decay", type=float, default=None, help=f"default: {defaults.weight_decay}")
    parser.add_argument("--n-features", type=int, default=None, help=f"= number of qubits; default: {defaults.n_features}")
    parser.add_argument("--n-layers", type=int, default=None, help=f"default: {defaults.n_layers}")
    parser.add_argument("--ansatz", choices=ANSATZE, default=None, help=f"default: {defaults.ansatz}")
    parser.add_argument("--reupload", action="store_true", default=None, help="re-encode the features before every layer")
    parser.add_argument("--diff-method", choices=DIFF_METHODS, default=None, help=f"default: {defaults.diff_method}")
    parser.add_argument("--train-noise", type=float, default=None, help="depolarizing probability used during training")
    parser.add_argument("--init-std", type=float, default=None, help=f"std of the small-angle init; default: {defaults.init_std}")
    parser.add_argument("--uniform-init", action="store_true", help="use U[0, 2π) initialization instead of small angles")
    parser.add_argument("--data-dir", default=None, help=f"default: {defaults.data_dir}")
    parser.add_argument("--output-dir", default=None, help=f"default: {defaults.output_dir}")
    parser.add_argument("--tag", default=None, help="suffix appended to the run directory name")
    parser.add_argument("--no-noise-eval", action="store_true", help="skip noise and finite-shot evaluation")
    parser.add_argument("--quick", action="store_true", help="tiny smoke-test run (2 epochs, 64 images per class)")
    return parser


def resolve_config(args: argparse.Namespace) -> tuple[ExperimentConfig, list[int]]:
    values: dict[str, Any] = ExperimentConfig().to_dict()
    if args.config is not None:
        values.update(load_json(args.config))
    for f in fields(ExperimentConfig):
        cli_value = getattr(args, f.name, None)
        if cli_value is not None:
            values[f.name] = cli_value
    if args.uniform_init:
        values["init_std"] = None
    if args.quick:
        values.update(epochs=2, n_train_per_class=64, n_val_per_class=32, n_test_per_class=64)
        values["tag"] = values.get("tag") or "quick"
    seeds = args.seeds or [values["seed"]]
    values["seed"] = seeds[0]
    return ExperimentConfig.from_dict(values), seeds


def main(argv: Sequence[str] | None = None) -> dict[str, Any]:
    args = build_parser().parse_args(argv)
    config, seeds = resolve_config(args)
    model_names = list(MODELS) if args.model == "all" else [args.model]

    config.run_dir.mkdir(parents=True, exist_ok=True)
    logger = get_logger(config.run_dir / "train.log")
    config.save(config.run_dir / "config.json")
    logger.info("run directory: %s", config.run_dir)
    logger.info("config: %s", config.to_dict())

    if "hybrid" in model_names:
        save_circuit_artifacts(config)

    per_seed = []
    for seed in seeds:
        seed_config = ExperimentConfig.from_dict({**config.to_dict(), "seed": seed})
        per_seed.append(run_seed(seed_config, model_names, logger, noise_eval=not args.no_noise_eval))

    summary = aggregate(per_seed)
    save_json({"config": config.to_dict(), "seeds": seeds, "models": summary}, config.run_dir / "summary.json")
    markdown = summary_markdown(config, summary)
    (config.run_dir / "summary.md").write_text(markdown)
    make_figures(config, per_seed, summary)
    logger.info("summary\n%s", markdown)
    return summary


if __name__ == "__main__":
    main()
