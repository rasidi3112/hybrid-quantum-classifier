from __future__ import annotations

import sys
from itertools import combinations
from pathlib import Path
from typing import Sequence

import matplotlib

if "ipykernel" not in sys.modules:
    matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.ticker import MaxNLocator

SURFACE = "#ffffff"
TEXT_PRIMARY = "#0b0b0b"
TEXT_SECONDARY = "#52514e"
GRID = "#e6e5e1"
SERIES = ("#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4", "#008300", "#6250d6", "#e34948")
MARKERS = ("o", "s", "^", "D", "v", "P", "X", "*")

MODEL_ORDER = ("hybrid", "cnn", "mlp", "probe")
MODEL_COLORS = dict(zip(MODEL_ORDER, SERIES))
MODEL_LABELS = {
    "hybrid": "Hybrid CNN → VQC",
    "cnn": "Classical CNN",
    "mlp": "CNN → MLP (bottleneck)",
    "probe": "MLP probe on frozen hybrid features",
}


def apply_style() -> None:
    plt.rcParams.update(
        {
            "figure.facecolor": SURFACE,
            "axes.facecolor": SURFACE,
            "savefig.facecolor": SURFACE,
            "axes.edgecolor": GRID,
            "axes.labelcolor": TEXT_SECONDARY,
            "axes.titlecolor": TEXT_PRIMARY,
            "axes.titlesize": 12,
            "axes.titleweight": "bold",
            "axes.titlelocation": "left",
            "axes.labelsize": 10,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.grid": True,
            "axes.axisbelow": True,
            "grid.color": GRID,
            "grid.linewidth": 0.8,
            "grid.linestyle": "-",
            "xtick.color": TEXT_SECONDARY,
            "ytick.color": TEXT_SECONDARY,
            "xtick.labelsize": 9,
            "ytick.labelsize": 9,
            "legend.frameon": False,
            "legend.fontsize": 9,
            "lines.linewidth": 2.0,
            "lines.solid_capstyle": "round",
            "font.family": "sans-serif",
            "figure.dpi": 110,
            "savefig.dpi": 200,
        }
    )


def _save(fig: plt.Figure, path: str | Path | None) -> plt.Figure:
    if path is not None:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(path, bbox_inches="tight")
    return fig


def _ordered(names: Sequence[str]) -> list[str]:
    return [n for n in MODEL_ORDER if n in names] + [n for n in names if n not in MODEL_ORDER]


def _mean_std_curves(runs: list[dict[str, list[float]]], key: str) -> tuple[np.ndarray, np.ndarray]:
    length = min(len(run[key]) for run in runs)
    values = np.array([run[key][:length] for run in runs], dtype=float)
    return values.mean(axis=0), values.std(axis=0)


def plot_training_curves(
    histories: dict[str, list[dict[str, list[float]]]],
    path: str | Path | None = None,
    title: str | None = None,
) -> plt.Figure:
    apply_style()
    fig, (ax_loss, ax_acc) = plt.subplots(1, 2, figsize=(11, 4))
    for name in _ordered(list(histories)):
        runs = histories[name]
        color = MODEL_COLORS.get(name, SERIES[-1])
        label = MODEL_LABELS.get(name, name)
        epochs = np.arange(1, min(len(r["val_loss"]) for r in runs) + 1)
        train_mean, _ = _mean_std_curves(runs, "train_loss")
        val_mean, val_std = _mean_std_curves(runs, "val_loss")
        acc_mean, acc_std = _mean_std_curves(runs, "val_acc")
        ax_loss.plot(epochs, train_mean, color=color, linewidth=1.2, linestyle=":", alpha=0.9)
        ax_loss.plot(epochs, val_mean, color=color, label=label)
        ax_loss.fill_between(epochs, val_mean - val_std, val_mean + val_std, color=color, alpha=0.1, linewidth=0)
        ax_acc.plot(epochs, acc_mean * 100, color=color, label=label)
        ax_acc.fill_between(epochs, (acc_mean - acc_std) * 100, (acc_mean + acc_std) * 100, color=color, alpha=0.1, linewidth=0)
    ax_loss.set_title("Cross-entropy loss")
    ax_loss.set_xlabel("Epoch")
    ax_loss.set_ylabel("Loss (solid: validation, dotted: train)")
    ax_acc.set_title("Validation accuracy")
    ax_acc.set_xlabel("Epoch")
    ax_acc.set_ylabel("Accuracy (%)")
    ax_acc.legend(loc="lower right")
    for ax in (ax_loss, ax_acc):
        ax.xaxis.set_major_locator(MaxNLocator(integer=True))
    if title:
        fig.suptitle(title, x=0.01, ha="left", fontsize=13, fontweight="bold", color=TEXT_PRIMARY)
    fig.tight_layout()
    return _save(fig, path)


def plot_accuracy_comparison(
    panels: dict[str, list[dict]],
    path: str | Path | None = None,
    title: str | None = None,
) -> plt.Figure:
    apply_style()
    n_panels = len(panels)
    n_cols = min(2, n_panels)
    n_rows = int(np.ceil(n_panels / n_cols))
    fig, axes = plt.subplots(n_rows, n_cols, figsize=(6.2 * n_cols, 0.55 * 4 * n_rows + 1.4 * n_rows), squeeze=False)
    for ax, (panel_title, rows) in zip(axes.flat, panels.items()):
        rows = sorted(rows, key=lambda r: MODEL_ORDER.index(r["model"]) if r["model"] in MODEL_ORDER else 99)
        positions = np.arange(len(rows))[::-1]
        lows, highs = [], []
        for y, row in zip(positions, rows):
            mean, std = row["mean"] * 100, row["std"] * 100
            color = MODEL_COLORS.get(row["model"], SERIES[-1])
            ax.errorbar(mean, y, xerr=std, fmt="none", ecolor=color, elinewidth=2, capsize=0)
            ax.scatter(mean, y, s=70, color=color, edgecolor=SURFACE, linewidth=2, zorder=3)
            ax.annotate(
                f"{mean:.2f} ± {std:.2f}",
                (mean + std, y),
                xytext=(8, 0),
                textcoords="offset points",
                va="center",
                fontsize=9,
                color=TEXT_PRIMARY,
            )
            lows.append(mean - std)
            highs.append(mean + std)
        labels = [f"{MODEL_LABELS.get(r['model'], r['model'])}\n{r['params']:,} params" if r.get("params") else MODEL_LABELS.get(r["model"], r["model"]) for r in rows]
        ax.set_yticks(positions, labels)
        ax.grid(axis="y", visible=False)
        spread = max(max(highs) - min(lows), 0.4)
        lo = max(0.0, min(lows) - 0.25 * spread)
        hi = max(highs) + 0.6 * spread
        ax.set_xlim(lo, hi)
        ax.set_xticks([t for t in ax.get_xticks() if lo <= t <= 100.0])
        ax.set_xlabel("Test accuracy (%) — mean ± std over seeds")
        ax.set_title(panel_title)
    for ax in list(axes.flat)[n_panels:]:
        ax.set_visible(False)
    if title:
        fig.suptitle(title, x=0.01, ha="left", fontsize=13, fontweight="bold", color=TEXT_PRIMARY)
    fig.tight_layout(w_pad=4.0, h_pad=2.5)
    return _save(fig, path)


def plot_confusion_matrix(
    matrix: np.ndarray,
    class_names: Sequence[str],
    path: str | Path | None = None,
    title: str = "Confusion matrix",
) -> plt.Figure:
    apply_style()
    matrix = np.asarray(matrix, dtype=float)
    normalized = matrix / matrix.sum(axis=1, keepdims=True).clip(min=1)
    size = 1.1 * len(class_names) + 1.8
    fig, ax = plt.subplots(figsize=(size + 0.8, size))
    image = ax.imshow(normalized, cmap="Blues", vmin=0, vmax=1)
    ax.grid(False)
    ticks = np.arange(len(class_names))
    ax.set_xticks(ticks, class_names, rotation=30, ha="right")
    ax.set_yticks(ticks, class_names)
    ax.set_xlabel("Predicted")
    ax.set_ylabel("True")
    for i in range(len(class_names)):
        for j in range(len(class_names)):
            value = normalized[i, j]
            ax.text(
                j,
                i,
                f"{value * 100:.1f}%\n({int(matrix[i, j])})",
                ha="center",
                va="center",
                fontsize=8.5,
                color=SURFACE if value > 0.6 else TEXT_PRIMARY,
            )
    fig.colorbar(image, ax=ax, fraction=0.046, pad=0.04, label="Row-normalized rate")
    ax.set_title(title)
    fig.tight_layout()
    return _save(fig, path)


def plot_noise_robustness(
    noise_levels: Sequence[float],
    accuracies: np.ndarray,
    path: str | Path | None = None,
    references: dict[str, float] | None = None,
    losses: np.ndarray | None = None,
    title: str = "Hybrid model under depolarizing noise (evaluation only)",
) -> plt.Figure:
    apply_style()
    levels = np.asarray(noise_levels, dtype=float)
    panels = [("Test accuracy (%)", np.atleast_2d(np.asarray(accuracies, dtype=float)) * 100)]
    if losses is not None:
        panels.append(("Test cross-entropy", np.atleast_2d(np.asarray(losses, dtype=float))))
    fig, axes = plt.subplots(1, len(panels), figsize=(6.2 * len(panels), 4), squeeze=False)
    color = MODEL_COLORS["hybrid"]
    for ax, (ylabel, values) in zip(axes.flat, panels):
        mean, std = values.mean(axis=0), values.std(axis=0)
        upper = np.minimum(mean + std, 100.0) if "accuracy" in ylabel else mean + std
        ax.plot(levels, mean, color=color, marker="o", markersize=7, markeredgecolor=SURFACE, markeredgewidth=2, label=MODEL_LABELS["hybrid"])
        ax.fill_between(levels, mean - std, upper, color=color, alpha=0.1, linewidth=0)
        suffix = "%" if "accuracy" in ylabel else ""
        ax.annotate(f"{mean[-1]:.2f}{suffix}", (levels[-1], mean[-1]), xytext=(6, 0), textcoords="offset points", va="center", fontsize=9, color=TEXT_PRIMARY)
        ax.set_xlabel("Depolarizing probability per qubit per layer")
        ax.set_ylabel(ylabel)
    ax_acc = axes.flat[0]
    for i, (name, value) in enumerate((references or {}).items()):
        ref_color = MODEL_COLORS.get(name, SERIES[(i + 1) % len(SERIES)])
        ax_acc.axhline(value * 100, color=ref_color, linewidth=1.2, label=f"{MODEL_LABELS.get(name, name)} (noiseless)")
    ax_acc.legend(loc="lower left")
    fig.suptitle(title, x=0.01, ha="left", fontsize=13, fontweight="bold", color=TEXT_PRIMARY)
    fig.tight_layout()
    return _save(fig, path)


def plot_feature_space(
    features: np.ndarray,
    labels: np.ndarray,
    class_names: Sequence[str],
    path: str | Path | None = None,
    title: str = "CNN features fed to the quantum circuit (test set)",
    max_points: int = 1500,
    seed: int = 0,
) -> plt.Figure:
    apply_style()
    features, labels = np.asarray(features), np.asarray(labels)
    if len(features) > max_points:
        keep = np.random.default_rng(seed).choice(len(features), max_points, replace=False)
        features, labels = features[keep], labels[keep]
    pairs = list(combinations(range(min(features.shape[1], 4)), 2))
    n_cols = min(3, len(pairs))
    n_rows = int(np.ceil(len(pairs) / n_cols))
    fig, axes = plt.subplots(n_rows, n_cols, figsize=(3.6 * n_cols, 3.4 * n_rows), squeeze=False)
    for ax, (i, j) in zip(axes.flat, pairs):
        for c, name in enumerate(class_names):
            mask = labels == c
            ax.scatter(
                features[mask, i] * np.pi,
                features[mask, j] * np.pi,
                s=14,
                marker=MARKERS[c % len(MARKERS)],
                color=SERIES[c % len(SERIES)],
                alpha=0.55,
                linewidth=0,
                label=name,
            )
        ax.set_xlabel(f"θ{i} = π·x{i}")
        ax.set_ylabel(f"θ{j} = π·x{j}")
        ax.set_xlim(-np.pi * 1.05, np.pi * 1.05)
        ax.set_ylim(-np.pi * 1.05, np.pi * 1.05)
        ax.set_aspect("equal")
    for ax in list(axes.flat)[len(pairs):]:
        ax.set_visible(False)
    handles, names = axes.flat[0].get_legend_handles_labels()
    fig.legend(handles, names, loc="upper right", ncol=len(class_names), markerscale=1.8)
    fig.suptitle(title, x=0.01, ha="left", fontsize=13, fontweight="bold", color=TEXT_PRIMARY)
    fig.tight_layout(rect=(0, 0, 1, 0.94))
    return _save(fig, path)


def plot_gradient_variance(
    results: dict[str, list[dict]],
    path: str | Path | None = None,
    title: str = "Gradient variance vs. circuit width (depth = 2·n_qubits)",
) -> plt.Figure:
    apply_style()
    fig, ax = plt.subplots(figsize=(7, 4))
    for i, (label, rows) in enumerate(results.items()):
        x = [r["n_qubits"] for r in rows]
        y = [r["mean_variance"] for r in rows]
        ax.semilogy(x, y, color=SERIES[i], marker=MARKERS[i], markersize=7, markeredgecolor=SURFACE, markeredgewidth=2, label=label)
    ax.set_xlabel("Number of qubits")
    ax.set_ylabel("Var[∂⟨Z₀⟩/∂θ] (mean over parameters)")
    ax.set_title(title)
    ax.legend()
    fig.tight_layout()
    return _save(fig, path)


def plot_sample_grid(
    images: np.ndarray,
    labels: np.ndarray,
    class_names: Sequence[str],
    path: str | Path | None = None,
    per_class: int = 8,
    title: str | None = None,
) -> plt.Figure:
    apply_style()
    classes = sorted(set(int(l) for l in labels))
    fig, axes = plt.subplots(len(classes), per_class, figsize=(per_class * 0.9, len(classes) * 0.95))
    axes = np.atleast_2d(axes)
    for row, c in enumerate(classes):
        idx = np.flatnonzero(labels == c)[:per_class]
        for col in range(per_class):
            ax = axes[row, col]
            ax.axis("off")
            if col < len(idx):
                ax.imshow(np.asarray(images[idx[col]]).squeeze(), cmap="gray_r")
        axes[row, 0].text(-6, 14, class_names[c], ha="right", va="center", fontsize=9, color=TEXT_PRIMARY)
    if title:
        fig.suptitle(title, x=0.01, ha="left", fontsize=12, fontweight="bold", color=TEXT_PRIMARY)
    fig.tight_layout()
    return _save(fig, path)


def plot_ablation(
    rows: Sequence[dict],
    selected: str | None = None,
    path: str | Path | None = None,
    title: str = "Circuit ablation",
) -> plt.Figure:
    apply_style()
    fig, ax = plt.subplots(figsize=(8.5, 0.42 * len(rows) + 1.6))
    positions = np.arange(len(rows))[::-1]
    series = (("val_accuracy", "Validation", SERIES[0], -0.12), ("test_accuracy", "Test", SERIES[1], 0.12))
    lows = []
    for key, label, color, offset in series:
        means = np.array([r[f"{key}_mean"] for r in rows]) * 100
        stds = np.array([r[f"{key}_std"] for r in rows]) * 100
        ax.errorbar(means, positions + offset, xerr=stds, fmt="none", ecolor=color, elinewidth=1.6)
        ax.scatter(means, positions + offset, s=42, color=color, edgecolor=SURFACE, linewidth=1.5, zorder=3, label=label)
        lows.append((means - stds).min())
    labels = [f"{r['label']}  ({r['circuit_params']} params)" for r in rows]
    ax.set_yticks(positions, labels)
    for tick, row in zip(ax.get_yticklabels(), rows):
        if row["slug"] == selected:
            tick.set_fontweight("bold")
            tick.set_color(TEXT_PRIMARY)
    ax.grid(axis="y", visible=False)
    ax.set_xlim(max(0.0, min(lows) - 1.0), 100.3)
    ax.set_xlabel("Accuracy (%) — mean ± std over seeds (bold = selected on validation)")
    ax.set_title(title)
    ax.legend(loc="lower left")
    fig.tight_layout()
    return _save(fig, path)
