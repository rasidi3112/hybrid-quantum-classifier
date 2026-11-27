from __future__ import annotations

import argparse
from pathlib import Path
from typing import Any, Sequence

import matplotlib.pyplot as plt
import numpy as np

from .config import ExperimentConfig
from .plotting import (
    MARKERS,
    SERIES,
    SURFACE,
    TEXT_PRIMARY,
    apply_style,
    plot_accuracy_comparison,
)
from .train import rebuild_figures
from .utils import load_json

MODEL_COLUMNS = (
    ("hybrid", "Hybrid CNN → VQC"),
    ("cnn", "Classical CNN"),
    ("mlp", "CNN → MLP"),
    ("probe", "MLP probe"),
)
DATASET_ORDER = {"mnist": 0, "fashion_mnist": 1}


def experiment_title(config: dict[str, Any]) -> str:
    return ExperimentConfig.from_dict(config).title


def load_experiments(results_dir: Path) -> list[dict[str, Any]]:
    experiments = []
    for path in sorted(results_dir.glob("*/summary.json")):
        if path.parent.name.startswith("ablation_") or path.parent.name.endswith("_quick"):
            continue
        data = load_json(path)
        data["name"] = path.parent.name
        data["title"] = experiment_title(data["config"])
        experiments.append(data)
    return sorted(experiments, key=lambda e: (DATASET_ORDER.get(e["config"]["dataset"], 9), len(e["config"]["classes"]), e["name"]))


def _fmt(entry: dict[str, Any] | None, key: str = "test_accuracy") -> str:
    if entry is None:
        return "—"
    return f"{entry[f'{key}_mean'] * 100:.2f} ± {entry[f'{key}_std'] * 100:.2f}"


def accuracy_table(experiments: Sequence[dict[str, Any]]) -> str:
    header = "| Experiment | " + " | ".join(label for _, label in MODEL_COLUMNS) + " | Logistic reg. on hybrid features |"
    lines = [header, "|---" * (len(MODEL_COLUMNS) + 2) + "|"]
    for exp in experiments:
        models = exp["models"]
        cells = [_fmt(models.get(name)) for name, _ in MODEL_COLUMNS]
        linear = _fmt(models.get("probe"), "linear_test_accuracy") if "probe" in models else "—"
        lines.append(f"| {exp['title']} | " + " | ".join(cells) + f" | {linear} |")
    return "\n".join(lines)


def parameter_table(experiments: Sequence[dict[str, Any]]) -> str:
    lines = [
        "| Experiment | Model | Feature extractor | Head | Total | s / epoch (CPU) |",
        "|---|---|---|---|---|---|",
    ]
    for exp in experiments:
        for name, label in MODEL_COLUMNS[:3]:
            entry = exp["models"].get(name)
            if entry is None:
                continue
            params = entry["params"]
            head = f"{params['head']:,}"
            if name == "hybrid":
                head = f"{params['head']:,} ({params['quantum_circuit']} circuit + {params['output_scaling']} scale/bias)"
            lines.append(
                f"| {exp['title']} | {label} | {params['feature_extractor']:,} | {head} | {params['total']:,} | {entry['mean_epoch_time_s']:.2f} |"
            )
    return "\n".join(lines)


def robustness_table(experiments: Sequence[dict[str, Any]]) -> str:
    sample = next((e for e in experiments if "noise_robustness" in e["models"].get("hybrid", {})), None)
    if sample is None:
        return ""
    levels = sample["models"]["hybrid"]["noise_robustness"]["levels"]
    shot_cols = list(zip(sample["models"]["hybrid"]["shot_robustness"]["noise_prob"], sample["models"]["hybrid"]["shot_robustness"]["shots"]))
    header = (
        "| Experiment | "
        + " | ".join(f"p = {p:g}" for p in levels)
        + " | "
        + " | ".join(f"{s} shots{'' if p == 0 else f', p = {p:g}'}" for p, s in shot_cols)
        + " |"
    )
    lines = [header, "|---" * (len(levels) + len(shot_cols) + 1) + "|"]
    for exp in experiments:
        hybrid = exp["models"].get("hybrid", {})
        if "noise_robustness" not in hybrid:
            continue
        noise = np.asarray(hybrid["noise_robustness"]["accuracy"]) * 100
        shot = np.asarray(hybrid["shot_robustness"]["accuracy"]) * 100
        cells = [f"{m:.1f}" for m in noise.mean(axis=0)] + [f"{m:.1f}" for m in shot.mean(axis=0)]
        lines.append(f"| {exp['title']} | " + " | ".join(cells) + " |")
    return "\n".join(lines)


def noise_loss_table(experiments: Sequence[dict[str, Any]]) -> str:
    sample = next((e for e in experiments if "loss" in e["models"].get("hybrid", {}).get("noise_robustness", {})), None)
    if sample is None:
        return ""
    levels = sample["models"]["hybrid"]["noise_robustness"]["levels"]
    lines = ["| Experiment | " + " | ".join(f"p = {p:g}" for p in levels) + " |", "|---" * (len(levels) + 1) + "|"]
    for exp in experiments:
        noise = exp["models"].get("hybrid", {}).get("noise_robustness", {})
        if "loss" not in noise:
            continue
        cells = [f"{m:.3f}" for m in np.asarray(noise["loss"]).mean(axis=0)]
        lines.append(f"| {exp['title']} | " + " | ".join(cells) + " |")
    return "\n".join(lines)


def plot_noise_overview(experiments: Sequence[dict[str, Any]], path: Path) -> plt.Figure:
    apply_style()
    fig, ax = plt.subplots(figsize=(7.5, 4.2))
    for i, exp in enumerate(e for e in experiments if "noise_robustness" in e["models"].get("hybrid", {})):
        noise = exp["models"]["hybrid"]["noise_robustness"]
        levels = np.asarray(noise["levels"])
        acc = np.asarray(noise["accuracy"]) * 100
        mean, std = acc.mean(axis=0), acc.std(axis=0)
        color = SERIES[i % len(SERIES)]
        ax.plot(levels, mean, color=color, marker=MARKERS[i], markersize=7, markeredgecolor=SURFACE, markeredgewidth=2, label=exp["title"])
        ax.fill_between(levels, mean - std, np.minimum(mean + std, 100.0), color=color, alpha=0.1, linewidth=0)
        ax.annotate(f"{mean[-1]:.1f}%", (levels[-1], mean[-1]), xytext=(6, 0), textcoords="offset points", va="center", fontsize=9, color=TEXT_PRIMARY)
    ax.set_xlabel("Depolarizing probability per qubit per layer (evaluation only)")
    ax.set_ylabel("Hybrid test accuracy (%)")
    ax.set_title("Noise robustness of the trained quantum head")
    ax.legend(loc="lower left")
    fig.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, bbox_inches="tight")
    return fig


def main(argv: Sequence[str] | None = None) -> str:
    parser = argparse.ArgumentParser(prog="python -m src.summarize", description="Collect all experiment summaries into tables and figures.")
    parser.add_argument("--results-dir", type=Path, default=Path("results"))
    parser.add_argument("--rebuild-figures", action="store_true", help="re-render every per-experiment figure and summary.md from saved JSON")
    args = parser.parse_args(argv)

    experiments = load_experiments(args.results_dir)
    if args.rebuild_figures:
        for exp in experiments:
            rebuild_figures(args.results_dir / exp["name"])
    if not experiments:
        raise SystemExit(f"no summary.json files found under {args.results_dir}")

    panels = {
        exp["title"]: [
            {
                "model": name,
                "mean": entry["test_accuracy_mean"],
                "std": entry["test_accuracy_std"],
                "params": entry["params"].get("total"),
            }
            for name, entry in exp["models"].items()
        ]
        for exp in experiments
    }
    figures = args.results_dir / "figures"
    plt.close(plot_accuracy_comparison(panels, figures / "overview_accuracy.png"))
    plt.close(plot_noise_overview(experiments, figures / "overview_noise.png"))

    seeds = experiments[0]["seeds"]
    report = "\n\n".join(
        [
            "## Test accuracy (%)",
            f"Mean ± sample std over seeds {seeds}.",
            accuracy_table(experiments),
            "## Parameter counts",
            parameter_table(experiments),
            "## Hybrid model under noise and finite sampling (test accuracy %, mean over seeds)",
            robustness_table(experiments),
            "## Hybrid test cross-entropy under depolarizing noise (mean over seeds)",
            noise_loss_table(experiments),
        ]
    )
    (args.results_dir / "overview.md").write_text(report + "\n")
    print(report)
    return report


if __name__ == "__main__":
    main()
