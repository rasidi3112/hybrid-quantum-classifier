from __future__ import annotations

import argparse
from pathlib import Path
from typing import Any, Sequence

import matplotlib.pyplot as plt
import numpy as np
import torch

from .config import ExperimentConfig
from .data import build_splits
from .plotting import MODEL_COLORS, SERIES, SURFACE, TEXT_PRIMARY, apply_style
from .summarize import load_experiments
from .train import build_model, predict, recalibrate_readout
from .utils import get_logger, load_json, save_json

LEVELS = (0.0, 0.01, 0.02, 0.05, 0.1, 0.2)


def _accuracy(model: torch.nn.Module, loader: torch.utils.data.DataLoader) -> float:
    preds, targets, _ = predict(model, loader)
    return float((preds == targets).mean())


def study_run(run_dir: Path, levels: Sequence[float]) -> dict[str, Any]:
    logger = get_logger()
    saved = load_json(run_dir / "summary.json")
    base = ExperimentConfig.from_dict(saved["config"])
    raw, recalibrated = [], []
    for seed in saved["seeds"]:
        config = ExperimentConfig.from_dict({**base.to_dict(), "seed": seed})
        splits = build_splits(config)
        _, val_loader, test_loader = splits.loaders(config.batch_size, seed)
        model = build_model("hybrid", config)
        state = torch.load(run_dir / f"seed_{seed}" / "hybrid" / "best_model.pt")
        raw_row, cal_row = [], []
        for level in levels:
            model.load_state_dict(state)
            model.set_noise(level)
            raw_row.append(_accuracy(model, test_loader))
            recalibrate_readout(model, val_loader)
            cal_row.append(_accuracy(model, test_loader))
        model.set_noise(0.0)
        raw.append(raw_row)
        recalibrated.append(cal_row)
        logger.info(
            "%s seed %d | raw %s | recalibrated %s",
            run_dir.name,
            seed,
            " ".join(f"{a * 100:.1f}" for a in raw_row),
            " ".join(f"{a * 100:.1f}" for a in cal_row),
        )
    result = {
        "levels": list(levels),
        "seeds": saved["seeds"],
        "raw_accuracy": raw,
        "recalibrated_accuracy": recalibrated,
        "cnn_accuracy": saved["models"]["cnn"]["test_accuracy_mean"],
        "protocol": "trained noise-free; evaluated on default.mixed with depolarizing noise after every layer; "
        "recalibration refits only the 2C read-out parameters (scale, bias) on the validation split under the same noise",
    }
    save_json(result, run_dir / "noise_recalibration.json")
    return result


def plot_recalibration(results: dict[str, dict[str, Any]], path: Path) -> plt.Figure:
    apply_style()
    n = len(results)
    n_cols = min(2, n)
    n_rows = int(np.ceil(n / n_cols))
    fig, axes = plt.subplots(n_rows, n_cols, figsize=(6.4 * n_cols, 3.9 * n_rows), squeeze=False, sharex=True)
    series = (
        ("raw_accuracy", "Trained read-out (no recalibration)", MODEL_COLORS["hybrid"], "o"),
        ("recalibrated_accuracy", "Read-out recalibrated under noise (2C params)", SERIES[2], "s"),
    )
    for ax, (title, result) in zip(axes.flat, results.items()):
        levels = np.asarray(result["levels"])
        for key, label, color, marker in series:
            values = np.asarray(result[key]) * 100
            mean, std = values.mean(axis=0), values.std(axis=0)
            ax.plot(levels, mean, color=color, marker=marker, markersize=7, markeredgecolor=SURFACE, markeredgewidth=2, label=label)
            ax.fill_between(levels, mean - std, np.minimum(mean + std, 100.0), color=color, alpha=0.1, linewidth=0)
            ax.annotate(f"{mean[-1]:.1f}%", (levels[-1], mean[-1]), xytext=(6, 0), textcoords="offset points", va="center", fontsize=9, color=TEXT_PRIMARY)
        ax.axhline(result["cnn_accuracy"] * 100, color=MODEL_COLORS["cnn"], linewidth=1.2, label="Classical CNN (noiseless)")
        ax.set_title(title)
        ax.set_ylabel("Test accuracy (%)")
        ax.set_xlim(levels.min() - 0.005, levels.max() * 1.18)
    for ax in axes[-1]:
        ax.set_xlabel("Depolarizing probability per qubit per layer")
    for ax in list(axes.flat)[n:]:
        ax.set_visible(False)
    handles, labels = axes.flat[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=3, bbox_to_anchor=(0.5, -0.02))
    fig.suptitle("Depolarizing noise mostly mis-calibrates the read-out — refitting 2C parameters recovers accuracy", x=0.01, ha="left", fontsize=13, fontweight="bold", color=TEXT_PRIMARY)
    fig.tight_layout(rect=(0, 0.05, 1, 0.97))
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, bbox_inches="tight")
    return fig


def markdown_table(results: dict[str, dict[str, Any]]) -> str:
    levels = next(iter(results.values()))["levels"]
    lines = [
        "| Experiment | Read-out | " + " | ".join(f"p = {p:g}" for p in levels) + " |",
        "|---|---|" + "---|" * len(levels),
    ]
    for title, result in results.items():
        for key, label in (("raw_accuracy", "trained"), ("recalibrated_accuracy", "recalibrated")):
            values = np.asarray(result[key]) * 100
            cells = [f"{m:.1f} ± {s:.1f}" for m, s in zip(values.mean(axis=0), values.std(axis=0, ddof=1) if len(values) > 1 else np.zeros(len(levels)))]
            lines.append(f"| {title} | {label} | " + " | ".join(cells) + " |")
    return "\n".join(lines) + "\n"


def main(argv: Sequence[str] | None = None) -> dict[str, dict[str, Any]]:
    parser = argparse.ArgumentParser(
        prog="python -m src.noise_study",
        description="Evaluate trained hybrid models under depolarizing noise, with and without read-out recalibration.",
    )
    parser.add_argument("--results-dir", type=Path, default=Path("results"))
    parser.add_argument("--levels", type=float, nargs="+", default=list(LEVELS))
    parser.add_argument("--reuse", action="store_true", help="only re-plot from existing noise_recalibration.json files")
    args = parser.parse_args(argv)

    results = {}
    for exp in load_experiments(args.results_dir):
        run_dir = args.results_dir / exp["name"]
        cached = run_dir / "noise_recalibration.json"
        results[exp["title"]] = load_json(cached) if args.reuse and cached.exists() else study_run(run_dir, args.levels)
    plt.close(plot_recalibration(results, args.results_dir / "figures" / "noise_recalibration.png"))
    table = markdown_table(results)
    (args.results_dir / "noise_recalibration.md").write_text(table)
    print(table)
    return results


if __name__ == "__main__":
    main()
