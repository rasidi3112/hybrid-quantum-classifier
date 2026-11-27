from __future__ import annotations

import argparse
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Sequence

import matplotlib.pyplot as plt
import numpy as np

from .config import DATASETS, ExperimentConfig
from .plotting import plot_ablation
from .train import run_seed
from .utils import get_logger, load_json, mean_std, save_json


@dataclass(frozen=True)
class Variant:
    ansatz: str
    n_layers: int
    reupload: bool
    n_features: int = 4

    @property
    def short_ansatz(self) -> str:
        return "SEL" if self.ansatz == "strongly_entangling" else "HEA"

    @property
    def slug(self) -> str:
        return f"{self.short_ansatz.lower()}-L{self.n_layers}-{'reup' if self.reupload else 'single'}-{self.n_features}q"

    @property
    def label(self) -> str:
        encoding = "re-upload" if self.reupload else "single enc."
        return f"{self.short_ansatz} · L={self.n_layers} · {encoding} · {self.n_features} qubits"


DEFAULT_GRID: tuple[Variant, ...] = (
    *(Variant("strongly_entangling", n, False) for n in (1, 2, 3, 4, 6)),
    *(Variant("strongly_entangling", n, True) for n in (2, 3, 4, 6)),
    *(Variant("hardware_efficient", n, False) for n in (2, 4, 6)),
    *(Variant("hardware_efficient", n, True) for n in (2, 4, 6)),
    Variant("strongly_entangling", 4, False, 8),
)


def run_ablation(
    base: ExperimentConfig,
    variants: Sequence[Variant],
    seeds: Sequence[int],
    output_dir: Path,
) -> dict[str, Any]:
    logger = get_logger(output_dir / "ablation.log")
    rows = []
    for variant in variants:
        val_accs, test_accs, epoch_times, params = [], [], [], {}
        for seed in seeds:
            config = ExperimentConfig.from_dict(
                {
                    **base.to_dict(),
                    "ansatz": variant.ansatz,
                    "n_layers": variant.n_layers,
                    "reupload": variant.reupload,
                    "n_features": variant.n_features,
                    "seed": seed,
                    "output_dir": str(output_dir / "runs"),
                    "tag": variant.slug,
                }
            )
            metrics = run_seed(config, ["hybrid"], logger, noise_eval=False, probe=False)["hybrid"]["metrics"]
            val_accs.append(metrics["val_accuracy"])
            test_accs.append(metrics["test_accuracy"])
            epoch_times.append(metrics["mean_epoch_time_s"])
            params = metrics["params"]
        val_mean, val_std = mean_std(val_accs)
        test_mean, test_std = mean_std(test_accs)
        rows.append(
            {
                **variant.__dict__,
                "label": variant.label,
                "slug": variant.slug,
                "val_accuracy_mean": val_mean,
                "val_accuracy_std": val_std,
                "test_accuracy_mean": test_mean,
                "test_accuracy_std": test_std,
                "val_accuracy": val_accs,
                "test_accuracy": test_accs,
                "circuit_params": params["quantum_circuit"],
                "head_params": params["head"],
                "mean_epoch_time_s": float(np.mean(epoch_times)),
            }
        )
        logger.info(
            "ablation | %-40s | val %.2f ± %.2f | test %.2f ± %.2f",
            variant.label,
            val_mean * 100,
            val_std * 100,
            test_mean * 100,
            test_std * 100,
        )
    selected = max(rows, key=lambda r: (r["val_accuracy_mean"], -r["head_params"]))
    result = {"base_config": base.to_dict(), "seeds": list(seeds), "selection_rule": "highest mean validation accuracy", "selected": selected["slug"], "rows": rows}
    save_json(result, output_dir / "ablation.json")
    (output_dir / "ablation.md").write_text(ablation_markdown(base, result))
    plt.close(plot_ablation(rows, selected["slug"], output_dir / "ablation.png", title=f"Circuit ablation · {base.title}"))
    return result


def ablation_markdown(base: ExperimentConfig, result: dict[str, Any]) -> str:
    lines = [
        f"### Circuit ablation — {base.title}",
        "",
        f"Hybrid model only, {len(result['seeds'])} seeds, selection rule: {result['selection_rule']} "
        "(the test column is reported but never used for selection).",
        "",
        "| Ansatz | Layers | Re-upload | Qubits | Circuit params | Val acc (%) | Test acc (%) | s / epoch |",
        "|---|---|---|---|---|---|---|---|",
    ]
    for row in result["rows"]:
        marker = " **(selected)**" if row["slug"] == result["selected"] else ""
        lines.append(
            f"| {'StronglyEntangling' if row['ansatz'] == 'strongly_entangling' else 'Hardware-efficient'}{marker} "
            f"| {row['n_layers']} | {'yes' if row['reupload'] else 'no'} | {row['n_features']} | {row['circuit_params']} "
            f"| {row['val_accuracy_mean'] * 100:.2f} ± {row['val_accuracy_std'] * 100:.2f} "
            f"| {row['test_accuracy_mean'] * 100:.2f} ± {row['test_accuracy_std'] * 100:.2f} "
            f"| {row['mean_epoch_time_s']:.2f} |"
        )
    return "\n".join(lines) + "\n"


def rebuild_outputs(output_dir: Path) -> None:
    result = load_json(output_dir / "ablation.json")
    base = ExperimentConfig.from_dict(result["base_config"])
    (output_dir / "ablation.md").write_text(ablation_markdown(base, result))
    plt.close(plot_ablation(result["rows"], result["selected"], output_dir / "ablation.png", title=f"Circuit ablation · {base.title}"))


def main(argv: Sequence[str] | None = None) -> dict[str, Any]:
    parser = argparse.ArgumentParser(
        prog="python -m src.ablation",
        description="Ablate ansatz, depth, data re-uploading and width of the quantum head.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument("--dataset", choices=DATASETS, default="mnist")
    parser.add_argument("--classes", type=int, nargs="+", default=[0, 1, 2, 3])
    parser.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    parser.add_argument("--epochs", type=int, default=ExperimentConfig.epochs)
    parser.add_argument("--output-dir", default="results")
    parser.add_argument("--quick", action="store_true", help="two variants, two epochs, tiny data")
    args = parser.parse_args(argv)

    overrides: dict[str, Any] = {"dataset": args.dataset, "classes": args.classes, "epochs": args.epochs}
    variants: Sequence[Variant] = DEFAULT_GRID
    if args.quick:
        overrides.update(epochs=2, n_train_per_class=64, n_val_per_class=32, n_test_per_class=64)
        variants = DEFAULT_GRID[:2]
    base = ExperimentConfig.from_dict({**ExperimentConfig().to_dict(), **overrides})
    output_dir = Path(args.output_dir) / f"ablation_{base.run_name}{'_quick' if args.quick else ''}"
    return run_ablation(base, variants, args.seeds, output_dir)


if __name__ == "__main__":
    main()
