#!/usr/bin/env bash
set -euo pipefail

cd "$(dirname "$0")/.."
PYTHON="${PYTHON:-python}"
SEEDS="${SEEDS:-0 1 2 3 4}"

"$PYTHON" -m pytest -q

"$PYTHON" -m src.ablation --dataset mnist --classes 0 1 2 3 --seeds 0 1 2

"$PYTHON" -m src.train --dataset mnist --classes 0 1 --seeds $SEEDS
"$PYTHON" -m src.train --dataset mnist --classes 0 1 2 3 --seeds $SEEDS
"$PYTHON" -m src.train --dataset fashion_mnist --classes 0 6 --seeds $SEEDS
"$PYTHON" -m src.train --dataset fashion_mnist --classes 0 1 2 3 --seeds $SEEDS

"$PYTHON" -m src.ablation --dataset fashion_mnist --classes 0 1 2 3 --seeds 0 1 2
"$PYTHON" -m src.train --model hybrid --classes 0 1 2 3 --seeds 0 1 2 --uniform-init --no-noise-eval --output-dir results/extra --tag uniform-init

"$PYTHON" -m src.summarize
"$PYTHON" -m src.noise_study

"$PYTHON" -m jupyter nbconvert --to notebook --execute --inplace notebooks/*.ipynb
