## Test accuracy (%)

Mean ± sample std over seeds [0, 1, 2, 3, 4].

| Experiment | Hybrid CNN → VQC | Classical CNN | CNN → MLP | MLP probe | Logistic reg. on hybrid features |
|---|---|---|---|---|---|
| MNIST · 0 vs 1 | 99.87 ± 0.08 | 99.87 ± 0.06 | 99.90 ± 0.05 | 99.87 ± 0.06 | 99.87 ± 0.12 |
| MNIST · 4 classes (0, 1, 2, 3) | 99.17 ± 0.24 | 99.10 ± 0.19 | 99.23 ± 0.17 | 99.26 ± 0.16 | 99.24 ± 0.14 |
| Fashion-MNIST · T-shirt/top vs Shirt | 82.28 ± 1.54 | 83.81 ± 1.20 | 83.22 ± 0.85 | 82.49 ± 1.30 | 83.13 ± 1.55 |
| Fashion-MNIST · 4 classes (0, 1, 2, 3) | 93.92 ± 0.33 | 93.84 ± 0.19 | 94.22 ± 0.16 | 94.10 ± 0.27 | 94.17 ± 0.21 |

## Parameter counts

| Experiment | Model | Feature extractor | Head | Total | s / epoch (CPU) |
|---|---|---|---|---|---|
| MNIST · 0 vs 1 | Hybrid CNN → VQC | 9,636 | 76 (72 circuit + 4 scale/bias) | 9,712 | 0.57 |
| MNIST · 0 vs 1 | Classical CNN | 9,496 | 66 | 9,562 | 0.14 |
| MNIST · 0 vs 1 | CNN → MLP | 9,636 | 79 | 9,715 | 0.15 |
| MNIST · 4 classes (0, 1, 2, 3) | Hybrid CNN → VQC | 9,636 | 80 (72 circuit + 8 scale/bias) | 9,716 | 1.23 |
| MNIST · 4 classes (0, 1, 2, 3) | Classical CNN | 9,496 | 132 | 9,628 | 0.30 |
| MNIST · 4 classes (0, 1, 2, 3) | CNN → MLP | 9,636 | 76 | 9,712 | 0.31 |
| Fashion-MNIST · T-shirt/top vs Shirt | Hybrid CNN → VQC | 9,636 | 76 (72 circuit + 4 scale/bias) | 9,712 | 0.63 |
| Fashion-MNIST · T-shirt/top vs Shirt | Classical CNN | 9,496 | 66 | 9,562 | 0.17 |
| Fashion-MNIST · T-shirt/top vs Shirt | CNN → MLP | 9,636 | 79 | 9,715 | 0.19 |
| Fashion-MNIST · 4 classes (0, 1, 2, 3) | Hybrid CNN → VQC | 9,636 | 80 (72 circuit + 8 scale/bias) | 9,716 | 1.19 |
| Fashion-MNIST · 4 classes (0, 1, 2, 3) | Classical CNN | 9,496 | 132 | 9,628 | 0.29 |
| Fashion-MNIST · 4 classes (0, 1, 2, 3) | CNN → MLP | 9,636 | 76 | 9,712 | 0.31 |

## Hybrid model under noise and finite sampling (test accuracy %, mean over seeds)

| Experiment | p = 0 | p = 0.005 | p = 0.01 | p = 0.02 | p = 0.05 | p = 0.1 | 10 shots | 100 shots | 1000 shots | 10 shots, p = 0.05 | 100 shots, p = 0.05 | 1000 shots, p = 0.05 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| MNIST · 0 vs 1 | 99.9 | 99.9 | 99.9 | 99.9 | 99.9 | 99.8 | 99.9 | 99.9 | 99.9 | 93.7 | 99.8 | 99.8 |
| MNIST · 4 classes (0, 1, 2, 3) | 99.2 | 99.2 | 99.2 | 99.2 | 99.2 | 87.7 | 98.5 | 99.1 | 99.1 | 73.3 | 98.2 | 99.1 |
| Fashion-MNIST · T-shirt/top vs Shirt | 82.3 | 82.3 | 82.2 | 82.2 | 81.8 | 80.4 | 81.1 | 82.0 | 82.4 | 70.9 | 80.6 | 81.7 |
| Fashion-MNIST · 4 classes (0, 1, 2, 3) | 93.9 | 93.9 | 93.9 | 93.9 | 93.8 | 90.1 | 92.5 | 93.7 | 93.8 | 69.1 | 92.6 | 93.6 |

## Hybrid test cross-entropy under depolarizing noise (mean over seeds)

| Experiment | p = 0 | p = 0.005 | p = 0.01 | p = 0.02 | p = 0.05 | p = 0.1 |
|---|---|---|---|---|---|---|
| MNIST · 0 vs 1 | 0.007 | 0.010 | 0.014 | 0.026 | 0.120 | 0.387 |
| MNIST · 4 classes (0, 1, 2, 3) | 0.036 | 0.042 | 0.052 | 0.087 | 0.348 | 0.954 |
| Fashion-MNIST · T-shirt/top vs Shirt | 0.385 | 0.385 | 0.388 | 0.401 | 0.473 | 0.594 |
| Fashion-MNIST · 4 classes (0, 1, 2, 3) | 0.207 | 0.207 | 0.214 | 0.244 | 0.481 | 0.989 |
