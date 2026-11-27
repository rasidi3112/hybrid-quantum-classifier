### MNIST · 4 classes (0, 1, 2, 3) — 0, 1, 2, 3

| Model | Test accuracy (%) | Macro-F1 | Total params | Head params | s / epoch |
|---|---|---|---|---|---|
| Hybrid CNN → VQC | 99.17 ± 0.24 | 0.9917 | 9,716 | 80 | 1.23 |
| Classical CNN | 99.10 ± 0.19 | 0.9909 | 9,628 | 132 | 0.30 |
| CNN → MLP (bottleneck) | 99.23 ± 0.17 | 0.9922 | 9,712 | 76 | 0.31 |
| MLP probe (frozen hybrid features) | 99.26 ± 0.16 | — | — | 76 | — |

Logistic regression on the same frozen 4-D hybrid features: 99.24 ± 0.14%.

Mean ± sample std over 5 seed(s).
