### MNIST · 0 vs 1 — 0, 1

| Model | Test accuracy (%) | Macro-F1 | Total params | Head params | s / epoch |
|---|---|---|---|---|---|
| Hybrid CNN → VQC | 99.87 ± 0.08 | 0.9987 | 9,712 | 76 | 0.57 |
| Classical CNN | 99.87 ± 0.06 | 0.9987 | 9,562 | 66 | 0.14 |
| CNN → MLP (bottleneck) | 99.90 ± 0.05 | 0.9990 | 9,715 | 79 | 0.15 |
| MLP probe (frozen hybrid features) | 99.87 ± 0.06 | — | — | 79 | — |

Logistic regression on the same frozen 4-D hybrid features: 99.87 ± 0.12%.

Mean ± sample std over 5 seed(s).
