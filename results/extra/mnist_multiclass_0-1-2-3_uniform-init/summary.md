### MNIST · 4 classes (0, 1, 2, 3) — 0, 1, 2, 3

| Model | Test accuracy (%) | Macro-F1 | Total params | Head params | s / epoch |
|---|---|---|---|---|---|
| Hybrid CNN → VQC | 99.09 ± 0.16 | 0.9908 | 9,716 | 80 | 1.19 |
| MLP probe (frozen hybrid features) | 98.99 ± 0.05 | — | — | 76 | — |

Logistic regression on the same frozen 4-D hybrid features: 99.16 ± 0.08%.

Mean ± sample std over 3 seed(s).
