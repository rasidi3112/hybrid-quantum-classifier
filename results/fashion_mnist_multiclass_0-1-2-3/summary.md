### Fashion-MNIST · 4 classes (0, 1, 2, 3) — T-shirt/top, Trouser, Pullover, Dress

| Model | Test accuracy (%) | Macro-F1 | Total params | Head params | s / epoch |
|---|---|---|---|---|---|
| Hybrid CNN → VQC | 93.92 ± 0.33 | 0.9394 | 9,716 | 80 | 1.19 |
| Classical CNN | 93.84 ± 0.19 | 0.9385 | 9,628 | 132 | 0.29 |
| CNN → MLP (bottleneck) | 94.22 ± 0.16 | 0.9424 | 9,712 | 76 | 0.31 |
| MLP probe (frozen hybrid features) | 94.10 ± 0.27 | — | — | 76 | — |

Logistic regression on the same frozen 4-D hybrid features: 94.17 ± 0.21%.

Mean ± sample std over 5 seed(s).
