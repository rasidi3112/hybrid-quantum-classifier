### Fashion-MNIST · T-shirt/top vs Shirt — T-shirt/top, Shirt

| Model | Test accuracy (%) | Macro-F1 | Total params | Head params | s / epoch |
|---|---|---|---|---|---|
| Hybrid CNN → VQC | 82.28 ± 1.54 | 0.8220 | 9,712 | 76 | 0.63 |
| Classical CNN | 83.81 ± 1.20 | 0.8379 | 9,562 | 66 | 0.17 |
| CNN → MLP (bottleneck) | 83.22 ± 0.85 | 0.8315 | 9,715 | 79 | 0.19 |
| MLP probe (frozen hybrid features) | 82.49 ± 1.30 | — | — | 79 | — |

Logistic regression on the same frozen 4-D hybrid features: 83.13 ± 1.55%.

Mean ± sample std over 5 seed(s).
