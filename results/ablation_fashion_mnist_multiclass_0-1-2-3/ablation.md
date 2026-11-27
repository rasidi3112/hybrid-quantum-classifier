### Circuit ablation — Fashion-MNIST · 4 classes (0, 1, 2, 3)

Hybrid model only, 3 seeds, selection rule: highest mean validation accuracy (the test column is reported but never used for selection).

| Ansatz | Layers | Re-upload | Qubits | Circuit params | Val acc (%) | Test acc (%) | s / epoch |
|---|---|---|---|---|---|---|---|
| StronglyEntangling | 1 | no | 4 | 12 | 91.67 ± 1.38 | 91.24 ± 0.88 | 0.83 |
| StronglyEntangling | 2 | no | 4 | 24 | 92.67 ± 2.13 | 91.86 ± 1.81 | 0.92 |
| StronglyEntangling | 3 | no | 4 | 36 | 93.42 ± 1.15 | 92.82 ± 0.83 | 1.01 |
| StronglyEntangling | 4 | no | 4 | 48 | 94.50 ± 1.64 | 93.44 ± 0.28 | 1.14 |
| StronglyEntangling **(selected)** | 6 | no | 4 | 72 | 95.50 ± 1.52 | 94.03 ± 0.35 | 1.47 |
| StronglyEntangling | 2 | yes | 4 | 24 | 91.58 ± 1.88 | 90.88 ± 0.68 | 0.96 |
| StronglyEntangling | 3 | yes | 4 | 36 | 93.83 ± 1.38 | 92.14 ± 1.34 | 1.17 |
| StronglyEntangling | 4 | yes | 4 | 48 | 93.92 ± 0.72 | 92.74 ± 0.20 | 1.37 |
| StronglyEntangling | 6 | yes | 4 | 72 | 92.25 ± 1.30 | 91.47 ± 1.10 | 1.63 |
| Hardware-efficient | 2 | no | 4 | 16 | 93.25 ± 1.25 | 92.47 ± 1.19 | 0.74 |
| Hardware-efficient | 4 | no | 4 | 32 | 95.00 ± 1.32 | 93.43 ± 0.63 | 0.87 |
| Hardware-efficient | 6 | no | 4 | 48 | 94.50 ± 0.90 | 93.45 ± 0.19 | 1.04 |
| Hardware-efficient | 2 | yes | 4 | 16 | 91.67 ± 2.40 | 91.36 ± 1.31 | 0.72 |
| Hardware-efficient | 4 | yes | 4 | 32 | 92.08 ± 2.24 | 91.63 ± 0.91 | 0.99 |
| Hardware-efficient | 6 | yes | 4 | 48 | 91.17 ± 1.44 | 90.78 ± 0.71 | 1.29 |
| StronglyEntangling | 4 | no | 8 | 96 | 94.50 ± 1.75 | 93.12 ± 0.85 | 1.90 |
