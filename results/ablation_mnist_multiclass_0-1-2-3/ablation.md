### Circuit ablation — MNIST · 4 classes (0, 1, 2, 3)

Hybrid model only, 3 seeds, selection rule: highest mean validation accuracy (the test column is reported but never used for selection).

| Ansatz | Layers | Re-upload | Qubits | Circuit params | Val acc (%) | Test acc (%) | s / epoch |
|---|---|---|---|---|---|---|---|
| StronglyEntangling | 1 | no | 4 | 12 | 93.83 ± 1.77 | 95.44 ± 2.80 | 0.60 |
| StronglyEntangling | 2 | no | 4 | 24 | 95.67 ± 1.38 | 96.74 ± 0.41 | 0.77 |
| StronglyEntangling | 3 | no | 4 | 36 | 99.17 ± 0.52 | 98.88 ± 0.26 | 0.82 |
| StronglyEntangling | 4 | no | 4 | 48 | 99.00 ± 0.66 | 99.15 ± 0.24 | 1.01 |
| StronglyEntangling **(selected)** | 6 | no | 4 | 72 | 99.33 ± 0.14 | 99.09 ± 0.28 | 1.27 |
| StronglyEntangling | 2 | yes | 4 | 24 | 95.17 ± 3.11 | 96.13 ± 2.82 | 0.74 |
| StronglyEntangling | 3 | yes | 4 | 36 | 96.08 ± 1.94 | 96.99 ± 1.52 | 1.02 |
| StronglyEntangling | 4 | yes | 4 | 48 | 97.83 ± 0.63 | 98.38 ± 0.68 | 1.27 |
| StronglyEntangling | 6 | yes | 4 | 72 | 98.25 ± 0.25 | 98.52 ± 0.41 | 1.55 |
| Hardware-efficient | 2 | no | 4 | 16 | 96.67 ± 4.05 | 96.93 ± 3.51 | 0.69 |
| Hardware-efficient | 4 | no | 4 | 32 | 98.58 ± 0.63 | 98.82 ± 0.36 | 0.86 |
| Hardware-efficient | 6 | no | 4 | 48 | 98.83 ± 0.38 | 99.14 ± 0.18 | 1.05 |
| Hardware-efficient | 2 | yes | 4 | 16 | 96.92 ± 1.61 | 97.93 ± 0.63 | 0.78 |
| Hardware-efficient | 4 | yes | 4 | 32 | 95.92 ± 1.81 | 97.17 ± 1.13 | 0.97 |
| Hardware-efficient | 6 | yes | 4 | 48 | 94.92 ± 2.24 | 95.68 ± 1.74 | 1.30 |
| StronglyEntangling | 4 | no | 8 | 96 | 97.75 ± 0.90 | 98.10 ± 0.82 | 1.92 |
