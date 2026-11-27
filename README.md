<div align="center">

# Hybrid Quantum–Classical Image Classifier

**A small CNN compresses each MNIST / Fashion-MNIST image to four numbers; a 4-qubit variational quantum circuit classifies them.**
**Trained end-to-end with PyTorch + PennyLane and benchmarked against capacity-matched classical baselines — without any claim of quantum advantage.**

[![tests](https://github.com/rasidi3112/hybrid-quantum-classifier/actions/workflows/tests.yml/badge.svg)](https://github.com/rasidi3112/hybrid-quantum-classifier/actions/workflows/tests.yml)
![Python](https://img.shields.io/badge/python-3.11%2B-3776AB?logo=python&logoColor=white)
![PyTorch](https://img.shields.io/badge/PyTorch-2.x-EE4C2C?logo=pytorch&logoColor=white)
![PennyLane](https://img.shields.io/badge/PennyLane-0.43%2B-00B4D8)
![Qubits](https://img.shields.io/badge/qubits-4-6250d6)
![Quantum advantage](https://img.shields.io/badge/quantum%20advantage-not%20claimed-lightgrey)
![License](https://img.shields.io/badge/license-MIT-green)

</div>

---

> **TL;DR.** Four tasks (MNIST 0 vs 1, MNIST 0–3, Fashion-MNIST T-shirt vs Shirt, Fashion-MNIST 0–3), 5 seeds each.
> The hybrid model reaches **99.87 %, 99.17 %, 82.28 % and 93.92 %** test accuracy. In three of the four tasks it is statistically indistinguishable both from a classical CNN and from a CNN → MLP whose head has the *same number of parameters* as the quantum head. On the hardest pair (T-shirt vs Shirt) the CNN without a 4-d bottleneck is ahead by 1.5 pp.
> A logistic regression on the hybrid's **own frozen 4-d CNN features** matches the hybrid on every task, so the accuracy comes from the classical feature extractor. The 4-qubit circuit acts as a well-behaved but replaceable classification head, and simulating it costs ≈ 4× the wall-clock time of the classical head.
> Under strong depolarizing noise the trained model collapses toward one class (49 % on MNIST 0 vs 1 at p = 0.2, i.e. chance), but refitting only the 4–8 read-out parameters restores 99.9 %: here noise mainly *mis-calibrates* the read-out rather than destroying class information. **No quantum advantage is observed or claimed.**

<p align="center">
  <img src="results/figures/overview_accuracy.png" width="92%" alt="Test accuracy of all models on all tasks"/>
</p>

## Contents

1. [Architecture](#1-architecture)
2. [Why hybrid and not pure quantum](#2-why-hybrid-and-not-pure-quantum)
3. [Design of the quantum layer](#3-design-of-the-quantum-layer)
4. [Theoretical motivation](#4-theoretical-motivation)
5. [Experimental protocol](#5-experimental-protocol)
6. [Results](#6-results)
7. [Discussion: when could the hybrid win?](#7-discussion-when-could-the-hybrid-win)
8. [Limitations](#8-limitations)
9. [Running on IBM Quantum hardware](#9-running-on-ibm-quantum-hardware)
10. [Reproducing the experiments](#10-reproducing-the-experiments)
11. [Repository structure](#11-repository-structure)
12. [Extending the project](#12-extending-the-project)
13. [References](#13-references)
14. [License](#14-license)

---

## 1. Architecture

```mermaid
flowchart LR
    A["Image<br/>1 × 28 × 28"] --> B["Conv 3×3 → 8<br/>BN · ReLU · MaxPool"]
    B --> C["Conv 3×3 → 16<br/>BN · ReLU · MaxPool"]
    C --> D["AdaptiveAvgPool 4×4<br/>flatten → 256"]
    D --> E["Linear 256 → 32<br/>ReLU · Dropout"]
    E --> F["Linear 32 → 4<br/>BatchNorm · tanh"]
    F -->|"x ∈ [−1, 1]⁴"| G

    subgraph Q["Variational quantum circuit · 4 qubits"]
        direction LR
        G["AngleEmbedding<br/>RY(π·xᵢ) on qubit i"] --> H["StronglyEntanglingLayers<br/>× L = 6"]
        H --> I["measure ⟨Z_c⟩<br/>on qubit c"]
        H -.->|"optional re-uploading:<br/>re-encode x before each layer"| G
    end

    I --> J["logit_c = s_c·⟨Z_c⟩ + b_c"]
    J --> K["softmax · cross-entropy"]

    classDef classical fill:#eaf2fc,stroke:#2a78d6,color:#0b0b0b;
    classDef quantum fill:#f1effc,stroke:#6250d6,color:#0b0b0b;
    class A,B,C,D,E,F,J,K classical;
    class G,H,I quantum;
```

<p align="center">
  <img src="results/mnist_multiclass_0-1-2-3/figures/circuit_decomposed.png" width="100%" alt="Gate-level circuit"/>
  <br/><em>Gate-level circuit used in all main experiments (4 qubits, 6 layers, single encoding): RY angle encoding, general rotations Rot(φ, θ, ω), and CNOT rings whose range r = 1, 2, 3, 1, 2, 3 changes from layer to layer. The top-level drawing is in <code>results/&lt;run&gt;/figures/circuit.png</code>, and a text version in <code>results/&lt;run&gt;/circuit.txt</code>.</em>
</p>

**Parameter budget** (4-class setting; the classical baselines are matched to it, see §5):

| Block | Trainable parameters |
|---|---|
| CNN feature extractor (two conv blocks, 256 → 32 → 4 projection, BatchNorm) | 9,636 |
| Variational circuit: `StronglyEntanglingLayers`, 4 qubits × 6 layers × 3 angles | **72** |
| Classical read-out: per-class scale $s_c$ and bias $b_c$ | 8 |
| **Total** | **9,716** |

The circuit uses **4 qubits** (one per CNN feature), **6 variational layers** (selected on validation data, §6.5) and **72 trainable rotation angles**. Class $c$ is read from qubit $c$, so the design supports up to `n_qubits` classes. Binary tasks use 2 of the 4 qubits as outputs; the 4-class tasks use all 4. More classes need more features/qubits (`--n-features`).

## 2. Why hybrid and not pure quantum

A 28×28 image has 784 pixels. Encoding them directly is not realistic on NISQ hardware or on a laptop simulator:

| Encoding | Qubits for one image | State-preparation cost | Verdict |
|---|---|---|---|
| Angle encoding, 1 pixel / qubit | 784 | 1 layer | impossible to simulate; far too many noisy qubits |
| Amplitude encoding | 10 ($2^{10} \ge 784$) | $\mathcal{O}(2^n)$ two-qubit gates for a generic state | qubit-efficient but deep, and the classical pre-processing already costs as much as the task |
| PCA-4 → angle encoding | 4 | 1 layer | cheap, but a fixed linear projection discards class information (see below) |
| **Learned CNN-4 → angle encoding (this work)** | **4** | **1 layer** | compression is learned jointly with the circuit |

On the 4-class subsets, logistic regression on 4 PCA components reaches 93.0 % (MNIST) / 88.1 % (Fashion-MNIST), against 96.7 % / 90.7 % on all pixels and ≈ 99 % / ≈ 94 % for the end-to-end models below (notebook 01). A trainable classical front-end is therefore a necessity, not a stylistic choice. This follows the "dressed quantum circuit" pattern of hybrid transfer learning (Mari et al., 2020): classical layers do the heavy lifting of dimensionality reduction, and the quantum circuit acts as a compact, trainable classification head.

This also defines what the experiments can and cannot show. Because most of the representational work is classical, **the right question is not "does the hybrid model classify MNIST?" (it does) but "does the quantum head add anything that a classical head of the same size does not?"**. Every baseline in §5 is built to answer that question.

## 3. Design of the quantum layer

All circuit code lives in [`src/quantum_circuit.py`](src/quantum_circuit.py); the full model in [`src/hybrid_model.py`](src/hybrid_model.py).

### 3.1 Encoding — angle embedding

The CNN ends in `Linear(32→4) → BatchNorm1d → tanh`, so every feature lies in $[-1, 1]$ and is spread over that range rather than saturated. Each feature is encoded on its own qubit as

$$
|\phi(x)\rangle = \bigotimes_{i=1}^{4} R_Y(\pi x_i)\,|0\rangle = \bigotimes_{i=1}^{4}\Big(\cos\tfrac{\pi x_i}{2}|0\rangle + \sin\tfrac{\pi x_i}{2}|1\rangle\Big).
$$

The scale $\pi$ maps $[-1, 1]$ one-to-one onto a full great circle of the Bloch sphere ($\theta \in [-\pi, \pi]$), so distinct features never collide on the same state. Angle encoding needs one gate layer, and PennyLane broadcasts it over a whole mini-batch in one simulator call.

### 3.2 Ansatz — `StronglyEntanglingLayers` (default) or hardware-efficient

* **`strongly_entangling`** (default): per layer, a general rotation $\mathrm{Rot}(\phi,\theta,\omega)$ on every qubit followed by a ring of CNOTs with range $r_\ell = (\ell \bmod (n-1)) + 1$ — 3 angles per qubit per layer (Schuld et al., 2020).
* **`hardware_efficient`**: per layer, $R_Y$ and $R_Z$ on every qubit followed by a nearest-neighbour CNOT ring — 2 angles per qubit per layer (Kandala et al., 2017). It maps more naturally onto hardware with limited connectivity.

Layers are applied one at a time (not as a single template call) so that optional re-uploading and per-layer noise channels can be inserted between them.

### 3.3 Data re-uploading (optional, `--reupload`)

With `--reupload`, the angle embedding is repeated before **every** layer. A circuit that encodes $x$ through $L$ Pauli rotations can express a Fourier series of degree $L$ in $x$ (Pérez-Salinas et al., 2020; Schuld, Sweke & Meyer, 2021), so re-uploading strictly enlarges the function class (notebook 02 demonstrates this on a 1-qubit toy problem). Whether that *helps* is an empirical question: in our ablation it does not (§6.5). The feature is implemented, documented and tested, but **off by default**.

### 3.4 Read-out

Class $c$ is read from the local observable $\langle Z_c \rangle \in [-1, 1]$ on qubit $c$, followed by a trainable affine map $\text{logit}_c = s_c \langle Z_c \rangle + b_c$. The affine map is needed because raw expectation values cap the softmax confidence. Its $2C$ parameters are counted as part of the quantum head everywhere in this report. Local (single-qubit) observables are used on purpose: global observables provably induce barren plateaus even in shallow circuits (Cerezo et al., 2021).

### 3.5 Gradients

| `--diff-method` | Works on | Notes |
|---|---|---|
| `backprop` (default) | simulators | fastest here: ≈ 12 ms for a forward + backward pass over a batch of 32 |
| `adjoint` | state-vector simulators | memory-efficient (Jones & Gacon, 2020), but ≈ 1.2 s per batch here because batched inputs are unrolled into one circuit per sample |
| `parameter-shift` | simulators **and hardware** | exact analytic gradients from 2 shifted circuit evaluations per angle (Mitarai et al., 2018; Schuld et al., 2019); ≈ 0.65 s per batch here |

All three agree to within $10^{-5}$ (max. absolute deviation $7.6 \times 10^{-6}$ in single precision; notebook 02, §4), and `tests/test_models.py::test_gradient_methods_agree` enforces it. Shot-based evaluation automatically switches to `parameter-shift`.

### 3.6 Initialization and barren-plateau risk

Circuit angles are initialized as $\theta \sim \mathcal{N}(0, 0.1^2)$ (`--init-std`, or `--uniform-init` for $\mathcal{U}[0, 2\pi)$). Starting close to a fixed point is a standard mitigation that keeps the *initial* gradients from being exponentially small (Grant et al., 2019; Zhang et al., 2022). Together with **shallow depth**, **few qubits** and **local observables**, this is the full barren-plateau strategy. Section 6.7 measures it, and also shows that at this scale it is a precaution rather than a necessity.

### 3.7 Noise model (optional)

`--train-noise p` (training) and the automatic noise evaluation use `default.mixed` with a single-qubit **depolarizing channel** $\mathcal{D}_p(\rho) = (1-p)\rho + \tfrac{p}{3}(X\rho X + Y\rho Y + Z\rho Z)$ after every layer on every qubit. Finite-shot evaluation (`model.set_shots(n)`) models sampling noise. Readout error, coherent over-rotations, crosstalk and limited connectivity are **not** modelled.

## 4. Theoretical motivation

**The circuit is a linear model in a quantum feature space.** For fixed weights the output is

$$
f_\theta(x) = \mathrm{Tr}\big[\rho(x)\, M_\theta\big], \qquad \rho(x) = |\phi(x)\rangle\langle\phi(x)|, \qquad M_\theta = W(\theta)^\dagger Z_c\, W(\theta),
$$

i.e. a linear function of the "quantum feature vector" $\rho(x)$ in a $4^n$-dimensional operator space, with the trainable part restricted to observables that are unitarily equivalent to $Z_c$. Every such model is a kernel method in disguise (Schuld, 2021). With the product encoding of §3.1 the induced kernel has a closed form:

$$
\kappa(x, x') = |\langle\phi(x)|\phi(x')\rangle|^2 = \prod_{i=1}^{4} \cos^2\!\Big(\frac{\pi (x_i - x'_i)}{2}\Big),
$$

which is cheap to compute classically. **Without re-uploading, the quantum feature map of this model is classically trivial**; whatever the circuit contributes comes from how the variational unitary shapes the observable $M_\theta$.

**Fourier view.** Equivalently, $f_\theta(x) = \sum_{\omega \in \{-1,0,1\}^4} c_\omega(\theta)\, e^{i\pi\,\omega\cdot x}$: a multivariate trigonometric polynomial with $3^4 = 81$ frequencies whose coefficients are coupled through the unitary $W(\theta)$. With $L$ re-uploads the spectrum grows to $\{-L,\dots,L\}^4$ (Schuld, Sweke & Meyer, 2021). The quantum head therefore brings a specific **inductive bias**: bounded, periodic, smooth functions with norm-preserving (unitary) parameter coupling. Arguments that such models can be parameter-efficient exist (e.g. the effective-dimension analysis of Abbas et al., 2021), but they do not imply better accuracy on classical image data.

**Expressivity vs. trainability vs. simulability.** Deeper, wider, more entangling circuits are more expressive but run into barren plateaus (McClean et al., 2018; Larocca et al., 2025) and noise-induced plateaus (Wang et al., 2021). Conversely, the circuit families that provably avoid barren plateaus tend to be classically simulable (Cerezo et al., 2025). A 4-qubit circuit sits at the extreme "trainable and trivially simulable" end: its full state is 16 complex amplitudes. **This project is therefore an engineering and methodology study of hybrid QML, not a search for quantum advantage** (cf. Schuld & Killoran, 2022).

## 5. Experimental protocol

The protocol follows the recommendations of Bowles, Ahmed & Schuld (2024) for benchmarking QML models: same data, same training budget, capacity-matched baselines, selection on validation data only, multiple seeds, paired statistics.

| | |
|---|---|
| **Tasks** | MNIST 0 vs 1 (easy binary) · MNIST 0–3 (4-class) · Fashion-MNIST *T-shirt/top vs Shirt* (hard binary) · Fashion-MNIST 0–3 (*T-shirt/top, Trouser, Pullover, Dress*) |
| **Data per seed** | stratified random subset of the official training set: 500 train + 100 validation images per class. Evaluation on the **full official test set** of the selected classes (2,115 / 4,157 / 2,000 / 4,000 images) |
| **Seeds** | 0–4. For a given seed every model sees exactly the same split (paired design) |
| **Training** | AdamW, cosine schedule, 15 epochs, batch size 32, weight decay 1e-4. Learning rate 1e-2 for all classical parameters, 5e-2 for circuit angles (no weight decay). Identical for every model and task |
| **Model selection** | checkpoint of the best validation epoch. Circuit architecture chosen once by the ablation of §6.5 (mean validation accuracy on MNIST 0–3), then frozen for all tasks |
| **Compute** | Apple M1 CPU, exact state-vector simulation (`default.qubit`, backprop); noise studies on `default.mixed` |

**Models.** All three end-to-end models have ≈ 9.6–9.7 k trainable parameters.

| Model | Definition | What it isolates |
|---|---|---|
| **Hybrid CNN → VQC** | CNN → 4 features → 4-qubit circuit (72 angles) → affine read-out | the model under study |
| **Classical CNN** | same convolutional trunk and 32-unit hidden layer, ordinary linear classifier, **no 4-d bottleneck** | the cost of squeezing through 4 features |
| **CNN → MLP (bottleneck)** | *identical* feature extractor incl. the 4-d bottleneck, then a tanh MLP head with ≈ the same parameter count as the quantum head (76–79 vs 76–80) | quantum head vs. classical head of the same size |
| **Probes** | the *trained hybrid's* frozen 4-d features → (a) the same small MLP head, (b) logistic regression | how much the circuit adds beyond what the CNN already encoded |

**Disclosure.** Learning rates were fixed in a small preliminary sweep on MNIST 0–3 (seeds 0–1), whose printouts showed validation *and* test accuracy. The sweep covered lr ∈ {3e-3, 1e-2} for every model and quantum lr ∈ {1e-2, 5e-2}; 1e-2 was as good or better for the classical baselines too. All later decisions (circuit depth, ansatz, re-uploading) used validation accuracy only.

## 6. Results

All numbers are mean ± sample standard deviation over 5 seeds. Full tables: [`results/overview.md`](results/overview.md); per-run logs, histories and checkpoints: `results/<run>/`.

### 6.1 Test accuracy (%)

| Task | Hybrid CNN → VQC | Classical CNN | CNN → MLP (bottleneck) | MLP probe on frozen hybrid features | Logistic regression on frozen hybrid features |
|---|---|---|---|---|---|
| MNIST · 0 vs 1 | 99.87 ± 0.08 | 99.87 ± 0.06 | **99.90 ± 0.05** | 99.87 ± 0.06 | 99.87 ± 0.12 |
| MNIST · 0–3 | 99.17 ± 0.24 | 99.10 ± 0.19 | 99.23 ± 0.17 | **99.26 ± 0.16** | 99.24 ± 0.14 |
| Fashion-MNIST · T-shirt vs Shirt | 82.28 ± 1.54 | **83.81 ± 1.20** | 83.22 ± 0.85 | 82.49 ± 1.30 | 83.13 ± 1.55 |
| Fashion-MNIST · 0–3 | 93.92 ± 0.33 | 93.84 ± 0.19 | **94.22 ± 0.16** | 94.10 ± 0.27 | 94.17 ± 0.21 |

Bold marks the highest mean, not a significant difference (see §6.2).

### 6.2 Paired comparison (hybrid minus baseline, percentage points)

| Task | vs. Classical CNN: Δ [95 % CI] | p | vs. CNN → MLP: Δ [95 % CI] | p |
|---|---|---|---|---|
| MNIST · 0 vs 1 | −0.00 [−0.13, +0.13] | 1.00 | −0.03 [−0.17, +0.11] | 0.61 |
| MNIST · 0–3 | +0.07 [−0.14, +0.28] | 0.39 | −0.05 [−0.40, +0.30] | 0.70 |
| Fashion-MNIST · T-shirt vs Shirt | **−1.53 [−2.79, −0.27]** | 0.028 | −0.94 [−3.60, +1.72] | 0.38 |
| Fashion-MNIST · 0–3 | +0.07 [−0.45, +0.60] | 0.71 | −0.30 [−0.69, +0.08] | 0.09 |

Paired t-test over the 5 seeds; CI from the t distribution with 4 degrees of freedom. Seven of the eight intervals contain zero. The one that does not (hybrid vs. CNN on T-shirt vs Shirt; the CNN wins on all 5 seeds) would not survive a Bonferroni correction for 8 comparisons (α ≈ 0.006). It is also most plausibly a **bottleneck effect** rather than a quantum-head effect: the classical CNN → MLP, which has the same 4-d bottleneck, also trails the CNN on that task. With 5 seeds, differences below ≈ 0.3 pp (MNIST) or ≈ 1 pp (T-shirt vs Shirt) cannot be resolved.

### 6.3 Size and cost

| Task | Model | Feature extractor | Head | Total | s / epoch (M1 CPU) |
|---|---|---|---|---|---|
| 4-class tasks | Hybrid CNN → VQC | 9,636 | 80 (72 circuit + 8 scale/bias) | 9,716 | 1.19–1.23 |
| 4-class tasks | Classical CNN | 9,496 | 132 | 9,628 | 0.29–0.30 |
| 4-class tasks | CNN → MLP | 9,636 | 76 | 9,712 | 0.31 |
| binary tasks | Hybrid CNN → VQC | 9,636 | 76 (72 circuit + 4 scale/bias) | 9,712 | 0.57–0.63 |
| binary tasks | Classical CNN | 9,496 | 66 | 9,562 | 0.14–0.17 |
| binary tasks | CNN → MLP | 9,636 | 79 | 9,715 | 0.15–0.19 |

Exact simulation of the 4-qubit circuit makes an epoch ≈ 4× slower than the classical models. This is a property of the *simulator*, not of a quantum processor. On hardware the cost would be dominated by shots and queueing instead (§9).

<p align="center">
  <img src="results/mnist_multiclass_0-1-2-3/figures/training_curves.png" width="92%" alt="Training curves on MNIST 0-3"/>
  <br/><em>MNIST 0–3, mean ± std over 5 seeds. The hybrid starts slower (75 % validation accuracy after epoch 1 vs. 92–93 %) but catches up by epoch ≈ 7.</em>
</p>

### 6.4 How much does the circuit add on top of the CNN features?

The probes freeze the trained hybrid's CNN and retrain only a classical head on its 4-d output. **A logistic regression on those 4 numbers matches the hybrid on every task** (99.87 / 99.24 / 83.13 / 94.17 % vs. 99.87 / 99.17 / 82.28 / 93.92 %). End-to-end training has pushed the classes into nearly linearly separable regions of angle space before the circuit sees them:

<p align="center">
  <img src="results/mnist_multiclass_0-1-2-3/figures/feature_space.png" width="85%" alt="CNN features fed to the circuit"/>
</p>

The circuit therefore acts as a compact nonlinear read-out of a representation learned classically. That is exactly what the "dressed quantum circuit" design implies (Mari et al., 2020), and it is why the hybrid's accuracy should **not** be attributed to the quantum layer.

### 6.5 Circuit ablation (hybrid only, MNIST 0–3, 3 seeds, selection on validation)

| Ansatz | Layers | Re-upload | Qubits | Circuit params | Validation acc. (%) | Test acc. (%) |
|---|---|---|---|---|---|---|
| StronglyEntangling | 1 | no | 4 | 12 | 93.83 ± 1.77 | 95.44 ± 2.80 |
| StronglyEntangling | 2 | no | 4 | 24 | 95.67 ± 1.38 | 96.74 ± 0.41 |
| StronglyEntangling | 3 | no | 4 | 36 | 99.17 ± 0.52 | 98.88 ± 0.26 |
| StronglyEntangling | 4 | no | 4 | 48 | 99.00 ± 0.66 | 99.15 ± 0.24 |
| **StronglyEntangling ✓** | 6 | no | 4 | 72 | **99.33 ± 0.14** | 99.09 ± 0.28 |
| StronglyEntangling | 2 | yes | 4 | 24 | 95.17 ± 3.11 | 96.13 ± 2.82 |
| StronglyEntangling | 3 | yes | 4 | 36 | 96.08 ± 1.94 | 96.99 ± 1.52 |
| StronglyEntangling | 4 | yes | 4 | 48 | 97.83 ± 0.63 | 98.38 ± 0.68 |
| StronglyEntangling | 6 | yes | 4 | 72 | 98.25 ± 0.25 | 98.52 ± 0.41 |
| Hardware-efficient | 2 | no | 4 | 16 | 96.67 ± 4.05 | 96.93 ± 3.51 |
| Hardware-efficient | 4 | no | 4 | 32 | 98.58 ± 0.63 | 98.82 ± 0.36 |
| Hardware-efficient | 6 | no | 4 | 48 | 98.83 ± 0.38 | 99.14 ± 0.18 |
| Hardware-efficient | 2 | yes | 4 | 16 | 96.92 ± 1.61 | 97.93 ± 0.63 |
| Hardware-efficient | 4 | yes | 4 | 32 | 95.92 ± 1.81 | 97.17 ± 1.13 |
| Hardware-efficient | 6 | yes | 4 | 48 | 94.92 ± 2.24 | 95.68 ± 1.74 |
| StronglyEntangling | 4 | no | 8 | 96 | 97.75 ± 0.90 | 98.10 ± 0.82 |

✓ = selected by mean validation accuracy, then used for every experiment above. The test column is shown for transparency and was not used for selection.

* **Depth matters, up to a point.** `StronglyEntanglingLayers` goes from 93.8 % (1 layer) to 99.2 % (3 layers) validation accuracy; beyond 3 layers the differences are within seed noise. Shallow circuits are also much less stable across seeds (±1.4–4.1 pp).
* **Data re-uploading does not help here; it mostly hurts.** At equal depth, single encoding beats re-uploading in 6 of 7 pairs (e.g. 99.33 vs 98.25 % for SEL with 6 layers, 98.83 vs 94.92 % for HEA with 6 layers). The exception, HEA with 2 layers (96.92 vs 96.67 %), is well within seed noise. The extra Fourier frequencies (§3.3) are not needed when a trainable CNN already shapes the input, and they make optimization harder.
* **Hardware-efficient vs. StronglyEntangling.** HEA with 6 layers (48 parameters) reaches 98.83 % against 99.33 % for SEL (72 parameters); HEA is the pragmatic choice for real devices (§9).
* **More qubits are not better.** An 8-qubit circuit (8 CNN features, 96 parameters, 4 qubits read out) scores 97.75 %, below the 4-qubit circuit of the same depth (99.00 %).

<p align="center"><img src="results/ablation_mnist_multiclass_0-1-2-3/ablation.png" width="75%" alt="Circuit ablation"/></p>

**Transfer check on Fashion-MNIST 0–3** (same grid, run after the main experiments, *not* used for selection; [table](results/ablation_fashion_mnist_multiclass_0-1-2-3/ablation.md)). The validation-best configuration is again `StronglyEntanglingLayers` with 6 layers and single encoding (95.50 ± 1.52 %). Depth again helps (91.7 → 95.5 % from 1 to 6 layers), and single encoding again beats re-uploading in 6 of 7 pairs (the exception, SEL with 3 layers, is within noise). The 8-qubit variant ties with its 4-qubit counterpart (94.50 %). The architecture choice therefore does not look overfitted to MNIST.

### 6.6 Depolarizing noise and finite shots

The noise-free-trained hybrid was evaluated with a depolarizing channel of strength $p$ after every layer on every qubit (6 layers × 4 qubits), and separately with finite measurement shots.

| Task | p = 0 | 0.01 | 0.02 | 0.05 | 0.1 | 10 shots | 100 shots | 1000 shots | 100 shots, p = 0.05 |
|---|---|---|---|---|---|---|---|---|---|
| MNIST · 0 vs 1 | 99.9 | 99.9 | 99.9 | 99.9 | 99.8 | 99.9 | 99.9 | 99.9 | 99.8 |
| MNIST · 0–3 | 99.2 | 99.2 | 99.2 | 99.2 | 87.7 | 98.5 | 99.1 | 99.1 | 98.2 |
| Fashion · T-shirt vs Shirt | 82.3 | 82.2 | 82.2 | 81.8 | 80.4 | 81.1 | 82.0 | 82.4 | 80.6 |
| Fashion · 0–3 | 93.9 | 93.9 | 93.9 | 93.8 | 90.1 | 92.5 | 93.7 | 93.8 | 92.6 |

Accuracy is flat up to $p \approx 0.05$ and then drops abruptly, with a large spread across seeds, while the test cross-entropy rises steadily from the start (0.036 → 0.348 → 0.954 on MNIST 0–3 for p = 0 → 0.05 → 0.1). The mechanism: depolarizing noise contracts every $\langle Z_c\rangle$ toward 0, but the learned biases $b_c$ in $s_c\langle Z_c\rangle + b_c$ do not shrink, so under strong noise they dominate and push predictions toward one class.

**Test of that explanation.** Freeze the CNN and the circuit and refit only the $2C$ read-out parameters on the 100-per-class validation split under the same noise ([`src/noise_study.py`](src/noise_study.py)):

| Experiment | Read-out | p = 0 | p = 0.01 | p = 0.02 | p = 0.05 | p = 0.1 | p = 0.2 |
|---|---|---|---|---|---|---|---|
| MNIST · 0 vs 1 | trained | 99.9 ± 0.1 | 99.9 ± 0.1 | 99.9 ± 0.1 | 99.9 ± 0.1 | 99.8 ± 0.1 | 49.3 ± 4.0 |
| MNIST · 0 vs 1 | recalibrated | 99.9 ± 0.1 | 99.9 ± 0.1 | 99.9 ± 0.1 | 99.9 ± 0.1 | 99.9 ± 0.1 | 99.9 ± 0.1 |
| MNIST · 0–3 | trained | 99.2 ± 0.2 | 99.2 ± 0.2 | 99.2 ± 0.2 | 99.2 ± 0.3 | 87.7 ± 14.7 | 38.9 ± 20.8 |
| MNIST · 0–3 | recalibrated | 99.1 ± 0.2 | 99.1 ± 0.2 | 99.2 ± 0.2 | 99.2 ± 0.3 | 99.1 ± 0.4 | 98.7 ± 0.8 |
| Fashion · T-shirt vs Shirt | trained | 82.3 ± 1.5 | 82.2 ± 1.5 | 82.2 ± 1.4 | 81.8 ± 1.2 | 80.4 ± 2.6 | 56.4 ± 14.3 |
| Fashion · T-shirt vs Shirt | recalibrated | 83.0 ± 1.8 | 82.9 ± 1.8 | 82.9 ± 1.7 | 82.8 ± 1.6 | 82.6 ± 1.7 | 81.3 ± 1.7 |
| Fashion · 0–3 | trained | 93.9 ± 0.3 | 93.9 ± 0.3 | 93.9 ± 0.2 | 93.8 ± 0.5 | 90.1 ± 4.1 | 37.3 ± 11.6 |
| Fashion · 0–3 | recalibrated | 94.1 ± 0.0 | 94.1 ± 0.0 | 94.1 ± 0.0 | 94.1 ± 0.1 | 94.0 ± 0.1 | 93.5 ± 0.7 |

Test accuracy (%), mean ± std over 5 seeds. Without recalibration the model collapses toward a single class at p = 0.2 (49 % on a balanced binary task, 37–39 % on 4-class tasks). With 2C = 4–8 refitted numbers it recovers to within ≈ 0.5–2 pp of its noise-free accuracy. At p = 0, refitting on the validation split shifts accuracy by −0.1 to +0.7 pp; that comes from the extra fitting data and is **not** counted as an improvement over the baselines anywhere in this report.

<p align="center"><img src="results/figures/noise_recalibration.png" width="92%" alt="Noise robustness with and without read-out recalibration"/></p>

So in this model, noise mostly causes a **calibration** error, which a few labelled calibration samples can fix; the class information survives. Two caveats. On hardware, a contracted signal still has to be resolved with finite shots: at p = 0.05, 10 shots per image cost 6–26 pp of accuracy, while 100 shots cost at most 1.7 pp. And readout errors, coherent over-rotations and crosstalk are not modelled. Real-device degradation will be worse than this.

### 6.7 Trainability

<p align="center"><img src="results/figures/barren_plateau.png" width="62%" alt="Gradient variance vs number of qubits"/></p>

| Qubits (depth = 2 × qubits) | 2 | 4 | 6 | 8 | 10 |
|---|---|---|---|---|---|
| Uniform init $\theta \sim \mathcal{U}[0, 2\pi)$ | 8.2e-2 | 2.5e-2 | 6.7e-3 | 1.8e-3 | 4.6e-4 |
| Small-angle init $\theta \sim \mathcal{N}(0, 0.1^2)$ | 5.1e-3 | 3.8e-3 | 2.8e-3 | 1.7e-3 | 9.4e-4 |

The table gives the variance of $\partial\langle Z_0\rangle / \partial\theta$, averaged over all parameters, for 200 random initializations of `StronglyEntanglingLayers` (notebook 02, §5).

* **Uniform init** shows the textbook barren-plateau trend: the variance falls ≈ 180× from 2 to 10 qubits (McClean et al., 2018).
* **Small-angle init** falls only ≈ 5× over the same range and overtakes the uniform init at ≈ 8 qubits.
* **At the 4-qubit, 6-layer operating point used here**, uniform init actually has the *larger* gradients (2.5e-2 vs 3.4e-3). Training with `--uniform-init` gives the same accuracy: MNIST 0–3, seeds 0–2, 99.09 ± 0.16 % vs. 99.09 ± 0.28 % for the default.

Barren plateaus are therefore not a practical issue at this scale. The small-angle default is a precaution for scaled-up variants, not a source of the reported accuracy.

## 7. Discussion: when could the hybrid win?

**Why it does not win here.** The classification problem is solved by the convolutional front-end: after end-to-end training, the 4-d features are close to linearly separable (§6.4), so *any* reasonable head works, and a 76-parameter tanh MLP or even a logistic regression does as well as the 72-angle circuit. The circuit's function class (bounded trigonometric polynomials of the encoded angles, §4) is a perfectly adequate read-out, but it brings no capability these data need. It also comes with costs: bounded outputs that need an extra affine read-out, slower early training (§6.3), a ~4× simulation overhead, and sensitivity to noise-induced mis-calibration (§6.6).

**Where a quantum head could plausibly matter.** Honestly framed, the open possibilities are:

* **Quantum data.** If the input is already a quantum state (e.g. from a sensor or a quantum simulation), there is no classical encoding bottleneck, and quantum learners have provable, experimentally demonstrated advantages for some tasks (Huang et al., 2022). Classical images are the opposite case.
* **Matched inductive bias.** Problems whose structure aligns with the circuit's function class (periodic, group-symmetric or Fourier-sparse structure) could favour a quantum head *per parameter*. Showing that requires purpose-built datasets and strong classical baselines, not MNIST.
* **Beyond classical simulation.** Only circuits too large to simulate can offer a computational advantage. At that scale, barren plateaus, noise-induced plateaus and the expressivity/simulability tension (Cerezo et al., 2025) become the dominant problems, and the data-loading bottleneck of §2 does not go away.

**Where the hybrid is useful today.** As an engineering and teaching platform: a correct, reproducible end-to-end pipeline for hybrid training, gradient methods, noise studies and hardware deployment, plus a template for fair benchmarking against classical baselines.

## 8. Limitations

* **Scale.** 4 qubits and 72 circuit parameters; the state has 16 amplitudes and is trivially simulable. Nothing here extrapolates to large-scale QML.
* **Data regime.** 500 training images per class and 15 epochs. All models would improve with full datasets; the *relative* conclusions are plausible but untested in that regime.
* **Baselines are capacity-matched, not state-of-the-art.** Larger CNNs exceed every number reported here. The comparison isolates the head; it is not a leaderboard.
* **Hyperparameters.** One shared configuration, a modest search, and a disclosed preliminary sweep (§5). A per-model search could move individual numbers by a few tenths of a percent.
* **Statistics.** 5 seeds give low power; differences below ≈ 0.3–1 pp are unresolved. A single test split per task.
* **Noise model.** Local depolarizing noise plus shot noise only, evaluation only by default. No readout error, amplitude damping, coherent errors, crosstalk or device connectivity. The read-out recalibration needs labelled data measured under the same noise.
* **No hardware run is reported.** §9 shows how to run inference on IBM Quantum devices; those results would have to be reported separately.
* **Barren-plateau analysis** covers the ansatz in isolation (random parameters, $\langle Z_0\rangle$), not the full hybrid training loss.
* **NISQ constraints.** `StronglyEntanglingLayers` uses long-range CNOTs that need SWAPs on heavy-hex devices. The hardware-efficient ansatz maps better but scored slightly lower in simulation (§6.5).

## 9. Running on IBM Quantum hardware

The quantum layer accepts any PennyLane device, so a trained model can be evaluated on IBM Quantum hardware through the [PennyLane-Qiskit plugin](https://docs.pennylane.ai/projects/qiskit/en/stable/) without changing the model code:

```bash
pip install pennylane-qiskit qiskit-ibm-runtime
```

```python
import pennylane as qml
import torch
from qiskit_ibm_runtime import QiskitRuntimeService

from src.config import ExperimentConfig
from src.data import build_splits
from src.train import build_model, predict

run_dir = "results/mnist_multiclass_0-1-2-3"
config = ExperimentConfig.load(f"{run_dir}/config.json")
model = build_model("hybrid", config)
model.load_state_dict(torch.load(f"{run_dir}/seed_0/hybrid/best_model.pt"))
model.eval()

service = QiskitRuntimeService()
backend = service.least_busy(operational=True, simulator=False, min_num_qubits=config.n_features)
device = qml.device("qiskit.remote", wires=backend.num_qubits, backend=backend)

model.set_shots(4000)
model.quantum_head.set_device(device)

test_subset = torch.utils.data.Subset(build_splits(config).test, range(64))
preds, targets, _ = predict(model, torch.utils.data.DataLoader(test_subset, batch_size=16))
print("hardware accuracy on 64 test images:", (preds == targets).mean())
```

`QiskitRuntimeService()` expects credentials saved once with `QiskitRuntimeService.save_account(...)` (see the IBM Quantum documentation for the current channel and instance options). Practical notes:

* **Train in simulation, run inference on hardware.** Training end-to-end on hardware with the parameter-shift rule needs $1 + 2\,(P + n\cdot L_{\text{enc}})$ circuit executions per image, because the gradient must also flow back into the CNN through the encoded angles. With $P = 72$ circuit angles and 4 encoded features that is **153 circuits per image**, ≈ 4,900 per optimizer step at batch size 32, and ≈ 4.6 million circuits (≈ 4.6 billion shots at 1,000 shots each) for one 15-epoch training run on the 4-class task (notebook 02, §4). Inference needs 1 circuit per image.
* **Batching.** Parameter broadcasting is unrolled into one circuit per image; the plugin submits them through Qiskit Runtime primitives, so keep evaluation batches modest and watch your usage budget.
* **Connectivity.** `StronglyEntanglingLayers` uses CNOTs of range 1–3, which need SWAPs on heavy-hex devices. `--ansatz hardware_efficient` (nearest-neighbour ring) transpiles to shallower circuits and is the better choice for hardware runs, at a small accuracy cost in simulation (§6.5).
* **Noise.** Expect the contraction effect of §6.6 plus readout error. Error-mitigation options of the Runtime Estimator (e.g. readout mitigation, zero-noise extrapolation) can be enabled through the plugin; mitigated or not, report hardware results next to the simulated ones.
* **Noise-aware fine-tuning.** `--train-noise p` trains through a depolarizing channel on `default.mixed`; a natural next step is to fit `p` (or a full noise model exported from the backend) and fine-tune only the quantum head before deployment.

## 10. Reproducing the experiments

Tested with Python 3.12, PyTorch 2.15, PennyLane 0.45.1 on an Apple M1 CPU (no GPU is used or needed).

```bash
git clone https://github.com/rasidi3112/hybrid-quantum-classifier.git
cd hybrid-quantum-classifier
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
```

```bash
python -m pytest -q
```

```bash
python -m src.train --quick
```

```bash
python -m src.train --dataset mnist --classes 0 1 2 3 --seeds 0 1 2 3 4
```

```bash
bash scripts/reproduce.sh
```

`scripts/reproduce.sh` runs the tests, the circuit ablation, all four experiments with 5 seeds, the Fashion-MNIST transfer ablation, the summary tables, and re-executes the notebooks (≈ 1 hour on an M1 laptop: ablations ≈ 13 min each, the four main experiments ≈ 15 min, noise study ≈ 8 min). MNIST and Fashion-MNIST are downloaded automatically to `data/`.

**Useful flags** (`python -m src.train --help` lists all of them):

| Flag | Meaning | Default |
|---|---|---|
| `--dataset {mnist,fashion_mnist}` | dataset | `mnist` |
| `--classes 0 1 ...` | any 2 to `n_features` digit/garment labels | `0 1` |
| `--model {hybrid,cnn,mlp,all}` | which model(s) to train | `all` |
| `--seeds 0 1 2 ...` | seeds; results are aggregated | `0` |
| `--n-features N` | CNN output size = number of qubits | `4` |
| `--n-layers L` | variational layers | `6` |
| `--ansatz {strongly_entangling,hardware_efficient}` | circuit template | `strongly_entangling` |
| `--reupload` | data re-uploading before every layer | off |
| `--diff-method {backprop,adjoint,parameter-shift}` | gradient method | `backprop` |
| `--train-noise p` | train through a depolarizing channel | `0` |
| `--uniform-init` / `--init-std s` | circuit initialization | `N(0, 0.1²)` |
| `--config file.json` | load any `ExperimentConfig` fields from JSON | — |

**Reproducibility.** Every run fixes Python, NumPy and PyTorch seeds, enables PyTorch's deterministic algorithms, draws its data subset from a seeded generator, and writes `config.json`, per-epoch `history.json`, `metrics.json`, the best checkpoint (`best_model.pt`, selected on validation accuracy), a log file and all figures into `results/<run_name>/`.

## 11. Repository structure

```
hybrid-quantum-classifier/
├── README.md
├── LICENSE
├── requirements.txt
├── pytest.ini
├── scripts/
│   └── reproduce.sh                  end-to-end reproduction
├── src/
│   ├── config.py                     ExperimentConfig dataclass (all hyperparameters, validation)
│   ├── data.py                       stratified, seeded MNIST / Fashion-MNIST subsets
│   ├── classical_feature_extractor.py  CNN backbone → n bounded features
│   ├── quantum_circuit.py            encoding, ansätze, noise, QNode builder, QuantumLayer, drawing, gradient-variance study
│   ├── hybrid_model.py               HybridQuantumClassifier (CNN → VQC → affine read-out)
│   ├── baselines.py                  ClassicalCNN, BottleneckMLPClassifier, FeatureMLP
│   ├── train.py                      training / evaluation / probes / noise & shot evaluation / CLI
│   ├── ablation.py                   circuit ablation with validation-based selection
│   ├── summarize.py                  cross-experiment tables and figures (--rebuild-figures re-renders without retraining)
│   ├── noise_study.py                depolarizing noise with and without read-out recalibration
│   ├── plotting.py                   all figures (one consistent style)
│   └── utils.py                      seeding, logging, JSON, parameter counting
├── notebooks/
│   ├── 01_data_exploration.ipynb     datasets, PCA, encoding budget
│   ├── 02_hybrid_model_training.ipynb  circuit, Fourier view, gradients, barren plateaus, training, noise
│   └── 03_classical_comparison.ipynb paired statistics, probes, cost, ablation, robustness
├── tests/
│   └── test_models.py                shapes, parameter counts, gradient agreement, noise, shots, determinism
└── results/
    ├── overview.md                   all tables in one place
    ├── noise_recalibration.md        noise study table
    ├── figures/                      overview and notebook figures
    ├── ablation_*/                   ablation tables and plots
    ├── extra/                        side experiments (uniform-initialization check)
    └── <dataset>_<task>_<classes>/   per-experiment config, logs, metrics, histories, figures
```

## 12. Extending the project

* **New ansatz:** add a layer function next to `hardware_efficient_layer` in `src/quantum_circuit.py`, give it a `weight_shape` branch in `QuantumCircuitConfig`, and register its name in `ANSATZE`.
* **New encoding** (e.g. IQP-style or dense angle encoding): replace the `qml.AngleEmbedding` call in `make_circuit`; `n_encoding_layers` already tracks how often it is applied.
* **New device / hardware backend:** `model.quantum_head.set_device(qml.device(...))` — any PennyLane device works, including `lightning.qubit`, `qiskit.aer` and `qiskit.remote`.
* **New noise model:** extend `apply_noise` (amplitude damping, readout bit-flips, or a noise model built from backend calibration data).
* **New dataset:** add it to `DATASETS`, `CLASS_NAMES` and `NORMALIZATION`. Anything exposing `data` / `targets` like the torchvision MNIST family plugs straight into `src/data.py`.
* **New baseline:** implement `forward` and `parameter_breakdown()` and register it in `build_model` (`src/train.py`).

## 13. References

1. J. Preskill. *Quantum Computing in the NISQ era and beyond.* Quantum **2**, 79 (2018). [doi:10.22331/q-2018-08-06-79](https://doi.org/10.22331/q-2018-08-06-79)
2. E. Farhi, H. Neven. *Classification with Quantum Neural Networks on Near Term Processors.* arXiv:1802.06002 (2018). [arXiv](https://arxiv.org/abs/1802.06002)
3. K. Mitarai, M. Negoro, M. Kitagawa, K. Fujii. *Quantum circuit learning.* Phys. Rev. A **98**, 032309 (2018). [doi:10.1103/PhysRevA.98.032309](https://doi.org/10.1103/PhysRevA.98.032309)
4. M. Schuld, A. Bocharov, K. M. Svore, N. Wiebe. *Circuit-centric quantum classifiers.* Phys. Rev. A **101**, 032308 (2020). [doi:10.1103/PhysRevA.101.032308](https://doi.org/10.1103/PhysRevA.101.032308)
5. V. Havlíček et al. *Supervised learning with quantum-enhanced feature spaces.* Nature **567**, 209–212 (2019). [doi:10.1038/s41586-019-0980-2](https://doi.org/10.1038/s41586-019-0980-2)
6. M. Benedetti, E. Lloyd, S. Sack, M. Fiorentini. *Parameterized quantum circuits as machine learning models.* Quantum Sci. Technol. **4**, 043001 (2019). [doi:10.1088/2058-9565/ab4eb5](https://doi.org/10.1088/2058-9565/ab4eb5)
7. A. Pérez-Salinas, A. Cervera-Lierta, E. Gil-Fuster, J. I. Latorre. *Data re-uploading for a universal quantum classifier.* Quantum **4**, 226 (2020). [doi:10.22331/q-2020-02-06-226](https://doi.org/10.22331/q-2020-02-06-226)
8. M. Schuld, R. Sweke, J. J. Meyer. *Effect of data encoding on the expressive power of variational quantum-machine-learning models.* Phys. Rev. A **103**, 032430 (2021). [doi:10.1103/PhysRevA.103.032430](https://doi.org/10.1103/PhysRevA.103.032430)
9. M. Schuld. *Supervised quantum machine learning models are kernel methods.* arXiv:2101.11020 (2021). [arXiv](https://arxiv.org/abs/2101.11020)
10. A. Mari, T. R. Bromley, J. Izaac, M. Schuld, N. Killoran. *Transfer learning in hybrid classical-quantum neural networks.* Quantum **4**, 340 (2020). [doi:10.22331/q-2020-10-09-340](https://doi.org/10.22331/q-2020-10-09-340)
11. A. Kandala et al. *Hardware-efficient variational quantum eigensolver for small molecules and quantum magnets.* Nature **549**, 242–246 (2017). [doi:10.1038/nature23879](https://doi.org/10.1038/nature23879)
12. M. Schuld, V. Bergholm, C. Gogolin, J. Izaac, N. Killoran. *Evaluating analytic gradients on quantum hardware.* Phys. Rev. A **99**, 032331 (2019). [doi:10.1103/PhysRevA.99.032331](https://doi.org/10.1103/PhysRevA.99.032331)
13. T. Jones, J. Gacon. *Efficient calculation of gradients in classical simulations of variational quantum algorithms.* arXiv:2009.02823 (2020). [arXiv](https://arxiv.org/abs/2009.02823)
14. J. R. McClean, S. Boixo, V. N. Smelyanskiy, R. Babbush, H. Neven. *Barren plateaus in quantum neural network training landscapes.* Nat. Commun. **9**, 4812 (2018). [doi:10.1038/s41467-018-07090-4](https://doi.org/10.1038/s41467-018-07090-4)
15. M. Cerezo, A. Sone, T. Volkoff, L. Cincio, P. J. Coles. *Cost function dependent barren plateaus in shallow parametrized quantum circuits.* Nat. Commun. **12**, 1791 (2021). [doi:10.1038/s41467-021-21728-w](https://doi.org/10.1038/s41467-021-21728-w)
16. E. Grant, L. Wossnig, M. Ostaszewski, M. Benedetti. *An initialization strategy for addressing barren plateaus in parametrized quantum circuits.* Quantum **3**, 214 (2019). [doi:10.22331/q-2019-12-09-214](https://doi.org/10.22331/q-2019-12-09-214)
17. K. Zhang, L. Liu, M.-H. Hsieh, D. Tao. *Escaping from the barren plateau via Gaussian initializations in deep variational quantum circuits.* NeurIPS 35 (2022). [arXiv:2203.09376](https://arxiv.org/abs/2203.09376)
18. S. Wang et al. *Noise-induced barren plateaus in variational quantum algorithms.* Nat. Commun. **12**, 6961 (2021). [doi:10.1038/s41467-021-27045-6](https://doi.org/10.1038/s41467-021-27045-6)
19. M. Larocca et al. *Barren plateaus in variational quantum computing.* Nat. Rev. Phys. **7**, 174–189 (2025). [doi:10.1038/s42254-025-00813-9](https://doi.org/10.1038/s42254-025-00813-9)
20. M. Cerezo et al. *Does provable absence of barren plateaus imply classical simulability?* Nat. Commun. (2025). [doi:10.1038/s41467-025-63099-6](https://doi.org/10.1038/s41467-025-63099-6)
21. A. Abbas et al. *The power of quantum neural networks.* Nat. Comput. Sci. **1**, 403–409 (2021). [doi:10.1038/s43588-021-00084-1](https://doi.org/10.1038/s43588-021-00084-1)
22. M. Schuld, N. Killoran. *Is quantum advantage the right goal for quantum machine learning?* PRX Quantum **3**, 030101 (2022). [doi:10.1103/PRXQuantum.3.030101](https://doi.org/10.1103/PRXQuantum.3.030101)
23. J. Bowles, S. Ahmed, M. Schuld. *Better than classical? The subtle art of benchmarking quantum machine learning models.* arXiv:2403.07059 (2024). [arXiv](https://arxiv.org/abs/2403.07059)
24. V. Bergholm et al. *PennyLane: Automatic differentiation of hybrid quantum-classical computations.* arXiv:1811.04968 (2018). [arXiv](https://arxiv.org/abs/1811.04968)
25. Y. LeCun, L. Bottou, Y. Bengio, P. Haffner. *Gradient-based learning applied to document recognition.* Proc. IEEE **86**(11), 2278–2324 (1998).
26. H. Xiao, K. Rasul, R. Vollgraf. *Fashion-MNIST: a novel image dataset for benchmarking machine learning algorithms.* arXiv:1708.07747 (2017). [arXiv](https://arxiv.org/abs/1708.07747)
27. H.-Y. Huang et al. *Quantum advantage in learning from experiments.* Science **376**, 1182–1186 (2022). [doi:10.1126/science.abn7293](https://doi.org/10.1126/science.abn7293)

## 14. License

Released under the [MIT License](LICENSE).
