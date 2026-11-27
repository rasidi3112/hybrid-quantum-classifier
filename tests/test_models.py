import math

import pytest
import torch

from src.baselines import BottleneckMLPClassifier, ClassicalCNN, matched_hidden_dim, mlp_head_parameters
from src.config import ExperimentConfig
from src.hybrid_model import HybridQuantumClassifier
from src.quantum_circuit import QuantumCircuitConfig, QuantumLayer, draw_text, gradient_variance
from src.train import build_model, quantum_head_size
from src.utils import set_seed


@pytest.fixture
def images() -> torch.Tensor:
    torch.manual_seed(0)
    return torch.randn(6, 1, 28, 28)


@pytest.mark.parametrize("n_classes, ansatz, reupload", [(2, "strongly_entangling", False), (4, "hardware_efficient", True)])
def test_hybrid_forward_and_backward(images, n_classes, ansatz, reupload):
    model = HybridQuantumClassifier(n_classes, n_features=4, n_layers=2, ansatz=ansatz, reupload=reupload)
    logits = model(images)
    assert logits.shape == (6, n_classes)
    assert logits.dtype == torch.float32
    logits.sum().backward()
    assert model.quantum_head.weights.grad is not None
    assert torch.isfinite(model.quantum_head.weights.grad).all()


def test_circuit_parameter_counts():
    assert QuantumCircuitConfig(n_qubits=4, n_layers=4, n_outputs=4).n_parameters == 48
    assert QuantumCircuitConfig(n_qubits=4, n_layers=4, n_outputs=4, ansatz="hardware_efficient").n_parameters == 32
    model = HybridQuantumClassifier(4, n_features=4, n_layers=4)
    breakdown = model.parameter_breakdown()
    assert breakdown["quantum_circuit"] == 48
    assert breakdown["output_scaling"] == 8
    assert breakdown["total"] == sum(p.numel() for p in model.parameters())


def test_feature_range_is_bounded(images):
    model = HybridQuantumClassifier(2)
    model.train()
    features = model.extract_features(images)
    assert features.shape == (6, 4)
    assert features.abs().max() <= 1.0


@pytest.mark.parametrize("ansatz", ["strongly_entangling", "hardware_efficient"])
def test_gradient_methods_agree(ansatz):
    torch.manual_seed(1)
    inputs = torch.rand(3, 4) * 2 - 1
    base = QuantumCircuitConfig(n_qubits=4, n_layers=2, n_outputs=2, ansatz=ansatz, reupload=True, init_std=0.5)
    reference = QuantumLayer(base)
    weights = reference.weights.detach().clone()
    gradients = {}
    for method in ("backprop", "adjoint", "parameter-shift"):
        layer = QuantumLayer(QuantumCircuitConfig(**{**base.__dict__, "diff_method": method}))
        with torch.no_grad():
            layer.weights.copy_(weights)
        layer(inputs).sum().backward()
        gradients[method] = layer.weights.grad.double()
    torch.testing.assert_close(gradients["adjoint"], gradients["backprop"], atol=1e-4, rtol=1e-4)
    torch.testing.assert_close(gradients["parameter-shift"], gradients["backprop"], atol=1e-4, rtol=1e-4)


def test_depolarizing_noise_contracts_expectations(images):
    model = HybridQuantumClassifier(4, n_layers=2)
    model.eval()
    with torch.no_grad():
        clean = model.expectation_values(images)
        model.set_noise(0.1)
        noisy = model.expectation_values(images)
    assert (noisy.abs() <= clean.abs() + 1e-6).all()


def test_finite_shots_are_close_to_exact(images):
    model = HybridQuantumClassifier(2, n_layers=1)
    model.eval()
    with torch.no_grad():
        exact = model.expectation_values(images)
        model.set_shots(20000)
        sampled = model.expectation_values(images)
    assert (sampled - exact).abs().max() < 0.05


def test_initialization_is_reproducible():
    set_seed(3)
    first = HybridQuantumClassifier(2).state_dict()
    set_seed(3)
    second = HybridQuantumClassifier(2).state_dict()
    for key in first:
        torch.testing.assert_close(first[key], second[key])


def test_small_init_is_small_and_uniform_init_spans_circle():
    set_seed(0)
    small = QuantumLayer(QuantumCircuitConfig(init_std=0.1)).weights
    uniform = QuantumLayer(QuantumCircuitConfig(init_std=None)).weights
    assert small.abs().max() < 0.5
    assert 0 <= uniform.min() and uniform.max() < 2 * math.pi


def test_baselines_have_comparable_capacity(images):
    config = ExperimentConfig(classes=(0, 1, 2, 3), n_layers=4)
    hybrid, cnn, mlp = (build_model(name, config) for name in ("hybrid", "cnn", "mlp"))
    totals = [m.parameter_breakdown()["total"] for m in (hybrid, cnn, mlp)]
    assert max(totals) / min(totals) < 1.05
    assert abs(mlp.parameter_breakdown()["head"] - quantum_head_size(config)) <= config.n_features + config.n_classes + 1
    assert cnn(images).shape == (6, 4) and mlp(images).shape == (6, 4)


def test_matched_hidden_dim():
    hidden = matched_hidden_dim(56, 4, 4)
    assert abs(mlp_head_parameters(4, hidden, 4) - 56) <= 9
    assert isinstance(BottleneckMLPClassifier(2, head_hidden_dim=hidden), torch.nn.Module)
    assert isinstance(ClassicalCNN(2), torch.nn.Module)


def test_config_validation():
    with pytest.raises(ValueError):
        ExperimentConfig(classes=(0, 1, 2, 3, 4), n_features=4)
    with pytest.raises(ValueError):
        ExperimentConfig(dataset="cifar10")
    assert ExperimentConfig(classes=(0, 1)).task == "binary"
    assert ExperimentConfig(classes=(3, 5, 7), n_features=4).run_name == "mnist_multiclass_3-5-7"


def test_circuit_drawing_and_gradient_variance():
    model = HybridQuantumClassifier(2, n_layers=2, reupload=True)
    text = draw_text(model)
    assert text.count("AngleEmbedding") >= 2
    result = gradient_variance(3, 3, init_std=None, n_samples=16)
    assert result["mean_variance"] > 0
