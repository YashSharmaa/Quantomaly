"""Tests for R-QUPID model with differential privacy."""

import numpy as np
import pytest
import torch

from src.models.r_qupid import RQUPID, GaussianNoiseLayer


class TestGaussianNoiseLayer:
    """Tests for Gaussian noise layer."""

    def test_init(self):
        """Test initialization."""
        layer = GaussianNoiseLayer(sigma=0.1, sensitivity=1.0)

        assert layer.sigma == 0.1
        assert layer.sensitivity == 1.0

    def test_forward_training(self):
        """Test forward pass adds noise during training."""
        layer = GaussianNoiseLayer(sigma=0.5)
        layer.train()

        x = torch.ones(100, 10)
        y = layer(x)

        # With noise, output should differ from input
        assert not torch.allclose(x, y)

        # But should be close (within a few sigma)
        diff = torch.abs(y - x)
        assert torch.all(diff < 3.0)  # Within ~3 sigma

    def test_forward_eval(self):
        """Test forward pass does not add noise during evaluation."""
        layer = GaussianNoiseLayer(sigma=0.5)
        layer.eval()

        x = torch.ones(10, 10)
        y = layer(x)

        assert torch.allclose(x, y)

    def test_complex_input(self):
        """Test with complex input."""
        layer = GaussianNoiseLayer(sigma=0.1)
        layer.train()

        x = torch.ones(10, 10) + 1j * torch.ones(10, 10)
        x = x.to(torch.complex64)
        y = layer(x)

        assert y.is_complex()
        assert not torch.allclose(x, y)

    def test_dp_params_calculation(self):
        """Test DP parameter calculation."""
        layer = GaussianNoiseLayer(sigma=0.1, sensitivity=1.0)

        # For epsilon=1, delta=1e-5, attack_bound=1
        sigma = layer.get_dp_params(epsilon=1.0, delta=1e-5, attack_bound=1.0)

        # Should be approximately sqrt(2 * ln(125000)) / 1 ~ 4.8
        assert 4.0 < sigma < 6.0


class TestRQUPID:
    """Tests for R-QUPID model."""

    def test_init(self):
        """Test R-QUPID initialization."""
        model = RQUPID(
            n_features=32,
            n_partitions=2,
            n_qubits_per_partition=4,
            n_layers=1,
            n_classes=6,
            classical_noise_sigma=0.1,
            quantum_noise_strength=0.01,
        )

        assert model.n_features == 32
        assert model.n_partitions == 2
        assert model.classical_noise_sigma == 0.1
        assert model.quantum_noise_strength == 0.01
        assert len(model.noise_layers) == 2

    def test_forward(self):
        """Test R-QUPID forward pass."""
        model = RQUPID(
            n_features=32,
            n_partitions=2,
            n_qubits_per_partition=4,
            n_layers=1,
            n_classes=4,
        )

        batch_size = 4
        x = torch.randn(batch_size, 32)
        output = model(x)

        assert output.shape == (batch_size, 4)

    def test_noise_during_training(self):
        """Test that noise is applied during training."""
        model = RQUPID(
            n_features=16,
            n_partitions=2,
            n_qubits_per_partition=3,
            n_classes=3,
            classical_noise_sigma=0.5,
        )
        model.train()

        x = torch.randn(4, 16)

        # Multiple forward passes should give different results
        outputs = [model(x) for _ in range(5)]

        # Check that outputs vary (due to noise)
        output_stack = torch.stack(outputs)
        variance = output_stack.var(dim=0)

        assert torch.any(variance > 0.001)

    def test_predict(self):
        """Test prediction method."""
        model = RQUPID(
            n_features=16,
            n_partitions=2,
            n_qubits_per_partition=3,
            n_classes=3,
        )

        x = torch.randn(4, 16)
        preds = model.predict(x)

        assert preds.shape == (4,)
        assert torch.all(preds >= 0) and torch.all(preds < 3)

    def test_compute_dp_parameters(self):
        """Test DP parameter computation."""
        model = RQUPID(
            n_features=16,
            n_partitions=4,
            n_qubits_per_partition=3,
            n_classes=3,
            quantum_noise_strength=0.1,
        )

        effective_eps, effective_delta = model.compute_dp_parameters(
            epsilon=1.0,
            delta=1e-5,
        )

        # effective_epsilon = K * epsilon
        assert np.isclose(effective_eps, 4.0)

        # effective_delta = K * (1-p) * sqrt(1-phi) * delta
        # With phi=0 (worst case): K * (1-p) * delta = 4 * 0.9 * 1e-5
        expected_delta = 4 * (1 - 0.1) * np.sqrt(1 - 0) * 1e-5
        assert np.isclose(effective_delta, expected_delta)

    def test_set_noise_parameters(self):
        """Test updating noise parameters."""
        model = RQUPID(
            n_features=16,
            n_partitions=2,
            n_qubits_per_partition=3,
            n_classes=3,
            classical_noise_sigma=0.1,
        )

        model.set_noise_parameters(classical_sigma=0.5)

        assert model.classical_noise_sigma == 0.5
        for layer in model.noise_layers:
            assert layer.sigma == 0.5

    def test_total_qubits(self):
        """Test total qubits property."""
        model = RQUPID(
            n_features=16,
            n_partitions=4,
            n_qubits_per_partition=5,
            n_classes=3,
        )

        assert model.total_qubits == 20
