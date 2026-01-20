"""Tests for QUPID model."""

import numpy as np
import pytest
import torch

from src.models.qupid import QUPID, QUPIDLite
from src.models.quantum_circuit import (
    QuantumCircuit,
    PartitionedQuantumCircuit,
    AmplitudeEncoder,
    ParameterizedAnsatz,
)


class TestQuantumCircuitComponents:
    """Tests for quantum circuit components."""

    def test_amplitude_encoder_init(self):
        """Test amplitude encoder initialization."""
        encoder = AmplitudeEncoder(n_qubits=3)

        assert encoder.n_qubits == 3
        assert encoder.n_amplitudes == 8

    def test_parameterized_ansatz_init(self):
        """Test parameterized ansatz initialization."""
        ansatz = ParameterizedAnsatz(n_qubits=4, n_layers=2)

        assert ansatz.n_qubits == 4
        assert ansatz.n_layers == 2
        assert ansatz.n_params == 2 * 4 * 2  # layers * qubits * gates

    def test_ansatz_param_initialization(self):
        """Test parameter initialization."""
        ansatz = ParameterizedAnsatz(n_qubits=3, n_layers=2)
        params = ansatz.get_init_params(seed=42)

        assert params.shape == (ansatz.n_params,)
        assert params.dtype == torch.float32


class TestQuantumCircuit:
    """Tests for QuantumCircuit module."""

    def test_init(self):
        """Test quantum circuit initialization."""
        circuit = QuantumCircuit(n_qubits=4, n_layers=2)

        assert circuit.n_qubits == 4
        assert circuit.n_layers == 2
        assert circuit.n_measurements == 4

    def test_forward_single(self):
        """Test forward pass with single sample."""
        circuit = QuantumCircuit(n_qubits=3, n_layers=1)

        # Input: 2^3 = 8 features
        x = torch.randn(8)
        output = circuit(x)

        assert output.shape == (3,)  # n_measurements
        # Expectation values should be in [-1, 1]
        assert torch.all(output >= -1) and torch.all(output <= 1)

    def test_forward_batch(self):
        """Test forward pass with batch."""
        circuit = QuantumCircuit(n_qubits=3, n_layers=1)

        batch_size = 4
        x = torch.randn(batch_size, 8)
        output = circuit(x)

        assert output.shape == (batch_size, 3)

    def test_gradient_flow(self):
        """Test that gradients flow through circuit."""
        circuit = QuantumCircuit(n_qubits=2, n_layers=1)
        x = torch.randn(4, requires_grad=False)

        output = circuit(x)
        loss = output.sum()
        loss.backward()

        # Check gradients exist on parameters
        assert circuit.params.grad is not None


class TestPartitionedQuantumCircuit:
    """Tests for PartitionedQuantumCircuit module."""

    def test_init(self):
        """Test partitioned circuit initialization."""
        pqc = PartitionedQuantumCircuit(
            n_partitions=4,
            n_qubits_per_partition=3,
            n_layers=2,
        )

        assert pqc.n_partitions == 4
        assert len(pqc.circuits) == 4
        assert pqc.output_dim == 4 * 3

    def test_forward(self):
        """Test forward pass through partitioned circuits."""
        n_partitions = 2
        n_qubits = 3
        features_per_partition = 2**n_qubits

        pqc = PartitionedQuantumCircuit(
            n_partitions=n_partitions,
            n_qubits_per_partition=n_qubits,
            n_layers=1,
        )

        batch_size = 2
        x = torch.randn(batch_size, n_partitions * features_per_partition)
        output = pqc(x)

        assert output.shape == (batch_size, n_partitions * n_qubits)


class TestQUPID:
    """Tests for QUPID model."""

    def test_init(self):
        """Test QUPID initialization."""
        model = QUPID(
            n_features=48,
            n_partitions=4,
            n_qubits_per_partition=4,
            n_layers=2,
            n_classes=6,
        )

        assert model.n_features == 48
        assert model.n_partitions == 4
        assert model.n_classes == 6
        assert model.total_qubits == 16

    def test_forward_real_input(self):
        """Test forward pass with real input."""
        model = QUPID(
            n_features=32,
            n_partitions=2,
            n_qubits_per_partition=4,
            n_layers=1,
            n_classes=6,
        )

        batch_size = 4
        x = torch.randn(batch_size, 32)
        output = model(x)

        assert output.shape == (batch_size, 6)

    def test_forward_complex_input(self):
        """Test forward pass with complex input."""
        model = QUPID(
            n_features=32,
            n_partitions=2,
            n_qubits_per_partition=4,
            n_layers=1,
            n_classes=6,
            use_complex=True,
        )

        batch_size = 4
        x = torch.randn(batch_size, 32) + 1j * torch.randn(batch_size, 32)
        x = x.to(torch.complex64)
        output = model(x)

        assert output.shape == (batch_size, 6)

    def test_predict(self):
        """Test prediction method."""
        model = QUPID(
            n_features=16,
            n_partitions=2,
            n_qubits_per_partition=3,
            n_classes=3,
        )

        x = torch.randn(4, 16)
        preds = model.predict(x)

        assert preds.shape == (4,)
        assert torch.all(preds >= 0) and torch.all(preds < 3)

    def test_predict_proba(self):
        """Test probability prediction."""
        model = QUPID(
            n_features=16,
            n_partitions=2,
            n_qubits_per_partition=3,
            n_classes=3,
        )

        x = torch.randn(4, 16)
        proba = model.predict_proba(x)

        assert proba.shape == (4, 3)
        # Probabilities should sum to 1
        assert torch.allclose(proba.sum(dim=-1), torch.ones(4), atol=1e-5)

    def test_get_quantum_features(self):
        """Test quantum feature extraction."""
        model = QUPID(
            n_features=32,
            n_partitions=4,
            n_qubits_per_partition=3,
            n_layers=1,
        )

        x = torch.randn(2, 32)
        features = model.get_quantum_features(x)

        expected_dim = 4 * 3  # partitions * qubits
        assert features.shape == (2, expected_dim)


class TestQUPIDLite:
    """Tests for QUPIDLite model."""

    def test_forward(self):
        """Test QUPIDLite forward pass."""
        model = QUPIDLite(
            n_features=20,
            n_qubits=4,
            n_layers=1,
            n_classes=3,
        )

        x = torch.randn(4, 20)
        output = model(x)

        assert output.shape == (4, 3)

    def test_complex_input(self):
        """Test QUPIDLite with complex input."""
        model = QUPIDLite(
            n_features=20,
            n_qubits=4,
            n_layers=1,
            n_classes=3,
        )

        x = torch.randn(4, 20) + 1j * torch.randn(4, 20)
        x = x.to(torch.complex64)
        output = model(x)

        assert output.shape == (4, 3)
