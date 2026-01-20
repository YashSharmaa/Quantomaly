"""
Quantum circuit components for QUPID.

This module implements the parameterized quantum circuits used in QUPID,
including amplitude encoding for complex data and variational ansatz layers.

Author: Yash Sharma
Email: connect@yashsharma.ai
"""

from __future__ import annotations

from typing import List, Optional, Tuple, Union

import numpy as np
import pennylane as qml
import torch
import torch.nn as nn


class AmplitudeEncoder:
    """Amplitude encoding for complex-valued data.

    Encodes classical complex data into quantum state amplitudes.
    For n_qubits, can encode 2^n_qubits complex amplitudes.
    """

    def __init__(self, n_qubits: int):
        """Initialize amplitude encoder.

        Args:
            n_qubits: Number of qubits (determines encoding capacity)
        """
        self.n_qubits = n_qubits
        self.n_amplitudes = 2**n_qubits

    def encode(self, features: torch.Tensor) -> None:
        """Apply amplitude encoding to the quantum circuit.

        Uses PennyLane's AmplitudeEmbedding for state preparation.

        Args:
            features: Complex tensor of shape (n_amplitudes,) to encode
        """
        # Normalize features for valid quantum state
        if features.is_complex():
            norm = torch.sqrt(torch.sum(torch.abs(features) ** 2))
        else:
            norm = torch.sqrt(torch.sum(features**2))

        norm = torch.clamp(norm, min=1e-10)
        normalized = features / norm

        # Pad if necessary
        if len(normalized) < self.n_amplitudes:
            if normalized.is_complex():
                padding = torch.zeros(
                    self.n_amplitudes - len(normalized),
                    dtype=normalized.dtype,
                    device=normalized.device,
                )
            else:
                padding = torch.zeros(
                    self.n_amplitudes - len(normalized),
                    dtype=normalized.dtype,
                    device=normalized.device,
                )
            normalized = torch.cat([normalized, padding])
        elif len(normalized) > self.n_amplitudes:
            normalized = normalized[: self.n_amplitudes]

        # Apply amplitude embedding
        qml.AmplitudeEmbedding(
            normalized,
            wires=range(self.n_qubits),
            normalize=True,
            pad_with=0.0,
        )


class ParameterizedAnsatz:
    """Parameterized variational ansatz for QNN.

    Implements alternating layers of:
    1. Single-qubit rotations (RY, RZ)
    2. Entangling CNOT gates in circular arrangement
    """

    def __init__(
        self,
        n_qubits: int,
        n_layers: int = 3,
        rotation_gates: List[str] = None,
    ):
        """Initialize parameterized ansatz.

        Args:
            n_qubits: Number of qubits
            n_layers: Number of variational layers
            rotation_gates: List of rotation gate types (default: ['RY', 'RZ'])
        """
        self.n_qubits = n_qubits
        self.n_layers = n_layers
        self.rotation_gates = rotation_gates or ["RY", "RZ"]

        # Calculate number of parameters
        self.n_params_per_layer = n_qubits * len(self.rotation_gates)
        self.n_params = n_layers * self.n_params_per_layer

    def apply(self, params: torch.Tensor) -> None:
        """Apply the parameterized ansatz to the circuit.

        Args:
            params: Parameter tensor of shape (n_params,)
        """
        param_idx = 0

        for layer in range(self.n_layers):
            # Single-qubit rotation layer
            for qubit in range(self.n_qubits):
                for gate_name in self.rotation_gates:
                    if gate_name == "RY":
                        qml.RY(params[param_idx], wires=qubit)
                    elif gate_name == "RZ":
                        qml.RZ(params[param_idx], wires=qubit)
                    elif gate_name == "RX":
                        qml.RX(params[param_idx], wires=qubit)
                    param_idx += 1

            # Entangling layer (circular CNOT arrangement)
            for qubit in range(self.n_qubits):
                qml.CNOT(wires=[qubit, (qubit + 1) % self.n_qubits])

    def get_init_params(self, seed: Optional[int] = None) -> torch.Tensor:
        """Get randomly initialized parameters.

        Args:
            seed: Random seed for reproducibility

        Returns:
            Initial parameter tensor
        """
        if seed is not None:
            torch.manual_seed(seed)
        return torch.randn(self.n_params) * 0.1


class QuantumCircuit(nn.Module):
    """Complete quantum circuit module for QUPID.

    Combines amplitude encoding, parameterized ansatz, and measurement
    into a differentiable PyTorch module.
    """

    def __init__(
        self,
        n_qubits: int = 5,
        n_layers: int = 3,
        n_measurements: int = None,
        device_name: str = "default.qubit",
        diff_method: str = "backprop",
    ):
        """Initialize quantum circuit.

        Args:
            n_qubits: Number of qubits
            n_layers: Number of ansatz layers
            n_measurements: Number of measurement outputs (default: n_qubits)
            device_name: PennyLane device name
            diff_method: Differentiation method for gradients
        """
        super().__init__()

        self.n_qubits = n_qubits
        self.n_layers = n_layers
        self.n_measurements = n_measurements or n_qubits
        self.device_name = device_name
        self.diff_method = diff_method

        # Initialize components
        self.encoder = AmplitudeEncoder(n_qubits)
        self.ansatz = ParameterizedAnsatz(n_qubits, n_layers)

        # Initialize trainable parameters
        self.params = nn.Parameter(self.ansatz.get_init_params())

        # Create quantum device and QNode
        self.dev = qml.device(device_name, wires=n_qubits)
        self._create_qnode()

    def _create_qnode(self):
        """Create the quantum node for circuit execution."""

        @qml.qnode(self.dev, interface="torch", diff_method=self.diff_method)
        def circuit(features, params):
            # Amplitude encoding
            self.encoder.encode(features)

            # Parameterized ansatz
            self.ansatz.apply(params)

            # Measurements - expectation values of Pauli-Z on each qubit
            return [qml.expval(qml.PauliZ(i)) for i in range(self.n_measurements)]

        self.qnode = circuit

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Forward pass through quantum circuit.

        Args:
            x: Input tensor of shape (batch_size, n_features) or (n_features,)

        Returns:
            Measurement results of shape (batch_size, n_measurements) or (n_measurements,)
        """
        if x.dim() == 1:
            # Single sample
            measurements = self.qnode(x, self.params)
            return torch.stack(measurements)
        else:
            # Batch processing
            batch_results = []
            for sample in x:
                measurements = self.qnode(sample, self.params)
                batch_results.append(torch.stack(measurements))
            return torch.stack(batch_results)

    def get_n_params(self) -> int:
        """Get total number of trainable parameters."""
        return self.ansatz.n_params


class NoisyQuantumCircuit(QuantumCircuit):
    """Quantum circuit with depolarizing noise for R-QUPID.

    Adds a depolarizing channel after the parameterized ansatz to
    provide differential privacy guarantees through quantum noise.
    """

    def __init__(
        self,
        n_qubits: int = 5,
        n_layers: int = 3,
        n_measurements: int = None,
        noise_strength: float = 0.01,
        device_name: str = "default.mixed",
        diff_method: str = "backprop",
    ):
        """Initialize noisy quantum circuit.

        Args:
            n_qubits: Number of qubits
            n_layers: Number of ansatz layers
            n_measurements: Number of measurement outputs
            noise_strength: Depolarizing noise strength p in [0, 1]
            device_name: PennyLane device name (must support mixed states)
            diff_method: Differentiation method
        """
        self.noise_strength = noise_strength
        super().__init__(
            n_qubits=n_qubits,
            n_layers=n_layers,
            n_measurements=n_measurements,
            device_name=device_name,
            diff_method=diff_method,
        )

    def _create_qnode(self):
        """Create quantum node with depolarizing noise."""

        @qml.qnode(self.dev, interface="torch", diff_method=self.diff_method)
        def noisy_circuit(features, params):
            # Amplitude encoding
            self.encoder.encode(features)

            # Parameterized ansatz
            self.ansatz.apply(params)

            # Depolarizing noise channel on all qubits
            for qubit in range(self.n_qubits):
                qml.DepolarizingChannel(self.noise_strength, wires=qubit)

            # Measurements
            return [qml.expval(qml.PauliZ(i)) for i in range(self.n_measurements)]

        self.qnode = noisy_circuit


class PartitionedQuantumCircuit(nn.Module):
    """Partitioned quantum circuit ensemble for QUPID.

    Manages multiple quantum circuits, each processing a partition
    of the input data (e.g., measurements from neighboring PMUs).
    """

    def __init__(
        self,
        n_partitions: int = 4,
        n_qubits_per_partition: int = 5,
        n_layers: int = 3,
        use_noise: bool = False,
        noise_strength: float = 0.01,
    ):
        """Initialize partitioned quantum circuits.

        Args:
            n_partitions: Number of partitions (K in paper)
            n_qubits_per_partition: Qubits per partition circuit
            n_layers: Ansatz layers per circuit
            use_noise: Whether to use noisy circuits (for R-QUPID)
            noise_strength: Noise strength if using noisy circuits
        """
        super().__init__()

        self.n_partitions = n_partitions
        self.n_qubits_per_partition = n_qubits_per_partition
        self.n_layers = n_layers
        self.use_noise = use_noise
        self.noise_strength = noise_strength

        # Features per partition (2^n_qubits complex values)
        self.features_per_partition = 2**n_qubits_per_partition

        # Create partition circuits
        circuit_class = NoisyQuantumCircuit if use_noise else QuantumCircuit
        device_name = "default.mixed" if use_noise else "default.qubit"

        self.circuits = nn.ModuleList()
        for _ in range(n_partitions):
            if use_noise:
                circuit = NoisyQuantumCircuit(
                    n_qubits=n_qubits_per_partition,
                    n_layers=n_layers,
                    noise_strength=noise_strength,
                    device_name=device_name,
                )
            else:
                circuit = QuantumCircuit(
                    n_qubits=n_qubits_per_partition,
                    n_layers=n_layers,
                    device_name=device_name,
                )
            self.circuits.append(circuit)

        # Output dimension
        self.output_dim = n_partitions * n_qubits_per_partition

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Process partitioned input through quantum circuits.

        Args:
            x: Input tensor of shape (batch_size, n_partitions * features_per_partition)
               or (batch_size, n_partitions, features_per_partition)

        Returns:
            Concatenated outputs of shape (batch_size, output_dim)
        """
        batch_size = x.shape[0]

        # Reshape if necessary
        if x.dim() == 2:
            # Split into partitions
            x = x.reshape(batch_size, self.n_partitions, -1)

        # Process each partition through its circuit
        partition_outputs = []
        for i, circuit in enumerate(self.circuits):
            partition_input = x[:, i, : self.features_per_partition]
            partition_output = circuit(partition_input)
            partition_outputs.append(partition_output)

        # Concatenate partition outputs
        return torch.cat(partition_outputs, dim=-1)

    def get_n_params(self) -> int:
        """Get total number of trainable parameters across all circuits."""
        return sum(c.get_n_params() for c in self.circuits)
