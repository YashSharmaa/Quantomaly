"""
QUPID: Partitioned Quantum Neural Network for Anomaly Detection.

This module implements the main QUPID architecture combining:
- Partitioned quantum circuits for processing complex phasor data
- Classical fully connected layers for final classification

Author: Yash Sharma
Email: connect@yashsharma.ai
"""

from __future__ import annotations

from typing import List, Optional, Tuple, Union

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from src.models.quantum_circuit import PartitionedQuantumCircuit, QuantumCircuit


class ClassicalHead(nn.Module):
    """Classical neural network head for QUPID.

    Processes concatenated quantum circuit outputs through
    fully connected layers for final classification.
    """

    def __init__(
        self,
        input_dim: int,
        hidden_dim: int = 64,
        n_classes: int = 6,
        dropout: float = 0.1,
    ):
        """Initialize classical head.

        Args:
            input_dim: Input dimension from quantum circuits
            hidden_dim: Hidden layer dimension
            n_classes: Number of output classes
            dropout: Dropout probability
        """
        super().__init__()

        self.fc1 = nn.Linear(input_dim, hidden_dim)
        self.fc2 = nn.Linear(hidden_dim, n_classes)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Forward pass through classical layers.

        Args:
            x: Input tensor of shape (batch_size, input_dim)

        Returns:
            Logits of shape (batch_size, n_classes)
        """
        x = F.relu(self.fc1(x))
        x = self.dropout(x)
        x = self.fc2(x)
        return x


class QUPID(nn.Module):
    """QUPID: Partitioned Quantum Neural Network for Anomaly Detection.

    Architecture:
    1. Input partitioning: Divide complex phasor data into K partitions
       (each partition contains data from neighboring PMUs)
    2. Quantum processing: Each partition processed by a parameterized
       quantum circuit with amplitude encoding
    3. Feature concatenation: Combine outputs from all quantum circuits
    4. Classical head: Fully connected layers for classification

    The partitioning scheme addresses scalability by using O(K * log2(features))
    qubits instead of O(log2(total_features)) qubits.
    """

    def __init__(
        self,
        n_features: int = 48,
        n_partitions: int = 4,
        n_qubits_per_partition: int = 5,
        n_layers: int = 3,
        n_classes: int = 6,
        hidden_dim: int = 64,
        dropout: float = 0.1,
        use_complex: bool = True,
    ):
        """Initialize QUPID model.

        Args:
            n_features: Total number of input features (complex values)
            n_partitions: Number of partitions (K in paper)
            n_qubits_per_partition: Qubits per quantum circuit
            n_layers: Ansatz layers per circuit
            n_classes: Number of output classes
            hidden_dim: Hidden dimension in classical head
            dropout: Dropout probability
            use_complex: Whether input data is complex-valued
        """
        super().__init__()

        self.n_features = n_features
        self.n_partitions = n_partitions
        self.n_qubits_per_partition = n_qubits_per_partition
        self.n_layers = n_layers
        self.n_classes = n_classes
        self.use_complex = use_complex

        # Calculate features per partition
        self.features_per_partition = n_features // n_partitions
        self.quantum_input_size = 2**n_qubits_per_partition

        # Partitioned quantum circuits
        self.quantum_circuits = PartitionedQuantumCircuit(
            n_partitions=n_partitions,
            n_qubits_per_partition=n_qubits_per_partition,
            n_layers=n_layers,
            use_noise=False,
        )

        # Classical classification head
        quantum_output_dim = n_partitions * n_qubits_per_partition
        self.classical_head = ClassicalHead(
            input_dim=quantum_output_dim,
            hidden_dim=hidden_dim,
            n_classes=n_classes,
            dropout=dropout,
        )

    def _prepare_quantum_input(self, x: torch.Tensor) -> torch.Tensor:
        """Prepare input for quantum circuits.

        Handles complex data, partitioning, and padding to power of 2.

        Args:
            x: Input tensor of shape (batch_size, n_features)

        Returns:
            Prepared tensor of shape (batch_size, n_partitions, quantum_input_size)
        """
        batch_size = x.shape[0]

        # Partition the input
        x_partitioned = x.reshape(batch_size, self.n_partitions, -1)

        # Pad each partition to quantum_input_size
        current_size = x_partitioned.shape[-1]
        if current_size < self.quantum_input_size:
            if x.is_complex():
                padding = torch.zeros(
                    batch_size,
                    self.n_partitions,
                    self.quantum_input_size - current_size,
                    dtype=x.dtype,
                    device=x.device,
                )
            else:
                padding = torch.zeros(
                    batch_size,
                    self.n_partitions,
                    self.quantum_input_size - current_size,
                    dtype=x.dtype,
                    device=x.device,
                )
            x_partitioned = torch.cat([x_partitioned, padding], dim=-1)
        elif current_size > self.quantum_input_size:
            x_partitioned = x_partitioned[..., : self.quantum_input_size]

        return x_partitioned

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Forward pass through QUPID.

        Args:
            x: Input tensor of shape (batch_size, n_features)
               Can be real or complex valued

        Returns:
            Class logits of shape (batch_size, n_classes)
        """
        # Prepare input for quantum circuits
        x_quantum = self._prepare_quantum_input(x)

        # Process through partitioned quantum circuits
        quantum_features = self.quantum_circuits(x_quantum)

        # Ensure float32 for classical layers
        quantum_features = quantum_features.float()

        # Classification through classical head
        logits = self.classical_head(quantum_features)

        return logits

    def predict(self, x: torch.Tensor) -> torch.Tensor:
        """Get predicted class labels.

        Args:
            x: Input tensor

        Returns:
            Predicted class labels of shape (batch_size,)
        """
        logits = self.forward(x)
        return torch.argmax(logits, dim=-1)

    def predict_proba(self, x: torch.Tensor) -> torch.Tensor:
        """Get class probabilities.

        Args:
            x: Input tensor

        Returns:
            Class probabilities of shape (batch_size, n_classes)
        """
        logits = self.forward(x)
        return F.softmax(logits, dim=-1)

    def get_quantum_features(self, x: torch.Tensor) -> torch.Tensor:
        """Extract quantum feature representations.

        Args:
            x: Input tensor

        Returns:
            Quantum features of shape (batch_size, quantum_output_dim)
        """
        x_quantum = self._prepare_quantum_input(x)
        return self.quantum_circuits(x_quantum)

    def get_n_params(self) -> int:
        """Get total number of trainable parameters."""
        quantum_params = self.quantum_circuits.get_n_params()
        classical_params = sum(p.numel() for p in self.classical_head.parameters())
        return quantum_params + classical_params

    @property
    def total_qubits(self) -> int:
        """Total number of qubits used by the model."""
        return self.n_partitions * self.n_qubits_per_partition


class QUPIDLite(nn.Module):
    """Lightweight QUPID variant for faster training and inference.

    Uses a single quantum circuit with angle encoding instead of
    amplitude encoding for simpler implementation.
    """

    def __init__(
        self,
        n_features: int = 48,
        n_qubits: int = 8,
        n_layers: int = 3,
        n_classes: int = 6,
        hidden_dim: int = 32,
        dropout: float = 0.1,
    ):
        """Initialize QUPIDLite model.

        Args:
            n_features: Number of input features (for complex data, this is the complex dim)
            n_qubits: Number of qubits
            n_layers: Number of ansatz layers
            n_classes: Number of output classes
            hidden_dim: Hidden dimension in classical head
            dropout: Dropout probability
        """
        super().__init__()

        self.n_features = n_features
        self.n_qubits = n_qubits
        self.n_layers = n_layers
        self.n_classes = n_classes

        # Feature projection to match qubit count
        # Handles both real (n_features) and complex (2*n_features when converted)
        self.feature_projection = nn.Linear(n_features * 2, n_qubits)

        # Single quantum circuit
        self.quantum_circuit = QuantumCircuit(
            n_qubits=n_qubits,
            n_layers=n_layers,
        )

        # Classical head
        self.classical_head = ClassicalHead(
            input_dim=n_qubits,
            hidden_dim=hidden_dim,
            n_classes=n_classes,
            dropout=dropout,
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Forward pass through QUPIDLite.

        Args:
            x: Input tensor (can be complex or real)

        Returns:
            Class logits
        """
        # Convert complex to real if necessary
        if x.is_complex():
            x = torch.cat([x.real, x.imag], dim=-1)
        else:
            # If real, pad to expected size (n_features * 2)
            expected_size = self.n_features * 2
            if x.shape[-1] < expected_size:
                padding = torch.zeros(
                    *x.shape[:-1], expected_size - x.shape[-1],
                    dtype=x.dtype, device=x.device
                )
                x = torch.cat([x, padding], dim=-1)
            elif x.shape[-1] > expected_size:
                x = x[..., :expected_size]

        # Ensure float32
        x = x.float()

        # Project features
        x = self.feature_projection(x)
        x = torch.tanh(x) * np.pi  # Scale to [-pi, pi] for angle encoding

        # Quantum processing
        quantum_features = self.quantum_circuit(x)

        # Ensure float32 for classical layers
        quantum_features = quantum_features.float()

        # Classification
        return self.classical_head(quantum_features)
