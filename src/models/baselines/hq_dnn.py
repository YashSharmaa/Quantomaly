"""
Hybrid Quantum-Classical Deep Neural Network baseline.

A standard quantum-classical hybrid approach that uses classical feature
extraction followed by a variational quantum circuit.

Author: Yash Sharma
Email: connect@yashsharma.ai
"""

from __future__ import annotations

from typing import Optional

import numpy as np
import pennylane as qml
import torch
import torch.nn as nn
import torch.nn.functional as F


class HQDNN(nn.Module):
    """Hybrid Quantum-Classical Deep Neural Network.

    Two-phase architecture:
    1. Classical feature extraction using fully connected layers
    2. Variational quantum circuit for classification

    This is a standard approach used in prior works on quantum
    anomaly detection.
    """

    def __init__(
        self,
        n_features: int,
        n_classes: int = 6,
        n_qubits: int = 4,
        n_layers: int = 2,
        hidden_dim: int = 32,
        dropout: float = 0.1,
    ):
        """Initialize HQ-DNN.

        Args:
            n_features: Number of input features
            n_classes: Number of output classes
            n_qubits: Number of qubits for quantum circuit
            n_layers: Number of variational layers
            hidden_dim: Hidden dimension for classical layers
            dropout: Dropout probability
        """
        super().__init__()

        self.n_features = n_features
        self.n_classes = n_classes
        self.n_qubits = n_qubits
        self.n_layers = n_layers

        # Classical feature extraction
        self.feature_extractor = nn.Sequential(
            nn.Linear(n_features, hidden_dim),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, n_qubits),
            nn.Tanh(),  # Scale to [-1, 1] for angle encoding
        )

        # Quantum circuit parameters
        # Parameters for RY rotation: n_layers * n_qubits
        self.n_params = n_layers * n_qubits
        self.q_params = nn.Parameter(torch.randn(self.n_params) * 0.1)

        # Create quantum device
        self.dev = qml.device("default.qubit", wires=n_qubits)
        self._create_quantum_circuit()

        # Classical post-processing
        self.classifier = nn.Linear(n_qubits, n_classes)

    def _create_quantum_circuit(self):
        """Create the variational quantum circuit."""

        @qml.qnode(self.dev, interface="torch", diff_method="backprop")
        def circuit(inputs, params):
            # Angle encoding of classical features
            for i in range(self.n_qubits):
                qml.RY(inputs[i] * np.pi, wires=i)

            # Variational layers
            param_idx = 0
            for layer in range(self.n_layers):
                # Rotation layer
                for qubit in range(self.n_qubits):
                    qml.RY(params[param_idx], wires=qubit)
                    param_idx += 1

                # Entangling layer (CNOT ring)
                for qubit in range(self.n_qubits):
                    qml.CNOT(wires=[qubit, (qubit + 1) % self.n_qubits])

            # Measurements
            return [qml.expval(qml.PauliZ(i)) for i in range(self.n_qubits)]

        self.qnode = circuit

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Forward pass.

        Args:
            x: Input tensor of shape (batch_size, n_features)

        Returns:
            Logits of shape (batch_size, n_classes)
        """
        # Handle complex input
        if x.is_complex():
            x = torch.cat([x.real, x.imag], dim=-1)

        # Pad if necessary
        if x.shape[-1] < self.n_features:
            padding = torch.zeros(
                x.shape[0], self.n_features - x.shape[-1],
                device=x.device, dtype=x.dtype
            )
            x = torch.cat([x, padding], dim=-1)
        elif x.shape[-1] > self.n_features:
            x = x[:, :self.n_features]

        # Classical feature extraction
        features = self.feature_extractor(x)

        # Quantum circuit processing
        batch_results = []
        for sample in features:
            measurements = self.qnode(sample, self.q_params)
            batch_results.append(torch.stack(measurements))

        quantum_features = torch.stack(batch_results)

        # Classification
        return self.classifier(quantum_features)

    def predict(self, x: torch.Tensor) -> torch.Tensor:
        """Get predicted class labels."""
        return torch.argmax(self.forward(x), dim=-1)

    def predict_proba(self, x: torch.Tensor) -> torch.Tensor:
        """Get class probabilities."""
        return F.softmax(self.forward(x), dim=-1)
