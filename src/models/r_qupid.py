"""
R-QUPID: Robust QUPID with Differential Privacy via Quantum Noise.

This module implements R-QUPID, extending QUPID with:
- Classical Gaussian noise for differential privacy
- Quantum depolarizing noise for privacy amplification
- Certified robustness guarantees against adversarial attacks

The combination of classical and quantum noise provides stronger
privacy guarantees than either mechanism alone.

Author: Yash Sharma
Email: connect@yashsharma.ai
"""

from __future__ import annotations

import math
from typing import Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from src.models.quantum_circuit import PartitionedQuantumCircuit
from src.models.qupid import ClassicalHead


class GaussianNoiseLayer(nn.Module):
    """Gaussian noise layer for differential privacy.

    Adds calibrated Gaussian noise to achieve (epsilon, delta)-DP guarantees.
    """

    def __init__(
        self,
        sigma: float = 0.1,
        sensitivity: float = 1.0,
    ):
        """Initialize Gaussian noise layer.

        Args:
            sigma: Standard deviation of noise
            sensitivity: Input sensitivity (L2 norm bound)
        """
        super().__init__()
        self.sigma = sigma
        self.sensitivity = sensitivity

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Add Gaussian noise during training.

        Args:
            x: Input tensor

        Returns:
            Noisy tensor (noise only added during training)
        """
        if self.training and self.sigma > 0:
            if x.is_complex():
                noise_real = torch.randn_like(x.real) * self.sigma
                noise_imag = torch.randn_like(x.imag) * self.sigma
                return x + noise_real + 1j * noise_imag
            else:
                noise = torch.randn_like(x) * self.sigma
                return x + noise
        return x

    def get_dp_params(
        self,
        epsilon: float,
        delta: float,
        attack_bound: float = 1.0,
    ) -> float:
        """Calculate sigma for given DP parameters.

        For (epsilon, delta)-DP with Gaussian mechanism:
        sigma = sqrt(2 * ln(1.25/delta)) * sensitivity * attack_bound / epsilon

        Args:
            epsilon: Privacy budget
            delta: Privacy failure probability
            attack_bound: Maximum perturbation size

        Returns:
            Required sigma value
        """
        return math.sqrt(2 * math.log(1.25 / delta)) * self.sensitivity * attack_bound / epsilon


class RQUPID(nn.Module):
    """R-QUPID: Robust Partitioned Quantum Neural Network.

    Extends QUPID with certified robustness through:
    1. Classical Gaussian noise (DP mechanism A)
    2. Quantum depolarizing noise (privacy amplification)

    Privacy Guarantee (Lemma 5 from paper):
    R-QUPID satisfies (K*epsilon, K*(1-p)*sqrt(1-phi)*delta)-DP

    where:
    - K: number of partitions
    - epsilon, delta: base DP parameters from classical noise
    - p: depolarizing noise strength
    - phi: minimum dot product between quantum states

    Robustness Condition (Theorem 1):
    For input x, if E[y_c(x)] > e^(2K*epsilon) * max_{i!=c} E[y_i(x)]
                              + (1 + e^(K*epsilon)) * K * (1-p) * sqrt(1-phi) * delta
    then R-QUPID is robust to attacks of size <= 1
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
        classical_noise_sigma: float = 0.1,
        quantum_noise_strength: float = 0.01,
        use_complex: bool = True,
    ):
        """Initialize R-QUPID model.

        Args:
            n_features: Total number of input features
            n_partitions: Number of partitions (K)
            n_qubits_per_partition: Qubits per quantum circuit
            n_layers: Ansatz layers per circuit
            n_classes: Number of output classes
            hidden_dim: Hidden dimension in classical head
            dropout: Dropout probability
            classical_noise_sigma: Gaussian noise standard deviation
            quantum_noise_strength: Depolarizing noise strength p
            use_complex: Whether input data is complex-valued
        """
        super().__init__()

        self.n_features = n_features
        self.n_partitions = n_partitions
        self.n_qubits_per_partition = n_qubits_per_partition
        self.n_layers = n_layers
        self.n_classes = n_classes
        self.use_complex = use_complex

        # Noise parameters
        self.classical_noise_sigma = classical_noise_sigma
        self.quantum_noise_strength = quantum_noise_strength

        # Features per partition
        self.features_per_partition = n_features // n_partitions
        self.quantum_input_size = 2**n_qubits_per_partition

        # Classical noise layers (one per partition)
        self.noise_layers = nn.ModuleList([
            GaussianNoiseLayer(sigma=classical_noise_sigma)
            for _ in range(n_partitions)
        ])

        # Noisy partitioned quantum circuits
        self.quantum_circuits = PartitionedQuantumCircuit(
            n_partitions=n_partitions,
            n_qubits_per_partition=n_qubits_per_partition,
            n_layers=n_layers,
            use_noise=True,
            noise_strength=quantum_noise_strength,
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
        """Prepare input for quantum circuits with classical noise.

        Args:
            x: Input tensor of shape (batch_size, n_features)

        Returns:
            Prepared tensor with noise applied
        """
        batch_size = x.shape[0]

        # Partition the input
        x_partitioned = x.reshape(batch_size, self.n_partitions, -1)

        # Apply classical noise to each partition
        noisy_partitions = []
        for i in range(self.n_partitions):
            partition = x_partitioned[:, i, :]
            noisy_partition = self.noise_layers[i](partition)
            noisy_partitions.append(noisy_partition)

        x_partitioned = torch.stack(noisy_partitions, dim=1)

        # Pad each partition to quantum_input_size
        current_size = x_partitioned.shape[-1]
        if current_size < self.quantum_input_size:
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
        """Forward pass through R-QUPID.

        Args:
            x: Input tensor of shape (batch_size, n_features)

        Returns:
            Class logits of shape (batch_size, n_classes)
        """
        # Prepare input with classical noise
        x_quantum = self._prepare_quantum_input(x)

        # Process through noisy quantum circuits
        quantum_features = self.quantum_circuits(x_quantum)

        # Ensure float32 for classical layers
        quantum_features = quantum_features.float()

        # Classification
        logits = self.classical_head(quantum_features)

        return logits

    def predict(self, x: torch.Tensor) -> torch.Tensor:
        """Get predicted class labels."""
        logits = self.forward(x)
        return torch.argmax(logits, dim=-1)

    def predict_proba(self, x: torch.Tensor) -> torch.Tensor:
        """Get class probabilities."""
        logits = self.forward(x)
        return F.softmax(logits, dim=-1)

    def compute_dp_parameters(
        self,
        epsilon: float,
        delta: float,
    ) -> Tuple[float, float]:
        """Compute effective DP parameters after privacy amplification.

        Based on Lemma 5: R-QUPID satisfies (K*epsilon, K*(1-p)*sqrt(1-phi)*delta)-DP

        Args:
            epsilon: Base epsilon from classical noise
            delta: Base delta from classical noise

        Returns:
            Tuple of (effective_epsilon, effective_delta)
        """
        K = self.n_partitions
        p = self.quantum_noise_strength

        # Minimum dot product phi (worst case: orthogonal states)
        # For amplitude encoding, phi depends on input data
        # Conservative estimate: phi = 0 (orthogonal states)
        phi = 0.0

        effective_epsilon = K * epsilon
        effective_delta = K * (1 - p) * math.sqrt(1 - phi) * delta

        return effective_epsilon, effective_delta

    def is_certifiably_robust(
        self,
        x: torch.Tensor,
        epsilon: float,
        delta: float,
        n_samples: int = 100,
    ) -> Tuple[bool, torch.Tensor]:
        """Check if prediction is certifiably robust.

        Based on Theorem 1 from the paper.

        Args:
            x: Input tensor (single sample)
            epsilon: Base DP epsilon
            delta: Base DP delta
            n_samples: Number of Monte Carlo samples for expectation

        Returns:
            Tuple of (is_robust, predicted_class)
        """
        self.eval()
        K = self.n_partitions
        p = self.quantum_noise_strength
        phi = 0.0  # Conservative estimate

        # Monte Carlo estimation of expected probabilities
        probs_samples = []
        with torch.no_grad():
            for _ in range(n_samples):
                self.train()  # Enable noise
                probs = self.predict_proba(x.unsqueeze(0))
                probs_samples.append(probs)

        self.eval()
        probs_samples = torch.cat(probs_samples, dim=0)
        expected_probs = probs_samples.mean(dim=0).squeeze()

        # Find predicted class and its expected probability
        predicted_class = torch.argmax(expected_probs)
        E_yc = expected_probs[predicted_class].item()

        # Find maximum expected probability for other classes
        mask = torch.ones_like(expected_probs, dtype=torch.bool)
        mask[predicted_class] = False
        max_E_yi = expected_probs[mask].max().item()

        # Robustness condition from Theorem 1
        effective_eps, effective_delta = self.compute_dp_parameters(epsilon, delta)
        threshold = (
            math.exp(2 * effective_eps) * max_E_yi
            + (1 + math.exp(effective_eps)) * effective_delta
        )

        is_robust = E_yc > threshold

        return is_robust, predicted_class

    def get_certified_radius(
        self,
        x: torch.Tensor,
        epsilon: float,
        delta: float,
        n_samples: int = 100,
    ) -> float:
        """Compute certified robustness radius.

        Returns the maximum perturbation size for which the prediction
        is guaranteed to remain unchanged.

        Args:
            x: Input tensor (single sample)
            epsilon: Base DP epsilon
            delta: Base DP delta
            n_samples: Number of Monte Carlo samples

        Returns:
            Certified radius (0 if not robust)
        """
        is_robust, _ = self.is_certifiably_robust(x, epsilon, delta, n_samples)

        if not is_robust:
            return 0.0

        # Binary search for maximum certified radius
        low, high = 0.0, 1.0
        tolerance = 0.01

        while high - low > tolerance:
            mid = (low + high) / 2
            # Scale epsilon by perturbation size
            scaled_epsilon = epsilon / mid if mid > 0 else float('inf')

            is_robust_at_mid, _ = self.is_certifiably_robust(
                x, scaled_epsilon, delta, n_samples
            )

            if is_robust_at_mid:
                low = mid
            else:
                high = mid

        return low

    def set_noise_parameters(
        self,
        classical_sigma: Optional[float] = None,
        quantum_strength: Optional[float] = None,
    ):
        """Update noise parameters.

        Args:
            classical_sigma: New classical noise sigma
            quantum_strength: New quantum noise strength
        """
        if classical_sigma is not None:
            self.classical_noise_sigma = classical_sigma
            for layer in self.noise_layers:
                layer.sigma = classical_sigma

        if quantum_strength is not None:
            self.quantum_noise_strength = quantum_strength
            # Note: Quantum circuits need to be recreated for new noise strength
            self.quantum_circuits = PartitionedQuantumCircuit(
                n_partitions=self.n_partitions,
                n_qubits_per_partition=self.n_qubits_per_partition,
                n_layers=self.n_layers,
                use_noise=True,
                noise_strength=quantum_strength,
            )

    @property
    def total_qubits(self) -> int:
        """Total number of qubits used by the model."""
        return self.n_partitions * self.n_qubits_per_partition
