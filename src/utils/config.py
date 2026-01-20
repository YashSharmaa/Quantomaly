"""
Configuration utilities for QUPID.

Author: Yash Sharma
Email: connect@yashsharma.ai
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import List, Optional


@dataclass
class QUPIDConfig:
    """Configuration for QUPID model and training.

    Default values match the paper's experimental setup.
    """

    # Model architecture
    n_features: int = 48
    n_partitions: int = 4
    n_qubits_per_partition: int = 5
    n_layers: int = 3
    n_classes: int = 6
    hidden_dim: int = 64
    dropout: float = 0.1
    use_complex: bool = True

    # R-QUPID specific
    classical_noise_sigma: float = 0.1
    quantum_noise_strength: float = 0.01

    # Training
    batch_size: int = 128
    n_epochs: int = 200
    learning_rate: float = 1e-2
    weight_decay: float = 0.0
    optimizer: str = "adam"
    scheduler: Optional[str] = None
    early_stopping: int = 20

    # Data
    test_split: float = 0.3
    val_split: float = 0.0
    random_state: Optional[int] = 42

    # Adversarial evaluation
    attack_epsilons: List[float] = field(default_factory=lambda: [0.05, 0.1])
    pgd_steps: int = 10

    def __post_init__(self):
        """Validate configuration."""
        assert self.n_partitions > 0, "n_partitions must be positive"
        assert self.n_qubits_per_partition > 0, "n_qubits_per_partition must be positive"
        assert self.n_layers > 0, "n_layers must be positive"
        assert 0 <= self.dropout < 1, "dropout must be in [0, 1)"
        assert self.batch_size > 0, "batch_size must be positive"
        assert self.learning_rate > 0, "learning_rate must be positive"
        assert 0 <= self.test_split < 1, "test_split must be in [0, 1)"

    @property
    def total_qubits(self) -> int:
        """Total number of qubits used."""
        return self.n_partitions * self.n_qubits_per_partition

    @property
    def quantum_input_size(self) -> int:
        """Input size per quantum circuit."""
        return 2 ** self.n_qubits_per_partition

    def to_dict(self) -> dict:
        """Convert to dictionary."""
        return {
            "n_features": self.n_features,
            "n_partitions": self.n_partitions,
            "n_qubits_per_partition": self.n_qubits_per_partition,
            "n_layers": self.n_layers,
            "n_classes": self.n_classes,
            "hidden_dim": self.hidden_dim,
            "dropout": self.dropout,
            "use_complex": self.use_complex,
            "classical_noise_sigma": self.classical_noise_sigma,
            "quantum_noise_strength": self.quantum_noise_strength,
            "batch_size": self.batch_size,
            "n_epochs": self.n_epochs,
            "learning_rate": self.learning_rate,
            "weight_decay": self.weight_decay,
            "optimizer": self.optimizer,
            "scheduler": self.scheduler,
            "early_stopping": self.early_stopping,
            "test_split": self.test_split,
            "val_split": self.val_split,
            "random_state": self.random_state,
            "total_qubits": self.total_qubits,
        }

    @classmethod
    def from_dict(cls, config_dict: dict) -> QUPIDConfig:
        """Create from dictionary."""
        # Filter out computed properties
        valid_keys = {
            "n_features", "n_partitions", "n_qubits_per_partition", "n_layers",
            "n_classes", "hidden_dim", "dropout", "use_complex",
            "classical_noise_sigma", "quantum_noise_strength",
            "batch_size", "n_epochs", "learning_rate", "weight_decay",
            "optimizer", "scheduler", "early_stopping",
            "test_split", "val_split", "random_state", "attack_epsilons", "pgd_steps"
        }
        filtered = {k: v for k, v in config_dict.items() if k in valid_keys}
        return cls(**filtered)


# Default configurations for different scenarios
QUPID_DEFAULT = QUPIDConfig()

QUPID_LITE = QUPIDConfig(
    n_qubits_per_partition=4,
    n_layers=2,
    hidden_dim=32,
    n_epochs=100,
)

RQUPID_DEFAULT = QUPIDConfig(
    classical_noise_sigma=0.1,
    quantum_noise_strength=0.01,
)
