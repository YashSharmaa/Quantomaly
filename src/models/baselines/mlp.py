"""
Multi-Layer Perceptron baseline for anomaly detection.

Author: Yash Sharma
Email: connect@yashsharma.ai
"""

from __future__ import annotations

from typing import List, Optional

import torch
import torch.nn as nn
import torch.nn.functional as F


class MLP(nn.Module):
    """Multi-Layer Perceptron for anomaly classification.

    A simple feedforward neural network with configurable hidden layers.
    Follows the architecture from the ADBench benchmark.
    """

    def __init__(
        self,
        n_features: int,
        n_classes: int = 6,
        hidden_dims: Optional[List[int]] = None,
        dropout: float = 0.1,
        activation: str = "relu",
    ):
        """Initialize MLP.

        Args:
            n_features: Number of input features
            n_classes: Number of output classes
            hidden_dims: List of hidden layer dimensions
            dropout: Dropout probability
            activation: Activation function ('relu', 'tanh', 'gelu')
        """
        super().__init__()

        self.n_features = n_features
        self.n_classes = n_classes

        if hidden_dims is None:
            hidden_dims = [100]

        # Build layers
        layers = []
        in_dim = n_features

        for hidden_dim in hidden_dims:
            layers.append(nn.Linear(in_dim, hidden_dim))
            if activation == "relu":
                layers.append(nn.ReLU())
            elif activation == "tanh":
                layers.append(nn.Tanh())
            elif activation == "gelu":
                layers.append(nn.GELU())
            layers.append(nn.Dropout(dropout))
            in_dim = hidden_dim

        self.features = nn.Sequential(*layers)
        self.classifier = nn.Linear(in_dim, n_classes)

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

        features = self.features(x)
        return self.classifier(features)

    def predict(self, x: torch.Tensor) -> torch.Tensor:
        """Get predicted class labels."""
        return torch.argmax(self.forward(x), dim=-1)

    def predict_proba(self, x: torch.Tensor) -> torch.Tensor:
        """Get class probabilities."""
        return F.softmax(self.forward(x), dim=-1)
