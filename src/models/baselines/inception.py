"""
InceptionNet baseline for anomaly detection.

Adapted for tabular/time-series data from smart grid measurements.

Author: Yash Sharma
Email: connect@yashsharma.ai
"""

from __future__ import annotations

from typing import List, Optional

import torch
import torch.nn as nn
import torch.nn.functional as F


class InceptionModule(nn.Module):
    """Inception module with multiple parallel convolution paths.

    Uses 1x1 convolutions for dimensionality reduction before
    larger convolutions to reduce computational cost.
    """

    def __init__(
        self,
        in_channels: int,
        out_1x1: int,
        reduce_3x3: int,
        out_3x3: int,
        reduce_5x5: int,
        out_5x5: int,
        out_pool: int,
    ):
        """Initialize Inception module.

        Args:
            in_channels: Input channels
            out_1x1: Output channels for 1x1 conv path
            reduce_3x3: Channels after 1x1 reduction for 3x3 path
            out_3x3: Output channels for 3x3 conv path
            reduce_5x5: Channels after 1x1 reduction for 5x5 path
            out_5x5: Output channels for 5x5 conv path
            out_pool: Output channels for pooling path
        """
        super().__init__()

        # 1x1 convolution path
        self.branch1 = nn.Sequential(
            nn.Conv1d(in_channels, out_1x1, kernel_size=1),
            nn.BatchNorm1d(out_1x1),
            nn.ReLU(),
        )

        # 1x1 -> 3x3 convolution path
        self.branch2 = nn.Sequential(
            nn.Conv1d(in_channels, reduce_3x3, kernel_size=1),
            nn.BatchNorm1d(reduce_3x3),
            nn.ReLU(),
            nn.Conv1d(reduce_3x3, out_3x3, kernel_size=3, padding=1),
            nn.BatchNorm1d(out_3x3),
            nn.ReLU(),
        )

        # 1x1 -> 5x5 convolution path
        self.branch3 = nn.Sequential(
            nn.Conv1d(in_channels, reduce_5x5, kernel_size=1),
            nn.BatchNorm1d(reduce_5x5),
            nn.ReLU(),
            nn.Conv1d(reduce_5x5, out_5x5, kernel_size=5, padding=2),
            nn.BatchNorm1d(out_5x5),
            nn.ReLU(),
        )

        # Pooling -> 1x1 convolution path
        self.branch4 = nn.Sequential(
            nn.MaxPool1d(kernel_size=3, stride=1, padding=1),
            nn.Conv1d(in_channels, out_pool, kernel_size=1),
            nn.BatchNorm1d(out_pool),
            nn.ReLU(),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Forward pass concatenating all branch outputs.

        Args:
            x: Input tensor of shape (batch_size, channels, length)

        Returns:
            Concatenated outputs
        """
        b1 = self.branch1(x)
        b2 = self.branch2(x)
        b3 = self.branch3(x)
        b4 = self.branch4(x)
        return torch.cat([b1, b2, b3, b4], dim=1)


class InceptionNet(nn.Module):
    """Inception Network adapted for smart grid anomaly detection.

    Treats each feature as a channel and applies 1D convolutions
    to capture local patterns in the measurement sequences.
    """

    def __init__(
        self,
        n_features: int,
        n_classes: int = 6,
        base_channels: int = 32,
        n_inception_modules: int = 2,
        dropout: float = 0.3,
    ):
        """Initialize InceptionNet.

        Args:
            n_features: Number of input features
            n_classes: Number of output classes
            base_channels: Base channel dimension
            n_inception_modules: Number of inception modules
            dropout: Dropout probability
        """
        super().__init__()

        self.n_features = n_features
        self.n_classes = n_classes

        # Initial convolution to transform features to channels
        self.initial_conv = nn.Sequential(
            nn.Conv1d(1, base_channels, kernel_size=3, padding=1),
            nn.BatchNorm1d(base_channels),
            nn.ReLU(),
        )

        # Inception modules
        modules = []
        in_channels = base_channels

        for i in range(n_inception_modules):
            out_1x1 = base_channels
            reduce_3x3 = base_channels // 2
            out_3x3 = base_channels
            reduce_5x5 = base_channels // 4
            out_5x5 = base_channels // 2
            out_pool = base_channels // 2

            module = InceptionModule(
                in_channels,
                out_1x1,
                reduce_3x3,
                out_3x3,
                reduce_5x5,
                out_5x5,
                out_pool,
            )
            modules.append(module)

            # Update in_channels for next module
            in_channels = out_1x1 + out_3x3 + out_5x5 + out_pool

        self.inception_modules = nn.ModuleList(modules)

        # Global average pooling and classifier
        self.gap = nn.AdaptiveAvgPool1d(1)
        self.dropout = nn.Dropout(dropout)
        self.classifier = nn.Linear(in_channels, n_classes)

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

        # Reshape: (batch, features) -> (batch, 1, features)
        x = x.unsqueeze(1)

        # Initial convolution
        x = self.initial_conv(x)

        # Inception modules
        for module in self.inception_modules:
            x = module(x)

        # Global average pooling
        x = self.gap(x).squeeze(-1)

        # Classification
        x = self.dropout(x)
        return self.classifier(x)

    def predict(self, x: torch.Tensor) -> torch.Tensor:
        """Get predicted class labels."""
        return torch.argmax(self.forward(x), dim=-1)

    def predict_proba(self, x: torch.Tensor) -> torch.Tensor:
        """Get class probabilities."""
        return F.softmax(self.forward(x), dim=-1)
