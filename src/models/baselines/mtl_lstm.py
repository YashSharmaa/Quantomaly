"""
Multi-Task Learning LSTM baseline for anomaly detection.

Author: Yash Sharma
Email: connect@yashsharma.ai
"""

from __future__ import annotations

from typing import Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F


class MTLLSTM(nn.Module):
    """Multi-Task Learning LSTM for anomaly classification.

    Uses LSTM to process sequential features with multi-task learning
    capabilities for improved feature learning.
    """

    def __init__(
        self,
        n_features: int,
        n_classes: int = 6,
        hidden_dim: int = 64,
        n_layers: int = 1,
        bidirectional: bool = False,
        dropout: float = 0.1,
        sequence_length: Optional[int] = None,
    ):
        """Initialize MTL-LSTM.

        Args:
            n_features: Number of input features
            n_classes: Number of output classes
            hidden_dim: LSTM hidden dimension
            n_layers: Number of LSTM layers
            bidirectional: Whether to use bidirectional LSTM
            dropout: Dropout probability
            sequence_length: If provided, reshape features to this sequence length
        """
        super().__init__()

        self.n_features = n_features
        self.n_classes = n_classes
        self.hidden_dim = hidden_dim
        self.n_layers = n_layers
        self.bidirectional = bidirectional
        self.sequence_length = sequence_length

        # Calculate input size per timestep
        if sequence_length is not None:
            self.input_size = n_features // sequence_length
        else:
            self.input_size = 1
            self.sequence_length = n_features

        # LSTM layer
        self.lstm = nn.LSTM(
            input_size=self.input_size,
            hidden_size=hidden_dim,
            num_layers=n_layers,
            batch_first=True,
            bidirectional=bidirectional,
            dropout=dropout if n_layers > 1 else 0,
        )

        # Output dimension after LSTM
        lstm_output_dim = hidden_dim * 2 if bidirectional else hidden_dim

        # Fully connected layers
        self.fc1 = nn.Linear(lstm_output_dim, hidden_dim)
        self.fc2 = nn.Linear(hidden_dim, n_classes)
        self.dropout = nn.Dropout(dropout)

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

        batch_size = x.shape[0]

        # Reshape to sequence: (batch, seq_len, input_size)
        if self.sequence_length is not None:
            # Pad if necessary
            total_features = x.shape[-1]
            expected_features = self.sequence_length * self.input_size
            if total_features < expected_features:
                padding = torch.zeros(
                    batch_size, expected_features - total_features,
                    device=x.device, dtype=x.dtype
                )
                x = torch.cat([x, padding], dim=-1)
            elif total_features > expected_features:
                x = x[:, :expected_features]

            x = x.reshape(batch_size, self.sequence_length, self.input_size)
        else:
            x = x.unsqueeze(-1)  # (batch, seq_len, 1)

        # LSTM forward
        lstm_out, (h_n, c_n) = self.lstm(x)

        # Use last hidden state
        if self.bidirectional:
            # Concatenate forward and backward hidden states
            h_forward = h_n[-2, :, :]
            h_backward = h_n[-1, :, :]
            hidden = torch.cat([h_forward, h_backward], dim=-1)
        else:
            hidden = h_n[-1, :, :]

        # Classification
        out = F.relu(self.fc1(hidden))
        out = self.dropout(out)
        out = self.fc2(out)

        return out

    def predict(self, x: torch.Tensor) -> torch.Tensor:
        """Get predicted class labels."""
        return torch.argmax(self.forward(x), dim=-1)

    def predict_proba(self, x: torch.Tensor) -> torch.Tensor:
        """Get class probabilities."""
        return F.softmax(self.forward(x), dim=-1)
