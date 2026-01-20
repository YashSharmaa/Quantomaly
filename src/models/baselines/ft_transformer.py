"""
Feature Tokenizer + Transformer (FTTransformer) baseline.

Adapted from "Revisiting Deep Learning Models for Tabular Data" (Gorishniy et al.)
for smart grid anomaly detection.

Author: Yash Sharma
Email: connect@yashsharma.ai
"""

from __future__ import annotations

import math
from typing import Optional

import torch
import torch.nn as nn
import torch.nn.functional as F


class FeatureTokenizer(nn.Module):
    """Tokenize numerical features for transformer input.

    Each numerical feature is embedded into a d-dimensional token.
    """

    def __init__(
        self,
        n_features: int,
        d_token: int,
        bias: bool = True,
    ):
        """Initialize feature tokenizer.

        Args:
            n_features: Number of input features
            d_token: Token dimension
            bias: Whether to use bias in embedding
        """
        super().__init__()

        self.weight = nn.Parameter(torch.empty(n_features, d_token))
        self.bias = nn.Parameter(torch.empty(n_features, d_token)) if bias else None

        self._init_weights()

    def _init_weights(self):
        """Initialize weights using Xavier uniform."""
        nn.init.xavier_uniform_(self.weight)
        if self.bias is not None:
            nn.init.zeros_(self.bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Tokenize features.

        Args:
            x: Input tensor of shape (batch_size, n_features)

        Returns:
            Tokens of shape (batch_size, n_features, d_token)
        """
        # x: (batch, features) -> (batch, features, 1)
        x = x.unsqueeze(-1)
        # Multiply each feature by its embedding weight
        tokens = x * self.weight  # (batch, features, d_token)
        if self.bias is not None:
            tokens = tokens + self.bias
        return tokens


class MultiHeadAttention(nn.Module):
    """Multi-head self-attention mechanism."""

    def __init__(
        self,
        d_model: int,
        n_heads: int,
        dropout: float = 0.1,
    ):
        """Initialize multi-head attention.

        Args:
            d_model: Model dimension
            n_heads: Number of attention heads
            dropout: Dropout probability
        """
        super().__init__()

        assert d_model % n_heads == 0

        self.d_model = d_model
        self.n_heads = n_heads
        self.d_k = d_model // n_heads

        self.w_q = nn.Linear(d_model, d_model)
        self.w_k = nn.Linear(d_model, d_model)
        self.w_v = nn.Linear(d_model, d_model)
        self.w_o = nn.Linear(d_model, d_model)

        self.dropout = nn.Dropout(dropout)

    def forward(
        self,
        x: torch.Tensor,
        mask: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """Apply multi-head self-attention.

        Args:
            x: Input tensor of shape (batch_size, seq_len, d_model)
            mask: Optional attention mask

        Returns:
            Output tensor of shape (batch_size, seq_len, d_model)
        """
        batch_size, seq_len, _ = x.shape

        # Linear projections
        q = self.w_q(x).view(batch_size, seq_len, self.n_heads, self.d_k).transpose(1, 2)
        k = self.w_k(x).view(batch_size, seq_len, self.n_heads, self.d_k).transpose(1, 2)
        v = self.w_v(x).view(batch_size, seq_len, self.n_heads, self.d_k).transpose(1, 2)

        # Attention scores
        scores = torch.matmul(q, k.transpose(-2, -1)) / math.sqrt(self.d_k)

        if mask is not None:
            scores = scores.masked_fill(mask == 0, float('-inf'))

        attn = F.softmax(scores, dim=-1)
        attn = self.dropout(attn)

        # Apply attention to values
        context = torch.matmul(attn, v)
        context = context.transpose(1, 2).contiguous().view(batch_size, seq_len, self.d_model)

        return self.w_o(context)


class TransformerBlock(nn.Module):
    """Transformer encoder block with pre-normalization."""

    def __init__(
        self,
        d_model: int,
        n_heads: int,
        d_ffn: int,
        dropout: float = 0.1,
    ):
        """Initialize transformer block.

        Args:
            d_model: Model dimension
            n_heads: Number of attention heads
            d_ffn: Feed-forward network dimension
            dropout: Dropout probability
        """
        super().__init__()

        self.attention = MultiHeadAttention(d_model, n_heads, dropout)
        self.norm1 = nn.LayerNorm(d_model)
        self.norm2 = nn.LayerNorm(d_model)

        self.ffn = nn.Sequential(
            nn.Linear(d_model, d_ffn),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(d_ffn, d_model),
            nn.Dropout(dropout),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Forward pass with pre-normalization.

        Args:
            x: Input tensor of shape (batch_size, seq_len, d_model)

        Returns:
            Output tensor of shape (batch_size, seq_len, d_model)
        """
        # Self-attention with residual
        x = x + self.attention(self.norm1(x))

        # FFN with residual
        x = x + self.ffn(self.norm2(x))

        return x


class FTTransformer(nn.Module):
    """Feature Tokenizer + Transformer for tabular data.

    State-of-the-art transformer architecture for tabular/structured data.
    Treats each feature as a token and applies transformer attention.
    """

    def __init__(
        self,
        n_features: int,
        n_classes: int = 6,
        d_token: int = 64,
        n_blocks: int = 3,
        n_heads: int = 4,
        d_ffn: Optional[int] = None,
        dropout: float = 0.1,
        attention_dropout: float = 0.1,
    ):
        """Initialize FTTransformer.

        Args:
            n_features: Number of input features
            n_classes: Number of output classes
            d_token: Token/model dimension
            n_blocks: Number of transformer blocks
            n_heads: Number of attention heads
            d_ffn: FFN dimension (default: 4 * d_token)
            dropout: General dropout probability
            attention_dropout: Attention dropout probability
        """
        super().__init__()

        self.n_features = n_features
        self.n_classes = n_classes
        self.d_token = d_token

        if d_ffn is None:
            d_ffn = 4 * d_token

        # Feature tokenizer
        self.tokenizer = FeatureTokenizer(n_features, d_token)

        # CLS token for classification
        self.cls_token = nn.Parameter(torch.zeros(1, 1, d_token))

        # Transformer blocks
        self.blocks = nn.ModuleList([
            TransformerBlock(d_token, n_heads, d_ffn, attention_dropout)
            for _ in range(n_blocks)
        ])

        # Final layer norm
        self.norm = nn.LayerNorm(d_token)

        # Classifier head
        self.classifier = nn.Sequential(
            nn.Linear(d_token, d_token),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(d_token, n_classes),
        )

        self._init_weights()

    def _init_weights(self):
        """Initialize CLS token."""
        nn.init.normal_(self.cls_token, std=0.02)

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

        # Pad or truncate to expected features
        if x.shape[-1] < self.n_features:
            padding = torch.zeros(
                x.shape[0], self.n_features - x.shape[-1],
                device=x.device, dtype=x.dtype
            )
            x = torch.cat([x, padding], dim=-1)
        elif x.shape[-1] > self.n_features:
            x = x[:, :self.n_features]

        batch_size = x.shape[0]

        # Tokenize features
        tokens = self.tokenizer(x)  # (batch, n_features, d_token)

        # Add CLS token
        cls_tokens = self.cls_token.expand(batch_size, -1, -1)
        tokens = torch.cat([cls_tokens, tokens], dim=1)  # (batch, n_features+1, d_token)

        # Transformer blocks
        for block in self.blocks:
            tokens = block(tokens)

        # Final normalization
        tokens = self.norm(tokens)

        # Classification using CLS token
        cls_output = tokens[:, 0]
        return self.classifier(cls_output)

    def predict(self, x: torch.Tensor) -> torch.Tensor:
        """Get predicted class labels."""
        return torch.argmax(self.forward(x), dim=-1)

    def predict_proba(self, x: torch.Tensor) -> torch.Tensor:
        """Get class probabilities."""
        return F.softmax(self.forward(x), dim=-1)
