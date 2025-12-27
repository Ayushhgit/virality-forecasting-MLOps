"""
Temporal Transformer for virality prediction.

Design Decisions:
- Uses self-attention to capture temporal dependencies
- Learns engagement trajectory patterns
- Supports variable-length sequences
- Includes positional encoding for time awareness
"""

import logging
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Optional, Tuple, Union

import numpy as np

try:
    import torch
    import torch.nn as nn
    import torch.nn.functional as F
    HAS_TORCH = True
except ImportError:
    HAS_TORCH = False

logger = logging.getLogger(__name__)


@dataclass
class TransformerConfig:
    """Configuration for Temporal Transformer."""
    input_dim: int = 32        # Input feature dimension
    d_model: int = 256         # Model dimension
    n_heads: int = 8           # Number of attention heads
    n_layers: int = 4          # Number of transformer layers
    d_ff: int = 1024           # Feedforward dimension
    dropout: float = 0.1
    max_seq_length: int = 168  # Max sequence length (hours)
    output_dim: int = 1        # Prediction dimension

    # Positional encoding
    positional_encoding: str = "learned"  # learned, sinusoidal

    # Prediction type
    predict_sequence: bool = False  # If True, predict at each timestep


class PositionalEncoding(nn.Module):
    """Sinusoidal positional encoding."""

    def __init__(self, d_model: int, max_len: int = 5000, dropout: float = 0.1):
        super().__init__()
        self.dropout = nn.Dropout(p=dropout)

        pe = torch.zeros(max_len, d_model)
        position = torch.arange(0, max_len, dtype=torch.float).unsqueeze(1)
        div_term = torch.exp(
            torch.arange(0, d_model, 2).float() * (-math.log(10000.0) / d_model)
        )

        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term)
        pe = pe.unsqueeze(0)

        self.register_buffer("pe", pe)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x + self.pe[:, :x.size(1)]
        return self.dropout(x)


class LearnedPositionalEncoding(nn.Module):
    """Learned positional encoding."""

    def __init__(self, d_model: int, max_len: int = 5000, dropout: float = 0.1):
        super().__init__()
        self.embedding = nn.Embedding(max_len, d_model)
        self.dropout = nn.Dropout(p=dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        seq_len = x.size(1)
        positions = torch.arange(seq_len, device=x.device)
        x = x + self.embedding(positions)
        return self.dropout(x)


class TransformerBlock(nn.Module):
    """Single Transformer block with self-attention."""

    def __init__(
        self,
        d_model: int,
        n_heads: int,
        d_ff: int,
        dropout: float = 0.1,
    ):
        super().__init__()

        self.attention = nn.MultiheadAttention(
            d_model,
            n_heads,
            dropout=dropout,
            batch_first=True,
        )
        self.norm1 = nn.LayerNorm(d_model)
        self.norm2 = nn.LayerNorm(d_model)

        self.ffn = nn.Sequential(
            nn.Linear(d_model, d_ff),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(d_ff, d_model),
            nn.Dropout(dropout),
        )

    def forward(
        self,
        x: torch.Tensor,
        mask: Optional[torch.Tensor] = None,
        key_padding_mask: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        # Self-attention with residual
        attn_out, _ = self.attention(
            x, x, x,
            attn_mask=mask,
            key_padding_mask=key_padding_mask,
        )
        x = self.norm1(x + attn_out)

        # Feedforward with residual
        ffn_out = self.ffn(x)
        x = self.norm2(x + ffn_out)

        return x


class TemporalTransformer(nn.Module):
    """
    Transformer model for temporal virality prediction.

    Takes a sequence of engagement features over time and
    predicts future engagement or virality score.
    """

    def __init__(self, config: TransformerConfig):
        super().__init__()
        self.config = config

        # Input projection
        self.input_proj = nn.Linear(config.input_dim, config.d_model)

        # Positional encoding
        if config.positional_encoding == "sinusoidal":
            self.pos_encoding = PositionalEncoding(
                config.d_model,
                config.max_seq_length,
                config.dropout,
            )
        else:
            self.pos_encoding = LearnedPositionalEncoding(
                config.d_model,
                config.max_seq_length,
                config.dropout,
            )

        # Transformer layers
        self.layers = nn.ModuleList([
            TransformerBlock(
                config.d_model,
                config.n_heads,
                config.d_ff,
                config.dropout,
            )
            for _ in range(config.n_layers)
        ])

        # Output projection
        if config.predict_sequence:
            self.output_proj = nn.Linear(config.d_model, config.output_dim)
        else:
            # Pool and project
            self.output_proj = nn.Sequential(
                nn.Linear(config.d_model, config.d_model // 2),
                nn.GELU(),
                nn.Dropout(config.dropout),
                nn.Linear(config.d_model // 2, config.output_dim),
            )

        # Uncertainty output (for MC dropout)
        self.uncertainty_proj = nn.Sequential(
            nn.Linear(config.d_model, config.d_model // 4),
            nn.GELU(),
            nn.Linear(config.d_model // 4, 1),
            nn.Softplus(),
        )

    def forward(
        self,
        x: torch.Tensor,
        mask: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Forward pass.

        Args:
            x: Input sequence (batch, seq_len, input_dim)
            mask: Optional attention mask (seq_len, seq_len)

        Returns:
            Tuple of (predictions, uncertainties)
        """
        batch_size, seq_len, _ = x.shape

        # Input projection
        x = self.input_proj(x)

        # Add positional encoding
        x = self.pos_encoding(x)

        # Transformer layers
        for layer in self.layers:
            x = layer(x, mask=mask)

        # Output
        if self.config.predict_sequence:
            pred = self.output_proj(x)  # (batch, seq_len, output_dim)
            uncertainty = self.uncertainty_proj(x.mean(dim=1))
        else:
            # Pool over sequence
            pooled = x.mean(dim=1)  # (batch, d_model)
            pred = self.output_proj(pooled)
            uncertainty = self.uncertainty_proj(pooled)

        return pred, uncertainty

    def generate_causal_mask(self, seq_len: int) -> torch.Tensor:
        """Generate causal attention mask (for autoregressive)."""
        mask = torch.triu(torch.ones(seq_len, seq_len), diagonal=1)
        mask = mask.masked_fill(mask == 1, float("-inf"))
        return mask

    def predict_with_uncertainty(
        self,
        x: torch.Tensor,
        num_samples: int = 30,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """
        Predict with MC dropout uncertainty estimation.

        Returns:
            (mean_pred, epistemic_uncertainty, aleatoric_uncertainty)
        """
        self.train()  # Enable dropout

        predictions = []
        aleatoric = []

        with torch.no_grad():
            for _ in range(num_samples):
                pred, unc = self.forward(x)
                predictions.append(pred)
                aleatoric.append(unc)

        predictions = torch.stack(predictions)
        aleatoric = torch.stack(aleatoric)

        mean_pred = predictions.mean(dim=0)
        epistemic_unc = predictions.std(dim=0)
        aleatoric_unc = aleatoric.mean(dim=0)

        self.eval()
        return mean_pred, epistemic_unc, aleatoric_unc


class TemporalDataPreprocessor:
    """
    Preprocesses engagement data into sequences for the transformer.
    """

    def __init__(
        self,
        seq_length: int = 168,
        feature_dim: int = 32,
        time_granularity_minutes: int = 60,
    ):
        self.seq_length = seq_length
        self.feature_dim = feature_dim
        self.time_granularity = time_granularity_minutes

    def create_sequences(
        self,
        engagement_history: list[dict],
        target_time: Optional[float] = None,
    ) -> Tuple[np.ndarray, Optional[float]]:
        """
        Create input sequence from engagement history.

        Args:
            engagement_history: List of engagement dicts with 'timestamp' and features
            target_time: Optional target value

        Returns:
            Tuple of (sequence array, target)
        """
        # Initialize sequence
        sequence = np.zeros((self.seq_length, self.feature_dim))

        if not engagement_history:
            return sequence, target_time

        # Sort by timestamp
        sorted_history = sorted(engagement_history, key=lambda x: x["timestamp"])

        # Get time range
        start_time = sorted_history[0]["timestamp"]

        # Fill sequence
        for entry in sorted_history:
            time_offset = (entry["timestamp"] - start_time).total_seconds() / 60
            time_idx = int(time_offset // self.time_granularity)

            if 0 <= time_idx < self.seq_length:
                features = self._extract_features(entry)
                sequence[time_idx] = features[:self.feature_dim]

        return sequence, target_time

    def _extract_features(self, entry: dict) -> np.ndarray:
        """Extract feature vector from engagement entry."""
        features = []

        # Engagement counts
        features.append(entry.get("engagement_count", 0))
        features.append(entry.get("like_count", 0))
        features.append(entry.get("share_count", 0))
        features.append(entry.get("comment_count", 0))

        # Velocity features
        features.append(entry.get("velocity", 0))
        features.append(entry.get("acceleration", 0))

        # Sentiment features
        features.append(entry.get("sentiment_mean", 0))
        features.append(entry.get("sentiment_std", 0))

        # Time features
        features.append(entry.get("hour_of_day", 0) / 24)
        features.append(entry.get("day_of_week", 0) / 7)

        # Pad to feature_dim
        while len(features) < self.feature_dim:
            features.append(0)

        return np.array(features[:self.feature_dim])

    def create_batch(
        self,
        samples: list[Tuple[list[dict], float]],
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Create batch of sequences.

        Args:
            samples: List of (engagement_history, target) tuples

        Returns:
            Tuple of (sequences tensor, targets tensor)
        """
        sequences = []
        targets = []

        for history, target in samples:
            seq, _ = self.create_sequences(history, target)
            sequences.append(seq)
            targets.append(target)

        return (
            torch.tensor(np.stack(sequences), dtype=torch.float32),
            torch.tensor(targets, dtype=torch.float32),
        )


def create_temporal_model(
    config: Optional[TransformerConfig] = None,
) -> TemporalTransformer:
    """Factory function to create temporal transformer."""
    if not HAS_TORCH:
        raise ImportError("PyTorch required. Install with: pip install torch")

    config = config or TransformerConfig()
    return TemporalTransformer(config)
