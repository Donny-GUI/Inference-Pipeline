"""Sinusoidal positional encoding used by transformer models."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import numpy.typing as npt


def sinusoidal_positional_encoding(max_positions: int, embedding_dim: int) -> npt.NDArray[np.float64]:
    """Generate a sinusoidal positional encoding matrix.

    Args:
        max_positions: Number of position vectors to generate.
        embedding_dim: Size of each position vector.

    Returns:
        Matrix with shape (max_positions, embedding_dim).
    """

    if max_positions <= 0:
        raise ValueError("max_positions must be positive")
    if embedding_dim <= 0:
        raise ValueError("embedding_dim must be positive")

    positions = np.arange(max_positions, dtype=np.float64)[:, np.newaxis]
    dimension_indices = np.arange(embedding_dim, dtype=np.float64)[np.newaxis, :]

    angle_rates = 1.0 / np.power(10000.0, (2.0 * (dimension_indices // 2.0)) / embedding_dim)
    angle_rads = positions * angle_rates

    encoding = np.zeros((max_positions, embedding_dim), dtype=np.float64)
    encoding[:, 0::2] = np.sin(angle_rads[:, 0::2])
    encoding[:, 1::2] = np.cos(angle_rads[:, 1::2])
    return encoding


@dataclass(frozen=True)
class SinusoidalPositionalEncoding:
    """Convenience wrapper for reusable sinusoidal position vectors."""

    max_positions: int
    embedding_dim: int

    def generate(self, sequence_length: int) -> npt.NDArray[np.float64]:
        """Generate position vectors for the provided sequence length."""

        if sequence_length < 0:
            raise ValueError("sequence_length must be non-negative")
        if sequence_length > self.max_positions:
            raise ValueError("sequence_length exceeds configured max_positions")

        full_matrix = sinusoidal_positional_encoding(self.max_positions, self.embedding_dim)
        return full_matrix[:sequence_length]
