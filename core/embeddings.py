"""Embedding matrix construction and lookup utilities."""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import numpy.typing as npt


@dataclass
class EmbeddingLayer:
    """Embedding lookup table with deterministic random initialization."""

    vocab_size: int
    embedding_dim: int
    seed: int = 42
    matrix: npt.NDArray[np.float64] = field(init=False)

    def __post_init__(self) -> None:
        rng = np.random.default_rng(self.seed)
        self.matrix = rng.normal(
            loc=0.0,
            scale=0.02,
            size=(self.vocab_size, self.embedding_dim),
        ).astype(np.float64)

    def lookup(self, token_ids: list[int] | npt.NDArray[np.int64]) -> npt.NDArray[np.float64]:
        """Return embeddings for a sequence of token IDs.

        Args:
            token_ids: Sequence of integer token IDs.

        Returns:
            2D tensor of shape (sequence_length, embedding_dim).
        """

        id_array = np.asarray(token_ids, dtype=np.int64)
        if id_array.ndim != 1:
            raise ValueError("token_ids must be a 1D sequence of integers")
        if np.any(id_array < 0) or np.any(id_array >= self.vocab_size):
            raise ValueError("token_ids contain out-of-range values for this embedding matrix")
        return self.matrix[id_array]
