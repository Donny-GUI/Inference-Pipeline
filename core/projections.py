"""Output projection and probability utilities for transformer decoding."""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import numpy.typing as npt

from core.linalg import matmul, softmax
from core.snapshots import TensorSnapshot, make_tensor_snapshot

Array = npt.NDArray[np.float64]
ProjectionSnapshot = dict[str, TensorSnapshot]


@dataclass
class OutputProjection:
    """Project hidden states to vocabulary logits.

    Computes ``logits = hidden_states @ W_out`` and row-wise softmax probabilities.
    """

    model_dim: int
    vocab_size: int
    seed: int = 42
    w_out: Array = field(init=False)

    def __post_init__(self) -> None:
        if self.model_dim <= 0:
            raise ValueError("model_dim must be positive")
        if self.vocab_size <= 0:
            raise ValueError("vocab_size must be positive")

        rng = np.random.default_rng(self.seed)
        self.w_out = rng.normal(0.0, 0.02, size=(self.model_dim, self.vocab_size)).astype(np.float64)

    def set_weights(self, w_out: Array) -> None:
        """Set output projection weights explicitly."""

        expected_shape = (self.model_dim, self.vocab_size)
        if w_out.shape != expected_shape:
            raise ValueError(f"w_out must have shape {expected_shape}, got {w_out.shape}")
        self.w_out = np.asarray(w_out, dtype=np.float64)

    def compute_snapshot(self, hidden_states: Array) -> ProjectionSnapshot:
        """Project hidden states to logits and probabilities with metadata snapshots."""

        x = np.asarray(hidden_states, dtype=np.float64)
        if x.ndim != 2:
            raise ValueError("hidden_states must be a 2D matrix")
        if x.shape[1] != self.model_dim:
            raise ValueError(
                f"hidden_states second dimension must equal model_dim={self.model_dim}, got {x.shape[1]}"
            )

        logits = matmul(x, self.w_out)
        probabilities = softmax(logits, axis=-1)

        return {
            "logits": make_tensor_snapshot(
                logits,
                "Vocabulary logits computed as hidden_states @ W_out.",
                equation="logits = hidden_states * W_out",
            ),
            "probabilities": make_tensor_snapshot(
                probabilities,
                "Row-wise softmax probabilities derived from logits.",
                equation="probabilities = softmax(logits)",
            ),
        }
