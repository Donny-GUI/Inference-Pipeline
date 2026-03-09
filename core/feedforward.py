"""Position-wise feed-forward network for toy transformer blocks."""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import numpy.typing as npt

from core.linalg import matmul
from core.snapshots import TensorSnapshot, make_tensor_snapshot

Array = npt.NDArray[np.float64]
FeedForwardSnapshot = dict[str, TensorSnapshot]


@dataclass
class FeedForwardNetwork:
    """Two-layer feed-forward network with ReLU activation.

    Computes:
    ``FFN(x) = W2(ReLU(W1x + b1)) + b2``

    In batched matrix form for hidden states ``X`` of shape ``(seq_len, model_dim)``:
    ``H = ReLU(X @ W1 + b1)``
    ``Y = H @ W2 + b2``
    """

    model_dim: int
    hidden_dim: int
    seed: int = 42
    w1: Array = field(init=False)
    b1: Array = field(init=False)
    w2: Array = field(init=False)
    b2: Array = field(init=False)

    def __post_init__(self) -> None:
        if self.model_dim <= 0:
            raise ValueError("model_dim must be positive")
        if self.hidden_dim <= 0:
            raise ValueError("hidden_dim must be positive")

        rng = np.random.default_rng(self.seed)
        self.w1 = rng.normal(0.0, 0.02, size=(self.model_dim, self.hidden_dim)).astype(np.float64)
        self.b1 = np.zeros((self.hidden_dim,), dtype=np.float64)
        self.w2 = rng.normal(0.0, 0.02, size=(self.hidden_dim, self.model_dim)).astype(np.float64)
        self.b2 = np.zeros((self.model_dim,), dtype=np.float64)

    def set_parameters(self, w1: Array, b1: Array, w2: Array, b2: Array) -> None:
        """Set FFN parameters explicitly for deterministic tests and debugging."""

        if w1.shape != (self.model_dim, self.hidden_dim):
            raise ValueError(
                f"w1 must have shape {(self.model_dim, self.hidden_dim)}, got {w1.shape}"
            )
        if b1.shape != (self.hidden_dim,):
            raise ValueError(f"b1 must have shape {(self.hidden_dim,)}, got {b1.shape}")
        if w2.shape != (self.hidden_dim, self.model_dim):
            raise ValueError(
                f"w2 must have shape {(self.hidden_dim, self.model_dim)}, got {w2.shape}"
            )
        if b2.shape != (self.model_dim,):
            raise ValueError(f"b2 must have shape {(self.model_dim,)}, got {b2.shape}")

        self.w1 = np.asarray(w1, dtype=np.float64)
        self.b1 = np.asarray(b1, dtype=np.float64)
        self.w2 = np.asarray(w2, dtype=np.float64)
        self.b2 = np.asarray(b2, dtype=np.float64)

    def compute_snapshot(self, hidden_states: Array) -> FeedForwardSnapshot:
        """Run FFN and return intermediate tensors and output metadata."""

        x = np.asarray(hidden_states, dtype=np.float64)
        if x.ndim != 2:
            raise ValueError("hidden_states must be a 2D matrix")
        if x.shape[1] != self.model_dim:
            raise ValueError(
                f"hidden_states second dimension must equal model_dim={self.model_dim}, got {x.shape[1]}"
            )

        first_linear = matmul(x, self.w1) + self.b1
        relu_activated = np.maximum(first_linear, 0.0)
        second_linear = matmul(relu_activated, self.w2) + self.b2

        return {
            "first_linear": make_tensor_snapshot(
                first_linear,
                "First affine projection: X @ W1 + b1.",
                equation="h1 = XW1 + b1",
            ),
            "relu": make_tensor_snapshot(
                relu_activated,
                "ReLU activation applied to first projection.",
                equation="h2 = ReLU(h1)",
            ),
            "output": make_tensor_snapshot(
                second_linear,
                "Second affine projection: ReLU(...) @ W2 + b2.",
                equation="FFN(x) = W2(ReLU(W1x + b1)) + b2",
            ),
        }
