"""Layer normalization with transparent intermediate statistics."""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import numpy.typing as npt

from core.snapshots import TensorSnapshot, make_tensor_snapshot

Array = npt.NDArray[np.float64]
LayerNormSnapshot = dict[str, TensorSnapshot]


@dataclass
class LayerNorm:
    """Apply per-token layer normalization to hidden states.

    For each token vector ``x``:
    1. compute mean and variance across feature dimension
    2. normalize: ``x_hat = (x - mean) / sqrt(variance + eps)``
    3. scale and shift: ``y = gamma * x_hat + beta``
    """

    model_dim: int
    eps: float = 1e-5
    gamma: Array = field(init=False)
    beta: Array = field(init=False)

    def __post_init__(self) -> None:
        if self.model_dim <= 0:
            raise ValueError("model_dim must be positive")
        if self.eps <= 0.0:
            raise ValueError("eps must be positive")

        self.gamma = np.ones((self.model_dim,), dtype=np.float64)
        self.beta = np.zeros((self.model_dim,), dtype=np.float64)

    def set_parameters(self, gamma: Array, beta: Array) -> None:
        """Set learnable scale and shift parameters explicitly."""

        expected_shape = (self.model_dim,)
        if gamma.shape != expected_shape:
            raise ValueError(f"gamma must have shape {expected_shape}, got {gamma.shape}")
        if beta.shape != expected_shape:
            raise ValueError(f"beta must have shape {expected_shape}, got {beta.shape}")

        self.gamma = np.asarray(gamma, dtype=np.float64)
        self.beta = np.asarray(beta, dtype=np.float64)

    def compute_snapshot(self, hidden_states: Array) -> LayerNormSnapshot:
        """Normalize hidden states and return a full intermediate snapshot.

        Args:
            hidden_states: Input tensor of shape ``(sequence_length, model_dim)``.

        Returns:
            Dictionary containing mean, variance, normalized tensor, and output.
        """

        x = np.asarray(hidden_states, dtype=np.float64)
        if x.ndim != 2:
            raise ValueError("hidden_states must be a 2D matrix")
        if x.shape[1] != self.model_dim:
            raise ValueError(
                f"hidden_states second dimension must equal model_dim={self.model_dim}, got {x.shape[1]}"
            )

        mean = np.mean(x, axis=-1, keepdims=True)
        variance = np.var(x, axis=-1, keepdims=True)
        normalized = (x - mean) / np.sqrt(variance + self.eps)
        output = normalized * self.gamma + self.beta

        return {
            "mean": make_tensor_snapshot(mean, "Per-token feature mean.", equation="mean = avg(x)"),
            "variance": make_tensor_snapshot(variance, "Per-token feature variance.", equation="var = Var(x)"),
            "normalized": make_tensor_snapshot(
                normalized,
                "Centered and variance-normalized hidden states.",
                equation="x_hat = (x - mean) / sqrt(var + eps)",
            ),
            "output": make_tensor_snapshot(
                output,
                "LayerNorm output after applying gamma and beta.",
                equation="y = gamma * x_hat + beta",
            ),
        }
