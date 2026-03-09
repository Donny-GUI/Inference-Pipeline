"""Single-head self-attention with transparent, inspectable intermediate tensors."""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import numpy.typing as npt

from core.linalg import matmul, softmax
from core.masking import apply_causal_mask
from core.snapshots import TensorSnapshot, make_tensor_snapshot

Array = npt.NDArray[np.float64]
AttentionSnapshot = dict[str, TensorSnapshot]


@dataclass
class MultiHeadSelfAttention:
    """Multi-head self-attention with per-head and aggregated snapshots."""

    model_dim: int
    num_heads: int = 1
    seed: int = 42
    heads: list["SingleHeadSelfAttention"] = field(init=False)

    def __post_init__(self) -> None:
        if self.model_dim <= 0:
            raise ValueError("model_dim must be positive")
        if self.num_heads <= 0:
            raise ValueError("num_heads must be positive")
        if self.model_dim % self.num_heads != 0:
            raise ValueError("model_dim must be divisible by num_heads")

        projection_dim = self.model_dim // self.num_heads
        self.heads = [
            SingleHeadSelfAttention(
                model_dim=self.model_dim,
                projection_dim=projection_dim,
                seed=self.seed + head_index,
            )
            for head_index in range(self.num_heads)
        ]

    def compute_snapshot(self, hidden_states: Array, use_causal_mask: bool = True) -> dict[str, object]:
        """Compute per-head attention snapshots and aggregated outputs."""

        x = np.asarray(hidden_states, dtype=np.float64)
        if x.ndim != 2:
            raise ValueError("hidden_states must be a 2D matrix")
        if x.shape[1] != self.model_dim:
            raise ValueError(
                f"hidden_states second dimension must equal model_dim={self.model_dim}, got {x.shape[1]}"
            )

        head_snapshots: dict[str, AttentionSnapshot] = {}
        head_outputs: list[Array] = []
        for head_index, head in enumerate(self.heads):
            head_snapshot = head.compute_snapshot(x, use_causal_mask=use_causal_mask)
            head_snapshots[f"head_{head_index}"] = head_snapshot
            head_outputs.append(np.asarray(head_snapshot["weighted_value_result"]["tensor"], dtype=np.float64))

        concatenated_output = np.concatenate(head_outputs, axis=-1)
        head_similarity = self._head_output_similarity(head_outputs)

        return {
            "heads": head_snapshots,
            "concatenated_output": make_tensor_snapshot(
                concatenated_output,
                "Concatenated per-head attention outputs.",
                equation="concat(head_1, ..., head_h)",
            ),
            "weighted_value_result": make_tensor_snapshot(
                concatenated_output,
                "Concatenated per-head attention output used as block input.",
                equation="Attention output = concat_i(softmax(Q_iK_i^T/sqrt(d_k))V_i)",
            ),
            "output": make_tensor_snapshot(
                concatenated_output,
                "Concatenated per-head attention output used as block input.",
                equation="Attention output = concat_i(softmax(Q_iK_i^T/sqrt(d_k))V_i)",
            ),
            "head_output_cosine_similarity": make_tensor_snapshot(
                head_similarity,
                "Cosine similarity matrix comparing flattened head outputs.",
                equation="sim(i,j)=cos(flatten(head_i), flatten(head_j))",
            ),
        }

    def set_projection_weights(self, w_q: Array, w_k: Array, w_v: Array) -> None:
        """Set projection weights when using a single head for compatibility."""

        if self.num_heads != 1:
            raise ValueError("set_projection_weights is only supported for num_heads=1")
        self.heads[0].set_projection_weights(w_q=w_q, w_k=w_k, w_v=w_v)

    @staticmethod
    def _head_output_similarity(head_outputs: list[Array]) -> Array:
        """Compute cosine similarity matrix across flattened head outputs."""

        num_heads = len(head_outputs)
        similarity = np.zeros((num_heads, num_heads), dtype=np.float64)
        flattened = [head_output.reshape(-1) for head_output in head_outputs]

        for i in range(num_heads):
            for j in range(num_heads):
                denom = np.linalg.norm(flattened[i]) * np.linalg.norm(flattened[j])
                similarity[i, j] = 0.0 if denom == 0.0 else float(np.dot(flattened[i], flattened[j]) / denom)
        return similarity

@dataclass
class SingleHeadSelfAttention:
    """Single-head self-attention implemented with explicit NumPy operations.

    This module computes:
    1. ``Q = XWq``
    2. ``K = XWk``
    3. ``V = XWv``
    4. ``scores = QK^T``
    5. scaling, masking, and softmax normalization
    6. ``output = attention_weights V``
    """

    model_dim: int
    projection_dim: int | None = None
    seed: int = 42
    w_q: Array = field(init=False)
    w_k: Array = field(init=False)
    w_v: Array = field(init=False)

    def __post_init__(self) -> None:
        if self.model_dim <= 0:
            raise ValueError("model_dim must be positive")

        effective_projection_dim = self.projection_dim or self.model_dim
        if effective_projection_dim <= 0:
            raise ValueError("projection_dim must be positive")

        self.projection_dim = effective_projection_dim

        rng = np.random.default_rng(self.seed)
        self.w_q = rng.normal(0.0, 0.02, size=(self.model_dim, self.projection_dim)).astype(np.float64)
        self.w_k = rng.normal(0.0, 0.02, size=(self.model_dim, self.projection_dim)).astype(np.float64)
        self.w_v = rng.normal(0.0, 0.02, size=(self.model_dim, self.projection_dim)).astype(np.float64)

    def set_projection_weights(self, w_q: Array, w_k: Array, w_v: Array) -> None:
        """Set projection weights explicitly for deterministic tests and inspection."""

        expected_shape = (self.model_dim, self.projection_dim)
        for name, matrix in (("w_q", w_q), ("w_k", w_k), ("w_v", w_v)):
            if matrix.shape != expected_shape:
                raise ValueError(f"{name} must have shape {expected_shape}, received {matrix.shape}")

        self.w_q = np.asarray(w_q, dtype=np.float64)
        self.w_k = np.asarray(w_k, dtype=np.float64)
        self.w_v = np.asarray(w_v, dtype=np.float64)

    def compute_snapshot(
        self,
        hidden_states: Array,
        use_causal_mask: bool = True,
    ) -> AttentionSnapshot:
        """Run self-attention and return full intermediate tensor snapshot metadata.

        Args:
            hidden_states: Input matrix ``X`` with shape ``(sequence_length, model_dim)``.
            use_causal_mask: Whether to apply a causal autoregressive mask.

        Returns:
            Dictionary snapshot with Q, K, V, score matrices, weights, and output.
        """

        x = np.asarray(hidden_states, dtype=np.float64)
        if x.ndim != 2:
            raise ValueError("hidden_states must be a 2D matrix")
        if x.shape[1] != self.model_dim:
            raise ValueError(
                f"hidden_states second dimension must equal model_dim={self.model_dim}, got {x.shape[1]}"
            )

        q = matmul(x, self.w_q)
        k = matmul(x, self.w_k)
        v = matmul(x, self.w_v)

        raw_scores = matmul(q, k.T)
        scale = np.sqrt(float(self.projection_dim))
        scaled_scores = raw_scores / scale

        if use_causal_mask:
            masked_scores = apply_causal_mask(scaled_scores)
        else:
            masked_scores = scaled_scores.copy()

        attention_weights = softmax(masked_scores, axis=-1)
        weighted_values = matmul(attention_weights, v)

        snapshot: AttentionSnapshot = {
            "Q": make_tensor_snapshot(
                tensor=q,
                description="Query projection matrix computed as Q = XWq.",
                equation="Q = XW_q",
            ),
            "K": make_tensor_snapshot(
                tensor=k,
                description="Key projection matrix computed as K = XWk.",
                equation="K = XW_k",
            ),
            "V": make_tensor_snapshot(
                tensor=v,
                description="Value projection matrix computed as V = XWv.",
                equation="V = XW_v",
            ),
            "raw_attention_scores": make_tensor_snapshot(
                tensor=raw_scores,
                description="Unscaled attention score matrix QK^T.",
                equation="scores = QK^T",
            ),
            "scaled_scores": make_tensor_snapshot(
                tensor=scaled_scores,
                description="Attention scores scaled by sqrt(d_k).",
                equation="scaled = QK^T / sqrt(d_k)",
            ),
            "masked_scores": make_tensor_snapshot(
                tensor=masked_scores,
                description="Scaled scores after optional causal masking.",
                equation="masked = scaled + causal_mask",
            ),
            "softmax_weights": make_tensor_snapshot(
                tensor=attention_weights,
                description="Row-wise softmax-normalized attention weights.",
                equation="weights = softmax(masked)",
            ),
            "weighted_value_result": make_tensor_snapshot(
                tensor=weighted_values,
                description="Attention output computed as weights @ V.",
                equation="output = weights * V",
            ),
            "output": make_tensor_snapshot(
                tensor=weighted_values,
                description="Attention output computed as weights @ V.",
                equation="output = weights * V",
            ),
        }
        return snapshot
