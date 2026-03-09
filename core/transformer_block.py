"""Single-block transformer mechanics with transparent intermediate snapshots."""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import numpy.typing as npt

from core.attention import MultiHeadSelfAttention
from core.feedforward import FeedForwardNetwork
from core.layernorm import LayerNorm
from core.snapshots import TensorSnapshot, make_tensor_snapshot

Array = npt.NDArray[np.float64]
TransformerBlockSnapshot = dict[str, object]


@dataclass
class TransformerBlock:
    """Toy transformer block using single-head self-attention.

    Execution order:
    1. self attention
    2. residual addition
    3. first layer normalization
    4. feed-forward network
    5. second residual addition
    6. second layer normalization
    """

    model_dim: int
    ffn_hidden_dim: int | None = None
    num_heads: int = 1
    seed: int = 42
    attention: MultiHeadSelfAttention = field(init=False)
    layernorm1: LayerNorm = field(init=False)
    feedforward: FeedForwardNetwork = field(init=False)
    layernorm2: LayerNorm = field(init=False)

    def __post_init__(self) -> None:
        if self.model_dim <= 0:
            raise ValueError("model_dim must be positive")

        hidden_dim = self.ffn_hidden_dim or (self.model_dim * 2)
        if hidden_dim <= 0:
            raise ValueError("ffn_hidden_dim must be positive")
        if self.num_heads <= 0:
            raise ValueError("num_heads must be positive")

        self.ffn_hidden_dim = hidden_dim

        self.attention = MultiHeadSelfAttention(
            model_dim=self.model_dim,
            num_heads=self.num_heads,
            seed=self.seed,
        )
        self.layernorm1 = LayerNorm(model_dim=self.model_dim)
        self.feedforward = FeedForwardNetwork(
            model_dim=self.model_dim,
            hidden_dim=self.ffn_hidden_dim,
            seed=self.seed + 1,
        )
        self.layernorm2 = LayerNorm(model_dim=self.model_dim)

    def compute_snapshot(self, hidden_states: Array, use_causal_mask: bool = True) -> tuple[Array, TransformerBlockSnapshot]:
        """Run full block forward pass and return final state plus intermediates.

        Args:
            hidden_states: Input hidden states of shape ``(sequence_length, model_dim)``.
            use_causal_mask: Whether to apply causal masking inside self-attention.

        Returns:
            A tuple containing:
            - final hidden states after second LayerNorm
            - structured snapshot dictionary of intermediate tensors
        """

        x = np.asarray(hidden_states, dtype=np.float64)
        if x.ndim != 2:
            raise ValueError("hidden_states must be a 2D matrix")
        if x.shape[1] != self.model_dim:
            raise ValueError(
                f"hidden_states second dimension must equal model_dim={self.model_dim}, got {x.shape[1]}"
            )

        attention_snapshot = self.attention.compute_snapshot(x, use_causal_mask=use_causal_mask)
        attention_output = np.asarray(attention_snapshot["weighted_value_result"]["tensor"], dtype=np.float64)

        first_residual = x + attention_output
        first_norm_snapshot = self.layernorm1.compute_snapshot(first_residual)
        first_norm_output = np.asarray(first_norm_snapshot["output"]["tensor"], dtype=np.float64)

        ffn_snapshot = self.feedforward.compute_snapshot(first_norm_output)
        ffn_output = np.asarray(ffn_snapshot["output"]["tensor"], dtype=np.float64)

        second_residual = first_norm_output + ffn_output
        second_norm_snapshot = self.layernorm2.compute_snapshot(second_residual)
        final_hidden_state = np.asarray(second_norm_snapshot["output"]["tensor"], dtype=np.float64)

        snapshot: TransformerBlockSnapshot = {
            "input_hidden_states": self._tensor_entry(
                x,
                "Input hidden states provided to the transformer block.",
                equation="H_0 = embeddings + positional_encoding",
            ),
            "attention": attention_snapshot,
            "first_residual": self._tensor_entry(
                first_residual,
                "Residual output after adding attention output to block input.",
                equation="R1 = X + attention_output",
            ),
            "first_layernorm": first_norm_snapshot,
            "feed_forward": ffn_snapshot,
            "second_residual": self._tensor_entry(
                second_residual,
                "Residual output after adding FFN output to first LayerNorm output.",
                equation="R2 = LN1 + FFN(LN1)",
            ),
            "second_layernorm": second_norm_snapshot,
            "final_hidden_state": self._tensor_entry(
                final_hidden_state,
                "Final block output after second LayerNorm.",
                equation="H_out = LayerNorm(R2)",
            ),
        }

        return final_hidden_state, snapshot

    @staticmethod
    def _tensor_entry(tensor: Array, description: str, equation: str = "") -> TensorSnapshot:
        """Build a tensor metadata entry with shared snapshot schema."""

        return make_tensor_snapshot(tensor=tensor, description=description, equation=equation)
