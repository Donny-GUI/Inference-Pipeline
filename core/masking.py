"""Masking utilities for transformer attention calculations."""

from __future__ import annotations

import numpy as np
import numpy.typing as npt


def create_causal_mask(sequence_length: int, mask_value: float = -1e9) -> npt.NDArray[np.float64]:
    """Create a causal mask matrix for autoregressive self-attention.

    The returned mask has zeros on and below the diagonal and ``mask_value``
    above the diagonal, so future-token positions are suppressed.

    Args:
        sequence_length: Number of tokens in the sequence.
        mask_value: Value added to disallowed positions before softmax.

    Returns:
        A mask matrix with shape ``(sequence_length, sequence_length)``.
    """

    if sequence_length <= 0:
        raise ValueError("sequence_length must be positive")

    upper_triangle = np.triu(np.ones((sequence_length, sequence_length), dtype=np.float64), k=1)
    return upper_triangle * mask_value


def apply_causal_mask(
    attention_scores: npt.NDArray[np.float64],
    mask_value: float = -1e9,
) -> npt.NDArray[np.float64]:
    """Apply a causal mask to an attention score matrix.

    Args:
        attention_scores: Attention score matrix with shape ``(seq_len, seq_len)``.
        mask_value: Value added to future-token positions.

    Returns:
        Masked attention scores with the same shape as ``attention_scores``.
    """

    if attention_scores.ndim != 2:
        raise ValueError("attention_scores must be a 2D matrix")

    seq_len, seq_len_k = attention_scores.shape
    if seq_len != seq_len_k:
        raise ValueError("attention_scores must be square for causal self-attention")

    mask = create_causal_mask(sequence_length=seq_len, mask_value=mask_value)
    return attention_scores + mask
