"""Tests for transparent single-head self-attention calculations."""

from __future__ import annotations

import numpy as np

from core.attention import SingleHeadSelfAttention


def test_attention_snapshot_shapes_and_entries() -> None:
    """Ensure all required tensors exist and have expected shapes."""

    hidden_states = np.array(
        [
            [1.0, 2.0, 0.0, 0.0],
            [0.0, 1.0, 1.0, 0.0],
            [1.0, 0.0, 0.0, 1.0],
        ],
        dtype=np.float64,
    )

    attention = SingleHeadSelfAttention(model_dim=4, projection_dim=4, seed=1)
    identity = np.eye(4, dtype=np.float64)
    attention.set_projection_weights(identity, identity, identity)

    snapshot = attention.compute_snapshot(hidden_states, use_causal_mask=True)

    required_keys = {
        "Q",
        "K",
        "V",
        "raw_attention_scores",
        "scaled_scores",
        "masked_scores",
        "softmax_weights",
        "weighted_value_result",
    }
    assert required_keys.issubset(set(snapshot.keys()))

    for key in required_keys:
        assert "tensor" in snapshot[key]
        assert "shape" in snapshot[key]
        assert "dtype" in snapshot[key]
        assert "description" in snapshot[key]
        assert "equation" in snapshot[key]

    assert snapshot["Q"]["shape"] == (3, 4)
    assert snapshot["K"]["shape"] == (3, 4)
    assert snapshot["V"]["shape"] == (3, 4)
    assert snapshot["raw_attention_scores"]["shape"] == (3, 3)
    assert snapshot["softmax_weights"]["shape"] == (3, 3)
    assert snapshot["weighted_value_result"]["shape"] == (3, 4)


def test_attention_formula_and_causal_mask_behavior() -> None:
    """Verify QK^T scaling, masking, and weighted aggregation behavior."""

    hidden_states = np.array(
        [
            [1.0, 0.0, 0.0, 0.0],
            [0.0, 1.0, 0.0, 0.0],
            [0.0, 0.0, 1.0, 0.0],
        ],
        dtype=np.float64,
    )

    attention = SingleHeadSelfAttention(model_dim=4, projection_dim=4, seed=3)
    identity = np.eye(4, dtype=np.float64)
    attention.set_projection_weights(identity, identity, identity)

    snapshot = attention.compute_snapshot(hidden_states, use_causal_mask=True)

    q = snapshot["Q"]["tensor"]
    k = snapshot["K"]["tensor"]
    v = snapshot["V"]["tensor"]
    raw_scores = snapshot["raw_attention_scores"]["tensor"]
    scaled_scores = snapshot["scaled_scores"]["tensor"]
    masked_scores = snapshot["masked_scores"]["tensor"]
    weights = snapshot["softmax_weights"]["tensor"]
    output = snapshot["weighted_value_result"]["tensor"]

    expected_raw = hidden_states @ hidden_states.T
    expected_scaled = expected_raw / np.sqrt(4.0)

    assert np.allclose(q, hidden_states)
    assert np.allclose(k, hidden_states)
    assert np.allclose(v, hidden_states)
    assert np.allclose(raw_scores, expected_raw)
    assert np.allclose(scaled_scores, expected_scaled)

    # Future positions should be strongly suppressed by causal mask.
    assert masked_scores[0, 1] < -1e8
    assert masked_scores[0, 2] < -1e8
    assert masked_scores[1, 2] < -1e8

    # Softmax weights should be row-normalized.
    assert np.allclose(np.sum(weights, axis=-1), np.ones(weights.shape[0]))

    # For first token, only self-attention is allowed in causal mode.
    assert np.allclose(weights[0], np.array([1.0, 0.0, 0.0], dtype=np.float64), atol=1e-8)

    expected_output = weights @ hidden_states
    assert np.allclose(output, expected_output)
