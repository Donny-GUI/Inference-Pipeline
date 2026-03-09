"""Tests for LayerNorm, FFN, and TransformerBlock mechanics."""

from __future__ import annotations

import numpy as np

from core.feedforward import FeedForwardNetwork
from core.layernorm import LayerNorm
from core.transformer_block import TransformerBlock


def test_layernorm_computes_mean_variance_and_normalized_output() -> None:
    """LayerNorm should expose mean/variance and produce normalized outputs."""

    x = np.array(
        [
            [1.0, 2.0, 3.0, 4.0],
            [2.0, 2.0, 2.0, 2.0],
        ],
        dtype=np.float64,
    )

    layernorm = LayerNorm(model_dim=4, eps=1e-5)
    snapshot = layernorm.compute_snapshot(x)

    mean = snapshot["mean"]["tensor"]
    variance = snapshot["variance"]["tensor"]
    normalized = snapshot["normalized"]["tensor"]
    output = snapshot["output"]["tensor"]

    assert mean.shape == (2, 1)
    assert variance.shape == (2, 1)
    assert normalized.shape == (2, 4)
    assert output.shape == (2, 4)

    expected_mean = np.mean(x, axis=-1, keepdims=True)
    expected_variance = np.var(x, axis=-1, keepdims=True)
    expected_normalized = (x - expected_mean) / np.sqrt(expected_variance + 1e-5)

    assert np.allclose(mean, expected_mean)
    assert np.allclose(variance, expected_variance)
    assert np.allclose(normalized, expected_normalized)
    assert np.allclose(output, expected_normalized)


def test_feedforward_two_linear_layers_with_relu() -> None:
    """Feed-forward snapshot should match explicit two-layer ReLU computation."""

    x = np.array(
        [
            [1.0, -1.0, 2.0, 0.5],
            [0.0, 1.5, -0.5, 2.0],
        ],
        dtype=np.float64,
    )

    ffn = FeedForwardNetwork(model_dim=4, hidden_dim=5, seed=7)

    w1 = np.array(
        [
            [1.0, 0.0, -1.0, 0.5, 0.0],
            [0.0, 1.0, 0.5, -0.5, 0.0],
            [0.5, -0.5, 1.0, 0.0, 1.0],
            [1.0, 0.0, 0.0, 1.0, -1.0],
        ],
        dtype=np.float64,
    )
    b1 = np.array([0.1, -0.2, 0.0, 0.3, 0.5], dtype=np.float64)
    w2 = np.array(
        [
            [0.5, 0.0, 0.0, 0.2],
            [0.0, 0.4, 0.1, -0.3],
            [0.3, -0.2, 0.6, 0.0],
            [0.0, 0.1, 0.0, 0.5],
            [-0.4, 0.0, 0.2, 0.1],
        ],
        dtype=np.float64,
    )
    b2 = np.array([0.0, 0.2, -0.1, 0.3], dtype=np.float64)

    ffn.set_parameters(w1=w1, b1=b1, w2=w2, b2=b2)
    snapshot = ffn.compute_snapshot(x)

    first_linear = snapshot["first_linear"]["tensor"]
    relu = snapshot["relu"]["tensor"]
    output = snapshot["output"]["tensor"]

    expected_first = x @ w1 + b1
    expected_relu = np.maximum(expected_first, 0.0)
    expected_output = expected_relu @ w2 + b2

    assert first_linear.shape == (2, 5)
    assert relu.shape == (2, 5)
    assert output.shape == (2, 4)

    assert np.allclose(first_linear, expected_first)
    assert np.allclose(relu, expected_relu)
    assert np.allclose(output, expected_output)


def test_transformer_block_returns_final_hidden_and_snapshots() -> None:
    """Transformer block should expose all major intermediate states with correct shapes."""

    x = np.array(
        [
            [1.0, 0.0, 0.0, 0.0],
            [0.0, 1.0, 0.0, 0.0],
            [0.5, 0.5, 0.5, 0.5],
        ],
        dtype=np.float64,
    )

    block = TransformerBlock(model_dim=4, ffn_hidden_dim=8, seed=10)

    identity = np.eye(4, dtype=np.float64)
    block.attention.set_projection_weights(identity, identity, identity)

    zero_w1 = np.zeros((4, 8), dtype=np.float64)
    zero_b1 = np.zeros((8,), dtype=np.float64)
    zero_w2 = np.zeros((8, 4), dtype=np.float64)
    zero_b2 = np.zeros((4,), dtype=np.float64)
    block.feedforward.set_parameters(zero_w1, zero_b1, zero_w2, zero_b2)

    final_hidden, snapshot = block.compute_snapshot(x, use_causal_mask=True)

    required_keys = {
        "input_hidden_states",
        "attention",
        "first_residual",
        "first_layernorm",
        "feed_forward",
        "second_residual",
        "second_layernorm",
        "final_hidden_state",
    }
    assert required_keys == set(snapshot.keys())

    attention_out = snapshot["attention"]["weighted_value_result"]["tensor"]
    first_residual = snapshot["first_residual"]["tensor"]
    first_norm = snapshot["first_layernorm"]["output"]["tensor"]
    ffn_out = snapshot["feed_forward"]["output"]["tensor"]
    second_residual = snapshot["second_residual"]["tensor"]
    second_norm = snapshot["second_layernorm"]["output"]["tensor"]

    assert final_hidden.shape == (3, 4)
    assert attention_out.shape == (3, 4)
    assert first_residual.shape == (3, 4)
    assert first_norm.shape == (3, 4)
    assert ffn_out.shape == (3, 4)
    assert second_residual.shape == (3, 4)
    assert second_norm.shape == (3, 4)

    assert np.allclose(first_residual, x + attention_out)
    assert np.allclose(ffn_out, np.zeros_like(ffn_out))
    assert np.allclose(second_residual, first_norm)
    assert np.allclose(final_hidden, second_norm)
