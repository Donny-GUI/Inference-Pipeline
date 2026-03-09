"""Unit tests for explicit linear algebra helper functions."""

from __future__ import annotations

import numpy as np

from core.linalg import cosine_similarity, dot, matmul, normalize_vector, softmax


def test_matmul_wrapper_matches_numpy() -> None:
    """`matmul` should match NumPy matrix multiplication exactly."""

    a = np.array([[1.0, 2.0], [3.0, 4.0]], dtype=np.float64)
    b = np.array([[2.0, 0.0], [1.0, 2.0]], dtype=np.float64)
    result = matmul(a, b)
    expected = a @ b
    assert np.allclose(result, expected)


def test_dot_wrapper_matches_numpy() -> None:
    """`dot` should return scalar dot product identical to NumPy."""

    a = np.array([1.0, 3.0, -2.0], dtype=np.float64)
    b = np.array([4.0, -1.0, 0.5], dtype=np.float64)
    assert np.isclose(dot(a, b), float(np.dot(a, b)))


def test_softmax_is_normalized_and_stable() -> None:
    """`softmax` should be row-normalized and numerically stable for large values."""

    x = np.array([[1000.0, 1001.0, 1002.0]], dtype=np.float64)
    probabilities = softmax(x, axis=-1)
    assert probabilities.shape == x.shape
    assert np.allclose(np.sum(probabilities, axis=-1), np.array([1.0], dtype=np.float64))
    assert np.all(probabilities > 0.0)


def test_normalize_vector_handles_zero_and_nonzero_inputs() -> None:
    """`normalize_vector` should produce unit norm for non-zero and finite output for zero."""

    v = np.array([3.0, 4.0], dtype=np.float64)
    normalized = normalize_vector(v)
    assert np.allclose(np.linalg.norm(normalized), 1.0)

    zero = np.array([0.0, 0.0], dtype=np.float64)
    normalized_zero = normalize_vector(zero)
    assert np.all(np.isfinite(normalized_zero))
    assert np.allclose(normalized_zero, np.zeros_like(zero))


def test_cosine_similarity_expected_values() -> None:
    """`cosine_similarity` should return known values for aligned/orthogonal vectors."""

    a = np.array([1.0, 0.0], dtype=np.float64)
    b = np.array([1.0, 0.0], dtype=np.float64)
    c = np.array([0.0, 1.0], dtype=np.float64)

    assert np.isclose(cosine_similarity(a, b), 1.0)
    assert np.isclose(cosine_similarity(a, c), 0.0)
