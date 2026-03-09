"""Explicit linear algebra helpers for inspectable transformer math."""

from __future__ import annotations

import numpy as np
import numpy.typing as npt

Array = npt.NDArray[np.float64]


def matmul(a: Array, b: Array) -> Array:
    """Return matrix multiplication ``a @ b`` as a dedicated wrapper.

    Args:
        a: Left matrix operand.
        b: Right matrix operand.

    Returns:
        Matrix product with NumPy broadcasting rules.
    """

    return np.matmul(a, b)


def dot(a: Array, b: Array) -> float:
    """Return the dot product between two vectors as a Python float.

    Args:
        a: First vector.
        b: Second vector.

    Returns:
        Scalar dot product.
    """

    return float(np.dot(a, b))


def softmax(x: Array, axis: int = -1) -> Array:
    """Compute numerically stable softmax values along an axis.

    Args:
        x: Input array.
        axis: Axis over which probabilities are normalized.

    Returns:
        Softmax probabilities with the same shape as ``x``.
    """

    shifted = x - np.max(x, axis=axis, keepdims=True)
    exp_values = np.exp(shifted)
    sums = np.sum(exp_values, axis=axis, keepdims=True)
    return exp_values / sums


def normalize_vector(v: Array, eps: float = 1e-12) -> Array:
    """L2-normalize a vector.

    Args:
        v: Input vector.
        eps: Small value that prevents divide-by-zero.

    Returns:
        Normalized vector with unit L2 norm (approximately).
    """

    norm = np.linalg.norm(v)
    return v / max(norm, eps)


def cosine_similarity(a: Array, b: Array, eps: float = 1e-12) -> float:
    """Compute cosine similarity between two vectors.

    Args:
        a: First vector.
        b: Second vector.
        eps: Small value that prevents divide-by-zero.

    Returns:
        Cosine similarity in the range [-1, 1] for non-zero vectors.
    """

    a_norm = normalize_vector(a, eps=eps)
    b_norm = normalize_vector(b, eps=eps)
    return dot(a_norm, b_norm)
