"""Geometry utilities for token-vector analysis across transformer stages."""

from __future__ import annotations

import numpy as np
import numpy.typing as npt

Array = npt.NDArray[np.float64]


def pca_project_2d(vectors: Array) -> Array:
    """Project a 2D matrix of vectors to two principal components using NumPy SVD."""

    matrix = np.asarray(vectors, dtype=np.float64)
    if matrix.ndim != 2:
        raise ValueError("vectors must be a 2D matrix")
    if matrix.shape[0] == 0:
        return np.zeros((0, 2), dtype=np.float64)
    if matrix.shape[0] == 1:
        projected = np.zeros((1, 2), dtype=np.float64)
        projected[0, : min(2, matrix.shape[1])] = matrix[0, : min(2, matrix.shape[1])]
        return projected

    centered = matrix - np.mean(matrix, axis=0, keepdims=True)
    _, _, vt = np.linalg.svd(centered, full_matrices=False)
    basis = vt[:2].T
    return centered @ basis


def cosine_similarity_matrix(vectors: Array, eps: float = 1e-12) -> Array:
    """Compute pairwise cosine similarity matrix for token vectors.

    This is the canonical cosine implementation used across model snapshots and UI views.
    """

    matrix = np.asarray(vectors, dtype=np.float64)
    if matrix.ndim != 2:
        raise ValueError("vectors must be a 2D matrix")

    norms = np.linalg.norm(matrix, axis=1, keepdims=True)
    normalized = matrix / np.maximum(norms, eps)
    return normalized @ normalized.T


def euclidean_distance_matrix(vectors: Array) -> Array:
    """Compute pairwise Euclidean distance matrix for token vectors."""

    matrix = np.asarray(vectors, dtype=np.float64)
    if matrix.ndim != 2:
        raise ValueError("vectors must be a 2D matrix")

    diffs = matrix[:, np.newaxis, :] - matrix[np.newaxis, :, :]
    return np.sqrt(np.sum(diffs * diffs, axis=-1))
