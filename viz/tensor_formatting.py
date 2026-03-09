"""Tensor formatting helpers for display metadata and overlay text."""

from __future__ import annotations

from typing import Any

import numpy as np
import numpy.typing as npt

Array = npt.NDArray[np.float64]


def summarize_tensor(tensor: Array) -> dict[str, Any]:
    """Return display-friendly tensor summary statistics."""

    array = np.asarray(tensor, dtype=np.float64)
    if array.size == 0:
        return {
            "shape": array.shape,
            "size": 0,
            "min": 0.0,
            "max": 0.0,
            "mean": 0.0,
            "std": 0.0,
        }

    return {
        "shape": array.shape,
        "size": int(array.size),
        "min": float(np.min(array)),
        "max": float(np.max(array)),
        "mean": float(np.mean(array)),
        "std": float(np.std(array)),
    }


def format_tensor_metadata(entry: dict[str, object]) -> str:
    """Build a compact metadata text block for inspector display."""

    tensor = np.asarray(entry.get("tensor"), dtype=np.float64)
    shape = entry.get("shape", tensor.shape)
    dtype = entry.get("dtype", str(tensor.dtype))
    description = entry.get("description", "")

    stats = summarize_tensor(tensor)
    return (
        f"Shape: {shape} | DType: {dtype} | Size: {stats['size']}\n"
        f"Min: {stats['min']:.6f} | Max: {stats['max']:.6f} | "
        f"Mean: {stats['mean']:.6f} | Std: {stats['std']:.6f}\n"
        f"Description: {description}"
    )


def to_matrix(tensor: Array) -> Array:
    """Convert any tensor to a 2D matrix for plotting/table overlays."""

    array = np.asarray(tensor, dtype=np.float64)
    if array.ndim == 0:
        return array.reshape(1, 1)
    if array.ndim == 1:
        return array[np.newaxis, :]
    if array.ndim == 2:
        return array
    return array.reshape(array.shape[0], -1)


def build_value_overlay_strings(matrix: Array, precision: int = 3) -> list[list[str]]:
    """Create string grid for matrix value overlays on heatmaps."""

    mat = to_matrix(matrix)
    return [[f"{value:.{precision}f}" for value in row] for row in mat]
