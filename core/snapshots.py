"""Shared snapshot schema and helpers for tensor metadata entries.

This module defines canonical tensor snapshot fields and intentionally does not
introduce output-key aliases.
"""

from __future__ import annotations

from typing import TypedDict

import numpy as np
import numpy.typing as npt

Array = npt.NDArray[np.float64]


class TensorSnapshot(TypedDict):
    """Standard metadata schema for inspectable tensor snapshots."""

    tensor: Array
    shape: tuple[int, ...]
    dtype: str
    description: str
    equation: str


def make_tensor_snapshot(
    tensor: Array,
    description: str,
    equation: str = "",
) -> TensorSnapshot:
    """Create a standardized tensor snapshot entry.

    Args:
        tensor: Tensor to include in the snapshot.
        description: Human-readable description of tensor semantics.
        equation: Optional formula associated with the tensor.

    Returns:
        TensorSnapshot with consistent metadata fields.
    """

    array = np.asarray(tensor, dtype=np.float64)
    return {
        "tensor": array,
        "shape": array.shape,
        "dtype": str(array.dtype),
        "description": description,
        "equation": equation,
    }
