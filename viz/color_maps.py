"""Color map configuration for visualization widgets."""

from __future__ import annotations

import numpy as np
import numpy.typing as npt

Array = npt.NDArray[np.float64]


def heatmap_cmap() -> str:
    """Return default heatmap color map name."""

    return "viridis"


def probability_cmap() -> str:
    """Return default probability/bar color map name."""

    return "plasma"


def normalize_for_colormap(values: Array) -> Array:
    """Normalize values into [0, 1] for color mapping."""

    array = np.asarray(values, dtype=np.float64)
    if array.size == 0:
        return array

    min_value = float(np.min(array))
    max_value = float(np.max(array))
    if np.isclose(max_value, min_value):
        return np.zeros_like(array, dtype=np.float64)
    return (array - min_value) / (max_value - min_value)
