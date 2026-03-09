"""Tensor table widget for inspecting NumPy arrays."""

from __future__ import annotations

import numpy as np
import numpy.typing as npt
from PySide6.QtWidgets import QTableWidget, QTableWidgetItem, QWidget


class TensorTable(QTableWidget):
    """Render 1D/2D tensors in a read-only table."""

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.setEditTriggers(QTableWidget.EditTrigger.NoEditTriggers)

    def set_tensor(self, tensor: npt.NDArray[np.float64]) -> None:
        """Display tensor values with fixed precision."""

        array = np.asarray(tensor, dtype=np.float64)

        if array.ndim == 1:
            matrix = array[np.newaxis, :]
        elif array.ndim == 2:
            matrix = array
        else:
            flattened = array.reshape(array.shape[0], -1)
            matrix = flattened

        rows, cols = matrix.shape
        self.setRowCount(rows)
        self.setColumnCount(cols)

        for row in range(rows):
            for col in range(cols):
                value = matrix[row, col]
                item = QTableWidgetItem(f"{value:.6f}")
                self.setItem(row, col, item)
