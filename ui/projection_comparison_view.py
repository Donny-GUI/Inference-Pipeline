"""Projection-space comparison view for hidden/Q/K/V geometry."""

from __future__ import annotations

import numpy as np
from matplotlib.backends.backend_qtagg import FigureCanvasQTAgg
from matplotlib.figure import Figure
from PySide6.QtWidgets import QVBoxLayout, QWidget


class ProjectionComparisonView(QWidget):
    """Compare hidden, Q, K, and V projected spaces in a 2x2 panel."""

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.figure = Figure(figsize=(7, 5), tight_layout=True)
        self.canvas = FigureCanvasQTAgg(self.figure)
        self.axes = [
            self.figure.add_subplot(2, 2, 1),
            self.figure.add_subplot(2, 2, 2),
            self.figure.add_subplot(2, 2, 3),
            self.figure.add_subplot(2, 2, 4),
        ]

        layout = QVBoxLayout(self)
        layout.addWidget(self.canvas)

    def set_spaces(self, spaces_2d: dict[str, np.ndarray], labels: list[str]) -> None:
        """Render four projected spaces in a grid."""

        ordered = ["hidden", "Q", "K", "V"]
        for axis, name in zip(self.axes, ordered, strict=False):
            axis.clear()
            data = np.asarray(spaces_2d.get(name, np.zeros((0, 2), dtype=np.float64)), dtype=np.float64)
            axis.set_title(name)
            if data.ndim == 2 and data.shape[1] == 2 and data.shape[0] > 0:
                axis.scatter(data[:, 0], data[:, 1], c="tab:blue")
                for index, point in enumerate(data):
                    if index < len(labels):
                        axis.annotate(labels[index], (point[0], point[1]), fontsize=8)

        self.canvas.draw_idle()
