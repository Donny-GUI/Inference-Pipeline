"""Token similarity/distance heatmap visualization widget."""

from __future__ import annotations

import numpy as np
from matplotlib.backends.backend_qtagg import FigureCanvasQTAgg
from matplotlib.figure import Figure
from PySide6.QtWidgets import QVBoxLayout, QWidget


class TokenSimilarityView(QWidget):
    """Render cosine similarity or Euclidean distance heatmap for selected stage."""

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.figure = Figure(figsize=(6, 4), tight_layout=True)
        self.canvas = FigureCanvasQTAgg(self.figure)
        self.axes = self.figure.add_subplot(111)

        layout = QVBoxLayout(self)
        layout.addWidget(self.canvas)

    def set_matrix(self, matrix: np.ndarray, labels: list[str], title: str) -> None:
        """Render given pairwise matrix with token labels."""

        self.axes.clear()

        values = np.asarray(matrix, dtype=np.float64)
        if values.ndim != 2:
            self.axes.set_title(title)
            self.axes.text(0.5, 0.5, "Invalid matrix", ha="center", va="center", transform=self.axes.transAxes)
            self.canvas.draw_idle()
            return

        image = self.axes.imshow(values, aspect="auto", cmap="viridis")
        self.axes.set_title(title)

        limit = min(len(labels), values.shape[0], values.shape[1])
        if limit > 0:
            ticks = np.arange(limit)
            self.axes.set_xticks(ticks)
            self.axes.set_yticks(ticks)
            self.axes.set_xticklabels(labels[:limit], rotation=45, ha="right", fontsize=8)
            self.axes.set_yticklabels(labels[:limit], fontsize=8)

        if values.shape[0] <= 16 and values.shape[1] <= 16:
            for row in range(values.shape[0]):
                for col in range(values.shape[1]):
                    self.axes.text(col, row, f"{values[row, col]:.2f}", ha="center", va="center", color="white", fontsize=7)

        self.figure.colorbar(image, ax=self.axes, fraction=0.046, pad=0.04)
        self.canvas.draw_idle()
