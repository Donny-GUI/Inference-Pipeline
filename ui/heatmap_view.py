"""Matplotlib-based heatmap visualization widget."""

from __future__ import annotations

import numpy as np
import numpy.typing as npt
from matplotlib.backends.backend_qtagg import FigureCanvasQTAgg
from matplotlib.figure import Figure
from matplotlib.patches import Rectangle
from PySide6.QtWidgets import QVBoxLayout, QWidget

from viz.plot_helpers import draw_heatmap


class HeatmapView(QWidget):
    """Display tensor values as a heatmap."""

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)

        self.figure = Figure(figsize=(5, 4), tight_layout=True)
        self.canvas = FigureCanvasQTAgg(self.figure)
        self.axes = self.figure.add_subplot(111)
        self._tooltip = self.axes.annotate(
            "",
            xy=(0, 0),
            xytext=(10, 10),
            textcoords="offset points",
            bbox={"boxstyle": "round", "fc": "w"},
            fontsize=8,
        )
        self._tooltip.set_visible(False)
        self._last_matrix = np.zeros((1, 1), dtype=np.float64)
        self._cid_motion = self.canvas.mpl_connect("motion_notify_event", self._on_hover)

        layout = QVBoxLayout(self)
        layout.addWidget(self.canvas)

    def set_tensor(
        self,
        tensor: npt.NDArray[np.float64],
        title: str = "Heatmap",
        x_labels: list[str] | None = None,
        y_labels: list[str] | None = None,
        highlight_columns: list[int] | None = None,
        highlight_row: int | None = None,
    ) -> None:
        """Render a tensor as a heatmap."""

        self.axes.clear()
        image, matrix = draw_heatmap(
            axes=self.axes,
            tensor=np.asarray(tensor, dtype=np.float64),
            title=title,
            x_labels=x_labels,
            y_labels=y_labels,
            show_overlays=True,
        )
        self._last_matrix = matrix
        self._tooltip = self.axes.annotate(
            "",
            xy=(0, 0),
            xytext=(10, 10),
            textcoords="offset points",
            bbox={"boxstyle": "round", "fc": "w"},
            fontsize=8,
        )
        self._tooltip.set_visible(False)

        if highlight_row is not None and 0 <= highlight_row < matrix.shape[0]:
            self.axes.add_patch(
                Rectangle(
                    (-0.5, highlight_row - 0.5),
                    matrix.shape[1],
                    1.0,
                    fill=False,
                    edgecolor="cyan",
                    linewidth=1.6,
                )
            )

        if highlight_columns:
            for rank, column_index in enumerate(highlight_columns):
                if 0 <= column_index < matrix.shape[1]:
                    color = "gold" if rank == 0 else "orange"
                    self.axes.add_patch(
                        Rectangle(
                            (column_index - 0.5, -0.5),
                            1.0,
                            matrix.shape[0],
                            fill=False,
                            edgecolor=color,
                            linewidth=1.4,
                        )
                    )

            for label_index, tick in enumerate(self.axes.get_xticklabels()):
                if label_index in highlight_columns:
                    tick.set_color("darkorange")
                    tick.set_fontweight("bold")

        self.figure.colorbar(image, ax=self.axes, fraction=0.046, pad=0.04)
        self.canvas.draw_idle()

    def _on_hover(self, event) -> None:
        """Show matrix-value tooltip on hover."""

        if event.inaxes != self.axes or event.xdata is None or event.ydata is None:
            if self._tooltip.get_visible():
                self._tooltip.set_visible(False)
                self.canvas.draw_idle()
            return

        col = int(round(event.xdata))
        row = int(round(event.ydata))
        if row < 0 or col < 0 or row >= self._last_matrix.shape[0] or col >= self._last_matrix.shape[1]:
            if self._tooltip.get_visible():
                self._tooltip.set_visible(False)
                self.canvas.draw_idle()
            return

        value = self._last_matrix[row, col]
        self._tooltip.xy = (col, row)
        self._tooltip.set_text(f"r={row}, c={col}\nvalue={value:.6f}")
        self._tooltip.set_visible(True)
        self.canvas.draw_idle()
