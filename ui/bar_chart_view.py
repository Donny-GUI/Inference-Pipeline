"""Matplotlib-based bar chart view for probability vectors."""

from __future__ import annotations

import numpy as np
import numpy.typing as npt
from matplotlib.backends.backend_qtagg import FigureCanvasQTAgg
from matplotlib.figure import Figure
from PySide6.QtWidgets import QVBoxLayout, QWidget

from viz.plot_helpers import draw_probability_bars


class BarChartView(QWidget):
    """Display 1D tensor values as a bar chart."""

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)

        self.figure = Figure(figsize=(5, 3), tight_layout=True)
        self.canvas = FigureCanvasQTAgg(self.figure)
        self.axes = self.figure.add_subplot(111)
        self._bars = []
        self._values = np.array([], dtype=np.float64)
        self._tooltip_labels: list[str] = []
        self._tooltip = self.axes.annotate(
            "",
            xy=(0, 0),
            xytext=(10, 10),
            textcoords="offset points",
            bbox={"boxstyle": "round", "fc": "w"},
            fontsize=8,
        )
        self._tooltip.set_visible(False)
        self._cid_motion = self.canvas.mpl_connect("motion_notify_event", self._on_hover)

        layout = QVBoxLayout(self)
        layout.addWidget(self.canvas)

    def set_vector(
        self,
        vector: npt.NDArray[np.float64],
        title: str = "Bar Chart",
        labels: list[str] | None = None,
        tooltip_labels: list[str] | None = None,
    ) -> None:
        """Render a vector as a bar chart."""

        self.axes.clear()
        bars, values = draw_probability_bars(
            axes=self.axes,
            vector=np.asarray(vector, dtype=np.float64),
            title=title,
            labels=labels,
        )
        self._bars = list(bars)
        self._values = values
        self._tooltip_labels = list(tooltip_labels) if tooltip_labels else []
        self._tooltip = self.axes.annotate(
            "",
            xy=(0, 0),
            xytext=(10, 10),
            textcoords="offset points",
            bbox={"boxstyle": "round", "fc": "w"},
            fontsize=8,
        )
        self._tooltip.set_visible(False)
        self.canvas.draw_idle()

    def _on_hover(self, event) -> None:
        """Show bar value tooltip on hover."""

        if event.inaxes != self.axes:
            if self._tooltip.get_visible():
                self._tooltip.set_visible(False)
                self.canvas.draw_idle()
            return

        for index, bar in enumerate(self._bars):
            contains, _ = bar.contains(event)
            if contains:
                x = bar.get_x() + bar.get_width() / 2.0
                y = bar.get_height()
                self._tooltip.xy = (x, y)
                if index < len(self._tooltip_labels):
                    self._tooltip.set_text(f"{self._tooltip_labels[index]}\nvalue={self._values[index]:.6f}")
                else:
                    self._tooltip.set_text(f"index={index}\nvalue={self._values[index]:.6f}")
                self._tooltip.set_visible(True)
                self.canvas.draw_idle()
                return

        if self._tooltip.get_visible():
            self._tooltip.set_visible(False)
            self.canvas.draw_idle()
