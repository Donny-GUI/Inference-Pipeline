"""Movement magnitude visualization across adjacent stages."""

from __future__ import annotations

import numpy as np
from PySide6.QtWidgets import QVBoxLayout, QWidget

from ui.bar_chart_view import BarChartView
from ui.heatmap_view import HeatmapView


class MovementView(QWidget):
    """Render token movement magnitudes as totals and transition heatmap."""

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)

        layout = QVBoxLayout(self)
        self.total_bar_view = BarChartView(self)
        self.transition_heatmap_view = HeatmapView(self)

        layout.addWidget(self.total_bar_view)
        layout.addWidget(self.transition_heatmap_view)

    def set_movement(
        self,
        movement_payload: dict[str, object],
        token_labels: list[str],
    ) -> None:
        """Render movement totals and transition-by-token matrix."""

        totals = np.asarray(movement_payload.get("token_totals", []), dtype=np.float64)
        if totals.ndim == 1 and totals.size > 0:
            labels = token_labels[: totals.size] if token_labels else [str(i) for i in range(totals.size)]
            self.total_bar_view.set_vector(
                totals,
                title="Token Movement Totals Across Stages",
                labels=labels,
            )

        matrix = np.asarray(movement_payload.get("movement_matrix", []), dtype=np.float64)
        transition_labels = [str(label) for label in movement_payload.get("transition_labels", [])]
        if matrix.ndim == 2 and matrix.size > 0:
            x_labels = token_labels[: matrix.shape[1]] if token_labels else [str(i) for i in range(matrix.shape[1])]
            y_labels = transition_labels[: matrix.shape[0]] if transition_labels else [str(i) for i in range(matrix.shape[0])]
            self.transition_heatmap_view.set_tensor(
                matrix,
                title="Movement Magnitude by Transition",
                x_labels=x_labels,
                y_labels=y_labels,
            )
