"""Cluster-stage view with shared-PCA projection and stage animation controls."""

from __future__ import annotations

import numpy as np
from matplotlib.backends.backend_qtagg import FigureCanvasQTAgg
from matplotlib.figure import Figure
from PySide6.QtCore import QTimer
from PySide6.QtWidgets import QHBoxLayout, QLabel, QPushButton, QVBoxLayout, QWidget

from viz.plot_helpers import draw_stage_cluster_points


class ClusterView(QWidget):
    """Render selected stage token clusters and animate stage evolution."""

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)

        self.figure = Figure(figsize=(6, 4), tight_layout=True)
        self.canvas = FigureCanvasQTAgg(self.figure)
        self.axes = self.figure.add_subplot(111)

        self.info_label = QLabel("Stage: -", self)
        self.prev_button = QPushButton("Prev Stage", self)
        self.next_button = QPushButton("Next Stage", self)
        self.play_button = QPushButton("Play", self)

        controls = QHBoxLayout()
        controls.addWidget(self.info_label)
        controls.addStretch(1)
        controls.addWidget(self.prev_button)
        controls.addWidget(self.next_button)
        controls.addWidget(self.play_button)

        layout = QVBoxLayout(self)
        layout.addLayout(controls)
        layout.addWidget(self.canvas)

        self._timer = QTimer(self)
        self._timer.setInterval(850)
        self._timer.timeout.connect(self._step_forward)

        self.prev_button.clicked.connect(self._step_backward)
        self.next_button.clicked.connect(self._step_forward)
        self.play_button.clicked.connect(self._toggle_animation)

        self._analysis: dict[str, object] = {}
        self._token_labels: list[str] = []
        self._stage_order: list[str] = []
        self._display_names: dict[str, str] = {}
        self._projected_by_stage: dict[str, np.ndarray] = {}
        self._stage_index: int = 0

    def set_analysis(self, analysis: dict[str, object]) -> None:
        """Set shared-PCA stage analysis payload and refresh current frame."""

        self._analysis = analysis if isinstance(analysis, dict) else {}
        self._token_labels = [str(token) for token in self._analysis.get("tokens", [])]
        self._stage_order = [str(stage) for stage in self._analysis.get("stage_order", [])]
        self._display_names = {
            str(key): str(value)
            for key, value in self._analysis.get("stage_display_names", {}).items()
            if isinstance(key, str)
        }
        self._projected_by_stage = {
            str(stage): np.asarray(points, dtype=np.float64)
            for stage, points in self._analysis.get("projected_by_stage", {}).items()
            if isinstance(stage, str)
        }

        active_stage = str(self._analysis.get("active_stage", ""))
        if active_stage in self._stage_order:
            self._stage_index = self._stage_order.index(active_stage)
        else:
            self._stage_index = 0

        self._render_current_stage()

    def _toggle_animation(self) -> None:
        """Toggle stage animation timer."""

        if self._timer.isActive():
            self._timer.stop()
            self.play_button.setText("Play")
            return

        if len(self._stage_order) > 1:
            self._timer.start()
            self.play_button.setText("Stop")

    def _step_forward(self) -> None:
        """Move to next stage frame."""

        if not self._stage_order:
            return
        self._stage_index = (self._stage_index + 1) % len(self._stage_order)
        self._render_current_stage()

    def _step_backward(self) -> None:
        """Move to previous stage frame."""

        if not self._stage_order:
            return
        self._stage_index = (self._stage_index - 1) % len(self._stage_order)
        self._render_current_stage()

    def _render_current_stage(self) -> None:
        """Render current stage points with stable token coloring."""

        self.axes.clear()
        if not self._stage_order:
            self.info_label.setText("Stage: -")
            self.axes.set_title("Stage Cluster")
            self.axes.text(0.5, 0.5, "No stage analysis", ha="center", va="center", transform=self.axes.transAxes)
            self.canvas.draw_idle()
            return

        stage = self._stage_order[self._stage_index]
        points = np.asarray(self._projected_by_stage.get(stage, np.zeros((0, 2), dtype=np.float64)), dtype=np.float64)
        color_values = np.linspace(0.0, 1.0, points.shape[0], dtype=np.float64) if points.ndim == 2 else np.zeros((0,), dtype=np.float64)

        stage_display = self._display_names.get(stage, stage)
        self.info_label.setText(f"Stage: {stage_display}")
        draw_stage_cluster_points(
            axes=self.axes,
            points_2d=points,
            token_labels=self._token_labels,
            color_values=color_values,
            title=f"Stage Cluster: {stage_display}",
        )
        self.canvas.draw_idle()
