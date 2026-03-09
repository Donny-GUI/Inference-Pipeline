"""Token trajectory visualization in projected 2D vector space."""

from __future__ import annotations

import numpy as np
from matplotlib.backends.backend_qtagg import FigureCanvasQTAgg
from matplotlib.figure import Figure
from PySide6.QtWidgets import QVBoxLayout, QWidget


class TokenTrajectoryView(QWidget):
    """Render per-token trajectories across pipeline stages in 2D space."""

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.figure = Figure(figsize=(6, 4), tight_layout=True)
        self.canvas = FigureCanvasQTAgg(self.figure)
        self.axes = self.figure.add_subplot(111)

        layout = QVBoxLayout(self)
        layout.addWidget(self.canvas)

    def set_geometry(self, payload: dict[str, object]) -> None:
        """Render trajectory lines for all tokens from geometry payload."""

        self.axes.clear()

        stages = payload.get("stage_names", [])
        pca_by_stage = payload.get("pca_by_stage", {})
        tokens = payload.get("tokens", [])

        if not stages or not pca_by_stage or not tokens:
            self.axes.set_title("Token Trajectory")
            self.axes.text(0.5, 0.5, "No geometry data", ha="center", va="center", transform=self.axes.transAxes)
            self.canvas.draw_idle()
            return

        stacked = []
        for stage in stages:
            if stage in pca_by_stage:
                stacked.append(np.asarray(pca_by_stage[stage], dtype=np.float64))
        if not stacked:
            self.axes.set_title("Token Trajectory")
            self.axes.text(0.5, 0.5, "No projected stages", ha="center", va="center", transform=self.axes.transAxes)
            self.canvas.draw_idle()
            return

        matrix_3d = np.stack(stacked, axis=0)  # (num_stages, num_tokens, 2)
        num_tokens = matrix_3d.shape[1]

        for token_index in range(num_tokens):
            token_name = str(tokens[token_index]) if token_index < len(tokens) else f"token_{token_index}"
            path = matrix_3d[:, token_index, :]
            self.axes.plot(path[:, 0], path[:, 1], marker="o", linewidth=1.2, label=token_name)
            self.axes.annotate(token_name, (path[-1, 0], path[-1, 1]), fontsize=8)

        self.axes.set_title("Token Trajectories Across Stages")
        self.axes.set_xlabel("PC1")
        self.axes.set_ylabel("PC2")
        if num_tokens <= 12:
            self.axes.legend(loc="best", fontsize=7)

        self.canvas.draw_idle()
