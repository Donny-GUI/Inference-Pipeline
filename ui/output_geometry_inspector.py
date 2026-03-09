"""Output geometry inspector for final state and top candidate token vectors."""

from __future__ import annotations

import numpy as np
from PySide6.QtWidgets import QLabel, QTableWidget, QTableWidgetItem, QVBoxLayout, QWidget


class OutputGeometryInspector(QWidget):
    """Display final token state and top output candidates with scores."""

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)

        layout = QVBoxLayout(self)
        self.summary = QLabel("Output Geometry Inspector", self)
        self.summary.setWordWrap(True)
        layout.addWidget(self.summary)

        self.table = QTableWidget(self)
        self.table.setColumnCount(4)
        self.table.setHorizontalHeaderLabels(["Token", "Token ID", "Logit", "Probability"])
        layout.addWidget(self.table)

    def set_output_geometry(self, payload: dict[str, object]) -> None:
        """Render top candidate table and summary from payload."""

        final_state = np.asarray(payload.get("final_token_state", np.array([], dtype=np.float64)), dtype=np.float64)
        candidates = payload.get("top_candidates", [])

        self.summary.setText(
            f"Final token state dim: {final_state.shape}\n"
            f"Top candidates: {len(candidates)}"
        )

        self.table.setRowCount(len(candidates))
        for row, candidate in enumerate(candidates):
            token = str(candidate.get("token", "?"))
            token_id = int(candidate.get("token_id", -1))
            logit = float(candidate.get("logit", 0.0))
            probability = float(candidate.get("probability", 0.0))

            self.table.setItem(row, 0, QTableWidgetItem(token))
            self.table.setItem(row, 1, QTableWidgetItem(str(token_id)))
            self.table.setItem(row, 2, QTableWidgetItem(f"{logit:.6f}"))
            self.table.setItem(row, 3, QTableWidgetItem(f"{probability:.6f}"))
