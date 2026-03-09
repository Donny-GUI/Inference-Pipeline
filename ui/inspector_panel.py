"""Inspector panel for tensor metadata and tabular values."""

from __future__ import annotations

import numpy as np
from PySide6.QtWidgets import QLabel, QVBoxLayout, QWidget

from ui.tensor_table import TensorTable
from viz.tensor_formatting import format_tensor_metadata


class InspectorPanel(QWidget):
    """Right-panel inspector showing selected tensor metadata and values."""

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)

        layout = QVBoxLayout(self)

        self.stage_label = QLabel("Stage: -", self)
        self.shape_label = QLabel("Shape: -", self)
        self.dtype_label = QLabel("DType: -", self)
        self.description_label = QLabel("Description: -", self)
        self.description_label.setWordWrap(True)
        self.equation_label = QLabel("Equation: -", self)
        self.equation_label.setWordWrap(True)
        self.metadata_label = QLabel("Metadata: -", self)
        self.metadata_label.setWordWrap(True)
        self.decoding_label = QLabel("Decoding: -", self)
        self.decoding_label.setWordWrap(True)

        layout.addWidget(self.stage_label)
        layout.addWidget(self.shape_label)
        layout.addWidget(self.dtype_label)
        layout.addWidget(self.description_label)
        layout.addWidget(self.equation_label)
        layout.addWidget(self.metadata_label)
        layout.addWidget(self.decoding_label)

        self.table = TensorTable(self)
        layout.addWidget(self.table)

    def set_entry(self, stage_name: str, entry: dict[str, object]) -> None:
        """Display metadata and tensor table for a selected stage entry."""

        tensor = np.asarray(entry.get("tensor"), dtype=np.float64)
        shape = entry.get("shape", tensor.shape)
        dtype = entry.get("dtype", str(tensor.dtype))
        description = entry.get("description", "")
        equation = entry.get("equation", "-")

        self.stage_label.setText(f"Stage: {stage_name}")
        self.shape_label.setText(f"Shape: {shape}")
        self.dtype_label.setText(f"DType: {dtype}")
        self.description_label.setText(f"Description: {description}")
        self.equation_label.setText(f"Equation: {equation}")
        self.metadata_label.setText(format_tensor_metadata(entry))

        self.table.set_tensor(tensor)

    def set_decoding_diagnostics(self, diagnostics: dict[str, object] | None) -> None:
        """Render generation-step decoding diagnostics summary."""

        if not diagnostics:
            self.decoding_label.setText("Decoding: -")
            return

        entropy = float(diagnostics.get("entropy", 0.0))
        blocked = diagnostics.get("blocked_token_ids", [])
        penalties = diagnostics.get("repetition_penalties_applied", [])
        settings = diagnostics.get("settings", {})

        strategy = str(settings.get("strategy", "greedy")) if isinstance(settings, dict) else "greedy"
        top_k = int(settings.get("top_k", 0)) if isinstance(settings, dict) else 0
        temperature = float(settings.get("temperature", 1.0)) if isinstance(settings, dict) else 1.0
        penalty_count = len(penalties) if isinstance(penalties, list) else 0
        blocked_count = len(blocked) if isinstance(blocked, list) else 0

        self.decoding_label.setText(
            f"Decoding: strategy={strategy}, temp={temperature:.2f}, top_k={top_k}, "
            f"entropy={entropy:.4f}, penalties={penalty_count}, blocked={blocked_count}"
        )
