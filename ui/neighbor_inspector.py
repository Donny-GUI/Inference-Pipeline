"""Nearest-neighbor inspector view for selected token and stage."""

from __future__ import annotations

from PySide6.QtWidgets import QLabel, QListWidget, QTabWidget, QVBoxLayout, QWidget


class NeighborInspector(QWidget):
    """Display cosine and Euclidean nearest-neighbor rankings."""

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)

        layout = QVBoxLayout(self)
        self.header_label = QLabel("Neighbors: -", self)
        layout.addWidget(self.header_label)

        self.tabs = QTabWidget(self)
        self.cosine_list = QListWidget(self)
        self.euclidean_list = QListWidget(self)
        self.tabs.addTab(self.cosine_list, "Cosine")
        self.tabs.addTab(self.euclidean_list, "Euclidean")
        layout.addWidget(self.tabs)

    def set_neighbors(self, payload: dict[str, object], stage_display: str) -> None:
        """Render nearest-neighbor rankings for the selected token."""

        token_index = int(payload.get("token_index", 0)) if isinstance(payload, dict) else 0
        self.header_label.setText(f"Nearest Neighbors (token index {token_index}, stage={stage_display})")

        cosine_items = payload.get("cosine", []) if isinstance(payload, dict) else []
        euclidean_items = payload.get("euclidean", []) if isinstance(payload, dict) else []

        self.cosine_list.clear()
        for rank, item in enumerate(cosine_items[:20]):
            token = str(item.get("token", "?")) if isinstance(item, dict) else "?"
            score = float(item.get("score", 0.0)) if isinstance(item, dict) else 0.0
            index = int(item.get("token_index", -1)) if isinstance(item, dict) else -1
            self.cosine_list.addItem(f"{rank + 1:02d}. {token} (idx={index})  cosine={score:.4f}")

        self.euclidean_list.clear()
        for rank, item in enumerate(euclidean_items[:20]):
            token = str(item.get("token", "?")) if isinstance(item, dict) else "?"
            score = float(item.get("score", 0.0)) if isinstance(item, dict) else 0.0
            index = int(item.get("token_index", -1)) if isinstance(item, dict) else -1
            self.euclidean_list.addItem(f"{rank + 1:02d}. {token} (idx={index})  distance={score:.4f}")
