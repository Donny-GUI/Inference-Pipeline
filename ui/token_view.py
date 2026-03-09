"""Token and generation history display widgets."""

from __future__ import annotations

from PySide6.QtCore import Qt, Signal
from PySide6.QtWidgets import QListWidgetItem
from PySide6.QtWidgets import QLabel, QListWidget, QVBoxLayout, QWidget


class TokenView(QWidget):
    """Left-panel widget showing current tokens and generation history."""

    token_selected = Signal(int)

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)

        layout = QVBoxLayout(self)
        layout.addWidget(QLabel("Tokens"))
        self.token_list = QListWidget(self)
        self.token_list.itemClicked.connect(self._on_token_clicked)
        layout.addWidget(self.token_list)

        layout.addWidget(QLabel("Generation History"))
        self.history_list = QListWidget(self)
        layout.addWidget(self.history_list)

    def set_tokens(self, tokens: list[str], token_ids: list[int]) -> None:
        """Render token list with ids."""

        self.token_list.clear()
        for index, (token, token_id) in enumerate(zip(tokens, token_ids, strict=False)):
            item_text = f"{index:02d}: {token} (id={token_id})"
            self.token_list.addItem(item_text)
            self.token_list.item(index).setData(Qt.ItemDataRole.UserRole, index)

    def set_history(self, history_steps: list[dict[str, object]]) -> None:
        """Render generation history entries."""

        self.history_list.clear()
        for step in history_steps:
            step_index = step.get("step_index", "?")
            token = step.get("next_token", "?")
            token_id = step.get("next_token_id", "?")
            self.history_list.addItem(f"Step {step_index}: {token} (id={token_id})")

    def _on_token_clicked(self, item: QListWidgetItem) -> None:
        """Emit selected token index when user clicks a token row."""

        index = item.data(Qt.ItemDataRole.UserRole)
        if isinstance(index, int):
            self.token_selected.emit(index)
