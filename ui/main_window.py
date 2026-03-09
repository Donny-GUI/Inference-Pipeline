"""Main window for the transformer visualizer desktop application."""

from __future__ import annotations

import numpy as np
from matplotlib.backends.backend_qtagg import FigureCanvasQTAgg
from matplotlib.figure import Figure
from PySide6.QtCore import Qt
from PySide6.QtWidgets import (
    QApplication,
    QCheckBox,
    QComboBox,
    QDoubleSpinBox,
    QFileDialog,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QListWidget,
    QMainWindow,
    QPushButton,
    QSplitter,
    QSpinBox,
    QTabWidget,
    QVBoxLayout,
    QWidget,
)
from PySide6.QtWidgets import QRadioButton

from app.controller import AppController
from ui.bar_chart_view import BarChartView
from ui.heatmap_view import HeatmapView
from ui.projection_comparison_view import ProjectionComparisonView
from ui.inspector_panel import InspectorPanel
from ui.cluster_view import ClusterView
from ui.movement_view import MovementView
from ui.neighbor_inspector import NeighborInspector
from ui.output_geometry_inspector import OutputGeometryInspector
from ui.token_similarity_view import TokenSimilarityView
from ui.token_trajectory_view import TokenTrajectoryView
from ui.token_view import TokenView
from ui.tensor_table import TensorTable
from viz.plot_helpers import draw_embedding_pca


class MainWindow(QMainWindow):
    """Three-pane UI for prompt input, visual stage viewing, and tensor inspection."""

    def __init__(self, controller: AppController, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.controller = controller
        self._current_tokens: list[str] = []
        self._latest_geometry_payload: dict[str, object] = {}
        self._latest_stage_name: str = ""
        self._latest_stage_entry: dict[str, object] = {}
        self._attention_highlight_columns: list[int] = []
        self._attention_highlight_row: int | None = None
        self.setWindowTitle("Inference Pipeline Transformer Visualizer")
        self.resize(1400, 850)

        central = QWidget(self)
        self.setCentralWidget(central)

        root_layout = QVBoxLayout(central)

        controls = self._build_controls()
        root_layout.addLayout(controls)

        splitter = QSplitter(Qt.Orientation.Horizontal, self)
        root_layout.addWidget(splitter)

        self.left_panel = self._build_left_panel()
        self.center_panel = self._build_center_panel()
        self.right_panel = self._build_right_panel()

        splitter.addWidget(self.left_panel)
        splitter.addWidget(self.center_panel)
        splitter.addWidget(self.right_panel)
        splitter.setSizes([340, 700, 360])

        self._connect_controller()
        self._sync_decoding_controls_from_session()

    def _build_controls(self) -> QHBoxLayout:
        """Build top control strip with action buttons."""

        layout = QHBoxLayout()

        self.input_edit = QLineEdit(self)
        self.input_edit.setPlaceholderText("Enter input text...")
        layout.addWidget(self.input_edit, stretch=1)

        self.tokenize_button = QPushButton("Tokenize", self)
        self.step_button = QPushButton("Step Forward", self)
        self.run_pass_button = QPushButton("Run Full Pass", self)
        self.generate_button = QPushButton("Generate Next Token", self)
        self.autoplay_button = QPushButton("Autoplay", self)
        self.reset_button = QPushButton("Reset", self)
        self.demo_button = QPushButton("Load Demo", self)
        self.randomize_button = QPushButton("Randomize Weights", self)
        self.save_session_button = QPushButton("Save Session", self)
        self.load_session_button = QPushButton("Load Session", self)
        self.export_json_button = QPushButton("Export JSON", self)
        self.export_csv_button = QPushButton("Export CSV", self)

        for button in (
            self.tokenize_button,
            self.step_button,
            self.run_pass_button,
            self.generate_button,
            self.autoplay_button,
            self.reset_button,
            self.demo_button,
            self.randomize_button,
            self.save_session_button,
            self.load_session_button,
            self.export_json_button,
            self.export_csv_button,
        ):
            layout.addWidget(button)

        self.status_label = QLabel("Ready", self)
        layout.addWidget(self.status_label)

        self.tokenize_button.clicked.connect(self._on_tokenize)
        self.step_button.clicked.connect(self.controller.step_forward)
        self.run_pass_button.clicked.connect(self.controller.run_full_pass)
        self.generate_button.clicked.connect(self._on_generate_next)
        self.autoplay_button.clicked.connect(self._on_toggle_autoplay)
        self.reset_button.clicked.connect(self._on_reset)
        self.demo_button.clicked.connect(self._on_load_demo)
        self.randomize_button.clicked.connect(self.controller.randomize_weights)
        self.save_session_button.clicked.connect(self._on_save_session)
        self.load_session_button.clicked.connect(self._on_load_session)
        self.export_json_button.clicked.connect(lambda: self._on_export_snapshot("json"))
        self.export_csv_button.clicked.connect(lambda: self._on_export_snapshot("csv"))

        layout.addWidget(QLabel("Decode", self))
        self.decoding_mode_combo = QComboBox(self)
        self.decoding_mode_combo.addItems(["greedy", "temperature", "top-k"])
        layout.addWidget(self.decoding_mode_combo)

        layout.addWidget(QLabel("Temp", self))
        self.temperature_spin = QDoubleSpinBox(self)
        self.temperature_spin.setRange(0.05, 5.0)
        self.temperature_spin.setSingleStep(0.05)
        self.temperature_spin.setValue(1.0)
        layout.addWidget(self.temperature_spin)

        layout.addWidget(QLabel("Top-k", self))
        self.top_k_spin = QSpinBox(self)
        self.top_k_spin.setRange(1, 100)
        self.top_k_spin.setValue(5)
        layout.addWidget(self.top_k_spin)

        layout.addWidget(QLabel("Rep Pen", self))
        self.repetition_penalty_spin = QDoubleSpinBox(self)
        self.repetition_penalty_spin.setRange(1.0, 4.0)
        self.repetition_penalty_spin.setSingleStep(0.05)
        self.repetition_penalty_spin.setValue(1.0)
        layout.addWidget(self.repetition_penalty_spin)

        layout.addWidget(QLabel("Window", self))
        self.repetition_window_spin = QSpinBox(self)
        self.repetition_window_spin.setRange(0, 64)
        self.repetition_window_spin.setValue(0)
        layout.addWidget(self.repetition_window_spin)

        self.block_repeat_check = QCheckBox("Block Immediate Repeat", self)
        self.no_repeat_bigram_check = QCheckBox("No-Repeat Bigram", self)
        layout.addWidget(self.block_repeat_check)
        layout.addWidget(self.no_repeat_bigram_check)

        return layout

    def _build_left_panel(self) -> QWidget:
        """Build left panel containing input mirror, tokens, and history."""

        panel = QWidget(self)
        layout = QVBoxLayout(panel)

        layout.addWidget(QLabel("Input Text", panel))
        self.left_input_preview = QLabel("-", panel)
        self.left_input_preview.setWordWrap(True)
        layout.addWidget(self.left_input_preview)

        self.token_view = TokenView(panel)
        self.token_view.token_selected.connect(self.controller.inspect_token_vector)
        layout.addWidget(self.token_view)

        return panel

    def _build_center_panel(self) -> QWidget:
        """Build center panel for visualization stage selection and plots."""

        panel = QWidget(self)
        layout = QVBoxLayout(panel)

        row = QHBoxLayout()
        row.addWidget(QLabel("Stage", panel))
        self.stage_combo = QComboBox(panel)
        row.addWidget(self.stage_combo, stretch=1)
        layout.addLayout(row)

        selector_row = QHBoxLayout()
        selector_row.addWidget(QLabel("Layer", panel))
        self.layer_combo = QComboBox(panel)
        selector_row.addWidget(self.layer_combo)
        selector_row.addWidget(QLabel("Head", panel))
        self.head_combo = QComboBox(panel)
        selector_row.addWidget(self.head_combo)
        selector_row.addWidget(QLabel("Token Pos", panel))
        self.token_position_combo = QComboBox(panel)
        selector_row.addWidget(self.token_position_combo)
        self.cosine_radio = QRadioButton("Cosine", panel)
        self.euclidean_radio = QRadioButton("Euclidean", panel)
        self.cosine_radio.setChecked(True)
        selector_row.addWidget(self.cosine_radio)
        selector_row.addWidget(self.euclidean_radio)
        layout.addLayout(selector_row)

        self.view_tabs = QTabWidget(panel)
        self.center_tensor_table = TensorTable(panel)
        self.heatmap_view = HeatmapView(panel)
        self.bar_chart_view = BarChartView(panel)
        self.trajectory_view = TokenTrajectoryView(panel)
        self.similarity_view = TokenSimilarityView(panel)
        self.projection_comparison_view = ProjectionComparisonView(panel)
        self.output_geometry_inspector = OutputGeometryInspector(panel)
        self.contributor_list = QListWidget(panel)
        self.contributor_summary_label = QLabel("Contributors: -", panel)
        self.contribution_bar_view = BarChartView(panel)
        self.head_influence_bar_view = BarChartView(panel)
        self.head_influence_heatmap_view = HeatmapView(panel)
        self.cluster_view = ClusterView(panel)
        self.neighbor_inspector = NeighborInspector(panel)
        self.movement_view = MovementView(panel)
        self.pca_figure = Figure(figsize=(5, 4), tight_layout=True)
        self.pca_canvas = FigureCanvasQTAgg(self.pca_figure)
        self.pca_axes = self.pca_figure.add_subplot(111)

        contribution_tab = QWidget(panel)
        contribution_layout = QVBoxLayout(contribution_tab)
        contribution_layout.addWidget(self.contributor_summary_label)
        contribution_layout.addWidget(self.contributor_list)
        contribution_layout.addWidget(self.contribution_bar_view)

        head_influence_tab = QWidget(panel)
        head_influence_layout = QVBoxLayout(head_influence_tab)
        head_influence_layout.addWidget(self.head_influence_bar_view)
        head_influence_layout.addWidget(self.head_influence_heatmap_view)

        self.view_tabs.addTab(self.center_tensor_table, "Tensor Table")
        self.view_tabs.addTab(self.heatmap_view, "Attention Heatmap")
        self.view_tabs.addTab(self.bar_chart_view, "Probability Bars")
        self.view_tabs.addTab(self.pca_canvas, "Embedding PCA")
        self.view_tabs.addTab(self.trajectory_view, "Token Trajectory")
        self.view_tabs.addTab(self.similarity_view, "Token Similarity")
        self.view_tabs.addTab(self.cluster_view, "Stage Cluster")
        self.view_tabs.addTab(self.neighbor_inspector, "Neighbors")
        self.view_tabs.addTab(self.movement_view, "Movement")
        self.view_tabs.addTab(self.projection_comparison_view, "Projection Compare")
        self.view_tabs.addTab(contribution_tab, "Attention Contributors")
        self.view_tabs.addTab(head_influence_tab, "Head Influence")
        self.view_tabs.addTab(self.output_geometry_inspector, "Output Geometry")
        layout.addWidget(self.view_tabs)

        self.stage_combo.currentTextChanged.connect(self.controller.set_stage_by_name)
        self.layer_combo.currentTextChanged.connect(self._on_layer_changed)
        self.head_combo.currentTextChanged.connect(self._on_head_changed)
        self.token_position_combo.currentTextChanged.connect(self._on_token_position_changed)
        self.cosine_radio.toggled.connect(self._on_similarity_metric_changed)

        return panel

    def _build_right_panel(self) -> QWidget:
        """Build right-side tensor inspector."""

        self.inspector = InspectorPanel(self)
        return self.inspector

    def _connect_controller(self) -> None:
        """Connect controller signals to UI update slots."""

        self.controller.tokens_updated.connect(self._on_tokens_updated)
        self.controller.history_updated.connect(self.token_view.set_history)
        self.controller.stage_catalog_updated.connect(self._on_stage_catalog_updated)
        self.controller.stage_changed.connect(self._on_stage_changed)
        self.controller.geometry_updated.connect(self._on_geometry_updated)
        self.controller.status_updated.connect(self.status_label.setText)
        self.controller.selector_options_updated.connect(self._on_selector_options_updated)

    def _on_tokenize(self) -> None:
        """Handle tokenize click."""

        text = self.input_edit.text().strip()
        self.left_input_preview.setText(text if text else "-")
        self.controller.tokenize_text(text)

    def _on_load_demo(self) -> None:
        """Handle load demo click."""

        demo_text = "hello world this is a simple transformer test"
        self.input_edit.setText(demo_text)
        self.left_input_preview.setText(demo_text)
        self.controller.load_demo()

    def _on_reset(self) -> None:
        """Handle reset click."""

        self.input_edit.clear()
        self.left_input_preview.setText("-")
        self.stage_combo.clear()
        self.controller.reset()

    def _on_toggle_autoplay(self) -> None:
        """Handle autoplay toggle click."""

        active = self.controller.toggle_autoplay()
        self.autoplay_button.setText("Stop Autoplay" if active else "Autoplay")

    def _on_save_session(self) -> None:
        """Save current session to JSON file."""

        file_path, _ = QFileDialog.getSaveFileName(self, "Save Session", "session.json", "JSON (*.json)")
        if file_path:
            self.controller.save_session(file_path)

    def _on_load_session(self) -> None:
        """Load session from JSON file."""

        file_path, _ = QFileDialog.getOpenFileName(self, "Load Session", "", "JSON (*.json)")
        if file_path:
            self.controller.load_session(file_path)
            self._sync_decoding_controls_from_session()

    def _on_generate_next(self) -> None:
        """Generate one token using current decoding controls."""

        self._apply_decoding_controls_to_session()
        strategy = self.decoding_mode_combo.currentText().strip().lower()
        if strategy == "top-k":
            strategy = "top_k"

        self.controller.run_generation_step(
            strategy=strategy,
            temperature=float(self.temperature_spin.value()),
            top_k=int(self.top_k_spin.value()),
        )

    def _on_export_snapshot(self, format_name: str) -> None:
        """Export latest snapshot in requested format."""

        filter_spec = "JSON (*.json)" if format_name == "json" else "CSV (*.csv)"
        default_name = "snapshot.json" if format_name == "json" else "snapshot.csv"
        file_path, _ = QFileDialog.getSaveFileName(self, "Export Snapshot", default_name, filter_spec)
        if file_path:
            self.controller.export_latest_snapshot(file_path, format_name=format_name)

    def _on_tokens_updated(self, tokens: list[str], token_ids: list[int]) -> None:
        """Render updated tokens and ids."""

        self._current_tokens = list(tokens)
        self.token_view.set_tokens(tokens, token_ids)
        self._render_decoding_diagnostics()

    def _on_stage_catalog_updated(self, stage_names: list[str]) -> None:
        """Refresh stage selector entries."""

        self.stage_combo.blockSignals(True)
        self.stage_combo.clear()
        self.stage_combo.addItems(stage_names)
        self.stage_combo.blockSignals(False)

    def _on_selector_options_updated(
        self,
        layer_options: list[int],
        head_options: list[int],
        token_options: list[int],
    ) -> None:
        """Refresh layer/head/token selector combo boxes."""

        self._populate_combo_with_ints(self.layer_combo, layer_options)
        self._populate_combo_with_ints(self.head_combo, head_options)
        self._populate_combo_with_ints(self.token_position_combo, token_options)

    def _populate_combo_with_ints(self, combo: QComboBox, values: list[int]) -> None:
        """Populate combo with integer values."""

        combo.blockSignals(True)
        combo.clear()
        combo.addItems([str(value) for value in values])
        combo.blockSignals(False)

    def _on_layer_changed(self, text: str) -> None:
        """Handle layer selector changes."""

        if text.isdigit():
            self.controller.set_selected_layer(int(text))

    def _on_head_changed(self, text: str) -> None:
        """Handle head selector changes."""

        if text.isdigit():
            self.controller.set_selected_head(int(text))

    def _on_token_position_changed(self, text: str) -> None:
        """Handle token-position selector changes."""

        if text.isdigit():
            self.controller.set_selected_token_position(int(text))

    def _on_similarity_metric_changed(self) -> None:
        """Refresh similarity view when the metric toggle changes."""

        if self._latest_geometry_payload:
            self._render_similarity_from_payload(self._latest_geometry_payload)

    def _on_stage_changed(self, stage_name: str, entry: dict[str, object]) -> None:
        """Render selected stage tensor in all viewers."""

        self._latest_stage_name = stage_name
        self._latest_stage_entry = dict(entry)

        self.inspector.set_entry(stage_name, entry)

        tensor = np.asarray(entry.get("tensor"), dtype=np.float64)
        self.center_tensor_table.set_tensor(tensor)

        x_labels, y_labels = self._infer_heatmap_labels(tensor)
        self.heatmap_view.set_tensor(
            tensor,
            title=stage_name,
            x_labels=x_labels,
            y_labels=y_labels,
            highlight_columns=self._attention_highlight_columns if self._is_attention_matrix_stage(stage_name, tensor) else None,
            highlight_row=self._attention_highlight_row if self._is_attention_matrix_stage(stage_name, tensor) else None,
        )

        if tensor.ndim == 1:
            vector = tensor
        elif tensor.ndim == 2 and "probabilities" in stage_name.lower():
            vector = tensor[-1]
        elif tensor.ndim >= 2 and tensor.shape[0] == 1:
            vector = tensor[0]
        elif tensor.ndim >= 2:
            vector = tensor.reshape(-1)
        else:
            vector = np.array([], dtype=np.float64)

        if vector.size > 0:
            self.bar_chart_view.set_vector(vector, title=stage_name, labels=self._bar_labels_for(stage_name, vector.size))
            if "probabilities" in stage_name.lower():
                self._render_decoding_diagnostics()

        self._update_pca_view(stage_name, entry)

    def _on_geometry_updated(self, payload: dict[str, object]) -> None:
        """Render dedicated geometry panels from controller geometry payload."""

        self._latest_geometry_payload = payload
        if not payload:
            return

        self.trajectory_view.set_geometry(payload)

        spaces = payload.get("projection_comparison", {})
        tokens = payload.get("tokens", [])
        self.projection_comparison_view.set_spaces(spaces_2d=spaces, labels=tokens)

        output_geometry = payload.get("output_geometry", {})
        self.output_geometry_inspector.set_output_geometry(output_geometry)

        self._render_attention_contributors(payload)
        self._render_head_influence(payload)
        self._render_cluster_analysis(payload)

        self._render_similarity_from_payload(payload)

        if self._latest_stage_name and self._latest_stage_entry:
            self._on_stage_changed(self._latest_stage_name, self._latest_stage_entry)

    def _apply_decoding_controls_to_session(self) -> None:
        """Persist decoding control values onto current session defaults."""

        session = self.controller.session
        session.decoding_mode = self.decoding_mode_combo.currentText().strip().lower()
        session.decoding_temperature = float(self.temperature_spin.value())
        session.decoding_top_k = int(self.top_k_spin.value())
        session.repetition_penalty = float(self.repetition_penalty_spin.value())
        session.repetition_recent_window = int(self.repetition_window_spin.value())
        session.block_immediate_repeat = bool(self.block_repeat_check.isChecked())
        session.no_repeat_bigram = bool(self.no_repeat_bigram_check.isChecked())

    def _sync_decoding_controls_from_session(self) -> None:
        """Update UI controls from loaded session decoding settings."""

        session = self.controller.session
        mode = str(session.decoding_mode)
        if mode in {"greedy", "temperature", "top-k", "top_k"}:
            normalized = "top-k" if mode in {"top-k", "top_k"} else mode
            self.decoding_mode_combo.setCurrentText(normalized)
        self.temperature_spin.setValue(float(session.decoding_temperature))
        self.top_k_spin.setValue(max(1, int(session.decoding_top_k)))
        self.repetition_penalty_spin.setValue(max(1.0, float(session.repetition_penalty)))
        self.repetition_window_spin.setValue(max(0, int(session.repetition_recent_window)))
        self.block_repeat_check.setChecked(bool(session.block_immediate_repeat))
        self.no_repeat_bigram_check.setChecked(bool(session.no_repeat_bigram))

    def _render_decoding_diagnostics(self) -> None:
        """Render latest generation decoding diagnostics in inspector and bars."""

        steps = self.controller.session.generation_steps
        if not steps:
            self.inspector.set_decoding_diagnostics(None)
            return

        latest_step = steps[-1]
        diagnostics = latest_step.get("decoding_diagnostics", {})
        if not isinstance(diagnostics, dict) or not diagnostics:
            self.inspector.set_decoding_diagnostics(None)
            return

        self.inspector.set_decoding_diagnostics(diagnostics)

        candidates = diagnostics.get("top_candidates", [])
        if isinstance(candidates, list) and candidates:
            labels = [str(item.get("token", "?")) for item in candidates if isinstance(item, dict)]
            probs = [float(item.get("probability", 0.0)) for item in candidates if isinstance(item, dict)]
            tooltip_labels = [
                f"{item.get('token', '?')} (id={item.get('token_id', '?')})"
                for item in candidates
                if isinstance(item, dict)
            ]
            if probs:
                self.bar_chart_view.set_vector(
                    np.asarray(probs, dtype=np.float64),
                    title="Adjusted Top Candidates",
                    labels=labels,
                    tooltip_labels=tooltip_labels,
                )

    def _render_cluster_analysis(self, payload: dict[str, object]) -> None:
        """Render shared-PCA stage clusters, nearest neighbors, and movement summaries."""

        cluster_analysis = payload.get("cluster_analysis", {})
        if isinstance(cluster_analysis, dict) and cluster_analysis:
            self.cluster_view.set_analysis(cluster_analysis)

            stage_display_names = cluster_analysis.get("stage_display_names", {})
            active_stage = str(cluster_analysis.get("active_stage", ""))
            stage_display = str(stage_display_names.get(active_stage, active_stage)) if isinstance(stage_display_names, dict) else active_stage

            neighbors = payload.get("nearest_neighbors", {})
            if isinstance(neighbors, dict):
                self.neighbor_inspector.set_neighbors(neighbors, stage_display=stage_display)

            movement = payload.get("movement_analysis", {})
            if isinstance(movement, dict):
                tokens = [str(token) for token in cluster_analysis.get("tokens", [])]
                self.movement_view.set_movement(movement_payload=movement, token_labels=tokens)

    def _render_attention_contributors(self, payload: dict[str, object]) -> None:
        """Render ranked attention contributors list and contribution-magnitude bars."""

        contribution = payload.get("attention_contributions", {})
        if not isinstance(contribution, dict) or not contribution:
            self.contributor_summary_label.setText("Contributors: -")
            self.contributor_list.clear()
            self._attention_highlight_columns = []
            self._attention_highlight_row = None
            return

        target_token = str(contribution.get("token", "?"))
        target_index = int(contribution.get("token_index", 0))
        selected_layer = int(contribution.get("selected_layer", 0))
        selected_head = int(contribution.get("selected_head", 0))
        contributors = contribution.get("contributors", [])
        if not isinstance(contributors, list):
            contributors = []

        self.contributor_summary_label.setText(
            f"Contributors to token[{target_index}]='{target_token}' (layer={selected_layer}, head={selected_head})"
        )
        self.contributor_list.clear()

        magnitudes: list[float] = []
        labels: list[str] = []
        highlighted: list[int] = []
        for rank, item in enumerate(contributors[:10]):
            if not isinstance(item, dict):
                continue
            token = str(item.get("token", "?"))
            token_index = int(item.get("token_index", -1))
            weight = float(item.get("weight", 0.0))
            magnitude = float(item.get("magnitude", 0.0))
            self.contributor_list.addItem(
                f"{rank + 1:02d}. {token} (idx={token_index})  weight={weight:.4f}  ||w·V||={magnitude:.4f}"
            )
            labels.append(token)
            magnitudes.append(magnitude)
            highlighted.append(token_index)

        if magnitudes:
            self.contribution_bar_view.set_vector(
                np.asarray(magnitudes, dtype=np.float64),
                title="Attention Contribution Magnitudes",
                labels=labels,
            )

        self._attention_highlight_columns = [index for index in highlighted if index >= 0]
        self._attention_highlight_row = target_index

    def _render_head_influence(self, payload: dict[str, object]) -> None:
        """Render per-head influence summaries derived from token-state deltas."""

        head_influence = payload.get("head_influence", {})
        if not isinstance(head_influence, dict) or not head_influence:
            return

        head_totals = np.asarray(head_influence.get("head_totals", []), dtype=np.float64)
        head_labels = [str(item) for item in head_influence.get("head_labels", [])]
        if head_totals.ndim == 1 and head_totals.size > 0:
            self.head_influence_bar_view.set_vector(
                head_totals,
                title="Head Influence Total Δ per Layer",
                labels=head_labels,
            )

        matrix = np.asarray(head_influence.get("delta_matrix", []), dtype=np.float64)
        token_labels = [str(item) for item in head_influence.get("token_labels", [])]
        if matrix.ndim == 2 and matrix.size > 0:
            self.head_influence_heatmap_view.set_tensor(
                matrix,
                title="Token-by-Head Influence Δ",
                x_labels=token_labels,
                y_labels=head_labels,
            )

    def _render_similarity_from_payload(self, payload: dict[str, object]) -> None:
        """Render cosine or Euclidean heatmap for selected stage geometry."""

        tokens = payload.get("tokens", [])
        if self.euclidean_radio.isChecked():
            matrix = payload.get("euclidean_matrix")
            title = "Token Euclidean Distance"
        else:
            matrix = payload.get("cosine_matrix")
            title = "Token Cosine Similarity"

        if matrix is None:
            return

        self.similarity_view.set_matrix(np.asarray(matrix, dtype=np.float64), labels=tokens, title=title)

    def _infer_heatmap_labels(self, tensor: np.ndarray) -> tuple[list[str] | None, list[str] | None]:
        """Infer axis labels, prioritizing current token labels for attention matrices."""

        if tensor.ndim != 2:
            return None, None

        rows, cols = tensor.shape
        if self._current_tokens and rows == len(self._current_tokens) and cols == len(self._current_tokens):
            labels = list(self._current_tokens)
            return labels, labels

        if self._current_tokens and cols == len(self._current_tokens):
            return list(self._current_tokens), [str(i) for i in range(rows)]

        return None, None

    def _bar_labels_for(self, stage_name: str, size: int) -> list[str] | None:
        """Return x-axis labels for bar charts when available."""

        lowered = stage_name.lower()
        if "probabilities" in lowered:
            return [str(index) for index in range(size)]
        if "token_vector" in lowered:
            return [f"d{index}" for index in range(size)]
        return None

    def _update_pca_view(self, stage_name: str, entry: dict[str, object]) -> None:
        """Update embedding PCA tab when embedding matrix is available."""

        lowered = stage_name.lower()
        if "token_embeddings" not in lowered and "hidden_state" not in lowered and "final_hidden_state" not in lowered:
            return

        tensor = np.asarray(entry.get("tensor"), dtype=np.float64)
        if tensor.ndim != 2 or tensor.shape[0] < 2:
            return

        self.pca_axes.clear()
        labels = self._current_tokens if len(self._current_tokens) == tensor.shape[0] else None
        draw_embedding_pca(
            axes=self.pca_axes,
            embeddings=tensor,
            labels=labels,
            title="Hidden/Embedding PCA Projection",
        )
        self.pca_canvas.draw_idle()

    @staticmethod
    def _is_attention_matrix_stage(stage_name: str, tensor: np.ndarray) -> bool:
        """Return True when stage/tensor appears to be token-to-token attention matrix."""

        lowered = stage_name.lower()
        if tensor.ndim != 2:
            return False
        if tensor.shape[0] != tensor.shape[1]:
            return False
        return (
            "softmax_weights" in lowered
            or "masked_scores" in lowered
            or "scaled_scores" in lowered
            or "raw_attention_scores" in lowered
        )


def run() -> None:
    """Launch the desktop UI."""

    app = QApplication.instance() or QApplication([])
    controller = AppController()
    window = MainWindow(controller=controller)
    window.show()
    app.exec()


if __name__ == "__main__":
    run()
