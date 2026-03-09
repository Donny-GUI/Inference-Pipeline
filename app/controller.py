"""Application controller that bridges UI intents and model/session state."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
from PySide6.QtCore import QObject, QTimer, Signal

from app.session import InferenceSession
from app.state_store import SessionStateStore
from core.cluster_analysis import (
    build_shared_stage_projection,
    compute_movement_magnitudes,
    nearest_neighbors,
)
from core.model import TransformerModel
from core.snapshots import make_tensor_snapshot
from core.tokenizer import WhitespaceTokenizer
from core.vocabulary import Vocabulary
from viz.plot_helpers import infer_equation_for_stage


@dataclass(frozen=True)
class ControllerConfig:
    """Configuration values for the UI controller."""

    embedding_dim: int = 16
    max_sequence_length: int = 128
    num_layers: int = 2
    num_heads: int = 2
    seed: int = 42
    autoplay_interval_ms: int = 600


class AppController(QObject):
    """Coordinates model/session state and emits UI-friendly updates."""

    tokens_updated = Signal(object, object)
    history_updated = Signal(object)
    stage_catalog_updated = Signal(object)
    stage_changed = Signal(object, object)
    geometry_updated = Signal(object)
    status_updated = Signal(str)
    selector_options_updated = Signal(object, object, object)

    def __init__(self, config: ControllerConfig | None = None, parent: QObject | None = None) -> None:
        super().__init__(parent)
        self.config = config or ControllerConfig()

        self.vocabulary = Vocabulary()
        self.tokenizer = WhitespaceTokenizer(vocabulary=self.vocabulary)
        self.model = TransformerModel(
            vocabulary=self.vocabulary,
            tokenizer=self.tokenizer,
            embedding_dim=self.config.embedding_dim,
            max_sequence_length=self.config.max_sequence_length,
            num_layers=self.config.num_layers,
            num_heads=self.config.num_heads,
            seed=self.config.seed,
        )

        self.store = SessionStateStore()
        self.session_id, self.session = self.store.create_session(model=self.model)

        self._current_stage_names: list[str] = []
        self._all_stage_names: list[str] = []
        self._current_stage_index: int = 0
        self._current_tensor_entries: dict[str, dict[str, Any]] = {}
        self._latest_snapshot: dict[str, Any] = {}
        self._current_tokens: list[str] = []
        self._current_token_ids: list[int] = []
        self._selected_layer: int = 0
        self._selected_head: int = 0
        self._selected_token_position: int = 0

        self._autoplay_timer = QTimer(self)
        self._autoplay_timer.setInterval(self.config.autoplay_interval_ms)
        self._autoplay_timer.timeout.connect(self.generate_next_token)

    @property
    def current_stage_names(self) -> list[str]:
        """Return current flattened stage/tensor path catalog."""

        return list(self._current_stage_names)

    @property
    def current_stage_name(self) -> str | None:
        """Return active stage path."""

        if not self._current_stage_names:
            return None
        return self._current_stage_names[self._current_stage_index]

    def tokenize_text(self, text: str) -> None:
        """Tokenize input text and initialize session state."""

        self.session.start(text)
        tokens = self.tokenizer.tokenize(text)
        token_ids = list(self.session.token_history)
        decoded = self.vocabulary.decode(token_ids)

        if not tokens and token_ids:
            tokens = decoded

        self._current_tokens = list(tokens)
        self._current_token_ids = list(token_ids)
        self._selected_token_position = 0

        self.tokens_updated.emit(tokens, token_ids)
        self.history_updated.emit([])
        self._latest_snapshot = {}
        self._set_snapshot_catalog({})
        self._emit_selector_options()
        self._emit_geometry_payload()
        self.status_updated.emit(f"Tokenized {len(token_ids)} token(s).")

    def run_full_pass(self) -> None:
        """Compute a full forward snapshot for the current token history."""

        if not self.session.token_history:
            self.status_updated.emit("No tokens available. Use Tokenize first.")
            return

        distribution = self.model.next_token_distribution(
            self.session.token_history,
            use_causal_mask=True,
            selected_layer=self._selected_layer,
            selected_head=self._selected_head,
        )
        snapshot = distribution["forward_snapshot"]
        self._latest_snapshot = snapshot
        self._set_snapshot_catalog(snapshot)
        self._emit_geometry_payload()
        self.status_updated.emit("Computed full forward pass snapshot.")

    def step_forward(self) -> None:
        """Advance to the next tensor stage in the current catalog."""

        if not self._current_stage_names:
            self.status_updated.emit("No stage snapshot available. Run full pass first.")
            return

        self._current_stage_index = (self._current_stage_index + 1) % len(self._current_stage_names)
        self._emit_current_stage()

    def run_generation_step(
        self,
        strategy: str = "greedy",
        temperature: float = 1.0,
        top_k: int = 5,
    ) -> None:
        """Generate one next token and update session and visualization state."""

        if not self.session.token_history:
            self.status_updated.emit("No tokens available. Use Tokenize first.")
            return

        result = self.session.generate(
            max_new_tokens=1,
            strategy=strategy,
            temperature=temperature,
            top_k=top_k,
            selected_layer=self._selected_layer,
            selected_head=self._selected_head,
        )

        tokens = self.vocabulary.decode(self.session.token_history)
        token_ids = list(self.session.token_history)
        self._current_tokens = list(tokens)
        self._current_token_ids = list(token_ids)
        self.tokens_updated.emit(tokens, token_ids)

        history = [
            {
                "step_index": step["step_index"],
                "next_token": step["next_token"],
                "next_token_id": step["next_token_id"],
            }
            for step in result["generation_steps"]
        ]
        self.history_updated.emit(history)

        if self.session.snapshot_history:
            self._latest_snapshot = self.session.snapshot_history[-1]
            self._set_snapshot_catalog(self._latest_snapshot)
            self._emit_geometry_payload()

        self.status_updated.emit("Generated one token.")

    def generate_next_token(self) -> None:
        """Public slot for generate-next-token control."""

        self.run_generation_step(strategy="greedy")

    def set_stage_by_name(self, stage_name: str) -> None:
        """Activate a stage tensor path by name."""

        if stage_name not in self._current_stage_names:
            return

        self._current_stage_index = self._current_stage_names.index(stage_name)
        self._emit_current_stage()

    def set_selected_layer(self, layer_index: int) -> None:
        """Set active layer filter and refresh stage list."""

        self._selected_layer = max(layer_index, 0)
        self.session.selected_layer = self._selected_layer
        self._apply_stage_filters()
        self._emit_geometry_payload()

    def set_selected_head(self, head_index: int) -> None:
        """Set active attention head filter and refresh stage list."""

        self._selected_head = max(head_index, 0)
        self.session.selected_head = self._selected_head
        self._apply_stage_filters()
        self._emit_geometry_payload()

    def set_selected_token_position(self, token_position: int) -> None:
        """Set active token position and optionally inspect corresponding hidden vector."""

        self._selected_token_position = max(token_position, 0)
        self.session.selected_token_position = self._selected_token_position
        if self.current_stage_name:
            self._emit_current_stage()
        self._emit_geometry_payload()

    def reset(self) -> None:
        """Reset controller/session state to empty."""

        self.stop_autoplay()
        self.session.start("")
        self._latest_snapshot = {}
        self._current_tokens = []
        self._current_token_ids = []
        self._selected_layer = 0
        self._selected_head = 0
        self._selected_token_position = 0
        self.tokens_updated.emit([], [])
        self.history_updated.emit([])
        self._set_snapshot_catalog({})
        self._emit_selector_options()
        self._emit_geometry_payload()
        self.status_updated.emit("Session reset.")

    def randomize_weights(self, seed: int | None = None) -> None:
        """Randomize model weights and clear cached snapshots."""

        self.model.randomize_weights(seed=seed)
        self._latest_snapshot = {}
        self._set_snapshot_catalog({})
        self.status_updated.emit("Model weights randomized.")

    def save_session(self, file_path: str) -> None:
        """Persist current session to disk."""

        try:
            self.store.save_session(self.session_id, file_path)
            self.status_updated.emit(f"Session saved to {file_path}.")
        except Exception as exc:  # noqa: BLE001
            self.status_updated.emit(f"Failed to save session: {exc}")

    def load_session(self, file_path: str) -> None:
        """Load session state from disk into active session."""

        try:
            self.session.load_from_file(file_path)
            self._current_token_ids = list(self.session.token_history)
            self._current_tokens = self.vocabulary.decode(self._current_token_ids)
            self._selected_layer = max(int(self.session.selected_layer), 0)
            self._selected_head = max(int(self.session.selected_head), 0)
            self._selected_token_position = max(int(self.session.selected_token_position), 0)
            self.tokens_updated.emit(self._current_tokens, self._current_token_ids)
            history = [
                {
                    "step_index": step.get("step_index", "?"),
                    "next_token": step.get("next_token", "?"),
                    "next_token_id": step.get("next_token_id", "?"),
                }
                for step in self.session.generation_steps
            ]
            self.history_updated.emit(history)
            if self.session.snapshot_history:
                self._latest_snapshot = self.session.snapshot_history[-1]
                self._set_snapshot_catalog(self._latest_snapshot)
                self._emit_geometry_payload()
            self.status_updated.emit(f"Session loaded from {file_path}.")
        except Exception as exc:  # noqa: BLE001
            self.status_updated.emit(f"Failed to load session: {exc}")

    def export_latest_snapshot(self, file_path: str, format_name: str = "json") -> None:
        """Export most recent snapshot to JSON or CSV."""

        try:
            self.session.export_latest_snapshot(file_path, format_name=format_name)
            self.status_updated.emit(f"Exported snapshot to {file_path}.")
        except Exception as exc:  # noqa: BLE001
            self.status_updated.emit(f"Failed to export snapshot: {exc}")

    def inspect_token_vector(self, token_index: int) -> None:
        """Emit a synthetic stage entry for a clicked token embedding vector."""

        if token_index < 0:
            return

        if not self._latest_snapshot:
            self.run_full_pass()
        if not self._latest_snapshot:
            return

        token_embeddings_entry = self._find_stage_entry("token_embeddings")
        if token_embeddings_entry is None:
            self.status_updated.emit("Token embeddings not available in current snapshot.")
            return

        embeddings = np.asarray(token_embeddings_entry.get("tensor"), dtype=np.float64)
        if embeddings.ndim != 2 or token_index >= embeddings.shape[0]:
            self.status_updated.emit("Selected token index is out of range.")
            return

        token_text = self._current_tokens[token_index] if token_index < len(self._current_tokens) else "?"
        token_id = self._current_token_ids[token_index] if token_index < len(self._current_token_ids) else -1
        vector = embeddings[token_index]
        entry = {
            "tensor": vector,
            "shape": vector.shape,
            "dtype": str(vector.dtype),
            "description": f"Embedding vector for token '{token_text}' (id={token_id}) at position {token_index}.",
            "equation": "embedding_vector = Embedding[token_id]",
        }
        stage_name = f"token_vector[{token_index}]"
        self.stage_changed.emit(stage_name, entry)
        self.status_updated.emit(f"Inspecting vector for token index {token_index}.")

    def load_demo(self) -> None:
        """Load a deterministic demo input and run a full pass."""

        demo_text = "hello world this is a simple transformer test"
        self.tokenize_text(demo_text)
        self.run_full_pass()
        self.status_updated.emit("Demo loaded.")

    def start_autoplay(self) -> None:
        """Start periodic token generation."""

        if not self.session.token_history:
            self.status_updated.emit("No tokens available. Use Tokenize first.")
            return

        if not self._autoplay_timer.isActive():
            self._autoplay_timer.start()
            self.status_updated.emit("Autoplay started.")

    def stop_autoplay(self) -> None:
        """Stop periodic token generation."""

        if self._autoplay_timer.isActive():
            self._autoplay_timer.stop()
            self.status_updated.emit("Autoplay stopped.")

    def toggle_autoplay(self) -> bool:
        """Toggle autoplay and return active state."""

        if self._autoplay_timer.isActive():
            self.stop_autoplay()
            return False

        self.start_autoplay()
        return self._autoplay_timer.isActive()

    def _set_snapshot_catalog(self, snapshot: dict[str, Any]) -> None:
        """Flatten a snapshot dictionary into stage paths mapped to tensor entries."""

        self._current_tensor_entries = {}
        self._collect_tensor_entries(snapshot, prefix="")
        self._all_stage_names = sorted(self._current_tensor_entries.keys())
        self._apply_stage_filters()
        self._emit_selector_options()

    def _apply_stage_filters(self) -> None:
        """Apply current layer/head selections to visible stage catalog."""

        filtered = list(self._all_stage_names)

        layer_tag = f"layer_{self._selected_layer}"
        if any(layer_tag in name for name in filtered):
            filtered = [name for name in filtered if layer_tag in name or "transformer_layers" not in name]

        head_tag = f"head_{self._selected_head}"
        if any(head_tag in name for name in filtered):
            filtered = [name for name in filtered if head_tag in name or ".heads." not in name]

        self._current_stage_names = filtered
        self._current_stage_index = 0
        self.stage_catalog_updated.emit(self._current_stage_names)
        if self._current_stage_names:
            self._emit_current_stage()

    def _emit_current_stage(self) -> None:
        """Emit the currently active stage tensor entry."""

        stage_name = self.current_stage_name
        if stage_name is None:
            return

        entry = dict(self._current_tensor_entries[stage_name])
        tensor = np.asarray(entry.get("tensor"), dtype=np.float64)

        if tensor.ndim == 2 and 0 <= self._selected_token_position < tensor.shape[0]:
            entry["token_position_vector"] = tensor[self._selected_token_position]
            entry["selected_token_position"] = self._selected_token_position

        self.stage_changed.emit(stage_name, entry)

    def _collect_tensor_entries(self, node: Any, prefix: str) -> None:
        """Recursively collect all tensor metadata entries from nested snapshots."""

        if isinstance(node, dict):
            if "tensor" in node and "shape" in node and "description" in node:
                tensor = np.asarray(node["tensor"], dtype=np.float64)
                entry = make_tensor_snapshot(
                    tensor=tensor,
                    description=str(node.get("description", "Tensor snapshot entry.")),
                    equation=str(node.get("equation") or infer_equation_for_stage(prefix)),
                )
                self._current_tensor_entries[prefix] = entry
                return

            for key, value in node.items():
                child_prefix = f"{prefix}.{key}" if prefix else str(key)
                self._collect_tensor_entries(value, child_prefix)
            return

        if isinstance(node, np.ndarray):
            self._current_tensor_entries[prefix] = make_tensor_snapshot(
                tensor=node,
                description="Raw ndarray tensor.",
                equation=infer_equation_for_stage(prefix),
            )

    def _find_stage_entry(self, stage_suffix: str) -> dict[str, Any] | None:
        """Find first stage entry whose path ends with the provided suffix."""

        for name, entry in self._current_tensor_entries.items():
            if name.endswith(stage_suffix):
                return entry
        return None

    def _emit_selector_options(self) -> None:
        """Emit available layer/head/token selector options for the current state."""

        layer_options = sorted({self._extract_index(name, "layer_") for name in self._all_stage_names if "layer_" in name})
        head_options = sorted({self._extract_index(name, "head_") for name in self._all_stage_names if "head_" in name})
        token_options = list(range(len(self._current_token_ids)))

        normalized_layers = [index for index in layer_options if index >= 0] or [0]
        normalized_heads = [index for index in head_options if index >= 0] or [0]
        self.selector_options_updated.emit(normalized_layers, normalized_heads, token_options)

    def _emit_geometry_payload(self) -> None:
        """Emit geometry payload derived from latest snapshot for dedicated geometry views."""

        if not self._latest_snapshot or not isinstance(self._latest_snapshot, dict):
            self.geometry_updated.emit({})
            return

        geometry = self._latest_snapshot.get("geometry")
        if not isinstance(geometry, dict):
            self.geometry_updated.emit({})
            return

        stage_names = list(geometry.get("stage_names", []))
        selected_stage = stage_names[0] if stage_names else ""
        if self.current_stage_name:
            for name in stage_names:
                if name in self.current_stage_name:
                    selected_stage = name
                    break

        payload = {
            "tokens": geometry.get("tokens", []),
            "token_ids": geometry.get("token_ids", []),
            "stage_names": stage_names,
            "selected_stage": selected_stage,
            "pca_by_stage": geometry.get("pca_by_stage", {}),
            "projection_comparison": geometry.get("projection_comparison", {}),
            "output_geometry": geometry.get("output_geometry", {}),
            "cosine_matrix": geometry.get("cosine_similarity_by_stage", {}).get(selected_stage),
            "euclidean_matrix": geometry.get("euclidean_distance_by_stage", {}).get(selected_stage),
        }

        stage_vectors = geometry.get("stage_vectors", {})
        if isinstance(stage_vectors, dict) and stage_vectors:
            cluster_projection = build_shared_stage_projection(
                stage_vectors={
                    str(stage_name): np.asarray(stage_value, dtype=np.float64)
                    for stage_name, stage_value in stage_vectors.items()
                    if isinstance(stage_name, str)
                }
            )
            projected_by_stage = cluster_projection.get("projected_by_stage", {})
            movement = compute_movement_magnitudes(
                projected_by_stage=projected_by_stage,
                stage_order=list(cluster_projection.get("stage_order", [])),
            )

            cluster_stage = str(cluster_projection.get("stage_order", [""])[0])
            for stage_name in cluster_projection.get("stage_order", []):
                if stage_name in selected_stage:
                    cluster_stage = stage_name
                    break

            selected_vectors = np.asarray(stage_vectors.get(cluster_stage), dtype=np.float64)
            token_index = min(max(self._selected_token_position, 0), max(selected_vectors.shape[0] - 1, 0)) if selected_vectors.ndim == 2 and selected_vectors.shape[0] > 0 else 0
            neighbors_payload = {
                "token_index": token_index,
                "cosine": nearest_neighbors(
                    vectors=selected_vectors,
                    tokens=payload["tokens"],
                    token_index=token_index,
                    metric="cosine",
                ) if selected_vectors.ndim == 2 and selected_vectors.shape[0] > 1 else [],
                "euclidean": nearest_neighbors(
                    vectors=selected_vectors,
                    tokens=payload["tokens"],
                    token_index=token_index,
                    metric="euclidean",
                ) if selected_vectors.ndim == 2 and selected_vectors.shape[0] > 1 else [],
            }

            payload["cluster_analysis"] = {
                "tokens": payload["tokens"],
                "stage_order": cluster_projection.get("stage_order", []),
                "stage_display_names": cluster_projection.get("stage_display_names", {}),
                "projected_by_stage": projected_by_stage,
                "shared_basis": cluster_projection.get("shared_basis"),
                "shared_mean": cluster_projection.get("shared_mean"),
                "active_stage": cluster_stage,
            }
            payload["nearest_neighbors"] = neighbors_payload
            payload["movement_analysis"] = movement

        head_influence = self.build_head_influence_from_snapshot(
            snapshot=self._latest_snapshot,
            tokens=payload["tokens"],
            selected_layer=self._selected_layer,
        )
        payload["head_influence"] = head_influence

        contribution = self.build_attention_contribution_from_snapshot(
            snapshot=self._latest_snapshot,
            tokens=payload["tokens"],
            selected_layer=self._selected_layer,
            selected_head=self._selected_head,
            selected_token_position=self._selected_token_position,
        )
        payload["attention_contributions"] = contribution
        payload["highlight_token_position"] = contribution.get("token_index")
        payload["highlight_token_indices"] = [
            int(item["token_index"])
            for item in contribution.get("contributors", [])[:5]
            if isinstance(item, dict) and "token_index" in item
        ]

        self.geometry_updated.emit(payload)

    @staticmethod
    def build_attention_contribution_from_snapshot(
        snapshot: dict[str, Any],
        tokens: list[str],
        selected_layer: int,
        selected_head: int,
        selected_token_position: int,
    ) -> dict[str, Any]:
        """Build per-token attention contribution summary from stored attention weights and V vectors."""

        if not isinstance(snapshot, dict):
            return {}

        layer_snapshots = snapshot.get("transformer_layers")
        if not isinstance(layer_snapshots, dict) or not layer_snapshots:
            return {}

        max_layer = max(len(layer_snapshots) - 1, 0)
        normalized_layer = min(max(int(selected_layer), 0), max_layer)
        layer = layer_snapshots.get(f"layer_{normalized_layer}", {})
        if not isinstance(layer, dict):
            return {}

        attention = layer.get("attention", {})
        if not isinstance(attention, dict):
            return {}

        heads = attention.get("heads", {})
        if isinstance(heads, dict) and heads:
            max_head = max(len(heads) - 1, 0)
            normalized_head = min(max(int(selected_head), 0), max_head)
            head = heads.get(f"head_{normalized_head}", {})
        else:
            normalized_head = 0
            head = attention

        if not isinstance(head, dict):
            return {}

        weights_entry = head.get("softmax_weights", {})
        values_entry = head.get("V", {})
        if not isinstance(weights_entry, dict) or not isinstance(values_entry, dict):
            return {}

        weights = np.asarray(weights_entry.get("tensor"), dtype=np.float64)
        values = np.asarray(values_entry.get("tensor"), dtype=np.float64)
        if weights.ndim != 2 or values.ndim != 2:
            return {}
        if weights.shape[1] != values.shape[0] or weights.shape[0] == 0:
            return {}

        token_index = min(max(int(selected_token_position), 0), weights.shape[0] - 1)
        token_weights = weights[token_index]
        contribution_vectors = token_weights[:, np.newaxis] * values
        contribution_magnitudes = np.linalg.norm(contribution_vectors, axis=1)

        order = np.argsort(contribution_magnitudes)[::-1]
        contributors: list[dict[str, Any]] = []
        for contributor_index in order:
            contributor_id = int(contributor_index)
            contributor_token = tokens[contributor_id] if 0 <= contributor_id < len(tokens) else str(contributor_id)
            contributors.append(
                {
                    "token": contributor_token,
                    "token_index": contributor_id,
                    "weight": float(token_weights[contributor_id]),
                    "magnitude": float(contribution_magnitudes[contributor_id]),
                }
            )

        target_token = tokens[token_index] if 0 <= token_index < len(tokens) else str(token_index)
        return {
            "token": target_token,
            "token_index": token_index,
            "selected_layer": normalized_layer,
            "selected_head": normalized_head,
            "contributors": contributors,
        }

    @staticmethod
    def build_head_influence_from_snapshot(
        snapshot: dict[str, Any],
        tokens: list[str],
        selected_layer: int,
    ) -> dict[str, Any]:
        """Measure per-head token-state change magnitudes using stored attention snapshots."""

        if not isinstance(snapshot, dict):
            return {}

        layer_snapshots = snapshot.get("transformer_layers")
        if not isinstance(layer_snapshots, dict) or not layer_snapshots:
            return {}

        max_layer = max(len(layer_snapshots) - 1, 0)
        normalized_layer = min(max(int(selected_layer), 0), max_layer)
        layer = layer_snapshots.get(f"layer_{normalized_layer}", {})
        if not isinstance(layer, dict):
            return {}

        pre_attention_entry = layer.get("input_hidden_states", {})
        attention = layer.get("attention", {})
        if not isinstance(pre_attention_entry, dict) or not isinstance(attention, dict):
            return {}

        pre_attention = np.asarray(pre_attention_entry.get("tensor"), dtype=np.float64)
        heads = attention.get("heads", {})
        if pre_attention.ndim != 2 or not isinstance(heads, dict) or not heads:
            return {}

        model_dim = pre_attention.shape[1]
        token_count = pre_attention.shape[0]
        head_keys = sorted(
            [key for key in heads.keys() if isinstance(key, str) and key.startswith("head_")],
            key=lambda name: int(name.split("_")[1]) if name.split("_")[1].isdigit() else 0,
        )
        if not head_keys:
            return {}

        influence_matrix_rows: list[np.ndarray] = []
        rows: list[dict[str, object]] = []
        head_labels: list[str] = []

        for head_key in head_keys:
            head_snapshot = heads.get(head_key, {})
            if not isinstance(head_snapshot, dict):
                continue

            head_out = np.asarray(head_snapshot.get("weighted_value_result", {}).get("tensor"), dtype=np.float64)
            if head_out.ndim != 2 or head_out.shape[0] != token_count:
                continue

            projection_dim = head_out.shape[1]
            head_index_text = head_key.split("_")[1] if "_" in head_key else "0"
            head_index = int(head_index_text) if head_index_text.isdigit() else len(influence_matrix_rows)

            expanded = np.zeros_like(pre_attention)
            start = head_index * projection_dim
            end = min(start + projection_dim, model_dim)
            if start < model_dim and end > start:
                expanded[:, start:end] = head_out[:, : end - start]

            post_attention_per_head = pre_attention + expanded
            deltas = np.linalg.norm(post_attention_per_head - pre_attention, axis=1)

            influence_matrix_rows.append(deltas)
            head_labels.append(f"head_{head_index}")
            for token_index, delta in enumerate(deltas):
                rows.append(
                    {
                        "head": head_index,
                        "token_index": token_index,
                        "delta": float(delta),
                    }
                )

        if not influence_matrix_rows:
            return {}

        matrix = np.vstack(influence_matrix_rows)
        head_totals = np.sum(matrix, axis=1)
        token_labels = [tokens[index] if 0 <= index < len(tokens) else str(index) for index in range(token_count)]

        return {
            "selected_layer": normalized_layer,
            "head_labels": head_labels,
            "token_labels": token_labels,
            "delta_matrix": matrix,
            "head_totals": head_totals,
            "rows": rows,
        }

    @staticmethod
    def _extract_index(stage_name: str, marker: str) -> int:
        """Extract trailing integer index after marker in stage path."""

        position = stage_name.find(marker)
        if position < 0:
            return -1

        start = position + len(marker)
        digits = []
        while start < len(stage_name) and stage_name[start].isdigit():
            digits.append(stage_name[start])
            start += 1
        if not digits:
            return -1
        return int("".join(digits))
