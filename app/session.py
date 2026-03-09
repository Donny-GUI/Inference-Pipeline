"""Session management for transformer generation experiments."""

from __future__ import annotations

from dataclasses import dataclass, field
import json
from pathlib import Path
from typing import Any

import numpy as np

from core.model import TransformerModel
from core.cluster_analysis import build_prompt_cluster_analysis
from core.snapshots import make_tensor_snapshot


@dataclass
class InferenceSession:
    """Track input text, token history, generation steps, and snapshots."""

    model: TransformerModel
    input_text: str = ""
    token_history: list[int] = field(default_factory=list)
    generation_steps: list[dict[str, object]] = field(default_factory=list)
    snapshot_history: list[dict[str, object]] = field(default_factory=list)
    selected_layer: int = 0
    selected_head: int = 0
    selected_token_position: int = 0
    decoding_mode: str = "greedy"
    decoding_temperature: float = 1.0
    decoding_top_k: int = 5
    repetition_penalty: float = 1.0
    repetition_recent_window: int = 0
    block_immediate_repeat: bool = False
    no_repeat_bigram: bool = False

    def latest_stage_vectors(self) -> dict[str, np.ndarray]:
        """Return latest geometry stage vectors if available."""

        if not self.snapshot_history:
            return {}
        latest = self.snapshot_history[-1]
        if not isinstance(latest, dict):
            return {}
        geometry = latest.get("geometry", {})
        if not isinstance(geometry, dict):
            return {}
        stage_vectors = geometry.get("stage_vectors", {})
        if not isinstance(stage_vectors, dict):
            return {}
        return {
            str(name): np.asarray(value, dtype=np.float64)
            for name, value in stage_vectors.items()
            if isinstance(name, str)
        }

    def latest_tokens(self) -> list[str]:
        """Return latest token text list from snapshot geometry or decoder fallback."""

        if self.snapshot_history:
            latest = self.snapshot_history[-1]
            if isinstance(latest, dict):
                geometry = latest.get("geometry", {})
                if isinstance(geometry, dict):
                    tokens = geometry.get("tokens", [])
                    if isinstance(tokens, list):
                        return [str(token) for token in tokens]
        return self.model.vocabulary.decode(self.token_history)

    def build_latest_cluster_analysis(
        self,
        prompt_id: str,
        selected_stages: list[str] | None = None,
    ) -> dict[str, Any]:
        """Build shared-PCA cluster analysis from the latest session snapshot."""

        stage_vectors = self.latest_stage_vectors()
        if not stage_vectors:
            return {}
        tokens = self.latest_tokens()
        return build_prompt_cluster_analysis(
            prompt_id=prompt_id,
            tokens=tokens,
            stage_vectors=stage_vectors,
            selected_stages=selected_stages,
            selected_token_index=self.selected_token_position,
        )

    def start(self, input_text: str) -> None:
        """Initialize a session from input text and reset prior history."""

        self.input_text = input_text
        initial_tokens = self.model.tokenizer.tokenize(input_text)
        self.token_history = self.model.tokenizer.tokens_to_ids(initial_tokens)
        if len(self.token_history) == 0:
            self.token_history = [self.model.vocabulary.unk_id]

        self.generation_steps = []
        self.snapshot_history = []
        self.selected_layer = 0
        self.selected_head = 0
        self.selected_token_position = 0

    def generate(
        self,
        max_new_tokens: int,
        strategy: str = "greedy",
        temperature: float = 1.0,
        top_k: int = 5,
        repetition_penalty: float | None = None,
        recent_window: int | None = None,
        block_immediate_repeat: bool | None = None,
        no_repeat_bigram: bool | None = None,
        selected_layer: int | None = None,
        selected_head: int | None = None,
    ) -> dict[str, object]:
        """Run autoregressive generation and persist all step artifacts in session state."""

        if not self.token_history:
            self.start(self.input_text)

        result = self.model.generate_from_token_ids(
            token_ids=list(self.token_history),
            max_new_tokens=max_new_tokens,
            strategy=strategy or self.decoding_mode,
            temperature=temperature,
            top_k=top_k,
            repetition_penalty=self.repetition_penalty if repetition_penalty is None else repetition_penalty,
            recent_window=self.repetition_recent_window if recent_window is None else recent_window,
            block_immediate_repeat=self.block_immediate_repeat if block_immediate_repeat is None else block_immediate_repeat,
            no_repeat_bigram=self.no_repeat_bigram if no_repeat_bigram is None else no_repeat_bigram,
            input_text=self.input_text,
            initial_tokens=self.model.vocabulary.decode(self.token_history),
            selected_layer=self.selected_layer if selected_layer is None else selected_layer,
            selected_head=self.selected_head if selected_head is None else selected_head,
        )

        self.decoding_mode = strategy or self.decoding_mode
        self.decoding_temperature = float(temperature)
        self.decoding_top_k = int(top_k)
        if repetition_penalty is not None:
            self.repetition_penalty = float(repetition_penalty)
        if recent_window is not None:
            self.repetition_recent_window = int(recent_window)
        if block_immediate_repeat is not None:
            self.block_immediate_repeat = bool(block_immediate_repeat)
        if no_repeat_bigram is not None:
            self.no_repeat_bigram = bool(no_repeat_bigram)

        self.token_history = list(result["generated_token_ids"])
        self.generation_steps = list(result["generation_steps"])
        self.snapshot_history = [step["snapshot"] for step in self.generation_steps]

        return result

    def save_to_file(self, file_path: str) -> None:
        """Persist session state to disk as JSON."""

        payload = {
            "input_text": self.input_text,
            "token_history": list(self.token_history),
            "generation_steps": self._to_serializable(self.generation_steps),
            "snapshot_history": self._to_serializable(self.snapshot_history),
            "selected_layer": self.selected_layer,
            "selected_head": self.selected_head,
            "selected_token_position": self.selected_token_position,
            "decoding_mode": self.decoding_mode,
            "decoding_temperature": self.decoding_temperature,
            "decoding_top_k": self.decoding_top_k,
            "repetition_penalty": self.repetition_penalty,
            "repetition_recent_window": self.repetition_recent_window,
            "block_immediate_repeat": self.block_immediate_repeat,
            "no_repeat_bigram": self.no_repeat_bigram,
        }
        Path(file_path).write_text(json.dumps(payload, indent=2), encoding="utf-8")

    def load_from_file(self, file_path: str) -> None:
        """Load session state from disk."""

        data = json.loads(Path(file_path).read_text(encoding="utf-8"))
        self.input_text = str(data.get("input_text", ""))
        self.token_history = [int(value) for value in data.get("token_history", [])]
        self.generation_steps = list(self._normalize_snapshot_node(data.get("generation_steps", [])))
        self.snapshot_history = list(self._normalize_snapshot_node(data.get("snapshot_history", [])))
        self.selected_layer = int(data.get("selected_layer", 0))
        self.selected_head = int(data.get("selected_head", 0))
        self.selected_token_position = int(data.get("selected_token_position", 0))
        self.decoding_mode = str(data.get("decoding_mode", "greedy"))
        self.decoding_temperature = float(data.get("decoding_temperature", 1.0))
        self.decoding_top_k = int(data.get("decoding_top_k", 5))
        self.repetition_penalty = float(data.get("repetition_penalty", 1.0))
        self.repetition_recent_window = int(data.get("repetition_recent_window", 0))
        self.block_immediate_repeat = bool(data.get("block_immediate_repeat", False))
        self.no_repeat_bigram = bool(data.get("no_repeat_bigram", False))

    def export_latest_snapshot(self, output_path: str, format_name: str = "json") -> None:
        """Export latest snapshot to JSON or CSV."""

        if not self.snapshot_history:
            raise ValueError("No snapshots available to export")

        latest = self.snapshot_history[-1]
        normalized = format_name.lower().strip()
        if normalized == "json":
            self.model.export_snapshot_json(latest, output_path)
            return
        if normalized == "csv":
            self.model.export_snapshot_csv(latest, output_path)
            return
        raise ValueError("format_name must be 'json' or 'csv'")

    @staticmethod
    def _to_serializable(node: Any) -> Any:
        """Convert session payload into JSON-safe objects."""

        return TransformerModel._to_serializable(node)

    @staticmethod
    def _normalize_snapshot_node(node: Any) -> Any:
        """Normalize loaded snapshot/session payload into ndarray-backed structures."""

        if isinstance(node, dict):
            if "tensor" in node:
                tensor = np.asarray(node.get("tensor"), dtype=np.float64)
                description = str(node.get("description", "Loaded tensor snapshot."))
                equation = str(node.get("equation", ""))
                snapshot = make_tensor_snapshot(tensor=tensor, description=description, equation=equation)
                if "shape" in node:
                    raw_shape = node.get("shape")
                    if isinstance(raw_shape, (list, tuple)):
                        snapshot["shape"] = tuple(int(dim) for dim in raw_shape)
                if "dtype" in node:
                    snapshot["dtype"] = str(node.get("dtype"))
                return snapshot

            return {str(key): InferenceSession._normalize_snapshot_node(value) for key, value in node.items()}

        if isinstance(node, list):
            if InferenceSession._is_numeric_tensor_list(node):
                return np.asarray(node, dtype=np.float64)
            return [InferenceSession._normalize_snapshot_node(value) for value in node]

        return node

    @staticmethod
    def _is_numeric_tensor_list(value: list[Any]) -> bool:
        """Return True if list structure can be safely interpreted as numeric tensor data."""

        if not value:
            return True
        first = value[0]
        if isinstance(first, list):
            return all(isinstance(item, list) and InferenceSession._is_numeric_tensor_list(item) for item in value)
        return all(isinstance(item, (int, float)) for item in value)
