"""End-to-end toy transformer model for forward pass and autoregressive generation."""

from __future__ import annotations

from dataclasses import dataclass
import csv
import json
from pathlib import Path
from typing import Any, ClassVar

import numpy as np
import numpy.typing as npt

from core.decoder import Decoder
from core.embeddings import EmbeddingLayer
from core.geometry import cosine_similarity_matrix, euclidean_distance_matrix, pca_project_2d
from core.positional_encoding import SinusoidalPositionalEncoding
from core.projections import OutputProjection
from core.snapshots import TensorSnapshot, make_tensor_snapshot
from core.tokenizer import WhitespaceTokenizer
from core.transformer_block import TransformerBlock
from core.vocabulary import Vocabulary

Array = npt.NDArray[np.float64]
ModelSnapshot = dict[str, object]
GenerationStep = dict[str, object]


@dataclass
class TransformerModel:
    """Composable toy transformer model with configurable layers and heads."""

    MODEL_OUTPUT_COMPATIBILITY_ALIASES: ClassVar[dict[str, str]] = {
        "transformer_block": "transformer_layers.layer_0",
    }

    vocabulary: Vocabulary
    tokenizer: WhitespaceTokenizer
    embedding_dim: int = 16
    max_sequence_length: int = 128
    num_layers: int = 1
    num_heads: int = 1
    seed: int = 42

    def __post_init__(self) -> None:
        if self.embedding_dim <= 0:
            raise ValueError("embedding_dim must be positive")
        if self.max_sequence_length <= 0:
            raise ValueError("max_sequence_length must be positive")
        if self.num_layers <= 0:
            raise ValueError("num_layers must be positive")
        if self.num_heads <= 0:
            raise ValueError("num_heads must be positive")

        self.embeddings = EmbeddingLayer(
            vocab_size=self.vocabulary.size,
            embedding_dim=self.embedding_dim,
            seed=self.seed,
        )
        self.position_encoder = SinusoidalPositionalEncoding(
            max_positions=self.max_sequence_length,
            embedding_dim=self.embedding_dim,
        )
        self.transformer_blocks = [
            TransformerBlock(
                model_dim=self.embedding_dim,
                ffn_hidden_dim=self.embedding_dim * 2,
                num_heads=self.num_heads,
                seed=self.seed + 1 + layer_index,
            )
            for layer_index in range(self.num_layers)
        ]
        self.transformer_block = self.transformer_blocks[0]
        self.output_projection = OutputProjection(
            model_dim=self.embedding_dim,
            vocab_size=self.vocabulary.size,
            seed=self.seed + 2,
        )
        self.decoder = Decoder(seed=self.seed + 3)

    def forward_from_token_ids(
        self,
        token_ids: list[int],
        use_causal_mask: bool = True,
        selected_layer: int | None = None,
        selected_head: int | None = None,
    ) -> ModelSnapshot:
        """Run a full forward pass from token IDs and return rich snapshots.

        Args:
            token_ids: Token ID sequence.
            use_causal_mask: Whether causal mask is enabled for attention.
            selected_layer: Optional layer index used for selector-aware geometry extraction.
            selected_head: Optional head index used for selector-aware geometry extraction.

        Compatibility:
            Output key ``transformer_block`` is preserved as an alias to
            ``transformer_layers.layer_0`` for existing UI/export consumers.
        """

        if len(token_ids) == 0:
            raise ValueError("token_ids must contain at least one token")
        if len(token_ids) > self.max_sequence_length:
            raise ValueError("token sequence exceeds max_sequence_length")

        token_id_array = np.asarray(token_ids, dtype=np.int64)
        token_embeddings = self.embeddings.lookup(token_id_array)
        positional_vectors = self.position_encoder.generate(sequence_length=len(token_ids))
        hidden_states = token_embeddings + positional_vectors

        layer_snapshots: dict[str, object] = {}
        running_hidden = hidden_states
        for layer_index, block in enumerate(self.transformer_blocks):
            running_hidden, block_snapshot = block.compute_snapshot(
                running_hidden,
                use_causal_mask=use_causal_mask,
            )
            layer_snapshots[f"layer_{layer_index}"] = block_snapshot

        projection_snapshot = self.output_projection.compute_snapshot(running_hidden)
        logits = np.asarray(projection_snapshot["logits"]["tensor"], dtype=np.float64)
        probabilities = np.asarray(projection_snapshot["probabilities"]["tensor"], dtype=np.float64)

        hidden_cosine = cosine_similarity_matrix(running_hidden)
        hidden_pca = pca_project_2d(running_hidden)
        token_influence = self._token_influence_from_layers(layer_snapshots)
        geometry_snapshot = self._build_token_geometry_snapshot(
            token_ids=token_ids,
            token_embeddings=token_embeddings,
            embedding_plus_position=hidden_states,
            layer_snapshots=layer_snapshots,
            final_hidden_states=running_hidden,
            logits=logits,
            probabilities=probabilities,
            selected_layer=selected_layer,
            selected_head=selected_head,
        )

        return {
            "token_ids": list(token_ids),
            "token_embeddings": self._tensor_entry(
                token_embeddings,
                "Embedding lookup vectors for the token ID sequence.",
                equation="X_embed = Embedding[token_ids]",
            ),
            "positional_encoding": self._tensor_entry(
                positional_vectors,
                "Sinusoidal position vectors aligned to sequence length.",
                equation="PE(pos,2i)=sin(...), PE(pos,2i+1)=cos(...)",
            ),
            "input_hidden_states": self._tensor_entry(
                hidden_states,
                "Input hidden states: embeddings + positional encoding.",
                equation="H_0 = X_embed + PE",
            ),
            "transformer_layers": layer_snapshots,
            "transformer_block": layer_snapshots.get("layer_0", {}),
            "output_projection": projection_snapshot,
            "final_hidden_states": self._tensor_entry(
                running_hidden,
                "Final hidden states from the last transformer layer.",
                equation="H_L = TransformerLayers(H_0)",
            ),
            "hidden_state_cosine_similarity": self._tensor_entry(
                hidden_cosine,
                "Pairwise cosine similarity between token hidden states.",
                equation="cos(i,j)=h_i·h_j/(||h_i|| ||h_j||)",
            ),
            "hidden_state_pca_projection": self._tensor_entry(
                hidden_pca,
                "2D PCA projection of hidden states.",
                equation="PCA(H_L)= (H_L-mean(H_L))V_2",
            ),
            "token_influence_graph": self._tensor_entry(
                token_influence,
                "Average token-to-token influence from attention weights.",
                equation="influence = mean_layers(mean_heads(attention_weights))",
            ),
            "geometry": geometry_snapshot,
            "logits": self._tensor_entry(
                logits,
                "Vocabulary logits for each sequence position.",
                equation="logits = H_L * W_out",
            ),
            "probabilities": self._tensor_entry(
                probabilities,
                "Softmax token probabilities for each sequence position.",
                equation="probabilities = softmax(logits)",
            ),
        }

    def next_token_distribution(
        self,
        token_ids: list[int],
        use_causal_mask: bool = True,
        selected_layer: int | None = None,
        selected_head: int | None = None,
    ) -> dict[str, object]:
        """Return logits/probabilities for the final sequence position."""

        forward_snapshot = self.forward_from_token_ids(
            token_ids,
            use_causal_mask=use_causal_mask,
            selected_layer=selected_layer,
            selected_head=selected_head,
        )
        logits_matrix = np.asarray(forward_snapshot["logits"]["tensor"], dtype=np.float64)
        probabilities_matrix = np.asarray(forward_snapshot["probabilities"]["tensor"], dtype=np.float64)

        return {
            "forward_snapshot": forward_snapshot,
            "next_logits": logits_matrix[-1],
            "next_probabilities": probabilities_matrix[-1],
        }

    def generate(
        self,
        input_text: str,
        max_new_tokens: int = 5,
        strategy: str = "greedy",
        temperature: float = 1.0,
        top_k: int = 5,
        repetition_penalty: float = 1.0,
        recent_window: int = 0,
        block_immediate_repeat: bool = False,
        no_repeat_bigram: bool = False,
        selected_layer: int | None = None,
        selected_head: int | None = None,
    ) -> dict[str, object]:
        """Autoregressively generate token IDs while storing step snapshots."""

        if max_new_tokens < 0:
            raise ValueError("max_new_tokens must be non-negative")

        tokens = self.tokenizer.tokenize(input_text)
        token_ids = self.tokenizer.tokens_to_ids(tokens)

        if len(token_ids) == 0:
            token_ids = [self.vocabulary.unk_id]
            tokens = [self.vocabulary.lookup_token(self.vocabulary.unk_id)]

        return self.generate_from_token_ids(
            token_ids=token_ids,
            max_new_tokens=max_new_tokens,
            strategy=strategy,
            temperature=temperature,
            top_k=top_k,
            repetition_penalty=repetition_penalty,
            recent_window=recent_window,
            block_immediate_repeat=block_immediate_repeat,
            no_repeat_bigram=no_repeat_bigram,
            input_text=input_text,
            initial_tokens=tokens,
            selected_layer=selected_layer,
            selected_head=selected_head,
        )

    def generate_from_token_ids(
        self,
        token_ids: list[int],
        max_new_tokens: int = 5,
        strategy: str = "greedy",
        temperature: float = 1.0,
        top_k: int = 5,
        repetition_penalty: float = 1.0,
        recent_window: int = 0,
        block_immediate_repeat: bool = False,
        no_repeat_bigram: bool = False,
        input_text: str = "",
        initial_tokens: list[str] | None = None,
        selected_layer: int | None = None,
        selected_head: int | None = None,
    ) -> dict[str, object]:
        """Generate continuations from an existing token ID history."""

        if max_new_tokens < 0:
            raise ValueError("max_new_tokens must be non-negative")

        if len(token_ids) == 0:
            raise ValueError("token_ids must contain at least one token")

        if len(token_ids) > self.max_sequence_length:
            raise ValueError("token_ids length exceeds max_sequence_length")

        running_token_ids = list(token_ids)
        running_tokens = (
            list(initial_tokens)
            if initial_tokens is not None
            else self.vocabulary.decode(running_token_ids)
        )

        generation_steps: list[GenerationStep] = []

        for step_index in range(max_new_tokens):
            if len(running_token_ids) >= self.max_sequence_length:
                break

            distribution = self.next_token_distribution(
                running_token_ids,
                use_causal_mask=True,
                selected_layer=selected_layer,
                selected_head=selected_head,
            )
            next_logits = np.asarray(distribution["next_logits"], dtype=np.float64)
            raw_probabilities = np.asarray(distribution["next_probabilities"], dtype=np.float64)

            decode = self.decoder.select_token_with_diagnostics(
                logits=next_logits,
                token_history=running_token_ids,
                strategy=strategy,
                temperature=temperature,
                top_k=top_k,
                repetition_penalty=repetition_penalty,
                recent_window=recent_window,
                block_immediate_repeat=block_immediate_repeat,
                no_repeat_bigram=no_repeat_bigram,
            )
            next_token_id = int(decode["selected_token_id"])
            adjusted_logits = np.asarray(decode["adjusted_logits"], dtype=np.float64)
            adjusted_probabilities = np.asarray(decode["probabilities"], dtype=np.float64)
            next_token = self.vocabulary.lookup_token(next_token_id)

            candidate_ids = [int(token_id) for token_id in decode["top_candidate_token_ids"]]
            candidate_probs = [float(value) for value in decode["top_candidate_probabilities"]]
            top_candidates = [
                {
                    "token_id": token_id,
                    "token": self.vocabulary.lookup_token(token_id),
                    "probability": candidate_prob,
                }
                for token_id, candidate_prob in zip(candidate_ids, candidate_probs, strict=False)
            ]

            generation_steps.append(
                {
                    "step_index": step_index,
                    "input_token_ids": list(running_token_ids),
                    "next_token_id": int(next_token_id),
                    "next_token": next_token,
                    "next_logits": next_logits,
                    "next_probabilities": raw_probabilities,
                    "adjusted_logits": adjusted_logits,
                    "adjusted_probabilities": adjusted_probabilities,
                    "decoding_diagnostics": {
                        "raw_logits": np.asarray(decode["raw_logits"], dtype=np.float64),
                        "adjusted_logits": adjusted_logits,
                        "probabilities": adjusted_probabilities,
                        "entropy": float(decode["entropy"]),
                        "repetition_penalties_applied": list(decode["repetition_penalties_applied"]),
                        "blocked_token_ids": list(decode["blocked_token_ids"]),
                        "top_candidates": top_candidates,
                        "settings": dict(decode["settings"]),
                    },
                    "snapshot": distribution["forward_snapshot"],
                }
            )

            running_token_ids.append(int(next_token_id))
            running_tokens.append(next_token)

        return {
            "input_text": input_text,
            "initial_tokens": list(running_tokens[: len(token_ids)]),
            "generated_token_ids": running_token_ids,
            "generated_tokens": running_tokens,
            "generation_steps": generation_steps,
        }

    @staticmethod
    def _tensor_entry(tensor: Array, description: str, equation: str = "") -> TensorSnapshot:
        """Create a metadata entry for a tensor using shared schema."""

        return make_tensor_snapshot(tensor=tensor, description=description, equation=equation)

    def randomize_weights(self, seed: int | None = None) -> None:
        """Reinitialize model weights deterministically with an optional seed.

        Args:
            seed: Optional new base seed. When omitted, current seed is reused.
        """

        if seed is not None:
            self.seed = seed
        self.__post_init__()

    @staticmethod
    def export_snapshot_json(snapshot: dict[str, object], output_path: str) -> None:
        """Export a model snapshot to JSON with tensors converted to lists."""

        path = Path(output_path)
        serializable = TransformerModel._to_serializable(snapshot)
        path.write_text(json.dumps(serializable, indent=2), encoding="utf-8")

    @staticmethod
    def export_snapshot_csv(snapshot: dict[str, object], output_path: str) -> None:
        """Export flattened tensor values from a snapshot into CSV rows."""

        rows: list[tuple[str, int, float]] = []

        def collect(node: Any, prefix: str) -> None:
            if isinstance(node, dict):
                if "tensor" in node:
                    tensor = np.asarray(node["tensor"], dtype=np.float64).reshape(-1)
                    for index, value in enumerate(tensor):
                        rows.append((prefix, index, float(value)))
                    return
                for key, value in node.items():
                    child = f"{prefix}.{key}" if prefix else str(key)
                    collect(value, child)

        collect(snapshot, "")

        path = Path(output_path)
        with path.open("w", newline="", encoding="utf-8") as handle:
            writer = csv.writer(handle)
            writer.writerow(["stage", "flat_index", "value"])
            writer.writerows(rows)

    @staticmethod
    def _to_serializable(node: Any) -> Any:
        """Convert nested snapshot structures containing ndarrays to JSON-safe objects."""

        if isinstance(node, np.ndarray):
            return node.tolist()
        if isinstance(node, dict):
            return {str(key): TransformerModel._to_serializable(value) for key, value in node.items()}
        if isinstance(node, (list, tuple)):
            return [TransformerModel._to_serializable(value) for value in node]
        if isinstance(node, (np.integer, np.floating)):
            return node.item()
        return node

    @staticmethod
    def _token_influence_from_layers(layer_snapshots: dict[str, object]) -> Array:
        """Build token influence matrix by averaging attention weights across heads/layers."""

        collected: list[Array] = []
        for layer_snapshot in layer_snapshots.values():
            if not isinstance(layer_snapshot, dict):
                continue
            attention = layer_snapshot.get("attention")
            if not isinstance(attention, dict):
                continue
            heads = attention.get("heads", {})
            if isinstance(heads, dict) and heads:
                head_weights = []
                for head_snapshot in heads.values():
                    if isinstance(head_snapshot, dict) and "softmax_weights" in head_snapshot:
                        tensor = np.asarray(head_snapshot["softmax_weights"]["tensor"], dtype=np.float64)
                        head_weights.append(tensor)
                if head_weights:
                    collected.append(np.mean(np.stack(head_weights, axis=0), axis=0))
            elif "softmax_weights" in attention:
                collected.append(np.asarray(attention["softmax_weights"]["tensor"], dtype=np.float64))

        if not collected:
            return np.zeros((1, 1), dtype=np.float64)
        return np.mean(np.stack(collected, axis=0), axis=0)

    def _build_token_geometry_snapshot(
        self,
        token_ids: list[int],
        token_embeddings: Array,
        embedding_plus_position: Array,
        layer_snapshots: dict[str, object],
        final_hidden_states: Array,
        logits: Array,
        probabilities: Array,
        selected_layer: int | None,
        selected_head: int | None,
    ) -> dict[str, object]:
        """Build structured token geometry snapshot across major transformer stages."""

        if layer_snapshots:
            max_layer_index = max(len(layer_snapshots) - 1, 0)
            normalized_layer = min(max(selected_layer or 0, 0), max_layer_index)
        else:
            normalized_layer = 0

        selected_layer_key = f"layer_{normalized_layer}"
        selected_layer_snapshot = layer_snapshots.get(selected_layer_key, {}) if layer_snapshots else {}
        attention = selected_layer_snapshot.get("attention", {}) if isinstance(selected_layer_snapshot, dict) else {}
        heads = attention.get("heads", {}) if isinstance(attention, dict) else {}
        if isinstance(heads, dict) and heads:
            max_head_index = max(len(heads) - 1, 0)
            normalized_head = min(max(selected_head or 0, 0), max_head_index)
            head_snapshot = heads.get(f"head_{normalized_head}", {})
        else:
            normalized_head = 0
            head_snapshot = {}

        q_matrix = np.asarray(head_snapshot.get("Q", {}).get("tensor", np.zeros((len(token_ids), 1), dtype=np.float64)), dtype=np.float64)
        k_matrix = np.asarray(head_snapshot.get("K", {}).get("tensor", np.zeros((len(token_ids), 1), dtype=np.float64)), dtype=np.float64)
        v_matrix = np.asarray(head_snapshot.get("V", {}).get("tensor", np.zeros((len(token_ids), 1), dtype=np.float64)), dtype=np.float64)
        attention_output = np.asarray(attention.get("weighted_value_result", {}).get("tensor", np.zeros_like(embedding_plus_position)), dtype=np.float64)
        post_attention_residual = np.asarray(selected_layer_snapshot.get("first_residual", {}).get("tensor", np.zeros_like(embedding_plus_position)), dtype=np.float64)
        post_attention_layernorm = np.asarray(selected_layer_snapshot.get("first_layernorm", {}).get("output", {}).get("tensor", np.zeros_like(embedding_plus_position)), dtype=np.float64)
        feedforward_hidden = np.asarray(selected_layer_snapshot.get("feed_forward", {}).get("relu", {}).get("tensor", np.zeros((len(token_ids), 1), dtype=np.float64)), dtype=np.float64)
        feedforward_output = np.asarray(selected_layer_snapshot.get("feed_forward", {}).get("output", {}).get("tensor", np.zeros_like(embedding_plus_position)), dtype=np.float64)
        post_ffn_residual = np.asarray(selected_layer_snapshot.get("second_residual", {}).get("tensor", np.zeros_like(embedding_plus_position)), dtype=np.float64)
        post_ffn_layernorm = np.asarray(selected_layer_snapshot.get("second_layernorm", {}).get("output", {}).get("tensor", final_hidden_states), dtype=np.float64)

        stage_vectors: dict[str, Array] = {
            "embedding": token_embeddings,
            "embedding_plus_positional": embedding_plus_position,
            "Q_projection": q_matrix,
            "K_projection": k_matrix,
            "V_projection": v_matrix,
            "attention_output": attention_output,
            "post_attention_residual": post_attention_residual,
            "post_attention_layer_norm": post_attention_layernorm,
            "feed_forward_hidden_activation": feedforward_hidden,
            "feed_forward_output": feedforward_output,
            "post_ffn_residual": post_ffn_residual,
            "post_ffn_layer_norm_final": post_ffn_layernorm,
        }

        stage_names = list(stage_vectors.keys())
        pca_by_stage: dict[str, Array] = {}
        cosine_by_stage: dict[str, Array] = {}
        euclidean_by_stage: dict[str, Array] = {}

        for stage_name, vectors in stage_vectors.items():
            if vectors.ndim == 1:
                vectors_2d = vectors[np.newaxis, :]
            else:
                vectors_2d = vectors
            pca_by_stage[stage_name] = pca_project_2d(vectors_2d)
            cosine_by_stage[stage_name] = cosine_similarity_matrix(vectors_2d)
            euclidean_by_stage[stage_name] = euclidean_distance_matrix(vectors_2d)

        token_texts = self.vocabulary.decode(token_ids)
        per_token: dict[str, dict[str, list[float]]] = {}
        for token_index, token_text in enumerate(token_texts):
            key = f"{token_index}:{token_text}"
            per_token[key] = {}
            for stage_name, vectors in stage_vectors.items():
                vec = vectors[token_index] if vectors.ndim == 2 and token_index < vectors.shape[0] else vectors.reshape(-1)
                per_token[key][stage_name] = np.asarray(vec, dtype=np.float64).tolist()

        next_logits = logits[-1]
        next_probabilities = probabilities[-1]
        top_k = min(10, next_probabilities.shape[0])
        top_indices = np.argsort(next_probabilities)[-top_k:][::-1]
        output_vectors = self.output_projection.w_out.T
        top_candidates = [
            {
                "token_id": int(index),
                "token": self.vocabulary.lookup_token(int(index)),
                "logit": float(next_logits[index]),
                "probability": float(next_probabilities[index]),
                "output_vector": np.asarray(output_vectors[index], dtype=np.float64).tolist(),
            }
            for index in top_indices
        ]

        projection_comparison = {
            "hidden": pca_by_stage["post_ffn_layer_norm_final"],
            "Q": pca_by_stage["Q_projection"],
            "K": pca_by_stage["K_projection"],
            "V": pca_by_stage["V_projection"],
        }

        return {
            "token_ids": list(token_ids),
            "tokens": token_texts,
            "stage_names": stage_names,
            "stage_vectors": {name: vectors for name, vectors in stage_vectors.items()},
            "per_token_stage_vectors": per_token,
            "pca_by_stage": pca_by_stage,
            "cosine_similarity_by_stage": cosine_by_stage,
            "euclidean_distance_by_stage": euclidean_by_stage,
            "projection_comparison": projection_comparison,
            "selected_layer": normalized_layer,
            "selected_head": normalized_head,
            "output_geometry": {
                "final_token_state": np.asarray(final_hidden_states[-1], dtype=np.float64),
                "top_candidates": top_candidates,
            },
        }
