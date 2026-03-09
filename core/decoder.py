"""Token selection strategies for next-token decoding."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
import numpy.typing as npt

from core.linalg import softmax

Array = npt.NDArray[np.float64]


@dataclass
class Decoder:
    """Decoder implementing greedy, temperature, and top-k sampling."""

    seed: int = 42
    default_temperature: float = 1.0
    default_top_k: int = 5
    default_repetition_penalty: float = 1.0
    default_recent_window: int = 0
    default_block_immediate_repeat: bool = False
    default_no_repeat_bigram: bool = False

    def __post_init__(self) -> None:
        self._rng = np.random.default_rng(self.seed)

    def greedy_decode(self, probabilities: Array) -> int:
        """Select the token with maximum probability."""

        probs = self._validate_probabilities(probabilities)
        return int(np.argmax(probs))

    def temperature_sample(self, logits: Array, temperature: float = 1.0) -> int:
        """Sample from softmax(logits / temperature)."""

        if temperature <= 0.0:
            raise ValueError("temperature must be positive")

        logits_1d = self._validate_vector(logits, "logits")
        scaled_logits = logits_1d / temperature
        probabilities = softmax(scaled_logits[np.newaxis, :], axis=-1)[0]
        return self._sample_from_probabilities(probabilities)

    def top_k_sample(self, logits: Array, k: int, temperature: float = 1.0) -> int:
        """Sample a token from the top-k logits, optionally temperature-scaled."""

        if k <= 0:
            raise ValueError("k must be positive")
        if temperature <= 0.0:
            raise ValueError("temperature must be positive")

        logits_1d = self._validate_vector(logits, "logits")
        vocab_size = logits_1d.shape[0]
        effective_k = min(k, vocab_size)

        top_indices = np.argpartition(logits_1d, -effective_k)[-effective_k:]
        top_logits = logits_1d[top_indices] / temperature

        top_probabilities = softmax(top_logits[np.newaxis, :], axis=-1)[0]
        selected_index_in_top = int(self._rng.choice(np.arange(effective_k), p=top_probabilities))
        return int(top_indices[selected_index_in_top])

    def select_token(
        self,
        logits: Array,
        token_history: list[int] | None = None,
        strategy: str = "greedy",
        temperature: float | None = None,
        top_k: int | None = None,
        repetition_penalty: float | None = None,
        recent_window: int | None = None,
        block_immediate_repeat: bool | None = None,
        no_repeat_bigram: bool | None = None,
    ) -> int:
        """Backward-compatible token selection API returning only token id."""

        diagnostics = self.select_token_with_diagnostics(
            logits=logits,
            token_history=token_history or [],
            strategy=strategy,
            temperature=temperature,
            top_k=top_k,
            repetition_penalty=repetition_penalty,
            recent_window=recent_window,
            block_immediate_repeat=block_immediate_repeat,
            no_repeat_bigram=no_repeat_bigram,
        )
        return int(diagnostics["selected_token_id"])

    def select_token_with_diagnostics(
        self,
        logits: Array,
        token_history: list[int],
        strategy: str = "greedy",
        temperature: float | None = None,
        top_k: int | None = None,
        repetition_penalty: float | None = None,
        recent_window: int | None = None,
        block_immediate_repeat: bool | None = None,
        no_repeat_bigram: bool | None = None,
    ) -> dict[str, Any]:
        """Select next token according to strategy with repetition controls and diagnostics."""

        logits_1d = self._validate_vector(logits, "logits")

        resolved_temperature = self.default_temperature if temperature is None else float(temperature)
        resolved_top_k = self.default_top_k if top_k is None else int(top_k)
        resolved_penalty = self.default_repetition_penalty if repetition_penalty is None else float(repetition_penalty)
        resolved_recent_window = self.default_recent_window if recent_window is None else int(recent_window)
        resolved_immediate_repeat = self.default_block_immediate_repeat if block_immediate_repeat is None else bool(block_immediate_repeat)
        resolved_no_repeat_bigram = self.default_no_repeat_bigram if no_repeat_bigram is None else bool(no_repeat_bigram)

        adjusted_logits = np.array(logits_1d, copy=True)
        penalty_events: list[dict[str, Any]] = []
        blocked_tokens: set[int] = set()

        if resolved_penalty > 1.0 and resolved_recent_window > 0 and token_history:
            recent_ids = token_history[-resolved_recent_window:]
            counts: dict[int, int] = {}
            for token_id in recent_ids:
                counts[int(token_id)] = counts.get(int(token_id), 0) + 1
            log_penalty = float(np.log(resolved_penalty))
            for token_id, count in counts.items():
                if 0 <= token_id < adjusted_logits.shape[0]:
                    adjusted_logits[token_id] -= log_penalty * count
                    penalty_events.append(
                        {
                            "token_id": token_id,
                            "count": count,
                            "penalty": resolved_penalty,
                        }
                    )

        if resolved_immediate_repeat and token_history:
            previous_token = int(token_history[-1])
            if 0 <= previous_token < adjusted_logits.shape[0]:
                adjusted_logits[previous_token] = -1e9
                blocked_tokens.add(previous_token)

        if resolved_no_repeat_bigram:
            blocked_bigram = self._blocked_tokens_for_ngram(token_history=token_history, ngram_size=2)
            for token_id in blocked_bigram:
                if 0 <= token_id < adjusted_logits.shape[0]:
                    adjusted_logits[token_id] = -1e9
                    blocked_tokens.add(token_id)

        strategy_normalized = strategy.lower().strip()
        adjusted_probabilities = self._probabilities_from_logits(adjusted_logits, temperature=resolved_temperature)
        if strategy_normalized == "greedy":
            selected_token_id = self.greedy_decode(adjusted_probabilities)
        elif strategy_normalized in {"temperature", "temperature_sampling"}:
            selected_token_id = self._sample_from_probabilities(adjusted_probabilities)
        elif strategy_normalized in {"top_k", "top-k", "topk"}:
            selected_token_id = self._sample_top_k_from_probabilities(adjusted_probabilities, k=resolved_top_k)
        else:
            raise ValueError(f"Unknown decoding strategy: {strategy}")

        top_k_effective = min(max(resolved_top_k, 1), adjusted_probabilities.shape[0])
        top_indices = np.argsort(adjusted_probabilities)[-top_k_effective:][::-1]
        entropy = -np.sum(adjusted_probabilities * np.log(np.maximum(adjusted_probabilities, 1e-12)))

        return {
            "selected_token_id": int(selected_token_id),
            "raw_logits": logits_1d,
            "adjusted_logits": adjusted_logits,
            "probabilities": adjusted_probabilities,
            "entropy": float(entropy),
            "top_candidate_token_ids": [int(index) for index in top_indices],
            "top_candidate_probabilities": [float(adjusted_probabilities[index]) for index in top_indices],
            "repetition_penalties_applied": penalty_events,
            "blocked_token_ids": sorted(blocked_tokens),
            "settings": {
                "strategy": strategy_normalized,
                "temperature": resolved_temperature,
                "top_k": resolved_top_k,
                "repetition_penalty": resolved_penalty,
                "recent_window": resolved_recent_window,
                "block_immediate_repeat": resolved_immediate_repeat,
                "no_repeat_bigram": resolved_no_repeat_bigram,
            },
        }

    def _probabilities_from_logits(self, logits: Array, temperature: float) -> Array:
        """Convert logits to a probability vector with temperature scaling."""

        if temperature <= 0.0:
            raise ValueError("temperature must be positive")
        logits_1d = self._validate_vector(logits, "logits")
        scaled_logits = logits_1d / temperature
        probabilities = softmax(scaled_logits[np.newaxis, :], axis=-1)[0]
        return self._validate_probabilities(probabilities)

    def _sample_top_k_from_probabilities(self, probabilities: Array, k: int) -> int:
        """Sample from top-k entries of a probability vector."""

        if k <= 0:
            raise ValueError("k must be positive")

        probs = self._validate_probabilities(probabilities)
        effective_k = min(k, probs.shape[0])
        top_indices = np.argpartition(probs, -effective_k)[-effective_k:]
        top_probs = probs[top_indices]
        top_probs = top_probs / np.sum(top_probs)
        selected_index_in_top = int(self._rng.choice(np.arange(effective_k), p=top_probs))
        return int(top_indices[selected_index_in_top])

    @staticmethod
    def _blocked_tokens_for_ngram(token_history: list[int], ngram_size: int) -> set[int]:
        """Return blocked continuation tokens for the current n-gram prefix."""

        if ngram_size < 2:
            return set()
        if len(token_history) < ngram_size - 1:
            return set()

        prefix = tuple(int(token_id) for token_id in token_history[-(ngram_size - 1):])
        blocked: set[int] = set()
        limit = len(token_history) - ngram_size + 1
        for start in range(max(limit, 0)):
            ngram = tuple(int(token_id) for token_id in token_history[start : start + ngram_size])
            if ngram[:-1] == prefix:
                blocked.add(ngram[-1])
        return blocked

    def _sample_from_probabilities(self, probabilities: Array) -> int:
        """Sample one index from a probability vector."""

        probs = self._validate_probabilities(probabilities)
        return int(self._rng.choice(np.arange(probs.shape[0]), p=probs))

    @staticmethod
    def _validate_probabilities(probabilities: Array) -> Array:
        """Validate and normalize a probability vector if needed."""

        probs = Decoder._validate_vector(probabilities, "probabilities")
        if np.any(probs < 0.0):
            raise ValueError("probabilities must be non-negative")

        total = float(np.sum(probs))
        if total <= 0.0:
            raise ValueError("probabilities must sum to a positive value")

        if not np.isclose(total, 1.0):
            probs = probs / total
        return probs

    @staticmethod
    def _validate_vector(values: Array, name: str) -> Array:
        """Ensure a provided tensor is a one-dimensional float64 vector."""

        vector = np.asarray(values, dtype=np.float64)
        if vector.ndim != 1:
            raise ValueError(f"{name} must be a 1D vector")
        return vector
