"""Configuration objects for the transformer visualizer Phase 1 modules."""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class ModelConfig:
    """Immutable configuration for foundational preprocessing and embedding steps.

    Attributes:
        vocab_size: Number of entries in the active vocabulary.
        embedding_dim: Width of each token embedding vector.
        max_sequence_length: Maximum supported sequence length.
        random_seed: Seed used for deterministic NumPy initialization.
        unk_token: Token used when an input token is out of vocabulary.
        pad_token: Optional token used for padding in later phases.
    """

    vocab_size: int
    embedding_dim: int = 16
    max_sequence_length: int = 128
    random_seed: int = 42
    unk_token: str = "<UNK>"
    pad_token: str = "<PAD>"
