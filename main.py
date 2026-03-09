"""Entry points for smoke test and desktop UI."""

from __future__ import annotations

import argparse

from core.config import ModelConfig
from core.embeddings import EmbeddingLayer
from core.positional_encoding import SinusoidalPositionalEncoding
from core.tokenizer import WhitespaceTokenizer
from core.vocabulary import Vocabulary


def run_smoke_test() -> None:
    """Execute the minimal Phase 1 preprocessing and embedding flow."""

    demo_sentence = "Hello world this is a simple transformer test"

    vocabulary = Vocabulary()
    tokenizer = WhitespaceTokenizer(vocabulary=vocabulary)

    tokens = tokenizer.tokenize(demo_sentence)
    token_ids = tokenizer.tokens_to_ids(tokens)

    config = ModelConfig(
        vocab_size=vocabulary.size,
        embedding_dim=16,
        max_sequence_length=64,
        random_seed=7,
    )

    embedding_layer = EmbeddingLayer(
        vocab_size=config.vocab_size,
        embedding_dim=config.embedding_dim,
        seed=config.random_seed,
    )
    embeddings = embedding_layer.lookup(token_ids)

    position_encoder = SinusoidalPositionalEncoding(
        max_positions=config.max_sequence_length,
        embedding_dim=config.embedding_dim,
    )
    positional_vectors = position_encoder.generate(sequence_length=len(token_ids))

    combined_hidden = embeddings + positional_vectors

    print("=== Phase 1 Smoke Test ===")
    print(f"Input text: {demo_sentence}")
    print(f"Tokens: {tokens}")
    print(f"Token IDs: {token_ids}")
    print(f"Embeddings shape: {embeddings.shape}")
    print(f"Positional encoding shape: {positional_vectors.shape}")
    print(f"Combined hidden states shape: {combined_hidden.shape}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Transformer visualizer launcher")
    parser.add_argument(
        "--ui",
        action="store_true",
        help="Launch the PySide6 desktop UI.",
    )
    parser.add_argument(
        "--smoke-test",
        action="store_true",
        help="Run console smoke test.",
    )
    args = parser.parse_args()

    if args.ui:
        from ui.main_window import run as run_ui

        run_ui()
    else:
        run_smoke_test()
