"""Tests for Phase 4 model output projection, decoding, and session generation."""

from __future__ import annotations

import numpy as np

from app.state_store import SessionStateStore
from core.decoder import Decoder
from core.model import TransformerModel
from core.projections import OutputProjection
from core.tokenizer import WhitespaceTokenizer
from core.vocabulary import Vocabulary


def _build_model(seed: int = 11) -> TransformerModel:
    vocabulary = Vocabulary()
    tokenizer = WhitespaceTokenizer(vocabulary=vocabulary)
    return TransformerModel(
        vocabulary=vocabulary,
        tokenizer=tokenizer,
        embedding_dim=8,
        max_sequence_length=32,
        seed=seed,
    )


def test_output_projection_produces_logits_and_probabilities() -> None:
    """Output projection should return expected tensor shapes and normalized probs."""

    projection = OutputProjection(model_dim=6, vocab_size=10, seed=2)
    hidden_states = np.ones((4, 6), dtype=np.float64)

    snapshot = projection.compute_snapshot(hidden_states)
    logits = snapshot["logits"]["tensor"]
    probabilities = snapshot["probabilities"]["tensor"]

    assert logits.shape == (4, 10)
    assert probabilities.shape == (4, 10)
    assert np.allclose(np.sum(probabilities, axis=-1), np.ones(4))


def test_decoder_strategies_return_valid_token_ids() -> None:
    """Greedy, temperature, and top-k decoding should produce valid index outputs."""

    decoder = Decoder(seed=123)
    probabilities = np.array([0.1, 0.2, 0.6, 0.1], dtype=np.float64)
    logits = np.log(probabilities + 1e-12)

    greedy_id = decoder.greedy_decode(probabilities)
    temp_id = decoder.temperature_sample(logits, temperature=0.8)
    top_k_id = decoder.top_k_sample(logits, k=2, temperature=1.0)

    assert greedy_id == 2
    assert 0 <= temp_id < 4
    assert top_k_id in {1, 2}


def test_model_forward_and_generation_snapshots() -> None:
    """Model should provide forward snapshots and per-step generation snapshots."""

    model = _build_model(seed=21)
    token_ids = model.tokenizer.text_to_ids("hello world")

    forward_snapshot = model.forward_from_token_ids(token_ids)
    assert "transformer_block" in forward_snapshot
    assert "output_projection" in forward_snapshot

    logits = forward_snapshot["logits"]["tensor"]
    probs = forward_snapshot["probabilities"]["tensor"]
    assert logits.shape[0] == len(token_ids)
    assert probs.shape[0] == len(token_ids)

    generation_result = model.generate(
        input_text="hello world",
        max_new_tokens=3,
        strategy="greedy",
    )

    assert len(generation_result["generation_steps"]) == 3
    assert len(generation_result["generated_token_ids"]) == len(generation_result["initial_tokens"]) + 3

    for step in generation_result["generation_steps"]:
        assert "snapshot" in step
        assert "next_probabilities" in step
        assert step["next_probabilities"].ndim == 1


def test_session_state_store_tracks_session_histories() -> None:
    """Session store should create/retrieve sessions and persist generation history."""

    model = _build_model(seed=31)
    store = SessionStateStore()

    session_id, session = store.create_session(model=model, input_text="this is simple")
    assert session_id in store.list_session_ids()
    assert store.get_session(session_id) is session

    result = session.generate(max_new_tokens=2, strategy="greedy")

    assert len(result["generation_steps"]) == 2
    assert len(session.generation_steps) == 2
    assert len(session.snapshot_history) == 2
    assert len(session.token_history) >= 2

    store.remove_session(session_id)
    assert session_id not in store.list_session_ids()


def test_repetition_penalty_reduces_repeated_selection_frequency() -> None:
    """Repetition penalty should reduce repeated-token selection frequency under sampling."""

    logits = np.asarray([2.0, 1.9, 0.1], dtype=np.float64)
    history = [0, 0, 0]

    decoder_no_penalty = Decoder(seed=321)
    no_penalty_count = 0
    for _ in range(300):
        result = decoder_no_penalty.select_token_with_diagnostics(
            logits=logits,
            token_history=history,
            strategy="temperature",
            temperature=1.0,
            repetition_penalty=1.0,
            recent_window=3,
        )
        if result["selected_token_id"] == 0:
            no_penalty_count += 1

    decoder_with_penalty = Decoder(seed=321)
    with_penalty_count = 0
    for _ in range(300):
        result = decoder_with_penalty.select_token_with_diagnostics(
            logits=logits,
            token_history=history,
            strategy="temperature",
            temperature=1.0,
            repetition_penalty=2.0,
            recent_window=3,
        )
        if result["selected_token_id"] == 0:
            with_penalty_count += 1

    assert with_penalty_count < no_penalty_count


def test_immediate_repeat_blocking_prevents_same_token_loop() -> None:
    """Immediate-repeat blocking should forbid selecting the exact previous token."""

    decoder = Decoder(seed=91)
    logits = np.asarray([0.1, 0.2, 5.0], dtype=np.float64)
    history = [1, 2]

    result = decoder.select_token_with_diagnostics(
        logits=logits,
        token_history=history,
        strategy="greedy",
        block_immediate_repeat=True,
    )

    assert result["selected_token_id"] != 2
    assert 2 in result["blocked_token_ids"]


def test_no_repeat_bigram_blocks_seen_bigram_continuation() -> None:
    """No-repeat bigram mode should block continuations that recreate an existing bigram."""

    decoder = Decoder(seed=92)
    logits = np.asarray([0.1, 0.2, 6.0, 3.0], dtype=np.float64)
    history = [1, 2, 1]

    result = decoder.select_token_with_diagnostics(
        logits=logits,
        token_history=history,
        strategy="greedy",
        no_repeat_bigram=True,
    )

    assert result["selected_token_id"] != 2
    assert 2 in result["blocked_token_ids"]


def test_generation_step_emits_decoding_diagnostics() -> None:
    """Generation steps should include structured decoding diagnostics."""

    model = _build_model(seed=77)
    result = model.generate(
        input_text="hello world",
        max_new_tokens=1,
        strategy="top_k",
        temperature=0.9,
        top_k=4,
        repetition_penalty=1.3,
        recent_window=4,
        block_immediate_repeat=True,
        no_repeat_bigram=True,
    )

    step = result["generation_steps"][0]
    diagnostics = step["decoding_diagnostics"]
    required = {
        "raw_logits",
        "adjusted_logits",
        "probabilities",
        "top_candidates",
        "entropy",
        "repetition_penalties_applied",
        "blocked_token_ids",
        "settings",
    }
    assert required.issubset(set(diagnostics.keys()))
    assert np.asarray(diagnostics["raw_logits"]).ndim == 1
    assert np.asarray(diagnostics["adjusted_logits"]).ndim == 1
    assert np.asarray(diagnostics["probabilities"]).ndim == 1
