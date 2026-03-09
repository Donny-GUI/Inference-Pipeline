"""Advanced debugging feature tests for multi-head/layer, exports, and session persistence."""

from __future__ import annotations

from pathlib import Path

import numpy as np

from app.controller import AppController
from app.session import InferenceSession
from core.model import TransformerModel
from core.tokenizer import WhitespaceTokenizer
from core.vocabulary import Vocabulary


def _build_model(seed: int = 55) -> TransformerModel:
    vocabulary = Vocabulary()
    tokenizer = WhitespaceTokenizer(vocabulary=vocabulary)
    return TransformerModel(
        vocabulary=vocabulary,
        tokenizer=tokenizer,
        embedding_dim=8,
        max_sequence_length=32,
        num_layers=2,
        num_heads=2,
        seed=seed,
    )


def test_multi_layer_multi_head_snapshots() -> None:
    """Model snapshot should include multi-layer and multi-head debug tensors."""

    model = _build_model(seed=56)
    token_ids = model.tokenizer.text_to_ids("hello world this")
    snapshot = model.forward_from_token_ids(token_ids)

    layers = snapshot["transformer_layers"]
    assert "layer_0" in layers
    assert "layer_1" in layers

    head_similarity = layers["layer_0"]["attention"]["head_output_cosine_similarity"]["tensor"]
    assert head_similarity.shape == (2, 2)

    influence = snapshot["token_influence_graph"]["tensor"]
    cosine = snapshot["hidden_state_cosine_similarity"]["tensor"]
    pca = snapshot["hidden_state_pca_projection"]["tensor"]

    assert influence.shape[0] == len(token_ids)
    assert influence.shape[1] == len(token_ids)
    assert cosine.shape == (len(token_ids), len(token_ids))
    assert pca.shape == (len(token_ids), 2)


def test_session_save_load_and_export(tmp_path: Path) -> None:
    """Session should support save/load and JSON/CSV snapshot export."""

    model = _build_model(seed=57)
    session = InferenceSession(model=model)
    session.start("hello world")
    session.generate(max_new_tokens=2, strategy="greedy")

    session_file = tmp_path / "session.json"
    session.save_to_file(str(session_file))
    assert session_file.exists()

    reloaded = InferenceSession(model=model)
    reloaded.load_from_file(str(session_file))
    assert reloaded.token_history == session.token_history
    assert len(reloaded.generation_steps) == len(session.generation_steps)
    assert isinstance(reloaded.generation_steps[0]["next_logits"], np.ndarray)
    assert isinstance(reloaded.generation_steps[0]["next_probabilities"], np.ndarray)

    loaded_snapshot = reloaded.snapshot_history[0]
    token_embeddings_entry = loaded_snapshot["token_embeddings"]
    assert isinstance(token_embeddings_entry["tensor"], np.ndarray)
    assert isinstance(token_embeddings_entry["shape"], tuple)
    assert isinstance(token_embeddings_entry["dtype"], str)

    geometry = loaded_snapshot["geometry"]
    stage_vectors = geometry["stage_vectors"]
    assert isinstance(stage_vectors["embedding"], np.ndarray)
    assert isinstance(geometry["pca_by_stage"]["embedding"], np.ndarray)

    json_path = tmp_path / "snapshot.json"
    csv_path = tmp_path / "snapshot.csv"
    session.export_latest_snapshot(str(json_path), format_name="json")
    session.export_latest_snapshot(str(csv_path), format_name="csv")
    assert json_path.exists()
    assert csv_path.exists()


def test_randomize_weights_changes_projection() -> None:
    """Randomizing weights should alter deterministic projection matrices."""

    model = _build_model(seed=58)
    before = model.output_projection.w_out.copy()
    model.randomize_weights(seed=222)
    after = model.output_projection.w_out
    assert not np.allclose(before, after)


def test_fixed_seed_deterministic_forward_snapshot() -> None:
    """Two models with the same seed should produce identical forward outputs."""

    model_a = _build_model(seed=777)
    model_b = _build_model(seed=777)
    token_ids = model_a.tokenizer.text_to_ids("hello world this")

    snapshot_a = model_a.forward_from_token_ids(token_ids)
    snapshot_b = model_b.forward_from_token_ids(token_ids)

    assert np.allclose(snapshot_a["final_hidden_states"]["tensor"], snapshot_b["final_hidden_states"]["tensor"])
    assert np.allclose(snapshot_a["logits"]["tensor"], snapshot_b["logits"]["tensor"])


def test_geometry_snapshot_contains_required_stage_vectors() -> None:
    """Geometry snapshot should expose per-token vectors for all major requested stages."""

    model = _build_model(seed=778)
    token_ids = model.tokenizer.text_to_ids("hello world this")
    snapshot = model.forward_from_token_ids(token_ids)

    geometry = snapshot["geometry"]
    required_stage_names = {
        "embedding",
        "embedding_plus_positional",
        "Q_projection",
        "K_projection",
        "V_projection",
        "attention_output",
        "post_attention_residual",
        "post_attention_layer_norm",
        "feed_forward_hidden_activation",
        "feed_forward_output",
        "post_ffn_residual",
        "post_ffn_layer_norm_final",
    }

    stage_names = set(geometry["stage_names"])
    assert required_stage_names.issubset(stage_names)

    per_token = geometry["per_token_stage_vectors"]
    assert len(per_token) == len(token_ids)
    first_token_key = next(iter(per_token.keys()))
    assert required_stage_names.issubset(set(per_token[first_token_key].keys()))

    projection = geometry["projection_comparison"]
    assert {"hidden", "Q", "K", "V"}.issubset(set(projection.keys()))

    output_geometry = geometry["output_geometry"]
    assert "final_token_state" in output_geometry
    assert "top_candidates" in output_geometry
    assert len(output_geometry["top_candidates"]) > 0


def test_selector_aware_geometry_uses_selected_layer() -> None:
    """Geometry hidden-space source should follow selected layer context."""

    model = _build_model(seed=880)
    token_ids = model.tokenizer.text_to_ids("hello world this")

    snapshot_layer0 = model.forward_from_token_ids(token_ids, selected_layer=0, selected_head=0)
    snapshot_layer1 = model.forward_from_token_ids(token_ids, selected_layer=1, selected_head=0)

    geometry0 = snapshot_layer0["geometry"]
    geometry1 = snapshot_layer1["geometry"]

    assert geometry0["selected_layer"] == 0
    assert geometry1["selected_layer"] == 1

    expected_hidden_l0 = snapshot_layer0["transformer_layers"]["layer_0"]["final_hidden_state"]["tensor"]
    expected_hidden_l1 = snapshot_layer1["transformer_layers"]["layer_1"]["final_hidden_state"]["tensor"]

    observed_hidden_l0 = geometry0["stage_vectors"]["post_ffn_layer_norm_final"]
    observed_hidden_l1 = geometry1["stage_vectors"]["post_ffn_layer_norm_final"]

    assert np.allclose(observed_hidden_l0, expected_hidden_l0)
    assert np.allclose(observed_hidden_l1, expected_hidden_l1)
    assert not np.allclose(observed_hidden_l0, observed_hidden_l1)


def test_selector_aware_geometry_uses_selected_head_for_qkv() -> None:
    """Geometry Q/K/V source should follow selected head context."""

    model = _build_model(seed=881)
    token_ids = model.tokenizer.text_to_ids("hello world this")

    snapshot_head0 = model.forward_from_token_ids(token_ids, selected_layer=0, selected_head=0)
    snapshot_head1 = model.forward_from_token_ids(token_ids, selected_layer=0, selected_head=1)

    geometry0 = snapshot_head0["geometry"]
    geometry1 = snapshot_head1["geometry"]
    assert geometry0["selected_head"] == 0
    assert geometry1["selected_head"] == 1

    layer0_head0 = snapshot_head0["transformer_layers"]["layer_0"]["attention"]["heads"]["head_0"]
    layer0_head1 = snapshot_head1["transformer_layers"]["layer_0"]["attention"]["heads"]["head_1"]

    assert np.allclose(geometry0["stage_vectors"]["Q_projection"], layer0_head0["Q"]["tensor"])
    assert np.allclose(geometry1["stage_vectors"]["Q_projection"], layer0_head1["Q"]["tensor"])
    assert np.allclose(geometry0["stage_vectors"]["K_projection"], layer0_head0["K"]["tensor"])
    assert np.allclose(geometry1["stage_vectors"]["K_projection"], layer0_head1["K"]["tensor"])
    assert np.allclose(geometry0["stage_vectors"]["V_projection"], layer0_head0["V"]["tensor"])
    assert np.allclose(geometry1["stage_vectors"]["V_projection"], layer0_head1["V"]["tensor"])
    assert not np.allclose(geometry0["stage_vectors"]["Q_projection"], geometry1["stage_vectors"]["Q_projection"])


def test_attention_contribution_payload_uses_softmax_and_v() -> None:
    """Contribution inspector should derive ranking from saved softmax row and V vectors."""

    model = _build_model(seed=990)
    token_ids = model.tokenizer.text_to_ids("hello world this")
    snapshot = model.forward_from_token_ids(token_ids, selected_layer=0, selected_head=1)
    tokens = model.vocabulary.decode(token_ids)

    payload = AppController.build_attention_contribution_from_snapshot(
        snapshot=snapshot,
        tokens=tokens,
        selected_layer=0,
        selected_head=1,
        selected_token_position=1,
    )

    assert payload["selected_layer"] == 0
    assert payload["selected_head"] == 1
    assert payload["token_index"] == 1
    assert payload["token"] == tokens[1]

    contributors = payload["contributors"]
    assert len(contributors) == len(tokens)

    layer = snapshot["transformer_layers"]["layer_0"]
    head = layer["attention"]["heads"]["head_1"]
    weights = np.asarray(head["softmax_weights"]["tensor"], dtype=np.float64)
    values = np.asarray(head["V"]["tensor"], dtype=np.float64)
    expected_magnitudes = np.linalg.norm(weights[1][:, np.newaxis] * values, axis=1)

    for item in contributors:
        idx = item["token_index"]
        assert np.isclose(item["weight"], weights[1, idx])
        assert np.isclose(item["magnitude"], expected_magnitudes[idx])

    ranked = [item["magnitude"] for item in contributors]
    assert ranked == sorted(ranked, reverse=True)


def test_head_influence_payload_contains_token_head_deltas() -> None:
    """Head influence payload should include per-token delta entries for each head."""

    model = _build_model(seed=991)
    token_ids = model.tokenizer.text_to_ids("hello world this")
    snapshot = model.forward_from_token_ids(token_ids, selected_layer=0, selected_head=0)
    tokens = model.vocabulary.decode(token_ids)

    payload = AppController.build_head_influence_from_snapshot(
        snapshot=snapshot,
        tokens=tokens,
        selected_layer=0,
    )

    assert payload["selected_layer"] == 0
    assert len(payload["head_labels"]) == model.num_heads
    assert payload["delta_matrix"].shape == (model.num_heads, len(token_ids))
    assert payload["head_totals"].shape == (model.num_heads,)
    assert len(payload["rows"]) == model.num_heads * len(token_ids)

    first_row = payload["rows"][0]
    assert {"head", "token_index", "delta"}.issubset(set(first_row.keys()))


def test_head_influence_payload_matches_head_output_norms() -> None:
    """Delta should match ||post_attention_state - pre_attention_state|| per head and token."""

    model = _build_model(seed=992)
    token_ids = model.tokenizer.text_to_ids("hello world this")
    snapshot = model.forward_from_token_ids(token_ids, selected_layer=1, selected_head=0)
    tokens = model.vocabulary.decode(token_ids)

    payload = AppController.build_head_influence_from_snapshot(
        snapshot=snapshot,
        tokens=tokens,
        selected_layer=1,
    )

    layer = snapshot["transformer_layers"]["layer_1"]
    heads = layer["attention"]["heads"]
    for head_index in range(model.num_heads):
        head_tensor = np.asarray(heads[f"head_{head_index}"]["weighted_value_result"]["tensor"], dtype=np.float64)
        expected = np.linalg.norm(head_tensor, axis=1)
        observed = np.asarray(payload["delta_matrix"][head_index], dtype=np.float64)
        assert np.allclose(observed, expected)
