"""Tests for shared-PCA cluster analysis, nearest neighbors, and movement magnitudes."""

from __future__ import annotations

import numpy as np

from core.cluster_analysis import (
    build_shared_stage_projection,
    compute_movement_magnitudes,
    nearest_neighbors,
)


def test_nearest_neighbors_cosine_ranking() -> None:
    """Cosine neighbors should rank by descending similarity."""

    vectors = np.asarray(
        [
            [1.0, 0.0],
            [0.9, 0.1],
            [0.0, 1.0],
            [-1.0, 0.0],
        ],
        dtype=np.float64,
    )
    tokens = ["bank", "loan", "river", "opposite"]

    ranked = nearest_neighbors(vectors=vectors, tokens=tokens, token_index=0, metric="cosine")

    assert [item["token"] for item in ranked[:3]] == ["loan", "river", "opposite"]
    assert ranked[0]["score"] > ranked[1]["score"] > ranked[2]["score"]


def test_nearest_neighbors_euclidean_ranking() -> None:
    """Euclidean neighbors should rank by ascending distance."""

    vectors = np.asarray(
        [
            [0.0, 0.0],
            [1.0, 0.0],
            [3.0, 4.0],
            [0.0, 2.0],
        ],
        dtype=np.float64,
    )
    tokens = ["origin", "x1", "far", "y2"]

    ranked = nearest_neighbors(vectors=vectors, tokens=tokens, token_index=0, metric="euclidean")

    assert [item["token"] for item in ranked[:3]] == ["x1", "y2", "far"]
    assert ranked[0]["score"] < ranked[1]["score"] < ranked[2]["score"]


def test_movement_magnitude_between_adjacent_stages() -> None:
    """Movement magnitudes should equal token displacement norms per adjacent stage pair."""

    projected_by_stage = {
        "embedding": np.asarray([[0.0, 0.0], [1.0, 1.0]], dtype=np.float64),
        "attention_output": np.asarray([[3.0, 4.0], [1.0, 2.0]], dtype=np.float64),
        "final_state": np.asarray([[6.0, 8.0], [4.0, 6.0]], dtype=np.float64),
    }
    stage_order = ["embedding", "attention_output", "final_state"]

    movement = compute_movement_magnitudes(projected_by_stage=projected_by_stage, stage_order=stage_order)

    matrix = movement["movement_matrix"]
    assert matrix.shape == (2, 2)
    assert np.allclose(matrix[0], np.asarray([5.0, 1.0], dtype=np.float64))
    assert np.allclose(matrix[1], np.asarray([5.0, 5.0], dtype=np.float64))
    assert np.allclose(movement["token_totals"], np.asarray([10.0, 6.0], dtype=np.float64))


def test_shared_pca_projection_uses_common_basis() -> None:
    """All selected stages should be projected by one shared PCA basis."""

    stage_vectors = {
        "embedding": np.asarray([[1.0, 0.0, 0.0], [0.0, 1.0, 0.0]], dtype=np.float64),
        "attention_output": np.asarray([[0.0, 0.0, 1.0], [1.0, 1.0, 0.0]], dtype=np.float64),
    }

    projection = build_shared_stage_projection(stage_vectors=stage_vectors)

    assert projection["stage_order"] == ["embedding", "attention_output"]
    assert projection["shared_basis"].shape == (3, 2)
    assert projection["projected_by_stage"]["embedding"].shape == (2, 2)
    assert projection["projected_by_stage"]["attention_output"].shape == (2, 2)
