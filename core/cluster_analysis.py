"""Contextual cluster analysis utilities for token geometry across transformer stages."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
import numpy.typing as npt

Array = npt.NDArray[np.float64]

CANONICAL_STAGE_KEYS: tuple[str, ...] = (
    "embedding",
    "embedding_plus_positional",
    "attention_output",
    "post_attention_layer_norm",
    "feed_forward_output",
    "post_ffn_layer_norm_final",
)

STAGE_DISPLAY_NAMES: dict[str, str] = {
    "embedding": "embedding",
    "embedding_plus_positional": "embedding + position",
    "attention_output": "attention output",
    "post_attention_layer_norm": "post-attention norm",
    "feed_forward_output": "feed-forward output",
    "post_ffn_layer_norm_final": "final state",
}


@dataclass(frozen=True)
class SharedPCA:
    """Shared PCA basis and center used for cross-stage projection comparability."""

    mean: Array
    basis: Array


def compute_shared_pca_basis(stage_vectors: dict[str, Array], stage_order: list[str]) -> SharedPCA:
    """Compute one shared PCA basis from all vectors across selected stages."""

    matrices: list[Array] = []
    for stage in stage_order:
        vectors = np.asarray(stage_vectors.get(stage), dtype=np.float64)
        if vectors.ndim == 2 and vectors.shape[0] > 0 and vectors.shape[1] > 0:
            matrices.append(vectors)

    if not matrices:
        return SharedPCA(mean=np.zeros((1, 1), dtype=np.float64), basis=np.eye(1, dtype=np.float64))

    stacked = np.vstack(matrices)
    mean = np.mean(stacked, axis=0, keepdims=True)
    centered = stacked - mean

    if centered.shape[1] == 1:
        return SharedPCA(mean=mean, basis=np.array([[1.0, 0.0]], dtype=np.float64))

    _, _, vt = np.linalg.svd(centered, full_matrices=False)
    components = min(2, vt.shape[0])
    basis = vt[:components].T
    if basis.shape[1] == 1:
        basis = np.hstack([basis, np.zeros((basis.shape[0], 1), dtype=np.float64)])
    return SharedPCA(mean=mean, basis=basis)


def project_with_shared_pca(vectors: Array, shared: SharedPCA) -> Array:
    """Project stage vectors with a precomputed shared PCA basis."""

    matrix = np.asarray(vectors, dtype=np.float64)
    if matrix.ndim != 2:
        raise ValueError("vectors must be 2D")
    centered = matrix - shared.mean
    return centered @ shared.basis


def resolve_stage_order(stage_vectors: dict[str, Array], selected_stages: list[str] | None = None) -> list[str]:
    """Resolve valid stage order from canonical or user-selected stages."""

    if selected_stages:
        requested = [stage for stage in selected_stages if stage in stage_vectors]
        if requested:
            return requested

    resolved = [stage for stage in CANONICAL_STAGE_KEYS if stage in stage_vectors]
    if resolved:
        return resolved
    return [stage for stage in stage_vectors.keys() if isinstance(stage, str)]


def build_shared_stage_projection(
    stage_vectors: dict[str, Array],
    selected_stages: list[str] | None = None,
) -> dict[str, Any]:
    """Build shared PCA projection data for each selected stage."""

    order = resolve_stage_order(stage_vectors, selected_stages)
    if not order:
        return {
            "stage_order": [],
            "stage_display_names": {},
            "projected_by_stage": {},
            "shared_basis": np.zeros((1, 2), dtype=np.float64),
            "shared_mean": np.zeros((1, 1), dtype=np.float64),
        }

    shared = compute_shared_pca_basis(stage_vectors=stage_vectors, stage_order=order)
    projected_by_stage: dict[str, Array] = {}
    for stage in order:
        vectors = np.asarray(stage_vectors[stage], dtype=np.float64)
        projected_by_stage[stage] = project_with_shared_pca(vectors, shared)

    return {
        "stage_order": order,
        "stage_display_names": {stage: STAGE_DISPLAY_NAMES.get(stage, stage) for stage in order},
        "projected_by_stage": projected_by_stage,
        "shared_basis": shared.basis,
        "shared_mean": shared.mean,
    }


def nearest_neighbors(
    vectors: Array,
    tokens: list[str],
    token_index: int,
    metric: str,
) -> list[dict[str, Any]]:
    """Rank nearest neighbors for a token using cosine or Euclidean distance."""

    matrix = np.asarray(vectors, dtype=np.float64)
    if matrix.ndim != 2 or matrix.shape[0] == 0:
        return []

    index = min(max(int(token_index), 0), matrix.shape[0] - 1)
    target = matrix[index]

    if metric == "cosine":
        norms = np.linalg.norm(matrix, axis=1)
        target_norm = np.linalg.norm(target)
        denom = np.maximum(norms * max(target_norm, 1e-12), 1e-12)
        similarities = (matrix @ target) / denom
        order = np.argsort(similarities)[::-1]
        result = []
        for candidate in order:
            if candidate == index:
                continue
            token_text = tokens[candidate] if candidate < len(tokens) else str(candidate)
            result.append(
                {
                    "token_index": int(candidate),
                    "token": token_text,
                    "score": float(similarities[candidate]),
                    "metric": "cosine",
                }
            )
        return result

    if metric == "euclidean":
        distances = np.linalg.norm(matrix - target[np.newaxis, :], axis=1)
        order = np.argsort(distances)
        result = []
        for candidate in order:
            if candidate == index:
                continue
            token_text = tokens[candidate] if candidate < len(tokens) else str(candidate)
            result.append(
                {
                    "token_index": int(candidate),
                    "token": token_text,
                    "score": float(distances[candidate]),
                    "metric": "euclidean",
                }
            )
        return result

    raise ValueError("metric must be 'cosine' or 'euclidean'")


def compute_movement_magnitudes(
    projected_by_stage: dict[str, Array],
    stage_order: list[str],
) -> dict[str, Any]:
    """Compute per-token movement magnitudes between adjacent projected stages."""

    if len(stage_order) < 2:
        return {
            "transition_labels": [],
            "movement_matrix": np.zeros((0, 0), dtype=np.float64),
            "token_totals": np.zeros((0,), dtype=np.float64),
        }

    rows: list[Array] = []
    transition_labels: list[str] = []
    for left, right in zip(stage_order[:-1], stage_order[1:], strict=False):
        left_points = np.asarray(projected_by_stage.get(left), dtype=np.float64)
        right_points = np.asarray(projected_by_stage.get(right), dtype=np.float64)
        if left_points.ndim != 2 or right_points.ndim != 2 or left_points.shape != right_points.shape:
            continue
        movement = np.linalg.norm(right_points - left_points, axis=1)
        rows.append(movement)
        transition_labels.append(f"{left}->{right}")

    if not rows:
        return {
            "transition_labels": [],
            "movement_matrix": np.zeros((0, 0), dtype=np.float64),
            "token_totals": np.zeros((0,), dtype=np.float64),
        }

    matrix = np.vstack(rows)
    token_totals = np.sum(matrix, axis=0)
    return {
        "transition_labels": transition_labels,
        "movement_matrix": matrix,
        "token_totals": token_totals,
    }


def build_prompt_cluster_analysis(
    prompt_id: str,
    tokens: list[str],
    stage_vectors: dict[str, Array],
    selected_stages: list[str] | None = None,
    selected_token_index: int = 0,
) -> dict[str, Any]:
    """Build full cluster analysis payload for one prompt/session."""

    projection = build_shared_stage_projection(stage_vectors=stage_vectors, selected_stages=selected_stages)
    stage_order = list(projection["stage_order"])

    if stage_order:
        active_stage = stage_order[min(max(0, 0), len(stage_order) - 1)]
        active_vectors = np.asarray(stage_vectors[active_stage], dtype=np.float64)
    else:
        active_stage = ""
        active_vectors = np.zeros((0, 0), dtype=np.float64)

    neighbors_cosine = nearest_neighbors(active_vectors, tokens, selected_token_index, metric="cosine") if active_stage else []
    neighbors_euclidean = nearest_neighbors(active_vectors, tokens, selected_token_index, metric="euclidean") if active_stage else []
    movement = compute_movement_magnitudes(
        projected_by_stage=projection["projected_by_stage"],
        stage_order=stage_order,
    )

    return {
        "prompt_id": prompt_id,
        "tokens": list(tokens),
        "stage_order": stage_order,
        "stage_display_names": projection["stage_display_names"],
        "projected_by_stage": projection["projected_by_stage"],
        "shared_basis": projection["shared_basis"],
        "shared_mean": projection["shared_mean"],
        "active_stage": active_stage,
        "nearest_neighbors": {
            "token_index": int(selected_token_index),
            "cosine": neighbors_cosine,
            "euclidean": neighbors_euclidean,
        },
        "movement": movement,
    }


def build_multi_prompt_analysis(
    prompts: list[dict[str, Any]],
    selected_stages: list[str] | None = None,
    selected_token_index: int = 0,
) -> dict[str, Any]:
    """Build comparison-ready analysis payload across multiple prompts/sessions."""

    analyses = []
    for item in prompts:
        prompt_id = str(item.get("prompt_id", "prompt"))
        tokens = list(item.get("tokens", []))
        stage_vectors = item.get("stage_vectors", {})
        if not isinstance(stage_vectors, dict):
            continue
        analyses.append(
            build_prompt_cluster_analysis(
                prompt_id=prompt_id,
                tokens=tokens,
                stage_vectors=stage_vectors,
                selected_stages=selected_stages,
                selected_token_index=selected_token_index,
            )
        )

    return {
        "selected_stages": selected_stages or list(CANONICAL_STAGE_KEYS),
        "selected_token_index": int(selected_token_index),
        "prompt_analyses": analyses,
    }
