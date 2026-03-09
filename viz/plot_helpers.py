"""Reusable matplotlib plotting and PCA helpers for tensor visualization."""

from __future__ import annotations

import numpy as np
import numpy.typing as npt
from matplotlib import cm
from matplotlib.axes import Axes

from core.geometry import pca_project_2d
from viz.color_maps import heatmap_cmap, normalize_for_colormap, probability_cmap
from viz.tensor_formatting import to_matrix

Array = npt.NDArray[np.float64]


def draw_heatmap(
    axes: Axes,
    tensor: Array,
    title: str,
    x_labels: list[str] | None = None,
    y_labels: list[str] | None = None,
    show_overlays: bool = True,
):
    """Draw a heatmap with optional labels and value overlays."""

    matrix = to_matrix(np.asarray(tensor, dtype=np.float64))
    image = axes.imshow(matrix, aspect="auto", cmap=heatmap_cmap())
    axes.set_title(title)

    if x_labels:
        limit = min(len(x_labels), matrix.shape[1])
        axes.set_xticks(np.arange(limit))
        axes.set_xticklabels(x_labels[:limit], rotation=45, ha="right", fontsize=8)
    if y_labels:
        limit = min(len(y_labels), matrix.shape[0])
        axes.set_yticks(np.arange(limit))
        axes.set_yticklabels(y_labels[:limit], fontsize=8)

    if show_overlays and matrix.shape[0] <= 16 and matrix.shape[1] <= 16:
        for row in range(matrix.shape[0]):
            for col in range(matrix.shape[1]):
                axes.text(
                    col,
                    row,
                    f"{matrix[row, col]:.2f}",
                    ha="center",
                    va="center",
                    color="white",
                    fontsize=7,
                )

    return image, matrix


def draw_probability_bars(
    axes: Axes,
    vector: Array,
    title: str,
    labels: list[str] | None = None,
):
    """Draw a probability/value bar chart with optional token labels."""

    values = np.asarray(vector, dtype=np.float64).reshape(-1)
    indices = np.arange(values.shape[0])
    normalized = normalize_for_colormap(values)
    cmap = cm.get_cmap(probability_cmap())
    colors = [cmap(float(norm)) for norm in normalized]
    bars = axes.bar(indices, values, color=colors)

    axes.set_title(title)
    axes.set_xlabel("Index")
    axes.set_ylabel("Value")

    if labels:
        limit = min(len(labels), values.shape[0])
        axes.set_xticks(np.arange(limit))
        axes.set_xticklabels(labels[:limit], rotation=45, ha="right", fontsize=8)

    return bars, values


def pca_project(embeddings: Array, n_components: int = 2) -> Array:
    """Project embedding vectors to principal components using NumPy SVD."""

    if n_components != 2:
        raise ValueError("This helper currently supports only 2D PCA projection")
    return pca_project_2d(np.asarray(embeddings, dtype=np.float64))


def draw_embedding_pca(axes: Axes, embeddings: Array, labels: list[str] | None = None, title: str = "Embedding PCA") -> Array:
    """Draw PCA scatter plot for embedding vectors and return projected points."""

    projected = pca_project(embeddings, n_components=2)
    axes.scatter(projected[:, 0], projected[:, 1], c="tab:blue")
    axes.set_title(title)
    axes.set_xlabel("PC1")
    axes.set_ylabel("PC2")

    if labels:
        for index, label in enumerate(labels[: projected.shape[0]]):
            axes.annotate(label, (projected[index, 0], projected[index, 1]), fontsize=8)

    return projected


def draw_stage_cluster_points(
    axes: Axes,
    points_2d: Array,
    token_labels: list[str],
    color_values: Array,
    title: str,
) -> None:
    """Draw a labeled 2D stage-cluster scatter with stable token colors."""

    points = np.asarray(points_2d, dtype=np.float64)
    colors = np.asarray(color_values, dtype=np.float64).reshape(-1)

    axes.set_title(title)
    axes.set_xlabel("PC1")
    axes.set_ylabel("PC2")

    if points.ndim != 2 or points.shape[1] != 2 or points.shape[0] == 0:
        axes.text(0.5, 0.5, "No cluster points", ha="center", va="center", transform=axes.transAxes)
        return

    if colors.shape[0] != points.shape[0]:
        colors = np.linspace(0.0, 1.0, points.shape[0], dtype=np.float64)

    axes.scatter(points[:, 0], points[:, 1], c=colors, cmap="tab20", s=36)
    for index, point in enumerate(points):
        label = token_labels[index] if index < len(token_labels) else str(index)
        axes.annotate(label, (point[0], point[1]), fontsize=8)


def infer_equation_for_stage(stage_name: str) -> str:
    """Return the equation text for a given snapshot stage path."""

    lowered = stage_name.lower()
    if lowered.endswith("q"):
        return "Q = XW_q"
    if lowered.endswith("k"):
        return "K = XW_k"
    if lowered.endswith("v"):
        return "V = XW_v"
    if "raw_attention_scores" in lowered:
        return "Attention scores = QK^T"
    if "scaled_scores" in lowered:
        return "Scaled scores = (QK^T) / sqrt(d_k)"
    if "masked_scores" in lowered:
        return "Masked scores = Scaled scores + causal_mask"
    if "softmax" in lowered:
        return "Attention weights = softmax(masked_scores)"
    if "weighted_value_result" in lowered:
        return "Attention output = attention_weights * V"
    if "head_output_cosine_similarity" in lowered or "attention_head_comparison" in lowered:
        return "head_similarity(i,j) = cosine(flatten(head_i), flatten(head_j))"
    if "token_influence_graph" in lowered:
        return "token_influence = mean_heads(mean_layers(attention_weights))"
    if "hidden_state_cosine_similarity" in lowered:
        return "cosine(i,j) = h_i·h_j / (||h_i|| ||h_j||)"
    if "hidden_state_pca_projection" in lowered:
        return "PCA(H) = (H - mean(H)) * V_k"
    if "transformer_layers" in lowered:
        return "H_(l+1) = TransformerBlock_l(H_l)"
    if "first_residual" in lowered or "second_residual" in lowered:
        return "Residual output = input + sublayer_output"
    if "layernorm" in lowered:
        return "LayerNorm(x) = gamma * (x - mean) / sqrt(var + eps) + beta"
    if "feed_forward" in lowered or "first_linear" in lowered or "relu" in lowered:
        return "FFN(x) = W2(ReLU(W1x + b1)) + b2"
    if "logits" in lowered:
        return "logits = hidden_state * W_out"
    if "probabilities" in lowered:
        return "probabilities = softmax(logits)"
    if "token_embeddings" in lowered:
        return "embedding_vector = Embedding[token_id]"
    if "positional_encoding" in lowered:
        return "PE(pos, 2i)=sin(pos/10000^(2i/d)); PE(pos, 2i+1)=cos(...)"
    return "Tensor view for current stage." 
