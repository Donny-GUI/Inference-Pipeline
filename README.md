# Inference Pipeline - Advanced Debug Visualizer

This project is an educational transformer visualization and debugging tool.
It includes explicit NumPy-only transformer mechanics, advanced introspection artifacts,
and a PySide6 desktop UI for interactive analysis.

## Tech constraints

- Python 3.11+
- NumPy for all math
- Explicit and inspectable tensor operations
- No deep learning frameworks

## Included modules

- `core/config.py`: Shared configuration dataclass for foundational steps.
- `core/linalg.py`: Linear algebra helpers (`matmul`, `dot`, `softmax`, vector normalization, cosine similarity).
- `core/vocabulary.py`: Deterministic built-in vocabulary with unknown-token support.
- `core/tokenizer.py`: Simple whitespace tokenizer and token-to-ID conversion.
- `core/embeddings.py`: Deterministic embedding matrix initialization and lookup.
- `core/positional_encoding.py`: Sinusoidal positional encoding generation.
- `core/masking.py`: Causal masking utilities for autoregressive attention.
- `core/attention.py`: Single-head and multi-head self-attention with per-head snapshots and head similarity.
- `core/projections.py`: Output projection from hidden states to logits + probabilities.
- `core/decoder.py`: Greedy, temperature, and top-k next-token decoding strategies.
- `core/model.py`: Multi-layer end-to-end model, generation loop, hidden-state cosine/PCA, token influence graph,
  snapshot export (`JSON`/`CSV`), and weight randomization.
- `app/session.py`: Session lifecycle for input, token history, generation steps, snapshots.
- `app/state_store.py`: In-memory registry plus session save/load support.
- `app/controller.py`: UI controller that orchestrates tokenization, passes, generation, and stage navigation.
- `ui/main_window.py`: Three-pane desktop UI with controls and visualization viewers.
- `ui/token_view.py`: Left-panel token and generation history views.
- `ui/tensor_table.py`: Tensor table renderer for inspectable values.
- `ui/heatmap_view.py`: Attention heatmap visualization.
- `ui/bar_chart_view.py`: Probability/vector bar chart visualization.
- `ui/inspector_panel.py`: Right-panel tensor metadata inspector.
- `ui/token_trajectory_view.py`: Per-token 2D trajectory view across major pipeline stages.
- `ui/token_similarity_view.py`: Cosine/Euclidean token similarity heatmap for selected stage.
- `ui/projection_comparison_view.py`: Hidden/Q/K/V projection-space comparison panel.
- `ui/output_geometry_inspector.py`: Final-state and top-candidate output geometry inspector.
- `viz/tensor_formatting.py`: Tensor metadata/stat formatting helpers.
- `viz/color_maps.py`: Visualization colormap and normalization utilities.
- `viz/plot_helpers.py`: Heatmap/bar plotting helpers, equation inference, NumPy PCA projection.
- `core/geometry.py`: Explicit NumPy geometry math (PCA, cosine similarity matrix, Euclidean distance matrix).
- `main.py`: Launcher for console smoke test or desktop UI.
- `tests/test_attention.py`: Shape and correctness checks for Phase 2 attention math.
- `tests/test_transformer_block.py`: Phase 3 transformer block mechanics checks.
- `tests/test_model_generation.py`: Projection/decoder/model/session checks.
- `tests/test_advanced_debugging.py`: Multi-head/layer, save/load, export, and randomize checks.

## Architecture overview

- `core/*` implements all math and model mechanics (no UI dependencies).
- `app/*` manages runtime session state, persistence, and controller orchestration.
- `ui/*` contains widgets/layout only and consumes controller signals.
- `viz/*` provides visualization math/helpers (formatting, colormaps, plotting, PCA).

### System architecture diagram

```mermaid
flowchart LR
    A[User Input Text] --> B[Tokenizer and Vocabulary]
    B --> C[Token IDs]
    C --> D[Embedding Layer]
    D --> E[Positional Encoding]
    E --> F[Initial Hidden States]
    F --> G[Transformer Layers]
    G --> H[Output Projection]
    H --> I[Logits]
    I --> J[Probabilities]
    J --> K[Decoder]
    K --> L[Next Token]
    L --> C

    G --> M[Snapshot Collector]
    H --> M
    J --> M
    M --> N[Session Store]
    N --> O[UI Controller]
    O --> P[Desktop UI Panels]
```

### Module architecture diagram

```mermaid
flowchart TD
    subgraph Core
        C1[core/linalg.py]
        C2[core/attention.py]
        C3[core/transformer_block.py]
        C4[core/model.py]
        C5[core/snapshots.py]
    end

    subgraph App
        A1[app/session.py]
        A2[app/state_store.py]
        A3[app/controller.py]
    end

    subgraph UI
        U1[ui/main_window.py]
        U2[ui/heatmap_view.py]
        U3[ui/bar_chart_view.py]
        U4[ui/inspector_panel.py]
    end

    subgraph Viz
        V1[viz/plot_helpers.py]
        V2[viz/tensor_formatting.py]
        V3[viz/color_maps.py]
    end

    C1 --> C2 --> C3 --> C4
    C5 --> C2
    C5 --> C3
    C5 --> C4
    C4 --> A1 --> A2 --> A3
    A3 --> U1
    U1 --> U2
    U1 --> U3
    U1 --> U4
    V1 --> U2
    V1 --> U3
    V2 --> U4
    V3 --> V1
```

## Advanced debugging capabilities

- Multi-head attention and head comparison via cosine similarity matrix.
- Multiple transformer layers with layer-indexed snapshots.
- Token influence graph from averaged attention weights.
- Hidden state cosine similarity explorer and PCA projection.
- Tensor export to `JSON` and `CSV`.
- Session save/load.
- Deterministic weight randomization.
- Per-token stage-vector snapshots (embedding to final block state).
- Token trajectory visualization in projected 2D space.
- Projection-space comparison (hidden vs Q/K/V).
- Output geometry inspector (final token state + top candidate output vectors/logits/probabilities).
- Attention contribution inspector ranks per-token contributors for the selected token position using stored attention weights and V vectors.
- Geometry stage vectors are selector-aware: hidden-space uses the selected layer, and Q/K/V use the selected layer+head.
- Session load normalizes persisted snapshots back to the shared tensor schema (`tensor` ndarray + metadata) for parity with live runs.
- Existing geometry stage keys are preserved for compatibility with current UI bindings and exports.

## Snapshot schema

All tensor snapshots use a shared schema from `core/snapshots.py`:

- `tensor`: NumPy float64 array
- `shape`: tuple of dimensions
- `dtype`: tensor data type
- `description`: semantic meaning of tensor
- `equation`: formula for current stage (when available)

## Compatibility aliases

- Canonical cosine-similarity source: `core/geometry.py::cosine_similarity_matrix`.
- Model output alias retained: `transformer_block` mirrors `transformer_layers.layer_0` for backward compatibility with existing UI/export consumers.
- Snapshot schema has no key aliases: canonical fields remain `tensor`, `shape`, `dtype`, `description`, and `equation`.

## UI debugging controls

- Layer selector, attention head selector, and token-position selector.
- Token-click vector inspection from the token list.
- Equation panel updates with stage-specific formulas.
- Heatmap value overlays + hover tooltips.
- Probability bars + hover tooltips.

## Setup

```bash
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
```

## Run smoke test

```bash
python main.py --smoke-test
```

The script prints tokens, token IDs, and shape information for:

1. Embedding tensor
2. Positional encoding tensor
3. Combined (embedding + positional) tensor

## Run desktop UI

```bash
python main.py --ui
```

The desktop UI includes token-labeled attention heatmaps, matrix value overlays,
hover tooltips, probability bar charts, token-click vector inspection, equation display,
and PCA projection for embedding vectors.

### Advanced UI workflow

1. `Tokenize` input text.
2. `Run Full Pass` to populate snapshot stages.
3. Use `Layer`, `Head`, and `Token Pos` selectors to focus analysis.
4. Use stage viewer tabs to inspect heatmaps, bars, tables, and PCA.
5. Use `Save Session`/`Load Session` to persist and reload analysis.
6. Use `Export JSON`/`Export CSV` to export latest tensors.
7. Use `Randomize Weights` to explore behavior changes.
8. Use `Token Trajectory`, `Token Similarity`, `Projection Compare`, and `Output Geometry` tabs for geometry inspection.
9. Use `Attention Contributors` to inspect ranked token contributions (`weight_ij * V_j`) and highlighted contributors in attention heatmaps.

## Production engineering notes

- Determinism: fixed seeds control embeddings, attention, FFN, projection, and decoder sampling.
- Schema consistency: all core tensor artifacts now use one snapshot entry format.
- Extensibility: multi-layer and multi-head settings are configurable from the controller/model.

## Possible future improvements

- Add checkpoint versioning and backward-compatible session schema migration.
- Add multi-run comparison mode (diff two sessions side by side).
- Add sparse/top-k tensor rendering for large vocab and long sequences.
- Add plugin system for custom tokenizers and custom decoder strategies.
- Add benchmark suite for performance profiling across layer/head sizes.
- Add optional ONNX export/import bridge for interoperability (keeping NumPy core explicit).

## Run tests

```bash
pytest -q
```
