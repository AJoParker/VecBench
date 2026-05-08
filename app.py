"""
app.py
------
Gradio web UI for VecBench semantic search.

Run:
    python app.py
"""

import atexit
import logging
import sys
from pathlib import Path

import gradio as gr
from sentence_transformers import SentenceTransformer

ROOT = Path(__file__).parent
sys.path.insert(0, str(ROOT))

from backends import BACKENDS, SearchResult  # noqa: E402

logging.basicConfig(
    level=logging.WARNING,
    format="%(levelname)s  %(name)s — %(message)s",
)

# ---------------------------------------------------------------------------
# Model (loaded once at startup)
# ---------------------------------------------------------------------------
_MODEL = SentenceTransformer("all-MiniLM-L6-v2")

BACKEND_ORDER = ["faiss", "weaviate", "pinecone"]
BACKEND_LABELS = {"faiss": "FAISS", "weaviate": "Weaviate", "pinecone": "Pinecone"}

# ---------------------------------------------------------------------------
# Backends (connected once at startup, reused across requests)
# ---------------------------------------------------------------------------
_BACKENDS: dict[str, object] = {}
_UNAVAILABLE: dict[str, str] = {}

for _name in BACKEND_ORDER:
    try:
        _inst = BACKENDS[_name]()
        if _inst.connect():
            _BACKENDS[_name] = _inst
            logging.getLogger("app").info("Connected: %s", _name)
        else:
            _UNAVAILABLE[_name] = "connection failed"
    except Exception as _exc:
        _UNAVAILABLE[_name] = str(_exc)


def _shutdown():
    for _b in _BACKENDS.values():
        _b.close()


atexit.register(_shutdown)


def embed_query(query: str) -> list[float]:
    vec = _MODEL.encode([query], normalize_embeddings=True, convert_to_numpy=True)
    return vec[0].tolist()


def _results_to_rows(results: list[SearchResult]) -> list[list]:
    return [
        [r.rank, f"{r.score:.4f}", r.title, r.organization, r.location]
        for r in results
    ]


# ---------------------------------------------------------------------------
# Search callback
# ---------------------------------------------------------------------------
def run_search(query: str, selected_backends: list[str], top_k: int):
    """Run query against selected backends, return updates for all UI components."""

    # Map checkbox labels back to registry keys
    label_to_key = {v: k for k, v in BACKEND_LABELS.items()}
    selected_keys = [label_to_key[lbl] for lbl in selected_backends]

    # Validate inputs
    if not query or not query.strip():
        gr.Warning("Please enter a search query.")
        return _empty_outputs()
    if not selected_keys:
        gr.Warning("Please select at least one backend.")
        return _empty_outputs()

    query_vec = embed_query(query.strip())

    # Search each backend
    all_results: dict[str, list[SearchResult]] = {}
    all_latencies: dict[str, float] = {}
    failed: dict[str, str] = {}

    for name in BACKEND_ORDER:
        if name not in selected_keys:
            continue
        if name in _UNAVAILABLE:
            failed[name] = _UNAVAILABLE[name]
            continue
        try:
            results, latency_ms = _BACKENDS[name].search(query_vec, top_k=int(top_k))
            all_results[name] = results
            all_latencies[name] = latency_ms
        except Exception as exc:
            failed[name] = str(exc)

    # Build per-backend outputs
    outputs = []
    for name in BACKEND_ORDER:
        label = BACKEND_LABELS[name]
        if name not in selected_keys:
            # Hidden
            outputs += [
                gr.update(visible=False),
                gr.update(value=""),
                gr.update(value=None),
            ]
        elif name in failed:
            outputs += [
                gr.update(visible=True),
                gr.update(value=f"**{label}** — unavailable ({failed[name]})"),
                gr.update(value=None),
            ]
        else:
            latency = all_latencies[name]
            rows = _results_to_rows(all_results[name])
            outputs += [
                gr.update(visible=True),
                gr.update(value=f"**{label}** — {latency:.2f} ms"),
                gr.update(value=rows if rows else None),
            ]

    # Overlap
    result_sets = {
        name: {r.job_id for r in results}
        for name, results in all_results.items()
    }
    if len(result_sets) >= 2:
        common = set.intersection(*result_sets.values())
        overlap_text = (
            f"**{len(common)}/{int(top_k)}** results in common across "
            f"{len(result_sets)} backends"
        )
    else:
        overlap_text = ""

    outputs.append(gr.update(value=overlap_text))
    return tuple(outputs)


def _empty_outputs():
    """Return neutral updates that hide all result columns."""
    outputs = []
    for _ in BACKEND_ORDER:
        outputs += [gr.update(visible=False), gr.update(value=""), gr.update(value=None)]
    outputs.append(gr.update(value=""))
    return tuple(outputs)


# ---------------------------------------------------------------------------
# Gradio UI
# ---------------------------------------------------------------------------
with gr.Blocks(title="VecBench Search") as demo:
    gr.Markdown("# VecBench — Semantic Job Search")

    with gr.Row():
        query_box = gr.Textbox(
            label="Search query",
            placeholder="e.g. machine learning engineer kubernetes",
            scale=3,
        )
        backend_checks = gr.CheckboxGroup(
            choices=["FAISS", "Weaviate", "Pinecone"],
            value=["FAISS", "Weaviate"],
            label="Backends",
            scale=1,
        )
        top_k_slider = gr.Slider(
            minimum=1, maximum=20, value=5, step=1, label="Top-K", scale=1,
        )
        search_btn = gr.Button("Search", variant="primary", scale=1)

    # Results — one column per backend (visibility toggled by callback)
    with gr.Row():
        cols, labels, tables = [], [], []
        for name in BACKEND_ORDER:
            lbl = BACKEND_LABELS[name]
            visible = name in ("faiss", "weaviate")
            with gr.Column(visible=visible) as col:
                md = gr.Markdown(value="")
                df = gr.Dataframe(
                    headers=["Rank", "Score", "Title", "Organization", "Location"],
                    datatype=["number", "str", "str", "str", "str"],
                    label=lbl,
                    interactive=False,
                )
            cols.append(col)
            labels.append(md)
            tables.append(df)

    overlap_md = gr.Markdown(value="")

    # Wire up: 3 columns + 3 labels + 3 dataframes + overlap = 10 outputs
    all_outputs = []
    for c, l, t in zip(cols, labels, tables):
        all_outputs += [c, l, t]
    all_outputs.append(overlap_md)

    search_btn.click(
        fn=run_search,
        inputs=[query_box, backend_checks, top_k_slider],
        outputs=all_outputs,
    )
    query_box.submit(
        fn=run_search,
        inputs=[query_box, backend_checks, top_k_slider],
        outputs=all_outputs,
    )

if __name__ == "__main__":
    demo.launch()
