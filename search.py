"""
search.py
----------
Run a natural language query against one or more vector backends
and display results side-by-side.

Usage:
    python search.py "machine learning engineer kubernetes"
    python search.py "devops terraform cloud" --backend faiss
    python search.py "data scientist NLP" --backend weaviate
    python search.py "platform engineer" --backend pinecone
    python search.py "software engineer" --backend all --top-k 10
"""

import argparse
import logging
import sys
from pathlib import Path

from rich import box
from rich.columns import Columns
from rich.console import Console
from rich.panel import Panel
from rich.table import Table

ROOT = Path(__file__).parent
sys.path.insert(0, str(ROOT))

from backends import BACKENDS, SearchResult

logging.basicConfig(
    level=logging.WARNING,  # suppress info logs during interactive use
    format="%(levelname)s  %(name)s — %(message)s",
)

console = Console()
EMBEDDING_DIM = 384


def embed_query(query: str):
    from sentence_transformers import SentenceTransformer
    model = SentenceTransformer("all-MiniLM-L6-v2")
    vec = model.encode([query], normalize_embeddings=True, convert_to_numpy=True)
    return vec[0].tolist()


def results_table(
    backend_name: str,
    results: list[SearchResult],
    latency_ms: float,
    color: str,
) -> Table:
    label = {
        "faiss":    "FAISS  (IndexFlatIP — exact)",
        "weaviate": "Weaviate  (HNSW — approximate)",
        "pinecone": "Pinecone  (managed ANN)",
    }.get(backend_name, backend_name)

    table = Table(
        title=f"[bold {color}]{label}[/]\n[dim]{latency_ms:.2f}ms[/]",
        box=box.ROUNDED,
        show_lines=True,
        expand=True,
    )
    table.add_column("#",    style="dim", width=3)
    table.add_column("Score", width=7)
    table.add_column("Title", style="bold")
    table.add_column("Agency")

    if not results:
        table.add_row("—", "—", f"[dim italic]{backend_name} unavailable[/]", "")
        return table

    for r in results:
        table.add_row(
            str(r.rank),
            f"{r.score:.4f}",
            r.title or r.job_id,
            r.organization,
        )
    return table


def run(query: str, backend_names: list[str], top_k: int) -> None:
    console.print()
    console.print(Panel(
        f"[bold white]{query}[/]",
        title="[cyan]VecBench Semantic Search[/]",
        subtitle=f"[dim]backends: {', '.join(backend_names)}  |  top_k={top_k}[/]",
        border_style="cyan",
    ))

    with console.status("[cyan]Embedding query..."):
        query_vec = embed_query(query)

    colors = {"faiss": "yellow", "weaviate": "blue", "pinecone": "green"}
    tables = []
    result_sets: dict[str, set[str]] = {}

    for name in backend_names:
        backend_cls = BACKENDS[name]
        backend     = backend_cls()
        with console.status(f"[{colors.get(name, 'white')}]Searching {name}..."):
            if backend.connect():
                results, latency_ms = backend.search(query_vec, top_k=top_k)
                backend.close()
            else:
                results, latency_ms = [], 0.0

        tables.append(results_table(name, results, latency_ms, colors.get(name, "white")))
        result_sets[name] = {r.job_id for r in results}

    console.print()
    if len(tables) == 1:
        console.print(tables[0])
    else:
        console.print(Columns(tables))

    # Overlap analysis (only meaningful with 2+ backends)
    if len(result_sets) >= 2:
        names = list(result_sets.keys())
        all_ids = list(result_sets.values())
        overlap = set.intersection(*all_ids) if all_ids else set()
        console.print()
        console.print(
            f"[dim]Result overlap across all backends: "
            f"[bold]{len(overlap)}/{top_k}[/] "
            f"({len(overlap)/top_k*100:.0f}% agreement)[/]"
        )


def main() -> None:
    parser = argparse.ArgumentParser(description="VecBench semantic search")
    parser.add_argument("query", nargs="+", help="Search query")
    parser.add_argument(
        "--backend", "-b",
        choices=["faiss", "weaviate", "pinecone", "all"],
        default="all",
        help="Backend(s) to search (default: all)",
    )
    parser.add_argument(
        "--top-k", "-k",
        type=int,
        default=5,
        help="Number of results per backend (default: 5)",
    )
    args = parser.parse_args()

    query    = " ".join(args.query)
    backends = list(BACKENDS.keys()) if args.backend == "all" else [args.backend]
    run(query, backends, args.top_k)


if __name__ == "__main__":
    main()
