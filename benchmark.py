"""
benchmark.py
-------------
Latency and recall benchmark across all configured vector backends.

Runs a fixed set of queries against each backend, measures:
  - Latency: mean, median, p95 per backend
  - Recall@k: fraction of FAISS exact top-k that each ANN backend returns
              (FAISS is ground truth since it's exact)

Outputs a Rich terminal report and optionally a JSON file.

Usage:
    python benchmark.py
    python benchmark.py --top-k 10
    python benchmark.py --backends faiss weaviate
    python benchmark.py --output results/benchmark.json
"""

import argparse
import json
import logging
import sys
from pathlib import Path

import numpy as np
from rich import box
from rich.console import Console
from rich.panel import Panel
from rich.table import Table

ROOT = Path(__file__).parent
sys.path.insert(0, str(ROOT))

from backends import BACKENDS, FAISSBackend, SearchResult

logging.basicConfig(
    level=logging.WARNING,
    format="%(levelname)s  %(name)s — %(message)s",
)

console = Console()

BENCHMARK_QUERIES = [
    "machine learning model deployment kubernetes",
    "software engineer python data pipelines",
    "cloud infrastructure devops terraform",
    "cybersecurity analyst network security",
    "data scientist natural language processing",
    "platform engineer site reliability",
    "artificial intelligence research scientist",
    "full stack web developer react node",
    "systems administrator linux windows",
    "program manager agile scrum",
    "database administrator postgresql oracle",
    "network engineer cisco routing switching",
    "information technology specialist help desk",
    "statistician data analysis federal agency",
    "computer scientist algorithm research",
    "software developer java enterprise applications",
    "infrastructure engineer aws cloud migration",
    "security operations center analyst SIEM",
    "geospatial analyst GIS remote sensing",
    "bioinformatics scientist genomics pipeline",
]


def embed_queries(queries: list[str]) -> list[list[float]]:
    from sentence_transformers import SentenceTransformer
    model = SentenceTransformer("all-MiniLM-L6-v2")
    vecs = model.encode(
        queries,
        normalize_embeddings=True,
        convert_to_numpy=True,
        show_progress_bar=True,
    )
    return vecs.tolist()


def run_backend(
    name: str,
    query_vecs: list[list[float]],
    top_k: int,
) -> dict:
    """Run all queries against a backend. Returns latencies and result ID sets."""
    backend = BACKENDS[name]()
    if not backend.connect():
        console.print(f"  [red]✗ {name} unavailable — skipping[/]")
        return {"available": False, "latencies": [], "result_sets": []}

    latencies   = []
    result_sets = []

    for vec in query_vecs:
        results, ms = backend.search(vec, top_k=top_k)
        latencies.append(ms)
        result_sets.append({r.job_id for r in results})

    backend.close()
    return {"available": True, "latencies": latencies, "result_sets": result_sets}


def compute_recall(
    ground_truth: list[set[str]],
    candidate: list[set[str]],
    top_k: int,
) -> list[float]:
    """Recall@k: fraction of ground-truth IDs found in candidate results."""
    recalls = []
    for gt, cand in zip(ground_truth, candidate):
        if not gt:
            continue
        recalls.append(len(gt & cand) / min(len(gt), top_k))
    return recalls


def latency_stats(latencies: list[float]) -> dict:
    if not latencies:
        return {}
    arr = np.array(latencies)
    return {
        "mean":   float(arr.mean()),
        "median": float(np.median(arr)),
        "p75":    float(np.percentile(arr, 75)),
        "p95":    float(np.percentile(arr, 95)),
        "min":    float(arr.min()),
        "max":    float(arr.max()),
    }


def print_latency_table(backend_data: dict[str, dict]) -> None:
    table = Table(title="Latency (ms)", box=box.ROUNDED, show_lines=True)
    table.add_column("Backend",  style="bold")
    table.add_column("Mean",     justify="right")
    table.add_column("Median",   justify="right")
    table.add_column("p75",      justify="right")
    table.add_column("p95",      justify="right")
    table.add_column("Min",      justify="right")
    table.add_column("Max",      justify="right")

    colors = {"faiss": "yellow", "weaviate": "blue", "pinecone": "green"}

    for name, data in backend_data.items():
        if not data["available"]:
            table.add_row(f"[dim]{name}[/]", *["—"] * 6)
            continue
        s = latency_stats(data["latencies"])
        c = colors.get(name, "white")
        table.add_row(
            f"[{c}]{name}[/]",
            f"{s['mean']:.2f}",
            f"{s['median']:.2f}",
            f"{s['p75']:.2f}",
            f"{s['p95']:.2f}",
            f"{s['min']:.2f}",
            f"{s['max']:.2f}",
        )
    console.print(table)


def print_recall_table(
    backend_data: dict[str, dict],
    ground_truth: list[set[str]],
    top_k: int,
) -> None:
    table = Table(
        title=f"Recall@{top_k} vs FAISS exact (higher = better ANN recall)",
        box=box.ROUNDED,
        show_lines=True,
    )
    table.add_column("Backend", style="bold")
    table.add_column("Mean Recall", justify="right")
    table.add_column("Min Recall",  justify="right")
    table.add_column("Queries",     justify="right")

    colors = {"weaviate": "blue", "pinecone": "green"}

    for name, data in backend_data.items():
        if name == "faiss" or not data["available"]:
            continue
        recalls = compute_recall(ground_truth, data["result_sets"], top_k)
        if not recalls:
            table.add_row(f"[dim]{name}[/]", "—", "—", "—")
            continue
        c = colors.get(name, "white")
        table.add_row(
            f"[{c}]{name}[/]",
            f"{np.mean(recalls)*100:.1f}%",
            f"{np.min(recalls)*100:.1f}%",
            str(len(recalls)),
        )
    console.print(table)


def print_per_query_table(
    queries: list[str],
    backend_data: dict[str, dict],
    ground_truth: list[set[str]],
    top_k: int,
) -> None:
    available_names = [n for n, d in backend_data.items() if d["available"]]

    table = Table(title="Per-Query Breakdown", box=box.SIMPLE, show_lines=False)
    table.add_column("Query", style="dim", max_width=40)
    for name in available_names:
        table.add_column(f"{name} ms", justify="right")
    for name in available_names:
        if name != "faiss":
            table.add_column(f"{name} recall", justify="right")

    for i, query in enumerate(queries):
        row = [query[:40]]
        for name in available_names:
            ms = backend_data[name]["latencies"][i] if i < len(backend_data[name]["latencies"]) else 0
            row.append(f"{ms:.2f}")
        for name in available_names:
            if name == "faiss":
                continue
            if i < len(backend_data[name]["result_sets"]):
                cand    = backend_data[name]["result_sets"][i]
                gt      = ground_truth[i] if i < len(ground_truth) else set()
                overlap = len(gt & cand)
                row.append(f"{overlap}/{top_k}")
            else:
                row.append("—")
        table.add_row(*row)

    console.print(table)


def main() -> None:
    parser = argparse.ArgumentParser(description="VecBench latency + recall benchmark")
    parser.add_argument(
        "--backends", nargs="+",
        choices=list(BACKENDS.keys()),
        default=list(BACKENDS.keys()),
        help="Backends to benchmark (default: all)",
    )
    parser.add_argument("--top-k", type=int, default=5, help="Results per query (default: 5)")
    parser.add_argument("--output", type=str, default=None, help="Save JSON report to file")
    args = parser.parse_args()

    top_k   = args.top_k
    queries = BENCHMARK_QUERIES

    console.print()
    console.print(Panel(
        f"[bold white]{len(queries)} queries  |  top_k={top_k}  |  backends: {', '.join(args.backends)}[/]",
        title="[cyan]VecBench Benchmark[/]",
        border_style="cyan",
    ))

    with console.status("[cyan]Embedding benchmark queries..."):
        query_vecs = embed_queries(queries)

    backend_data: dict[str, dict] = {}
    for name in args.backends:
        with console.status(f"Benchmarking [bold]{name}[/]..."):
            backend_data[name] = run_backend(name, query_vecs, top_k)

    # FAISS is ground truth for recall
    ground_truth: list[set[str]] = []
    if "faiss" in backend_data and backend_data["faiss"]["available"]:
        ground_truth = backend_data["faiss"]["result_sets"]

    console.print()
    print_latency_table(backend_data)
    console.print()

    if ground_truth:
        print_recall_table(backend_data, ground_truth, top_k)
        console.print()

    print_per_query_table(queries, backend_data, ground_truth, top_k)

    # JSON report
    if args.output:
        report = {
            "top_k":    top_k,
            "queries":  queries,
            "backends": {
                name: {
                    "available":       data["available"],
                    "latency_stats":   latency_stats(data["latencies"]),
                    "mean_recall":     float(np.mean(compute_recall(ground_truth, data["result_sets"], top_k)))
                                       if ground_truth and data["available"] and name != "faiss"
                                       else None,
                }
                for name, data in backend_data.items()
            },
        }
        out_path = Path(args.output)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(json.dumps(report, indent=2))
        console.print(f"\n[dim]✓ JSON report saved → {out_path}[/]")


if __name__ == "__main__":
    main()
