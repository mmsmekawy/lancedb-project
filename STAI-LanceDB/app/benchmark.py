import json
import os
from pathlib import Path
import statistics
import time

import lancedb
from sentence_transformers import SentenceTransformer

from app.search_utils import reciprocal_rank_fusion


DB_PATH = os.getenv("LANCEDB_PATH", "/app/data/lancedb")
TABLE_NAME = os.getenv("LANCEDB_TABLE", "ag_news")
MODEL_NAME = os.getenv(
    "EMBEDDING_MODEL", "sentence-transformers/all-MiniLM-L6-v2"
)
QUERIES = [
    "technology companies investing in artificial intelligence",
    "international relations and conflict",
    "professional athletes and championship games",
    "business markets and corporate earnings",
    "scientific discoveries and new technology",
]
K = 10
REPEATS = 5


def median_latency_ms(operation):
    operation()
    samples = []
    for _ in range(REPEATS):
        started = time.perf_counter()
        operation()
        samples.append((time.perf_counter() - started) * 1000)
    return statistics.median(samples)


def index_size_bytes(table_path):
    index_path = table_path / "_indices"
    if not index_path.exists():
        return 0
    return sum(
        path.stat().st_size
        for path in index_path.rglob("*")
        if path.is_file()
    )


def get_version_number(version):
    if isinstance(version, dict):
        return int(version["version"])
    return int(version.version)


def has_vector_index(table):
    for index in table.list_indices():
        columns = getattr(index, "columns", None)
        index_type = getattr(index, "index_type", None)
        if isinstance(index, dict):
            columns = index.get("columns", columns)
            index_type = index.get("index_type", index_type)
        if (
            "vector" in (columns or [])
            and str(index_type).upper().split(".")[-1]
            in {"IVF_PQ", "IVF_FLAT"}
        ):
            return True
    return False


def main():
    db = lancedb.connect(DB_PATH)
    table = db.open_table(TABLE_NAME)
    if not has_vector_index(table):
        raise RuntimeError(
            "No vector ANN index found. Run "
            "`python -m app.create_vector_index` before benchmarking."
        )
    model = SentenceTransformer(MODEL_NAME, device="cpu")
    model.max_seq_length = 256
    results = {
        "exact": [],
        "ann": [],
        "bm25": [],
        "hybrid": [],
    }
    recalls = []

    for text in QUERIES:
        vector = model.encode(
            text,
            convert_to_numpy=True,
            normalize_embeddings=True,
        )
        exact_rows = (
            table.search(vector)
            .distance_type("cosine")
            .bypass_vector_index()
            .limit(K)
            .to_list()
        )
        ann_rows = (
            table.search(vector)
            .distance_type("cosine")
            .nprobes(4)
            .limit(K)
            .to_list()
        )

        results["exact"].append(
            median_latency_ms(
                lambda: table.search(vector)
                .distance_type("cosine")
                .bypass_vector_index()
                .limit(K)
                .to_list()
            )
        )
        results["ann"].append(
            median_latency_ms(
                lambda: table.search(vector)
                .distance_type("cosine")
                .nprobes(4)
                .limit(K)
                .to_list()
            )
        )
        results["bm25"].append(
            median_latency_ms(
                lambda: table.search(text, query_type="fts")
                .limit(K)
                .to_list()
            )
        )
        results["hybrid"].append(
            median_latency_ms(
                lambda: reciprocal_rank_fusion(
                    table.search(vector)
                    .distance_type("cosine")
                    .limit(K * 4)
                    .to_list(),
                    table.search(text, query_type="fts")
                    .limit(K * 4)
                    .to_list(),
                    limit=K,
                )
            )
        )
        exact_ids = {row["article_id"] for row in exact_rows}
        ann_ids = {row["article_id"] for row in ann_rows}
        recalls.append(len(exact_ids & ann_ids) / K)

    metrics_path = Path(DB_PATH).parent / "ingestion_metrics.json"
    ingestion_note = "Not recorded; benchmark did not re-ingest existing data."
    if metrics_path.exists():
        ingestion = json.loads(metrics_path.read_text(encoding="utf-8"))
        if ingestion["rows_added"] > 0:
            ingestion_note = (
                f"{ingestion['elapsed_seconds']:.2f} seconds "
                f"({ingestion['rows_added']} rows added; "
                f"{ingestion['total_rows']} rows total)"
            )
        else:
            ingestion_note = (
                "No rows added in the last ingestion run; "
                "elapsed time is not presented as dataset ingestion time."
            )

    table_path = Path(DB_PATH) / f"{TABLE_NAME}.lance"
    versions = table.list_versions()
    latest_version = max(get_version_number(v) for v in versions)
    lines = [
        "# LanceDB benchmark report",
        "",
        f"- Table: `{TABLE_NAME}`",
        f"- Rows: {table.count_rows():,}",
        f"- Current table version: {latest_version}",
        f"- Queries: {len(QUERIES)} (median of {REPEATS} runs per query)",
        f"- K: {K}",
        f"- Ingestion: {ingestion_note}",
        f"- Total index directory size: "
        f"{index_size_bytes(table_path) / (1024 * 1024):.2f} MiB",
        "",
        "| Search method | Median latency (ms) |",
        "| --- | ---: |",
    ]
    for name in ("exact", "ann", "bm25", "hybrid"):
        lines.append(
            f"| {name} | {statistics.median(results[name]):.2f} |"
        )
    lines.extend(
        [
            "",
            f"- ANN Recall@{K} against exact KNN: "
            f"{statistics.mean(recalls):.3f}",
            "",
            "Search timings cover LanceDB query execution and RRF; embedding "
            "generation is excluded. Hardware, cache state, and index settings "
            "affect the results.",
            "",
        ]
    )

    report_path = Path(DB_PATH).parent / "benchmark_report.md"
    report_path.write_text("\n".join(lines), encoding="utf-8")
    print(f"Saved benchmark report to {report_path}")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
