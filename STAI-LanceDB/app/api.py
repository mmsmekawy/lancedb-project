from collections import Counter
from contextlib import asynccontextmanager
import json
import os
from pathlib import Path
import time
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen

import lancedb
from fastapi import FastAPI, HTTPException, Query
from fastapi.responses import FileResponse
from sentence_transformers import SentenceTransformer

from app.search_utils import reciprocal_rank_fusion


DB_PATH = os.getenv("LANCEDB_PATH", "/app/data/lancedb")
TABLE_NAME = os.getenv("LANCEDB_TABLE", "ag_news")
MODEL_NAME = os.getenv(
    "EMBEDDING_MODEL", "sentence-transformers/all-MiniLM-L6-v2"
)
OLLAMA_BASE_URL = os.getenv(
    "OLLAMA_BASE_URL", "http://host.docker.internal:11434"
).rstrip("/")
OLLAMA_MODEL = os.getenv("OLLAMA_MODEL", "qwen2.5:7b")
INDEX_HTML = Path(__file__).with_name("index.html")
runtime = {}


@asynccontextmanager
async def lifespan(app: FastAPI):
    try:
        model = SentenceTransformer(MODEL_NAME, device="cpu")
        model.max_seq_length = 256
        db = lancedb.connect(DB_PATH)
        table = db.open_table(TABLE_NAME)
        categories = Counter(
            table.to_arrow().column("category").to_pylist()
        )
        runtime.update(
            model=model,
            table=table,
            db=db,
            categories=categories,
            dimensions=model.get_embedding_dimension(),
            startup_error=None,
        )
    except Exception as error:
        runtime["startup_error"] = str(error)
    yield
    runtime.clear()


app = FastAPI(title="LanceDB Article Search", lifespan=lifespan)


def get_runtime():
    if runtime.get("startup_error"):
        raise HTTPException(status_code=503, detail=runtime["startup_error"])
    if not runtime:
        raise HTTPException(status_code=503, detail="Search service is starting.")
    return runtime


def validate_category(service, category):
    if category and category not in service["categories"]:
        raise HTTPException(status_code=400, detail="Unknown category.")


def apply_category_filter(query, category):
    if category:
        escaped_category = category.replace("'", "''")
        query = query.where(f"category = '{escaped_category}'")
    return query


def has_vector_ann_index(table):
    for index in table.list_indices():
        columns = getattr(index, "columns", None)
        index_type = getattr(index, "index_type", None)
        if isinstance(index, dict):
            columns = index.get("columns", columns)
            index_type = index.get("index_type", index_type)
        normalized_type = str(index_type).upper().split(".")[-1]
        if "vector" in (columns or []) and normalized_type in {
            "IVF_PQ", "IVF_FLAT"
        }:
            return True
    return False


def encode_query(service, query):
    return service["model"].encode(
        query,
        convert_to_numpy=True,
        normalize_embeddings=True,
    )


def serialize_version(version):
    if isinstance(version, dict):
        number = version.get("version")
        timestamp = version.get("timestamp")
    else:
        number = getattr(version, "version", None)
        timestamp = getattr(version, "timestamp", None)
    return {
        "version": int(number) if number is not None else None,
        "timestamp": str(timestamp) if timestamp is not None else None,
    }


@app.get("/", include_in_schema=False)
def home():
    return FileResponse(INDEX_HTML)


@app.get("/api/health")
def health():
    return {
        "ready": bool(runtime.get("table")),
        "table": TABLE_NAME,
        "error": runtime.get("startup_error"),
    }


@app.get("/api/stats")
def stats():
    service = get_runtime()
    vector_index = next(
        (
            index for index in service["table"].list_indices()
            if "vector" in (
                index.get("columns", [])
                if isinstance(index, dict)
                else getattr(index, "columns", [])
            )
        ),
        None,
    )
    index_type = None
    if vector_index is not None:
        index_type = (
            vector_index.get("index_type")
            if isinstance(vector_index, dict)
            else getattr(vector_index, "index_type", None)
        )
    return {
        "table": TABLE_NAME,
        "rows": service["table"].count_rows(),
        "dimensions": service["dimensions"],
        "index": {
            "type": str(index_type).upper().split(".")[-1]
            if index_type is not None
            else None,
            "vector_column": "vector",
        },
        "categories": [
            {"name": name, "count": count}
            for name, count in sorted(service["categories"].items())
        ],
    }


@app.get("/api/search")
def search(
    q: str = Query(min_length=2, max_length=500),
    category: str | None = None,
    limit: int = Query(default=8, ge=1, le=20),
):
    service = get_runtime()
    validate_category(service, category)

    started = time.perf_counter()
    vector = encode_query(service, q)
    query = (
        service["table"]
        .search(vector)
        .distance_type("cosine")
        .bypass_vector_index()
    )
    rows = apply_category_filter(query, category).limit(limit).to_list()
    elapsed_ms = (time.perf_counter() - started) * 1000
    return {
        "query": q,
        "method": "exact_vector_search",
        "elapsed_ms": round(elapsed_ms, 2),
        "results": [
            {
                "article_id": row["article_id"],
                "category": row["category"],
                "text": row["text"],
                "distance": round(float(row["_distance"]), 4),
            }
            for row in rows
        ],
    }



@app.get("/api/search/fts")
def full_text_search(
    q: str = Query(min_length=2, max_length=500),
    category: str | None = None,
    limit: int = Query(default=8, ge=1, le=20),
):
    service = get_runtime()
    validate_category(service, category)

    started = time.perf_counter()
    query = service["table"].search(
        q,
        query_type="fts",
    )
    rows = apply_category_filter(query, category).limit(limit).to_list()
    elapsed_ms = (time.perf_counter() - started) * 1000

    return {
        "query": q,
        "method": "full_text_search",
        "ranking": "BM25",
        "elapsed_ms": round(elapsed_ms, 2),
        "results": [
            {
                "article_id": row["article_id"],
                "category": row["category"],
                "text": row["text"],
                "score": round(float(row["_score"]), 4),
            }
            for row in rows
        ],
    }


@app.get("/api/search/ann")
def ann_search(
    q: str = Query(min_length=2, max_length=500),
    category: str | None = None,
    limit: int = Query(default=8, ge=1, le=20),
):
    service = get_runtime()
    validate_category(service, category)
    if not has_vector_ann_index(service["table"]):
        raise HTTPException(
            status_code=503,
            detail="No supported vector ANN index is available. "
            "Run `python -m app.create_vector_index` first.",
        )

    started = time.perf_counter()
    query = service["table"].search(encode_query(service, q))
    query = query.distance_type("cosine").nprobes(4)
    rows = apply_category_filter(query, category).limit(limit).to_list()
    elapsed_ms = (time.perf_counter() - started) * 1000
    return {
        "query": q,
        "method": "ann_vector_search",
        "elapsed_ms": round(elapsed_ms, 2),
        "results": [
            {
                "article_id": row["article_id"],
                "category": row["category"],
                "text": row["text"],
                "distance": round(float(row["_distance"]), 4),
            }
            for row in rows
        ],
    }


def hybrid_results(service, query_text, vector, category, limit):
    candidate_limit = min(max(limit * 4, limit), 80)
    vector_query = service["table"].search(vector).distance_type("cosine")
    vector_rows = (
        apply_category_filter(vector_query, category)
        .limit(candidate_limit)
        .to_list()
    )
    text_query = service["table"].search(query_text, query_type="fts")
    text_rows = (
        apply_category_filter(text_query, category)
        .limit(candidate_limit)
        .to_list()
    )
    return reciprocal_rank_fusion(
        vector_rows,
        text_rows,
        limit=limit,
    )


@app.get("/api/search/hybrid")
def hybrid_search(
    q: str = Query(min_length=2, max_length=500),
    category: str | None = None,
    limit: int = Query(default=8, ge=1, le=20),
):
    service = get_runtime()
    validate_category(service, category)

    started = time.perf_counter()
    vector = encode_query(service, q)
    rows = hybrid_results(service, q, vector, category, limit)
    elapsed_ms = (time.perf_counter() - started) * 1000
    return {
        "query": q,
        "method": "hybrid_search",
        "ranking": "Reciprocal Rank Fusion",
        "elapsed_ms": round(elapsed_ms, 2),
        "results": rows,
    }


@app.get("/api/rag")
def rag(
    q: str = Query(min_length=2, max_length=500),
    category: str | None = None,
    limit: int = Query(default=5, ge=1, le=8),
):
    service = get_runtime()
    validate_category(service, category)

    started = time.perf_counter()
    vector = encode_query(service, q)
    sources = hybrid_results(service, q, vector, category, limit)
    if not sources:
        raise HTTPException(status_code=404, detail="No relevant articles found.")

    context = "\n\n".join(
        f"[{position}] Article ID: {source['article_id']}\n"
        f"Category: {source['category']}\n{source['text']}"
        for position, source in enumerate(sources, start=1)
    )
    prompt = (
        "Answer the question using only the supplied news articles. "
        "If they do not contain the answer, say that the articles do not "
        "provide enough information. Cite each factual statement with the "
        "article reference shown in square brackets (for example [1]). "
        "Do not invent references or use outside knowledge.\n\n"
        f"Question: {q}\n\nArticles:\n{context}\n\nAnswer:"
    )
    request = Request(
        f"{OLLAMA_BASE_URL}/api/generate",
        data=json.dumps(
            {"model": OLLAMA_MODEL, "prompt": prompt, "stream": False}
        ).encode("utf-8"),
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    try:
        with urlopen(request, timeout=300) as response:
            payload = json.loads(response.read().decode("utf-8"))
    except TimeoutError as error:
        raise HTTPException(
            status_code=503,
            detail="Ollama did not respond before the request timed out.",
        ) from error
    except HTTPError as error:
        raise HTTPException(
            status_code=503,
            detail=(
                f"Ollama returned HTTP {error.code}; verify the server and "
                f"that model '{OLLAMA_MODEL}' is available."
            ),
        ) from error
    except URLError as error:
        raise HTTPException(
            status_code=503,
            detail=(
                "Ollama is unavailable at "
                f"{OLLAMA_BASE_URL}; verify the container and port 11434."
            ),
        ) from error
    except (UnicodeDecodeError, json.JSONDecodeError) as error:
        raise HTTPException(
            status_code=502,
            detail="The configured local LLM returned an invalid response.",
        ) from error

    if not isinstance(payload, dict):
        raise HTTPException(
            status_code=502,
            detail="The configured local LLM returned an invalid response.",
        )
    answer = payload.get("response")
    if not isinstance(answer, str) or not answer.strip():
        raise HTTPException(
            status_code=502,
            detail="The configured local LLM returned no answer.",
        )
    answer = answer.strip()
    references = [
        {
            "reference": f"[{position}]",
            "article_id": source["article_id"],
            "category": source["category"],
        }
        for position, source in enumerate(sources, start=1)
    ]
    answer += "\n\nSources:\n" + "\n".join(
        f"{source['reference']} {source['category']} "
        f"(article_id: {source['article_id']})"
        for source in references
    )
    return {
        "query": q,
        "method": "rag",
        "model": OLLAMA_MODEL,
        "elapsed_ms": round((time.perf_counter() - started) * 1000, 2),
        "answer": answer,
        "sources": references,
        "results": sources,
    }


@app.get("/api/versions")
def table_versions():
    service = get_runtime()
    versions = service["table"].list_versions()
    return {
        "table": TABLE_NAME,
        "versions": [serialize_version(version) for version in versions],
    }
