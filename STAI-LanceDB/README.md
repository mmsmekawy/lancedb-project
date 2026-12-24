# STAI-LanceDB

A CPU-only article search demo built with LanceDB, FastAPI, and
`sentence-transformers/all-MiniLM-L6-v2`. The existing AG News table contains
12,000 articles in four categories, with 384-dimensional normalized vectors.
The presentation UI is a single-page vanilla HTML/CSS/JavaScript application
served directly by FastAPI; it adds no frontend framework or build step.

## Run the existing project

The Docker Compose service uses the existing persistent folders:

- `data/` is mounted at `/app/data` (LanceDB table and source data).
- `hf-cache/` is mounted at `/root/.cache/huggingface` (model files).

Build and start the API and frontend (this builds only the `lancedb` service;
it does not create, rebuild, or start an Ollama service):

```powershell
docker compose up -d --build --no-deps lancedb
docker compose logs -f lancedb
```

Open [http://localhost:8000](http://localhost:8000). API documentation is at
[http://localhost:8000/docs](http://localhost:8000/docs).

The API expects the existing table at `data/lancedb/ag_news.lance`. If the
table does not exist, place the source file at
`data/raw/ag_news_12k.parquet` and run the idempotent ingestion command:

```powershell
docker compose exec lancedb python -m app.ingest
```

If FTS was not created for this table, create it once:

```powershell
docker compose exec lancedb python -m app.create_fts_index
```

Do not run ingestion just to use search; the existing table and embeddings are
reused. The ingestion script skips article IDs already present.

## Search features

The frontend exposes exact vector search, ANN, BM25 full-text search, hybrid
search, and optional RAG. The corresponding API routes are:

| Route | Behavior |
| --- | --- |
| `GET /api/search?q=...` | Exact cosine KNN baseline |
| `GET /api/search/ann?q=...` | Approximate vector search (IVF-PQ) |
| `GET /api/search/fts?q=...` | Full-text search ranked by BM25 |
| `GET /api/search/hybrid?q=...` | Vector + BM25 results fused with RRF |
| `GET /api/versions` | Current table version history |
| `GET /api/rag?q=...` | RAG using local Ollama (optional) |
| `POST /api/rag/stream` | RAG progress events and streamed Ollama tokens (SSE) |

All search routes accept optional `category` and `limit` parameters.
The streaming route accepts JSON such as
`{"q":"What are technology companies doing with AI?","limit":5}` and returns
Server-Sent Events (`stage`, `retrieved`, `token`, `done`, or `error`). Stage
completion and elapsed times are emitted only after the corresponding query
encoding, LanceDB search, fusion, context, or Ollama operation completes.
Token event text concatenates exactly to the `answer` in the final `done`
event. Its numbered source map uses the same article IDs and order as
`results`. The existing non-streaming `/api/rag` response remains available
with its prior response shape.

Open the presentation UI at [http://localhost:8000](http://localhost:8000).
RAG is selected by default; exact vector, ANN, BM25 full-text, and hybrid
retrieval remain available from the search-method selector. The RAG view
shows real pipeline states, ranked source articles, vector/FTS contribution
ranks when returned by LanceDB, and clickable citations. Retrieval-only
methods explicitly do not claim LLM or pipeline progress.

### Build the ANN index

The indexed table has 12,000 rows and 384-dimensional vectors. The script
creates IVF-PQ with 16 partitions and 48 product-quantization sub-vectors. It
leaves an existing IVF-PQ vector index unchanged.

```powershell
docker compose exec lancedb python -m app.create_vector_index
```

Exact KNN remains available at `/api/search`; ANN uses four IVF probes. Index
construction changes the table's index metadata but does not re-embed or
re-ingest articles.
With only 12,000 rows, ANN can be slower than exact search because index
overhead can outweigh the reduced search work; the benchmark reports measured
latency and recall rather than assuming ANN is faster.

### Hybrid search and RRF

Hybrid search independently retrieves vector and BM25 candidates, then scores
each article using Reciprocal Rank Fusion:

```text
RRF(article) = sum(1 / (60 + rank_in_each_list))
```

The raw vector distances and BM25 scores are not directly comparable; RRF
combines their ranks instead.

### Version history and time travel

Every successful table write creates a version. The API lists versions at
`/api/versions`. The standalone example copies two existing rows into a
dedicated demo table, updates one, deletes the other, then reads the original
version. It does not update or delete from `ag_news`.

```powershell
docker compose exec lancedb python -m app.time_travel_demo
```

The demo table is named `ag_news_time_travel_demo` and is recreated when the
script is run again.

### Benchmark

Run the benchmark after creating both the ANN and FTS indexes:

```powershell
docker compose exec lancedb python -m app.benchmark
```

The script writes `data/benchmark_report.md`, a persistent, readable report
with median exact, ANN, BM25, and hybrid search latencies; ANN Recall@10 against
exact KNN; table version; and total Lance index-directory size. It uses five
queries and five timed repetitions per query. Search timings exclude embedding
generation.

Ingestion duration is recorded by `app.ingest` for future runs. The existing
12,000-row ingest happened before this metric was added, so its original
duration cannot be recovered without re-ingesting; the benchmark reports that
fact rather than inventing a measurement. Running ingestion when all rows are
already present records zero new rows and is not reported as full-dataset
ingestion time.

### RAG with the existing Ollama container

The `lancedb` Compose service calls the already-running `ollama` container
through Docker Desktop's host gateway:

```yaml
OLLAMA_BASE_URL: http://host.docker.internal:11434
OLLAMA_MODEL: qwen2.5:7b
```

The Compose file does not define an Ollama service or mount/change its
`ollama` volume. No model download is needed. The existing Ollama container
must publish port `11434` to the host for `host.docker.internal` to reach it.
Apply the app settings without starting or rebuilding Ollama:

```powershell
docker compose up -d --build --no-deps lancedb
```

`/api/rag` retrieves candidates through the same hybrid vector + BM25/RRF
function as `/api/search/hybrid`, sends those articles and IDs to
`qwen2.5:7b` through Ollama's `/api/generate` endpoint, and instructs the model
to answer only from that context with numbered citations. The API also returns
a `sources` array and appends a numbered article-ID source list to the answer;
the frontend displays those retrieved articles below the answer. If Ollama
cannot be reached, times out, or reports an unavailable model, `/api/rag`
returns HTTP `503`; Exact, ANN, FTS, and Hybrid search do not depend on Ollama.

#### Verify the existing Ollama setup (PowerShell)

Confirm the existing container is running and the requested model is already
installed:

```powershell
$ollamaRunning = docker inspect --format '{{.State.Running}}' ollama
if ($ollamaRunning -ne 'true') { throw 'The existing ollama container is not running.' }
docker exec ollama ollama list
```

Confirm FastAPI's container can reach Ollama and that the model appears in its
tags:

```powershell
docker compose exec -T lancedb python -c "import json,urllib.request; names=[m['name'] for m in json.load(urllib.request.urlopen('http://host.docker.internal:11434/api/tags',timeout=5)).get('models',[])]; print(names); assert 'qwen2.5:7b' in names, 'qwen2.5:7b is not available'"
```

Generate a RAG answer and verify each returned source reference appears in the
answer:

```powershell
$query = [uri]::EscapeDataString('What are technology companies doing?')
$rag = Invoke-RestMethod -Uri "http://localhost:8000/api/rag?q=$query&limit=3" -TimeoutSec 300
$rag.model
$rag.answer
$rag.sources | Format-Table reference, category, article_id
if (-not $rag.answer.Contains('[1]')) { throw 'The answer has no article references.' }
foreach ($source in $rag.sources) {
    if (-not $rag.answer.Contains($source.reference)) {
        throw "Missing source reference $($source.reference) in the answer."
    }
}
```

Finally, check that the non-RAG search endpoints still return results:

```powershell
$query = [uri]::EscapeDataString('technology')
$baseUrl = 'http://localhost:8000/api'
$routes = @('/search', '/search/ann', '/search/fts', '/search/hybrid')
foreach ($route in $routes) {
    $result = Invoke-RestMethod -Uri "${baseUrl}${route}?q=${query}&limit=3" -TimeoutSec 60
    if ($result.results.Count -eq 0) { throw "No results from $route" }
    Write-Host "$route returned $($result.results.Count) results"
}
```

## How LanceDB stores and searches the data

```text
FastAPI
  ├─ SentenceTransformer ── query vector ──┐
  └─ article query ── BM25 full text ─────┤
                                           v
                             LanceDB table: Arrow columns
                             ├─ article_id, text, category, label
                             ├─ 384-value vector column
                             ├─ vector index (IVF-PQ)
                             └─ full-text index
```

- **LanceDB architecture:** this app uses embedded LanceDB. The Python API
  reads and writes a local Lance table; FastAPI is the HTTP layer and the
  browser frontend is its client. Docker's bind-mounted `data/` keeps the
  database outside the container lifecycle.
- **Lance format and fragments:** Lance is a columnar on-disk format designed
  for analytical and ML data. A table version points to immutable data files
  grouped into fragments. Writes add new data/metadata versions rather than
  rewriting the full table each time. Fragmentation lets queries read relevant
  columns and row ranges without loading every field.
- **Vector storage:** each article row stores its normalized 384-dimensional
  embedding in the `vector` column alongside its text and metadata.
- **Exact KNN:** without an ANN index, LanceDB compares the query vector with
  stored vectors and returns the nearest results. This is the simple baseline
  and is used as the ground truth for benchmark Recall@K.
- **ANN and IVF-PQ:** IVF groups vectors into coarse partitions; search probes
  only selected partitions. Product quantization compresses vector
  representations into compact codes, reducing search work and index size at
  some cost to recall. `nprobes` controls the number of partitions searched.
- **FTS and BM25:** the full-text index on `text` supports lexical matching.
  BM25 scores relevance using term frequency and document statistics, which
  complements semantic vector similarity.
- **Hybrid retrieval:** vector similarity and BM25 find candidates for
  different reasons. RRF merges their ordered result lists without comparing
  incompatible distance and text-score scales.
- **Time travel:** table versions provide snapshots of committed changes.
  `list_versions()` displays history and opening a table at a historical
  version reads that snapshot without changing the current table.

## CPU and deployment notes

The embedding model is explicitly loaded with `device="cpu"`. Docker Compose
does not request GPU access. Keep the `data/` and `hf-cache/` bind mounts when
changing deployment settings so the table and cached model persist.
