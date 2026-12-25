# STAI-LanceDB
### Semantic Search & Full-Text Retrieval with LanceDB

A Dockerized semantic search application built with **LanceDB, Sentence Transformers, FastAPI, and Docker**. The project demonstrates vector storage, similarity search, metadata filtering, and BM25-based full-text retrieval through a web interface.

---

## Overview

STAI-LanceDB explores how modern vector databases support AI-powered information retrieval.

The project uses the **AG News dataset** to build a searchable collection of news articles. Each article is represented by a dense vector embedding and stored alongside its original text and metadata in LanceDB.

Users can search the collection using two retrieval methods:

- **Semantic Search:** Retrieves articles based on vector similarity and contextual meaning.
- **Full-Text Search:** Uses BM25-based lexical retrieval to find relevant articles based on matching terms.

A FastAPI backend exposes the retrieval functionality through REST endpoints, while a lightweight web interface provides an interactive search experience.

## Key Features

- Persistent vector storage using LanceDB.
- Dense text embeddings using Sentence Transformers.
- 384-dimensional normalized vector representations.
- Exact cosine-based vector similarity search.
- Metadata-based category filtering.
- Full-text search using LanceDB FTS and BM25-style ranking.
- FastAPI REST API.
- Interactive web-based search interface.
- Dockerized deployment.
- Persistent Docker volumes for database files and model cache.

## Architecture

```text
                  User
                   |
                   v
            Web Interface
                   |
                   v
              FastAPI
                   |
          +--------+--------+
          |                 |
          v                 v
    Semantic Search    Full-Text Search
          |                 |
          v                 v
    Query Embedding    FTS / BM25 Index
          |                 |
          v                 v
      LanceDB Table    LanceDB FTS
          |                 |
          +--------+--------+
                   |
                   v
             Search Results
                   |
                   v
              Web Interface
```

### Technology Stack

| Component | Technology |
|---|---|
| Programming Language | Python |
| Vector Database | LanceDB |
| Embedding Model | Sentence Transformers |
| Model | all-MiniLM-L6-v2 |
| Embedding Dimensions | 384 |
| Backend | FastAPI |
| Full-Text Retrieval | LanceDB FTS / BM25 |
| Frontend | HTML, CSS, JavaScript |
| Deployment | Docker & Docker Compose |

---

## Data Pipeline

The project follows a straightforward retrieval pipeline:

1. **Dataset Ingestion:** Load and prepare AG News records.
2. **Preprocessing:** Prepare article text and associated metadata.
3. **Embedding Generation:** Encode text using `all-MiniLM-L6-v2`.
4. **Vector Storage:** Store embeddings and associated records in LanceDB.
5. **Indexing:** Build a full-text search index on the article text.
6. **Retrieval:** Process incoming queries using semantic or lexical search.
7. **Filtering:** Apply optional category filters.
8. **Response:** Return ranked articles and their corresponding scores.

### Embedding Model

We use:

`sentence-transformers/all-MiniLM-L6-v2`

The model generates a dense vector with 384 dimensions for each input text.

Conceptually:

```text
Article Text
     |
     v
Sentence Transformer
     |
     v
384-D Embedding
     |
     v
LanceDB Vector Column
```

The embeddings are normalized before storage in the implemented pipeline.

---

## LanceDB Storage

LanceDB is used as the persistent storage and retrieval layer.

The database is stored inside the Docker container at:

```text
/app/data/lancedb
```

The primary AG News table is:

```text
ag_news
```

The database stores vector representations alongside the corresponding article data and metadata.

### Persistent Storage

The Docker Compose configuration mounts:

```yaml
volumes:
  - ./data:/app/data
```

This maps the host's `data` directory to `/app/data` inside the container.

Consequently, the database files remain on the host filesystem even when the application container is recreated.

The project also mounts the Hugging Face cache:

```yaml
- ./hf-cache:/root/.cache/huggingface
```

This avoids repeatedly downloading cached model assets.

---

## Search Methods

### 1. Semantic Search

Semantic search retrieves documents based on their vector representations rather than requiring exact keyword matches.

The process:

```text
User Query
    |
    v
Embedding Model
    |
    v
Query Vector
    |
    v
LanceDB Vector Search
    |
    v
Nearest Neighbors
    |
    v
Ranked Articles
```

The application uses cosine-based vector retrieval.

A simplified representation:

```python
results = (
    table.search(query_vector)
    .limit(8)
    .to_list()
)
```

The actual implementation also supports category-based filtering.

### 2. Full-Text Search (BM25)

Semantic retrieval is useful for discovering related concepts, but exact technical terms and keywords can be important.

The project therefore includes a full-text search index.

The index configuration:

| Property | Value |
|---|---|
| Index Name | `text_idx` |
| Indexed Column | `text` |
| Retrieval Method | BM25-style FTS |
| Indexed Rows | 12,000 |

BM25 is a lexical ranking algorithm that considers factors such as term frequency, document frequency, and document length.

It is particularly useful when users search for specific words or expressions.

### 3. Metadata Filtering

Search requests can optionally include a category filter.

For example:

```text
Search Query: technology advancements
Category: Sci/Tech
```

This allows the retrieval system to narrow its search results to a particular category.

---

## REST API

The FastAPI backend exposes the following endpoints:

| Endpoint | Method | Description |
|---|---|---|
| `/` | GET | Serves the web interface |
| `/api/health` | GET | Checks application and index readiness |
| `/api/stats` | GET | Returns collection statistics |
| `/api/search` | GET | Performs semantic vector search |
| `/api/search/fts` | GET | Performs BM25 full-text search |

### Semantic Search Example

```http
GET /api/search?q=artificial%20intelligence&limit=8
```

Optional category filtering:

```http
GET /api/search?q=technology&limit=8&category=Sci/Tech
```

### Full-Text Search Example

```http
GET /api/search/fts?q=artificial%20intelligence&limit=8
```

### Health Check

```http
GET /api/health
```

### Collection Statistics

```http
GET /api/stats
```

The frontend displays collection statistics, search results, retrieval scores, and query execution time.

---

## Docker Deployment

The project is deployed using Docker Compose.

### Prerequisites

- Docker Desktop or Docker Engine.
- Docker Compose.
- Sufficient disk space for the dataset and embedding model.

### Project Structure

```text
STAI-LanceDB/
│
├── app/
│   └── main.py
│
├── data/
│   └── lancedb/
│
├── hf-cache/
│
├── docker-compose.yaml
│
└── README.md
```

Additional ingestion, indexing, and frontend files are part of the project implementation.

### Start the Application

From the project parent directory:

```bash
docker compose -f "STAI-LanceDB/docker-compose.yaml" up -d --build
```

### Check Container Status

```bash
docker compose -f "STAI-LanceDB/docker-compose.yaml" ps -a
```

### View Application Logs

```bash
docker compose -f "STAI-LanceDB/docker-compose.yaml" logs -f
```

### Access the Application

Open:

```text
http://localhost:8000
```

### Persistent Storage

The application uses Docker bind mounts to preserve:

- LanceDB database files.
- Hugging Face model cache.

Rebuilding or recreating the application container does not automatically remove these host directories.

---

## Implementation Results

The following results were recorded during project validation.

### Full-Text Indexing

| Metric | Result |
|---|---:|
| Indexed Rows | 12,000 |
| Unindexed Rows | 0 |
| Index Size | 1.44 MB |
| Indexing Time | 1.38 seconds |
| Index Name | `text_idx` |
| Small Fragments Warning | 375 |

All 12,000 records were successfully indexed in the recorded indexing run.

The small-fragments warning indicates that the dataset contains many small data fragments, which is worth considering when optimizing storage layout and query performance.

### Semantic Retrieval Validation

A separate validation run used a small collection of 8 records.

| Metric | Result |
|---|---:|
| Records | 8 |
| Embedding Dimensions | 384 |
| Semantic Distance Range | 0.59136 – 0.75658 |
| Category Filtering | 4 matching records |
| Process Exit Code | 0 |

These are validation results from a separate experiment and should not be interpreted as AG News benchmark results.

---

## Current Implementation Scope

The implemented project demonstrates:

- Persistent LanceDB table storage.
- Dense vector embeddings.
- Exact cosine-based semantic retrieval.
- Category-based metadata filtering.
- Full-text search using BM25-style ranking.
- FastAPI integration.
- Docker deployment.
- Interactive web search.

The following are additional topics for future development and are not claimed as implemented features:

- ANN indexing and IVF/PQ optimization.
- Hybrid vector + FTS retrieval using Reciprocal Rank Fusion (RRF).
- Advanced retrieval benchmarking and Recall@K evaluation.
- Automated historical version comparison and time-travel workflows.

---

## Why LanceDB?

LanceDB provides an embedded-first architecture built on the Lance columnar data format.

Its design is particularly relevant to AI applications that need to manage vectors, metadata, and multimodal data together.

Important capabilities include:

- Columnar data storage.
- Vector similarity search.
- Full-text search.
- Metadata filtering.
- Versioned datasets.
- Local filesystem and object-storage support.

This project demonstrates how LanceDB can serve as the retrieval layer of a practical AI-powered search application.

---

## References

- [LanceDB Documentation](https://docs.lancedb.com/)
- [Lance Format](https://lance.org/)
- [Sentence Transformers](https://sbert.net/)
- [FastAPI Documentation](https://fastapi.tiangolo.com/)
- [Docker Documentation](https://docs.docker.com/)
- [AG News Dataset](https://huggingface.co/datasets/fancyzhx/ag_news)

---

## Project

**STAI-LanceDB — Vector Databases & Semantic Search**

A practical implementation exploring vector databases, semantic retrieval, lexical search, and Docker-based deployment.
