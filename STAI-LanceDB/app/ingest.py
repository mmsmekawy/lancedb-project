
import hashlib
import html
import re
import time

import lancedb
import pandas as pd
import torch
from sentence_transformers import SentenceTransformer


# Configuration
DB_PATH = "/app/data/lancedb"
DATASET_PATH = "/app/data/raw/ag_news_12k.parquet"

TABLE_NAME = "ag_news"
MODEL_NAME = "sentence-transformers/all-MiniLM-L6-v2"

BATCH_SIZE = 32
EMBEDDING_BATCH_SIZE = 16

LABELS = {
    0: "World",
    1: "Sports",
    2: "Business",
    3: "Sci/Tech",
}


def clean_text(text):
    text = html.unescape(str(text))
    text = re.sub(r"<[^>]+>", " ", text)
    text = re.sub(r"\s+", " ", text)
    return text.strip()


def make_id(text):
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def main():
    start_time = time.time()

    torch.set_num_threads(4)

    print("Reading dataset...")
    df = pd.read_parquet(DATASET_PATH)

    df["text"] = df["text"].apply(clean_text)
    df["label"] = df["label"].astype(int)

    df = df[df["text"] != ""].copy()
    df["article_id"] = df["text"].apply(make_id)
    df["category"] = df["label"].map(LABELS)

    print("Dataset rows:", len(df))
    print("Categories:")
    print(df["category"].value_counts())

    print("\nLoading embedding model...")
    model = SentenceTransformer(MODEL_NAME, device="cpu")
    model.max_seq_length = 256

    print("Embedding dimensions:", model.get_embedding_dimension())

    print("\nConnecting to LanceDB...")
    db = lancedb.connect(DB_PATH)

    if db.table_exists([TABLE_NAME]):
        table = db.open_table(TABLE_NAME)
        existing_ids = set(
            table.to_arrow().column("article_id").to_pylist()
        )
        print("Existing table found.")
    else:
        table = None
        existing_ids = set()
        print("Creating a new table.")

    pending = df[~df["article_id"].isin(existing_ids)]

    print("Already stored:", len(existing_ids))
    print("Remaining:", len(pending))

    total = len(pending)

    if total == 0:
        print("Everything is already ingested.")
        return

    for start in range(0, total, BATCH_SIZE):
        batch = pending.iloc[start:start + BATCH_SIZE]

        texts = batch["text"].tolist()

        embeddings = model.encode(
            texts,
            batch_size=EMBEDDING_BATCH_SIZE,
            convert_to_numpy=True,
            normalize_embeddings=True,
            show_progress_bar=False,
        )

        records = []

        for (_, row), embedding in zip(batch.iterrows(), embeddings):
            records.append({
                "article_id": row["article_id"],
                "text": row["text"],
                "label": int(row["label"]),
                "category": row["category"],
                "vector": embedding.tolist(),
            })

        if table is None:
            table = db.create_table(TABLE_NAME, records)
        else:
            table.add(records)

        existing_ids.update(batch["article_id"].tolist())

        completed = min(start + len(batch), total)

        print(
            f"Progress: {completed}/{total} "
            f"({completed / total * 100:.1f}%)"
        )

    elapsed = time.time() - start_time

    print("\nINGESTION COMPLETE")
    print("Table:", TABLE_NAME)
    print("Total rows:", table.count_rows())
    print("Vector dimensions:", len(records[0]["vector"]))
    print(f"Elapsed time: {elapsed:.2f} seconds")


if __name__ == "__main__":
    main()
