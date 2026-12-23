
import os
import lancedb
import time

DB_PATH = os.getenv("LANCEDB_PATH", "/app/data/lancedb")
TABLE_NAME = os.getenv("LANCEDB_TABLE", "ag_news")


def main():
    print("Connecting to LanceDB...")

    db = lancedb.connect(DB_PATH)
    table = db.open_table(TABLE_NAME)

    print("Rows:", table.count_rows())

    print("Creating Full-Text Search index on 'text'...")

    start = time.perf_counter()

    table.create_fts_index(
        "text",
        replace=True,
    )

    elapsed = time.perf_counter() - start

    print("FTS index created successfully.")
    print(f"Indexing time: {elapsed:.2f} seconds")


if __name__ == "__main__":
    main()
