import os

import lancedb


DB_PATH = os.getenv("LANCEDB_PATH", "/app/data/lancedb")
TABLE_NAME = os.getenv("LANCEDB_TABLE", "ag_news")
VECTOR_COLUMN = "vector"
NUM_PARTITIONS = 16
NUM_SUB_VECTORS = 48


def has_vector_index(table):
    for index in table.list_indices():
        columns = getattr(index, "columns", None)
        index_type = getattr(index, "index_type", None)
        if isinstance(index, dict):
            columns = index.get("columns", columns)
            index_type = index.get("index_type", index_type)
        if (
            VECTOR_COLUMN in (columns or [])
            and str(index_type).upper().endswith("IVF_PQ")
        ):
            return True
    return False


def main():
    db = lancedb.connect(DB_PATH)
    table = db.open_table(TABLE_NAME)
    if has_vector_index(table):
        print("An IVF-PQ index on 'vector' already exists; leaving it unchanged.")
        return
    if table.count_rows() < NUM_PARTITIONS:
        raise ValueError(
            f"IVF-PQ needs at least {NUM_PARTITIONS} rows to train; "
            f"the table has {table.count_rows()}."
        )

    table.create_index(
        vector_column_name=VECTOR_COLUMN,
        index_type="IVF_PQ",
        metric="cosine",
        num_partitions=NUM_PARTITIONS,
        num_sub_vectors=NUM_SUB_VECTORS,
    )
    print(
        f"Created IVF-PQ index on '{VECTOR_COLUMN}' "
        f"({NUM_PARTITIONS} partitions, {NUM_SUB_VECTORS} sub-vectors)."
    )


if __name__ == "__main__":
    main()
