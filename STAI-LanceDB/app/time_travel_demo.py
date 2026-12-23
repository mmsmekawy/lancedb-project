import os

import lancedb


DB_PATH = os.getenv("LANCEDB_PATH", "/app/data/lancedb")
TABLE_NAME = os.getenv("LANCEDB_TABLE", "ag_news")
DEMO_TABLE = "ag_news_time_travel_demo"


def main():
    db = lancedb.connect(DB_PATH)
    source = db.open_table(TABLE_NAME)
    records = source.to_arrow().slice(0, 2).to_pylist()
    if len(records) < 2:
        raise ValueError("The source table needs at least two rows.")

    # This demo only overwrites its dedicated two-row table, never ag_news.
    demo = db.create_table(DEMO_TABLE, data=records, mode="overwrite")
    original_version = demo.version

    updated_id = records[0]["article_id"]
    deleted_id = records[1]["article_id"]
    demo.update(
        where=f"article_id = '{updated_id}'",
        values={"category": "Version Demo"},
    )
    after_update = demo.version
    demo.delete(where=f"article_id = '{deleted_id}'")

    older_table = db.open_table(DEMO_TABLE, version=original_version)
    print("Demo table:", DEMO_TABLE)
    print("Original version:", original_version)
    print("Version after update:", after_update)
    print("Current versions:", demo.list_versions())
    print("Current rows after update and delete:", demo.count_rows())
    print(
        "Rows at original version:",
        older_table.count_rows(),
    )
    print(
        "Original first-row category:",
        older_table.to_arrow().slice(0, 1).to_pylist()[0]["category"],
    )


if __name__ == "__main__":
    main()
