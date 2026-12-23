import time

import lancedb
from sentence_transformers import SentenceTransformer


DB_PATH = "/app/data/lancedb"
TABLE_NAME = "ag_news"
MODEL_NAME = "sentence-transformers/all-MiniLM-L6-v2"

QUERY = "Technology companies are investing in artificial intelligence."


def main():
    print("Loading embedding model...")

    model = SentenceTransformer(MODEL_NAME, device="cpu")
    model.max_seq_length = 256

    print("Opening LanceDB...")

    db = lancedb.connect(DB_PATH)
    table = db.open_table(TABLE_NAME)

    print("Rows:", table.count_rows())

    # Convert the query text into a 384-dimensional vector.
    query_vector = model.encode(
        [QUERY],
        convert_to_numpy=True,
        normalize_embeddings=True,
    )[0]

    print("\nQuery:", QUERY)
    print("Vector dimensions:", len(query_vector))

    # Search without an ANN index: exact KNN.
    start = time.perf_counter()

    results = (
        table.search(query_vector)
        .distance_type("cosine")
        .bypass_vector_index()
        .limit(5)
        .to_list()
    )

    elapsed = (time.perf_counter() - start) * 1000

    print(f"\nSearch time: {elapsed:.2f} ms")
    print("\nTOP 5 RESULTS\n")

    for i, result in enumerate(results, start=1):
        print(f"Result {i}")
        print("Category:", result["category"])
        print("Distance:", round(result["_distance"], 4))
        print("Article:", result["text"][:400])
        print("-" * 70)


if __name__ == "__main__":
    main()