
import lancedb
from sentence_transformers import SentenceTransformer

DB_PATH = "/app/data/lancedb"
TABLE_NAME = "jokes_384"
MODEL_NAME = "sentence-transformers/all-MiniLM-L6-v2"

print("Loading embedding model...")

model = SentenceTransformer(MODEL_NAME, device="cpu")

print("Embedding model loaded!")
print("Dimensions:", model.get_embedding_dimension())

# Our dataset
jokes = [
    {
        "id": 1,
        "joke": "Why do programmers prefer dark mode?",
        "punchline": "Because light attracts bugs.",
        "category": "Programming"
    },
    {
        "id": 2,
        "joke": "Why did the database administrator leave?",
        "punchline": "Because he lost his relationships.",
        "category": "Database"
    },
    {
        "id": 3,
        "joke": "Why was the computer cold?",\
        "punchline": "It left its Windows open.",
        "category": "Programming"
    },
    {
        "id": 4,
        "joke": "Why did the Python developer wear glasses?",
        "punchline": "Because he couldn't C.",
        "category": "Programming"
    },
    {
        "id": 5,
        "joke": "Why don't scientists trust atoms?",
        "punchline": "Because they make up everything.",
        "category": "Science"
    },
    {
        "id": 6,
        "joke": "Why was the math book sad?",
        "punchline": "Because it had too many problems.",
        "category": "Math"
    },
    {
        "id": 7,
        "joke": "What is a computer's favorite snack?",
        "punchline": "Microchips.",
        "category": "Technology"
    },
    {
        "id": 8,
        "joke": "Why did the developer go broke?",
        "punchline": "Because he used up all his cache.",
        "category": "Programming"
    }
]

# Connect
db = lancedb.connect(DB_PATH)

# Create a separate table for real 384D embeddings
if TABLE_NAME not in db:
    
    texts = [
        f"{j['joke']} {j['punchline']} Category: {j['category']}"
        for j in jokes
    ]

    embeddings = model.encode(
        texts,
        normalize_embeddings=True
    )

    records = []

    for joke, embedding in zip(jokes, embeddings):
        records.append({
            **joke,
            "vector": embedding.tolist()
        })

    table = db.create_table(TABLE_NAME, records)
    print("Created real embedding table!")

else:
    table = db.open_table(TABLE_NAME)
    print("Opened existing embedding table!")

print("Rows:", table.count_rows())

# Inspect actual vector dimensions
first_record = table.to_arrow().slice(0, 1).to_pylist()[0]

print("Vector dimensions:", len(first_record["vector"]))

# Semantic search
query = "A joke about software engineers and bugs"

query_vector = model.encode(
    query,
    normalize_embeddings=True
).tolist()

results = (
    table.search(query_vector)
    .distance_type("cosine")
    .limit(5)
    .to_list()
)

print("\nSEMANTIC SEARCH RESULTS")

for result in results:
    print("\nJoke:", result["joke"])
    print("Punchline:", result["punchline"])
    print("Category:", result["category"])
    print("Cosine distance:", result["_distance"])

# Metadata filtering
print("\nPROGRAMMING JOKES")

results = (
    table.search()
    .where("category = 'Programming'")
    .limit(10)
    .to_list()
)

for result in results:
    print(result["joke"])

