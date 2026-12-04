import json
from pathlib import Path

import chromadb

project_folder = Path(__file__).resolve().parent

# Read the saved chunks and embeddings.
index_path = project_folder / "data" / "index.json"

with index_path.open("r", encoding="utf-8") as file:
    index_data = json.load(file)

records = index_data["chunks"]

if not records:
    raise ValueError("The index contains no chunks.")

ids = [str(record["chunk_id"]) for record in records]

if len(ids) != len(set(ids)):
    raise ValueError("Chunk IDs must be unique.")

# Create a database that saves its data on disk.
client = chromadb.PersistentClient(
    path=str(project_folder / "data" / "chroma_db")
)

collection = client.get_or_create_collection(
    name="vue_docs",
    embedding_function=None,
    configuration={"hnsw": {"space": "cosine"}},
    metadata={
        "embedding_model": index_data["embedding_model"]
    },
)

# Copy existing embeddings in small batches.
for start in range(0, len(records), 100):
    batch = records[start:start + 100]

    collection.upsert(
        ids=[str(record["chunk_id"]) for record in batch],
        documents=[record["text"] for record in batch],
        embeddings=[record["embedding"] for record in batch],
        metadatas=[
            {"source": record["source"]}
            for record in batch
        ],
    )

print("Chunks stored in Chroma:", collection.count())