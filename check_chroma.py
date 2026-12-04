from pathlib import Path

import chromadb

database_path = (
    Path(__file__).resolve().parent
    / "data"
    / "chroma_db"
)

client = chromadb.PersistentClient(path=str(database_path))

collection = client.get_collection(
    name="vue_docs",
    embedding_function=None,
)

print("Stored chunks:", collection.count())

saved_data = collection.get(include=["metadatas"])

sources = sorted({
    metadata["source"]
    for metadata in saved_data["metadatas"]
})

print("Unique sources:", len(sources))

for source in sources:
    print(source)