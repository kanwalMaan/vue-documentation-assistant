import json
import math
from pathlib import Path
import tomllib
from langchain_openai import OpenAIEmbeddings
import chromadb

index_path = (
    Path(__file__).resolve().parent
    / "data"
    / "index.json"
)

with index_path.open("r", encoding="utf-8") as file:
    index_data = json.load(file)

records = index_data["chunks"]


def cosine_similarity(vector_a, vector_b):
    if len(vector_a) != len(vector_b):
        raise ValueError("Embedding lengths must match.")

    dot_product = sum(
        a * b for a, b in zip(vector_a, vector_b)
    )

    length_a = math.sqrt(sum(a * a for a in vector_a))
    length_b = math.sqrt(sum(b * b for b in vector_b))

    if length_a == 0 or length_b == 0:
        return 0.0

    return dot_product / (length_a * length_b)

def search_documents(question, embedding_model, top_k=3):
    question = question.strip()

    if not question:
        raise ValueError("Please enter a question.")

    if not isinstance(top_k, int) or not 1 <= top_k <= 10:
        raise ValueError("top_k must be between 1 and 10.")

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

    count = collection.count()

    if count == 0:
        raise ValueError("The Chroma collection is empty.")

    question_vector = embedding_model.embed_query(question)

    matches = collection.query(
        query_embeddings=[question_vector],
        n_results=min(top_k, count),
        include=["documents", "metadatas", "distances"],
    )

    results = []

    for text, metadata, distance in zip(
        matches["documents"][0],
        matches["metadatas"][0],
        matches["distances"][0],
    ):
        results.append(
            {
                "text": text,
                "source": metadata["source"],
                "score": 1 - distance,
            }
        )

    return results

if __name__ == "__main__":
    secrets_path = (
        Path(__file__).resolve().parent
        / ".streamlit"
        / "secrets.toml"
    )

    with secrets_path.open("rb") as file:
        secrets = tomllib.load(file)

    embedding_model = OpenAIEmbeddings(
        model=index_data["embedding_model"],
        api_key=secrets["OPENROUTER_API_KEY"],
        base_url="https://openrouter.ai/api/v1",
        check_embedding_ctx_length=False,
        request_timeout=60,
        max_retries=1,
    )

    question = input("Enter a Vue question: ").strip()

    results = search_documents(question, embedding_model)

    for result in results:
        print("\nSimilarity:", round(result["score"], 3))
        print("Source:", result["source"])
        print(result["text"])