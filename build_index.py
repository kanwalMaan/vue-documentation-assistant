from pathlib import Path
from langchain_text_splitters import RecursiveCharacterTextSplitter
#reads your existing secrets file
import tomllib
from langchain_openai import OpenAIEmbeddings
import json

data_folder = Path(__file__).resolve().parent / "data"

splitter = RecursiveCharacterTextSplitter(
    chunk_size=1000,
    chunk_overlap=200,
)

chunk_records = []

for file_path in sorted(data_folder.glob("*.txt")):
    saved_text = file_path.read_text(encoding="utf-8")

    source_line, text = saved_text.split("\n", 1)

    if not source_line.startswith("Source: "):
        raise ValueError(f"Missing source URL in {file_path.name}")

    source_url = source_line.removeprefix("Source: ").strip()

    chunks = splitter.split_text(text)

    for index, chunk in enumerate(chunks):
        chunk_records.append(
            {
                "text": chunk,
                "source": source_url,
                "chunk_id": f"{file_path.stem}-{index}",
            }
        )

    print(f"{file_path.name}: {len(chunks)} chunks")

if not chunk_records:
    raise ValueError("No documentation chunks found.")

print("Total chunks:", len(chunk_records))

# Read the API key.
secrets_path = (
    Path(__file__).resolve().parent
    / ".streamlit"
    / "secrets.toml"
)

with secrets_path.open("rb") as file:
    secrets = tomllib.load(file)

# Configure the embedding model.
model_name = "openai/text-embedding-3-small"

embedding_model = OpenAIEmbeddings(
    model=model_name,
    api_key=secrets["OPENROUTER_API_KEY"],
    base_url="https://openrouter.ai/api/v1",
    check_embedding_ctx_length=False,
    request_timeout=60,
    max_retries=1,
)

# Create embeddings for every chunk.
texts = [record["text"] for record in chunk_records]

print("Creating embeddings...")
vectors = embedding_model.embed_documents(texts)

if len(vectors) != len(chunk_records):
    raise ValueError("The number of embeddings does not match the chunks.")

for record, vector in zip(chunk_records, vectors):
    record["embedding"] = vector

# Save the complete index.
index_data = {
    "embedding_model": model_name,
    "chunks": chunk_records,
}

index_path = data_folder / "index.json"

index_path.write_text(
    json.dumps(index_data, ensure_ascii=False, indent=2),
    encoding="utf-8",
)

print("Index saved to:", index_path)
print("Unique sources:", len({record["source"] for record in chunk_records}))