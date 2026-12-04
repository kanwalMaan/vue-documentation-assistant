import json
import logging
from pathlib import Path
from uuid import uuid4

import chromadb
from langchain_text_splitters import RecursiveCharacterTextSplitter

from ingest import download_page, pages


logger = logging.getLogger(__name__)
data_folder = Path(__file__).resolve().parent / "data"


def atomic_write(path, content):
    """Replace a file only after its new content is fully written."""
    temporary_path = path.with_name(
        f".{path.name}.{uuid4().hex}.tmp"
    )

    try:
        temporary_path.write_text(content, encoding="utf-8")
        temporary_path.replace(path)
    finally:
        temporary_path.unlink(missing_ok=True)


def refresh_knowledge(embedding_model):
    """Refresh configured pages and return one result per page."""
    index_path = data_folder / "index.json"
    index_data = json.loads(
        index_path.read_text(encoding="utf-8")
    )

    model_name = index_data["embedding_model"]

    if embedding_model.model != model_name:
        raise ValueError(
            "The refresh embedding model must match the saved index."
        )

    client = chromadb.PersistentClient(
        path=str(data_folder / "chroma_db")
    )

    collection = client.get_collection(
        name="vue_docs",
        embedding_function=None,
    )

    metadata = collection.metadata or {}

    if metadata.get("embedding_model") != model_name:
        raise ValueError(
            "The Chroma embedding model does not match the saved index."
        )

    splitter = RecursiveCharacterTextSplitter(
        chunk_size=1000,
        chunk_overlap=200,
    )

    report = []

    for name, url in pages.items():
        try:
            # Download first. A failed download does not erase old data.
            text = download_page(url)
            chunks = splitter.split_text(text)

            if not chunks:
                raise ValueError("The page produced no chunks.")

            old_records = [
                record
                for record in index_data["chunks"]
                if record["source"] == url
            ]

            # Reuse embeddings when the chunk text is identical.
            vector_cache = {
                record["text"]: record["embedding"]
                for record in old_records
            }

            missing_texts = list(
                dict.fromkeys(
                    chunk
                    for chunk in chunks
                    if chunk not in vector_cache
                )
            )

            if missing_texts:
                vectors = embedding_model.embed_documents(
                    missing_texts
                )

                if len(vectors) != len(missing_texts):
                    raise ValueError(
                        "The number of embeddings does not match."
                    )

                vector_cache.update(
                    zip(missing_texts, vectors)
                )

            new_records = [
                {
                    "text": chunk,
                    "source": url,
                    "chunk_id": f"{name}-{index}",
                    "embedding": vector_cache[chunk],
                }
                for index, chunk in enumerate(chunks)
            ]

            old_content = [
                (record["chunk_id"], record["text"])
                for record in old_records
            ]

            new_content = [
                (record["chunk_id"], record["text"])
                for record in new_records
            ]

            changed = old_content != new_content

            existing = collection.get(
                where={"source": url},
                include=["metadatas"],
            )

            # Store replacements before removing obsolete chunks.
            # Re-sync unchanged pages too, using existing vectors.
            for start in range(0, len(new_records), 100):
                batch = new_records[start:start + 100]

                collection.upsert(
                    ids=[
                        record["chunk_id"]
                        for record in batch
                    ],
                    documents=[
                        record["text"]
                        for record in batch
                    ],
                    embeddings=[
                        record["embedding"]
                        for record in batch
                    ],
                    metadatas=[
                        {"source": url}
                        for record in batch
                    ],
                )

            new_ids = {
                record["chunk_id"]
                for record in new_records
            }

            obsolete_ids = [
                chunk_id
                for chunk_id in existing["ids"]
                if chunk_id not in new_ids
            ]

            for start in range(0, len(obsolete_ids), 100):
                collection.delete(
                    ids=obsolete_ids[start:start + 100]
                )

            updated_index = {
                **index_data,
                "chunks": [
                    record
                    for record in index_data["chunks"]
                    if record["source"] != url
                ] + new_records,
            }

            atomic_write(
                data_folder / f"{name}.txt",
                f"Source: {url}\n\n{text}",
            )

            atomic_write(
                index_path,
                json.dumps(
                    updated_index,
                    ensure_ascii=False,
                    indent=2,
                ),
            )

            index_data = updated_index

            report.append(
                {
                    "page": name,
                    "status": "Updated" if changed else "Unchanged",
                    "new_embeddings": len(missing_texts),
                    "removed_chunks": len(obsolete_ids),
                }
            )

        except Exception:
            logger.exception("Refresh failed for %s", name)

            report.append(
                {
                    "page": name,
                    "status": "Failed — check terminal and retry",
                    "new_embeddings": None,
                    "removed_chunks": None,
                }
            )

    return report