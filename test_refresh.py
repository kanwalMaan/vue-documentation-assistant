import json
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch
import chromadb
import refresh_knowledge as refresh_module


class FakeEmbeddingModel:
    """Return simple test vectors without calling an API."""

    model = "test-embedding-model"

    def __init__(self):
        self.embedded_texts = []

    def embed_documents(self, texts):
        self.embedded_texts.extend(texts)
        return [[1.0, 0.5, 0.25] for _ in texts]


def main():
    with TemporaryDirectory(
    prefix="vue-refresh-test-",
    ignore_cleanup_errors=True,
) as temp:
        data_folder = Path(temp)
        source = "https://example.test/computed"
        model = FakeEmbeddingModel()

        # Start with three old chunks.
        old_records = [
            {
                "chunk_id": f"computed-{number}",
                "text": f"Old documentation chunk {number}.",
                "source": source,
                "embedding": [1.0, 0.5, 0.25],
            }
            for number in range(3)
        ]

        index_path = data_folder / "index.json"
        index_path.write_text(
            json.dumps({
                "embedding_model": model.model,
                "chunks": old_records,
            }),
            encoding="utf-8",
        )

        page_path = data_folder / "computed.txt"
        page_path.write_text(
            f"Source: {source}\n\nOld documentation.",
            encoding="utf-8",
        )

        client = chromadb.PersistentClient(
            path=str(data_folder / "chroma_db")
        )

        collection = client.create_collection(
            name="vue_docs",
            embedding_function=None,
            configuration={"hnsw": {"space": "cosine"}},
            metadata={"embedding_model": model.model},
        )

        collection.upsert(
            ids=[record["chunk_id"] for record in old_records],
            documents=[record["text"] for record in old_records],
            embeddings=[record["embedding"] for record in old_records],
            metadatas=[{"source": source} for _ in old_records],
        )

        new_text = "Updated documentation for the refresh test."

        # Redirect refresh operations to the temporary test data.
        with (
            patch.object(refresh_module, "data_folder", data_folder),
            patch.object(
                refresh_module, "pages", {"computed": source}
            ),
            patch.object(
                refresh_module,
                "download_page",
                return_value=new_text,
            ) as download,
        ):
            first = refresh_module.refresh_knowledge(model)

            assert first[0]["status"] == "Updated", first
            assert first[0]["new_embeddings"] == 1, first
            assert first[0]["removed_chunks"] == 2, first

            stored = collection.get(include=["documents"])
            assert stored["ids"] == ["computed-0"]
            assert stored["documents"] == [new_text]

            saved_index = json.loads(
                index_path.read_text(encoding="utf-8")
            )
            assert len(saved_index["chunks"]) == 1
            assert saved_index["chunks"][0]["text"] == new_text
            assert page_path.read_text(
                encoding="utf-8"
            ) == f"Source: {source}\n\n{new_text}"

            print("PASS: Changed page updated in files and Chroma.")
            print("PASS: Two obsolete chunks removed.")

            # Refresh the same content again.
            second = refresh_module.refresh_knowledge(model)

            assert second[0]["status"] == "Unchanged", second
            assert second[0]["new_embeddings"] == 0, second
            assert second[0]["removed_chunks"] == 0, second
            assert len(model.embedded_texts) == 1

            print("PASS: Unchanged content reused its embedding.")

            # Simulate a failed download.
            index_before = index_path.read_bytes()
            page_before = page_path.read_bytes()

            download.side_effect = ConnectionError(
                "Simulated download failure"
            )

            failed = refresh_module.refresh_knowledge(model)

            assert failed[0]["status"].startswith("Failed"), failed
            assert index_path.read_bytes() == index_before
            assert page_path.read_bytes() == page_before

            stored = collection.get(include=["documents"])
            assert stored["ids"] == ["computed-0"]
            assert stored["documents"] == [new_text]
            assert len(model.embedded_texts) == 1

            print("PASS: Failed download preserved existing data.")


    print("All refresh tests passed.")


if __name__ == "__main__":
    main()