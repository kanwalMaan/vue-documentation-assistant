from pathlib import Path
from typing import Literal

import requests
from langchain_core.tools import tool

from retrieval import search_documents


def create_vue_tools(embedding_model):
    # Tool 1: Search documentation chunks.
    @tool
    def search_vue_docs(query: str) -> list[dict]:
        """Search Vue 3 documentation for explanations and code examples."""
        if not query.strip():
            raise ValueError("The search query cannot be empty.")

        if len(query) > 3000:
            raise ValueError("The search query is too long.")

        return search_documents(
            query,
            embedding_model,
            top_k=3,
        )

    # Tool 2: Read a complete saved documentation page.
    @tool
    def read_vue_page(
        topic: Literal[
            "computed",
            "reactivity",
            "components",
            "props",
            "events",
            "watchers",
            "lifecycle",
        ],
    ) -> dict:
        """Read a full saved Vue 3 documentation page for more detail."""
        allowed_topics = {
            "computed",
            "reactivity",
            "components",
            "props",
            "events",
            "watchers",
            "lifecycle",
        }

        if topic not in allowed_topics:
            raise ValueError("Unsupported documentation topic.")

        file_path = (
            Path(__file__).resolve().parent
            / "data"
            / f"{topic}.txt"
        )

        if not file_path.is_file():
            return {"error": f"The {topic} page is not available."}

        saved_text = file_path.read_text(encoding="utf-8")
        source_line, separator, text = saved_text.partition("\n")

        if not separator or not source_line.startswith("Source: "):
            return {"error": "The saved page has an invalid format."}

        return {
            "topic": topic,
            "source": source_line.removeprefix("Source: ").strip(),
            "text": text.strip(),
        }

    # Tool 3: Get Vue's latest published version from npm.
    @tool
    def get_vue_version() -> dict:
        """Get the Vue package version currently tagged latest on npm."""
        url = "https://registry.npmjs.org/vue/latest"

        try:
            response = requests.get(
                url,
                timeout=15,
                allow_redirects=False,
            )
            response.raise_for_status()

            data = response.json()

            if (
                not isinstance(data, dict)
                or data.get("name") != "vue"
                or not isinstance(data.get("version"), str)
            ):
                return {"error": "The registry returned unexpected data."}

            return {
                "package": "vue",
                "version": data["version"],
                "source": url,
            }

        except requests.RequestException:
            return {"error": "Could not connect to the npm registry."}

        except ValueError:
            return {"error": "The registry returned invalid JSON."}

    return [search_vue_docs, read_vue_page, get_vue_version]