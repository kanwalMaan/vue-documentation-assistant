from pathlib import Path
import requests
from bs4 import BeautifulSoup


pages = {
    "computed": "https://vuejs.org/guide/essentials/computed.html",
    "reactivity": "https://vuejs.org/guide/essentials/reactivity-fundamentals.html",
    "components": "https://vuejs.org/guide/essentials/component-basics.html",
    "props": "https://vuejs.org/guide/components/props.html",
    "events": "https://vuejs.org/guide/components/events.html",
    "watchers": "https://vuejs.org/guide/essentials/watchers.html",
    "lifecycle": "https://vuejs.org/guide/essentials/lifecycle.html",
}

data_folder = Path(__file__).resolve().parent / "data"


def download_page(url):
    """Download a documentation page and return its cleaned text."""
    response = requests.get(url, timeout=30)
    response.raise_for_status()

    soup = BeautifulSoup(response.text, "html.parser")
    main_content = soup.find("main")

    if main_content is None:
        raise ValueError("Main documentation content was not found.")

    # Remove promotional links.
    for link in main_content.find_all("a"):
        if "Watch a free" in link.get_text():
            link.decompose()

    # Preserve code formatting.
    for code_block in main_content.find_all("pre"):
        code_text = code_block.get_text()
        code_block.replace_with(f"\n```\n{code_text}\n```\n")

    text = main_content.get_text(separator="\n", strip=True)

    if not text:
        raise ValueError("The downloaded documentation is empty.")

    return text


def main():
    """Download and save all configured documentation pages."""
    data_folder.mkdir(exist_ok=True)
    saved_count = 0

    for name, url in pages.items():
        print(f"Downloading: {name}")

        try:
            text = download_page(url)

            file_path = data_folder / f"{name}.txt"
            file_path.write_text(
                f"Source: {url}\n\n{text}",
                encoding="utf-8",
            )

            saved_count += 1
            print(f"Saved: {file_path.name}")

        except requests.RequestException as error:
            print(f"Could not download {name}: {error}")

        except ValueError as error:
            print(f"Skipped {name}: {error}")

        except OSError as error:
            print(f"Could not save {name}: {error}")

    print(f"\nSaved {saved_count} of {len(pages)} pages.")


if __name__ == "__main__":
    main()