# Vue 3 Developer Assistant

A domain-focused chatbot for Vue 3 development, built with Streamlit,
LangChain, OpenRouter, and ChromaDB.

The assistant retrieves saved Vue documentation, uses tools to gather
information, and generates explanations with source links.

## Features

- Semantic search across seven Vue documentation pages.
- Follow-up question rewriting using recent conversation history.
- Three model-callable tools:
  - `search_vue_docs`: searches indexed documentation.
  - `read_vue_page`: reads a complete saved documentation page.
  - `get_vue_version`: retrieves the version tagged latest on npm.
- Chat model selection through OpenRouter:
  - OpenAI GPT-4o
  - Anthropic Claude Sonnet 4.6
  - Google Gemini 2.5 Flash
- Answers in English, Spanish, or German.
- Retrieved source links and tool-result inspection.
- Chat history and a clear-history button.
- Manual documentation refresh with embedding reuse and removal
  of obsolete chunks.

Model availability depends on OpenRouter and may change.

## Documentation Coverage

The knowledge base contains these Vue topics:

- Computed properties
- Reactivity fundamentals
- Components
- Props
- Component events
- Watchers
- Lifecycle hooks

## Architecture

Initial indexing:

Vue documentation
→ download and clean HTML
→ split text into overlapping chunks
→ create embeddings
→ save index.json
→ copy records into ChromaDB

Answering a question:

User question and recent history
→ prepare a standalone search query for follow-up questions
→ selected chat model requests tools
→ Python executes the tools
→ tool results return to the model
→ display the answer and retrieved sources

Document and question embeddings use the same embedding model.
Changing the chat model does not change the embedding model.

## Requirements

- Python 3.12, used during development
- Internet access
- An OpenRouter API key with access to the selected models
- API credits for chat and embedding requests

## Setup

Run these commands from the project folder in PowerShell.

### 1. Create a virtual environment

```powershell
py -3.12 -m venv .venv
```
### 2. Install dependencies

```powershell
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -m pip check
```
### 4. Build the knowledge base

Run these commands in order:

```powershell
.\.venv\Scripts\python.exe ingest.py
.\.venv\Scripts\python.exe build_index.py
.\.venv\Scripts\python.exe migrate_to_chroma.py
.\.venv\Scripts\python.exe check_chroma.py
```

- `ingest.py` downloads and saves documentation.
- `build_index.py` creates embeddings and writes `data/index.json`.
- `migrate_to_chroma.py` copies those embeddings into ChromaDB.
- `check_chroma.py` reports the stored chunks and sources.

Building the index makes paid embedding API requests.
Migration reuses the saved vectors.

The current application requires both `data/index.json` and
the Chroma database.

### 5. Start the application

```powershell
.\.venv\Scripts\python.exe -m streamlit run app.py
```
## Using the Assistant

1. Select a chat model and answer language.
2. Ask a Vue question.
3. Inspect the answer, retrieved sources, and tool results.
4. Ask a follow-up question or clear the history to start again.

Example questions:

- What are computed properties in Vue 3?
- How do I pass props to a child component?
- Read the saved watchers documentation page.
- What is the latest published Vue version?

## Refreshing Documentation

Click **Refresh documentation** in the sidebar.

The refresh process:

1. Downloads each configured page.
2. Splits the cleaned text into chunks.
3. Reuses embeddings for identical existing chunks.
4. Creates embeddings for new or changed chunks.
5. Updates Chroma and removes obsolete chunks for that source.
6. Updates the saved text and JSON index.

The result panel reports updated, unchanged, and failed pages.

Refresh is manual, not scheduled. Run one refresh at a time.
New embeddings may incur API costs.

## Testing

### Automated Tests

Run the refresh tests:

```powershell
.\.venv\Scripts\python.exe test_refresh.py
```

The tests use a temporary Chroma database, simulated downloads, and
fake embeddings. They do not modify the real knowledge base or make
paid model API calls.

| Test | Result |
|---|---|
| Changed documentation updates saved files and Chroma | PASS |
| Obsolete chunks are removed | PASS |
| Unchanged chunks reuse existing embeddings | PASS |
| Failed downloads preserve existing data | PASS |
| Refresh tests run in a separate `.venv-check` environment | PASS |

Successful output:

```text
All refresh tests passed.
```

A simulated download failure is intentionally logged during the test.
This is expected and does not indicate a failed test.

### Manual Tests

These features were checked by using the application and inspecting
its answers, tool results, and source links.

| Test | Result |
|---|---|
| Vue documentation questions receive relevant answers and sources | PASS |
| Follow-up questions use conversation context | PASS |
| `search_vue_docs` retrieves documentation | PASS |
| `read_vue_page` reads a saved documentation page | PASS |
| `get_vue_version` retrieves version information | PASS |
| Unrelated questions are redirected to Vue | PASS |
| Spanish explanations preserve code and Vue API names | PASS |
| Clear chat history removes previous messages | PASS |
| GPT-4o, Claude Sonnet 4.6, and Gemini 2.5 Flash respond successfully | PASS |
| Manual refresh reports unchanged pages without new embeddings | PASS |
| Answers and source links work after refresh | PASS |
| Insufficient documentation produces a clear limitation message | PASS |

### Checks Not Yet Verified

- Resistance to prompt-injection attempts.
- Handling of tool-call and tool-round limits.
- Full application startup and chat in the fresh virtual environment.

### Testing Limitations

Results apply to the scenarios tested. They do not guarantee that
every generated answer is correct or that every failure scenario
is handled. Automated refresh tests verify application logic with
fake embeddings, not live model quality or provider availability.


## Project Files

| File | Purpose |
|---|---|
| `app.py` | Streamlit interface, model selection, and conversation flow |
| `ingest.py` | Download and clean documentation |
| `build_index.py` | Split documents and create embeddings |
| `migrate_to_chroma.py` | Copy saved vectors into Chroma |
| `check_chroma.py` | Inspect database contents |
| `retrieval.py` | Search documentation by vector similarity |
| `tools.py` | Define the three model-callable tools |
| `tool_runner.py` | Execute tool requests within configured limits |
| `refresh_knowledge.py` | Refresh documentation and synchronize stored data |
| `test_refresh.py` | Isolated refresh tests |
| `requirements.txt` | Installed package versions |
| `TESTING.md` | Manual testing record |

## Limitations

- Documentation coverage is limited to seven configured pages.
- Retrieved sources are not a guarantee that every generated claim
  is supported; users should check important details.
- Prompt instructions restrict the domain but do not guarantee
  protection against every prompt-injection attempt.
- Chat, query embeddings, downloads, and version lookup need internet.
- Tool execution has round and call limits; exceeding them produces
  an error.
- The refresh spans multiple files and database operations rather
  than one transaction. Retry after a partial refresh failure.
- The application is intended for local use; concurrent refreshes
  and public deployment access controls are not implemented.

## Troubleshooting

- **Model unavailable:** choose another model and check whether the
  configured OpenRouter model ID is still served.
- **Missing index or collection:** complete the knowledge-base setup
  commands before starting the app.
- **Request failed:** inspect the VS Code terminal for details.
- **Refresh failed:** check connectivity and retry. A download failure
  occurs before that page's stored data is changed.