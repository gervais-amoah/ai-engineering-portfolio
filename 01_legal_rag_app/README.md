# CivicMind: Legal RAG System for Togolese Law

A production-oriented Retrieval-Augmented Generation (RAG) application designed to help users understand their rights under Togolese law based on a specific legal corpus.

Instead of a generic "upload a PDF" interface, CivicMind acts as a domain-specific legal advisor. Users describe a situation, and the system retrieves relevant legal excerpts and synthesizes an analysis.

## Architecture & Engineering Practices

This project was built with a strong emphasis on software engineering principles rather than just "making the LLM work."

- **Separation of Concerns:** The application is strictly divided into `chunker`, `retriever`, `llm_client`, and `config`. The core AI logic is 100% decoupled from the Streamlit UI, making it trivial to port to FastAPI or a CLI.
- **Pre-computation & Caching:** Embeddings are generated once and persisted to disk using ChromaDB. Subsequent app launches skip the embedding process entirely, reducing startup time from minutes to seconds.
- **Dependency Isolation:** Heavy ML dependencies (like `sentence-transformers`) are isolated from the UI render loop. The UI renders a loading state _before_ importing heavy libraries to prevent blank-screen freezing.
- **Model Management:** Embedding models are pre-downloaded via a script rather than fetched at runtime, ensuring the app works reliably in offline or firewalled environments.
- **Modern Python:** Uses `uv` for fast dependency management and built-in generic types (e.g., `list[str]` instead of `typing.List`).

## Tech Stack

- **LLM:** DeepSeek-R1 1.5B (via local Ollama instance)
- **Embeddings:** `all-MiniLM-L6-v2` (Sentence Transformers)
- **Vector Store:** ChromaDB (Persistent local storage)
- **UI:** Streamlit
- **Language:** Python 3.10+

## Setup & Running

**Prerequisites:**

- [Python 3.10+](https://www.python.org/downloads/)
- [uv](https://docs.astral.sh/uv/getting-started/installation/)
- [Ollama](https://ollama.com/) running locally with the `deepseek-r1:1.5b` model pulled.

**1. Clone and navigate to the directory:**

```bash
cd 01_legal_rag_app
```

**2. Install dependencies:**

```bash
uv sync
```

**3. Pre-download the Embedding Model:**
_(This prevents the app from trying to download ~90MB on first launch)_

```bash
uv run python download_model.py
```

**4. Add your document:**
Place your legal PDF in the directory and rename it to `RECUEIL-DROITS-ET-DEVOIRS-DU-CITOYEN.pdf` (or change the path in `config.py`).

**5. Run the app:**

```bash
uv run streamlit run app.py
```

_Note: On the very first run, the app will display a loading screen while it chunks the PDF and generates embeddings. This only happens once._

## Known Limitations & Portfolio Context

- **Model Size:** The use of a 1.5B parameter model (`deepseek-r1:1.5b`) was a deliberate constraint based on local hardware limitations. In a production environment, this would be swapped for a larger model (e.g., `llama3.1:8b` or a cloud API like GPT-4o-mini) via the `config.py` file—demonstrating that the architecture is model-agnostic.
- **Chunking Strategy:** Currently uses a recursive character chunker optimized for paragraphs. For complex legal documents, a semantic chunker or a layout-aware parser (like `unstructured.io`) would yield better retrieval accuracy.

```

```
