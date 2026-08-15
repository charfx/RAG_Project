# RAG Project — Financial Document Q&A

A Retrieval-Augmented Generation (RAG) pipeline built from scratch on top of finance/quant
source material (PDFs and text notes on options pricing, algorithmic trading, and deep
learning in finance). It ingests documents, chunks and embeds them, stores the vectors in
ChromaDB, retrieves the most relevant chunks for a query, and (next step) feeds that context
to a Groq-hosted LLM to generate grounded answers.

> **Status:** actively in progress. Ingestion, chunking, embedding, vector storage, and
> retrieval are working end-to-end in the notebooks, and that pipeline is now being ported
> out of `note_book/` into reusable modules under `src/` (document loading and the
> chunking/embedding pipeline are ported; a Chroma-backed vector store, search, and a runnable
> `app.py` entry point are still being wired up). The generation step (LLM + prompt
> augmentation via `langchain-groq`) is the current work in progress, and `main.py` is still
> a placeholder — `app.py` is the new (WIP) script entry point.

## Pipeline

```
PDF / TXT files
      │
      ▼
Document Loaders (PyPDFLoader, TextLoader, DirectoryLoader)
      │
      ▼
Chunking (RecursiveCharacterTextSplitter — 1000 chars, 200 overlap)
      │
      ▼
Embeddings (sentence-transformers: all-MiniLM-L6-v2, 384-dim)
      │
      ▼
Vector Store (ChromaDB, persisted to data/Vector_store)
      │
      ▼
Retrieval (cosine similarity search, top-k + score threshold)
      │
      ▼
Augmentation + Generation (LangChain + Groq LLM)  ← in progress
```

## Tech Stack

| Layer               | Tool / Library                                      |
|----------------------|------------------------------------------------------|
| Orchestration        | [LangChain](https://python.langchain.com/) (core, community) |
| Document loading     | `PyPDFLoader`, `PyMuPDFLoader`, `TextLoader`, `DirectoryLoader` |
| Chunking              | `RecursiveCharacterTextSplitter`                     |
| Embeddings            | `sentence-transformers` (`all-MiniLM-L6-v2`)          |
| Vector store          | [ChromaDB](https://www.trychroma.com/) (persistent, local) |
| LLM inference         | [Groq](https://groq.com/) via `langchain-groq`        |
| Env / config          | `python-dotenv`                                       |
| Package management    | [`uv`](https://docs.astral.sh/uv/)                    |

## Project Structure

```
RAG_Project/
├── main.py                    # Placeholder entry point (not the real pipeline)
├── app.py                     # WIP script entry point — wires src/ modules together
├── src/                       # Pipeline logic, ported out of the notebook into reusable modules
│   ├── __init__.py            # (empty — package marker)
│   ├── data_loader.py         # load_all_documents(): PDF ingestion via PyPDFLoader
│   ├── embedding.py           # Embedding_Pipline: chunking (RecursiveCharacterTextSplitter)
│   │                          #   + embedding (SentenceTransformer, all-MiniLM-L6-v2)
│   ├── vector_store.py        # FAISS-backed vector store — drafted, currently commented out
│   └── search.py              # (empty — retrieval/search logic not yet added)
├── note_book/
│   ├── PDF_loader.ipynb       # Full pipeline: loading → chunking → embedding → Chroma → retrieval → (LLM)
│   └── document.ipynb         # Scratch/exploration notebook for document loaders
├── data/
│   ├── Pdf_files/             # Source PDFs (finance/quant topics)
│   ├── text_files/            # Source .txt notes
│   └── Vector_store/          # Persisted ChromaDB collection
├── pyproject.toml             # Project metadata & dependencies (uv-managed)
├── requirment.txt             # Plain pip-installable dependency list
├── uv.lock                    # Locked dependency versions
├── .python-version            # Python 3.12
└── .env                       # GROQ_API_KEY (not committed)
```

## Getting Started

### Prerequisites

- Python 3.12
- [`uv`](https://docs.astral.sh/uv/getting-started/installation/) (recommended) or `pip`
- A [Groq API key](https://console.groq.com/keys) for the generation step

### Installation

```bash
# with uv (recommended — uses pyproject.toml / uv.lock)
uv sync

# or with pip
pip install -r requirment.txt
```

### Configuration

Create a `.env` file in the project root:

```env
GROQ_API_KEY=your_groq_api_key_here
```

### Running the pipeline

The working pipeline currently lives in the notebooks — open and run top to bottom:

```bash
uv run jupyter lab
```

Then run [`note_book/PDF_loader.ipynb`](note_book/PDF_loader.ipynb), which will:

1. Load every PDF under `data/Pdf_files/` (`process_all_pdfs`)
2. Split documents into ~1000-character chunks with 200-character overlap
3. Embed chunks with `all-MiniLM-L6-v2` (`Embedding` class)
4. Persist embeddings to a local ChromaDB collection at `data/Vector_store` (`VectorStore` class)
5. Retrieve top-k relevant chunks for a query (`RAGRetrievel` class)

#### `src/` modules (in progress)

The same steps are being ported into a plain-Python package so the pipeline doesn't have to
live in a notebook. Right now [`app.py`](app.py) wires up loading, chunking, and embedding:

```bash
uv run python app.py
```

This calls [`src/data_loader.py`](src/data_loader.py)'s `load_all_documents()` to load PDFs,
then [`src/embedding.py`](src/embedding.py)'s `Embedding_Pipline` to chunk and embed them.
Vector storage (`src/vector_store.py`) and retrieval (`src/search.py`) aren't wired in yet —
`vector_store.py` currently holds a drafted-but-commented-out FAISS store, and `search.py` is
still empty — so for now the notebook remains the only path that goes end-to-end through
retrieval.

## Roadmap

- [x] Multi-format document loading (PDF via PyPDF/PyMuPDF, TXT)
- [x] Recursive chunking with configurable size/overlap
- [x] Local embeddings with Sentence-Transformers
- [x] Persistent vector storage with ChromaDB
- [x] Similarity-based retrieval with score thresholding
- [ ] Port the notebook pipeline into `src/` modules (loading ✅, chunking/embedding ✅,
      vector store 🚧, search 🚧)
- [ ] Prompt augmentation (context + query → prompt template)
- [ ] LLM answer generation via `langchain-groq`
- [ ] Wire the full pipeline into `app.py`/`main.py` as a script/CLI or API
- [ ] Evaluation of retrieval quality / answer relevance
- [ ] Finish the FAISS vector store draft in `src/vector_store.py` as an alternative to Chroma

## Notes

- `data/` and `.env` are intentionally excluded from version control via `.gitignore` since
  the vector store and secrets shouldn't be committed; a couple of sample source files are
  currently tracked as fixtures for the notebooks.
- Source documents are a mix of French and English finance/ML content (Black-Scholes,
  algorithmic trading, C++ in finance, ML/DL in finance) used as a realistic multilingual
  test corpus.

## Author

Saad Charifi
