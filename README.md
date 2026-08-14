# RAG Project — Financial Document Q&A

A Retrieval-Augmented Generation (RAG) pipeline built from scratch on top of finance/quant
source material (PDFs and text notes on options pricing, algorithmic trading, and deep
learning in finance). It ingests documents, chunks and embeds them, stores the vectors in
ChromaDB, retrieves the most relevant chunks for a query, and (next step) feeds that context
to a Groq-hosted LLM to generate grounded answers.

> **Status:** actively in progress. Ingestion, chunking, embedding, vector storage, and
> retrieval are working end-to-end in the notebooks. The generation step (LLM + prompt
> augmentation via `langchain-groq`) is the current work in progress, and `main.py` is still
> a placeholder entry point — the real pipeline currently lives in `note_book/`.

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
├── main.py                    # Entry point (placeholder — pipeline not wired in yet)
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

## Roadmap

- [x] Multi-format document loading (PDF via PyPDF/PyMuPDF, TXT)
- [x] Recursive chunking with configurable size/overlap
- [x] Local embeddings with Sentence-Transformers
- [x] Persistent vector storage with ChromaDB
- [x] Similarity-based retrieval with score thresholding
- [ ] Prompt augmentation (context + query → prompt template)
- [ ] LLM answer generation via `langchain-groq`
- [ ] Wire the full pipeline into `main.py` as a script/CLI or API
- [ ] Evaluation of retrieval quality / answer relevance
- [ ] Swap FAISS in as an alternative vector store (already a dependency)

## Notes

- `data/` and `.env` are intentionally excluded from version control via `.gitignore` since
  the vector store and secrets shouldn't be committed; a couple of sample source files are
  currently tracked as fixtures for the notebooks.
- Source documents are a mix of French and English finance/ML content (Black-Scholes,
  algorithmic trading, C++ in finance, ML/DL in finance) used as a realistic multilingual
  test corpus.

## Author

Saad Charifi
