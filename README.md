# 🔍 Local RAG Pipeline with LlamaIndex, Ollama & ChromaDB

> A simple, fully local, and free Retrieval-Augmented Generation (RAG) pipeline — no paid APIs, no heavy infrastructure.

---

## 🧠 Why This Project?

RAG (Retrieval-Augmented Generation) is one of the most practical patterns in modern AI development — but most tutorials either rely on expensive API calls (OpenAI, Cohere, etc.) or build overly complex architectures that are hard to understand for beginners.

This project shows that you **don't need to pay a cent** to build a working RAG system. Everything runs locally on your machine using open-source tools.

---

## ✨ Features

- ✅ **100% Free & Local** — No OpenAI, no cloud APIs
- ✅ **LLM via Ollama** — Run `qwen2.5:14b` (or any model) locally
- ✅ **Open-source Embeddings** — Uses `BAAI/bge-small-en-v1.5` via HuggingFace
- ✅ **Persistent Vector Store** — Supports both LlamaIndex native storage and ChromaDB
- ✅ **Metadata Enrichment** — Automatically extracts titles and Q&A pairs from documents
- ✅ **Beginner-friendly** — Clean, well-structured pipeline you can actually read

---

## 🏗️ Architecture Overview

```
Documents (data/)
      │
      ▼
 [1] Document Loading          ← SimpleDirectoryReader
      │
      ▼
 [2] Ingestion Pipeline        ← SentenceSplitter + TitleExtractor + QuestionsAnsweredExtractor
      │
      ▼
 [3] Embedding                 ← HuggingFace BGE (local, free)
      │
      ├──▶ [4] VectorStoreIndex (local disk → vectors/)
      │
      └──▶ [5] ChromaDB (persistent DB → chroma_db/)
                    │
                    ▼
             Query Engine  ←── Ollama LLM (local)
```

---

## 🛠️ Tech Stack

| Component     | Tool                                  | Why                              |
|---------------|---------------------------------------|----------------------------------|
| LLM           | [Ollama](https://ollama.com) + `qwen2.5:14b` | Free, local, powerful     |
| Embeddings    | `BAAI/bge-small-en-v1.5`              | Lightweight, high quality        |
| RAG Framework | [LlamaIndex](https://www.llamaindex.ai) | Clean abstractions, flexible   |
| Vector Store  | ChromaDB + LlamaIndex native          | Persistent, no extra service     |
| Language      | Python 3.10+                          | —                                |

---

## 📁 Project Structure

```
.
├── data/                    # Your input documents go here (PDF, TXT, MD, etc.)
├── QA/
│   └── qa_dataset.json      # Auto-generated Q&A pairs per chunk
├── vectors/                 # LlamaIndex native persisted index
├── chroma_db/               # ChromaDB persisted vector store
├── main.py                  # Full pipeline (load → embed → query)
└── README.md
```

---

## 🚀 Getting Started

### 1. Prerequisites

- Python 3.10+
- [Ollama](https://ollama.com) installed and running
- The `qwen2.5:14b` model pulled locally

```bash
ollama pull qwen2.5:14b
```

### 2. Install Dependencies

```bash
pip install llama-index \
            llama-index-llms-ollama \
            llama-index-embeddings-huggingface \
            llama-index-vector-stores-chroma \
            chromadb
```

### 3. Add Your Documents

Place any documents (PDF, TXT, Markdown, etc.) inside the `data/` folder.

```bash
mkdir data
cp your_document.pdf data/
```

### 4. Run the Pipeline

```bash
python main.py
```

---

## 🔄 Pipeline Walkthrough

### Step 1 — Load Documents
Documents are loaded from the `data/` directory using `SimpleDirectoryReader`. Metadata templates are applied to give the LLM better context during retrieval.

### Step 2 — Ingestion Pipeline
Each document is split into overlapping chunks (`chunk_size=1024`, `overlap=128`). Two metadata extractors then run on each chunk:
- **TitleExtractor** — infers a title for the chunk
- **QuestionsAnsweredExtractor** — generates 3 questions the chunk could answer

The resulting Q&A pairs are saved to `QA/qa_dataset.json` for inspection or fine-tuning use.

### Step 3 — Embedding + Querying
Chunks are embedded using `BAAI/bge-small-en-v1.5` (downloaded automatically on first run) and stored in a `VectorStoreIndex`. A query engine is built on top using the local Ollama LLM.

### Step 4 — Persist to Disk
The index is saved to `vectors/` so you don't re-embed on every run.

### Step 5 — Load from Disk
The saved index is reloaded and used for a second query — demonstrating that persistence works correctly.

### Step 6 — ChromaDB Backend
The same nodes are indexed into a ChromaDB collection (`chroma_db/`), which is better suited for production use: faster lookups, named collections, and easier integration with other tools.

---

## 💡 Example Queries

```python
response = query_engine.query("What is this article about?")
response = query_engine.query("Just say the main headline of the article.")
```

Replace these with any natural language question relevant to your documents.

---

## 🔧 Configuration

| Parameter            | Location                       | Default                    | Notes                              |
|----------------------|--------------------------------|----------------------------|------------------------------------|
| LLM model            | `main.py` — step 2             | `qwen2.5:14b`              | Any Ollama model works             |
| Chunk size           | `SentenceSplitter`             | `1024`                     | Smaller = more precise retrieval   |
| Chunk overlap        | `SentenceSplitter`             | `128`                      | Higher = fewer context gaps        |
| Embedding model      | `main.py` — step 3             | `BAAI/bge-small-en-v1.5`  | Swap for multilingual models       |
| Questions per chunk  | `QuestionsAnsweredExtractor`   | `3`                        | Increase for richer metadata       |
| ChromaDB collection  | `main.py` — step 6             | `"Deepseek"`               | Change to match your use case      |

---

## 🌍 Using a Multilingual Embedding Model

If your documents are not in English, swap the embedding model:

```python
embed_model = HuggingFaceEmbedding(
    model_name="BAAI/bge-m3"  # Multilingual — supports 100+ languages
)
```

---

## ⚠️ Notes & Limitations

- **Ingestion is slow on large documents** — because the LLM runs locally for metadata extraction. Disable `QuestionsAnsweredExtractor` for faster runs during development.
- `request_timeout=1200` is set for Ollama to handle large documents — adjust based on your machine.
- ChromaDB and the native LlamaIndex index are **independent stores** in this pipeline — they are not synced automatically.

---

## 🤝 Contributing

Pull requests are welcome! If you test this with a different LLM or embedding model, feel free to open an issue sharing your results.

---

## 📄 License

MIT — use it, fork it, build on it.