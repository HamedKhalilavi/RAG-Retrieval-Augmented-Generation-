<div align="center">

# 🚀 RAG Pipeline with LlamaIndex

[![Python](https://img.shields.io/badge/Python-3.8%2B-blue.svg)](https://www.python.org/)
[![LlamaIndex](https://img.shields.io/badge/LlamaIndex-Latest-green.svg)](https://www.llamaindex.ai/)
[![License](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)
[![Ollama](https://img.shields.io/badge/Ollama-qwen2.5%3A14b-orange.svg)](https://ollama.ai/)

**A production-ready Retrieval-Augmented Generation (RAG) system built with LlamaIndex, Ollama, and ChromaDB**

[Features](#-features) • [Installation](#-installation) • [Usage](#-usage) • [Architecture](#-architecture) • [Configuration](#-configuration) • [Contributing](#-contributing)

</div>

---

## 📋 Overview

This project implements a complete RAG pipeline for document processing, intelligent chunking, metadata extraction, and semantic search. It leverages **LlamaIndex** for orchestration, **Ollama** for local LLM inference, and **ChromaDB** for vector storage, providing a flexible and scalable solution for knowledge retrieval tasks.

### ✨ Key Highlights

- 📄 **Multi-format document loading** from local directories
- 🧠 **LLM-powered metadata extraction** (titles, Q&A pairs)
- ✂️ **Intelligent text chunking** with configurable overlap
- 🔍 **Vector-based semantic search** with HuggingFace embeddings
- 💾 **Persistent storage** options (disk, ChromaDB)
- 🎯 **Modular architecture** with 6 independent sections

---

## 🎯 Features

### Active Components (Sections 1-2)

| Feature | Description |
|---------|-------------|
| **Document Loader** | Reads documents from `data/` directory with custom metadata templates |
| **LLM Pipeline** | Uses Ollama (`qwen2.5:14b`) for intelligent text processing |
| **Text Chunking** | Splits documents into 1024-token chunks with 128-token overlap |
| **Metadata Extraction** | Automatically generates titles and Q&A pairs for each chunk |
| **Dataset Export** | Saves processed data to `QA/qa_dataset.json` |

### Optional Components (Sections 3-6, Commented)

- **Vector Indexing**: HuggingFace embeddings (`BAAI/bge-small-en-v1.5`)
- **Disk Persistence**: Save/load indexes from `vectors/` directory
- **ChromaDB Integration**: Persistent vector store with collection management
- **Query Engine**: Natural language querying over indexed documents

---

## 🛠️ Installation

### Prerequisites

- Python 3.8+
- [Ollama](https://ollama.ai/) installed and running
- Ollama model `qwen2.5:14b` pulled:
```bash
  ollama pull qwen2.5:14b
  
