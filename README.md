# 🧠 RAGi — Local Agentic RAG Assistant

> A **production-grade, fully local** Retrieval-Augmented Generation (RAG) system.
> Zero cloud calls. Zero API costs. Every byte stays on your machine.

[![Python](https://img.shields.io/badge/Python-3.10%2B-blue?style=flat-square&logo=python)](https://python.org)
[![LlamaIndex](https://img.shields.io/badge/LlamaIndex-Core-purple?style=flat-square)](https://www.llamaindex.ai/)
[![LangGraph](https://img.shields.io/badge/LangGraph-Agentic-orange?style=flat-square)](https://langchain-ai.github.io/langgraph/)
[![ChromaDB](https://img.shields.io/badge/ChromaDB-Vector%20Store-green?style=flat-square)](https://www.trychroma.com/)
[![Streamlit](https://img.shields.io/badge/Streamlit-UI-red?style=flat-square&logo=streamlit)](https://streamlit.io/)
[![Ollama](https://img.shields.io/badge/Ollama-Local%20LLM-black?style=flat-square)](https://ollama.com)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow?style=flat-square)](LICENSE)

---

## ✨ What Makes This Different

Most RAG demos use basic chunking and a single retriever. RAGi is built around a proper agentic pipeline:

| Feature | This Project |
|---|---|
| **Query Routing** | LangGraph state machine — auto-routes to RAG or direct chat |
| **Chunking** | Semantic chunking (embedding-based topic boundaries) |
| **Retrieval** | Hybrid search: dense vector (ChromaDB) + sparse BM25, fused via Reciprocal Rank Fusion |
| **Reranking** | LLM-based reranking (top-N re-scored by the language model) |
| **YouTube Ingestion** | Local GPU transcription via Faster-Whisper with timestamp-linked citations |
| **Privacy** | 100% local — no OpenAI, no external APIs, no data leaves your machine |

---

## 🏗️ Architecture

```
┌─────────────────────────────────────────────────────────┐
│                        INGESTION                        │
│                                                         │
│  PDF / DOCX / TXT / CSV / Web URL / YouTube URL         │
│              │                │                         │
│              ▼                ▼                         │
│     SimpleDirectoryReader   Faster-Whisper (GPU)        │
│              │                │  (timestamped segments) │
│              └────────┬───────┘                         │
│                       ▼                                 │
│            SemanticSplitterNodeParser                   │
│         (embedding-based topic boundaries)              │
│                       │                                 │
│          ┌────────────┴────────────┐                    │
│          ▼                        ▼                     │
│       ChromaDB               docstore.json              │
│    (dense vectors)          (BM25 node pool)            │
└─────────────────────────────────────────────────────────┘
                       │
                       ▼
┌─────────────────────────────────────────────────────────┐
│                  QUERY (LangGraph)                      │
│                                                         │
│   User Query ──► [Router Node]                          │
│                      │                                  │
│            ┌─────────┴──────────┐                       │
│            ▼                   ▼                        │
│       [RAG Node]          [Chat Node]                   │
│            │                   │                        │
│   QueryFusionRetriever    Direct LLM call               │
│   (Vector + BM25 RRF)                                   │
│            │                                            │
│       LLMRerank (top-3)                                 │
│            │                                            │
│       QA PromptTemplate                                 │
│            │                                            │
│       Ollama LLM (local)                                │
│            │                                            │
│   Response + Source Citations                           │
└─────────────────────────────────────────────────────────┘
```

---

## ⚡ Quick Start

### 1. Prerequisites

- [Ollama](https://ollama.com) installed and running
- Python 3.10+
- A CUDA-capable GPU *(or CPU — just slower)*
- [FFmpeg](https://ffmpeg.org) *(only needed for YouTube audio transcription)*

### 2. Pull Ollama Models

```bash
ollama pull llama3.1:8b        # LLM for generation and routing
ollama pull nomic-embed-text   # Embedding model
```

### 3. Set Up Python Environment

```bash
# Create and activate virtual environment
python -m venv .venv
.venv\Scripts\activate          # Windows
# source .venv/bin/activate     # Mac/Linux

# Install dependencies
pip install -r requirements.txt
```

### 4. Configure Environment

```bash
cp .env.example .env
# .env is pre-configured with sensible defaults — no changes needed to get started
```

```env
MODEL_NAME=llama3.1:8b
EMBED_MODEL=nomic-embed-text
CHROMA_PATH=./chroma_db
```

---

## 🚀 Usage

### Step 1 — Verify Infrastructure

```bash
python check_setup.py
```
Confirms GPU is recognized and Ollama is reachable.

### Step 2 — Initialize ChromaDB

```bash
python database_setup.py
```
Creates the persistent vector store collection.

### Step 3 — (Optional) CLI Ingestion

Place PDFs in `./data/`, then:

```bash
python ingest.py
```

Or use the **Knowledge Base tab** inside the UI to ingest PDFs, websites, or YouTube videos interactively.

### Step 4 — Launch the App

```bash
streamlit run app.py
```

Open **http://localhost:8501** in your browser.

---

## 📁 Project Structure

```
RAGi/
├── .env.example          # 🔑 Environment variable template (safe to commit)
├── app.py                # 🌐 Streamlit UI + full agentic RAG pipeline
├── ingest.py             # 📥 CLI document ingestion script
├── database_setup.py     # 🗄️ ChromaDB collection initializer
├── check_setup.py        # 🔍 GPU + Ollama connectivity check
├── test_inference.py     # 🧪 Quick Ollama smoke test
├── requirements.txt      # 📦 Python dependencies
├── data/                 # 📂 Drop PDFs here for CLI ingestion (git-ignored)
└── chroma_db/            # 🧬 Persistent vector store (git-ignored)
```

---

## 🎛️ Key Features

### Agentic Query Routing (LangGraph)
Every query is first classified by a **LangGraph state machine**. Greetings and general questions route to a direct LLM call; knowledge-based questions trigger the full RAG pipeline. No wasted retrieval on casual conversation.

### Hybrid Retrieval (Dense + Sparse → RRF)
Combines **ChromaDB vector search** (semantic similarity) with **BM25 keyword search**. Results are merged using **Reciprocal Rank Fusion**, which consistently outperforms either retriever alone.

### Semantic Chunking
Uses `SemanticSplitterNodeParser` from LlamaIndex — chunks boundaries are determined by **embedding similarity** between sentences, not by fixed token counts. This means each chunk is a coherent topic unit.

### LLM Reranking
After retrieval, the top-K candidates are **re-scored by the LLM itself** before synthesis. This filters out chunks that are superficially relevant but don't actually answer the query.

### YouTube → Searchable Knowledge
Paste any YouTube URL. RAGi downloads the audio, transcribes it locally via **Faster-Whisper** (GPU-accelerated), and stores each segment as a separate chunk — with **clickable timestamp citations** in the UI.

### Source Citations
Every answer links back to its source chunks, with relevance scores and (for YouTube) deep-linked timestamps.

---

## 🔧 Optional Enhancements

### LlamaParse (Superior PDF Parsing)

```bash
pip install llama-parse
```

Add to `.env`:
```env
LLAMA_CLOUD_API_KEY=your_key_here
```

Get a free key at [cloud.llamaindex.ai](https://cloud.llamaindex.ai).

### YouTube Audio Transcription (FFmpeg)

Required only when using the local Whisper mode:

```powershell
winget install -e --id Gyan.FFmpeg
```

Restart your terminal so `ffmpeg` is on PATH.

### Model Size Reference

| Model           | VRAM    | Notes                   |
|:----------------|:--------|:------------------------|
| `llama3.1:8b`   | ~5–6 GB | ✅ Default              |
| `llama3.1:8b-q4`| ~4.5 GB | ✅ Faster (quantized)   |
| `mistral:7b`    | ~4–5 GB | ✅ Good alternative     |
| `llama3.1:70b`  | >40 GB  | ❌ Needs 2× A100        |

**Whisper model sizes** (for YouTube transcription):

| Model      | VRAM  | Accuracy               |
|:-----------|:------|:-----------------------|
| `tiny`     | ~1 GB | Fast, good enough      |
| `small`    | ~2 GB | ✅ Recommended default |
| `medium`   | ~5 GB | High accuracy          |
| `large-v3` | ~10 GB| Near-human accuracy    |

---

## 🛠️ Tech Stack

| Layer | Technology |
|:------|:-----------|
| LLM | [Ollama](https://ollama.com) (Llama 3.1, Mistral, etc.) |
| Embeddings | `nomic-embed-text` via Ollama |
| Orchestration | [LlamaIndex Core](https://www.llamaindex.ai/) |
| Agentic Routing | [LangGraph](https://langchain-ai.github.io/langgraph/) |
| Vector Store | [ChromaDB](https://www.trychroma.com/) |
| Sparse Retrieval | BM25 (`llama-index-retrievers-bm25`) |
| Audio Transcription | [Faster-Whisper](https://github.com/SYSTRAN/faster-whisper) |
| UI | [Streamlit](https://streamlit.io/) |

---

## 📝 License

MIT — Use freely for personal and commercial projects.
