# DocuQuery — AI-Powered Document Intelligence Platform

[![FastAPI](https://img.shields.io/badge/Backend-FastAPI-009688.svg?logo=fastapi)](https://fastapi.tiangolo.com/)
[![Next.js](https://img.shields.io/badge/Frontend-Next.js%2014-black.svg?logo=next.js)](https://nextjs.org/)
[![TypeScript](https://img.shields.io/badge/TypeScript-007ACC?logo=typescript&logoColor=white)](https://www.typescriptlang.org/)
[![ChromaDB](https://img.shields.io/badge/VectorStore-ChromaDB-blue.svg)](https://www.trychroma.com/)
[![OpenAI](https://img.shields.io/badge/LLM-OpenAI%20API-412991.svg?logo=openai)](https://openai.com/)
[![Docker](https://img.shields.io/badge/Container-Docker-2496ED.svg?logo=docker)](https://www.docker.com/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)

A full-stack **Retrieval-Augmented Generation (RAG)** platform enabling users to upload enterprise documents (PDFs, reports, manuals) and query them in natural language. Generates hallucination-resistant answers strictly grounded in source content and cited by precise page reference numbers.

---

## 🌟 Key Features

- **Multi-Format Text Extraction & Parsing:** Structured parsing for PDF, TXT, and heading/section-tracked Markdown (`.md`) preserving exact page/section offsets and document metadata.
- **Sentence-Aware Semantic Chunking:** Context-aware text segmentation preserving sentence boundaries and page references.
- **ChromaDB Hybrid Retrieval & Persistent Catalog:** Supports both local `PersistentClient` and containerized `HttpClient` modes with Hybrid Search (ChromaDB dense cosine similarity + Okapi BM25 via Reciprocal Rank Fusion), metadata filtering (`doc_id`, `doc_ids`, `page_min`/`page_max`), and SHA-256 content-hash deduplication.
- **Page-Level Grounded Citations:** RAG response synthesizer enforcing verifiable page citations and source snippets for every answer, with deterministic local lexical-hash fallback embeddings when offline.
- **Document Library & Chunk Inspector:** Upload, list, inspect ChromaDB chunks by page, query across single or all indexed documents, and delete documents with full vector cleanup.
- **Query History:** In-session query history with one-click replay of previous questions and citation scopes.
- **Modern Full-Stack Stack:** Next.js 14 + TypeScript frontend paired with an asynchronous FastAPI backend.
- **Dockerized Architecture:** Multi-service orchestration for frontend, backend API, and ChromaDB vector store with health checks.

---

## 🏗️ System Architecture

```mermaid
graph TD
    User([User / Browser]) -->|Upload PDF / Query| NextUI[Next.js 14 Frontend]
    NextUI -->|REST API| APIServer[FastAPI Backend]
    
    subgraph "Document Processing Pipeline"
        APIServer -->|Upload Stream| Parser[PDF Parser & Page Extractor]
        Parser -->|Pages & Metadata| Chunker[Semantic Chunker]
        Chunker -->|Text Chunks| Embedder[Embedding Generator]
        Embedder -->|Dense Vectors + Metadata| VectorDB[(ChromaDB)]
    end

    subgraph "Grounded Retrieval & Generation"
        APIServer -->|Query + Page/Doc Filters| VectorDB
        VectorDB -->|Top-K Context Chunks| Synthesizer[Grounded LLM Synthesizer]
        Synthesizer -->|Cited Answers + Page Ref| NextUI
    end
```

---

## 📂 Project Structure

```
DocuQuery/
├── backend/
│   ├── app/
│   │   ├── api/routes.py          # Upload, Query, Stats, Chunks, Detail & Delete Endpoints
│   │   ├── core/
│   │   │   ├── parser.py          # PDF, TXT & Markdown section-aware extraction
│   │   │   ├── chunker.py         # Sentence-aware semantic chunking engine
│   │   │   ├── embeddings.py      # OpenAI & deterministic fallback embedding generation
│   │   │   ├── hybrid.py          # Okapi BM25 & Reciprocal Rank Fusion scoring
│   │   │   ├── vectorstore.py     # ChromaDB HttpClient/PersistentClient, hybrid search & catalog
│   │   │   └── rag.py             # Grounded response synthesis & citations
│   │   ├── models/schemas.py      # Pydantic data schemas
│   │   ├── config.py              # Centralized application settings
│   │   └── main.py                # FastAPI entrypoint & ChromaDB health check
│   ├── tests/
│   │   ├── test_parser.py         # Parser unit tests
│   │   ├── test_chunker.py        # Chunker unit tests
│   │   ├── test_embeddings.py     # Embedding service tests
│   │   ├── test_vectorstore.py    # ChromaDB unit & persistence tests
│   │   ├── test_rag.py            # RAG integration tests
│   │   └── test_api.py            # API integration tests
│   ├── Dockerfile
│   ├── pyproject.toml
│   └── requirements.txt
├── frontend/
│   ├── src/
│   │   ├── app/
│   │   │   ├── layout.tsx         # Root layout with metadata
│   │   │   ├── globals.css        # Tailwind CSS imports
│   │   │   └── page.tsx           # Document intelligence dashboard & chunk inspector
│   ├── tailwind.config.ts
│   ├── tsconfig.json
│   ├── next.config.js
│   ├── package.json
│   └── Dockerfile
├── docker-compose.yml
├── .env.example
├── LICENSE
└── README.md
```

---

## 🚀 Quick Start

### 1. Clone & Configure

```bash
git clone https://github.com/ApurvvGupta/DocuQuery.git
cd DocuQuery
cp .env.example .env
```

Edit `.env` and configure your environment (add `OPENAI_API_KEY` for OpenAI embeddings & chat, or leave blank to use deterministic local lexical-hash fallback embeddings):
```env
OPENAI_API_KEY=sk-your-key-here
```

### 2. Launch with Docker Compose

```bash
docker-compose up --build
```

| Service    | URL                          |
| ---------- | ---------------------------- |
| Frontend   | http://localhost:3000         |
| API Docs   | http://localhost:8000/docs    |
| Health     | http://localhost:8000/health  |
| ChromaDB   | http://localhost:8001         |

### 3. Local Development (without Docker)

**Backend:**
```bash
cd backend
python -m venv .venv
source .venv/bin/activate  # Windows: .venv\Scripts\activate
pip install -r requirements.txt
uvicorn app.main:app --reload --port 8000
```

**Frontend:**
```bash
cd frontend
npm install
npm run dev
```

---

## 🧪 Running Tests

```bash
cd backend
pip install -r requirements.txt
python -m pytest tests/ -v
```

---

## 📡 API Endpoints

| Method   | Endpoint                          | Description                                       |
| -------- | --------------------------------- | ------------------------------------------------- |
| `GET`    | `/health`                         | Service & live ChromaDB heartbeat check           |
| `POST`   | `/api/documents/upload`           | Upload & index PDF/TXT/MD (`?deduplicate=true`)   |
| `POST`   | `/api/documents/query`            | Query ChromaDB (`hybrid`/`dense`) + page filters  |
| `GET`    | `/api/documents/list`             | List all documents persisted in ChromaDB          |
| `GET`    | `/api/documents/stats`            | Live ChromaDB collection and document metrics     |
| `GET`    | `/api/documents/{doc_id}`         | Get metadata & indexed pages for a document       |
| `GET`    | `/api/documents/{doc_id}/chunks`  | Inspect indexed ChromaDB chunks (`?page=N`)       |
| `DELETE` | `/api/documents/{doc_id}`         | Delete a document and all of its ChromaDB chunks  |

---

## 🤝 Contributing

1. Fork the repository
2. Create a feature branch: `git checkout -b feat/your-feature`
3. Commit changes with conventional commits: `git commit -m "feat: add X"`
4. Push and open a Pull Request

---

## 🛡️ License

Distributed under the MIT License. See [`LICENSE`](LICENSE) for details.
