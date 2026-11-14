# DocuQuery — AI-Powered Document Intelligence Platform

[![FastAPI](https://img.shields.io/badge/Backend-FastAPI-009688.svg?logo=fastapi)](https://fastapi.tiangolo.com/)
[![Next.js](https://img.shields.io/badge/Frontend-Next.js%2014-black.svg?logo=next.js)](https://nextjs.org/)
[![TypeScript](https://img.shields.io/badge/TypeScript-007ACC?logo=typescript&logoColor=white)](https://www.typescriptlang.org/)
[![ChromaDB](https://img.shields.io/badge/VectorStore-ChromaDB-blue.svg)](https://www.trychroma.com/)
[![OpenAI](https://img.shields.io/badge/LLM-OpenAI%20API-412991.svg?logo=openai)](https://openai.com/)
[![Docker](https://img.shields.io/badge/Container-Docker-2496ED.svg?logo=docker)](https://www.docker.com/)
[![CI](https://github.com/ApurvvGupta/DocuQuery/actions/workflows/ci.yml/badge.svg)](https://github.com/ApurvvGupta/DocuQuery/actions)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)

A full-stack **Retrieval-Augmented Generation (RAG)** platform enabling users to upload enterprise documents (PDFs, reports, manuals) and query them in natural language. Generates hallucination-resistant answers strictly grounded in source content and cited by precise page reference numbers.

---

## 🌟 Key Features

- **Multi-Page Text Extraction & Parsing:** Structured document parsing preserving exact page offsets and document metadata.
- **Semantic Chunking:** Context-aware text segmentation preventing boundary context loss across paragraphs and headings.
- **Dense Vector Search:** High-dimensional vector indexing using ChromaDB with cosine similarity retrieval.
- **Page-Level Grounded Citations:** RAG response synthesizer enforcing verifiable page citations for every factual statement.
- **Document Management:** Upload, list, query, and delete documents via REST API with full lifecycle control.
- **Query History:** In-session query history with one-click replay of previous questions.
- **Modern Full-Stack Stack:** Next.js 14 + TypeScript frontend paired with an asynchronous FastAPI backend.
- **Dockerized Architecture:** Multi-service orchestration for frontend, backend API, and ChromaDB vector store with health checks.
- **CI/CD Pipeline:** Automated testing and Docker build validation via GitHub Actions.

---

## 🏗️ System Architecture

```mermaid
graph TD
    User([User / Browser]) -->|Upload PDF / Query| NextUI[Next.js 14 Frontend]
    NextUI -->|REST API| APIServer[FastAPI Backend]
    
    subgraph "Document Processing Pipeline"
        APIServer -->|Upload Stream| Parser[PDF Parser & Page Extractor]
        Parser -->|Pages & Metadata| Chunker[Semantic Chunker]
        Chunker -->|Text Chunks| Embedder[OpenAI Embedding Generator]
        Embedder -->|Dense Vectors| VectorDB[(ChromaDB)]
    end

    subgraph "Grounded Retrieval & Generation"
        APIServer -->|Natural Language Query| VectorDB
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
│   │   ├── api/routes.py          # Upload, Query, Delete & List Endpoints
│   │   ├── core/
│   │   │   ├── parser.py          # PDF text extraction with page tracking
│   │   │   ├── chunker.py         # Semantic chunking engine
│   │   │   ├── embeddings.py      # OpenAI vector embedding generation
│   │   │   ├── vectorstore.py     # ChromaDB collection management
│   │   │   └── rag.py             # Grounded response synthesis & citations
│   │   ├── models/schemas.py      # Pydantic data schemas
│   │   ├── config.py              # Centralized application settings
│   │   └── main.py                # FastAPI entrypoint
│   ├── tests/
│   │   ├── test_parser.py         # Parser unit tests
│   │   ├── test_chunker.py        # Chunker unit tests
│   │   ├── test_embeddings.py     # Embedding service tests
│   │   └── test_api.py            # API integration tests
│   ├── Dockerfile
│   ├── pyproject.toml
│   └── requirements.txt
├── frontend/
│   ├── src/
│   │   ├── app/
│   │   │   ├── layout.tsx         # Root layout with metadata
│   │   │   ├── globals.css        # Tailwind CSS imports
│   │   │   └── page.tsx           # Document intelligence dashboard
│   ├── tailwind.config.ts
│   ├── tsconfig.json
│   ├── next.config.js
│   ├── package.json
│   └── Dockerfile
├── .github/workflows/ci.yml       # CI pipeline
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

Edit `.env` and add your OpenAI API key:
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

| Method   | Endpoint                      | Description                              |
| -------- | ----------------------------- | ---------------------------------------- |
| `GET`    | `/health`                     | Service health check                     |
| `POST`   | `/api/documents/upload`       | Upload & index a PDF or TXT document     |
| `POST`   | `/api/documents/query`        | Query documents with grounded RAG        |
| `GET`    | `/api/documents/list`         | List all indexed documents               |
| `DELETE` | `/api/documents/{doc_id}`     | Delete a document and its vector chunks  |

---

## 🤝 Contributing

1. Fork the repository
2. Create a feature branch: `git checkout -b feat/your-feature`
3. Commit changes with conventional commits: `git commit -m "feat: add X"`
4. Push and open a Pull Request

---

## 🛡️ License

Distributed under the MIT License. See [`LICENSE`](LICENSE) for details.
