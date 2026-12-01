"""FastAPI endpoint routes for ChromaDB-backed document management and RAG Q&A."""

import os
import uuid
import hashlib
import logging
from dataclasses import dataclass
from datetime import datetime, timezone
from typing import List, Optional
from fastapi import APIRouter, UploadFile, File, HTTPException, Depends, Query
from ..config import Settings, get_settings
from ..models.schemas import (
    DocumentUploadResponse,
    DocumentSummary,
    DocumentChunksResponse,
    VectorStoreStatsResponse,
    QueryRequest,
    QueryResponse,
)
from ..core.parser import DocumentParser
from ..core.chunker import SemanticChunker
from ..core.embeddings import EmbeddingService
from ..core.vectorstore import ChromaVectorStore
from ..core.rag import RAGService

logger = logging.getLogger(__name__)
router = APIRouter(prefix="/api/documents", tags=["Documents"])


@dataclass
class AppServices:
    """Container holding wired core RAG and ChromaDB services."""
    settings: Settings
    vectorstore: ChromaVectorStore
    embedding_service: EmbeddingService
    rag_service: RAGService
    chunker: SemanticChunker


_services_instance: Optional[AppServices] = None


def create_services(
    settings: Optional[Settings] = None,
    vectorstore: Optional[ChromaVectorStore] = None,
) -> AppServices:
    """Build wired service graph from Settings and an optional ChromaVectorStore."""
    cfg = settings or get_settings()
    store = vectorstore or ChromaVectorStore(
        persist_directory=cfg.chroma_persist_dir,
        collection_name=cfg.chroma_collection,
        host=cfg.chroma_host or None,
        port=cfg.chroma_port,
        ssl=cfg.chroma_ssl,
    )
    embedder = EmbeddingService(
        model_name=cfg.embedding_model,
        api_key=cfg.openai_api_key,
    )
    rag = RAGService(
        vectorstore=store,
        embedding_service=embedder,
        model_name=cfg.llm_model,
        temperature=cfg.llm_temperature,
        api_key=cfg.openai_api_key,
    )
    chunker = SemanticChunker(
        chunk_size=cfg.chunk_size,
        chunk_overlap=cfg.chunk_overlap,
    )
    return AppServices(
        settings=cfg,
        vectorstore=store,
        embedding_service=embedder,
        rag_service=rag,
        chunker=chunker,
    )


def get_services() -> AppServices:
    """FastAPI dependency returning the singleton AppServices instance."""
    global _services_instance
    if _services_instance is None:
        _services_instance = create_services()
    return _services_instance


@router.post("/upload", response_model=DocumentUploadResponse)
async def upload_document(
    file: UploadFile = File(...),
    deduplicate: bool = Query(default=False, description="Reuse existing document if content hash matches"),
    services: AppServices = Depends(get_services),
):
    """Upload PDF, text, or Markdown document, chunk content, embed, and store in ChromaDB."""
    filename = os.path.basename(file.filename or "")
    lower_name = filename.lower()
    if not filename or not lower_name.endswith((".pdf", ".txt", ".md", ".markdown")):
        raise HTTPException(
            status_code=400,
            detail="Only .pdf, .txt, and .md files are supported.",
        )

    file_bytes = await file.read()
    if not file_bytes:
        raise HTTPException(status_code=400, detail="Uploaded file is empty.")

    max_bytes = services.settings.max_upload_size_mb * 1024 * 1024
    if len(file_bytes) > max_bytes:
        raise HTTPException(
            status_code=413,
            detail=f"File exceeds maximum upload size of {services.settings.max_upload_size_mb} MB.",
        )

    content_hash = hashlib.sha256(file_bytes).hexdigest()
    if deduplicate:
        existing = services.vectorstore.find_by_content_hash(content_hash)
        if existing is not None:
            return DocumentUploadResponse(
                doc_id=existing["doc_id"],
                filename=existing["filename"],
                total_pages=existing["pages"],
                total_chunks=existing["chunks"],
                content_hash=content_hash,
                already_indexed=True,
                message=f"Document '{existing['filename']}' already indexed in ChromaDB (id: {existing['doc_id']}).",
            )

    doc_id = str(uuid.uuid4())[:8]
    uploaded_at = datetime.now(timezone.utc).isoformat()

    try:
        if lower_name.endswith(".pdf"):
            try:
                pages = DocumentParser.parse_pdf(file_bytes, filename)
            except ValueError as ve:
                raise HTTPException(status_code=400, detail=str(ve))
        elif lower_name.endswith((".md", ".markdown")):
            pages = DocumentParser.parse_markdown(
                file_bytes.decode("utf-8", errors="ignore"), filename
            )
        else:
            pages = DocumentParser.parse_text(file_bytes.decode("utf-8", errors="ignore"), filename)

        if not pages:
            raise HTTPException(status_code=400, detail="Document contains no extractable text.")

        chunks = services.chunker.chunk_pages(
            pages,
            doc_id,
            extra_metadata={
                "uploaded_at": uploaded_at,
                "content_hash": content_hash,
            },
        )
        if not chunks:
            raise HTTPException(status_code=400, detail="Document contains no extractable text.")

        chunk_texts = [c.text for c in chunks]
        embeddings = services.embedding_service.embed_texts(chunk_texts)
        services.vectorstore.add_chunks(chunks, embeddings)

        return DocumentUploadResponse(
            doc_id=doc_id,
            filename=filename,
            total_pages=len(pages),
            total_chunks=len(chunks),
            content_hash=content_hash,
            already_indexed=False,
            message=f"Document '{filename}' successfully processed and indexed.",
        )
    except HTTPException:
        raise
    except Exception as e:
        logger.error("Error processing document '%s': %s", filename, e)
        raise HTTPException(status_code=500, detail=f"Failed to process document: {str(e)}")


@router.post("/query", response_model=QueryResponse)
async def query_documents(
    request: QueryRequest,
    services: AppServices = Depends(get_services),
):
    """Query indexed ChromaDB documents and receive an answer grounded by page citations."""
    if not request.question.strip():
        raise HTTPException(status_code=400, detail="Question must not be empty.")
    if (
        request.page_min is not None
        and request.page_max is not None
        and request.page_min > request.page_max
    ):
        raise HTTPException(status_code=400, detail="page_min cannot be greater than page_max.")

    try:
        return services.rag_service.answer_query(
            query=request.question,
            doc_id=request.doc_id,
            doc_ids=request.doc_ids,
            top_k=request.top_k,
            page_min=request.page_min,
            page_max=request.page_max,
            min_similarity=request.min_similarity,
            retrieval_mode=request.retrieval_mode,
        )
    except Exception as e:
        logger.error("RAG Query failed: %s", e)
        raise HTTPException(status_code=500, detail=f"Query error: {str(e)}")


@router.get("/list", response_model=List[DocumentSummary])
async def list_documents(services: AppServices = Depends(get_services)):
    """List all indexed documents persisted in ChromaDB."""
    return services.vectorstore.list_documents()


@router.get("/stats", response_model=VectorStoreStatsResponse)
async def vectorstore_stats(services: AppServices = Depends(get_services)):
    """Return live ChromaDB collection and document counts."""
    try:
        return services.vectorstore.get_stats()
    except Exception as e:
        logger.error("Failed to fetch ChromaDB stats: %s", e)
        raise HTTPException(status_code=500, detail=f"ChromaDB stats error: {str(e)}")


@router.get("/{doc_id}", response_model=DocumentSummary)
async def get_document(doc_id: str, services: AppServices = Depends(get_services)):
    """Fetch metadata and page summary for a single ChromaDB-indexed document."""
    doc = services.vectorstore.get_document(doc_id)
    if doc is None:
        raise HTTPException(status_code=404, detail=f"Document '{doc_id}' not found.")
    return doc


@router.get("/{doc_id}/chunks", response_model=DocumentChunksResponse)
async def get_document_chunks(
    doc_id: str,
    page: Optional[int] = Query(default=None, ge=1, description="Optional 1-indexed page filter"),
    limit: int = Query(default=100, ge=1, le=500),
    offset: int = Query(default=0, ge=0),
    services: AppServices = Depends(get_services),
):
    """Inspect indexed ChromaDB chunks for a document and optional page."""
    doc = services.vectorstore.get_document(doc_id)
    if doc is None:
        raise HTTPException(status_code=404, detail=f"Document '{doc_id}' not found.")
    chunks = services.vectorstore.get_document_chunks(
        doc_id=doc_id,
        page=page,
        limit=limit,
        offset=offset,
    )
    return DocumentChunksResponse(
        doc_id=doc_id,
        filename=doc["filename"],
        total_chunks=doc["chunks"],
        chunks=chunks,
    )


@router.delete("/{doc_id}")
async def delete_document(doc_id: str, services: AppServices = Depends(get_services)):
    """Remove a document and all of its chunks from ChromaDB."""
    doc_info = services.vectorstore.get_document(doc_id)
    if doc_info is None:
        raise HTTPException(status_code=404, detail=f"Document '{doc_id}' not found.")

    try:
        deleted_chunks = services.vectorstore.delete_by_doc_id(doc_id)
        logger.info("Deleted document '%s' (%s, %d chunks).", doc_id, doc_info["filename"], deleted_chunks)
        return {
            "message": f"Document '{doc_info['filename']}' (id: {doc_id}) successfully deleted.",
            "doc_id": doc_id,
            "deleted_chunks": deleted_chunks,
        }
    except Exception as e:
        logger.error("Failed to delete document '%s': %s", doc_id, e)
        raise HTTPException(status_code=500, detail=f"Deletion error: {str(e)}")
