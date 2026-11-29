"""Vector storage, metadata catalog, and similarity retrieval using ChromaDB."""

import os
import logging
from collections import defaultdict
from typing import List, Dict, Any, Optional
import chromadb
from chromadb.config import Settings as ChromaSettings
from .chunker import TextChunk

logger = logging.getLogger(__name__)


def _sanitize_metadata(metadata: Dict[str, Any]) -> Dict[str, Any]:
    """Ensure all metadata values conform to ChromaDB primitive types."""
    sanitized: Dict[str, Any] = {}
    for key, value in metadata.items():
        if value is None:
            continue
        if isinstance(value, (str, int, float, bool)):
            sanitized[key] = value
        else:
            sanitized[key] = str(value)
    return sanitized


def _build_where_filter(
    filter_doc_id: Optional[str] = None,
    filter_doc_ids: Optional[List[str]] = None,
    page_min: Optional[int] = None,
    page_max: Optional[int] = None,
) -> Optional[Dict[str, Any]]:
    """Build a ChromaDB `where` metadata filter from optional doc and page constraints."""
    clauses: List[Dict[str, Any]] = []

    if filter_doc_ids is not None:
        unique_ids = list(dict.fromkeys(d for d in filter_doc_ids if d))
        if len(unique_ids) == 1:
            clauses.append({"doc_id": unique_ids[0]})
        elif len(unique_ids) > 1:
            clauses.append({"doc_id": {"$in": unique_ids}})
    elif filter_doc_id:
        clauses.append({"doc_id": filter_doc_id})

    if page_min is not None:
        clauses.append({"page": {"$gte": page_min}})
    if page_max is not None:
        clauses.append({"page": {"$lte": page_max}})

    if not clauses:
        return None
    if len(clauses) == 1:
        return clauses[0]
    return {"$and": clauses}


def _aggregate_document(doc_id: str, metadatas: List[Dict[str, Any]]) -> Dict[str, Any]:
    """Aggregate chunk-level ChromaDB metadata into a document summary."""
    filename = "Unknown"
    total_pages = 0
    uploaded_at = ""
    content_hash = ""
    pages_seen = set()

    for meta in metadatas:
        if filename == "Unknown" and meta.get("source"):
            filename = str(meta["source"])
        if not uploaded_at and meta.get("uploaded_at"):
            uploaded_at = str(meta["uploaded_at"])
        if not content_hash and meta.get("content_hash"):
            content_hash = str(meta["content_hash"])
        if meta.get("total_pages") is not None:
            total_pages = max(total_pages, int(meta["total_pages"]))
        if meta.get("page") is not None:
            pages_seen.add(int(meta["page"]))

    return {
        "doc_id": doc_id,
        "filename": filename,
        "pages": max(total_pages, len(pages_seen)),
        "chunks": len(metadatas),
        "uploaded_at": uploaded_at,
        "content_hash": content_hash,
        "page_numbers": sorted(pages_seen),
    }


class ChromaVectorStore:
    """Manages document collections, persistent metadata catalog, and similarity searches in ChromaDB."""

    def __init__(
        self,
        persist_directory: str = "./data/chroma",
        collection_name: str = "docuquery_documents",
        host: Optional[str] = None,
        port: int = 8000,
        ssl: bool = False,
        client: Optional[Any] = None,
    ):
        self.persist_directory = persist_directory
        self.collection_name = collection_name
        self.host = (host or "").strip()
        self.port = port
        self.ssl = ssl

        chroma_settings = ChromaSettings(anonymized_telemetry=False)

        if client is not None:
            self.client = client
            self.mode = "custom"
        elif self.host:
            self.client = chromadb.HttpClient(
                host=self.host,
                port=self.port,
                ssl=self.ssl,
                settings=chroma_settings,
            )
            self.mode = "http"
        else:
            os.makedirs(persist_directory, exist_ok=True)
            self.client = chromadb.PersistentClient(
                path=persist_directory,
                settings=chroma_settings,
            )
            self.mode = "persistent"

        self.collection = self.client.get_or_create_collection(
            name=collection_name,
            metadata={"hnsw:space": "cosine"},
        )
        logger.info("ChromaDB initialized (%s mode) with collection: %s", self.mode, collection_name)

    def add_chunks(self, chunks: List[TextChunk], embeddings: List[List[float]]) -> None:
        """Upsert embedded chunks into the ChromaDB collection."""
        if not chunks:
            return
        if len(chunks) != len(embeddings):
            raise ValueError(
                f"Chunk count ({len(chunks)}) does not match embedding count ({len(embeddings)})."
            )

        ids = [c.chunk_id for c in chunks]
        documents = [c.text for c in chunks]
        metadatas = [_sanitize_metadata(c.metadata) for c in chunks]

        self.collection.upsert(
            ids=ids,
            embeddings=embeddings,
            documents=documents,
            metadatas=metadatas,
        )
        logger.info("Indexed %d chunks into ChromaDB.", len(chunks))

    def similarity_search(
        self,
        query_embedding: List[float],
        top_k: int = 5,
        filter_doc_id: Optional[str] = None,
        filter_doc_ids: Optional[List[str]] = None,
        page_min: Optional[int] = None,
        page_max: Optional[int] = None,
        min_similarity: Optional[float] = None,
    ) -> List[Dict[str, Any]]:
        """Retrieve top-K matching document chunks with page and document metadata."""
        if top_k <= 0:
            return []
        if filter_doc_ids is not None and len([d for d in filter_doc_ids if d]) == 0 and not filter_doc_id:
            return []

        total_count = self.collection.count()
        if total_count == 0:
            return []

        where_filter = _build_where_filter(
            filter_doc_id=filter_doc_id,
            filter_doc_ids=filter_doc_ids,
            page_min=page_min,
            page_max=page_max,
        )

        results = self.collection.query(
            query_embeddings=[query_embedding],
            n_results=min(top_k, total_count),
            where=where_filter,
            include=["documents", "metadatas", "distances"],
        )

        retrieved: List[Dict[str, Any]] = []
        ids_batch = (results.get("ids") or [[]])[0]
        docs_batch = (results.get("documents") or [[]])[0]
        metas_batch = (results.get("metadatas") or [[]])[0]
        dists_batch = (results.get("distances") or [[]])[0]

        for chunk_id, doc, meta, dist in zip(ids_batch, docs_batch, metas_batch, dists_batch):
            similarity_score = round(1.0 - float(dist), 4)
            if min_similarity is not None and similarity_score < min_similarity:
                continue
            retrieved.append({
                "chunk_id": chunk_id,
                "doc_id": meta.get("doc_id", ""),
                "text": doc,
                "metadata": meta,
                "page": int(meta.get("page", 1)),
                "source": meta.get("source", "Document"),
                "similarity_score": similarity_score,
            })

        return retrieved

    def list_documents(self) -> List[Dict[str, Any]]:
        """List all documents currently persisted in ChromaDB."""
        if self.collection.count() == 0:
            return []

        records = self.collection.get(include=["metadatas"])
        grouped: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
        for meta in records.get("metadatas") or []:
            if not meta:
                continue
            doc_id = meta.get("doc_id")
            if doc_id:
                grouped[str(doc_id)].append(meta)

        documents = [_aggregate_document(doc_id, metas) for doc_id, metas in grouped.items()]
        documents.sort(key=lambda d: (d["uploaded_at"], d["doc_id"]), reverse=True)
        return documents

    def get_document(self, doc_id: str) -> Optional[Dict[str, Any]]:
        """Retrieve document summary and indexed pages from ChromaDB by doc_id."""
        records = self.collection.get(where={"doc_id": doc_id}, include=["metadatas"])
        metadatas = [m for m in (records.get("metadatas") or []) if m]
        if not metadatas:
            return None
        return _aggregate_document(doc_id, metadatas)

    def get_document_chunks(
        self,
        doc_id: str,
        page: Optional[int] = None,
        limit: int = 100,
        offset: int = 0,
    ) -> List[Dict[str, Any]]:
        """Return ordered chunks stored in ChromaDB for a document and optional page."""
        where_filter: Dict[str, Any] = (
            {"$and": [{"doc_id": doc_id}, {"page": page}]}
            if page is not None
            else {"doc_id": doc_id}
        )
        records = self.collection.get(where=where_filter, include=["documents", "metadatas"])
        ids = records.get("ids") or []
        docs = records.get("documents") or []
        metas = records.get("metadatas") or []

        items = []
        for chunk_id, text, meta in zip(ids, docs, metas):
            items.append({
                "chunk_id": chunk_id,
                "doc_id": meta.get("doc_id", doc_id),
                "page": int(meta.get("page", 1)),
                "chunk_index": int(meta.get("chunk_index", 0)),
                "source": meta.get("source", "Document"),
                "text": text,
                "word_count": int(meta.get("word_count", len(text.split()))),
            })

        items.sort(key=lambda item: (item["page"], item["chunk_index"], item["chunk_id"]))
        return items[offset : offset + limit]

    def find_by_content_hash(self, content_hash: str) -> Optional[Dict[str, Any]]:
        """Find an existing indexed document in ChromaDB by its SHA-256 content hash."""
        if not content_hash:
            return None
        records = self.collection.get(
            where={"content_hash": content_hash},
            limit=1,
            include=["metadatas"],
        )
        metadatas = [m for m in (records.get("metadatas") or []) if m]
        if not metadatas or not metadatas[0].get("doc_id"):
            return None
        return self.get_document(str(metadatas[0]["doc_id"]))

    def delete_by_doc_id(self, doc_id: str) -> int:
        """Delete all chunks belonging to a specific document and return deleted count."""
        existing = self.collection.get(where={"doc_id": doc_id}, include=[])
        chunk_ids = existing.get("ids") or []
        if not chunk_ids:
            return 0
        self.collection.delete(where={"doc_id": doc_id})
        logger.info("Deleted %d chunks for document '%s' from ChromaDB.", len(chunk_ids), doc_id)
        return len(chunk_ids)

    def heartbeat(self) -> int:
        """Verify ChromaDB client connectivity via heartbeat."""
        return int(self.client.heartbeat())

    def get_stats(self) -> Dict[str, Any]:
        """Return live collection and document statistics from ChromaDB."""
        heartbeat_ns = self.heartbeat()
        docs = self.list_documents()
        return {
            "collection": self.collection_name,
            "mode": self.mode,
            "total_chunks": self.collection.count(),
            "total_documents": len(docs),
            "heartbeat_ns": heartbeat_ns,
        }
