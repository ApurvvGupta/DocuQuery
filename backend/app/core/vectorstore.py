"""Vector storage, metadata catalog, and similarity retrieval using ChromaDB."""

import os
import logging
from collections import defaultdict
from typing import List, Dict, Any, Optional
import chromadb
from chromadb.config import Settings as ChromaSettings
from .chunker import TextChunk
from .hybrid import bm25_scores, reciprocal_rank_fusion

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

    def _prepare_search(
        self,
        top_k: int,
        filter_doc_id: Optional[str],
        filter_doc_ids: Optional[List[str]],
        page_min: Optional[int],
        page_max: Optional[int],
    ) -> tuple[int, Optional[Dict[str, Any]]]:
        """Validate search inputs and return (collection_count, where_filter)."""
        if top_k <= 0:
            return 0, None
        if filter_doc_ids is not None and len([d for d in filter_doc_ids if d]) == 0 and not filter_doc_id:
            return 0, None
        total_count = self.collection.count()
        if total_count == 0:
            return 0, None
        where_filter = _build_where_filter(
            filter_doc_id=filter_doc_id,
            filter_doc_ids=filter_doc_ids,
            page_min=page_min,
            page_max=page_max,
        )
        return total_count, where_filter

    @staticmethod
    def _format_search_hit(
        chunk_id: str,
        doc: str,
        meta: Dict[str, Any],
        similarity_score: float,
        extra: Optional[Dict[str, Any]] = None,
    ) -> Dict[str, Any]:
        hit: Dict[str, Any] = {
            "chunk_id": chunk_id,
            "doc_id": meta.get("doc_id", ""),
            "text": doc,
            "metadata": meta,
            "page": int(meta.get("page", 1)),
            "source": meta.get("source", "Document"),
            "section_title": meta.get("section_title"),
            "similarity_score": similarity_score,
        }
        if extra:
            hit.update(extra)
        return hit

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
        total_count, where_filter = self._prepare_search(
            top_k, filter_doc_id, filter_doc_ids, page_min, page_max
        )
        if total_count == 0:
            return []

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
            retrieved.append(self._format_search_hit(chunk_id, doc, meta, similarity_score))

        return retrieved

    def hybrid_search(
        self,
        query_text: str,
        query_embedding: List[float],
        top_k: int = 5,
        filter_doc_id: Optional[str] = None,
        filter_doc_ids: Optional[List[str]] = None,
        page_min: Optional[int] = None,
        page_max: Optional[int] = None,
        min_similarity: Optional[float] = None,
        rrf_k: int = 60,
        dense_weight: float = 0.6,
        lexical_weight: float = 0.4,
    ) -> List[Dict[str, Any]]:
        """Combine ChromaDB cosine retrieval with BM25 lexical scoring via Reciprocal Rank Fusion."""
        total_count, where_filter = self._prepare_search(
            top_k, filter_doc_id, filter_doc_ids, page_min, page_max
        )
        if total_count == 0:
            return []

        # Fetch dense candidates from ChromaDB HNSW index
        dense_n = min(max(top_k * 3, 20), total_count)
        dense_res = self.collection.query(
            query_embeddings=[query_embedding],
            n_results=dense_n,
            where=where_filter,
            include=["documents", "metadatas", "distances"],
        )

        dense_ids: List[str] = []
        candidates: Dict[str, Dict[str, Any]] = {}
        dense_scores: Dict[str, float] = {}

        for chunk_id, doc, meta, dist in zip(
            (dense_res.get("ids") or [[]])[0],
            (dense_res.get("documents") or [[]])[0],
            (dense_res.get("metadatas") or [[]])[0],
            (dense_res.get("distances") or [[]])[0],
        ):
            cos_sim = round(1.0 - float(dist), 4)
            dense_ids.append(chunk_id)
            dense_scores[chunk_id] = cos_sim
            candidates[chunk_id] = {"doc": doc, "meta": meta}

        # Fetch metadata-scoped corpus from ChromaDB for BM25 lexical ranking
        corpus_res = self.collection.get(
            where=where_filter,
            include=["documents", "metadatas"],
        )
        corpus_ids = corpus_res.get("ids") or []
        corpus_docs = corpus_res.get("documents") or []
        corpus_metas = corpus_res.get("metadatas") or []
        if not corpus_ids:
            return []

        lex_scores_list = bm25_scores(query_text, corpus_docs)
        lexical_pairs: List[tuple[str, float]] = []
        bm25_map: Dict[str, float] = {}
        for chunk_id, doc, meta, score in zip(corpus_ids, corpus_docs, corpus_metas, lex_scores_list):
            bm25_map[chunk_id] = round(score, 4)
            if chunk_id not in candidates:
                candidates[chunk_id] = {"doc": doc, "meta": meta}
            if score > 0.0:
                lexical_pairs.append((chunk_id, score))

        lexical_pairs.sort(key=lambda item: item[1], reverse=True)
        lexical_ids = [chunk_id for chunk_id, _ in lexical_pairs]

        fused_scores = reciprocal_rank_fusion(
            dense_ids=dense_ids,
            lexical_ids=lexical_ids,
            rrf_k=rrf_k,
            dense_weight=dense_weight,
            lexical_weight=lexical_weight,
        )
        max_rrf = (dense_weight + lexical_weight) / (rrf_k + 1)

        ranked_ids = sorted(
            fused_scores.keys(),
            key=lambda cid: (
                fused_scores[cid],
                dense_scores.get(cid, 0.0),
                bm25_map.get(cid, 0.0),
            ),
            reverse=True,
        )

        retrieved: List[Dict[str, Any]] = []
        for chunk_id in ranked_ids:
            raw_rrf = fused_scores[chunk_id]
            hybrid_score = round(min(1.0, raw_rrf / max_rrf) if max_rrf > 0 else 0.0, 4)
            if min_similarity is not None and hybrid_score < min_similarity:
                continue
            entry = candidates[chunk_id]
            retrieved.append(
                self._format_search_hit(
                    chunk_id,
                    entry["doc"],
                    entry["meta"],
                    similarity_score=hybrid_score,
                    extra={
                        "retrieval_mode": "hybrid",
                        "dense_score": dense_scores.get(chunk_id, 0.0),
                        "bm25_score": bm25_map.get(chunk_id, 0.0),
                    },
                )
            )
            if len(retrieved) >= top_k:
                break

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
                "section_title": meta.get("section_title"),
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
