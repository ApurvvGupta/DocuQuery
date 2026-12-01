"""Unit and persistence tests for ChromaDB vectorstore operations."""

import uuid
import chromadb
import pytest
from app.core.chunker import TextChunk
from app.core.vectorstore import ChromaVectorStore


def _make_store() -> ChromaVectorStore:
    client = chromadb.EphemeralClient()
    return ChromaVectorStore(
        collection_name=f"test_{uuid.uuid4().hex[:8]}",
        client=client,
    )


def _sample_chunks():
    chunks = [
        TextChunk(
            chunk_id="doc1_p1_c0",
            text="Q3 revenues increased by 14 percent year over year.",
            page_number=1,
            metadata={
                "doc_id": "doc1",
                "source": "report.pdf",
                "page": 1,
                "total_pages": 3,
                "chunk_index": 0,
                "uploaded_at": "2026-11-01T10:00:00+00:00",
                "content_hash": "hash_doc1",
                "word_count": 9,
            },
        ),
        TextChunk(
            chunk_id="doc1_p3_c1",
            text="Operating expenses declined due to cloud optimization.",
            page_number=3,
            metadata={
                "doc_id": "doc1",
                "source": "report.pdf",
                "page": 3,
                "total_pages": 3,
                "chunk_index": 1,
                "uploaded_at": "2026-11-01T10:00:00+00:00",
                "content_hash": "hash_doc1",
                "word_count": 7,
            },
        ),
        TextChunk(
            chunk_id="doc2_p2_c0",
            text="Enterprise SLA guarantees 99.95% uptime.",
            page_number=2,
            metadata={
                "doc_id": "doc2",
                "source": "contract.pdf",
                "page": 2,
                "total_pages": 5,
                "chunk_index": 0,
                "uploaded_at": "2026-11-02T12:00:00+00:00",
                "content_hash": "hash_doc2",
                "word_count": 6,
            },
        ),
    ]
    embeddings = [
        [1.0, 0.0, 0.0, 0.0],
        [0.8, 0.2, 0.0, 0.0],
        [0.0, 0.0, 1.0, 0.0],
    ]
    return chunks, embeddings


class TestChromaVectorStore:
    def test_empty_store_returns_empty_results(self):
        store = _make_store()
        assert store.similarity_search([1.0, 0.0, 0.0, 0.0], top_k=4) == []
        assert store.list_documents() == []
        assert store.get_document("missing") is None
        assert store.delete_by_doc_id("missing") == 0

    def test_add_and_similarity_search_ranking(self):
        store = _make_store()
        chunks, embeddings = _sample_chunks()
        store.add_chunks(chunks, embeddings)

        results = store.similarity_search([1.0, 0.0, 0.0, 0.0], top_k=2)
        assert len(results) == 2
        assert results[0]["chunk_id"] == "doc1_p1_c0"
        assert results[0]["page"] == 1
        assert results[0]["similarity_score"] >= results[1]["similarity_score"]

    def test_multi_doc_and_page_range_filters(self):
        store = _make_store()
        chunks, embeddings = _sample_chunks()
        store.add_chunks(chunks, embeddings)

        multi = store.similarity_search(
            [0.0, 0.0, 1.0, 0.0],
            top_k=5,
            filter_doc_ids=["doc1", "doc2"],
        )
        assert multi[0]["doc_id"] == "doc2"

        page_filtered = store.similarity_search(
            [1.0, 0.0, 0.0, 0.0],
            top_k=5,
            filter_doc_id="doc1",
            page_min=2,
            page_max=3,
        )
        assert len(page_filtered) == 1
        assert page_filtered[0]["page"] == 3

    def test_min_similarity_filters_low_matches(self):
        store = _make_store()
        chunks, embeddings = _sample_chunks()
        store.add_chunks(chunks, embeddings)

        results = store.similarity_search(
            [1.0, 0.0, 0.0, 0.0],
            top_k=5,
            min_similarity=0.5,
        )
        assert all(r["similarity_score"] >= 0.5 for r in results)
        assert all(r["doc_id"] == "doc1" for r in results)

    def test_document_catalog_and_chunk_inspection(self):
        store = _make_store()
        chunks, embeddings = _sample_chunks()
        store.add_chunks(chunks, embeddings)

        docs = store.list_documents()
        assert len(docs) == 2
        assert docs[0]["doc_id"] == "doc2"
        assert docs[1]["doc_id"] == "doc1"
        assert docs[1]["chunks"] == 2
        assert docs[1]["pages"] == 3

        doc1 = store.get_document("doc1")
        assert doc1 is not None
        assert doc1["page_numbers"] == [1, 3]

        doc1_chunks = store.get_document_chunks("doc1", page=3)
        assert len(doc1_chunks) == 1
        assert doc1_chunks[0]["chunk_id"] == "doc1_p3_c1"

        found = store.find_by_content_hash("hash_doc2")
        assert found is not None
        assert found["doc_id"] == "doc2"

    def test_delete_by_doc_id_removes_chunks(self):
        store = _make_store()
        chunks, embeddings = _sample_chunks()
        store.add_chunks(chunks, embeddings)

        deleted = store.delete_by_doc_id("doc1")
        assert deleted == 2
        assert store.get_document("doc1") is None
        assert len(store.list_documents()) == 1
        assert store.delete_by_doc_id("doc1") == 0

    def test_persistence_across_client_restart(self, tmp_path):
        persist_dir = str(tmp_path / "chroma_persist")
        store1 = ChromaVectorStore(persist_directory=persist_dir, collection_name="persist_test")
        chunks, embeddings = _sample_chunks()
        store1.add_chunks(chunks, embeddings)
        del store1

        store2 = ChromaVectorStore(persist_directory=persist_dir, collection_name="persist_test")
        docs = store2.list_documents()
        assert len(docs) == 2
        stats = store2.get_stats()
        assert stats["total_chunks"] == 3
        assert stats["total_documents"] == 2
        assert stats["mode"] == "persistent"
        assert stats["heartbeat_ns"] > 0

    def test_mismatched_chunks_and_embeddings_raises(self):
        store = _make_store()
        chunks, _ = _sample_chunks()
        with pytest.raises(ValueError, match="does not match"):
            store.add_chunks(chunks, [[1.0, 0.0, 0.0, 0.0]])

    def test_hybrid_search_rescues_exact_keyword_via_bm25_rrf(self):
        store = _make_store()
        chunks = [
            TextChunk(
                chunk_id="c_dense",
                text="General quarterly summary without specific standard codes.",
                page_number=1,
                metadata={"doc_id": "d1", "source": "notes.md", "page": 1, "total_pages": 2, "section_title": "Summary"},
            ),
            TextChunk(
                chunk_id="c_exact",
                text="Revenue recognition follows ASC606 milestone rules for enterprise contracts.",
                page_number=2,
                metadata={"doc_id": "d1", "source": "notes.md", "page": 2, "total_pages": 2, "section_title": "Accounting"},
            ),
        ]
        # Give c_dense slightly higher cosine alignment to query vector [1, 0, 0, 0]
        store.add_chunks(chunks, [[0.95, 0.31, 0.0, 0.0], [0.70, 0.71, 0.0, 0.0]])

        results = store.hybrid_search(
            query_text="ASC606 recognition rules",
            query_embedding=[1.0, 0.0, 0.0, 0.0],
            top_k=2,
            dense_weight=0.4,
            lexical_weight=0.6,
        )
        assert len(results) == 2
        assert results[0]["chunk_id"] == "c_exact"
        assert results[0]["retrieval_mode"] == "hybrid"
        assert results[0]["bm25_score"] > 0.0
        assert results[0]["section_title"] == "Accounting"

    def test_hybrid_search_empty_and_page_filtered(self):
        store = _make_store()
        assert store.hybrid_search("anything", [1.0, 0.0, 0.0, 0.0], top_k=3) == []

        chunks, embeddings = _sample_chunks()
        store.add_chunks(chunks, embeddings)
        filtered = store.hybrid_search(
            query_text="operating expenses",
            query_embedding=[1.0, 0.0, 0.0, 0.0],
            top_k=4,
            filter_doc_id="doc1",
            page_min=2,
            page_max=3,
        )
        assert len(filtered) == 1
        assert filtered[0]["page"] == 3
