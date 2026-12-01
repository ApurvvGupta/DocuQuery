"""Integration tests for RAGService paired with ChromaDB vectorstore."""

import uuid
from types import SimpleNamespace
import chromadb
from app.core.parser import DocumentPage
from app.core.chunker import SemanticChunker
from app.core.embeddings import EmbeddingService
from app.core.vectorstore import ChromaVectorStore
from app.core.rag import RAGService


def _build_rag_stack():
    store = ChromaVectorStore(
        collection_name=f"rag_test_{uuid.uuid4().hex[:8]}",
        client=chromadb.EphemeralClient(),
    )
    embedder = EmbeddingService(api_key="")
    chunker = SemanticChunker(chunk_size=100, chunk_overlap=20)
    rag = RAGService(vectorstore=store, embedding_service=embedder)
    return store, embedder, chunker, rag


class TestRAGService:
    def test_empty_vectorstore_returns_graceful_response(self):
        _, _, _, rag = _build_rag_stack()
        res = rag.answer_query("What are Q3 revenues?")
        assert res.citations == []
        assert "No relevant documents" in res.answer
        assert res.query_latency_ms >= 0

    def test_grounded_retrieval_ranks_matching_page_first(self):
        store, embedder, chunker, rag = _build_rag_stack()
        pages = [
            DocumentPage(
                page_number=1,
                text="Company overview and board leadership governance structure.",
                metadata={"source": "annual.pdf", "page": 1, "total_pages": 3},
            ),
            DocumentPage(
                page_number=2,
                text="Q3 revenues increased by 14 percent to 42 million dollars due to enterprise renewals.",
                metadata={"source": "annual.pdf", "page": 2, "total_pages": 3},
            ),
            DocumentPage(
                page_number=3,
                text="Employee wellness benefits and annual leave policy guidelines.",
                metadata={"source": "annual.pdf", "page": 3, "total_pages": 3},
            ),
        ]
        chunks = chunker.chunk_pages(pages, "doc_annual")
        embeddings = embedder.embed_texts([c.text for c in chunks])
        store.add_chunks(chunks, embeddings)

        res = rag.answer_query("What happened to Q3 revenues?", doc_id="doc_annual", top_k=3)
        assert len(res.citations) == 3
        assert res.citations[0].page_number == 2
        assert res.citations[0].doc_id == "doc_annual"
        assert res.citations[0].chunk_id == "doc_annual_p2_c1"
        assert "Page 2" in res.answer

    def test_page_range_and_multi_doc_filtering(self):
        store, embedder, chunker, rag = _build_rag_stack()
        chunks_a = chunker.chunk_pages(
            [
                DocumentPage(1, "Alpha introduction page one.", {"source": "a.pdf", "page": 1, "total_pages": 2}),
                DocumentPage(2, "Alpha liability cap is 500000 dollars.", {"source": "a.pdf", "page": 2, "total_pages": 2}),
            ],
            "doc_a",
        )
        chunks_b = chunker.chunk_pages(
            [
                DocumentPage(1, "Beta compliance audit passed with zero findings.", {"source": "b.pdf", "page": 1, "total_pages": 1}),
            ],
            "doc_b",
        )
        all_chunks = chunks_a + chunks_b
        store.add_chunks(all_chunks, embedder.embed_texts([c.text for c in all_chunks]))

        res_pages = rag.answer_query(
            "liability cap",
            doc_ids=["doc_a", "doc_b"],
            page_min=2,
            page_max=2,
            top_k=4,
        )
        assert len(res_pages.citations) == 1
        assert res_pages.citations[0].doc_id == "doc_a"
        assert res_pages.citations[0].page_number == 2

    def test_openai_client_path_used_when_configured(self):
        store, embedder, chunker, rag = _build_rag_stack()
        chunks = chunker.chunk_pages(
            [DocumentPage(4, "Net retention rate reached 118%.", {"source": "metrics.pdf", "page": 4, "total_pages": 4})],
            "doc_m",
        )
        store.add_chunks(chunks, embedder.embed_texts([c.text for c in chunks]))

        class FakeCompletions:
            def create(self, **kwargs):
                msg = SimpleNamespace(content="Net retention rate reached 118% [Page 4].")
                return SimpleNamespace(choices=[SimpleNamespace(message=msg)])

        rag.client = SimpleNamespace(chat=SimpleNamespace(completions=FakeCompletions()))
        res = rag.answer_query("What was net retention?", doc_id="doc_m")
        assert res.answer == "Net retention rate reached 118% [Page 4]."
        assert len(res.citations) == 1
        assert res.citations[0].page_number == 4

    def test_markdown_sections_and_retrieval_modes(self):
        from app.core.parser import DocumentParser

        store, embedder, chunker, rag = _build_rag_stack()
        md = (
            "# Overview\nGeneral workspace overview.\n\n"
            "# Security Policy\nAll tokens expire after 15 minutes under RBAC-9.\n"
        )
        pages = DocumentParser.parse_markdown(md, "security.md")
        chunks = chunker.chunk_pages(pages, "doc_md")
        store.add_chunks(chunks, embedder.embed_texts([c.text for c in chunks]))

        hybrid_res = rag.answer_query("RBAC-9 token expiration", doc_id="doc_md", retrieval_mode="hybrid")
        assert hybrid_res.retrieval_mode == "hybrid"
        assert hybrid_res.citations[0].page_number == 2
        assert hybrid_res.citations[0].section_title == "Security Policy"

        dense_res = rag.answer_query("RBAC-9 token expiration", doc_id="doc_md", retrieval_mode="dense")
        assert dense_res.retrieval_mode == "dense"
        assert len(dense_res.citations) >= 1

    def test_invalid_retrieval_mode_raises(self):
        import pytest

        _, _, _, rag = _build_rag_stack()
        with pytest.raises(ValueError, match="Unsupported retrieval_mode"):
            rag.answer_query("test", retrieval_mode="unknown")
