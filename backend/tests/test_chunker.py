"""Unit tests for DocuQuery semantic chunker module."""

import pytest
from app.core.parser import DocumentPage
from app.core.chunker import SemanticChunker, TextChunk


class TestSemanticChunker:
    """Tests for the semantic text chunking engine."""

    def setup_method(self):
        self.chunker = SemanticChunker(chunk_size=10, chunk_overlap=3)

    def test_single_small_page(self):
        """A page shorter than chunk_size should produce exactly one chunk."""
        pages = [DocumentPage(page_number=1, text="one two three", metadata={"source": "f.pdf", "page": 1, "total_pages": 1})]
        chunks = self.chunker.chunk_pages(pages, "doc1")
        assert len(chunks) == 1
        assert chunks[0].text == "one two three"
        assert chunks[0].page_number == 1
        assert chunks[0].metadata["doc_id"] == "doc1"

    def test_overlap_produces_multiple_chunks(self):
        """Text exceeding chunk_size should be split into overlapping chunks."""
        words = " ".join([f"word{i}" for i in range(25)])
        pages = [DocumentPage(page_number=3, text=words, metadata={"source": "big.pdf", "page": 3, "total_pages": 5})]
        chunks = self.chunker.chunk_pages(pages, "doc2")
        assert len(chunks) > 1
        for c in chunks:
            assert c.page_number == 3
            assert "doc2" in c.chunk_id

    def test_empty_page_produces_no_chunks(self):
        """A page with no text should produce zero chunks."""
        pages = [DocumentPage(page_number=1, text="", metadata={"source": "e.pdf", "page": 1, "total_pages": 1})]
        chunks = self.chunker.chunk_pages(pages, "doc3")
        assert len(chunks) == 0

    def test_chunk_ids_are_unique(self):
        """All chunks from multiple pages should have unique IDs."""
        pages = [
            DocumentPage(page_number=i, text=f"content for page {i} " * 20, metadata={"source": "m.pdf", "page": i, "total_pages": 3})
            for i in range(1, 4)
        ]
        chunks = self.chunker.chunk_pages(pages, "doc4")
        ids = [c.chunk_id for c in chunks]
        assert len(ids) == len(set(ids))
