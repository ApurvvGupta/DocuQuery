"""Unit tests for DocuQuery document parser module."""

import pytest
from app.core.parser import DocumentParser, DocumentPage


class TestDocumentParser:
    """Tests for PDF and text parsing."""

    def test_parse_text_returns_single_page(self):
        """Plain text should be wrapped into a single DocumentPage."""
        pages = DocumentParser.parse_text("Hello, this is test content.", "test.txt")
        assert len(pages) == 1
        assert isinstance(pages[0], DocumentPage)
        assert pages[0].page_number == 1
        assert pages[0].text == "Hello, this is test content."
        assert pages[0].metadata["source"] == "test.txt"
        assert pages[0].metadata["total_pages"] == 1

    def test_parse_text_strips_whitespace(self):
        """Leading and trailing whitespace should be stripped."""
        pages = DocumentParser.parse_text("  \n  Padded content  \n  ", "ws.txt")
        assert pages[0].text == "Padded content"

    def test_parse_text_empty_string(self):
        """Empty string should produce a page with empty text."""
        pages = DocumentParser.parse_text("", "empty.txt")
        assert len(pages) == 1
        assert pages[0].text == ""

    def test_parse_pdf_with_invalid_bytes(self):
        """Corrupt bytes should raise a ValueError."""
        with pytest.raises(ValueError, match="Corrupted or unsupported PDF"):
            DocumentParser.parse_pdf(b"not a real pdf", "bad.pdf")
