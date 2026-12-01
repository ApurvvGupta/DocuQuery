"""Document parsing module preserving exact page and section metadata for citation."""

import io
import re
import logging
from typing import List, Dict, Any
from dataclasses import dataclass
from pypdf import PdfReader

logger = logging.getLogger(__name__)

_HEADING_RE = re.compile(r"^(#{1,3})\s+(.+?)\s*$")
_FENCE_RE = re.compile(r"^\s*(```|~~~)")


@dataclass
class DocumentPage:
    """Represents an extracted page or section with content and source offset."""
    page_number: int
    text: str
    metadata: Dict[str, Any]


class DocumentParser:
    """Extracts text and page-level metadata from multi-format enterprise files."""

    @staticmethod
    def parse_pdf(file_bytes: bytes, filename: str) -> List[DocumentPage]:
        """Extract text page-by-page from a PDF byte stream."""
        pages = []
        try:
            reader = PdfReader(io.BytesIO(file_bytes))
            total_pages = len(reader.pages)
            logger.info("Parsing PDF '%s' with %d pages.", filename, total_pages)

            for idx, page in enumerate(reader.pages, start=1):
                raw_text = page.extract_text() or ""
                cleaned_text = " ".join(raw_text.split())

                pages.append(
                    DocumentPage(
                        page_number=idx,
                        text=cleaned_text,
                        metadata={
                            "source": filename,
                            "page": idx,
                            "total_pages": total_pages,
                        },
                    )
                )
        except Exception as e:
            logger.error("Failed to parse PDF '%s': %s", filename, e)
            raise ValueError(f"Corrupted or unsupported PDF format: {e}")

        return pages

    @staticmethod
    def parse_text(text_content: str, filename: str) -> List[DocumentPage]:
        """Wrap plaintext document into a single page container."""
        return [
            DocumentPage(
                page_number=1,
                text=text_content.strip(),
                metadata={"source": filename, "page": 1, "total_pages": 1},
            )
        ]

    @staticmethod
    def parse_markdown(markdown_content: str, filename: str) -> List[DocumentPage]:
        """Split Markdown into heading-delimited logical pages while ignoring code fences."""
        if not markdown_content or not markdown_content.strip():
            return []

        sections: List[tuple[str, str]] = []
        current_title = "Introduction"
        buffer: List[str] = []
        in_fence = False

        for line in markdown_content.splitlines():
            if _FENCE_RE.match(line):
                in_fence = not in_fence
                buffer.append(line)
                continue

            heading_match = None if in_fence else _HEADING_RE.match(line)
            if heading_match:
                body = " ".join(" ".join(buffer).split())
                if body:
                    sections.append((current_title, body))
                current_title = heading_match.group(2).strip()
                buffer = [current_title]
            else:
                buffer.append(line)

        trailing = " ".join(" ".join(buffer).split())
        if trailing:
            sections.append((current_title, trailing))

        total_pages = len(sections)
        return [
            DocumentPage(
                page_number=idx,
                text=text,
                metadata={
                    "source": filename,
                    "page": idx,
                    "total_pages": total_pages,
                    "section_title": title,
                    "doc_format": "markdown",
                },
            )
            for idx, (title, text) in enumerate(sections, start=1)
        ]
