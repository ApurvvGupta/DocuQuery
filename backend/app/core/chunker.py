"""Semantic text chunker preserving sentence and page-level citation boundaries."""

import re
import logging
from typing import List, Dict, Any, Optional
from dataclasses import dataclass

logger = logging.getLogger(__name__)

_SENTENCE_SPLIT_RE = re.compile(r"(?<=[.!?])\s+")


@dataclass
class TextChunk:
    """Chunk of text annotated with page number and document provenance."""
    chunk_id: str
    text: str
    page_number: int
    metadata: Dict[str, Any]


class SemanticChunker:
    """Splits document pages into semantically cohesive overlapping chunks."""

    def __init__(self, chunk_size: int = 500, chunk_overlap: int = 80):
        if chunk_size <= 0:
            raise ValueError("chunk_size must be a positive integer.")
        if chunk_overlap < 0 or chunk_overlap >= chunk_size:
            raise ValueError("chunk_overlap must be >= 0 and strictly less than chunk_size.")
        self.chunk_size = chunk_size
        self.chunk_overlap = chunk_overlap

    def _split_long_unit(self, words: List[str]) -> List[List[str]]:
        """Fallback sliding word window for single sentences exceeding chunk_size."""
        windows: List[List[str]] = []
        start = 0
        step = self.chunk_size - self.chunk_overlap
        while start < len(words):
            end = min(start + self.chunk_size, len(words))
            windows.append(words[start:end])
            if end == len(words):
                break
            start += step
        return windows

    def _segment_text(self, text: str) -> List[List[str]]:
        """Group sentences into word-bounded chunks while preserving sentence boundaries."""
        stripped = text.strip()
        if not stripped:
            return []

        raw_sentences = [s.strip() for s in _SENTENCE_SPLIT_RE.split(stripped) if s.strip()]
        units: List[List[str]] = []
        for sentence in raw_sentences:
            words = sentence.split()
            if len(words) > self.chunk_size:
                units.extend(self._split_long_unit(words))
            elif words:
                units.append(words)

        chunks_words: List[List[str]] = []
        current_units: List[List[str]] = []
        current_word_count = 0

        for unit in units:
            unit_len = len(unit)
            if current_word_count + unit_len <= self.chunk_size:
                current_units.append(unit)
                current_word_count += unit_len
                continue

            if current_units:
                chunks_words.append([w for u in current_units for w in u])

            # Carry trailing intact sentences that fit within chunk_overlap and leave room for unit
            overlap_units: List[List[str]] = []
            overlap_len = 0
            if self.chunk_overlap > 0:
                for prev_unit in reversed(current_units):
                    if (
                        overlap_len + len(prev_unit) <= self.chunk_overlap
                        and overlap_len + len(prev_unit) + unit_len <= self.chunk_size
                    ):
                        overlap_units.insert(0, prev_unit)
                        overlap_len += len(prev_unit)
                    else:
                        break

            current_units = overlap_units + [unit]
            current_word_count = overlap_len + unit_len

        if current_units:
            chunks_words.append([w for u in current_units for w in u])

        return chunks_words

    def chunk_pages(
        self,
        pages: list,
        doc_id: str,
        extra_metadata: Optional[Dict[str, Any]] = None,
    ) -> List[TextChunk]:
        """Split pages into sentence-aware overlapping chunks tagged with exact page citation metadata."""
        chunks: List[TextChunk] = []
        chunk_idx = 0
        shared_extra = extra_metadata or {}

        for page in pages:
            chunk_word_lists = self._segment_text(page.text)
            for chunk_words in chunk_word_lists:
                chunk_str = " ".join(chunk_words)
                c_id = f"{doc_id}_p{page.page_number}_c{chunk_idx}"
                chunks.append(
                    TextChunk(
                        chunk_id=c_id,
                        text=chunk_str,
                        page_number=page.page_number,
                        metadata={
                            **page.metadata,
                            **shared_extra,
                            "chunk_id": c_id,
                            "chunk_index": chunk_idx,
                            "doc_id": doc_id,
                            "word_count": len(chunk_words),
                        },
                    )
                )
                chunk_idx += 1

        logger.info("Chunked document '%s' into %d chunks.", doc_id, len(chunks))
        return chunks
