"""Pydantic data schemas for DocuQuery API."""

from typing import List, Optional, Literal
from pydantic import BaseModel, Field


class Citation(BaseModel):
    page_number: int = Field(..., description="1-indexed document page number")
    source_document: str = Field(..., description="Original filename")
    snippet: str = Field(..., description="Supporting excerpt from the page")
    relevance_score: float = Field(..., description="Retrieval relevance score")
    doc_id: Optional[str] = Field(default=None, description="Indexed document identifier")
    chunk_id: Optional[str] = Field(default=None, description="ChromaDB chunk identifier")
    section_title: Optional[str] = Field(default=None, description="Markdown section heading if available")


class QueryRequest(BaseModel):
    question: str = Field(
        ...,
        json_schema_extra={"example": "What were the total Q3 revenues reported?"},
    )
    doc_id: Optional[str] = Field(None, description="Optional target document filter")
    doc_ids: Optional[List[str]] = Field(None, description="Optional list of document IDs to search")
    top_k: int = Field(default=4, ge=1, le=10, description="Number of passages to retrieve")
    page_min: Optional[int] = Field(default=None, ge=1, description="Optional minimum 1-indexed page filter")
    page_max: Optional[int] = Field(default=None, ge=1, description="Optional maximum 1-indexed page filter")
    min_similarity: Optional[float] = Field(
        default=None,
        ge=-1.0,
        le=1.0,
        description="Optional minimum relevance threshold",
    )
    retrieval_mode: Literal["hybrid", "dense"] = Field(
        default="hybrid",
        description="ChromaDB retrieval strategy: hybrid (dense + BM25 RRF) or dense",
    )


class QueryResponse(BaseModel):
    answer: str = Field(..., description="Grounded answer cited with page numbers")
    citations: List[Citation] = Field(default=[], description="List of verified page references")
    query_latency_ms: float = Field(..., description="Execution time in milliseconds")
    retrieval_mode: str = Field(default="hybrid", description="Retrieval strategy used for this query")


class DocumentUploadResponse(BaseModel):
    doc_id: str
    filename: str
    total_pages: int
    total_chunks: int
    message: str
    content_hash: Optional[str] = None
    already_indexed: bool = False


class DocumentMetadata(BaseModel):
    doc_id: str
    filename: str
    total_pages: int
    uploaded_at: str


class DocumentSummary(BaseModel):
    doc_id: str
    filename: str
    pages: int
    chunks: int
    uploaded_at: str = ""
    content_hash: str = ""
    page_numbers: List[int] = Field(default_factory=list)


class ChunkRecord(BaseModel):
    chunk_id: str
    doc_id: str
    page: int
    chunk_index: int
    source: str
    section_title: Optional[str] = None
    text: str
    word_count: int


class DocumentChunksResponse(BaseModel):
    doc_id: str
    filename: str
    total_chunks: int
    chunks: List[ChunkRecord]


class VectorStoreStatsResponse(BaseModel):
    collection: str
    mode: str
    total_chunks: int
    total_documents: int
    heartbeat_ns: int
