"""Centralized application configuration for DocuQuery backend."""

import os
from dataclasses import dataclass, field


@dataclass(frozen=True)
class Settings:
    """Application settings loaded from environment variables with sensible defaults."""

    # OpenAI
    openai_api_key: str = field(default_factory=lambda: os.getenv("OPENAI_API_KEY", ""))
    embedding_model: str = field(default_factory=lambda: os.getenv("EMBEDDING_MODEL", "text-embedding-3-small"))
    llm_model: str = field(default_factory=lambda: os.getenv("LLM_MODEL", "gpt-4o-mini"))
    llm_temperature: float = 0.1

    # ChromaDB
    chroma_persist_dir: str = field(default_factory=lambda: os.getenv("CHROMA_PERSIST_DIR", "./data/chroma"))
    chroma_collection: str = "docuquery_documents"

    # Upload
    upload_dir: str = field(default_factory=lambda: os.getenv("UPLOAD_DIR", "./data/uploads"))
    max_upload_size_mb: int = 50

    # Chunking
    chunk_size: int = 500
    chunk_overlap: int = 80

    # Retrieval
    default_top_k: int = 4


def get_settings() -> Settings:
    """Factory for application settings singleton."""
    return Settings()
