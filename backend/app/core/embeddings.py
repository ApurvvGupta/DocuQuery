"""Vector embedding generation module using OpenAI embeddings with deterministic fallback."""

import os
import re
import hashlib
import logging
from typing import List, Optional
import numpy as np

logger = logging.getLogger(__name__)

_TOKEN_RE = re.compile(r"[a-z0-9]+")


class EmbeddingService:
    """Generates dense vector embeddings using OpenAI API with deterministic local fallback."""

    def __init__(
        self,
        model_name: str = "text-embedding-3-small",
        api_key: Optional[str] = None,
        dimensions: int = 1536,
    ):
        self.model_name = model_name
        self.api_key = os.getenv("OPENAI_API_KEY", "") if api_key is None else api_key
        self.dimensions = dimensions
        self.client = None

        if self.api_key:
            try:
                from openai import OpenAI
                self.client = OpenAI(api_key=self.api_key)
                logger.info("Initialized OpenAI embedding client with model: %s", self.model_name)
            except Exception as e:
                logger.warning("Could not initialize OpenAI client: %s", e)

        self.provider = "openai" if self.client else "local-hash-fallback"

    def _hash_feature(self, vec: np.ndarray, feature: str, weight: float) -> None:
        digest = hashlib.sha256(feature.encode("utf-8")).digest()
        idx = int.from_bytes(digest[:4], "big") % self.dimensions
        sign = 1.0 if (digest[4] & 1) == 0 else -1.0
        vec[idx] += sign * weight

    def _fallback_embed(self, text: str) -> List[float]:
        """Deterministic unit-normalized lexical-hash embedding independent of PYTHONHASHSEED."""
        vec = np.zeros(self.dimensions, dtype=np.float64)
        tokens = _TOKEN_RE.findall(text.lower())

        for i, tok in enumerate(tokens):
            self._hash_feature(vec, f"w:{tok}", 1.0)
            if i + 1 < len(tokens):
                self._hash_feature(vec, f"bg:{tok}_{tokens[i + 1]}", 0.7)
            if len(tok) >= 4:
                for j in range(len(tok) - 3):
                    self._hash_feature(vec, f"cg:{tok[j:j + 4]}", 0.35)

        norm = float(np.linalg.norm(vec))
        if norm == 0.0:
            seed = int.from_bytes(hashlib.sha256(text.encode("utf-8")).digest()[:4], "big")
            vec = np.random.RandomState(seed).randn(self.dimensions)
            norm = float(np.linalg.norm(vec)) or 1.0

        return (vec / norm).tolist()

    def embed_texts(self, texts: List[str]) -> List[List[float]]:
        """Generate embeddings for a list of string chunks."""
        if not texts:
            return []

        if self.client:
            try:
                response = self.client.embeddings.create(
                    input=texts,
                    model=self.model_name,
                )
                return [item.embedding for item in response.data]
            except Exception as e:
                logger.error("OpenAI embedding API call failed: %s. Using fallback.", e)

        logger.debug("Generating deterministic local fallback embeddings for %d texts.", len(texts))
        return [self._fallback_embed(t) for t in texts]

    def embed_query(self, query: str) -> List[float]:
        """Embed a single search query."""
        return self.embed_texts([query])[0]
